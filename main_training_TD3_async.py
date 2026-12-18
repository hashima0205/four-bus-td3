"""Asynchronous rollout scheduler for the mechanism-specific TD3 learner.

Unlike ``main_training_TD3.py``, this runner has no all-worker barrier.  A
worker receives its next episode immediately after its previous result is
received, before the learner performs gradient updates.  Actor snapshots are
refreshed at a fixed completed-episode frequency independent of worker count.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import queue
import random
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
# Importing the base module initializes JuliaCall before PyTorch, as required
# by the JuliaCall/PyTorch runtime combination used in this project.
from main_training_TD3 import (
    TD3,
    _actor_weights,
    _rollout_worker,
    apply_state_profile,
    default_config,
    ensure_minimum_checkpoints,
    write_reproduction_params,
)
import torch
from torch.utils.tensorboard import SummaryWriter


def restore_checkpoint(agent, path, time_state_mode):
    """Restore model/target/optimizer state; old checkpoints lack replay/RNG."""
    saved = torch.load(path, map_location=next(agent.critic.parameters()).device, weights_only=False)
    saved_mode = saved.get("time-state-mode", "elapsed")
    if saved_mode != time_state_mode:
        raise ValueError(
            f"Checkpoint uses {saved_mode} time, but current training uses {time_state_mode}: {path}")
    for name in ('actor', 'critic', 'actor_target', 'critic_target'):
        getattr(agent, name).load_state_dict(saved[name.replace('_', '-') + '-weights'])
    for name in ('actor', 'critic'):
        getattr(agent, name + '_optimizer').load_state_dict(saved[name + '-optimizer'])
    updates = int(saved['updates'])
    agent.policy_update_cnt = int(saved.get('policy-update-count', updates % agent.policy_freq))
    return int(saved['episode']), updates


class TerminalReturnReplay:
    """Store the actual state/action pairs and the measured return of each rollout."""

    def __init__(self, config, state_dim, action_dim):
        from case1.train_terminal_return import Replay

        width = state_dim + action_dim
        self.full = Replay(config["replay_memory_size"], width, np)
        self.initial = Replay(config["initial_replay_size"], width, np)
        self.state_dim = state_dim
        self.initial_count = config["initial_states_per_batch"]
        self.full_count = config["minibatch_size"] - self.initial_count
        self.rng = np.random.default_rng(config["seed"])

    def __len__(self):
        return self.full.size

    def add(self, transitions, terminal_return):
        states, actions, *_ = zip(*transitions)
        inputs = np.concatenate((np.stack(states), np.stack(actions)), axis=1)
        self.full.add(inputs, terminal_return)
        self.initial.add(inputs[:1], terminal_return)

    def sample(self):
        initial_inputs, initial_labels = self.initial.sample(self.initial_count, self.rng)
        full_inputs, full_labels = self.full.sample(self.full_count, self.rng)
        inputs = np.concatenate((initial_inputs, full_inputs), axis=0)
        labels = np.concatenate((initial_labels, full_labels), axis=0)
        return inputs[:, :self.state_dim], inputs[:, self.state_dim:], labels


def train_async(config):
    """Train with continuously replenished rollout workers and one learner."""
    config = apply_state_profile(config)
    config = ensure_minimum_checkpoints(config)
    expected_reward_mode = "mechanism_specific_stop_when_any_unsafe"
    if config.get("reward_mode") != expected_reward_mode:
        raise ValueError(
            "This runner requires mechanism-specific rewards and stop-when-any-unsafe")
    workers_count = int(config["num_workers"])
    episodes = int(config["episodes"])
    refresh_frequency = int(config["refresh_frequency"])
    action_settings = config.get("action_settings")
    apply_actions = config.get("apply_actions", True)
    episode_update_interval = config.get("critic_update_interval_episodes")
    step_update_interval = config.get("critic_update_interval_steps")
    use_terminal_return = config.get("learning_method") == "terminal_monte_carlo"
    horizon_stages = config.get("horizon_stages")
    horizon_distribution = config.get("horizon_distribution")
    horizon_normal = config.get("horizon_normal")
    horizon_linear = config.get("horizon_linear")
    horizon_modes = (horizon_stages, horizon_distribution, horizon_normal, horizon_linear)
    if sum(bool(mode) for mode in horizon_modes) > 1:
        raise ValueError("Choose one horizon schedule or distribution")
    if workers_count < 1 or episodes < 1:
        raise ValueError("num_workers and episodes must be at least 1")
    if refresh_frequency < 1:
        raise ValueError("refresh_frequency must be at least 1")
    if episode_update_interval is not None and episode_update_interval < 1:
        raise ValueError("critic_update_interval_episodes must be at least 1")
    if step_update_interval is not None:
        if type(step_update_interval) is not int or step_update_interval < 1:
            raise ValueError("critic_update_interval_steps must be a positive integer")
        if episode_update_interval is not None:
            raise ValueError("Choose either a step or an episode update interval")
    if float(config["updates_per_transition"]) < 0:
        raise ValueError("updates_per_transition must not be negative")

    seed = int(config["seed"])
    sampled_end_times = None
    # Draw in rollout ID order from a separate RNG, independent of worker completion.
    if horizon_distribution is not None:
        end_times = [entry["end_time_s"] for entry in horizon_distribution]
        probabilities = [entry["probability"] for entry in horizon_distribution]
        sampled_end_times = np.random.default_rng(seed).choice(end_times, size=episodes, p=probabilities)
    elif horizon_normal is not None:
        draws = np.random.default_rng(seed).normal(horizon_normal["mean_s"], horizon_normal["std_s"], size=episodes)
        sampled_end_times = np.clip(draws, horizon_normal["min_s"], horizon_normal["max_s"])
    log_horizon = bool(horizon_stages) or sampled_end_times is not None or horizon_linear is not None
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    state_dim = len(config["check_params"]) + 3
    action_dim = len(config["act_key"])
    max_action = float(config["max_action"])
    agent = TD3.Agent(
        state_dim, action_dim, max_action, n_rewards=2,
        ACTOR_LEARN_RATE=config["actor_learning_rate"],
        CRITIC_LEARN_RATE=config["critic_learning_rate"],
        DISCOUNT=config["discount"],
        REPLAY_MEMORY_SIZE=0 if use_terminal_return else config["replay_memory_size"],
        REPLAY_MEMORY_MIN=config["replay_memory_min"],
        MINIBATCH_SIZE=config["minibatch_size"],
        EXPL_NOLISE=config["exploration_noise"], TAU=config["tau"],
        POLICY_NOISE=config["policy_noise"], NOISE_CLIP=config["noise_clip"],
        POLICY_FREQ=config["policy_freq"],
        TWIN_TARGET_MODE=config.get("twin_target_mode", "min"),
        HIDDEN_UNITS=config["hidden_units"])
    replay = (TerminalReturnReplay(config, state_dim, action_dim)
              if use_terminal_return else agent.replay_memory)

    start_episode = previous_updates = 0
    if config.get('resume_checkpoint'):
        start_episode, previous_updates = restore_checkpoint(
            agent, config['resume_checkpoint'], config['time_state_mode'])
        if episodes <= start_episode:
            raise ValueError('Target episodes must exceed the resumed checkpoint episode')
        print(f'Resumed episode={start_episode}, updates={previous_updates}; '
              'model/targets/optimizers restored; replay rebuilt from new rollouts', flush=True)

    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    output = Path(config["log_dir"]) / timestamp
    output.mkdir(parents=True, exist_ok=True)
    config = dict(config, scheduler="asynchronous_no_barrier")
    (output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    write_reproduction_params(output, config, config.get("entrypoint", "main_training_TD3_async.py"))

    metrics = output / "metrics.csv"
    initial_state_columns = [f"initial_{key}" for key in config["state_names"]]
    action_columns = (
        "rollout_id", "initial_action", "final_v3o", "steps", "warmup_actions", "updates",
    ) if action_settings is not None else ()
    if action_settings is not None and not apply_actions:
        action_columns += ("initial_applied_action",)
    horizon_columns = (
        "horizon_end_s", "end_time_s", "solver_retries",
    ) if log_horizon else ()
    with metrics.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow((
            "episode", *initial_state_columns, "angle_safe", "slip_safe",
            *action_columns, *horizon_columns))
    tb = SummaryWriter(log_dir=str(output / "tensorboard" if action_settings is not None else output))
    learning = output / 'learning.csv'
    with learning.open('w', newline='') as f:
        csv.writer(f).writerow(['episode', 'q0', 'q1', 'reward0', 'reward1', 'critic_loss',
                               *['true_initial_' + n for n in config['state_names']]])

    env_kwargs = dict(
        cases=config["case"], check_key=config["check_params"],
        act_key=config["act_key"], dt=config["dt"], T=config["T"],
        T_pre=config["T_pre"], model_dir=str(Path(__file__).parent.resolve()),
        pm_min=config["pm_min"], pm_max=config["pm_max"],
        motor_ratio_min=config["motor_ratio_min"],
        motor_ratio_max=config["motor_ratio_max"],
        p0_mean=config["p0_mean"], p0_std=config["p0_std"],
        motor_ratio_std=config["motor_ratio_std"],
        angle_limit=config["angle_limit"], slip_limit=config["slip_limit"],
        time_state_divisor=config["time_state_divisor"],
        time_state_mode=config["time_state_mode"],
        initialization_max_retries=config["initialization_max_retries"],
        measurement_p0_std=config.get('measurement_p0_std', 0.),
        measurement_ratio_std=config.get('measurement_ratio_std', 0.))
    if 'parameter_mode' in config:
        env_kwargs['parameter_mode'] = config['parameter_mode']
    if log_horizon:
        env_kwargs["check_solver"] = True
    if config.get('parameter_mode') == 'nominal_input_noisy_simulation':
        env_kwargs['initial_dynamic_state_mode'] = config.get('initial_dynamic_state_mode', 'nominal')
    parameter_log = None
    if config.get('parameter_mode') == 'nominal_input_noisy_simulation':
        parameter_log = output / 'simulation_parameters.csv'
        with parameter_log.open('w', newline='') as f:
            csv.writer(f).writerow(['episode', 'pm_mw', 'nominal_p0_mw',
                'nominal_motor_ratio', 'sim_p0_mw', 'sim_motor_ratio', 'end_time'])
    ctx = mp.get_context("spawn")
    warmup_remaining = None
    if action_settings is not None and config["actions_enabled"] and start_episode == 0:
        warmup_remaining = ctx.Value("i", action_settings["exploration"]["warmup_transitions"])
    result_queue = ctx.Queue()
    command_queues = [ctx.Queue(maxsize=1) for _ in range(workers_count)]
    workers = [ctx.Process(
        target=_rollout_worker,
        args=(i, command_queues[i], result_queue, env_kwargs, state_dim,
              action_dim, max_action, config["exploration_noise"],
              seed if config.get('rollout_seed') is None else config['rollout_seed'],
              config["actions_enabled"], action_settings, warmup_remaining,
              config.get("solver_max_retries", 0), apply_actions),
        name=f"td3-worker-{i}", daemon=True) for i in range(workers_count)]
    for process in workers:
        process.start()

    completed = launched = last_saved = start_episode
    updates = previous_updates
    update_credit = 0.0
    step_update_remainder = 0
    warm = max(config["replay_memory_min"], config["minibatch_size"])
    rewards = deque(maxlen=100)
    actor_snapshot = _actor_weights(agent, as_arrays=action_settings is not None)
    next_refresh = (completed // refresh_frequency + 1) * refresh_frequency
    stage_index = next((i for i, stage in enumerate(horizon_stages or ())
                        if completed < stage["end_episode"]), 0)

    def dispatch(worker_id):
        nonlocal launched
        stage = horizon_stages[stage_index] if horizon_stages else None
        if launched >= (stage["end_episode"] if stage else episodes):
            return
        launched += 1
        random_policy = len(replay) < config["replay_memory_min"]
        if horizon_linear is not None:
            end_seconds = horizon_linear["max_s"] * launched // episodes
            horizon = (float(max(horizon_linear["min_s"], end_seconds)),)
        elif sampled_end_times is not None:
            horizon = (float(sampled_end_times[launched - 1]),)
        else:
            horizon = (stage["end_time_s"],) if stage else ()
        command_queues[worker_id].put((launched, actor_snapshot, random_policy, *horizon))

    try:
        for worker_id in range(min(workers_count, episodes)):
            dispatch(worker_id)

        while completed < episodes:
            try:
                result = result_queue.get(timeout=config["worker_timeout"])
            except queue.Empty as exc:
                dead = [p.name for p in workers if not p.is_alive()]
                raise RuntimeError(f"Worker timeout; stopped={dead}") from exc
            if "error" in result:
                raise RuntimeError(
                    f"Worker {result['worker']} failed:\n{result['error']}")

            # Keep simulation running while this process trains the networks.
            dispatch(int(result["worker"]))

            transitions = result["transitions"]
            reward = np.asarray(result["reward"], dtype=np.float32)
            initial_state, initial_action = transitions[0][:2]
            critic_device = next(agent.critic.parameters()).device
            with torch.no_grad():
                twin_a, twin_b = agent.critic(
                    torch.as_tensor(initial_state, dtype=torch.float32,
                                    device=critic_device).unsqueeze(0),
                    torch.as_tensor(initial_action, dtype=torch.float32,
                                    device=critic_device).reshape(1, -1))
            mechanism_q = torch.minimum(twin_a, twin_b).squeeze(0).cpu().numpy()
            angle_q, slip_q = float(mechanism_q[0]), float(mechanism_q[1])
            steps_before_warmup = max(0, warm - len(replay))
            if use_terminal_return:
                replay.add(transitions, reward)
            else:
                for transition in transitions:
                    replay.add(*transition)
            completed += 1
            if parameter_log is not None:
                with parameter_log.open('a', newline='') as f:
                    csv.writer(f).writerow([completed, result['pm_mw'], config['p0_mean'],
                        result['nominal_motor_ratio'], result['p0_mw'],
                        result['motor_ratio'], result['end_time']])
            rewards.append(reward)

            update_metrics = []
            if len(replay) >= warm:
                if step_update_interval is not None:
                    eligible_steps = len(transitions) - steps_before_warmup
                    n_updates, step_update_remainder = divmod(
                        step_update_remainder + eligible_steps, step_update_interval)
                elif episode_update_interval is not None:
                    n_updates = int(completed % episode_update_interval == 0)
                else:
                    update_credit += (len(transitions)
                                      * config["updates_per_transition"])
                    n_updates = int(update_credit)
                    update_credit -= n_updates
                for _ in range(n_updates):
                    if use_terminal_return:
                        update_metrics.append(agent.update_terminal_return(
                            *replay.sample(), update_actor=config["actions_enabled"]))
                    elif config["actions_enabled"]:
                        update_metrics.append(agent.update_step())
                    else:
                        update_metrics.append(agent.update_step(
                            fixed_action=0.0, update_actor=False))
                updates += n_updates

            # Refresh frequency is independent of the number of workers.
            if completed >= next_refresh:
                actor_snapshot = _actor_weights(agent, as_arrays=action_settings is not None)
                while next_refresh <= completed:
                    next_refresh += refresh_frequency

            critic_loss = float("nan")
            if update_metrics:
                critic_loss = update_metrics[0]["critic_loss"]
                if len(update_metrics) > 1:
                    critic_loss = float(np.mean([item["critic_loss"] for item in update_metrics]))
                tb.add_scalar("Learner/critic loss", critic_loss, completed)
            tb.add_scalar("Episode Reward/angle safe", reward[0], completed)
            with learning.open('a', newline='') as f:
                csv.writer(f).writerow([completed, angle_q, slip_q, *reward, critic_loss,
                    *result['initial_true_state']])
            tb.add_scalar("Episode Reward/slip safe", reward[1], completed)
            tb.add_scalar("Episode Q0/angle safe", angle_q, completed)
            tb.add_scalar("Episode Q1/slip safe", slip_q, completed)
            tb.add_scalar("Learner/replay size", len(replay), completed)
            tb.add_scalar("Learner/updates", updates, completed)
            action_metrics = ()
            if action_settings is not None:
                action_metrics = (
                    result["episode"], float(initial_action[0]), result["final_v3o"],
                    len(transitions), result["warmup_actions"], updates,
                )
                tb.add_scalar("Action/initial ΔV3o", action_metrics[1], completed)
                if not apply_actions:
                    action_metrics += (0.,)
                    tb.add_scalar("Action/initial applied ΔV3o", 0., completed)
                tb.add_scalar("Action/final V3o", result["final_v3o"], completed)
                tb.add_scalar("Action/warmup transitions", result["warmup_actions"], completed)
                actor_loss = next((item["actor_loss"] for item in update_metrics
                                   if item["actor_loss"] is not None), None)
                if actor_loss is not None:
                    tb.add_scalar("Learner/actor loss", actor_loss, completed)
            horizon_metrics = ()
            if log_horizon:
                horizon_metrics = (result["horizon_end"], result["end_time"], result["solver_retries"])
                tb.add_scalar("Curriculum/horizon end seconds", result["horizon_end"], completed)
                tb.add_scalar("Simulation/solver retries", result["solver_retries"], completed)
            with metrics.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow((
                    completed, *np.asarray(initial_state, dtype=float),
                    int(reward[0] > 0.5), int(reward[1] > 0.5), *action_metrics, *horizon_metrics))

            if completed % config["progress_interval"] == 0:
                recent = np.mean(np.asarray(rewards), axis=0)
                print(f"episodes={completed}/{episodes} "
                      f"reward100=({recent[0]:.3f},{recent[1]:.3f}) "
                      f"inflight={launched-completed} replay={len(replay)} "
                      f"updates={updates}", flush=True)
                tb.flush()

            freq = int(config["save_freq"])
            crossed_save = freq > 0 and completed // freq > last_saved // freq
            if crossed_save or completed == episodes:
                checkpoint_episode = completed
                path = output / f"agent-{checkpoint_episode}"
                temporary = path.with_suffix(".tmp")
                saved = {
                    "episode": checkpoint_episode,
                    "actor-weights": agent.actor.state_dict(),
                    "critic-weights": agent.critic.state_dict(),
                    "actor-target-weights": agent.actor_target.state_dict(),
                    "critic-target-weights": agent.critic_target.state_dict(),
                    "actor-optimizer": agent.actor_optimizer.state_dict(),
                    "critic-optimizer": agent.critic_optimizer.state_dict(),
                    "updates": updates,
                    "policy-update-count": agent.policy_update_cnt,
                    "hazards": ["angle_safe", "slip_safe"],
                    "reward-mode": config["reward_mode"],
                    "learning-method": config.get("learning_method", "td3"),
                    "actions-enabled": config["actions_enabled"],
                    "actions-applied": bool(config["actions_enabled"] and apply_actions),
                    "scheduler": "asynchronous_no_barrier",
                    "refresh-frequency": refresh_frequency,
                    "state-profile": config["state_profile"],
                    "state-names": config["state_names"],
                    "time-state-mode": config["time_state_mode"],
                    "hidden-units": config["hidden_units"],
                }
                torch.save(saved, temporary)
                temporary.replace(path)
                if action_settings is not None:
                    for network in ("actor", "critic"):
                        for name, tensor in saved[f"{network}-weights"].items():
                            tb.add_tensor(f"{network}/parameters/{name}", tensor, completed)
                            tb.add_histogram(
                                f"{network}/distributions/{name}", tensor, completed, bins=30)
                    tb.flush()
                last_saved = completed
            if (horizon_stages and completed == horizon_stages[stage_index]["end_episode"]
                    and completed < episodes):
                stage_index += 1
                actor_snapshot = _actor_weights(agent, as_arrays=action_settings is not None)
                print(f"Curriculum stage {stage_index + 1}: "
                      f"T={horizon_stages[stage_index]['end_time_s']:g} s", flush=True)
                for worker_id in range(workers_count):
                    dispatch(worker_id)
    finally:
        for commands in command_queues:
            try:
                commands.put_nowait(None)
            except queue.Full:
                pass
        for process in workers:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
        tb.close()
    return str(output), timestamp


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument('--resume-checkpoint')
    parser.add_argument('--rollout-seed', type=int)
    parser.add_argument('--parameter-mode', choices=['observed_noise', 'nominal_input_noisy_simulation'],
                        default='observed_noise')
    parser.add_argument('--initial-dynamic-state-mode', choices=['nominal', 'physical'], default='nominal')
    parser.add_argument('--measurement-p0-std', type=float, default=0.)
    parser.add_argument('--measurement-ratio-std', type=float, default=0.)
    parser.add_argument('--p0-std', type=float, default=50.)
    parser.add_argument('--motor-ratio-std', type=float, default=.05)
    parser.add_argument('--replay-memory-size', type=int, default=10000)
    parser.add_argument('--tau', type=float, default=.005)
    parser.add_argument('--hidden-units', dest='hidden_units_override', type=int, nargs=2)
    parser.add_argument("--episodes", type=int, default=150000)
    parser.add_argument("--num-workers", type=int, default=36)
    parser.add_argument("--T", type=float, default=390.0)
    parser.add_argument("--time-state-mode", choices=("remaining", "elapsed"), default="remaining")
    parser.add_argument("--actor-learning-rate", type=float, default=1e-5)
    parser.add_argument("--critic-learning-rate", type=float, default=1e-4)
    parser.add_argument("--updates-per-transition", type=float, default=0.1)
    parser.add_argument("--replay-memory-min", type=int, default=2000)
    parser.add_argument("--minibatch-size", type=int, default=32)
    parser.add_argument("--twin-target-mode", choices=("min", "mean"),
                        default="min")
    parser.add_argument("--enable-actions", action="store_true",
                        dest="actions_enabled")
    parser.add_argument("--mc-window", type=int, default=100)
    parser.add_argument("--save-freq", type=int, default=2000)
    parser.add_argument("--refresh-frequency", type=int, default=100,
                        help="Completed episodes between actor snapshots")
    parser.add_argument("--state-profile", choices=("legacy7", "dynamic10"),
                        default="legacy7",
                        help="Observation set: 7-input legacy or 10-input dynamic")
    parser.add_argument(
        "--log-dir", default="logs/TD3/case1/multicritic_async_36w_150k")
    return parser.parse_args()


if __name__ == "__main__":
    mp.freeze_support()
    args = parse_args()
    run_config = default_config()
    run_config.update(vars(args))
    output_dir, _ = train_async(run_config)
    print(f"Training completed: {output_dir}")
