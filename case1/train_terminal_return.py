"""Fit the Case 1 twin critics to observed terminal returns under zero control."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))

# Apply the same Julia/Python startup order and thread limits as the parent run.
import run_td3_measurement_legacy7_1m

previous_depot = PROJECT.parent / "check_montecarlo" / ".julia-depot"
if previous_depot.is_dir():
    local_depot, shared_depot = os.environ["JULIA_DEPOT_PATH"].split(":", 1)
    os.environ["JULIA_DEPOT_PATH"] = f"{local_depot}:{previous_depot}:{shared_depot}"


METHOD = "terminal_monte_carlo"
_INITIAL_ENV = None
_NP = None
_ACTION = None
_MAX_STEPS = 0


def init_rollout(config):
    global _INITIAL_ENV, _NP, _ACTION, _MAX_STEPS

    # The environment loads JuliaCall before importing PyTorch.
    from nominal_input_noisy_simulation import NominalInputNoisySimulationEnv
    import numpy as np
    import torch

    torch.set_num_threads(1)
    _NP = np
    _ACTION = np.zeros(1, dtype=np.float32)
    _MAX_STEPS = math.ceil((config["T"] - config["T_pre"]) / config["dt"]) + 1
    _INITIAL_ENV = NominalInputNoisySimulationEnv(
        initial_dynamic_state_mode="physical", model_dir=PROJECT,
        check_key=config["check_params"], act_key=config["act_key"],
        dt=config["dt"], T=config["T"], T_pre=config["T_pre"],
        time_state_mode=config["time_state_mode"],
        time_state_divisor=config["time_state_divisor"],
        pm_min=config["pm_min"], pm_max=config["pm_max"],
        motor_ratio_min=config["motor_ratio_min"], motor_ratio_max=config["motor_ratio_max"],
        p0_mean=config["p0_mean"], p0_std=0., motor_ratio_std=0.,
        measurement_p0_std=config["measurement_p0_std"],
        measurement_ratio_std=config["measurement_ratio_std"],
        angle_limit=config["angle_limit"], slip_limit=config["slip_limit"],
        initialization_max_retries=config["initialization_max_retries"])


def rollout(seed, rollout_id):
    env = _INITIAL_ENV
    env.rng, env.measurement_rng = [
        _NP.random.default_rng(stream)
        for stream in _NP.random.SeedSequence([seed, rollout_id]).spawn(2)
    ]
    state = env.reset()
    # Save decision states, including reset and the last state before termination.
    states = _NP.empty((_MAX_STEPS, len(state)), dtype=_NP.float32)
    for index in range(_MAX_STEPS):
        states[index] = state
        state, reward, done = env.step(_ACTION)
        if done:
            return states[:index + 1], reward, float(env.env.t), env.p0_mw, env.motor_ratio
    raise RuntimeError(f"Rollout {rollout_id} did not terminate")


class Replay:
    """Circular state/label buffer. Every row of an episode receives its return."""

    def __init__(self, capacity, state_dim, np):
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.labels = np.zeros((capacity, 2), dtype=np.float32)
        self.position = self.size = 0

    def add(self, states, terminal_label):
        capacity = len(self.states)
        states = states[-capacity:]
        count = len(states)
        first = min(count, capacity - self.position)
        tail = slice(self.position, self.position + first)
        self.states[tail] = states[:first]
        self.labels[tail] = terminal_label
        self.states[:count - first] = states[first:]
        self.labels[:count - first] = terminal_label
        self.position = (self.position + count) % capacity
        self.size = min(capacity, self.size + count)

    def sample(self, count, rng):
        indices = rng.integers(self.size, size=count)
        return self.states[indices], self.labels[indices]


def run_training(config, output, np, torch, critic_type):
    from tensorboard.compat.proto.summary_pb2 import Summary
    from torch.utils.tensorboard import SummaryWriter

    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    state_dim = len(config["state_names"])
    critic = critic_type(state_dim, 1, 2, config["hidden_units"])
    optimizer = torch.optim.Adam(critic.parameters(), lr=config["critic_learning_rate"])

    replay = Replay(config["replay_memory_size"], state_dim, np)
    initial = Replay(config["initial_replay_size"], state_dim, np)
    batch_size = config["minibatch_size"]
    initial_count = config["initial_states_per_batch"]
    zero_actions = torch.zeros((batch_size, 1))
    initial_action = torch.zeros((1, 1))

    episodes = config["episodes"]
    workers = config["num_workers"]
    update_interval = config["critic_update_interval_episodes"]
    completed = updates = total_states = 0
    started = time.monotonic()

    with (
        (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle,
        SummaryWriter(log_dir=str(output / "tensorboard"), max_queue=1000, purge_step=0) as tb,
    ):
        writer = csv.writer(handle)
        writer.writerow([
            "episode", "rollout_id", *[f"initial_{name}" for name in config["state_names"]],
            "angle_safe", "slip_safe", "steps", "end_time", "sim_p0_mw", "sim_motor_ratio",
            "q0", "q1", "critic_loss", "updates",
        ])
        with ProcessPoolExecutor(max_workers=min(workers, episodes),
                                 mp_context=mp.get_context("spawn"),
                                 initializer=init_rollout, initargs=(config,)) as pool:
            pending = {
                pool.submit(rollout, config["seed"], i): i
                for i in range(1, min(workers, episodes) + 1)
            }
            next_id = len(pending) + 1
            while pending:
                ready, _ = wait(pending, timeout=config["worker_timeout"],
                                return_when=FIRST_COMPLETED)
                if not ready:
                    raise TimeoutError(f"No rollout completed after episode {completed}")
                for future in ready:
                    rollout_id = pending.pop(future)
                    states, label, end_time, p0, ratio = future.result()
                    if next_id <= episodes:
                        pending[pool.submit(rollout, config["seed"], next_id)] = next_id
                        next_id += 1

                    with torch.no_grad():
                        q1, q2 = critic(torch.from_numpy(states[:1]), initial_action)
                        initial_q = torch.minimum(q1, q2).flatten().tolist()
                    replay.add(states, label)
                    initial.add(states[:1], label)
                    completed += 1
                    total_states += len(states)
                    critic_loss = None
                    if completed % update_interval == 0 and replay.size >= config["replay_memory_min"]:
                        start_states, start_labels = initial.sample(initial_count, rng)
                        other_states, other_labels = replay.sample(batch_size - initial_count, rng)
                        batch = torch.from_numpy(np.concatenate((start_states, other_states)))
                        target = torch.from_numpy(np.concatenate((start_labels, other_labels)))
                        q1, q2 = critic(batch, zero_actions)
                        loss = (torch.nn.functional.mse_loss(q1, target)
                                + torch.nn.functional.mse_loss(q2, target))
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                        critic_loss = loss.item()
                        updates += 1

                    writer.writerow([
                        completed, rollout_id, *states[0].tolist(), *label.astype(int).tolist(),
                        len(states), end_time, p0, ratio, *initial_q,
                        critic_loss, updates,
                    ])
                    episode_scalars = {
                        "reward_angle": label[0], "reward_slip": label[1],
                        "initial_q_angle": initial_q[0], "initial_q_slip": initial_q[1],
                        "states": len(states),
                    }
                    if critic_loss is not None:
                        episode_scalars["critic_loss"] = critic_loss
                    tb.file_writer.add_summary(Summary(value=[
                        Summary.Value(tag=f"episode/{name}", simple_value=value)
                        for name, value in episode_scalars.items()
                    ]), global_step=completed)

                    if completed % config["progress_interval"] == 0 or completed == episodes:
                        handle.flush()
                        elapsed = time.monotonic() - started
                        rate = completed / elapsed
                        tb.add_scalar("training/total_states", total_states, completed)
                        tb.add_scalar("training/critic_updates", updates, completed)
                        tb.add_scalar("training/episodes_per_second", rate, completed)
                        tb.flush()
                        write_status(output, {
                            "status": "running", "episodes": completed,
                            "target_episodes": episodes, "steps": total_states,
                            "updates": updates, "elapsed_seconds": elapsed,
                            "episodes_per_second": rate,
                        })
                        print(f"episodes={completed}/{episodes} steps={total_states} "
                              f"updates={updates} rate={rate:.2f}/s", flush=True)
                    if completed % config["save_freq"] == 0 or completed == episodes:
                        handle.flush()
                        path = output / f"agent-{completed}"
                        temporary = path.with_suffix(".tmp")
                        weights = critic.state_dict()
                        torch.save({
                            "episode": completed, "updates": updates,
                            "critic-weights": weights,
                            "critic-optimizer": optimizer.state_dict(),
                            "hidden-units": config["hidden_units"],
                            "state-names": config["state_names"],
                            "time-state-mode": config["time_state_mode"],
                            "learning-method": METHOD,
                        }, temporary)
                        temporary.replace(path)
                        for name, tensor in weights.items():
                            tb.add_tensor(f"critic/parameters/{name}", tensor, completed)
                            tb.add_histogram(f"critic/distributions/{name}", tensor, completed, bins=30)
                        tb.flush()
    return {"status": "completed", "episodes": completed, "target_episodes": episodes,
            "updates": updates,
            "steps": total_states, "elapsed_seconds": time.monotonic() - started}


def write_status(output, status):
    temporary = output / "progress.tmp"
    temporary.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "progress.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1_800_000)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--log-dir", type=Path,
                        default=ROOT / "logs" / "terminal_return_dt1_1800k_ep5_tb")
    parser.add_argument("--save-freq", type=int, default=100_000)
    parser.add_argument("--progress-interval", type=int, default=1_000)
    args = parser.parse_args()
    for option in ("episodes", "workers", "save_freq", "progress_interval"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")

    from main_training_TD3 import TD3
    from run_td3_physical_initial_p0sd15 import configuration
    import numpy as np
    import torch

    config = configuration()
    del config["updates_per_transition"], config["random_streams"]
    config.update(
        dt=1., episodes=args.episodes, num_workers=args.workers,
        log_dir=str(args.log_dir.resolve()), save_freq=args.save_freq,
        progress_interval=args.progress_interval,
        learning_method=METHOD, initial_replay_size=20_000,
        initial_states_per_batch=16, critic_update_interval_episodes=5,
        tensorboard_log_dir=str(args.log_dir.resolve() / "tensorboard"),
        rollout_seed_scheme="independent scenario and error streams per rollout ID",
        update_actor=False, execution_device="cpu",
        run_command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
    )
    output = args.log_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sources = [
        Path(__file__), PROJECT / "main_training_TD3.py",
        PROJECT / "nominal_input_noisy_simulation.py", PROJECT / "VoltageStabilityExample.jl",
        PROJECT / "agent/TD3_multiCritic32.py", PROJECT / "td3_time.py",
        PROJECT / "run_td3_physical_initial_p0sd15.py",
        PROJECT / "run_td3_nominal_input_p0sd15.py",
        PROJECT / "run_td3_measurement_legacy7_1m.py",
    ]
    (output / "source-sha256.txt").write_text(
        "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in sources),
        encoding="utf-8")
    write_status(output, {"status": "running", "target_episodes": args.episodes})
    print(f"output={output} method={METHOD} episodes={args.episodes} workers={args.workers}", flush=True)
    try:
        status = run_training(config, output, np, torch, TD3.MultiCritic)
    except BaseException as error:
        write_status(output, {"status": "failed", "error": str(error)})
        raise
    write_status(output, status)
    print(f"Completed {status['episodes']} episodes in {status['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
