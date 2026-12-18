"""TD3 training with one central learner and parallel Julia rollout workers."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import platform
import queue
import random
import shlex
import sys
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
# JuliaCall must be imported before PyTorch (see PyTorch issue #78829).  With
# the spawn start method this ordering is repeated independently in workers.
from juliacall import Main as jl
import torch
from torch.utils.tensorboard import SummaryWriter

from agent import TD3_multiCritic32 as TD3
from td3_time import encode_time


REWARD_MODE = "mechanism_specific_stop_when_any_unsafe"
MIN_CHECKPOINT_POINTS = 10
STATE_PROFILES = {
    # Four simulator values plus three episode parameters = 7 inputs.
    "legacy7": ["V4", "Eqp", "Xoxl", "t"],
    # Seven simulator values plus three episode parameters = 10 inputs.
    "dynamic10": ["V4", "δ", "ω", "Eqp", "Xoxl", "s", "t"],
}
PROFILE_HIDDEN_UNITS = {"legacy7": [32, 32], "dynamic10": [64, 64]}


def apply_state_profile(config):
    """Set check_params from a named, reproducible observation profile."""
    adjusted = dict(config)
    profile = adjusted.get("state_profile", "legacy7")
    if profile not in STATE_PROFILES:
        raise ValueError(
            f"Unknown state_profile={profile!r}; choose from {tuple(STATE_PROFILES)}")
    adjusted["state_profile"] = profile
    adjusted["check_params"] = list(STATE_PROFILES[profile])
    # Older saved configurations use elapsed simulation time.
    time_mode = adjusted.setdefault("time_state_mode", "elapsed")
    if time_mode not in ("elapsed", "remaining"):
        raise ValueError(f"Unknown time_state_mode: {time_mode!r}")
    state_names = ["time_remaining" if key == "t" and time_mode == "remaining" else key
                   for key in adjusted["check_params"]]
    adjusted["state_names"] = [*state_names, "Pm_pu", "P0_pu", "motor_ratio"]
    units = adjusted.get("hidden_units_override") or PROFILE_HIDDEN_UNITS[profile]
    if len(units) != 2 or any(type(n) is not int or n <= 0 for n in units):
        raise ValueError("hidden_units_override must contain two positive integers")
    adjusted["hidden_units"] = list(units)
    return adjusted


def mechanism_specific_terminal_reward(done, angle_unsafe, slip_unsafe):
    """Return separate angle/slip safety labels at episode termination."""
    if not done:
        return np.zeros(2, dtype=np.float32)
    return np.asarray((not angle_unsafe, not slip_unsafe), dtype=np.float32)


def ensure_minimum_checkpoints(config, minimum=MIN_CHECKPOINT_POINTS):
    """Cap the save interval so a run retains at least about ten snapshots."""
    adjusted = dict(config)
    episodes = int(adjusted["episodes"])
    if episodes < 1 or minimum < 1:
        raise ValueError("episodes and minimum checkpoints must be positive")
    maximum_interval = max(1, episodes // int(minimum))
    requested = int(adjusted.get("save_freq", maximum_interval))
    adjusted["requested_save_freq"] = requested
    adjusted["minimum_checkpoint_points"] = int(minimum)
    adjusted["save_freq"] = min(requested, maximum_interval) \
        if requested > 0 else maximum_interval
    return adjusted


def write_reproduction_params(output, config, entrypoint):
    """Save a human-readable reproduction record beside every run."""
    output = Path(output)
    root = Path(__file__).resolve().parent
    source_paths = [
        root / "main_training_TD3.py",
        root / entrypoint,
        root / "agent/TD3_multiCritic32.py",
        root / "VoltageStabilityExample.jl",
        root / "td3_time.py",
    ]
    if entrypoint.startswith(("case2/", "case3/", "case4/", "case5/", "case6/", "case8/", "case9/", "case10/")):
        source_paths.extend([root / "main_training_TD3_async.py",
                             root / "case1/train_terminal_return.py"])
    if entrypoint.startswith(("case3/", "case4/", "case5/", "case6/", "case8/", "case9/", "case10/")):
        source_paths.append(root / "case2/train_actions.py")
    hashes = []
    if config.get('parameter_mode') == 'nominal_input_noisy_simulation':
        source_paths.extend([root / 'nominal_input_noisy_simulation.py',
                             root / 'run_td3_nominal_input_p0sd15.py'])
        if config.get('initial_dynamic_state_mode') == 'physical':
            source_paths.append(root / 'run_td3_physical_initial_p0sd15.py')
        if config.get('resume_checkpoint'):
            source_paths.append(root / 'resume_td3_physical_initial_2m.py')
    for path in source_paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes.append(f"{digest}  {path.relative_to(root)}")
    command = [sys.executable, str(root / entrypoint)]
    argument_names = {
        "seed": "--seed",
        "resume_checkpoint": "--resume-checkpoint",
        "rollout_seed": "--rollout-seed",
        "episodes": "--episodes", "num_workers": "--num-workers",
        "T": "--T", "actor_learning_rate": "--actor-learning-rate",
        "critic_learning_rate": "--critic-learning-rate",
        "updates_per_transition": "--updates-per-transition",
        "replay_memory_min": "--replay-memory-min",
        "replay_memory_size": "--replay-memory-size",
        "tau": "--tau",
        "minibatch_size": "--minibatch-size",
        "twin_target_mode": "--twin-target-mode",
        "mc_window": "--mc-window", "save_freq": "--save-freq",
        "refresh_frequency": "--refresh-frequency", "log_dir": "--log-dir",
        "state_profile": "--state-profile",
        "time_state_mode": "--time-state-mode",
        "measurement_p0_std": "--measurement-p0-std",
        "measurement_ratio_std": "--measurement-ratio-std",
        "p0_std": "--p0-std",
        "motor_ratio_std": "--motor-ratio-std",
        "parameter_mode": "--parameter-mode",
        "initial_dynamic_state_mode": "--initial-dynamic-state-mode",
    }
    for key, flag in argument_names.items():
        if key in config and config[key] is not None:
            command.extend((flag, str(config[key])))
    if config.get("hidden_units_override"):
        command.extend(["--hidden-units", *map(str, config["hidden_units_override"])])
    if config.get("actions_enabled"):
        command.append("--enable-actions")
    text = "\n".join((
        "TD3 REPRODUCTION PARAMETERS",
        "===========================",
        f"run_directory: {output.resolve()}",
        f"created_at: {datetime.now().astimezone().isoformat()}",
        f"python: {platform.python_version()}",
        f"platform: {platform.platform()}",
        "",
        "REPRODUCTION COMMAND",
        "--------------------",
        shlex.join(config.get("run_command", command)),
        "",
        "REWARD SEMANTICS",
        "----------------",
        "Q0 = angle safety until termination; Q1 = slip safety until termination",
        "delta >= 10 or slip >= 1 terminates immediately",
        "angle-only unsafe=[0,1], slip-only unsafe=[1,0], both unsafe=[0,0], safe horizon=[1,1]",
        "",
        "FULL CONFIGURATION (also stored in config.json)",
        "-----------------------------------------------",
        json.dumps(config, ensure_ascii=False, indent=2, default=str),
        "",
        "SOURCE SHA256",
        "-------------",
        *hashes,
        "",
        "REPRODUCIBILITY NOTE",
        "--------------------",
        "The seed and all parameters are recorded. With asynchronous workers, OS scheduling changes result arrival order, so bitwise-identical results are not guaranteed.",
        "",
    ))
    (output / "params.txt").write_text(text, encoding="utf-8")


class SolverConvergenceError(RuntimeError):
    """The current physical scenario must be discarded and sampled again."""


class JuliaEnv:
    """Pickle-friendly Julia environment; each worker owns one instance."""
    def __init__(self, cases=1, check_key=None, act_key=None, dt=1, T=150,
                 T_pre=10, model_dir=None, seed=None, pm_min=300, pm_max=450,
                 motor_ratio_min=0, motor_ratio_max=0.4, p0_mean=1500,
                 p0_std=50, motor_ratio_std=0.05,
                 motor_ratio_clip_min=0, motor_ratio_clip_max=0.4,
                 angle_limit=10.0, slip_limit=1.0,
                 time_state_divisor=100.0,
                 initialization_max_retries=100,
                 julia_project=None, measurement_p0_std=0., measurement_ratio_std=0.,
                 time_state_mode="remaining", check_solver=False):
        self.case = int(cases)
        self.key = list(check_key or ["V4"])
        self.a_key = list(act_key or ["V3o"])
        self.dt, self.T, self.T_pre = float(dt), float(T), float(T_pre)
        self.check_solver = check_solver
        self.actions, self.print_init = {}, 0
        self.rng = np.random.default_rng(seed)
        self.measurement_rng = np.random.default_rng(None if seed is None else seed + 1000000000)
        self.measurement_p0_std = float(measurement_p0_std)
        self.measurement_ratio_std = float(measurement_ratio_std)
        if min(self.measurement_p0_std, self.measurement_ratio_std) < 0:
            raise ValueError('Measurement noise SD must be nonnegative')
        self.pm_min, self.pm_max = float(pm_min), float(pm_max)
        self.motor_ratio_min = float(motor_ratio_min)
        self.motor_ratio_max = float(motor_ratio_max)
        self.p0_mean, self.p0_std = float(p0_mean), float(p0_std)
        self.motor_ratio_std = float(motor_ratio_std)
        self.motor_ratio_clip_min = float(motor_ratio_clip_min)
        self.motor_ratio_clip_max = float(motor_ratio_clip_max)
        self.angle_limit, self.slip_limit = float(angle_limit), float(slip_limit)
        self.initialization_max_retries = int(initialization_max_retries)
        self.initialization_retries_total = 0
        self.initialization_retries_last = 0
        self.time_state_mode = time_state_mode
        self.time_state_divisor = float(time_state_divisor)
        if self.time_state_divisor <= 0:
            raise ValueError("time_state_divisor must be positive")
        self.angle_unsafe = self.slip_unsafe = False
        name = "VoltageStabilityExample.jl" if self.case == 1 else \
               f"VoltageStabilityExample_case{self.case}.jl"
        path = Path(model_dir or Path(__file__).resolve().parent) / name
        if not path.is_file():
            raise FileNotFoundError(f"Julia model was not found: {path}")
        project = Path(julia_project) if julia_project else (
            Path(__file__).resolve().parent / "julia_env")
        if not (project / "Project.toml").is_file():
            raise FileNotFoundError(f"Julia project was not found: {project}")
        # Spawned Python processes do not reliably inherit Julia's active
        # project. Activate the dependency environment in every worker.
        jl.seval("import Pkg")
        jl.Pkg.activate(str(project))
        jl.include(str(path))
        jl.seval("using .VoltageStabilityExample")
        self.VSE = jl.VoltageStabilityExample

    def reset(self):
        if self.case not in (1, 2):
            raise ValueError(f"Unsupported case: {self.case}")
        self.initialization_retries_last = 0
        for attempt in range(self.initialization_max_retries + 1):
            p = self.VSE.CaseParams()
            self.pm_mw = self.rng.uniform(self.pm_min, self.pm_max)
            self.nominal_motor_ratio = self.rng.uniform(
                self.motor_ratio_min, self.motor_ratio_max)
            self.p0_mw = self.p0_mean + self.rng.normal(0.0, self.p0_std)
            noisy_ratio = self.nominal_motor_ratio + self.rng.normal(
                0.0, self.motor_ratio_std)
            self.motor_ratio = float(np.clip(
                noisy_ratio, self.motor_ratio_clip_min,
                self.motor_ratio_clip_max))
            p.gen.Pm = self.pm_mw / p.gen.Sbase_sys
            p.load.P0 = self.p0_mw / p.gen.Sbase_sys * (1.0 - self.motor_ratio)
            p.load.Q0 = 0.5 * p.load.P0
            p.load.α, p.load.β = 2.0, 2.0
            p.load.Bs3 = 6.0 + 0.822 * self.motor_ratio / 0.4
            p.motor.TM = self.p0_mw * self.motor_ratio / p.gen.Sbase_sys
            p.P3, p.Q3 = p.load.P0 + p.motor.TM, 150 / p.gen.Sbase_sys
            try:
                self.env = self.VSE.SimEnv(p)
                break
            except Exception as exc:
                message = "Nonlinear solver for equilibrium point did not converge"
                if message not in str(exc) or attempt >= self.initialization_max_retries:
                    raise
                self.initialization_retries_last += 1
                self.initialization_retries_total += 1
        state = self.VSE.reset(self.env, verbose=self.print_init == 0)
        self.print_init += 1
        state = self._integrate(self.env, self.T_pre)
        self.env.p.line.X14 *= 2
        self.angle_unsafe = self.slip_unsafe = False
        return self._state(state)

    def _integrate(self, env, duration, **kwargs):
        if not self.check_solver:
            return self.VSE.step(env, Δt=duration, **kwargs)
        try:
            return self.VSE.step(env, Δt=duration, check_solver=True, **kwargs)
        except Exception as error:
            message = str(error)
            if "DAE integration failed:" not in message:
                raise
            raise SolverConvergenceError(message.splitlines()[0]) from error

    def step(self, action):
        values = np.asarray(action, dtype=np.float32).reshape(-1)
        if values.size != len(self.a_key):
            raise ValueError(f"Expected {len(self.a_key)} actions, got {values.size}")
        for key, value in zip(self.a_key, values):
            self.actions[key] = float(value)
        # Use dt=3 s normally and shorten only the final step so that the
        # trajectory terminates exactly at T instead of overshooting it.
        step_dt = min(self.dt, max(0.0, self.T - float(self.env.t)))
        state = self._integrate(self.env, step_dt, action=self.actions)
        self.angle_unsafe |= bool(state["δ"] >= self.angle_limit)
        self.slip_unsafe |= bool(state["s"] >= self.slip_limit)
        unsafe = self.angle_unsafe or self.slip_unsafe
        # Stop as soon as either condition is unsafe, while retaining separate
        # terminal labels for the two physical mechanisms.
        done = bool(self.T <= state["t"] or unsafe)
        reward = mechanism_specific_terminal_reward(
            done, self.angle_unsafe, self.slip_unsafe)
        return self._state(state), reward, done

    def _state_values(self, state):
        return [
            encode_time(state[key], self.time_state_mode, self.time_state_divisor, self.T)
            if key == "t" else state[key]
            for key in self.key
        ]

    def _state(self, state):
        values = self._state_values(state)
        # MW values are converted to the model's 100-MVA per-unit base.
        values.extend((self.pm_mw / 100.0, self.p0_mw / 100.0,
                       self.motor_ratio))
        self.true_observation = np.nan_to_num(np.asarray(values, dtype=np.float32))
        observation = self.true_observation.copy()
        if self.measurement_p0_std:
            observation[-2] += self.measurement_rng.normal(0., self.measurement_p0_std) / 100.
        if self.measurement_ratio_std:
            observation[-1] = np.clip(observation[-1] + self.measurement_rng.normal(
                0., self.measurement_ratio_std), 0., .4)
        return observation

    def episode_info(self):
        return dict(pm_mw=self.pm_mw, p0_mw=self.p0_mw,
                    nominal_motor_ratio=self.nominal_motor_ratio,
                    motor_ratio=self.motor_ratio,
                    initialization_retries=self.initialization_retries_last,
                    angle_unsafe=self.angle_unsafe,
                    slip_unsafe=self.slip_unsafe)


# Preserve the old public class name.
julia_env = JuliaEnv


def _collect_trajectory(env, select_action, warmup_remaining, apply_actions=True):
    state = env.reset()
    initial_true_state = env.true_observation.copy()
    trajectory = []
    reward_sum = np.zeros(2, dtype=np.float32)
    warmup_actions = 0
    done = False
    zero_action = None if apply_actions else np.zeros(len(env.a_key), dtype=np.float32)
    try:
        while not done:
            warmup = False
            if warmup_remaining is not None and warmup_remaining.get_obj().value > 0:
                with warmup_remaining.get_lock():
                    if warmup_remaining.value > 0:
                        warmup_remaining.value -= 1
                        warmup = True
                        warmup_actions += 1
            action = select_action(state, warmup)
            next_state, reward, done = env.step(action if apply_actions else zero_action)
            trajectory.append((state, action.astype(np.float32), next_state, reward, done))
            state, reward_sum = next_state, reward_sum + reward
    except SolverConvergenceError:
        if warmup_actions:
            with warmup_remaining.get_lock():
                warmup_remaining.value += warmup_actions
        raise
    return trajectory, reward_sum, initial_true_state, warmup_actions


def _rollout_worker(worker_id, commands, results, env_kwargs, state_dim,
                    action_dim, max_action, exploration_noise, seed,
                    actions_enabled, action_settings=None, warmup_remaining=None,
                    solver_max_retries=0, apply_actions=True):
    """Receive actor weights and return complete trajectories."""
    try:
        worker_seed = seed + 10_000 * (worker_id + 1)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        torch.set_num_threads(1)
        rng = np.random.default_rng(worker_seed)
        env_kwargs = dict(env_kwargs)
        parameter_mode = env_kwargs.pop('parameter_mode', 'observed_noise')
        env_class = JuliaEnv
        if parameter_mode == 'nominal_input_noisy_simulation':
            from nominal_input_noisy_simulation import NominalInputNoisySimulationEnv
            env_class = NominalInputNoisySimulationEnv
        elif parameter_mode != 'observed_noise':
            raise ValueError(f'Unknown parameter mode: {parameter_mode}')
        env = env_class(**env_kwargs, seed=worker_seed)
        noise_mean, noise_std = 0., max_action * exploration_noise
        clip_low, clip_high = -max_action, max_action
        if action_settings is not None:
            ltc = env.VSE.LTCParams()
            ltc_settings = action_settings["ltc"]
            if (ltc.V3o, ltc.V3o_min, ltc.V3o_max) != tuple(
                ltc_settings[key] for key in ("V3o_initial_pu", "V3o_min_pu", "V3o_max_pu")
            ):
                raise ValueError("Action settings do not match the Julia model's LTC limits")
            noise_mean = action_settings["policy_noise_mean"]
            noise_std = action_settings["policy_noise_std"]
            clip_low, clip_high = action_settings["exploration"]["policy_action_clip"]
        actor = None
        while True:
            command = commands.get()
            if command is None:
                return
            episode, weights, random_policy, *horizon = command
            if horizon:
                env.T = horizon[0]
            if actor is None:
                actor = TD3.Actor(state_dim, action_dim, max_action,
                                 (weights['l1.weight'].shape[0], weights['l2.weight'].shape[0])).cpu().eval()
            if action_settings is not None:
                weights = {name: torch.from_numpy(value) for name, value in weights.items()}
            actor.load_state_dict(weights)

            def select_action(state, warmup):
                if not actions_enabled:
                    return np.zeros(action_dim, dtype=np.float32)
                if warmup:
                    return rng.random(action_dim, dtype=np.float32)
                if action_settings is None and random_policy:
                    return rng.uniform(-max_action, max_action, action_dim)
                with torch.no_grad():
                    action = actor(torch.from_numpy(state).unsqueeze(0))[0].numpy()
                action += rng.normal(noise_mean, noise_std, action_dim)
                return np.clip(action, clip_low, clip_high)

            for attempt in range(solver_max_retries + 1):
                if action_settings is not None:
                    # An additional seed component changes all draws only after a failed attempt.
                    components = [seed, episode] if attempt == 0 else [seed, episode, attempt]
                    streams = np.random.SeedSequence(components).spawn(3)
                    env.rng, env.measurement_rng, rng = map(np.random.default_rng, streams)
                try:
                    trajectory, reward_sum, initial_true_state, warmup_actions = _collect_trajectory(
                        env, select_action, warmup_remaining, apply_actions)
                    break
                except SolverConvergenceError as error:
                    print(f"Solver failure rollout={episode}, attempt={attempt + 1}, "
                          f"T={env.T:g}, Pm={env.pm_mw:g}, ratio={env.nominal_motor_ratio:g}: "
                          f"{error}", flush=True)
                    if attempt == solver_max_retries:
                        raise RuntimeError(f"Solver retries exhausted for rollout {episode}") from error
            result = dict(worker=worker_id, episode=episode,
                          transitions=trajectory, reward=reward_sum.tolist(),
                          initial_true_state=initial_true_state.tolist(),
                          end_time=float(env.env.t), **env.episode_info())
            if action_settings is not None:
                result.update(warmup_actions=warmup_actions, final_v3o=float(env.env.p.ltc.V3o))
            if horizon:
                result.update(horizon_end=float(env.T), solver_retries=attempt)
            results.put(result)
    except BaseException:
        results.put(dict(worker=worker_id, error=traceback.format_exc()))


def _actor_weights(agent, as_arrays=False):
    snapshot = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
    # Array snapshots use the queue directly, without PyTorch's side-channel socket.
    if as_arrays:
        return {name: tensor.numpy() for name, tensor in snapshot.items()}
    return snapshot


def _wilson_interval(successes, samples, z=1.959963984540054):
    """Return a binomial proportion and its two-sided Wilson interval."""
    if samples == 0:
        return float("nan"), float("nan"), float("nan")
    probability = successes / samples
    denominator = 1.0 + z * z / samples
    center = (probability + z * z / (2.0 * samples)) / denominator
    half_width = z * np.sqrt(
        probability * (1.0 - probability) / samples
        + z * z / (4.0 * samples * samples)) / denominator
    return probability, max(0.0, center - half_width), min(1.0, center + half_width)


def train_parallel(config):
    """Run synchronous rollout cycles and update only the central learner."""
    config = apply_state_profile(config)
    config = ensure_minimum_checkpoints(config)
    if int(config["num_workers"]) < 1:
        raise ValueError("num_workers must be at least 1")
    if int(config["episodes"]) < 1:
        raise ValueError("episodes must be at least 1")
    if float(config["updates_per_transition"]) < 0:
        raise ValueError("updates_per_transition must not be negative")
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    state_dim = len(config["check_params"]) + 3
    action_dim = len(config["act_key"])
    max_action = float(config["max_action"])
    agent = TD3.Agent(
        state_dim, action_dim, max_action, n_rewards=2,
        ACTOR_LEARN_RATE=config["actor_learning_rate"],
        CRITIC_LEARN_RATE=config["critic_learning_rate"],
        DISCOUNT=config["discount"], REPLAY_MEMORY_SIZE=config["replay_memory_size"],
        REPLAY_MEMORY_MIN=config["replay_memory_min"],
        MINIBATCH_SIZE=config["minibatch_size"],
        EXPL_NOLISE=config["exploration_noise"], TAU=config["tau"],
        POLICY_NOISE=config["policy_noise"], NOISE_CLIP=config["noise_clip"],
        POLICY_FREQ=config["policy_freq"],
        TWIN_TARGET_MODE=config.get("twin_target_mode", "min"),
        HIDDEN_UNITS=config["hidden_units"])

    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    output = Path(config["log_dir"]) / timestamp
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics = output / "metrics.csv"
    with metrics.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(("episode", "worker", "reward_angle_safe",
                                "reward_slip_safe", "end_time",
                                "pm_mw", "p0_mw", "nominal_motor_ratio",
                                "motor_ratio", "angle_unsafe", "slip_unsafe",
                                "replay_size", "updates"))
    mc_metrics = output / "monte_carlo_safety.csv"
    with mc_metrics.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(("episode", "samples_used", "angle_safe_samples",
                                "angle_safe_probability", "angle_ci95_low",
                                "angle_ci95_high", "slip_safe_samples",
                                "slip_safe_probability", "slip_ci95_low",
                                "slip_ci95_high",
                                "actions_enabled", "estimator"))
    tb = SummaryWriter(log_dir=str(output))

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    command_queues = [ctx.Queue(maxsize=1) for _ in range(config["num_workers"])]
    env_kwargs = dict(cases=config["case"], check_key=config["check_params"],
                      act_key=config["act_key"], dt=config["dt"], T=config["T"],
                      T_pre=config["T_pre"], model_dir=str(Path(__file__).parent.resolve()),
                      pm_min=config["pm_min"], pm_max=config["pm_max"],
                      motor_ratio_min=config["motor_ratio_min"],
                      motor_ratio_max=config["motor_ratio_max"],
                      p0_mean=config["p0_mean"], p0_std=config["p0_std"],
                      motor_ratio_std=config["motor_ratio_std"],
                      angle_limit=config["angle_limit"],
                      slip_limit=config["slip_limit"],
                      time_state_divisor=config["time_state_divisor"],
                      time_state_mode=config["time_state_mode"])
    workers = [ctx.Process(
        target=_rollout_worker,
        args=(i, command_queues[i], result_queue, env_kwargs, state_dim, action_dim,
              max_action, config["exploration_noise"], seed,
              config["actions_enabled"]),
        name=f"td3-worker-{i}", daemon=True) for i in range(config["num_workers"])]
    for process in workers:
        process.start()

    completed = updates = 0
    rewards = []
    initial_angle_history, initial_slip_history = [], []
    # With zero action the sampling law is stationary, so all episodes are
    # valid Monte Carlo samples. If actions are later enabled, retain only a
    # recent window because the learned policy changes during training.
    mc_samples = (deque(maxlen=int(config["mc_window"]))
                  if config["actions_enabled"] else [])
    mc_estimator = "rolling" if config["actions_enabled"] else "cumulative"
    try:
        while completed < config["episodes"]:
            count = min(config["num_workers"], config["episodes"] - completed)
            weights = _actor_weights(agent)
            random_policy = len(agent.replay_memory) < config["replay_memory_min"]
            for i in range(count):
                command_queues[i].put((completed + i + 1, weights, random_policy))
            batch = []
            for _ in range(count):
                try:
                    result = result_queue.get(timeout=config["worker_timeout"])
                except queue.Empty as exc:
                    dead = [p.name for p in workers if not p.is_alive()]
                    raise RuntimeError(f"Worker timeout; stopped={dead}") from exc
                if "error" in result:
                    raise RuntimeError(f"Worker {result['worker']} failed:\n{result['error']}")
                batch.append(result)

            transition_count = 0
            for result in sorted(batch, key=lambda x: x["episode"]):
                initial_state, initial_action = result["transitions"][0][:2]
                critic_device = next(agent.critic.parameters()).device
                with torch.no_grad():
                    twin_a, twin_b = agent.critic(
                        torch.as_tensor(initial_state, dtype=torch.float32,
                                        device=critic_device).unsqueeze(0),
                        torch.as_tensor(initial_action, dtype=torch.float32,
                                        device=critic_device).reshape(1, -1))
                mechanism_q = torch.minimum(twin_a, twin_b).squeeze(0).cpu().numpy()
                angle_q, slip_q = float(mechanism_q[0]), float(mechanism_q[1])
                initial_angle_history.append(angle_q)
                initial_slip_history.append(slip_q)
                for transition in result["transitions"]:
                    agent.replay_memory.add(*transition)
                transition_count += len(result["transitions"])
                completed += 1
                reward = np.asarray(result["reward"], dtype=np.float32)
                rewards.append(reward)
                mc_samples.append((int(reward[0] > 0.5), int(reward[1] > 0.5)))
                tb.add_scalar("Episode Reward/angle safe", reward[0], completed)
                tb.add_scalar("Episode Reward/slip safe", reward[1], completed)
                tb.add_scalar("end time", result["end_time"], completed)
                tb.add_scalar("Episode Q0/angle safe", angle_q, completed)
                tb.add_scalar("Episode Q1/slip safe", slip_q, completed)
                tb.add_scalar("Episode Q/min mechanism", min(angle_q, slip_q), completed)
                tb.add_scalar("Episode Q/mechanism gap", abs(angle_q - slip_q), completed)
                with metrics.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow((completed, result["worker"], reward[0],
                                            reward[1], result["end_time"], result["pm_mw"],
                                            result["p0_mw"], result["nominal_motor_ratio"],
                                            result["motor_ratio"], result["angle_unsafe"],
                                            result["slip_unsafe"],
                                            len(agent.replay_memory), updates))

            warm = max(config["replay_memory_min"], config["minibatch_size"])
            update_metrics = []
            if len(agent.replay_memory) >= warm:
                n_updates = max(0, round(
                    transition_count * config["updates_per_transition"]))
                for _ in range(n_updates):
                    if config["actions_enabled"]:
                        update_metrics.append(agent.update_step())
                    else:
                        update_metrics.append(agent.update_step(
                            fixed_action=0.0, update_actor=False))
                updates += n_updates
            if update_metrics:
                tb.add_scalar("Learner/critic loss", np.mean([
                    item["critic_loss"] for item in update_metrics]), completed)
                actor_losses = [item["actor_loss"] for item in update_metrics
                                if item["actor_loss"] is not None]
                if actor_losses:
                    tb.add_scalar("Learner/actor loss",
                                  np.mean(actor_losses), completed)
            tb.add_scalar("Learner/replay size", len(agent.replay_memory), completed)
            tb.add_scalar("Learner/updates", updates, completed)
            q_angle_mean100 = float(np.mean(initial_angle_history[-100:]))
            q_slip_mean100 = float(np.mean(initial_slip_history[-100:]))
            reward_mean100 = np.mean(np.asarray(rewards[-100:]), axis=0)
            tb.add_scalar("Calibration/Q0 angle mean100", q_angle_mean100, completed)
            tb.add_scalar("Calibration/Q1 slip mean100", q_slip_mean100, completed)
            tb.add_scalar("Calibration/reward angle mean100", reward_mean100[0], completed)
            tb.add_scalar("Calibration/reward slip mean100", reward_mean100[1], completed)
            angle_probability, angle_low, angle_high = _wilson_interval(
                sum(x[0] for x in mc_samples), len(mc_samples))
            slip_probability, slip_low, slip_high = _wilson_interval(
                sum(x[1] for x in mc_samples), len(mc_samples))
            tb.add_scalar("MonteCarlo/angle safety probability", angle_probability, completed)
            tb.add_scalar("MonteCarlo/slip safety probability", slip_probability, completed)
            tb.flush()
            with mc_metrics.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow((
                    completed, len(mc_samples), sum(x[0] for x in mc_samples),
                    angle_probability, angle_low, angle_high,
                    sum(x[1] for x in mc_samples), slip_probability, slip_low,
                    slip_high, config["actions_enabled"], mc_estimator))
            if completed % config["progress_interval"] < count:
                print(f"episodes={completed}/{config['episodes']} "
                      f"reward100=({reward_mean100[0]:.3f},{reward_mean100[1]:.3f}) "
                      f"MC-safe=({angle_probability:.3f},{slip_probability:.3f}) "
                      f"replay={len(agent.replay_memory)} updates={updates}")
            freq = config["save_freq"]
            if freq > 0 and (completed % freq < count or completed == config["episodes"]):
                torch.save({"episode": completed, "actor-weights": agent.actor.state_dict(),
                            "critic-weights": agent.critic.state_dict(),
                            "actor-target-weights": agent.actor_target.state_dict(),
                            "critic-target-weights": agent.critic_target.state_dict(),
                            "actor-optimizer": agent.actor_optimizer.state_dict(),
                            "critic-optimizer": agent.critic_optimizer.state_dict(),
                            "updates": updates,
                            "hazards": ["angle_safe", "slip_safe"],
                            "reward-mode": config["reward_mode"],
                            "time-state-mode": config["time_state_mode"],
                            "actions-enabled": config["actions_enabled"]},
                           output / f"agent-{completed}")
    finally:
        for commands in command_queues:
            try: commands.put_nowait(None)
            except queue.Full: pass
        for process in workers:
            process.join(timeout=10)
            if process.is_alive(): process.terminate(); process.join()
        tb.close()
    return str(output), timestamp


def default_config():
    return dict(seed=1, episodes=150000, num_workers=4, case=1,
                reward_mode=REWARD_MODE,
                state_profile="legacy7",
                time_state_divisor=100.0, time_state_mode="remaining",
                check_params=["V4", "Eqp", "Xoxl", "t"], act_key=["ΔV3o"],
                dt=3.0, T_pre=10.0, T=390.0, max_action=1.0,
                actor_learning_rate=1e-5, critic_learning_rate=1e-5, discount=1.0,
                replay_memory_size=10000, replay_memory_min=2000, minibatch_size=32,
                actions_enabled=False, exploration_noise=0.1,
                pm_min=300.0, pm_max=450.0,
                motor_ratio_min=0.0, motor_ratio_max=0.4,
                p0_mean=1500.0, p0_std=50.0, motor_ratio_std=0.05,
                angle_limit=10.0, slip_limit=1.0,
                initialization_max_retries=100,
                tau=0.005, policy_noise=0.2,
                noise_clip=0.5, policy_freq=4, updates_per_transition=0.1,
                twin_target_mode="min",
                mc_window=100,
                save_freq=2000, progress_interval=20, worker_timeout=1800.0,
                log_dir="logs/TD3/case1/parallel")


def TD3_training(seed, T, critic_learn_rate=1e-3, actor_learn_rate=1e-3,
                 episodes=10001, num_workers=4):
    """Backward-compatible wrapper for existing callers."""
    config = default_config()
    config.update(seed=seed, T=float(T), critic_learning_rate=critic_learn_rate,
                  actor_learning_rate=actor_learn_rate, episodes=episodes,
                  num_workers=num_workers)
    return train_parallel(config)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--p0-std', type=float, default=50.)
    p.add_argument('--motor-ratio-std', type=float, default=.05)
    p.add_argument('--replay-memory-size', type=int, default=10000)
    p.add_argument('--tau', type=float, default=.005)
    p.add_argument('--hidden-units', dest='hidden_units_override', type=int, nargs=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--episodes", type=int, default=150000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--T", type=float, default=390.0)
    p.add_argument("--time-state-mode", choices=("remaining", "elapsed"), default="remaining")
    p.add_argument("--actor-learning-rate", type=float, default=1e-5)
    p.add_argument("--critic-learning-rate", type=float, default=1e-5)
    p.add_argument("--updates-per-transition", type=float, default=0.1)
    p.add_argument("--replay-memory-min", type=int, default=2000)
    p.add_argument("--enable-actions", action="store_true", dest="actions_enabled",
                   help="Apply TD3 actor actions (default: always apply zero)")
    p.add_argument("--mc-window", type=int, default=100,
                   help="Number of recent TD3 rollout episodes used by Monte Carlo")
    p.add_argument("--save-freq", type=int, default=2000)
    p.add_argument("--state-profile", choices=("legacy7", "dynamic10"),
                   default="legacy7")
    p.add_argument("--log-dir", default="logs/TD3/case1/parallel")
    return p.parse_args()


if __name__ == "__main__":
    mp.freeze_support()
    args = parse_args()
    config = default_config(); config.update(vars(args))
    output_dir, _ = train_parallel(config)
    print(f"Training completed: {output_dir}")
