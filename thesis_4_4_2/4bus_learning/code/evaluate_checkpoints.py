"""Evaluate saved checkpoints and tabulate metrics from the same uninterrupted runs."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

PACKAGE = Path(__file__).resolve().parents[1]
PLOT_SECONDS = 390
EVENT_SECONDS = 10
JST = timezone(timedelta(hours=9))
RUNS = {
    "fixed_horizon": "case6/logs/horizon_fixed390_no_apply_step10_2000k_uninterrupted/1207_113412",
    "scheduled_horizon": "case4/logs/horizon_no_apply_40_20_20_20_step10_2000k/1128_122002",
    "fine_scheduled_horizon": "case10/logs/horizon_linear11_400_step10_500k/1214_122344",
    "randomized_horizon": "case9/logs/horizon_normal390_sd100_clip11_400_step10_500k/1211_125708",
}
STATE_GRID = "initial_state_data/initial_states_pm300-450_51_mr0-0p4_51.npz"
STATE_NAMES = ["V4", "Eqp", "Xoxl", "time_remaining", "Pm_pu", "P0_pu", "motor_ratio"]
HAZARDS = ["angle_safe", "slip_safe"]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def original_write_time(path):
    # These original ext4 files have both birth and mtime. Treat copied or
    # edited files as unknown rather than infer a save time from their name.
    birth = int(subprocess.check_output(["stat", "-c", "%W", str(path)]))
    modified = path.stat().st_mtime
    return modified if birth > 0 and 0 <= modified - birth < 5 else None


def timestamp(value):
    return datetime.fromtimestamp(value, JST).isoformat(timespec="milliseconds") if value else ""


def forecast(critic, states):
    result = []
    with torch.inference_mode():
        for batch in torch.from_numpy(states.astype(np.float32, copy=False)).split(65_536):
            zero_action = torch.zeros((len(batch), 1), dtype=batch.dtype)
            result.append(torch.stack(critic(batch, zero_action)).numpy())
    values = np.concatenate(result, axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite Critic estimates")
    return values


def read_model(project, path, config):
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    from agent.TD3_multiCritic32 import MultiCritic

    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["episode"] == int(path.name.removeprefix("agent-"))
    assert saved["hazards"] == HAZARDS
    assert saved["state-names"] == config["state_names"] == STATE_NAMES
    assert saved["time-state-mode"] == config["time_state_mode"] == "remaining"
    assert not saved["actions-applied"]
    model = MultiCritic(len(STATE_NAMES), 1, 2, saved["hidden-units"]).eval()
    model.load_state_dict(saved["critic-weights"])
    return model, saved


def load_grid(path):
    with np.load(path) as grid:
        states = grid["states"].astype(np.float32)
        assert grid["state_names"].tolist() == [*STATE_NAMES[:3], "t", *STATE_NAMES[4:]]
        assert (states[:, 3] == EVENT_SECONDS).all() and (grid["p0_mw"] == 1500).all()
        assert np.array_equal(grid["nominal_motor_ratio"], grid["motor_ratio"])
        assert np.allclose(states[:, 4] * 100, grid["pm_mw"])
        assert np.allclose(states[:, 5] * 100, grid["p0_mw"])
        assert np.allclose(states[:, 6], grid["nominal_motor_ratio"])
        pm, ratio = grid["pm_grid"], grid["motor_ratio_grid"]
        assert np.array_equal(pm, np.linspace(300, 450, 51))
        assert np.array_equal(ratio, np.linspace(0, .4, 51))
        p = np.searchsorted(pm, grid["pm_mw"])
        r = np.searchsorted(ratio, grid["nominal_motor_ratio"])
    order = np.argsort(p * len(ratio) + r)
    assert np.array_equal((p * len(ratio) + r)[order], np.arange(51 * 51))
    states = states[order]
    states[:, 3] = (PLOT_SECONDS - EVENT_SECONDS) / 100
    return pm, ratio, states


def optimizer_steps(saved, key):
    counts = {int(state["step"].item()) for state in saved[key]["state"].values()}
    if not counts:
        return 0
    assert len(counts) == 1
    return counts.pop()


def audit_logs(run, config, out):
    columns = ["episode", "rollout_id", "steps", "updates", "horizon_end_s",
               "initial_applied_action", "angle_safe", "slip_safe", "solver_retries"]
    logs = pd.read_csv(run / "metrics.csv", usecols=columns)
    n = config["episodes"]
    assert np.array_equal(logs.episode.to_numpy(), np.arange(1, n + 1))
    assert np.array_equal(np.sort(logs.rollout_id.to_numpy()), np.arange(1, n + 1))
    assert (logs.initial_applied_action == 0).all()
    stages = config.get("horizon_stages")
    linear = config.get("horizon_linear")
    normal = config.get("horizon_normal")
    assert sum(item is not None for item in (stages, linear, normal)) == 1
    if stages:
        expected = np.repeat([stage["end_time_s"] for stage in stages],
                             np.diff([0, *[stage["end_episode"] for stage in stages]]))
        assert np.array_equal(logs.horizon_end_s, expected)
    elif linear:
        expected = np.maximum(linear["min_s"], linear["max_s"] * logs.rollout_id // n)
        assert np.array_equal(logs.horizon_end_s, expected)
    else:
        raw = np.random.default_rng(config["seed"]).normal(normal["mean_s"], normal["std_s"], size=n)
        expected = np.clip(raw, normal["min_s"], normal["max_s"])
        assert np.allclose(logs.horizon_end_s, expected[logs.rollout_id - 1], atol=1e-12, rtol=0)
        counts = {
            "samples": n,
            "clip_low_count": int(np.count_nonzero(raw <= normal["min_s"])),
            "clip_high_count": int(np.count_nonzero(raw >= normal["max_s"])),
            "clipped_mean_end_s": float(logs.horizon_end_s.mean()),
            "clipped_std_end_s": float(logs.horizon_end_s.std(ddof=0)),
            "min_end_s": normal["min_s"], "max_end_s": normal["max_s"],
            "rng_seed": config["seed"],
        }
        (out / "horizon_sampling.json").write_text(json.dumps(counts, indent=2) + "\n")
    if stages or linear:
        schedule = logs.groupby("horizon_end_s", sort=True).agg(
            first_rollout_id=("rollout_id", "min"), last_rollout_id=("rollout_id", "max"),
            first_completed_episode=("episode", "min"), last_completed_episode=("episode", "max"),
            episodes=("episode", "size"),
        ).reset_index()
        schedule["post_event_duration_s"] = schedule.horizon_end_s - EVENT_SECONDS
        schedule["episode_fraction"] = schedule.episodes / n
        schedule.to_csv(out / "horizon_schedule.csv", index=False)
    return logs


def evaluate(project, data, method, relative, pm, ratio, states, grid_path):
    run = project / relative
    config_path = run / "config.json"
    config = json.loads(config_path.read_bytes())
    assert (config["T_pre"], config["dt"], config["seed"], config["time_state_divisor"]) == (10, 1, 11, 100)
    assert config["apply_actions"] is False and config["actions_enabled"] is True
    assert config["case"] == 1 and not config.get("resume_checkpoint")
    assert config["initial_dynamic_state_mode"] == "physical"
    out = data / method
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_bytes(config_path.read_bytes())
    (out / "run_params.txt").write_bytes((run / "params.txt").read_bytes())
    logs = audit_logs(run, config, out)
    transition_count = logs.steps.cumsum().to_numpy()
    checkpoints = sorted(run.glob("agent-*"), key=lambda p: int(p.name.removeprefix("agent-")))
    event_files = list((run / "tensorboard").glob("events.out.tfevents.*"))
    assert len(event_files) == 1
    start = original_write_time(config_path)
    session_epoch = int(re.search(r"tfevents\.(\d+)\.", event_files[0].name)[1])
    if start is not None:
        assert abs(start - session_epoch) < 5
    metadata = []
    estimates = []
    for path in checkpoints:
        model, saved = read_model(project, path, config)
        episode = saved["episode"]
        critic_steps = saved["updates"]
        optimizer_critic_steps = optimizer_steps(saved, "critic-optimizer")
        actor_steps = optimizer_steps(saved, "actor-optimizer")
        assert critic_steps == logs.updates.iat[episode - 1]
        # Adam uses a float32 step counter on these CPU runs.
        assert optimizer_critic_steps == min(critic_steps, 2**24)
        assert actor_steps == critic_steps // config["policy_freq"]
        twin = forecast(model, states)
        estimates.append(twin.transpose(0, 2, 1).reshape(2, 2, len(pm), len(ratio)))
        write_time = original_write_time(path)
        seconds = write_time - start if write_time is not None and start is not None else None
        metadata.append({
            "method": method, "episode": episode, "seed": config["seed"],
            "experiment": config["experiment"], "run": relative,
            "checkpoint": str(path.relative_to(project)), "checkpoint_sha256": digest(path),
            "event_s": EVENT_SECONDS, "evaluation_end_s": PLOT_SECONDS,
            "evaluation_duration_s": PLOT_SECONDS - EVENT_SECONDS,
            "action_input": 0, "critic_aggregation": "minimum_of_online_twins",
            "training_horizon_at_rollout_s": float(logs.loc[logs.rollout_id == episode, "horizon_end_s"].iloc[0]),
            "elapsed_s": seconds, "elapsed_h": seconds / 3600 if seconds is not None else None,
            "run_start_jst": timestamp(start), "checkpoint_saved_jst": timestamp(write_time),
            "time_source": "Original ext4 config/checkpoint save mtime; birth and TensorBoard run start checked" if seconds is not None else "",
            "cumulative_transitions": transition_count[episode - 1],
            "critic_updates": critic_steps, "actor_updates": actor_steps,
            "critic_optimizer_float_counter": optimizer_critic_steps,
            "evaluation_points": len(states), "state_grid_sha256": digest(grid_path),
        })
    weights = np.stack(estimates)
    probabilities = weights.min(axis=1)
    outside = int(((weights < 0) | (weights > 1)).sum())
    records = pd.DataFrame(metadata)
    assert records.episode.iat[-1] == config["episodes"]
    assert records.elapsed_s.dropna().is_monotonic_increasing
    records.to_csv(out / "checkpoints.csv", index=False)
    np.savez_compressed(out / "safety_probabilities.npz", pm_mw=pm, nominal_motor_ratio=ratio,
                        episode=records.episode.to_numpy(), hazards=np.array(HAZARDS),
                        probability=probabilities, online_twin=weights,
                        evaluation_end_s=PLOT_SECONDS, evaluation_duration_s=PLOT_SECONDS - EVENT_SECONDS,
                        action_input=0, seed=config["seed"])
    delta = np.abs(np.diff(probabilities, axis=0)).mean(axis=(2, 3))
    local = probabilities[:, 1][:, pm >= 420][:, :, ratio <= .10]
    pd.DataFrame({
        "episode": records.episode,
        "nominal_grid_mean_q0": probabilities[:, 0].mean(axis=(1, 2)),
        "nominal_grid_mean_q1": probabilities[:, 1].mean(axis=(1, 2)),
        "mean_abs_grid_change_q0": [np.nan, *delta[:, 0]],
        "mean_abs_grid_change_q1": [np.nan, *delta[:, 1]],
        "diagnostic_region_mean_q1": local.mean(axis=(1, 2)),
    }).to_csv(out / "distribution_changes.csv", index=False)
    print(method, len(metadata), "out_of_unit_range", outside, "bounds",
          float(weights.min()), float(weights.max()), metadata[-1]["elapsed_h"],
          metadata[-1]["cumulative_transitions"], metadata[-1]["critic_updates"],
          metadata[-1]["actor_updates"], flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=PACKAGE / "data")
    args = parser.parse_args()
    torch.set_num_threads(1)
    project = args.project.resolve()
    grid_path = project / STATE_GRID
    pm, ratio, states = load_grid(grid_path)
    comparison = args.data / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    (comparison / "nominal_initial_grid.npz").write_bytes(grid_path.read_bytes())
    all_records = [evaluate(project, args.data, method, relative, pm, ratio, states, grid_path)
                   for method, relative in RUNS.items()]
    pd.concat(all_records).to_csv(comparison / "checkpoint_training_records.csv", index=False)


if __name__ == "__main__":
    main()
