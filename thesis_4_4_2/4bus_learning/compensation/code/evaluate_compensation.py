"""Evaluate the final compensated model and compare with the nominal-state reference."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

PACKAGE = Path(__file__).resolve().parents[2]
COMPENSATION = PACKAGE / "compensation"
PROJECT = PACKAGE.parents[1]
sys.path.insert(0, str(PACKAGE / "code"))
from evaluate_checkpoints import EVENT_SECONDS, HAZARDS, PLOT_SECONDS, STATE_NAMES
from evaluate_checkpoints import RUNS, digest, forecast, load_grid, read_model

EPISODE = 2_000_000
DURATION = PLOT_SECONDS - EVENT_SECONDS
CHECKPOINT = "case5/logs/horizon_apply_40_20_20_20_step10_2000k/1129_172005/agent-2000000"
GRID = "data/comparison/nominal_initial_grid.npz"
BASELINE = "data/scheduled_horizon/safety_probabilities.npz"
REVISION = "revision_condition_a_cpu/data/scheduled_final_stage_condition_a.npz"
RESULTS = ("generator", "motor", "min_across_hazards")


def checkpoint_config(path, apply):
    config = json.loads(path.with_name("config.json").read_bytes())
    assert path.name == f"agent-{EPISODE}" and config["episodes"] == EPISODE
    assert config["apply_actions"] is apply and config["actions_enabled"]
    assert config["state_names"] == STATE_NAMES
    assert config["time_state_mode"] == "remaining" and config["time_state_divisor"] == 100
    assert config["T_pre"] == EVENT_SECONDS and config["initial_dynamic_state_mode"] == "physical"
    assert config["horizon_stages"][-1] == {"end_time_s": PLOT_SECONDS, "end_episode": EPISODE}
    assert config["reward_mode"] == "mechanism_specific_stop_when_any_unsafe"
    return config


def evaluate_actor_critic(project, path, states, shape):
    config = checkpoint_config(path, apply=True)
    sys.path.insert(0, str(project))
    from agent.TD3_multiCritic32 import Actor, MultiCritic

    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["episode"] == EPISODE and saved["hazards"] == HAZARDS
    assert saved["state-names"] == STATE_NAMES and saved["time-state-mode"] == "remaining"
    assert saved["actions-applied"] and saved["actions-enabled"]
    assert saved["reward-mode"] == config["reward_mode"]
    hidden = saved["hidden-units"]
    actor = Actor(len(STATE_NAMES), 1, config["max_action"], hidden).eval()
    critic = MultiCritic(len(STATE_NAMES), 1, len(HAZARDS), hidden).eval()
    actor.load_state_dict(saved["actor-weights"])
    critic.load_state_dict(saved["critic-weights"])
    with torch.inference_mode():
        state = torch.from_numpy(states)
        action = actor(state)
        twin = torch.stack(critic(state, action)).numpy().transpose(0, 2, 1)
    assert np.isfinite(action.numpy()).all()
    return action.numpy().reshape(shape), twin.reshape(2, 2, *shape)


def cpu_reference(source, project, pm, ratio, grid_sha256):
    folder = source / Path(BASELINE).parent
    with (folder / "checkpoints.csv").open() as stream:
        [entry] = [r for r in csv.DictReader(stream) if int(r["episode"]) == EPISODE]
    assert entry["run"] == RUNS["scheduled_horizon"]
    assert entry["state_grid_sha256"] == grid_sha256
    assert float(entry["action_input"]) == 0 and entry["critic_aggregation"] == "minimum_of_online_twins"
    for key, expected in (("event_s", EVENT_SECONDS), ("evaluation_end_s", PLOT_SECONDS),
                          ("evaluation_duration_s", DURATION)):
        assert float(entry[key]) == expected
    assert digest(project / entry["checkpoint"]) == entry["checkpoint_sha256"]
    with np.load(source / BASELINE) as baseline, np.load(source / REVISION) as revised:
        for data in (baseline, revised):
            np.testing.assert_array_equal(data["pm_mw"], pm)
            np.testing.assert_array_equal(data["nominal_motor_ratio"], ratio)
            assert data["evaluation_duration_s"] == DURATION
        assert baseline["evaluation_end_s"] == PLOT_SECONDS and baseline["action_input"] == 0
        assert baseline["hazards"].tolist() == HAZARDS
        [i] = np.flatnonzero(baseline["episode"] == EPISODE)
        [j] = np.flatnonzero(revised["episode"] == EPISODE)
        np.testing.assert_array_equal(baseline["probability"][i], revised["probability"][j])
        twin = baseline["online_twin"][i]
        np.testing.assert_array_equal(twin.min(axis=0), baseline["probability"][i])
    return entry["checkpoint"], entry["checkpoint_sha256"], twin


def save_estimates(path, pm, ratio, twin, checkpoint, sha256, grid_sha256, action_mode, **extra):
    assert twin.shape == (2, 2, pm.size, ratio.size)
    assert np.isfinite(twin).all() and ((0 <= twin) & (twin <= 1)).all()
    np.savez_compressed(
        path, pm_mw=pm, nominal_motor_ratio=ratio, p0_mw=1500,
        episode=EPISODE, hazards=HAZARDS, online_twin=twin, probability=twin.min(axis=0),
        simulation_start_s=0, event_s=EVENT_SECONDS, evaluation_end_s=PLOT_SECONDS,
        evaluation_duration_s=DURATION, time_state_divisor=100, normalized_time_input=DURATION / 100,
        evaluation_method="A", evaluation_noise="none", aggregation="minimum_of_online_twins",
        action_mode=action_mode, checkpoint=checkpoint, checkpoint_sha256=sha256,
        state_grid_sha256=grid_sha256, **extra,
    )


def compare(compensated_path, baseline_path, output):
    with np.load(compensated_path) as acted, np.load(baseline_path) as zero:
        assert acted["action_mode"] == "actor" and zero["action_mode"] == "zero"
        for key in ("pm_mw", "nominal_motor_ratio", "hazards", "state_grid_sha256", "episode",
                    "event_s", "evaluation_end_s", "evaluation_duration_s", "evaluation_method",
                    "evaluation_noise", "aggregation"):
            np.testing.assert_array_equal(acted[key], zero[key], err_msg=key)
        pm, ratio = acted["pm_mw"], acted["nominal_motor_ratio"]
        action, states, acted_twin = acted["actor_action"], acted["initial_state"], acted["online_twin"]
        q_without, q_with = zero["probability"].astype(float), acted["probability"].astype(float)
        provenance = {key: {"checkpoint": str(f["checkpoint"]), "sha256": str(f["checkpoint_sha256"])}
                      for key, f in (("uncompensated", zero), ("compensated", acted))}
    x, y = np.meshgrid(pm, ratio, indexing="ij")
    columns = {"pm_mw": x.ravel(), "nominal_motor_ratio": y.ravel(), "actor_action": action.ravel()}
    columns.update({f"state_{k}": v for k, v in zip(STATE_NAMES, states.reshape(-1, len(STATE_NAMES)).T)})
    for hazard, twins in zip(RESULTS[:2], acted_twin.transpose(1, 0, 2, 3)):
        for k, values in enumerate(twins, 1):
            columns[f"{hazard}_compensated_critic_{k}"] = values.ravel()
    summary = {"grid_points": x.size, "difference": "compensated minus uncompensated", **provenance}
    unique, counts = np.unique(action, return_counts=True)
    summary["actor"] = dict(minimum=float(action.min()), maximum=float(action.max()),
                           mean=float(action.mean()), std=float(action.std()),
                           distribution=[{"value": float(v), "count": int(n)}
                                         for v, n in zip(unique, counts)])
    for key, before, after in zip(RESULTS, [*q_without, q_without.min(axis=0)],
                                   [*q_with, q_with.min(axis=0)]):
        diff = after - before
        columns.update({f"{key}_uncompensated": before.ravel(), f"{key}_compensated": after.ravel(),
                        f"{key}_difference": diff.ravel()})
        ext = {}
        for name, idx in (("maximum_increase", diff.argmax()), ("maximum_decrease", diff.argmin())):
            ij = np.unravel_index(idx, diff.shape)
            ext[name] = dict(difference=float(diff[ij]), pm_mw=float(x[ij]), ratio=float(y[ij]))
        summary[key] = dict(mean_without=float(before.mean()), mean_with=float(after.mean()),
                            minimum_without=float(before.min()), minimum_with=float(after.min()),
                            mean_difference=float(diff.mean()), mean_absolute_difference=float(abs(diff).mean()),
                            max_absolute_difference=float(abs(diff).max()),
                            increased_points=int((diff > 0).sum()), decreased_points=int((diff < 0).sum()),
                            unchanged_points=int((diff == 0).sum()), **ext)
    with (output / "compensation_comparison_2000k.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
    (output / "comparison_statistics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--source", type=Path, default=PACKAGE)
    parser.add_argument("--output", type=Path, help="Destination data directory")
    parser.add_argument("--uncompensated-checkpoint", type=Path,
                        help="Replace only the uncompensated reference with a completed 2M checkpoint")
    args = parser.parse_args()
    project, source = args.project.resolve(), args.source.resolve()
    replacement = args.uncompensated_checkpoint
    output = (args.output or (PACKAGE / "compensation_gpu_comparison/data" if replacement
                              else COMPENSATION / "data")).resolve()
    if replacement and output == (COMPENSATION / "data").resolve():
        parser.error("Use a separate output directory for a replacement reference.")
    torch.set_num_threads(1)
    grid_path = source / GRID
    pm, ratio, states = load_grid(grid_path)
    grid_sha = digest(grid_path)
    output.mkdir(parents=True, exist_ok=True)
    reference = output / "uncompensated_2000k.npz"
    if replacement:
        checkpoint = replacement.resolve()
        config = checkpoint_config(checkpoint, apply=False)
        critic, _ = read_model(project, checkpoint, config)
        twin = forecast(critic, states).transpose(0, 2, 1).reshape(2, 2, pm.size, ratio.size)
        name, sha = checkpoint.relative_to(project).as_posix(), digest(checkpoint)
        compensated = COMPENSATION / "data/compensated_2000k.npz"
    else:
        name, sha, twin = cpu_reference(source, project, pm, ratio, grid_sha)
        checkpoint = project / CHECKPOINT
        action, acted_twin = evaluate_actor_critic(project, checkpoint, states, (pm.size, ratio.size))
        compensated = output / "compensated_2000k.npz"
        save_estimates(compensated, pm, ratio, acted_twin, CHECKPOINT, digest(checkpoint), grid_sha, "actor",
                       actor_action=action, state_names=STATE_NAMES,
                       initial_state=states.reshape(pm.size, ratio.size, len(STATE_NAMES)))
    save_estimates(reference, pm, ratio, twin, name, sha, grid_sha, "zero",
                   critic_action=np.zeros((pm.size, ratio.size), dtype=np.float32))
    compare(compensated, reference, output)


if __name__ == "__main__":
    main()
