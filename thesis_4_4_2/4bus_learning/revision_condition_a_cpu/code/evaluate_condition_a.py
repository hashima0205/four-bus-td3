"""Compare the saved nominal-state Critic outputs with the independent MC grid."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REVISION = Path(__file__).resolve().parents[1]
PARENT = REVISION.parent
sys.path.insert(0, str(PARENT / "code"))

from plot_config import METHODS

EXPECTED_EPISODES = {
    "fixed_horizon": np.arange(100_000, 2_000_001, 100_000),
    "scheduled_horizon": np.arange(100_000, 2_000_001, 100_000),
    "fine_scheduled_horizon": np.arange(50_000, 500_001, 50_000),
    "randomized_horizon": np.arange(50_000, 500_001, 50_000),
}
FINAL_PHASE = EXPECTED_EPISODES["scheduled_horizon"][-6:]
HAZARDS = ("generator", "motor")
THRESHOLDS = (.025, .05, .075, .10, .15)


def load_saved(source, records, method, pm, ratio):
    path = source / "validation/critic_evaluation" / f"{method}_evaluation_a.npz"
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["pm_mw"], pm)
        np.testing.assert_array_equal(saved["nominal_motor_ratio"], ratio)
        action = saved["action"].tolist().index("zero")
        aggregation = saved["aggregation"].tolist().index("minimum")
        q = saved["output"][:, action, aggregation]
        episodes = saved["episode"]
    series = records[records.method.eq(method)].sort_values("episode").copy()
    np.testing.assert_array_equal(episodes, series.episode)
    return series, q


def evaluate_new_schedule(source, output, project, run, pm, ratio):
    """Evaluate only the replacement schedule, once its entire run is saved."""
    if not (run / "agent-2000000").is_file():
        raise ValueError("The replacement run must have a saved 2,000,000-episode checkpoint.")
    baseline_file = source / "data/scheduled_horizon/run_config.json"
    baseline = json.loads(baseline_file.read_bytes())
    replacement = json.loads((run / "config.json").read_bytes())
    operational = {"entrypoint", "log_dir", "run_command", "baseline_config",
                   "learner_device", "gpu_name", "torch_version", "torch_cuda_version"}
    changes = sorted(k for k in baseline.keys() | replacement.keys()
                     if k not in operational and baseline.get(k) != replacement.get(k))
    if changes:
        raise ValueError(f"Comparison settings differ: {', '.join(changes)}")

    import torch
    from evaluate_checkpoints import evaluate, load_grid

    torch.set_num_threads(1)
    relative = run.relative_to(project).as_posix()
    nominal_file = source / "data/comparison/nominal_initial_grid.npz"
    grid_pm, grid_ratio, states = load_grid(nominal_file)
    np.testing.assert_array_equal(grid_pm, pm)
    np.testing.assert_array_equal(grid_ratio, ratio)
    replacement_data = output / "data/scheduled_run"
    rows = evaluate(project, replacement_data, "scheduled_horizon", relative, pm, ratio,
                    states, nominal_file)
    rows = rows.rename(columns={"run": "source_run"})
    rows["run_id"] = run.name
    rows["storage_devices"] = replacement.get("learner_device", "")
    with np.load(replacement_data / "scheduled_horizon/safety_probabilities.npz") as evaluated:
        q = evaluated["probability"]
    return rows, q, replacement["horizon_stages"]


def threshold_table(frame):
    rows = []
    for method, data in frame.groupby("method", sort=False):
        data = data.sort_values("episode")
        joint = data[[f"mae_{h}" for h in HAZARDS]].max(axis=1)
        for level in THRESHOLDS:
            hits = data[joint.le(level)]
            result = dict(method=method, threshold=level, reached=not hits.empty)
            if len(hits):
                first = hits.iloc[0]
                result.update(
                    episode=int(first.episode), elapsed_h=float(first.elapsed_h),
                    critic_updates=int(first.critic_updates),
                    cumulative_transitions=int(first.cumulative_transitions),
                    later_exceeded=bool(joint[data.episode.gt(first.episode)].gt(level).any()),
                )
            rows.append(result)
    return pd.DataFrame(rows)


def evaluate_revision(source, output, project, scheduled_run):
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    with np.load(source / "data/monte_carlo/independent_monte_carlo_grid.npz") as mc:
        pm, ratio = mc["pm_mw"], mc["nominal_motor_ratio"]
        count = mc["count"]
        reference = mc["probability"]
        assert count.shape == (51, 51) and np.all(count == 200)
        assert mc["eligible"].all()
        assert reference.shape == (2, 51, 51)
        assert np.isfinite(reference).all()
    records = pd.read_csv(source / "validation/critic_evaluation/checkpoint_index.csv")
    method_b = pd.read_csv(source / "data/comparison/independent_mc_mae_primary.csv")
    method_b = method_b[method_b.method.isin(METHODS)].copy()
    assert method_b.action.eq("zero").all() and method_b.aggregation.eq("minimum").all()
    baseline = json.loads((source / "data/scheduled_horizon/run_config.json").read_bytes())
    stages = baseline["horizon_stages"]
    comparisons = []
    for method in METHODS:
        if method == "scheduled_horizon" and scheduled_run:
            rows, q, stages = evaluate_new_schedule(source, output, project, scheduled_run, pm, ratio)
        else:
            rows, q = load_saved(source, records, method, pm, ratio)
        np.testing.assert_array_equal(rows.episode, EXPECTED_EPISODES[method])
        assert q.shape == (len(rows), 2, 51, 51) and rows.elapsed_h.notna().all()
        assert np.isfinite(q).all() and ((0 <= q) & (q <= 1)).all()
        # Every grid point has the same weight for each of the two hazards.
        rows[[f"mae_{h}" for h in HAZARDS]] = np.abs(q - reference).mean(axis=(2, 3))
        rows = rows.assign(evaluation_method="A", action="zero", aggregation="minimum",
                           evaluation_duration_s=380, cells=int(count.size), valid_trials=int(count.sum()))
        if method == "scheduled_horizon":
            selected = rows.episode.isin(FINAL_PHASE).to_numpy()
            bounds = [stage["end_episode"] for stage in stages]
            horizon = np.asarray([stage["end_time_s"] for stage in stages])
            rows["training_end_s_at_checkpoint"] = horizon[np.searchsorted(bounds, rows.episode)]
            np.savez_compressed(data / "scheduled_final_stage_condition_a.npz", pm_mw=pm,
                                nominal_motor_ratio=ratio, episode=rows.episode[selected].to_numpy(),
                                probability=q[selected], evaluation_duration_s=380)
            rows.loc[selected, ["episode", "training_end_s_at_checkpoint", "mae_generator",
                                "mae_motor", "elapsed_h", "critic_updates", "cumulative_transitions"]
                     ].to_csv(data / "scheduled_final_stage_mae.csv", index=False)
        comparisons.append(rows)
    method_a = pd.concat(comparisons, ignore_index=True)
    match = ["method", "episode", "checkpoint_sha256"]
    b = method_b[match + [f"mae_{h}" for h in HAZARDS]].rename(
        columns={f"mae_{h}": f"mae_b_{h}" for h in HAZARDS})
    result = method_a.merge(b, on=match, how="left", validate="one_to_one")
    for hazard in HAZARDS:
        result[f"mae_delta_a_minus_b_{hazard}"] = result[f"mae_{hazard}"] - result[f"mae_b_{hazard}"]
    unmatched = result[[f"mae_b_{h}" for h in HAZARDS]].isna().any(axis=1)
    may_lack_b = result.method.eq("scheduled_horizon") & bool(scheduled_run)
    if (unmatched & ~may_lack_b).any():
        raise ValueError("Missing Method B result for an original checkpoint.")
    result.to_csv(data / "mae_condition_a.csv", index=False)
    threshold_table(result).to_csv(data / "joint_mae_thresholds_condition_a.csv", index=False)
    info = {
        "initial_state": "nominal observation with no added noise (A)",
        "reference": "independent MC with operating-condition noise, 200 trials per grid point",
        "evaluation_duration_after_opening_s": 380, "action_input": 0, "critic": "minimum of twins",
        "traditional_schedule": "replacement" if scheduled_run else "original CPU run",
        "stage_switch_episode_boundaries": [s["end_episode"] for s in stages[:-1]],
        "stage_end_times_s": [s["end_time_s"] for s in stages],
    }
    (data / "evaluation.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(result.groupby("method", sort=False).tail(1)[
        ["method", "episode", "mae_generator", "mae_motor", "mae_b_generator", "mae_b_motor"]
    ].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PARENT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--project", type=Path, default=PARENT.parents[1])
    parser.add_argument("--scheduled-run", type=Path, help="Path to the completed replacement run")
    args = parser.parse_args()
    source, project = args.source.resolve(), args.project.resolve()
    output = (args.output or (source / "revision_condition_a_gpu" if args.scheduled_run else REVISION)).resolve()
    run = args.scheduled_run.resolve() if args.scheduled_run else None
    if run and output == REVISION:
        parser.error("Use a separate output for the replacement schedule.")
    evaluate_revision(source, output, project, run)


if __name__ == "__main__":
    main()
