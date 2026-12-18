"""Re-evaluate six fitted series under the same initial-state and action definitions."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import torch

from evaluate_checkpoints import (
    PACKAGE, RUNS, STATE_GRID, digest, load_grid, optimizer_steps, original_write_time,
    read_model, timestamp,
)

FIRST = "case6/logs/horizon_fixed390_no_apply_step10_2000k/1201_211202"
RESUMED = "case6/logs/horizon_fixed390_no_apply_step10_2000k_resume800k/1202_201401"
STEP20 = "case6/logs/horizon_fixed390_no_apply_step20_2000k/1205_084503"
SERIES = {**RUNS, "fixed_resumed": RESUMED, "fixed_step20": STEP20}
AGGREGATIONS = ("first", "second", "mean", "minimum")
ACTIONS = ("zero", "actor")


def storage_devices(path):
    tags = set()

    def collect(storage, location):
        tags.add(location)
        return storage

    torch.load(path, map_location=collect, weights_only=True)
    return ";".join(sorted(tags))


def predict(model, actor, states, n_batch=32768):
    chunks = []
    with torch.inference_mode():
        for batch in torch.from_numpy(states.astype(np.float32, copy=False)).split(n_batch):
            prediction = []
            for action in (torch.zeros_like(batch[:, :1]), actor(batch)):
                left, right = model(batch, action)
                prediction.append(torch.stack((left, right, .5 * (left + right), torch.minimum(left, right))))
            chunks.append(torch.stack(prediction).numpy())
    values = np.concatenate(chunks, axis=2)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Critic returned an invalid probability")
    return values


def load_pair(project, path, config):
    model, saved = read_model(project, path, config)
    from agent.TD3_multiCritic32 import Actor

    actor = Actor(len(config["state_names"]), 1, config["max_action"], saved["hidden-units"]).eval()
    actor.load_state_dict(saved["actor-weights"])
    return model, actor, saved


def series_segments(name):
    if name == "fixed_resumed":
        return ((FIRST, 0, 800_000), (SERIES[name], 800_000, 2_000_000))
    return ((SERIES[name], 0, None),)


def checkpoint_series(project, name):
    prefix_transitions = 0
    prefix_time = 0.
    for relative, start, keep_to in series_segments(name):
        run = project / relative
        config_path = run / "config.json"
        config = json.loads(config_path.read_bytes())
        columns = ["episode", "steps", "updates", "rollout_id", "horizon_end_s", "initial_applied_action"]
        logs = pd.read_csv(run / "metrics.csv", usecols=columns)
        assert np.array_equal(logs.episode.to_numpy(), np.arange(start + 1, logs.episode.iat[-1] + 1))
        assert logs.initial_applied_action.eq(0).all()
        logs = logs[logs.episode.le(keep_to)] if keep_to else logs
        transitions = logs.steps.cumsum().to_numpy()
        source_start = original_write_time(config_path)
        end_time = None
        if len(logs) == 0:
            raise RuntimeError(f"Empty logs: {run}")
        paths = sorted(run.glob("agent-*"), key=lambda p: int(p.name.removeprefix("agent-")))
        for path in paths:
            episode = int(path.name.removeprefix("agent-"))
            if keep_to and episode > keep_to:
                continue
            row = logs.iloc[episode - start - 1]
            saved_at = original_write_time(path)
            segment_elapsed_s = saved_at - source_start if saved_at is not None and source_start is not None else None
            elapsed_s = prefix_time + segment_elapsed_s if prefix_time is not None and segment_elapsed_s is not None else None
            time_note = "retained segments only" if name == "fixed_resumed" and start else "original config/checkpoint save times"
            yield path, config, {
                "method": name, "source_run": relative, "run_id": run.name,
                "episode": episode, "seed": config["seed"], "checkpoint": str(path.relative_to(project)),
                "checkpoint_sha256": digest(path), "critic_updates": int(row.updates),
                "cumulative_transitions": int(prefix_transitions + transitions[episode - start - 1]),
                "elapsed_h": elapsed_s / 3600 if elapsed_s is not None else None,
                "source_config_jst": timestamp(source_start), "saved_jst": timestamp(saved_at),
                "segment_duration_s": segment_elapsed_s, "time_source": time_note,
                "update_interval": config["critic_update_interval_steps"],
                "policy_interval": config["policy_freq"], "workers": config["num_workers"],
            }
            if episode == logs.episode.iat[-1]:
                end_time = elapsed_s
        prefix_time = end_time
        prefix_transitions += int(transitions[-1])


def evaluate_a(project, root):
    pm, ratio, states = load_grid(project / STATE_GRID)
    predicted = {}
    all_rows = []
    changes = []
    packages = {
        "fixed_horizon": root / "validation" / "fixed_horizon",
        "critic": root / "validation" / "critic_evaluation",
    }
    for name in SERIES:
        results = []
        entries = []
        for path, config, info in checkpoint_series(project, name):
            model, actor, saved = load_pair(project, path, config)
            assert info["critic_updates"] == saved["updates"]
            info["actor_updates"] = optimizer_steps(saved, "actor-optimizer")
            info["storage_devices"] = storage_devices(path)
            results.append(predict(model, actor, states).transpose(0, 1, 3, 2)
                           .reshape(2, 4, 2, len(pm), len(ratio)))
            entries.append(info)
        arrays = np.stack(results)
        predicted[name] = arrays[-1]
        rows = pd.DataFrame(entries)
        all_rows.append(rows)
        np.savez_compressed(packages["critic"] / f"{name}_evaluation_a.npz",
                            pm_mw=pm, nominal_motor_ratio=ratio, episode=rows.episode.to_numpy(),
                            action=ACTIONS, aggregation=AGGREGATIONS, output=arrays)
        point = arrays[:, 0, 3]
        delta = np.abs(np.diff(point, axis=0)).mean(axis=(2,3))
        local = point[:, 1][:, pm >= 420][:, :, ratio <= .1]
        changes.append(pd.DataFrame(dict(method=name, episode=rows.episode,
                                         generator_grid_mean=point[:,0].mean(axis=(1,2)),
                                         motor_grid_mean=point[:,1].mean(axis=(1,2)),
                                         generator_grid_change=[np.nan, *delta[:,0]],
                                         motor_grid_change=[np.nan, *delta[:,1]],
                                         high_input_low_ratio_motor_mean=local.mean(axis=(1,2)))))
        print(name, len(rows), "checkpoints", "last", rows.episode.iloc[-1], flush=True)
    report = packages["critic"]
    pd.concat(all_rows).to_csv(report / "checkpoint_index.csv", index=False)
    pd.concat(changes).to_csv(packages["fixed_horizon"] / "distribution_diagnostics.csv", index=False)
    comparisons = []
    for name, values in predicted.items():
        modes = [(f"{ACTIONS[i]}_{AGGREGATIONS[j]}", values[i,j]) for i in range(2) for j in range(4)]
        for (option_a, a), (option_b, b) in combinations(modes, 2):
            delta = np.abs(a - b)
            for j, hazard in enumerate(("generator", "motor")):
                comparisons.append(dict(method=name, hazard=hazard,
                                        option_a=option_a, option_b=option_b,
                                        mean_abs_delta=delta[j].mean(), max_abs_delta=delta[j].max()))
    pd.DataFrame(comparisons).to_csv(report / "final_estimator_differences.csv", index=False)
    contrasts = {
        "old_plot_vs_new_plot": (predicted["fixed_resumed"][1,3], predicted["fixed_horizon"][0,3]),
        "model_difference_action_zero": (predicted["fixed_resumed"][0,3], predicted["fixed_horizon"][0,3]),
        "model_difference_actor_action": (predicted["fixed_resumed"][1,3], predicted["fixed_horizon"][1,3]),
        "action_difference_same_old_model": (predicted["fixed_resumed"][1,3], predicted["fixed_resumed"][0,3]),
        "action_difference_same_new_model": (predicted["fixed_horizon"][1,3], predicted["fixed_horizon"][0,3]),
        "model_difference_step20_vs_uninterrupted": (predicted["fixed_step20"][0,3], predicted["fixed_horizon"][0,3]),
    }
    result = []
    for key, (a,b) in contrasts.items():
        for j, hazard in enumerate(("generator","motor")):
            d = np.abs(a[j]-b[j])
            region = np.ix_(pm >= 420, ratio <= .1)
            result.append(dict(contrast=key, hazard=hazard, grid_mean_abs=d.mean(), grid_max_abs=d.max(),
                               diagnostic_mean_abs=d[region].mean(), diagnostic_a=a[j][region].mean(),
                               diagnostic_b=b[j][region].mean()))
    pd.DataFrame(result).to_csv(packages["fixed_horizon"] / "legacy_vs_current.csv", index=False)
    compare_logs(project, root, pd.concat(all_rows))


def compare_logs(project, root, checkpoints):
    fixed = root / "validation" / "fixed_horizon"
    env = root / "validation" / "computational_environment"
    configs = []
    hashes = []
    for source in (FIRST, RESUMED, STEP20, *RUNS.values()):
        run = project / source
        c = json.loads((run / "config.json").read_bytes())
        tail = pd.read_csv(run / "metrics.csv", usecols=["episode","updates","steps"])
        record = checkpoints[checkpoints.source_run == source].iloc[-1]
        last = tail.iloc[-1]
        configs.append({
            "experiment": c["experiment"], "path": source, "run_id": run.name,
            "target": c["episodes"], "last_logged": int(last.episode), "last_saved": int(record.episode),
            "seed": c["seed"], "resume_checkpoint": c.get("resume_checkpoint"),
            "critic_update_interval": c["critic_update_interval_steps"], "actor_update_interval": c["policy_freq"],
            "critic_updates_last_saved": int(record.critic_updates), "actor_updates_last_saved": int(record.actor_updates),
            "critic_updates_last_logged": int(last.updates), "transitions_last_saved": int(record.cumulative_transitions),
            "replay_capacity": c["replay_memory_size"], "replay_warmup": c["replay_memory_min"],
            "target_networks_restored": bool(c.get("resume_checkpoint")),
            "optimizers_restored": bool(c.get("resume_checkpoint")),
            "replay_restored": False, "rng_state_restored": False,
            "saved_learner_device": record.storage_devices, "workers": c["num_workers"],
            "actor_rate":c["actor_learning_rate"],"critic_rate":c["critic_learning_rate"],
            "network":str(c["hidden_units"]), "minibatch":c["minibatch_size"],
            "keep_after_config_seconds":record.segment_duration_s,
            "retained_elapsed_hours":record.elapsed_h,
        })
        for h, file in re.findall(r"^([0-9a-f]{64})  (.+)$", (run / "params.txt").read_text(), re.M):
            hashes.append(dict(run_id=run.name, path=source, source=file, recorded_sha256=h))
    frame = pd.DataFrame(configs)
    frame.to_csv(env / "run_conditions_and_resources.csv", index=False)
    frame[frame.experiment == "Case 6"].to_csv(fixed / "fixed_run_inventory.csv", index=False)
    pd.DataFrame(hashes).to_csv(env / "recorded_source_sha256.csv", index=False)
    out = root / "validation" / "initial_state_evaluation"
    rows = []
    for name in ["fine_scheduled_horizon", "randomized_horizon"]:
        run = project / RUNS[name]
        c = json.loads((run / "config.json").read_bytes())
        d = pd.read_csv(run / "metrics.csv", usecols=["episode","rollout_id","horizon_end_s"])
        if "horizon_linear" in c:
            limits=c["horizon_linear"]
            assert np.array_equal(d.horizon_end_s, np.maximum(limits["min_s"],limits["max_s"]*d.rollout_id//c["episodes"]))
            groups = d.groupby("horizon_end_s").agg(
                first_rollout=("rollout_id","min"), last_rollout=("rollout_id","max"),
                first_completion=("episode","min"), last_completion=("episode","max"),
                n=("episode","size")).reset_index()
            groups["post_event_seconds"]=groups.horizon_end_s-10
            groups.to_csv(out / "fine_scheduling_assignments.csv",index=False)
        else:
            limits=c["horizon_normal"]
            draw=np.random.default_rng(c["seed"]).normal(limits["mean_s"],limits["std_s"],size=len(d))
            assert np.allclose(d.horizon_end_s, np.clip(draw,limits["min_s"],limits["max_s"])[d.rollout_id-1], rtol=0,atol=1e-12)
        for n in sorted(checkpoints.loc[checkpoints.method==name,"episode"]):
            elapsed=d[d.episode<=n]
            rows.append(dict(method=name,checkpoint_episode=n,trained_horizon_ge390=int(elapsed.horizon_end_s.ge(390).sum()),
                             trained_horizon_390=int(elapsed.horizon_end_s.eq(390).sum()),
                             completion_max_horizon_s=elapsed.horizon_end_s.max()))
    pd.DataFrame(rows).to_csv(out / "horizon_exposure_by_checkpoint.csv",index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=PACKAGE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate_a(args.project.resolve(), args.root)


if __name__ == "__main__":
    main()
