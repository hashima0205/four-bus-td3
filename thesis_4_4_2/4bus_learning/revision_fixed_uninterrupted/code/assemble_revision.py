"""Audit the chosen Method A sources and assemble the existing thesis PNGs."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copy2
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parents[1]
PACKAGE = OUT.parent
CPU_REVISION = "revision_condition_a_cpu"
RUNS = {
    "fixed_horizon": (6, "1207_113412", (400, 800, 1200, 1600, 2000)),
    "scheduled_horizon": (4, "1128_122002", (1500, 1600, 1700, 1800, 1900, 2000)),
    "fine_scheduled_horizon": (10, "1214_122344", (300, 350, 400, 450, 500)),
    "randomized_horizon": (9, "1211_125708", (50, 100, 200, 300, 500)),
}
EXPECTED_FINAL = [
    (33.5122, 583718703, 58371670, .0484, .1099),
    (22.4922, 356844793, 35684279, .0444, .0206),
    (5.0678, 82181031, 8217903, .0961, .0394),
    (8.1425, 135979275, 13597727, .1005, .0482),
]
MAE = ["mae_generator", "mae_motor"]
LEVELS = (.025, .05, .075, .10, .15)
FIGURE_STEMS = {
    "fixed_horizon": "fixed_horizon_progress",
    "scheduled_horizon": "scheduled_horizon_final_500k_progress",
    "fine_scheduled_horizon": "fine_scheduled_horizon_checkpoint_sequence",
    "randomized_horizon": "randomized_horizon_checkpoint_sequence",
}
PAPER_MAE = {
    f"mae_vs_{axis}_{hazard}.png"
    for axis in ("episodes_stage_switches", "training_time", "critic_updates")
    for hazard in ("generator", "motor")
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_fixed_logs(run, series):
    event_log, = (run / "tensorboard").glob("events.out.tfevents.*")
    n = len(series) * 100_000
    config_time = (run / "config.json").stat().st_mtime
    assert abs(config_time - int(event_log.name.split(".")[3])) < 5
    total_rows = 0
    total_steps = 0
    for chunk in pd.read_csv(run / "metrics.csv", chunksize=100_000,
                             usecols=["episode", "steps", "updates", "horizon_end_s", "initial_applied_action"]):
        np.testing.assert_array_equal(chunk.episode, np.arange(total_rows+1, total_rows+1+len(chunk)))
        assert chunk.horizon_end_s.eq(390).all() and chunk.initial_applied_action.eq(0).all()
        total_rows += len(chunk)
        total_steps += int(chunk.steps.sum())
        row, = series.index[series.episode.eq(total_rows)]
        assert series.at[row, "critic_updates"] == chunk.updates.iat[-1]
        assert series.at[row, "cumulative_transitions"] == total_steps
        assert chunk.updates.iat[-1] == (total_steps - 2000) // 10
    assert total_rows == n == 2_000_000
    return {"metrics_rows": total_rows, "tensorboard_session": event_log.name,
            "transitions": total_steps, "checkpoint_order_and_counters_match": True}


def audit(source, dest, project):
    data = dest / "data"
    data.mkdir(parents=True, exist_ok=True)
    previous = source / CPU_REVISION
    raw = pd.read_csv(previous / "data/mae_condition_a.csv")
    rows = raw[[c for c in raw.columns if not c.startswith(("mae_b_", "mae_delta_a_minus_b_"))]]
    assert len(rows) == 60 and rows.evaluation_method.eq("A").all()
    assert rows.action.eq("zero").all() and rows.aggregation.eq("minimum").all()
    assert rows.cells.eq(2601).all() and rows.valid_trials.eq(520200).all()
    assert rows.evaluation_duration_s.eq(380).all()
    index = pd.read_csv(source / "validation/critic_evaluation/checkpoint_index.csv")
    grid = source / "data/comparison/nominal_initial_grid.npz"
    mc_path = source / "data/monte_carlo/independent_monte_carlo_grid.npz"
    with np.load(grid) as initial, np.load(mc_path) as mc:
        pm, ratio, reference = mc["pm_mw"], mc["nominal_motor_ratio"], mc["probability"]
        np.testing.assert_array_equal(pm, np.linspace(300, 450, 51))
        np.testing.assert_array_equal(ratio, np.linspace(0, .4, 51))
        np.testing.assert_array_equal(pm, initial["pm_grid"])
        np.testing.assert_array_equal(ratio, initial["motor_ratio_grid"])
        assert (initial["p0_mw"] == 1500).all() and (initial["states"][:, 3] == 10).all()
        assert (mc["count"] == 200).all() and mc["eligible"].all()

    import torch
    torch.set_num_threads(1)
    results, thresholds, evidence, probabilities, scheduled = [], [], {}, {}, None
    for m, (case, run_id, plot_episodes) in RUNS.items():
        series = rows.loc[rows.method.eq(m)].sort_values("episode")
        n = plot_episodes[-1] * 1000
        interval = n // (20 if n == 2_000_000 else 10)
        np.testing.assert_array_equal(series.episode, np.arange(interval, n+1, interval))
        assert series.run_id.eq(run_id).all() and series.update_interval.eq(10).all()
        checkpoints, = series.source_run.unique()
        run = project / checkpoints
        config_file = run / "config.json"
        cfg = json.loads(config_file.read_bytes())
        assert run.name == run_id and cfg["episodes"] == n and not cfg.get("resume_checkpoint")
        assert not cfg["apply_actions"] and cfg["critic_update_interval_steps"] == 10
        assert cfg["T_pre"] == 10 and cfg["time_state_divisor"] == 100
        assert cfg["time_state_mode"] == "remaining" and cfg["initial_dynamic_state_mode"] == "physical"
        cfg_copy = source / f"data/{m}/run_config.json"
        assert sha(cfg_copy) == sha(config_file)
        table = pd.read_csv(source / f"data/{m}/checkpoints.csv")
        for col in ("episode", "checkpoint_sha256", "critic_updates", "cumulative_transitions"):
            np.testing.assert_array_equal(series[col], table[col])
        np.testing.assert_allclose(series.elapsed_h, table.elapsed_h, rtol=0, atol=1e-12)
        assert table.state_grid_sha256.eq(sha(grid)).all()
        assert table.action_input.eq(0).all() and table.evaluation_end_s.eq(390).all()
        assert table.evaluation_duration_s.eq(380).all() and table.event_s.eq(10).all()
        assert table.critic_aggregation.eq("minimum_of_online_twins").all()
        side = index[index.method.eq(m)].sort_values("episode")
        np.testing.assert_array_equal(series.checkpoint_sha256, side.checkpoint_sha256)
        for entry in series.itertuples():
            path = project / entry.checkpoint
            assert path.parent == run and path.name == f"agent-{entry.episode}"
            assert sha(path) == entry.checkpoint_sha256
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        assert ckpt["episode"] == n and not ckpt["actions-applied"] and ckpt["time-state-mode"] == "remaining"
        last = series.iloc[-1]
        assert ckpt["updates"] == last.critic_updates
        if m == "scheduled_horizon":
            assert series.storage_devices.eq("cpu").all()
        detail = {"case": case, "run_id": run_id, "checkpoint_count": len(series),
                  "config_sha256": sha(config_file), "final_checkpoint": last.checkpoint,
                  "final_checkpoint_sha256": last.checkpoint_sha256, "storage_devices": last.storage_devices,
                  "critic_interval": cfg["critic_update_interval_steps"],
                  "resume_checkpoint": cfg.get("resume_checkpoint"), "apply_actions": cfg["apply_actions"]}
        if m == "fixed_horizon":
            assert cfg["horizon_stages"] == [{"end_time_s": 390., "end_episode": n}]
            detail.update(audit_fixed_logs(run, series))
            inventory = pd.read_csv(source / "validation/fixed_horizon/fixed_run_inventory.csv")
            fixed, = inventory.loc[inventory.run_id.eq(run_id)].itertuples()
            assert fixed.last_logged == fixed.last_saved == n and pd.isna(fixed.resume_checkpoint)
            assert fixed.critic_update_interval == 10 and fixed.critic_updates_last_saved == last.critic_updates
        evidence[m] = detail

        path_a = source / f"validation/critic_evaluation/{m}_evaluation_a.npz"
        original = source / f"data/{m}/safety_probabilities.npz"
        with np.load(path_a) as a, np.load(original) as b:
            for d in (a, b):
                np.testing.assert_array_equal(d["episode"], series.episode)
                np.testing.assert_array_equal(d["pm_mw"], pm)
                np.testing.assert_array_equal(d["nominal_motor_ratio"], ratio)
            q = a["output"][:, a["action"].tolist().index("zero"), a["aggregation"].tolist().index("minimum")]
            np.testing.assert_array_equal(q, b["probability"])
            np.testing.assert_array_equal(b["online_twin"].min(axis=1), q)
            assert b["evaluation_duration_s"] == 380 and b["action_input"] == 0
        np.testing.assert_allclose(np.abs(q-reference).mean(axis=(2,3)), series[MAE], rtol=0, atol=1e-14)
        target = EXPECTED_FINAL[len(results)]
        actual = (round(last.elapsed_h,4), last.cumulative_transitions, last.critic_updates,
                  round(last.mae_generator,4), round(last.mae_motor,4))
        assert actual == target, (m, actual, target)
        results.append(last[["method","episode","elapsed_h","cumulative_transitions","critic_updates",*MAE]])
        probabilities[m] = dict(zip(series.episode, q))
        copy2(original, data / f"{m}_safety_probabilities.npz")
        if m == "scheduled_horizon":
            copy2(previous / "data/scheduled_final_stage_mae.csv", data)
            with np.load(previous / "data/scheduled_final_stage_condition_a.npz") as stage, \
                 np.load(source / "compensation/data/uncompensated_2000k.npz") as baseline:
                assert baseline["checkpoint_sha256"] == last.checkpoint_sha256
                assert baseline["state_grid_sha256"] == sha(grid)
                assert baseline["action_mode"] == "zero" and baseline["evaluation_duration_s"] == 380
                np.testing.assert_array_equal(stage["probability"], [probabilities[m][ep*1000] for ep in plot_episodes])
                np.testing.assert_array_equal(baseline["probability"], q[-1])
                scheduled = {"nominal_states_sha256": sha(grid), "checkpoint_sha256": last.checkpoint_sha256,
                             "four_four_one_same_probability_at_all_2601_points_per_hazard": True}
        maximum = series[MAE].max(axis=1)
        for level in LEVELS:
            reached = series.loc[maximum.le(level)]
            record = {"method":m, "threshold":level, "reached":not reached.empty, "later_exceeded":False}
            if not reached.empty:
                first = reached.iloc[0]
                later = series.loc[series.episode.gt(first.episode) & maximum.gt(level)]
                record.update(episode=int(first.episode), elapsed_h=first.elapsed_h,
                              critic_updates=int(first.critic_updates),
                              cumulative_transitions=int(first.cumulative_transitions),
                              later_exceeded=not later.empty,
                              later_exceeded_episodes=",".join(map(str,later.episode)))
            thresholds.append(record)

    table_dir = dest / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    prior_thresholds = pd.read_csv(previous / "data/joint_mae_thresholds_condition_a.csv").set_index(["method","threshold"])
    threshold_data = pd.DataFrame(thresholds).set_index(["method","threshold"])
    keys = ["reached", "episode", "elapsed_h", "critic_updates", "cumulative_transitions"]
    pd.testing.assert_frame_equal(threshold_data[keys].sort_index(), prior_thresholds[keys].sort_index(),
                                  check_dtype=False)
    reached = threshold_data.reached
    np.testing.assert_array_equal(threshold_data.loc[reached,"later_exceeded"],
                                  prior_thresholds.loc[threshold_data.index[reached],"later_exceeded"])
    pd.DataFrame(results).to_csv(table_dir / "final_comparison_condition_a.csv", index=False)
    threshold_data.to_csv(table_dir / "joint_mae_thresholds_condition_a.csv")
    rows.to_csv(data / "mae_condition_a.csv", index=False)
    copy2(mc_path, data)
    copy2(grid, data)
    (data/"provenance.json").write_text(json.dumps({"runs":evidence, "section_4_4_1":scheduled,
        "source_mae_sha256":sha(previous / "data/mae_condition_a.csv"),"monte_carlo_sha256":sha(mc_path),
        "condition":{"method":"A","add_noise":False,"pm_mw":[300,450],"nominal_motor_ratio":[0,.4],
                     "p0_mw":1500,"grid":[51,51],"event_s":10,"end_s":390,"remaining_s":380,"time_input":3.8,
                     "critic_action":0,"aggregation":"minimum_of_online_twins","mc_trials":520200}}, indent=2)+"\n")
    return probabilities


def verify_pixels(image, rect, q):
    x,y,w,h = rect
    scale = 600/25.4
    pm_index, ratio_index = np.meshgrid(np.arange(1, 50),np.arange(1, 50),indexing="ij")
    col = np.rint((x+w*pm_index/50)*scale).astype(int)
    row = image.shape[0]-1-np.rint((y+h*ratio_index/50)*scale).astype(int)
    expected = np.rint(matplotlib.colormaps["viridis"](q[pm_index,ratio_index])[...,:3] * 255).astype(np.uint8)
    np.testing.assert_array_equal(image[row,col,:3],expected)


def figure_pixel_audit(path, panels):
    with Image.open(path) as image:
        assert abs(image.info["dpi"][0]-600)<.02 and image.format=="PNG"
        if panels:
            array = np.asarray(image.convert("RGB"))
            for rect, q in panels:
                try:
                    verify_pixels(array, rect, q)
                except AssertionError as error:
                    raise ValueError(f"Heatmap pixels do not match saved Method A data: {path} {rect}") from error
        return image.size


def montage_rect(method, col, hazard, n):
    if method == "fixed_horizon":
        return 20+29.2*col,43-32*hazard,23.2,24
    stride=(174-38)/n
    gap=5.5 if method=="scheduled_horizon" else 7.5
    return 21+stride*col,50-31*hazard,stride-gap,24


def organize_images(source, dest, probabilities):
    add = dest / "additional_figures"
    upload = dest / "overleaf_upload"
    provenance = []
    def reuse(path, where, panels=()):
        w,h = figure_pixel_audit(path, panels)
        where.mkdir(parents=True, exist_ok=True)
        copy2(path, where / path.name)
        provenance.append({"name":path.name,"source":path.relative_to(source).as_posix(),
                           "destination":(where/path.name).relative_to(dest).as_posix(),
                           "width":w,"height":h,"dpi":600,"sha256":sha(path),"reuse":True})

    previous = source / CPU_REVISION / "figures"
    for m,(_,_,episodes) in RUNS.items():
        stem = FIGURE_STEMS[m]
        folder = (source / "figures/fixed_horizon/combined" if m=="fixed_horizon" else
                  previous / m if m=="scheduled_horizon" else source / "validation/initial_state_evaluation")
        panels = [(montage_rect(m,i,j,len(episodes)), probabilities[m][ep*1000][j])
                  for j in range(2) for i,ep in enumerate(episodes)]
        reuse(folder / f"{stem}_unlabeled.png",upload/m,panels)
        reuse(folder / f"{stem}.png",add,panels)
        with ZipFile(add / f"{m}_individual_png.zip","w",compression=ZIP_DEFLATED) as archive:
            for ep in episodes:
                for j,h in enumerate(("generator","motor")):
                    for suffix in ("","_no_colorbar"):
                        name = f"{m}_{ep}k_{h}{suffix}.png"
                        individual_folder = previous if m=="scheduled_horizon" else source/"figures"
                        path = individual_folder / m / "individual" / name
                        figure_pixel_audit(path,[((18.5,12,48,51),probabilities[m][ep*1000][j])])
                        archive.write(path,name)
    for path in sorted((previous/"comparison").glob("*.png")):
        reuse(path,upload/"comparison" if path.name in PAPER_MAE else add)
    reuse(previous/"scheduled_horizon/scheduled_horizon_final_stage_mae.png",upload/"scheduled_horizon")
    assert len(list(upload.rglob("*.png")))==11
    (dest/"data/figure_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=PACKAGE)
    parser.add_argument("--project",type=Path,default=PACKAGE.parents[1])
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    source,dest,project = args.source.resolve(),args.output.resolve(),args.project.resolve()
    organize_images(source,dest,audit(source,dest,project))
    print("Verified all 60 checkpoints and reused all 11 publication PNGs.")


if __name__=="__main__":
    main()
