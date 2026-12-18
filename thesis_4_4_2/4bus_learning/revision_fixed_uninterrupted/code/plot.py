"""Reproduce the publication plots from saved Method A arrays, when needed."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from assemble_revision import CPU_REVISION, FIGURE_STEMS, OUT, PACKAGE, RUNS
sys.path[:0] = [str(PACKAGE / "code"), str(PACKAGE / CPU_REVISION / "code")]
import plot as paper
import plot_config as style
from plot_condition_a import AXES, draw_stage_mae, draw_stage_montage, draw_switch_comparison
from plot_validation import configure, label, mae_plot, montage


def draw(data, output):
    figures = output / "figures"
    configure()
    paper.FORMATS = ("png",)
    for key, (_, _, episodes) in RUNS.items():
        with np.load(data / f"{key}_safety_probabilities.npz") as archive:
            grid = paper.grid_edges(archive["pm_mw"]), paper.grid_edges(archive["nominal_motor_ratio"])
            series = dict(zip(archive["episode"], archive["probability"]))
        picked = {ep * 1000: series[ep * 1000] for ep in episodes}
        directory = figures / key
        stem = directory / "combined" / FIGURE_STEMS[key]
        if key == "fixed_horizon":
            paper.progress(figures, directory, key, grid, picked)
        elif key == "scheduled_horizon":
            draw_stage_montage(output, stem, grid, list(picked), np.stack(list(picked.values())))
        else:
            montage(output, stem, np.stack(list(picked.values()), axis=1), grid,
                    [label(ep) for ep in picked], ("脱調", "失速"))
        for ep, q in picked.items():
            paper.individual(figures, directory, f"{key}_{ep // 1000}k", grid, q,
                             style.METHODS[key][0], f"{label(ep)}エピソード")
    mae = pd.read_csv(data / "mae_condition_a.csv")
    for suffix, field in AXES.items():
        mae_plot(output, figures/"comparison", f"mae_vs_{suffix}", mae, field, style.METHODS)
    draw_switch_comparison(output, mae, (800_000, 1_200_000, 1_600_000))
    draw_stage_mae(output, pd.read_csv(data / "scheduled_final_stage_mae.csv"), 1_600_000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUT / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(args.data.resolve(), args.output.resolve())
