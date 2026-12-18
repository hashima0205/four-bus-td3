"""Render the compensation figures from saved NPZ files."""
import argparse
from pathlib import Path
import sys

import numpy as np

COMPENSATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPENSATION.parent / "code"))
import plot as paper
import plot_config as style
from plot_validation import configure, register


def comparison(output, grid, without, with_action):
    width = style.PAIR_SIZE[0]
    offset = 63
    height = style.PAIR_SIZE[1] + offset
    for labeled in (True, False):
        fig = paper.figure((width, height))
        for hazard, label in enumerate(("脱調", "失速")):
            for column, (data, condition) in enumerate(((without, "補正行動なし"), (with_action, "補正行動あり"))):
                x, y, w, h = style.PAIR_AXES[column]
                y += offset * (1 - hazard)
                ax = paper.axes(fig, (x, y, w, h))
                paper.panel(ax, grid, data[hazard], xlabel=hazard == 1,
                            xticks=hazard == 1, yticks=column == 0)
                if labeled and hazard == 0:
                    ax.set_title(condition, fontsize=style.FONT_SIZE, pad=3)
                if labeled and column == 0:
                    fig.text(9.6 / width, (y + h / 2) / height, label, rotation=90,
                             va="center", ha="center", fontsize=style.FONT_SIZE)
        fig.text(3.8 / width, (y + (h + offset) / 2) / height, style.Y_LABEL,
                 rotation=90, va="center", ha="center", fontsize=style.FONT_SIZE)
        x, y, w, h = style.PAIR_COLORBAR
        paper.add_colorbar(fig, (x, y, w, h + offset))
        stem = "compensation_comparison_2000k" + ("" if labeled else "_unlabeled")
        register(fig, output / "combined" / stem, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compensated-data", type=Path, default=COMPENSATION / "data/compensated_2000k.npz")
    parser.add_argument("--uncompensated-data", type=Path,
                        help="Alternative reference for regenerating only the comparison figures")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    original = (COMPENSATION / "figures").resolve()
    if args.uncompensated_data and (args.output is None or args.output.resolve() == original):
        parser.error("Use a separate output directory for a replacement reference.")
    output = (args.output or original).resolve()
    path = args.uncompensated_data or COMPENSATION.parent / "revision_gpu/data/uncompensated_2000k.npz"
    with np.load(args.compensated_data) as acted, np.load(path) as zero:
        for key in ("pm_mw", "nominal_motor_ratio", "hazards", "state_grid_sha256", "episode",
                    "evaluation_method", "evaluation_duration_s", "aggregation"):
            np.testing.assert_array_equal(acted[key], zero[key], err_msg=key)
        assert acted["action_mode"] == "actor" and zero["action_mode"] == "zero"
        grid = paper.grid_edges(acted["pm_mw"]), paper.grid_edges(acted["nominal_motor_ratio"])
        q_with, q_without = acted["probability"], zero["probability"]
    configure()
    paper.FORMATS = ("png",)
    if args.uncompensated_data is None:
        paper.individual(output, output, "compensated_2000k", grid, q_with, "補正行動あり", "")
        paper.pair(output, output, "compensated_2000k", grid, q_with, "補正行動あり", "")
    comparison(output, grid, q_without, q_with)


if __name__ == "__main__":
    main()
