"""Render the revised thesis figures and tables from the saved Method A data."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REVISION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVISION.parent / "code"))

import plot as paper
import plot_config as style
from make_tables import write_table
from plot_validation import configure, label, mae_plot, register

METHODS = list(style.METHODS)
HAZARDS = style.SUFFIXES
AXES = {
    "episodes": "episode", "training_time": "elapsed_h",
    "critic_updates": "critic_updates", "transitions": "cumulative_transitions",
}


def stage_guides(ax, boundaries, legend="学習段階の切換え"):
    for i, boundary in enumerate(boundaries):
        ax.axvline(boundary / 10_000, color="#646464", ls=(0, (4, 3)), lw=.8, zorder=1,
                   label=legend if i == 0 else "_nolegend_")


def draw_switch_comparison(output, d, boundaries):
    for selected, labelled in [((0,), False), ((1,), False), ((0, 1), True), ((0, 1), False)]:
        fig = paper.figure((166, 85) if len(selected) == 2 else (109, 85))
        for i, hazard in enumerate(selected):
            ax = paper.axes(fig, (15 + 80 * i, 27, 62 if len(selected) == 2 else 87, 49))
            for key, (name, color, style_line, marker) in style.METHODS.items():
                series = d[d.method.eq(key)]
                ax.plot(series.episode / 10_000, series[f"mae_{HAZARDS[hazard]}"],
                        color=color, linestyle=style_line, marker=marker,
                        markersize=2.9, linewidth=1.1, label=name)
            stage_guides(ax, boundaries)
            ax.set(xlabel=r"学習エピソード数 [$10^4$]", ylabel="平均絶対誤差（MAE）")
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=.28, linewidth=.4)
            if labelled:
                ax.set_title(style.HAZARDS[hazard], fontsize=style.FONT_SIZE, pad=3)
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.5, .008),
                   ncol=2, fontsize=style.SMALL_FONT, frameon=False)
        tail = f"_{HAZARDS[selected[0]]}" if len(selected) == 1 else "" if labelled else "_unlabeled"
        register(fig, output / "figures/comparison" / f"mae_vs_episodes_stage_switches{tail}", output)


def draw_stage_mae(output, d, boundary):
    fig = paper.figure((109, 81))
    ax = paper.axes(fig, (17, 23, 84, 49))
    x = d.episode / 10_000
    for i, hazard in enumerate(HAZARDS):
        _, color, line, marker = list(style.METHODS.values())[i]
        ax.plot(x, d[f"mae_{hazard}"], lw=1.1, color=color, linestyle=line, marker=marker,
                markersize=3.4, clip_on=False, label=style.HAZARDS[i])
    stage_guides(ax, (boundary,), legend="最長ホライゾンへの切換え")
    ax.set(xlabel=r"学習エピソード数 [$10^4$]", ylabel="平均絶対誤差（MAE）",
           xlim=(150, 200), xticks=x, ylim=(0, None))
    ax.grid(axis="y", alpha=.28, linewidth=.4)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.5, .008), ncol=2,
               fontsize=style.SMALL_FONT, frameon=False)
    register(fig, output / "figures/scheduled_horizon/scheduled_horizon_final_stage_mae", output)


def draw_stage_montage(output, target, grid, episodes, q):
    width, height = 174, 85
    column_width = (width - 38) / len(episodes)
    chart_height = 24
    for labeled in (True, False):
        fig = paper.figure((width, height))
        for hazard, name in enumerate(("脱調", "失速")):
            y = height - 11 - chart_height - hazard * (chart_height + 7)
            for col, episode in enumerate(episodes):
                x = 21 + col * column_width
                ax = paper.axes(fig, (x, y, column_width - 5.5, chart_height))
                paper.panel(ax, grid, q[col, hazard], xticks=hazard == 1,
                            yticks=col == 0, font=style.SMALL_FONT)
                ax.set_xticks((300, 375, 450))
                if labeled and hazard == 0:
                    ax.set_title(label(episode), fontsize=style.FONT_SIZE, pad=3)
            if labeled:
                fig.text(10.4 / width, (y + chart_height / 2) / height, name,
                         ha="center", va="center", rotation=90, fontsize=style.SMALL_FONT)
        fig.text(3.7 / width, .5, style.Y_LABEL, rotation=90, ha="center", va="center",
                 fontsize=style.SMALL_FONT)
        fig.text(.5, .07, style.X_LABEL, ha="center", va="center", fontsize=style.SMALL_FONT)
        paper.add_colorbar(fig, (width - 15, y, 2.5, height - 11 - y), style.SMALL_FONT)
        register(fig, target if labeled else target.with_name(target.name + "_unlabeled"), output)


def draw_heatmaps(output, replacement):
    data = output / "data/scheduled_final_stage_condition_a.npz"
    with np.load(data) as d:
        grid = paper.grid_edges(d["pm_mw"]), paper.grid_edges(d["nominal_motor_ratio"])
        episodes, q = d["episode"], d["probability"]
    folder = output / "figures/scheduled_horizon"
    for start, name in ((0, "final_500k"), (1, "final_stage")):
        draw_stage_montage(output, folder / f"scheduled_horizon_{name}_progress", grid,
                           episodes[start:], q[start:])
    method = style.METHODS["scheduled_horizon"][0]
    for episode, values in zip(episodes, q):
        paper.individual(output, folder, f"scheduled_horizon_{episode//1000}k", grid, values,
                         method, f"{label(episode)}エピソード")
    if replacement:
        paper.pair(output, folder, "scheduled_horizon_2000k", grid, q[-1],
                   method, "200万エピソード")


def make_tables(output, data):
    folder = output / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    final = data.sort_values("episode").groupby("method").tail(1).set_index("method")
    thresholds = pd.read_csv(output / "data/joint_mae_thresholds_condition_a.csv")
    fixed_time = final.loc["fixed_horizon", "elapsed_h"]
    rows = [
        ["最終エピソード数", *[f"{int(final.loc[m, 'episode']):,}" for m in METHODS]],
        ["実測学習時間 [h]", *[f"{final.loc[m, 'elapsed_h']:.2f}" for m in METHODS]],
        ["固定ホライゾンからの実測時間短縮率 [%]",
         *[f"{(1 - final.loc[m, 'elapsed_h'] / fixed_time) * 100:.2f}" for m in METHODS]],
        ["累積遷移数", *[f"{int(final.loc[m, 'cumulative_transitions']):,}" for m in METHODS]],
        ["Criticの累積更新回数", *[f"{int(final.loc[m, 'critic_updates']):,}" for m in METHODS]],
        ["Actorの累積更新回数", *[f"{int(final.loc[m, 'actor_updates']):,}" for m in METHODS]],
    ]
    for method_tag, prefix in (("A", "mae"), ("B", "mae_b")):
        for hazard, name in zip(HAZARDS, ("脱調", "失速")):
            scores = [final.loc[m, f"{prefix}_{hazard}"] for m in METHODS]
            rows.append([f"{name}の最終MAE（方法{method_tag}）",
                         *[f"{score:.4f}" if np.isfinite(score) else "未評価" for score in scores]])
    write_table(folder, "training_time_comparison_condition_a",
                "実測学習時間と独立モンテカルロに対する最終MAE", rows)
    rows = []
    for level, group in thresholds.groupby("threshold", sort=True):
        lookup = group.set_index("method")
        episodes, times = [], []
        for method in METHODS:
            entry = lookup.loc[method]
            prefix = "＊" if entry.reached and entry.later_exceeded else ""
            episodes.append(f"{int(entry.episode)//10000}万{prefix}" if entry.reached else "未到達")
            times.append(f"{entry.elapsed_h:.2f}{prefix}" if entry.reached else "未到達")
        rows += [[f"MAE {level:g}以下のエピソード数", *episodes],
                 [f"MAE {level:g}以下の学習時間 [h]", *times]]
    write_table(folder, "joint_mae_threshold_comparison_condition_a",
                "方法Aで脱調・失速のMAEがともに水準以下となった最初の保存点。＊は後の再超過。", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REVISION)
    output = parser.parse_args().output.resolve()
    d = pd.read_csv(output / "data/mae_condition_a.csv")
    info = json.loads((output / "data/evaluation.json").read_bytes())
    boundaries = info["stage_switch_episode_boundaries"]
    configure()
    for name, x in AXES.items():
        mae_plot(output, output / "figures/comparison", f"mae_vs_{name}", d, x, style.METHODS)
    draw_switch_comparison(output, d, boundaries)
    draw_stage_mae(output, pd.read_csv(output / "data/scheduled_final_stage_mae.csv"), boundaries[-1])
    draw_heatmaps(output, replacement=info["traditional_schedule"] == "replacement")
    make_tables(output, d)


if __name__ == "__main__":
    main()
