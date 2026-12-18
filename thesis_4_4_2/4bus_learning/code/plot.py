"""Render thesis figures from saved numeric data. No simulation or model import."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import QuadMesh
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

import plot_config as style

PACKAGE = Path(__file__).resolve().parents[1]
CMAP = plt.get_cmap(style.COLORMAP).with_extremes(bad=style.MISSING_COLOR)
NORM = Normalize(*style.PROBABILITY_LIMITS, clip=True)
INDEX = []
FORMATS = ("png", "pdf")


def figure(size):
    fig = plt.figure(figsize=(size[0] / 25.4, size[1] / 25.4), facecolor="white")
    return fig


def axes(fig, dimensions):
    width, height = fig.get_size_inches() * 25.4
    x, y, w, h = dimensions
    return fig.add_axes([x / width, y / height, w / width, h / height])


def save(fig, target, group, method, episodes, hazards, kind, bar, caption):
    target.parent.mkdir(parents=True, exist_ok=True)
    write_images(fig, target)
    plt.close(fig)
    name = target.name
    relative = target.relative_to(group)
    INDEX.append((relative.as_posix(), method, episodes, hazards, kind, bar, caption,
                  "fig:4bus-" + name.replace("_", "-")))


def write_images(fig, target):
    for ext in FORMATS:
        meshes = []
        if ext == "pdf":
            meshes = [item for item in fig.findobj(QuadMesh) if item.get_label() == "safety_cells"]
            # A thin same-color stroke prevents hairlines in vector PDF viewers.
            for mesh in meshes:
                mesh.set_edgecolor("face")
                mesh.set_linewidth(style.PDF_CELL_EDGE_WIDTH)
        output = target.with_suffix("." + ext)
        temporary = output.with_suffix("." + ext + ".tmp")
        fig.savefig(temporary, format=ext, dpi=style.DPI, facecolor="white")
        temporary.replace(output)
        for mesh in meshes:
            mesh.set_edgecolor("none")
            mesh.set_linewidth(0)


def add_colorbar(fig, region, font=style.FONT_SIZE):
    cax = axes(fig, region)
    colorbar = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax,
                            ticks=[0, .2, .4, .6, .8, 1])
    colorbar.set_label(style.P_LABEL, fontsize=font, labelpad=2)
    cax.tick_params(labelsize=font, pad=1.5)
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))


def grid_edges(values):
    return np.r_[values[0], (values[1:] + values[:-1]) / 2, values[-1]]


def panel(ax, grid, values, *, xlabel=False, ylabel=False, xticks=True, yticks=True,
          font=style.FONT_SIZE):
    ax.pcolormesh(*grid, np.ma.masked_invalid(values.T), shading="flat", cmap=CMAP, norm=NORM, label="safety_cells")
    ax.set(xlim=(300, 450), ylim=(0, .4), xticks=style.X_TICKS, yticks=style.Y_TICKS)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.tick_params(labelsize=font, labelbottom=xticks, labelleft=yticks, pad=2)
    if xlabel:
        ax.set_xlabel(style.X_LABEL, fontsize=font, labelpad=3)
    if ylabel:
        ax.set_ylabel(style.Y_LABEL, fontsize=font, labelpad=3)


def individual(root, directory, stem, grid, q, method, episode):
    for i, suffix in enumerate(style.SUFFIXES):
        for bar in (True, False):
            fig = figure(style.INDIVIDUAL_SIZE)
            panel(axes(fig, style.INDIVIDUAL_AXES), grid, q[i], xlabel=True, ylabel=True)
            if bar:
                add_colorbar(fig, style.INDIVIDUAL_COLORBAR)
            target = directory / "individual" / f"{stem}_{suffix}{'' if bar else '_no_colorbar'}"
            details = f"{method}の{style.HAZARDS[i]}に関する安全確率"
            if episode:
                details = f"{method}の{episode}時点における{style.HAZARDS[i]}の安全確率"
            save(fig, target, root, method, episode or "—", style.HAZARDS[i], "独立", "あり" if bar else "なし",
                 details + "（単回線開放後380秒）。")


def pair(root, directory, stem, grid, q, method, episode):
    for labelled in (True, False):
        fig = figure(style.PAIR_SIZE)
        for i, rect in enumerate(style.PAIR_AXES):
            ax = axes(fig, rect)
            panel(ax, grid, q[i], xlabel=True, ylabel=True)
            if labelled:
                ax.set_title(style.HAZARDS[i], fontsize=style.FONT_SIZE, pad=3)
        add_colorbar(fig, style.PAIR_COLORBAR)
        name = stem if labelled else stem + "_unlabeled"
        caption = f"{method}の脱調と失速に関する安全確率"
        if episode:
            caption = f"{method}の{episode}時点における脱調と失速に関する安全確率"
        save(fig, directory / "combined" / name, root, method, episode or "—", "両方", "結合", "共通",
             caption + "（左は脱調、右は失速、単回線開放後380秒）。")


def progress(root, directory, key, grid, probabilities):
    method = style.METHODS[key][0]
    episodes = tuple(probabilities)
    for compact in (False, True):
        for labelled in (True, False):
            fig = figure(style.A4_SIZE if compact else style.WIDE_SIZE)
            for i, episode in enumerate(episodes):
                block, column = divmod(i, 3) if compact else (0, i)
                for hazard in range(2):
                    if compact:
                        rect = (20 + 43 * column, 123 - 73 * block - 32 * hazard, 34, 27)
                    else:
                        rect = (20 + 29.2 * column, 43 - 32 * hazard, 23.2, 24)
                    ax = axes(fig, rect)
                    panel(ax, grid, probabilities[episode][hazard],
                          xticks=hazard == 1, yticks=column == 0,
                          font=style.SMALL_FONT if not compact else style.FONT_SIZE)
                    if not hazard and labelled:
                        ax.set_title(f"{episode // 10_000}万", fontsize=style.FONT_SIZE, pad=3)
                    if column == 0 and labelled:
                        width, height = style.A4_SIZE if compact else style.WIDE_SIZE
                        fig.text(10.3 / width, (rect[1] + rect[3] / 2) / height,
                                 ["脱調", "失速"][hazard], fontsize=style.SMALL_FONT,
                                 rotation=90, ha="center", va="center")
            width = style.A4_SIZE[0] if compact else style.WIDE_SIZE[0]
            fig.text(3.8 / width, .51, style.Y_LABEL, rotation=90, ha="center", va="center",
                     fontsize=style.FONT_SIZE if compact else style.SMALL_FONT)
            if compact:
                add_colorbar(fig, (148, 17, 2.6, 133))
                fig.text(.5, .015, style.X_LABEL, ha="center", fontsize=style.FONT_SIZE)
            else:
                add_colorbar(fig, (166, 11, 2.6, 56), style.SMALL_FONT)
                fig.text(.49, .014, style.X_LABEL, ha="center", fontsize=style.SMALL_FONT)
            tail = ("_a4" if compact else "") + ("_unlabeled" if not labelled else "")
            save(fig, directory / "combined" / f"{key}_progress{tail}", root, method,
                 "・".join(f"{n // 10_000}万" for n in episodes), "両方", "結合", "共通",
                 f"{method}における安全確率分布の学習過程（各組の上段は脱調、下段は失速、単回線開放後380秒）。")


def mae_figures(figures, data):
    for x, suffix, xlabel in (("episode", "episodes", r"学習エピソード数 [$10^4$]"),
                              ("elapsed_h", "training_time", "累積学習時間 [h]")):
        for hazards in ((0,), (1,), (0, 1)):
            fig = figure((166, 80) if len(hazards) == 2 else (106, 80))
            for col, hazard in enumerate(hazards):
                ax = axes(fig, (16 + 81 * col, 22, 59 if len(hazards) == 2 else 84, 49))
                for key, (method, color, linestyle, marker) in style.METHODS.items():
                    field = "mae_" + style.SUFFIXES[hazard]
                    d = data[data.method == key].sort_values("episode")
                    xx = d[x] / 10_000 if x == "episode" else d[x]
                    ax.plot(xx, d[field], label=method, color=color, linestyle=linestyle,
                            marker=marker, linewidth=1.15, markersize=2.8)
                ax.set(xlabel=xlabel, ylabel="平均絶対誤差（MAE）", xlim=(0, None), ylim=(0, None))
                ax.grid(axis="y", linewidth=.4, alpha=.30)
                if len(hazards) == 2:
                    ax.set_title(style.HAZARDS[hazard], fontsize=style.FONT_SIZE, pad=3)
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=style.SMALL_FONT,
                       frameon=False, bbox_to_anchor=(.5, .005))
            name = f"mae_vs_{suffix}" + ("" if len(hazards) > 1 else "_" + style.SUFFIXES[hazard])
            hazard_name = "両方" if len(hazards) > 1 else style.HAZARDS[hazards[0]]
            caption = "4手法の平均絶対誤差と" + ("学習エピソード数" if x == "episode" else "累積学習時間") + "の関係。"
            statement = (("結合", name), ("結合", name + "_unlabeled")) if len(hazards) > 1 else (("独立", name),)
            for kind, variant in reversed(statement):
                if variant.endswith("_unlabeled"):
                    for axis in fig.axes:
                        axis.set_title("")
                    # Save the same geometry before restoring the panel names.
                    write_images(fig, figures / "comparison" / variant)
                    INDEX.append((f"comparison/{variant}", "4手法", "全保存点", hazard_name,
                                  kind, "—", caption, f"fig:4bus-{variant.replace('_', '-')}"))
                    for axis, hazard in zip(fig.axes, hazards):
                        axis.set_title(style.HAZARDS[hazard], fontsize=style.FONT_SIZE, pad=3)
                else:
                    save(fig, figures / "comparison" / variant, figures, "4手法", "全保存点", hazard_name,
                         kind, "—", caption)


def write_index(root):
    text = [
        "# 図一覧", "",
        "すべての画像を4.4.2「評価時間の設定方法による学習結果の比較」向けに作成。"
        "表のパスは `figures/` からの相対パスで、全行に同名のPNG（600 dpi）とPDFがある。"
        "独立画像の軸の位置は共通。灰色はデータ未取得の区間を表す。",
        "",
    ]
    groups = dict.fromkeys(Path(row[0]).parts[0] for row in INDEX)
    for group in groups:
        text += [f"## {style.METHODS.get(group, (group,))[0]}", "",
                 "| 保存先・ファイル名（拡張子省略） | 手法 | エピソード | 要因 | 配置 | カラーバー | 内容・推奨キャプション | 推奨LaTeXラベル |",
                 "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in INDEX:
            if Path(row[0]).parts[0] == group:
                path, *fields, label = row
                text.append("| " + " | ".join((f"`{path}`", *fields, f"`{label}`")) + " |")
        text.append("")
    if "monte_carlo" not in groups:
        text += ["## 独立評価データ待ち", "",
                 "`monte_carlo_safety_probability`（脱調・失速）、`mae_vs_episodes`、"
                 "`mae_vs_training_time` と各独立画像は、適合する独立試行の取得後に生成する。", ""]
    (root / "figure_list.md").write_text("\n".join(text), encoding="utf-8")


def main():
    global FORMATS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PACKAGE)
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=FORMATS)
    args = parser.parse_args()
    FORMATS = tuple(args.formats)
    root = args.root
    figures = root / "figures"
    (figures / "comparison").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": style.FONT, "font.size": style.FONT_SIZE, "mathtext.fontset": "cm",
        "axes.linewidth": style.AXIS_WIDTH, "axes.unicode_minus": False,
        "xtick.major.size": style.TICK_LENGTH, "ytick.major.size": style.TICK_LENGTH,
        "xtick.major.width": style.TICK_WIDTH, "ytick.major.width": style.TICK_WIDTH,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    for key, (method, *_) in style.METHODS.items():
        with np.load(root / "data" / key / "safety_probabilities.npz") as d:
            grid = grid_edges(d["pm_mw"]), grid_edges(d["nominal_motor_ratio"])
            q = dict(zip(d["episode"], d["probability"]))
        n = style.PROGRESS[key][-1]
        directory = figures / key
        pair(figures, directory, f"{key}_{n // 1000}k", grid, q[n], method, f"{n // 10_000}万エピソード")
        progress(figures, directory, key, grid, {ep: q[ep] for ep in style.PROGRESS[key]})
        for ep in sorted(set(style.PROGRESS[key]) | set(style.CANDIDATES[key])):
            individual(figures, directory, f"{key}_{ep // 1000}k", grid, q[ep],
                       method, f"{ep // 10_000}万エピソード")
    fig = figure((19, 68))
    add_colorbar(fig, (2, 6, 2.6, 56))
    save(fig, figures / "colorbar" / "safety_probability_colorbar", figures, "全手法", "—", "両方", "色尺度のみ",
         "あり", "安全確率の共通色尺度。")
    mc = root / "data" / "monte_carlo" / "monte_carlo.npz"
    if mc.is_file():
        with np.load(mc) as d:
            grid = d["pm_edges"], d["ratio_edges"]
            q = d["probability"]
        directory = figures / "monte_carlo"
        name = "monte_carlo_safety_probability"
        pair(figures, directory, name, grid, q, "モンテカルロシミュレーション", "")
        individual(figures, directory, name, grid, q, "モンテカルロシミュレーション", "")
    mae = root / "data" / "comparison" / "mae.csv"
    if mae.is_file():
        mae_figures(figures, pd.read_csv(mae))
    write_index(root)


if __name__ == "__main__":
    main()
