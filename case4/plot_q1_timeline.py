"""Plot the evolution of Case 4's motor-slip Q at a common 390-second horizon."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.TD3_multiCritic32 import Actor
from plot_multicritic_jointunsafe_results import grid_edges, load_critic
from td3_time import encode_time


def plot_plane(ax, pm, ratio, q1, title, zoom=False):
    image = ax.pcolormesh(grid_edges(pm), grid_edges(ratio), q1.T,
                          cmap="viridis", vmin=0, vmax=1, shading="flat")
    ax.set_title(title, pad=8)
    if zoom:
        ax.set(xlim=(420, 450), ylim=(0, .10), xticks=[420, 430, 440, 450],
               yticks=np.linspace(0, .10, 6))
    else:
        ax.set(xlim=(300, 450), ylim=(0, .40), xticks=[300, 330, 360, 390, 420, 450],
               yticks=np.linspace(0, .40, 5))
    return image


def save_png(fig, path):
    temporary = path.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=200)
    temporary.replace(path)
    plt.close(fig)


def plot_checkpoint(output, pm, ratio, q1, title, episode, updates):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), layout="constrained")
    fig.suptitle(f"Case 4 モーターすべりのQ1  /  {title}", fontsize=18, fontweight="bold")
    plot_plane(axes[0], pm, ratio, q1, "全体図")
    image = plot_plane(axes[1], pm, ratio, q1, "高Pm・低モーター比率を拡大", zoom=True)
    for ax in axes:
        ax.set_xlabel("発電機機械入力 $P_m$ [MW]")
    axes[0].set_ylabel("基準モーター比率")
    fig.colorbar(image, ax=axes, label="Q1", shrink=.85)
    fig.supxlabel(f"累計Critic更新 {updates:,}回  /  事前計算10秒後  /  評価終了390秒  /  Actorの出力をCriticに入力",
                   fontsize=10)
    save_png(fig, output / f"q1_episode_{episode:07d}.png")


def plot_overview(output, pm, ratio, maps, start, boundary):
    nrows = (len(maps) + 3) // 4
    fig = plt.figure(figsize=(13.5, 2.65 * nrows + 1.5), layout="constrained")
    fig.suptitle("Case 4 のモーターすべり（Q1）の推移", fontsize=21, fontweight="bold")
    grid = fig.add_gridspec(nrows, 5, width_ratios=(1, 1, 1, 1, .055))
    for j, (episode, q1) in enumerate(sorted(maps.items())):
        ax = fig.add_subplot(grid[j // 4, j % 4])
        marker = "（390秒への切替直前）" if episode == start else "（追加学習前）" if episode == boundary else ""
        image = plot_plane(ax, pm, ratio, q1, f"{episode // 10_000}万{marker}")
        ax.set_xticks([300, 375, 450])
        ax.tick_params(labelsize=9)
        ax.set_yticks([0, .2, .4])
        if j % 4 != 0:
            ax.tick_params(labelleft=False)
    fig.colorbar(image, cax=fig.add_subplot(grid[:, -1]), label="Q1")
    fig.supylabel("基準モーター比率", fontsize=11)
    fig.supxlabel("発電機機械入力 $P_m$ [MW]  /  事前計算10秒後の初期状態・評価終了390秒  /  遷移20件につきCritic更新1回",
                   fontsize=11)
    save_png(fig, output / "case4_q1_timeline_overview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-run", type=Path, required=True)
    parser.add_argument("--resume-run", type=Path, required=True)
    parser.add_argument("--watch-service", help="Wait for more checkpoints while this service is active")
    args = parser.parse_args()

    first = json.loads((args.first_run / "config.json").read_text())
    resumed = json.loads((args.resume_run / "config.json").read_text())
    start = first["horizon_stages"][-2]["end_episode"]
    boundary = first["episodes"]
    finish = resumed["episodes"]
    assert Path(resumed["resume_checkpoint"]).resolve() == (args.first_run / f"agent-{boundary}").resolve()
    for config in (first, resumed):
        assert config["T"] == 390 and config["T_pre"] == 10 and not config["apply_actions"]
        assert config["critic_update_interval_steps"] == 20 and config["time_state_mode"] == "remaining"

    with np.load(ROOT / "initial_state_data/initial_states_pm300-450_51_mr0-0p4_51.npz") as grid:
        states = grid["states"].astype(np.float32)
        names = grid["state_names"].tolist()
        pm, ratio = grid["pm_grid"], grid["motor_ratio_grid"]
        rows = np.searchsorted(pm, grid["pm_mw"])
        cols = np.searchsorted(ratio, grid["nominal_motor_ratio"])
        assert np.array_equal(pm[rows], grid["pm_mw"]) and np.array_equal(ratio[cols], grid["nominal_motor_ratio"])
        assert np.unique(rows * len(ratio) + cols).size == len(states) == len(pm) * len(ratio)
        assert (grid["p0_mw"] == 1500).all()
    t = names.index("t")
    assert (states[:, t] == 10).all()
    states[:, t] = encode_time(states[:, t], "remaining", first["time_state_divisor"], 390.)
    names[t] = "time_remaining"
    assert names == first["state_names"] == resumed["state_names"]
    states = torch.from_numpy(states)
    torch.set_num_threads(1)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": "#19273a"})

    output = args.resume_run / "evaluation" / "q1_timeline"
    output.mkdir(parents=True, exist_ok=True)
    episodes = list(range(start, finish + 1, 100_000))
    maps = {}
    local = np.ix_((pm >= 420) & (pm <= 450), (ratio > 0) & (ratio <= .1))
    while True:
        active = args.watch_service and subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", args.watch_service], check=False).returncode == 0
        available_before = len(maps)
        for episode in episodes:
            folder = args.first_run if episode <= boundary else args.resume_run
            path = folder / f"agent-{episode}"
            if episode in maps or not path.is_file():
                continue
            weights = torch.load(path, map_location="cpu", weights_only=True)
            assert weights["episode"] == episode and weights["state-names"] == names and not weights["actions-applied"]
            actor = Actor(len(names), len(first["act_key"]), first["max_action"], weights["hidden-units"]).cpu().eval()
            actor.load_state_dict(weights["actor-weights"])
            critic = load_critic(path)
            with torch.inference_mode():
                values = torch.minimum(*critic(states, actor(states)))[:, 1].numpy()
            assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
            q1 = np.empty((len(pm), len(ratio)), dtype=values.dtype)
            q1[rows, cols] = values
            marker = "（390秒への切替直前）" if episode == start else "（追加学習前）" if episode == boundary else ""
            plot_checkpoint(output, pm, ratio, q1, f"{episode // 10_000}万エピソード{marker}", episode, weights["updates"])
            maps[episode] = q1
            print(f"episode={episode} regional Q1 min={q1[local].min():.4f} mean={q1[local].mean():.4f} max={q1[local].max():.4f}", flush=True)
        if len(maps) > available_before:
            plot_overview(output, pm, ratio, maps, start, boundary)
        if len(maps) == len(episodes) or not active:
            break
        time.sleep(45)


if __name__ == "__main__":
    main()
