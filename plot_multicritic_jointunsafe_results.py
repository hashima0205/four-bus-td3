#!/usr/bin/env python3
"""Plot MultiCritic TD3 heatmaps and local Monte Carlo comparisons.

The critic is evaluated on an existing nominal initial-state grid at action=0.
Monte Carlo probabilities are estimated by binning the completed training run's
metrics.csv, so this script does not start Julia or run new simulations.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from agent.TD3_multiCritic32 import MultiCritic
from td3_time import encode_time


def grid_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mids = (values[:-1] + values[1:]) / 2
    return np.r_[values[0] - (mids[0] - values[0]), mids,
                 values[-1] + (values[-1] - mids[-1])]


def wilson(successes, totals, z=1.959963984540054):
    successes = np.asarray(successes, dtype=float)
    totals = np.asarray(totals, dtype=float)
    low = np.full(totals.shape, np.nan)
    high = np.full(totals.shape, np.nan)
    valid = totals > 0
    p = successes[valid] / totals[valid]
    den = 1 + z * z / totals[valid]
    center = (p + z * z / (2 * totals[valid])) / den
    half = z * np.sqrt(p * (1 - p) / totals[valid] +
                       z * z / (4 * totals[valid] ** 2)) / den
    low[valid], high[valid] = center - half, center + half
    return low, high


def load_critic(checkpoint: Path) -> MultiCritic:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = saved["critic-weights"]
    first = weights["blocks.0.l1.weight"]
    second = weights["blocks.0.l2.weight"]
    action_dim = 1
    state_dim = int(first.shape[1]) - action_dim
    hidden_units = (int(first.shape[0]), int(second.shape[0]))
    critic = MultiCritic(
        state_dim=state_dim, action_dim=action_dim, n_rewards=2,
        hidden_units=hidden_units).cpu().eval()
    critic.load_state_dict(weights)
    return critic


def evaluate_grid(critic, state_file: Path, run_config):
    with np.load(state_file) as data:
        states = np.asarray(data["states"], dtype=np.float32)
        state_names = [str(name) for name in data["state_names"].tolist()]
        pm = np.asarray(data["pm_grid"], dtype=float)
        ratio = np.asarray(data["motor_ratio_grid"], dtype=float)
        record_pm = np.asarray(data["pm_mw"], dtype=float)
        record_ratio = np.asarray(data["nominal_motor_ratio"], dtype=float)
    # Existing cached grids store the pre-scaling physical time.  Adapt the
    # input copy to the checkpoint's config without rewriting the cache.
    try:
        time_index = state_names.index("t")
    except ValueError as exc:
        raise ValueError(f"State grid has no time state: {state_file}") from exc
    mode = run_config.get("time_state_mode", "elapsed")
    divisor = float(run_config.get("time_state_divisor", 1.0))
    states[:, time_index] = encode_time(states[:, time_index], mode, divisor, run_config.get("T"))
    if mode == "remaining":
        state_names[time_index] = "time_remaining"
    if "state_names" in run_config and state_names != run_config["state_names"]:
        raise ValueError(f"State columns do not match the training configuration: {state_file}")
    expected_state_dim = critic.blocks[0].l1.in_features - 1
    if states.shape[1] != expected_state_dim:
        raise ValueError(
            f"Checkpoint expects {expected_state_dim} states, but "
            f"{state_file} contains {states.shape[1]}")
    with torch.no_grad():
        twin1, twin2 = critic(torch.from_numpy(states),
                              torch.zeros((len(states), 1)))
    conservative = torch.minimum(twin1, twin2).numpy()
    result = np.full((2, len(pm), len(ratio)), np.nan)
    for i, p in enumerate(pm):
        for j, r in enumerate(ratio):
            take = np.isclose(record_pm, p) & np.isclose(record_ratio, r)
            if take.any():
                result[:, i, j] = conservative[take].mean(axis=0)
    return pm, ratio, result


def read_metrics(path: Path, max_episodes=None):
    sample_pm, sample_ratio, angle_safe, slip_safe = [], [], [], []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if max_episodes is not None and int(row["episode"]) > max_episodes:
                continue
            if "initial_Pm_pu" in row:
                sample_pm.append(100.0 * float(row["initial_Pm_pu"]))
                sample_ratio.append(float(row["initial_motor_ratio"]))
                angle_safe.append(float(row["angle_safe"]))
                slip_safe.append(float(row["slip_safe"]))
            else:
                sample_pm.append(float(row["pm_mw"]))
                sample_ratio.append(float(row["nominal_motor_ratio"]))
                angle_safe.append(float(row["angle_unsafe"] != "True"))
                slip_safe.append(float(row["slip_unsafe"] != "True"))
    return (np.asarray(sample_pm), np.asarray(sample_ratio),
            np.column_stack((angle_safe, slip_safe)))


def binned_mc(sample_pm, sample_ratio, safety, pm_grid, ratio_grid):
    bins = (grid_edges(pm_grid), grid_edges(ratio_grid))
    count = np.histogram2d(sample_pm, sample_ratio, bins=bins)[0]
    successes = np.stack([
        np.histogram2d(sample_pm, sample_ratio, bins=bins,
                       weights=safety[:, k])[0] for k in range(2)
    ])
    probability = np.divide(successes, count[None, :, :],
                            out=np.full_like(successes, np.nan),
                            where=count[None, :, :] > 0)
    return probability, count


def heatmap(axis, values, pm, ratio, title, label, cmap="viridis",
            vmin=0, vmax=1):
    image = axis.imshow(values, origin="lower", aspect="auto", cmap=cmap,
                        extent=(ratio[0], ratio[-1], pm[0], pm[-1]),
                        vmin=vmin, vmax=vmax)
    axis.set(title=title, xlabel="motor_ratio", ylabel="Pm [MW]")
    bar = axis.figure.colorbar(image, ax=axis, fraction=.046, pad=.04)
    bar.set_label(label)


def save_heatmaps(out, pm, ratio, q, mc, counts, episode):
    names = ("Q0", "Q1")
    for k, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(8, 6))
        heatmap(ax, q[k], pm, ratio,
                f"MultiCritic TD3 {name} (min of TD3 twins, episode {episode})",
                "Q value")
        fig.tight_layout(); fig.savefig(out / f"td3_{name.lower()}_heatmap.png", dpi=200)
        plt.close(fig)

    joint = np.min(q, axis=0)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    heatmap(axes[0, 0], q[0], pm, ratio, f"TD3 Q0 (episode {episode})", "Q value")
    heatmap(axes[0, 1], q[1], pm, ratio, f"TD3 Q1 (episode {episode})", "Q value")
    heatmap(axes[1, 0], mc[0], pm, ratio,
            "Monte Carlo: generator angle safety", "Safety probability")
    heatmap(axes[1, 1], mc[1], pm, ratio,
            "Monte Carlo: motor slip safety", "Safety probability")
    fig.savefig(out / "td3_mc_heatmap_comparison.png", dpi=200)
    plt.close(fig)

    errors = q - mc
    lim = np.nanmax(np.abs(errors))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    heatmap(axes[0], errors[0], pm, ratio,
            "TD3 Q0 - MC angle safety", "Probability difference",
            "coolwarm", -lim, lim)
    heatmap(axes[1], errors[1], pm, ratio,
            "TD3 Q1 - MC slip safety", "Probability difference",
            "coolwarm", -lim, lim)
    fig.savefig(out / "td3_mc_error_heatmap.png", dpi=200)
    plt.close(fig)
    np.savez_compressed(out / "multicritic_heatmap_values.npz", pm_mw=pm,
                        motor_ratio=ratio, q0=q[0], q1=q[1], q_joint=joint,
                        mc_angle_probability=mc[0],
                        mc_slip_probability=mc[1], mc_samples=counts)


def fixed_ratio_curve(out, critic, state_file, sample_pm, sample_ratio, safety,
                      run_config, target=.2, half_width=.01, episode=0):
    pm, ratio, q = evaluate_grid(critic, state_file, run_config)
    if len(ratio) != 1 or not np.isclose(ratio[0], target):
        raise ValueError(f"Curve state grid is not motor_ratio={target}: {state_file}")
    take = np.abs(sample_ratio - target) <= half_width
    count = np.histogram(sample_pm[take], bins=grid_edges(pm))[0]
    successes = np.stack([
        np.histogram(sample_pm[take], bins=grid_edges(pm),
                     weights=safety[take, k])[0] for k in range(2)
    ])
    mc = np.divide(successes, count[None, :],
                   out=np.full_like(successes, np.nan),
                   where=count[None, :] > 0)
    low0, high0 = wilson(successes[0], count)
    low1, high1 = wilson(successes[1], count)
    q0, q1 = q[0, :, 0], q[1, :, 0]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(pm, q0, "o-", color="tab:blue", ms=3,
            label="TD3 Q0: angle safety")
    ax.plot(pm, q1, "s-", color="tab:orange", ms=3,
            label="TD3 Q1: slip safety")
    ax.plot(pm, mc[0], ".-", color="navy", label="MC: angle safety")
    ax.plot(pm, mc[1], ".-", color="darkorange", label="MC: slip safety")
    ax.fill_between(pm, low0, high0, color="tab:blue", alpha=.12,
                    label="MC angle 95% Wilson CI")
    ax.fill_between(pm, low1, high1, color="tab:orange", alpha=.12,
                    label="MC slip 95% Wilson CI")
    ax.set(xlabel="Pm [MW]", ylabel="Q value / safety probability",
           ylim=(-.02, 1.02),
           title=(f"TD3 vs Monte Carlo (episode {episode}, "
                  f"nominal motor_ratio={target:g})"))
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(out / "td3_mc_pm_curve_motor_ratio_0p2.png", dpi=200)
    plt.close(fig)
    with (out / "td3_mc_pm_curve_motor_ratio_0p2.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("pm_mw", "nominal_motor_ratio", "q0_angle",
                         "q1_slip", "mc_angle_probability",
                         "mc_angle_ci95_low", "mc_angle_ci95_high",
                         "mc_slip_probability", "mc_slip_ci95_low",
                         "mc_slip_ci95_high", "mc_samples"))
        writer.writerows(zip(pm, np.full_like(pm, target), q0, q1, mc[0],
                             low0, high0, mc[1], low1, high1, count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=(
        "logs/TD3/case1/multicritic_jointunsafe_36w_150k/0902_215757"))
    parser.add_argument("--heatmap-states", default=(
        "initial_state_data/initial_states_pm300-450_51_mr0-0p4_51.npz"))
    parser.add_argument("--curve-states", default=(
        "initial_state_data/initial_states_pm300-450_31_mr0p2.npz"))
    parser.add_argument("--motor-ratio", type=float, default=.2)
    parser.add_argument("--ratio-half-width", type=float, default=.01)
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint-episode", type=int, default=150000)
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    checkpoint = run / f"agent-{args.checkpoint_episode}"
    metrics = run / "metrics.csv"
    for path in (checkpoint, metrics, Path(args.heatmap_states),
                 Path(args.curve_states)):
        if not path.is_file():
            raise FileNotFoundError(path)
    out = Path(args.output_dir).resolve() if args.output_dir else run / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    critic = load_critic(checkpoint)
    config_path = run / "config.json"
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    pm, ratio, q = evaluate_grid(
        critic, Path(args.heatmap_states), run_config)
    sample_pm, sample_ratio, safety = read_metrics(
        metrics, max_episodes=args.checkpoint_episode)
    mc, counts = binned_mc(sample_pm, sample_ratio, safety, pm, ratio)
    save_heatmaps(out, pm, ratio, q, mc, counts, args.checkpoint_episode)
    fixed_ratio_curve(out, critic, Path(args.curve_states), sample_pm,
                      sample_ratio, safety, run_config, args.motor_ratio,
                      args.ratio_half_width, args.checkpoint_episode)
    metadata = {"run": str(run), "checkpoint": str(checkpoint),
                "episodes": int(len(safety)), "action": 0,
                "checkpoint_episode": args.checkpoint_episode,
                "time_state_divisor": run_config.get("time_state_divisor", 1.0),
                "time_state_mode": run_config.get("time_state_mode", "elapsed"),
                "td3_states": "nominal P0=1500 MW, nominal motor_ratio",
                "monte_carlo": "saved training samples with P0 and motor-ratio noise",
                "curve_ratio_half_width": args.ratio_half_width}
    (out / "evaluation_conditions.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved plots and numerical data to {out}")


if __name__ == "__main__":
    main()
