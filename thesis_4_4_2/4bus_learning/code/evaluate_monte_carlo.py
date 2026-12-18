"""Aggregate an independent simulator export and retain the states used for MAE."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_checkpoints import EVENT_SECONDS, HAZARDS, PACKAGE, PLOT_SECONDS, STATE_NAMES, digest

EXPECTED = {
    "independent_of_training": True, "supplementary_action": 0,
    "event_s": EVENT_SECONDS, "end_s": PLOT_SECONDS, "dt_s": 1,
    "angle_threshold_rad": 10, "slip_threshold": 1,
    "common_absorption": True, "measure_both_at_termination": True,
    "p0_mean_mw": 1500, "p0_noise_sd_mw": 15, "ratio_noise_sd": .05,
    "ratio_clip": [0, .4], "initial_dynamic_state": "perturbed_equilibrium",
    "nominal_observation_parameters": True, "solver_max_retries": 20,
    "simulator_sha256": "31655de4159e4568ffc51565dd9f9730fd70d7b0546fa2f7b27f42b0c221ba3b",
}
COORDINATES = ["pm_mw", "nominal_motor_ratio"]
STATE_COLUMNS = ["initial_" + name for name in STATE_NAMES]
LIMITS = ((300., 450.), (0., .4))


def read_samples(path, metadata):
    for key, expected in EXPECTED.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Incompatible MC metadata: {key} (expected {expected!r})")
    if not metadata.get("source_id") or type(metadata.get("seed")) is not int or metadata["seed"] == 11:
        raise ValueError("Record a source ID and an independent evaluation seed")
    columns = ["trial_id", *COORDINATES, *STATE_COLUMNS, *HAZARDS]
    samples = pd.read_csv(path, usecols=columns)
    if samples.trial_id.duplicated().any() or not len(samples):
        raise ValueError("Expected one row per distinct completed trial")
    if not np.isfinite(samples[[*COORDINATES, *STATE_COLUMNS, *HAZARDS]].to_numpy()).all():
        raise ValueError("Nonfinite sample value")
    if not samples[HAZARDS].isin([0, 1]).all().all():
        raise ValueError("Safety labels must be binary")
    for k, (low, high) in zip(COORDINATES, LIMITS):
        if not samples[k].between(low, high).all():
            raise ValueError(f"Out of range: {k}")
    states = samples[STATE_COLUMNS].to_numpy(dtype=np.float32)
    if not (np.allclose(states[:, 3], 3.8) and np.allclose(states[:, 4] * 100, samples.pm_mw)
            and np.allclose(states[:, 5], 15) and np.allclose(states[:, 6], samples.nominal_motor_ratio)):
        raise ValueError("Critic inputs disagree with the nominal coordinates or evaluation time")
    return samples, states


def aggregate(source, metadata_path, output, min_trials):
    metadata = json.loads(metadata_path.read_bytes())
    samples, states = read_samples(source, metadata)
    method = metadata.get("sampling")
    if method == "stratified_grid":
        centers = [np.linspace(low, high, 51) for low, high in LIMITS]
        edges = [np.r_[axis[0], (axis[1:] + axis[:-1]) / 2, axis[-1]] for axis in centers]
    elif method == "uniform_bins":
        edges = [np.linspace(low, high, 52) for low, high in LIMITS]
        centers = [(edge[1:] + edge[:-1]) / 2 for edge in edges]
    else:
        raise ValueError("Set sampling to stratified_grid or uniform_bins")
    index = [np.searchsorted(edge[1:-1], samples[name], side="right")
             for name, edge in zip(COORDINATES, edges)]
    if method == "stratified_grid":
        for centers_axis, ix, key in zip(centers, index, COORDINATES):
            if not np.allclose(centers_axis[ix], samples[key], atol=1e-10, rtol=0):
                raise ValueError("Stratified samples must lie on grid points")
    cell = index[0] * 51 + index[1]
    n = np.bincount(cell, minlength=2601).reshape(51, 51)
    safe = np.stack([np.bincount(cell, weights=samples[name], minlength=2601).reshape(51, 51)
                     for name in HAZARDS]).astype(int)
    p = np.divide(safe, n, out=np.full(safe.shape, np.nan), where=n > 0)
    se = np.sqrt(np.divide(p * (1 - p), n, out=np.full(safe.shape, np.nan), where=n > 0))
    eligible = n >= min_trials
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "monte_carlo.npz", pm_mw=centers[0],
                        nominal_motor_ratio=centers[1], pm_edges=edges[0], ratio_edges=edges[1],
                        count=n, safe_count=safe, probability=p, standard_error=se, eligible=eligible)
    np.savez_compressed(output / "matched_states.npz", states=states, cell_index=cell)
    a, b = np.meshgrid(*centers, indexing="ij")
    pd.DataFrame({
        "pm_mw": a.ravel(), "nominal_motor_ratio": b.ravel(),
        "pm_low_mw": np.repeat(edges[0][:-1], 51), "pm_high_mw": np.repeat(edges[0][1:], 51),
        "ratio_low": np.tile(edges[1][:-1], 51), "ratio_high": np.tile(edges[1][1:], 51),
        "n": n.ravel(), "angle_safe_n": safe[0].ravel(), "slip_safe_n": safe[1].ravel(),
        "angle_safe_probability": p[0].ravel(), "slip_safe_probability": p[1].ravel(),
        "angle_standard_error": se[0].ravel(), "slip_standard_error": se[1].ravel(),
        "included_in_mae": eligible.ravel(),
    }).to_csv(output / "monte_carlo.csv", index=False)
    metadata.update(source_sha256=digest(source), metadata_sha256=digest(metadata_path),
                    min_trials_per_cell=min_trials, trial_count=int(n.sum()),
                    eligible_cell_count=int(eligible.sum()), weighting="equal eligible cells")
    (output / "conditions.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--output", type=Path, default=PACKAGE / "data" / "monte_carlo")
    parser.add_argument("--min-trials", type=int, default=30)
    args = parser.parse_args()
    if args.min_trials < 1:
        parser.error("--min-trials must be positive")
    aggregate(args.samples, args.metadata, args.output, args.min_trials)


if __name__ == "__main__":
    main()
