"""Compute equally weighted cell MAE on the same simulator trials for every model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_checkpoints import PACKAGE, digest, forecast, read_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=PACKAGE / "data")
    args = parser.parse_args()
    torch.set_num_threads(1)
    project = args.project.resolve()
    mc_dir = args.data / "monte_carlo"
    with np.load(mc_dir / "monte_carlo.npz") as mc, np.load(mc_dir / "matched_states.npz") as matched:
        count, reference, mask = mc["count"].ravel(), mc["probability"].reshape(2, -1), mc["eligible"].ravel()
        states, cell = matched["states"], matched["cell_index"]
    if not mask.any():
        raise ValueError("No cells meet the declared simulation count threshold")
    assert np.array_equal(np.bincount(cell, minlength=len(count)), count)
    out = args.data / "comparison"
    records = pd.read_csv(out / "checkpoint_training_records.csv")
    mae = []
    cell_means = []
    for row in records.itertuples():
        config = json.loads((args.data / row.method / "run_config.json").read_bytes())
        checkpoint = project / row.checkpoint
        if digest(checkpoint) != row.checkpoint_sha256:
            raise ValueError(f"Checkpoint checksum mismatch: {checkpoint}")
        model, _ = read_model(project, checkpoint, config)
        q = forecast(model, states).min(axis=0)
        if ((q < 0) | (q > 1)).any():
            print(f"Unclipped values outside [0, 1]: {checkpoint}")
        totals = np.stack([np.bincount(cell, weights=values, minlength=len(count)) for values in q.T])
        means = np.divide(totals, count, out=np.full(totals.shape, np.nan), where=count > 0)
        mae.append(np.abs(means[:, mask] - reference[:, mask]).mean(axis=1))
        cell_means.append(means.reshape(2, 51, 51))
    records[["mae_generator", "mae_motor"]] = np.stack(mae)
    records["evaluation_points"] = int(mask.sum())
    records["mc_trial_count_in_eligible_cells"] = int(count[mask].sum())
    records.to_csv(out / "mae.csv", index=False)
    np.savez_compressed(out / "matched_critic_means.npz", probability=np.stack(cell_means),
                        method=records.method.to_numpy(dtype=str), episode=records.episode.to_numpy(),
                        eligible=mask.reshape(51, 51))


if __name__ == "__main__":
    main()
