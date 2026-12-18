"""Record which storage devices were serialized before CPU remapping."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from evaluate_checkpoints import PACKAGE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=PACKAGE / "data")
    args = parser.parse_args()
    comparison = args.data / "comparison"
    source = pd.read_csv(comparison / "checkpoint_training_records.csv")
    rows = []
    for row in source.itertuples():
        locations = set()

        def collect(storage, location):
            locations.add(location)
            return storage

        path = args.project / row.checkpoint
        torch.load(path, map_location=collect, weights_only=True)
        rows.append({
            "method": row.method, "episode": row.episode, "checkpoint": row.checkpoint,
            "original_storage_devices": ";".join(sorted(locations)),
            "cuda_used": any(device.startswith("cuda:") for device in locations),
        })
    pd.DataFrame(rows).to_csv(comparison / "checkpoint_storage_devices.csv", index=False)


if __name__ == "__main__":
    main()
