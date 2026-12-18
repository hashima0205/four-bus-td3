"""Train Case 9 with per-rollout end times drawn from a clipped normal distribution."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from case2.train_actions import main


if __name__ == "__main__":
    main(curriculum=True, entrypoint=__file__, case_number=9)
