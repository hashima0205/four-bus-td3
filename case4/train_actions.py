"""Train Case 4 with a horizon curriculum and retry failed physical scenarios."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from case2.train_actions import main


if __name__ == "__main__":
    main(curriculum=True, entrypoint=__file__)
