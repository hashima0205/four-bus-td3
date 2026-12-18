"""Train Case 3 with Main01 actions and the measured terminal-return targets."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from case2.train_actions import main


if __name__ == "__main__":
    main(terminal_return=True, entrypoint=__file__)
