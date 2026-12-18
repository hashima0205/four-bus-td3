"""Time feature shared by TD3 observations and evaluation grids."""

import numpy as np


def encode_time(timestamp, mode, divisor, horizon):
    if mode == "remaining":
        timestamp = np.maximum(0.0, horizon - timestamp)
    elif mode != "elapsed":
        raise ValueError(f"Unknown time_state_mode: {mode!r}")
    return timestamp / divisor
