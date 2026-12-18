"""Evaluate a deterministic Case 3 actor on fixed held-out scenarios."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import repeat
import json
import multiprocessing as mp
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from case1 import train_terminal_return as simulation
import numpy as np


_ACTOR = _CRITIC = _TORCH = None


def initialize_worker(config, checkpoint):
    global _ACTOR, _CRITIC, _TORCH
    simulation.init_rollout(config)
    import torch
    from agent.TD3_multiCritic32 import Actor, MultiCritic

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["state-names"] != config["state_names"]:
        raise ValueError("Checkpoint and simulator input columns differ")
    state_dim = len(config["state_names"])
    action_dim = len(config["act_key"])
    _ACTOR = Actor(state_dim, action_dim, config["max_action"], saved["hidden-units"]).eval()
    _CRITIC = MultiCritic(state_dim, action_dim, 2, saved["hidden-units"]).eval()
    _ACTOR.load_state_dict(saved["actor-weights"])
    _CRITIC.load_state_dict(saved["critic-weights"])
    _TORCH = torch


def evaluate_scenario(seed, scenario):
    env = simulation._INITIAL_ENV
    env.rng, env.measurement_rng = map(
        np.random.default_rng, np.random.SeedSequence([seed, scenario]).spawn(2))
    state = env.reset()
    with _TORCH.inference_mode():
        tensor = _TORCH.from_numpy(state)[None, :]
        action = _ACTOR(tensor)
        initial_action = float(action[0, 0])
        q = _TORCH.minimum(*_CRITIC(tensor, action))[0].tolist()
        for _ in range(simulation._MAX_STEPS):
            state, reward, done = env.step(action[0].numpy())
            if done:
                return (
                    scenario, env.pm_mw, env.nominal_motor_ratio, env.p0_mw, env.motor_ratio,
                    initial_action, *q, int(reward[0]), int(reward[1]), float(env.env.t),
                )
            action = _ACTOR(_TORCH.from_numpy(state)[None, :])
    raise RuntimeError(f"Evaluation scenario {scenario} did not terminate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--eval-seed", type=int, required=True)
    parser.add_argument("--scenarios", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    checkpoint = args.run / f"agent-{args.episodes}"
    output = args.run / "evaluation.csv"
    temporary = output.with_suffix(".tmp")
    with (
        temporary.open("w", newline="", encoding="utf-8") as file,
        ProcessPoolExecutor(
            max_workers=min(args.workers, args.scenarios), mp_context=mp.get_context("spawn"),
            initializer=initialize_worker, initargs=(config, checkpoint),
        ) as pool,
    ):
        writer = csv.writer(file)
        writer.writerow((
            "scenario", "pm_mw", "nominal_motor_ratio", "sim_p0_mw", "sim_motor_ratio",
            "initial_action", "q0", "q1", "angle_safe", "slip_safe", "end_time",
        ))
        writer.writerows(pool.map(evaluate_scenario, repeat(args.eval_seed, args.scenarios),
                                 range(1, args.scenarios + 1), chunksize=8))
    temporary.replace(output)
    print(f"Evaluation completed: {args.scenarios} scenarios in {output}", flush=True)


if __name__ == "__main__":
    main()
