#!/usr/bin/env python3
"""Generate and locally save Julia initial states over a Pm/ratio grid."""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from datetime import datetime
from pathlib import Path

import numpy as np

from main_training_TD3 import JuliaEnv, STATE_PROFILES, default_config


def _split(values, parts):
    return [chunk.tolist() for chunk in np.array_split(values, parts) if len(chunk)]


def _generate_chunk(pm_values, ratio_values, samples_per_point, p0_mean,
                    p0_std, motor_ratio_std, seed, worker_id, state_profile):
    config = default_config()
    config["check_params"] = list(STATE_PROFILES[state_profile])
    worker_seed = seed + 100_000 * worker_id
    env = JuliaEnv(
        cases=config["case"], check_key=config["check_params"],
        act_key=config["act_key"], dt=config["dt"], T=config["T"],
        T_pre=config["T_pre"], model_dir=Path(__file__).resolve().parent,
        seed=worker_seed, pm_min=pm_values[0], pm_max=pm_values[0],
        motor_ratio_min=ratio_values[0], motor_ratio_max=ratio_values[0],
        p0_mean=p0_mean, p0_std=p0_std, motor_ratio_std=motor_ratio_std,
        motor_ratio_clip_min=0.0, motor_ratio_clip_max=0.4,
        # State caches remain checkpoint-independent. Plotting applies the
        # time encoding recorded in each training run's config.json.
        time_state_divisor=1.0, time_state_mode="elapsed")

    records = []
    for pm in pm_values:
        for nominal_ratio in ratio_values:
            env.pm_min = env.pm_max = float(pm)
            env.motor_ratio_min = env.motor_ratio_max = float(nominal_ratio)
            for sample in range(samples_per_point):
                state = env.reset()
                records.append(dict(
                    pm_mw=float(env.pm_mw),
                    nominal_motor_ratio=float(env.nominal_motor_ratio),
                    sample=sample,
                    p0_mw=float(env.p0_mw),
                    motor_ratio=float(env.motor_ratio),
                    state=state.astype(np.float32),
                ))
        print(f"worker={worker_id} completed Pm={pm:.6g} MW", flush=True)
    return records


def generate(args):
    pm_values = np.linspace(args.pm_min, args.pm_max, args.pm_points)
    ratio_values = np.linspace(args.motor_ratio_min, args.motor_ratio_max,
                               args.motor_ratio_points)
    chunks = _split(pm_values, min(args.workers, len(pm_values)))
    arguments = [
        (chunk, ratio_values.tolist(), args.samples_per_point, args.p0_mean,
         args.p0_std, args.motor_ratio_std, args.seed, worker_id,
         args.state_profile)
        for worker_id, chunk in enumerate(chunks)
    ]
    if len(arguments) == 1:
        grouped = [_generate_chunk(*arguments[0])]
    else:
        context = mp.get_context("spawn")
        with context.Pool(len(arguments)) as pool:
            grouped = pool.starmap(_generate_chunk, arguments)
    records = [record for group in grouped for record in group]
    records.sort(key=lambda item: (item["pm_mw"],
                                   item["nominal_motor_ratio"], item["sample"]))
    return records, pm_values, ratio_values


def save_dataset(records, pm_values, ratio_values, args):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or f"initial_states_{timestamp}"
    csv_path, npz_path = output_dir / f"{stem}.csv", output_dir / f"{stem}.npz"
    json_path = output_dir / f"{stem}.json"

    states = np.stack([record["state"] for record in records])
    pm_mw = np.asarray([record["pm_mw"] for record in records])
    nominal_ratio = np.asarray(
        [record["nominal_motor_ratio"] for record in records])
    sample = np.asarray([record["sample"] for record in records], dtype=np.int32)
    p0_mw = np.asarray([record["p0_mw"] for record in records])
    effective_ratio = np.asarray([record["motor_ratio"] for record in records])
    state_names = (*STATE_PROFILES[args.state_profile],
                   "Pm_pu", "P0_pu", "motor_ratio")
    if states.shape[1] != len(state_names):
        raise ValueError(
            f"State width {states.shape[1]} does not match {state_names}")

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("pm_mw", "nominal_motor_ratio", "sample", "p0_mw",
                         "effective_motor_ratio",
                         *(f"state_{name}" for name in state_names)))
        for index in range(len(records)):
            writer.writerow((pm_mw[index], nominal_ratio[index], sample[index],
                             p0_mw[index], effective_ratio[index], *states[index]))

    np.savez_compressed(
        npz_path, states=states, state_names=np.asarray(state_names),
        pm_mw=pm_mw, nominal_motor_ratio=nominal_ratio, sample=sample,
        p0_mw=p0_mw, motor_ratio=effective_ratio,
        pm_grid=pm_values, motor_ratio_grid=ratio_values)
    metadata = dict(
        created_at=timestamp, records=len(records),
        state_profile=args.state_profile, state_names=state_names,
        pm_range=[args.pm_min, args.pm_max], pm_points=args.pm_points,
        motor_ratio_range=[args.motor_ratio_min, args.motor_ratio_max],
        motor_ratio_points=args.motor_ratio_points,
        samples_per_point=args.samples_per_point,
        p0_mean_mw=args.p0_mean, p0_std_mw=args.p0_std,
        motor_ratio_std=args.motor_ratio_std, seed=args.seed,
        time_state_divisor=1.0,
        csv=str(csv_path), npz=str(npz_path))
    json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    return csv_path, npz_path, json_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pm-min", type=float, default=300.0)
    parser.add_argument("--pm-max", type=float, default=450.0)
    parser.add_argument("--pm-points", type=int, default=51)
    parser.add_argument("--motor-ratio-min", type=float, default=0.0)
    parser.add_argument("--motor-ratio-max", type=float, default=0.4)
    parser.add_argument("--motor-ratio-points", type=int, default=51)
    parser.add_argument("--samples-per-point", type=int, default=1)
    parser.add_argument("--p0-mean", type=float, default=1500.0)
    parser.add_argument("--p0-std", type=float, default=0.0,
                        help="Use 50 to reproduce training uncertainty")
    parser.add_argument("--motor-ratio-std", type=float, default=0.0,
                        help="Use 0.05 to reproduce training uncertainty")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--state-profile", choices=tuple(STATE_PROFILES),
                        default="legacy7")
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--output-dir", default="initial_state_data")
    parser.add_argument("--name", default=None,
                        help="Output basename without extension")
    args = parser.parse_args()
    if args.pm_min > args.pm_max:
        parser.error("pm-min must not exceed pm-max")
    if not (0 <= args.motor_ratio_min <= args.motor_ratio_max <= 0.4):
        parser.error("motor-ratio range must be inside [0, 0.4]")
    if min(args.pm_points, args.motor_ratio_points,
           args.samples_per_point, args.workers) < 1:
        parser.error("point, sample, and worker counts must be positive")
    if args.p0_std < 0 or args.motor_ratio_std < 0:
        parser.error("standard deviations must not be negative")
    return args


def main():
    args = parse_args()
    records, pm_values, ratio_values = generate(args)
    paths = save_dataset(records, pm_values, ratio_values, args)
    print(f"Saved {len(records)} initial states:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
