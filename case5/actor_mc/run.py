"""Independent stratified simulation, with each completed trial committed to SQLite."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
PY_WORKER = None
DATABASE = None
SEED = 44122026
PM = np.linspace(300., 450., 51)
RATIO = np.linspace(0., .4, 51)
COLUMNS = (
    "trial_id", "grid_id", "replicate", "pm_mw", "nominal_p0_mw", "nominal_motor_ratio",
    "sim_p0_mw", "sim_motor_ratio", "initial_V4", "initial_Eqp", "initial_Xoxl",
    "initial_time_remaining", "initial_Pm_pu", "initial_P0_pu", "initial_motor_ratio",
    "evaluation_end_s", "end_time_s", "angle_safe", "slip_safe", "reason", "steps",
    "terminal_angle_rad", "terminal_slip", "x14_before", "x14_after", "ltc_reference",
    "seed", "retries", "redrawn", "errors_json", "status",
)
INTEGER = {"trial_id", "grid_id", "replicate", "angle_safe", "slip_safe", "steps", "seed", "retries", "redrawn"}
STRING = {"reason", "errors_json", "status"}


def connect(path):
    con = sqlite3.connect(path, timeout=90)
    con.execute("PRAGMA busy_timeout = 90000")
    con.execute("PRAGMA synchronous = NORMAL")
    return con


def initialize(project, database, model_env):
    global PY_WORKER, DATABASE
    sys.path.insert(0, str(project))
    import run_td3_measurement_legacy7_1m
    from juliacall import Main as julia

    julia.seval("import Pkg")
    julia.Pkg.activate(str(model_env))
    julia.include(str(project / "VoltageStabilityExample.jl"))
    julia.include(str(Path(__file__).with_name("mc_trajectory.jl")))
    PY_WORKER = julia.mc_trajectory
    DATABASE = connect(database)


def simulate(grid_id, replicate):
    p, r = divmod(grid_id, 51)
    pm, nominal_ratio = float(PM[p]), float(RATIO[r])
    trial_id = replicate * 2601 + grid_id
    issues = []
    for attempt in range(21):
        streams = np.random.SeedSequence([SEED, grid_id, replicate, attempt]).spawn(3)
        rng = np.random.default_rng(streams[1])
        demand = 1500. + rng.normal(0., 15.)
        ratio = float(np.clip(nominal_ratio + rng.normal(0., .05), 0., .4))
        try:
            details = tuple(PY_WORKER(pm, float(demand), ratio, nominal_ratio))
        except Exception as error:
            message = str(error).splitlines()[0]
            if "DAE integration failed:" not in message and "equilibrium point did not converge" not in message:
                raise
            issues.append({"attempt": attempt, "sim_p0_mw": demand, "sim_motor_ratio": ratio, "error": message})
            continue
        v4, eqp, xoxl, end, angle, slip, reason, steps, delta, s, x_before, x_after, ltc = details
        common = (trial_id, grid_id, replicate, pm, 1500., nominal_ratio, demand, ratio)
        return (*common, v4, eqp, xoxl, 3.8, pm / 100., 15., nominal_ratio, 390.,
                end, int(angle), int(slip), str(reason), int(steps), delta, s, x_before, x_after,
                ltc, SEED, attempt, int(attempt > 0), json.dumps(issues, ensure_ascii=False), "valid")
    return (trial_id, grid_id, replicate, pm, 1500., nominal_ratio, demand, ratio,
            None, None, None, 3.8, pm / 100., 15., nominal_ratio, 390.,
            None, None, None, "solver_exhausted", None, None, None, None, None, None,
            SEED, 20, 1, json.dumps(issues, ensure_ascii=False), "failed")


def run_chunk(chunk):
    inserted = 0
    for trial in chunk:
        row = simulate(*trial)
        with DATABASE:
            DATABASE.execute("INSERT INTO trials VALUES (" + ",".join("?" for _ in COLUMNS) + ")", row)
        inserted += 1
    return inserted


def create_schema(con):
    attrs = [f"{x} " + ("INTEGER PRIMARY KEY" if x == "trial_id" else
                       "INTEGER" if x in INTEGER else "TEXT" if x in STRING else "REAL") for x in COLUMNS]
    con.execute(f"CREATE TABLE IF NOT EXISTS trials ({', '.join(attrs)}, UNIQUE(grid_id,replicate))")


def status(con):
    completed, valid, failed, retried, errors = con.execute(
        "SELECT COUNT(*), COALESCE(SUM(status='valid'),0), COALESCE(SUM(status='failed'),0), "
        "COALESCE(SUM(retries>0),0), COALESCE(SUM(retries+(status='failed')),0) FROM trials"
    ).fetchone()
    return dict(completed=completed, valid=valid, failed=failed, retried_trials=retried, solver_errors=errors)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def execute(args):
    out = args.output.resolve()
    project = args.project.resolve()
    model_env = args.model_env.resolve()
    out.mkdir(parents=True, exist_ok=True)
    database = out / "independent_trials.sqlite"
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with connect(database) as con:
            con.execute("PRAGMA journal_mode=WAL")
            create_schema(con)
            con.commit()
            source = project / "VoltageStabilityExample.jl"
            metadata = {
                "source_id": "actor_case5_390s_44122026",
                "seed": SEED, "rng": "NumPy PCG64 SeedSequence([seed,grid_id,replicate,attempt]).spawn(3)[1]",
                "sampling": "stratified_grid", "independent_of_training": True,
                "supplementary_action": "Case5 deterministic Actor every second", "model_sha256": "423994626cb3182d4d63278a5e03cfcdc1a3e3848b640e85c22cf68a68d41ba7", "weights_sha256": hashlib.sha256(Path(__file__).with_name("weights.jl").read_bytes()).hexdigest(), "event_s": 10, "end_s": 390, "dt_s": 1,
                "angle_threshold_rad": 10, "slip_threshold": 1, "common_absorption": True,
                "measure_both_at_termination": True, "p0_mean_mw": 1500, "p0_noise_sd_mw": 15,
                "ratio_noise_sd": .05, "ratio_clip": [0, .4],
                "initial_dynamic_state": "perturbed_equilibrium", "nominal_observation_parameters": True,
                "solver_max_retries": 20, "retry_policy": "Keep grid and horizon, resample only uncertain parameters",
                "simulator_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "driver_sha256": hashlib.sha256(Path(__file__).with_name("mc_trajectory.jl").read_bytes()).hexdigest(),
                "julia_project": str(model_env), "grid_shape": [51, 51], "sweep": "replicate then permuted grid",
            }
            config_path = out / "metadata.json"
            if config_path.is_file() and json.loads(config_path.read_bytes()) != metadata:
                raise RuntimeError("Saved simulation settings differ")
            write_json(config_path, metadata)
            grid = args.grid_ids or np.random.default_rng(SEED).permutation(2601).tolist()
            old_keys = {x for x, in con.execute("SELECT trial_id FROM trials")}
            group = [(gid, k) for k in range(args.trials) for gid in grid if k * 2601 + gid not in old_keys]
            start = time.monotonic()
            prior = status(con)
            if not group:
                print("All requested trials already committed.", prior, flush=True)
                return
            target = len(group) + prior["completed"]
            launched_at = datetime.now(timezone.utc).isoformat()
            with (out / "sessions.jsonl").open("a", encoding="utf-8") as sessions:
                sessions.write(json.dumps(dict(event="start", wall_utc=launched_at, workers=args.workers,
                                               todo=len(group), before=prior)) + "\n")
            chunks = (group[i:i+12] for i in range(0, len(group), 12))
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=initialize,
                                     initargs=(project, database, model_env)) as pool:
                pending = {pool.submit(run_chunk, chunk) for chunk in (next(chunks, None) for _ in range(args.workers)) if chunk}
                last_report = 0.
                while pending:
                    done, pending = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                        chunk = next(chunks, None)
                        if chunk:
                            pending.add(pool.submit(run_chunk, chunk))
                    elapsed = time.monotonic() - start
                    if elapsed - last_report >= 15 or not pending:
                        current = dict(status(con), target=target, elapsed_session_s=elapsed,
                                       launched_at_utc=launched_at, workers=args.workers)
                        write_json(out / "progress.json", current)
                        print(current, flush=True)
                        last_report = elapsed
            with (out / "sessions.jsonl").open("a", encoding="utf-8") as sessions:
                sessions.write(json.dumps(dict(event="finish", wall_utc=datetime.now(timezone.utc).isoformat(),
                                               elapsed_s=time.monotonic()-start, after=status(con))) + "\n")
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--model-env", type=Path, default=Path("julia_env"))
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--grid-ids", nargs="+", type=int)
    args = parser.parse_args()
    if args.trials < 1 or args.workers < 1 or args.workers > len(os.sched_getaffinity(0)):
        parser.error("Invalid trial or worker count")
    if args.grid_ids and (len(args.grid_ids) != len(set(args.grid_ids)) or not all(0 <= i < 2601 for i in args.grid_ids)):
        parser.error("Grid IDs must be distinct and between 0 and 2600")
    execute(args)


if __name__ == "__main__":
    main()
