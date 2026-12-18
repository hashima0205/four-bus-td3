"""Run Case 3 from fresh weights for each seed and compare the final policies."""

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CASE3 = ROOT / "case3"
EVAL_SEED = 20261127
PHYSICAL_COLUMNS = ("scenario", "pm_mw", "nominal_motor_ratio", "sim_p0_mw", "sim_motor_ratio")
SCORES = ("angle_safe_rate", "slip_safe_rate", "joint_safe_rate", "angle_brier", "slip_brier",
          "mean_initial_action")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def completed_run(directory, seed, episodes):
    for config_path in sorted(directory.glob("*/config.json"), reverse=True):
        config = json.loads(config_path.read_text())
        if (config["seed"], config["episodes"], config["learning_method"]) != (
            seed, episodes, "terminal_monte_carlo",
        ):
            continue
        run = config_path.parent
        checkpoint = run / f"agent-{episodes}"
        metrics = run / "metrics.csv"
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0 or not metrics.is_file():
            continue
        with metrics.open("rb") as file:
            length = file.seek(0, 2)
            file.seek(max(0, length - 4096))
            rows = file.read().splitlines()
        if rows and rows[-1].split(b",", 1)[0] == str(episodes).encode():
            return run
    return None


def evaluate_result(run, seed, scenarios):
    with (run / "evaluation.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if [int(row["scenario"]) for row in rows] != list(range(1, scenarios + 1)):
        raise RuntimeError(f"Evaluation scenarios are incomplete in {run}")
    angles = [int(row["angle_safe"]) for row in rows]
    slips = [int(row["slip_safe"]) for row in rows]
    result = dict(
        seed=seed, scenarios=scenarios, angle_safe_rate=mean(angles), slip_safe_rate=mean(slips),
        joint_safe_rate=mean(a * s for a, s in zip(angles, slips)),
        angle_brier=mean((float(row["q0"]) - label)**2 for row, label in zip(rows, angles)),
        slip_brier=mean((float(row["q1"]) - label)**2 for row, label in zip(rows, slips)),
        mean_initial_action=mean(float(row["initial_action"]) for row in rows),
        run=str(run),
    )
    physical_conditions = [tuple(row[column] for column in PHYSICAL_COLUMNS) for row in rows]
    return result, physical_conditions


def save_summary(output, results):
    target = output / "seed_summary.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary.replace(target)
    statistics = {}
    for score in SCORES:
        values = [result[score] for result in results]
        statistics[score] = dict(mean=mean(values), min=min(values), max=max(values),
                                 standard_deviation=stdev(values) if len(values) > 1 else None)
    write_json(output / "summary.json", dict(seeds=[row["seed"] for row in results],
                                             statistics=statistics))


def sweep(args):
    output = args.output.resolve()
    source = CASE3 / "logs/main01_3000k/action_settings_main01.json"
    snapshot = output / "action_settings_main01.json"
    settings = source.read_bytes()
    if not snapshot.exists():
        snapshot.write_bytes(settings)
    plan = dict(seeds=args.seeds, episodes_per_seed=args.episodes, workers=args.workers,
                evaluation_seed=EVAL_SEED, evaluation_scenarios=args.scenarios,
                settings_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
    plan_path = output / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"This output directory contains a different experiment: {output}")
    else:
        write_json(plan_path, plan)

    progress = dict(**plan, completed_seeds=[], active_seed=None, status="starting")
    progress_path = output / "progress.json"
    results = []
    reference = None
    try:
        for seed in args.seeds:
            directory = output / f"seed-{seed:02}"
            directory.mkdir(exist_ok=True)
            progress.update(active_seed=seed, status="training")
            write_json(progress_path, progress)
            run = completed_run(directory, seed, args.episodes)
            if run is None:
                print(f"Training seed {seed}", flush=True)
                with (directory / "training.log").open("ab") as log:
                    subprocess.run([
                        sys.executable, "-u", "-B", str(CASE3 / "train_actions.py"),
                        "--settings", str(snapshot), "--seed", str(seed), "--episodes", str(args.episodes),
                        "--workers", str(args.workers), "--log-dir", str(directory),
                    ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                run = completed_run(directory, seed, args.episodes)
                if run is None:
                    raise RuntimeError(f"Training for seed {seed} exited without a final checkpoint")

            progress["status"] = "evaluating"
            write_json(progress_path, progress)
            if not (run / "evaluation.csv").exists():
                with (directory / "evaluation.log").open("ab") as log:
                    subprocess.run([
                        sys.executable, "-u", "-B", str(CASE3 / "evaluate_actor.py"),
                        "--run", str(run), "--episodes", str(args.episodes),
                        "--eval-seed", str(EVAL_SEED), "--scenarios", str(args.scenarios),
                        "--workers", str(min(16, args.workers)),
                    ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            result, conditions = evaluate_result(run, seed, args.scenarios)
            if reference is None:
                reference = conditions
            elif conditions != reference:
                raise RuntimeError(f"Evaluation scenarios changed for seed {seed}")
            results.append(result)
            save_summary(output, results)
            progress["completed_seeds"].append(seed)
            write_json(progress_path, progress)
            print(f"Seed {seed} evaluated, joint safety {result['joint_safe_rate']:.4f}", flush=True)
    except Exception as error:
        progress.update(status="failed", error=str(error))
        write_json(progress_path, progress)
        raise
    progress.update(active_seed=None, status="completed")
    write_json(progress_path, progress)
    print(f"Completed {len(results)} seeds. Results: {output / 'seed_summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CASE3 / "logs/seed_01_10_1000k")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--episodes", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--scenarios", type=int, default=4096)
    args = parser.parse_args()
    if min(args.episodes, args.workers, args.scenarios) < 1:
        parser.error("Episodes, workers and scenarios must be positive")
    if min(args.seeds) < 0 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Seeds must be unique and nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sweep(args)


if __name__ == "__main__":
    main()
