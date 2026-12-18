"""Train Case 2 with the Main01 LTC action settings and the Case 1 simulator."""

import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse the Case 1 Julia depot and thread setup before loading the TD3 runner.
import case1.train_terminal_return
from run_td3_physical_initial_p0sd15 import configuration


def read_action_settings(path):
    settings = json.loads(path.read_text(encoding="utf-8"))
    if type(settings["act_on"]) is not bool:
        raise ValueError("act_on must be a boolean")
    if settings["act_key"] != ["ΔV3o"] or settings["action_dim"] != 1:
        raise ValueError("The Julia model expects one ΔV3o action")
    if settings["ltc"]["delta_V3o_pu_per_action_unit"] != .1:
        raise ValueError("The Julia model applies ΔV3o / 10")

    exploration = settings["exploration"]
    if "".join(exploration["warmup_distribution"].split()) != "Uniform[0,1)":
        raise ValueError("Expected the Main01 Uniform[0, 1) warmup distribution")
    noise = re.fullmatch(r"Normal\(mean=([^,]+),std=([^)]+)\)",
                         "".join(exploration["policy_noise_distribution"].split()))
    if noise is None:
        raise ValueError("Expected Normal(mean=..., std=...) exploration noise")
    settings["policy_noise_mean"], settings["policy_noise_std"] = map(float, noise.groups())
    if (not all(math.isfinite(settings[key]) for key in ("policy_noise_mean", "policy_noise_std"))
            or settings["policy_noise_std"] < 0):
        raise ValueError("Exploration mean and standard deviation must be finite, with std >= 0")
    max_action = settings["max_action"]
    if (not math.isfinite(max_action) or max_action < 1
            or exploration["policy_action_clip"] != [-max_action, max_action]):
        raise ValueError("Action bounds must be symmetric and include the warmup range")

    td3 = settings["td3"]
    for value in (exploration["warmup_transitions"], td3["policy_update_frequency"]):
        if type(value) is not int or value < 1:
            raise ValueError("Warmup transitions and policy update frequency must be positive integers")
    if not math.isfinite(settings["dt"]) or settings["dt"] <= 0:
        raise ValueError("Time step must be positive")
    for value in (td3["target_policy_noise_std"], td3["target_policy_noise_clip"]):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Target policy noise parameters must be nonnegative")
    return settings


def horizon_schedule(stage_tokens, episodes, pre_time, stage_percentages=(15, 15, 15)):
    if episodes < 1:
        raise ValueError("--episodes must be positive")
    if stage_tokens is None:
        percentages = [Fraction(value) for value in stage_percentages]
        if any(value < 0 for value in percentages) or sum(percentages) >= 100:
            raise ValueError("The first three percentages must be nonnegative and sum to less than 100")
        counts = [episodes * percentage // 100 for percentage in percentages]
        counts.append(episodes - sum(counts))
        stages = []
        cumulative = 0
        for horizon, count in zip((100., 200., 300., 390.), counts):
            cumulative += count
            if count:
                stages.append((horizon, cumulative))
    else:
        stages = []
        for token in stage_tokens:
            horizon, count = token.split(":")
            stages.append((float(horizon), int(count)))
    previous_time, previous_count = pre_time, 0
    for horizon, count in stages:
        if not math.isfinite(horizon) or horizon <= previous_time or count <= previous_count:
            raise ValueError("Stage end times and cumulative episode counts must strictly increase")
        previous_time, previous_count = horizon, count
    if previous_count != episodes:
        raise ValueError("The final stage must end at --episodes")
    return [dict(end_time_s=horizon, end_episode=count) for horizon, count in stages]


def read_horizon_distribution(path, pre_time):
    distribution = []
    previous_time = pre_time
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["horizon_end_s", "probability"]:
            raise ValueError("Expected CSV columns horizon_end_s,probability")
        for row in reader:
            horizon = int(row["horizon_end_s"])
            probability = float(row["probability"])
            if horizon <= previous_time:
                raise ValueError("End times must be unique, increasing, and greater than T_pre")
            if not math.isfinite(probability) or not 0 < probability <= 1:
                raise ValueError("Each probability must be positive and at most one")
            distribution.append(dict(end_time_s=horizon, probability=probability))
            previous_time = horizon
    total = math.fsum(entry["probability"] for entry in distribution)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError(f"Horizon probabilities must sum to one (got {total:g})")
    return distribution


def main(terminal_return=False, entrypoint=None, curriculum=False, *, case_number=None):
    entrypoint = Path(entrypoint or __file__).resolve()
    if case_number is None:
        case_number = 4 if curriculum else (3 if terminal_return else 2)
    fixed_horizon = case_number == 6
    sampled_horizon = case_number == 8
    clipped_normal_horizon = case_number == 9
    linear_horizon = case_number == 10
    default_episodes = 1_000_000 if curriculum else 1_800_000
    if case_number in (5, 6):
        default_episodes = 2_000_000
    elif case_number == 7:
        default_episodes = 1_200_000
    elif clipped_normal_horizon or linear_horizon:
        default_episodes = 500_000
    parser = argparse.ArgumentParser(description=f"Train Case {case_number} with Main01 LTC actions.")
    parser.add_argument("--settings", type=Path, default=ROOT / "action_settings_main01.json")
    parser.add_argument("--episodes", type=int, default=default_episodes)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--save-freq", type=int, default=100_000)
    parser.add_argument("--log-dir", type=Path, default=ROOT / f"case{case_number}/logs")
    if curriculum:
        parser.set_defaults(no_apply_actions=case_number in (6, 7, 8, 9, 10),
                            critic_update_interval_steps=10,
                            resume_checkpoint=None)
        if fixed_horizon:
            parser.set_defaults(stages=None, stage_percentages=(0, 0, 0))
        elif sampled_horizon:
            parser.add_argument("--horizon-distribution", type=Path,
                                default=ROOT / "horizon_distributions/horizon_distribution_le300_20pct_peak389.csv",
                                help="CSV probability mass function for the per-episode end time")
        elif clipped_normal_horizon:
            parser.add_argument("--horizon-normal", type=float, nargs=4,
                                default=(390., 100., 11., 400.), metavar=("MEAN", "STD", "MIN", "MAX"),
                                help="Normal mean and standard deviation, then clipping limits, in seconds")
        elif linear_horizon:
            parser.add_argument("--horizon-linear", type=int, nargs=2, default=(11, 400),
                                metavar=("MIN", "MAX"),
                                help="End time in seconds increases as floor(MAX * episode / episodes), with a MIN floor")
        else:
            stage_options = parser.add_mutually_exclusive_group()
            stage_options.add_argument("--stages", nargs="+", metavar="END_SECONDS:EPISODE",
                                       help="Final time and cumulative episode count for each stage")
            stage_defaults = {5: (40, 20, 20), 7: (10, 25, 35)}
            stage_options.add_argument("--stage-percentages", nargs=3,
                                       default=stage_defaults.get(case_number, (15, 15, 15)),
                                       metavar="PERCENT",
                                       help="Shares for the first three stages; the fourth gets the remainder")
        parser.add_argument("--solver-max-retries", type=int, default=20)
        if case_number in (4, 6, 7, 8, 9, 10):
            parser.add_argument("--critic-update-interval-steps", type=int,
                                help="Number of environment transitions per Critic update (default: 10)")
            parser.add_argument("--resume-checkpoint", type=Path,
                                help="Restore a checkpoint and continue up to --episodes")
        if case_number == 4:
            parser.add_argument("--no-apply-actions", action="store_true",
                                help="Select and learn actions, but pass zero action to the simulator")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if curriculum and args.critic_update_interval_steps < 1:
        parser.error("--critic-update-interval-steps must be positive")
    try:
        settings = read_action_settings(args.settings)
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(f"{args.settings}: {exc}")

    from main_training_TD3_async import train_async

    config = configuration()
    if args.seed is not None:
        config["seed"] = args.seed
    config.update(
        experiment=f"Case {case_number}", learning_method="td3",
        dt=float(settings["dt"]), actions_enabled=settings["act_on"],
        act_key=settings["act_key"], max_action=float(settings["max_action"]),
        exploration_noise=settings["policy_noise_std"],
        replay_memory_min=settings["exploration"]["warmup_transitions"],
        policy_noise=settings["td3"]["target_policy_noise_std"],
        noise_clip=settings["td3"]["target_policy_noise_clip"],
        policy_freq=settings["td3"]["policy_update_frequency"],
        updates_per_transition=0.,
        progress_interval=1000, episodes=args.episodes, num_workers=args.workers,
        save_freq=args.save_freq, log_dir=str(args.log_dir.resolve()),
        action_settings=settings, action_settings_file=str(args.settings.resolve()),
        random_streams="Independent scenario, physical errors and exploration per rollout ID",
        entrypoint=str(entrypoint.relative_to(ROOT)),
        run_command=[sys.executable, "-B", str(entrypoint), *sys.argv[1:]],
    )
    if terminal_return:
        config.update(
            learning_method="terminal_monte_carlo", initial_replay_size=20_000,
            initial_states_per_batch=16,
        )
    if curriculum:
        if args.solver_max_retries < 0:
            parser.error("--solver-max-retries must be nonnegative")
        try:
            if sampled_horizon:
                distribution = read_horizon_distribution(args.horizon_distribution, config["T_pre"])
                config.update(T=distribution[-1]["end_time_s"], horizon_distribution=distribution,
                              horizon_distribution_file=str(args.horizon_distribution.resolve()))
            elif clipped_normal_horizon:
                mean, std, lower, upper = args.horizon_normal
                if not all(math.isfinite(value) for value in (mean, std, lower, upper)):
                    raise ValueError("--horizon-normal requires finite values")
                if std <= 0 or not config["T_pre"] < lower < upper:
                    raise ValueError("--horizon-normal requires STD > 0 and T_pre < MIN < MAX")
                config.update(T=upper, horizon_normal=dict(mean_s=mean, std_s=std, min_s=lower, max_s=upper))
            elif linear_horizon:
                lower, upper = args.horizon_linear
                if not config["T_pre"] < lower < upper:
                    raise ValueError("--horizon-linear requires T_pre < MIN < MAX")
                config.update(T=upper, horizon_linear=dict(min_s=lower, max_s=upper))
            else:
                stages = horizon_schedule(args.stages, args.episodes, config["T_pre"], args.stage_percentages)
                config.update(T=stages[-1]["end_time_s"], horizon_stages=stages)
        except (OSError, ValueError, TypeError, csv.Error, ZeroDivisionError) as exc:
            parser.error(str(exc))
        config.update(
            critic_update_interval_steps=args.critic_update_interval_steps,
            solver_max_retries=args.solver_max_retries,
            apply_actions=not args.no_apply_actions,
            random_streams="Independent streams per rollout ID; failed attempts add a retry seed",
        )
        if args.resume_checkpoint is not None:
            config["resume_checkpoint"] = str(args.resume_checkpoint.resolve())
    else:
        config["critic_update_interval_episodes"] = 5
    output, _ = train_async(config)
    print(f"Training completed: {output}", flush=True)


if __name__ == "__main__":
    main()
