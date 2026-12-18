"""Repeat the 2M-episode Case 4 experiment with a CUDA learner."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path("configs/case4_1128_122002.json")
OUTPUT = ROOT / "case4/logs/horizon_no_apply_40_20_20_20_step10_2000k_gpu"


def build_config():
    config = json.loads((ROOT / BASELINE).read_text(encoding="utf-8"))
    config.update(
        log_dir=str(OUTPUT),
        entrypoint=str(Path(__file__).resolve().relative_to(ROOT)),
        run_command=[sys.executable, "-u", "-B", str(Path(__file__).resolve())],
        baseline_config=str(BASELINE),
    )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-config", action="store_true",
                        help="Show the planned configuration without initializing CUDA or training")
    args = parser.parse_args()
    config = build_config()
    if args.print_config:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return

    sys.path.insert(0, str(ROOT))
    # Use the same Julia setup and import order as the ordinary Case 4 entrypoint.
    import case1.train_terminal_return
    from main_training_TD3_async import TD3, train_async
    import torch

    if TD3.device.type != "cuda":
        parser.exit(1, "CUDA is unavailable. GPU training was not started.\n")
    probe = torch.zeros(1, device=TD3.device)
    torch.cuda.synchronize(probe.device)
    config.update(
        learner_device=str(probe.device),
        gpu_name=torch.cuda.get_device_name(probe.device),
        torch_version=torch.__version__,
        torch_cuda_version=torch.version.cuda,
    )
    print(f"Case 4 learner: {config['learner_device']} ({config['gpu_name']})", flush=True)
    output, _ = train_async(config)
    print(f"Training completed: {output}", flush=True)


if __name__ == "__main__":
    main()
