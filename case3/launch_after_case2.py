"""Start the scheduled Case 3 run after the current Case 2 run finishes."""

import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
CASE2_SERVICE = "renew-pes-case2-actions-3000k.service"
CASE2_RUN = ROOT / "case2/logs/main01_3000k/1126_201139"
EPISODES = 3_000_000
CASE3_OUTPUT = ROOT / "case3/logs/main01_3000k"


def service_status():
    output = subprocess.check_output(
        ["systemctl", "--user", "show", CASE2_SERVICE,
         "-p", "ActiveState", "-p", "Result", "-p", "ExecMainStatus"],
        text=True,
    )
    return dict(line.split("=", 1) for line in output.splitlines())


def final_artifacts_present(run):
    checkpoint = run / f"agent-{EPISODES}"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        return False
    with (run / "metrics.csv").open("rb") as metrics:
        metrics.seek(0, os.SEEK_END)
        metrics.seek(max(0, metrics.tell() - 4096))
        lines = metrics.read().splitlines()
    return bool(lines) and lines[-1].split(b",", 1)[0] == str(EPISODES).encode()


def wait_for_case2(run):
    waiting = False
    while True:
        status = service_status()
        if status["ActiveState"] not in {"active", "activating", "deactivating", "reloading"}:
            if (status["ActiveState"] == "inactive" and status["Result"] == "success"
                    and status["ExecMainStatus"] == "0" and final_artifacts_present(run)):
                return
            raise RuntimeError(f"Case 2 exited without confirmed completion: {status}")
        if not waiting:
            print("Waiting for Case 2 to finish", flush=True)
            waiting = True
        time.sleep(15)


if __name__ == "__main__":
    wait_for_case2(CASE2_RUN)
    print("Case 2 completed. Starting Case 3 with fresh model weights.", flush=True)
    os.execv(sys.executable, [
        sys.executable, "-u", "-B", str(ROOT / "case3/train_actions.py"),
        "--settings", str(CASE3_OUTPUT / "action_settings_main01.json"),
        "--episodes", str(EPISODES), "--workers", "36", "--log-dir", str(CASE3_OUTPUT),
    ])
