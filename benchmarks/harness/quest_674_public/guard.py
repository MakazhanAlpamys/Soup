"""Run one experiment process and stop it at the preregistered GPU limit."""

import argparse
import csv
import subprocess
import time
from pathlib import Path


def gpu_sample():
    result = subprocess.run(
        [
            "nvidia-smi", "-i", "0",
            "--query-gpu=temperature.gpu,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    return tuple(map(float, result.stdout.strip().split(",")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply the command after --")
    temperature, _ = gpu_sample()
    if temperature >= 83:
        raise RuntimeError(f"GPU already at {temperature:g} C")
    args.logs.mkdir(parents=True, exist_ok=True)
    with (
        (args.logs / f"{args.name}.log").open("xb") as log,
        (args.logs / f"{args.name}.csv").open("x", encoding="utf-8", newline="") as stats,
    ):
        writer = csv.writer(stats)
        writer.writerow(("seconds", "temperature_c", "free_mib"))
        start = time.monotonic()
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                temperature, free_memory = gpu_sample()
                writer.writerow((round(time.monotonic() - start, 3), temperature, free_memory))
                stats.flush()
                if temperature >= 83:
                    raise RuntimeError(f"GPU reached the 83 C stop condition ({temperature:g} C)")
                time.sleep(2)
            if child.returncode:
                raise SystemExit(child.returncode)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)


if __name__ == "__main__":
    main()
