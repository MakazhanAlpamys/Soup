"""Run MBR bit, speed and AdamW campaigns with fresh processes and append-only evidence."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Iterator

from rich.console import Console

from benchmarks.harness import mbr_campaign_analyze as analysis
from benchmarks.harness import mbr_measure as mm
from benchmarks.harness.mbr_campaign_watch import ArmWatch, ac_online

SPEED_MARKER = ".active"


def _error(message: str) -> None:
    Console(stderr=True).print(message, markup=False, highlight=False, soft_wrap=True)


@contextmanager
def campaign_lock(root: Path) -> Iterator[None]:
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".campaign.lock").open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another campaign holds {root / '.campaign.lock'}.") from exc
        yield


def _child_command(args: argparse.Namespace, item: mm.Row, folder: Path) -> list[str]:
    command = [
        "systemd-inhibit",
        "--what=sleep",
        "--mode=block",
        "--why=MBR benchmark run",
        "env",
        f"PYTORCH_ALLOC_CONF={mm.EXPECTED_ALLOC_CONF}",
        f"PYTORCH_CUDA_ALLOC_CONF={mm.EXPECTED_ALLOC_CONF}",
        sys.executable,
        "-m",
        "benchmarks.harness.mbr_measure",
    ]
    for key in ("source", "cache", "dataset", "steps", "device"):
        command.extend((f"--{key}", str(getattr(args, key))))
    command.extend(("--dataset-shas", str(args.dataset_shas_file), "--out", str(folder)))
    if args.tokenizer is not None:
        command.extend(("--tokenizer", str(args.tokenizer)))
    for key in ("arm", "kind", "k", "seq"):
        command.extend((f"--{key}", str(item[key])))
    return command + ["--attention", item.get("attention", "default")]


def run_process(
    command: list[str],
    *,
    timeout: int,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    pipe = subprocess.PIPE if capture else None
    with subprocess.Popen(
        command,
        stdout=pipe,
        stderr=pipe,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # The inhibitor and health command may have child processes of their own.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _run_gate(args: argparse.Namespace, run: int) -> bool:
    try:
        gate = run_process(args.gate, timeout=args.timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        _error(f"Health gate failed before run {run}: {exc}")
        return False
    if gate.returncode:
        _error(f"Health gate refused run {run} (exit {gate.returncode}).")
        return False
    return True


def _trajectory_rows(child: mm.Row, items: list[mm.Row]) -> tuple[dict[int, mm.Row], str | None]:
    records = child.get("trajectory")
    if not isinstance(records, list):
        return {}, "child row has no trajectory list"
    by_step = {}
    for row in records:
        step = row.get("step") if isinstance(row, dict) else None
        if type(step) is not int or step in by_step or not mm.trajectory_payload_ok(row):
            return {}, "child trajectory has a duplicate step or invalid payload"
        by_step[step] = {key: row[key] for key in ("loss", "loss_hex", "weight_sha256")}
    if set(by_step) != {item["step"] for item in items}:
        return {}, "child trajectory steps do not match the plan"
    return by_step, None


def sweep(args: argparse.Namespace, plan: list[mm.Row], folder: Path) -> bool:
    """Run every planned child once, keeping failed rows and their host observations."""
    by_run: dict[int, list[mm.Row]] = {}
    for item in plan:
        by_run.setdefault(item["run"], []).append(item)
    for run, items in by_run.items():
        if not _run_gate(args, run):
            return False
        if ac_online() is not True:
            _error(f"AC power is not online before run {run}.")
            return False
        first = items[0]
        with ArmWatch(args.cache, cuda=args.device == "cuda") as watch:
            try:
                process = run_process(
                    _child_command(args, first, folder),
                    capture=True,
                    timeout=args.timeout,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                child, problem = {}, f"child launch failed: {exc}"
            else:
                child, problem = mm.check_child(
                    first,
                    process.returncode,
                    process.stdout,
                    process.stderr,
                    args.identity,
                    args.dataset_shas[first["seq"]],
                )
        payloads = {}
        if problem is None and first["kind"] == "trajectory":
            payloads, problem = _trajectory_rows(child, items)
        observation = watch.report(child.get("host_read_bytes"))
        record = {
            **observation,
            "arm": first["arm"],
            "run": run,
            "round": (run + 1) // 2,
            "campaign_id": args.identity,
            "required": list(mm.ARM_CHECKS),
        }
        if problem is not None:
            _error(f"Run {run} ({first['arm']}): {problem}")
        for item in items:
            row = {
                **child,
                **payloads.get(item.get("step"), {}),
                **item,
                "campaign_id": args.identity,
                "outcome": record["outcome"],
                "peak_nvml": record["peak_nvml"],
            }
            row.pop("trajectory", None)
            if problem is not None:
                row.update(status=child.get("status", "crash"), error=problem)
                if row["status"] == "ok":
                    row["status"] = "crash"
            mm.append_jsonl(folder / "rows.jsonl", row)
        mm.append_jsonl(folder / "arm_records.jsonl", record)
    return True


def replace_void(args: argparse.Namespace, folder: Path) -> bool:
    """Reserve new run IDs durably before replacing any void or incomplete block."""
    attempts: Counter = Counter()
    while True:
        evidence = analysis.read_speed(
            folder,
            args.identity,
            dataset_shas=args.dataset_shas,
            windows=args.windows,
        )
        fatal = [error for error in evidence.errors if not error.startswith("missing:")]
        if fatal:
            _error(f"Refusing speed replacement: {', '.join(fatal)}")
            return False
        progress = analysis.speed_progress(evidence, windows=args.windows)
        if progress.get("error"):
            _error(progress["error"])
            return False
        if not (pending := progress["pending"]):
            if any(progress["unexpected_slots"].values()) or evidence.errors:
                _error("Refusing speed replacement: unexpected slots or missing evidence.")
                return False
            return True
        block = evidence.next_block
        for window, slot in pending:
            attempts[window, slot] += 1
            if attempts[window, slot] > args.max_rounds:
                _error(f"Replacement attempt limit reached for window {window}, slot {slot}.")
                return False
            k, seq = window
            mm.append_jsonl(
                folder / analysis.ATTEMPTS_FILE,
                {"k": k, "seq": seq, "slot": slot, "block": block},
                durable=True,
            )
            if not sweep(args, analysis.block_plan(window, block, args.windows), folder):
                return False
            block += 1


def _run_speed(args: argparse.Namespace) -> bool:
    folder = args.out / "speed"
    marker = folder / SPEED_MARKER
    contract = {
        "campaign_id": args.identity,
        "windows": [list(window) for window in args.windows],
    }
    if args.resume:
        if folder.is_symlink() or marker.is_symlink() or not marker.is_file():
            raise ValueError(f"Refusing to resume: no active speed campaign at {folder}.")
        if json.loads(marker.read_text(encoding="utf-8")) != contract:
            raise ValueError("Refusing to resume: campaign identity or speed windows changed.")
    else:
        if folder.exists() or folder.is_symlink():
            raise ValueError(f"Refusing to overwrite {folder}; use a fresh output directory.")
        folder.mkdir()
        with marker.open("x", encoding="utf-8") as handle:
            json.dump(contract, handle)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if not sweep(args, mm.speed_plan(windows=args.windows), folder):
            return False
    if not replace_void(args, folder):
        return False
    report = analysis.speed_report(
        folder,
        args.identity,
        dataset_shas=args.dataset_shas,
        windows=args.windows,
    )
    analysis.write_json(folder / "speed-verdict.json", report)
    return analysis.speed_complete(report)


def _run_bits(args: argparse.Namespace) -> bool:
    folder = args.out / "bits"
    if folder.exists() or folder.is_symlink():
        raise ValueError(f"Refusing to overwrite {folder}; use a fresh output directory.")
    folder.mkdir()
    for case in args.cases:
        destination = folder / case
        destination.mkdir()
        if not sweep(args, mm.bits_plan(case), destination):
            return False
    report = analysis.bits_report(
        args.out,
        args.identity,
        dataset_shas=args.dataset_shas,
        cases=args.cases,
    )
    analysis.write_json(folder / "bits-verdict.json", report)
    return analysis.bits_complete(report)


def _run_trajectory(args: argparse.Namespace, plan: list[mm.Row]) -> bool:
    folder = args.out / "trajectory"
    if folder.exists() or folder.is_symlink():
        raise ValueError(f"Refusing to overwrite {folder}; use a fresh output directory.")
    folder.mkdir()
    complete = sweep(args, plan, folder)
    evidence = folder / "rows.jsonl"
    rows = mm.read_jsonl(evidence) if evidence.exists() else []
    result = mm.trajectory_verdict(rows, plan)
    analysis.write_json(folder / "trajectory-verdict.json", result)
    return complete and result["verdict"] == "equal"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("speed", "bits", "trajectory"):
        command = commands.add_parser(name)
        mm.add_inputs(command, default_steps=8 if name == "trajectory" else 4)
        command.add_argument("--timeout", type=int, default=1800, help="per gate or child, seconds")
        command.add_argument(
            "--gate",
            nargs=argparse.REMAINDER,
            required=True,
            help="pre-run health command and its arguments (put last)",
        )
        if name == "speed":
            command.add_argument("--windows", type=mm.parse_windows, default=mm.SPEED_WINDOWS)
            command.add_argument("--resume", action="store_true")
            command.add_argument("--max-rounds", type=int, default=3)
        if name == "bits":
            command.add_argument("--cases", type=analysis.parse_cases, default=tuple(mm.BIT_CASES))
        if name == "trajectory":
            command.add_argument("--k", type=int, default=2)
            command.add_argument("--seq", type=int, default=64)
    args = parser.parse_args(argv)
    try:
        if not args.gate or args.timeout <= 0:
            raise ValueError("--gate requires a command and --timeout must be positive.")
        if args.steps < 2:
            raise ValueError("--steps must be at least 2 for one warm-up and one measured step.")
        if args.command == "speed":
            if args.max_rounds < 1 or any(seq < 2 for _, seq in args.windows):
                raise ValueError("Speed needs --max-rounds >= 1 and sequence lengths >= 2.")
            plan = mm.speed_plan(blocks=1, windows=args.windows)
        elif args.command == "bits":
            plan = [item for case in args.cases for item in mm.bits_plan(case)]
        else:
            if not 1 <= args.k <= mm.MAX_BASELINE_K or args.seq < 2:
                raise ValueError("Trajectory needs --k 1..8 and --seq >= 2.")
            plan = mm.trajectory_plan(k=args.k, seq=args.seq, steps=args.steps)
        mm.require_arms(list(dict.fromkeys(item["arm"] for item in plan)))
        if sys.platform != "linux":
            raise ValueError("Live MBR campaigns require Linux host observations and file locking.")
        if args.command == "speed" and args.device != "cuda":
            raise ValueError("Speed certification requires CUDA.")
        if shutil.which("systemd-inhibit") is None:
            raise ValueError("Live MBR campaigns require systemd-inhibit to block sleep.")
        mm.validate_inputs(args, {item["seq"] for item in plan})
        with campaign_lock(args.out):
            if args.command == "speed":
                passed = _run_speed(args)
            elif args.command == "bits":
                passed = _run_bits(args)
            else:
                passed = _run_trajectory(args, plan)
        Console().print_json(data={"campaign_id": args.identity, "complete": passed})
        return 0 if passed else 1
    except (OSError, ValueError) as exc:
        _error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
