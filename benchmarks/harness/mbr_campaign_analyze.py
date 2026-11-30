"""Validate MBR bit and speed evidence and emit per-window reports."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from rich.console import Console

from benchmarks.harness import mbr_measure as mm

ATTEMPTS_FILE = "attempts.jsonl"
MIN_SPEED_CLOCK_MHZ = 1000
ARMS = mm.SPEED_ARMS
DELTAS = (("fused-prefetch", "ordered"), ("fused", "ordered"), ("fused-prefetch", "fused"))
PILOT_BLOCKS = mm.PILOT_BLOCKS
Window = tuple[int, int]
Row = mm.Row


def _object(value: Any) -> Row:
    return value if isinstance(value, dict) else {}


def _evidence(folder: Path, name: str, errors: list[str], *, optional: bool = False) -> list[Row]:
    try:
        return mm.read_jsonl(folder / name)
    except FileNotFoundError:
        if not optional:
            errors.append(f"missing:{name}")
    except (OSError, ValueError):
        errors.append(f"unreadable:{name}")
    return []


def compare_tensors(
    left: Path | None,
    right: Path | None,
    *,
    k: int,
    left_row: Row,
    right_row: Row,
    shapes: dict | None = None,
) -> Row:
    """Bind each tensor payload to its own row and the authoritative LoRA manifest."""
    import torch

    if shapes is None:
        shapes = mm.MOONLIGHT_GRAD_SHAPES

    def load(path: Path | None, row: Row) -> tuple[Row, Row]:
        issue = None
        try:
            if path is None:
                raise FileNotFoundError
            payload = _object(torch.load(path, weights_only=True, map_location="cpu"))
        except FileNotFoundError:
            issue, payload = "missing_tensor_file", {}
        except (RuntimeError, OSError, EOFError, ValueError, pickle.UnpicklingError):
            issue, payload = "unreadable_tensor_file", {}
        report = mm.payload_report(payload, shapes=shapes, k=k, row=row)
        if issue is not None:
            report["reasons"].insert(0, issue)
        return payload, report

    first, left_report = load(left, left_row)
    second, right_report = load(right, right_row)
    reasons = [f"left:{reason}" for reason in left_report["reasons"]]
    reasons.extend(f"right:{reason}" for reason in right_report["reasons"])
    result = {
        "verdict": None,
        "loss_equal": None,
        "grad_total": len(shapes),
        "grads_differing": None,
        "max_abs_diff": None,
        "coverage": {"left": left_report, "right": right_report},
        "reasons": reasons,
    }
    if reasons:
        return result
    # Compare the actual bytes, including signed zeros.
    loss_equal = torch.equal(
        first["loss"].contiguous().view(torch.int64), second["loss"].contiguous().view(torch.int64)
    )
    differing = [
        name
        for name in shapes
        if not torch.equal(
            first["grads"][name].contiguous().view(torch.int32),
            second["grads"][name].contiguous().view(torch.int32),
        )
    ]
    max_abs = max(
        (
            (first["grads"][name].double() - second["grads"][name].double()).abs().max().item()
            for name in differing
        ),
        default=0.0,
    )
    return {
        **result,
        "verdict": "equal" if loss_equal and not differing else "differs",
        "loss_equal": loss_equal,
        "grads_differing": len(differing),
        "max_abs_diff": max_abs,
    }


def _bit_row_errors(
    row: Row,
    record: Row,
    item: Row,
    *,
    expected_sha: str | None,
    campaign_id: str,
) -> list[str]:
    errors = _watch_errors(record, speed=False)
    if not _plan_matches(row, item) or row.get("mode") != "deterministic":
        errors.append("row_identity")
    if row.get("campaign_id") != campaign_id or record.get("campaign_id") != campaign_id:
        errors.append("campaign_id")
    if not _record_matches(record, item):
        errors.append("record_identity")
    if row.get("status") != "ok" or row.get("outcome") != "ok":
        errors.append("row_status_or_outcome")
    if row.get("tensor_file") != mm.tensor_file_name(item["arm"], item["k"], item["seq"]):
        errors.append("tensor_file")
    if not mm.is_hex(expected_sha) or row.get("dataset_sha256") != expected_sha:
        errors.append("dataset_sha256")
    if not _environment_valid(row):
        errors.append("environment")
    if row.get("levers") != mm.arm_runtime(item["arm"]):
        errors.append("levers")
    if not mm.number(row.get("loss")):
        errors.append("loss")
    return [f"{item['arm']}:{error}" for error in errors]


def _bit_pairs(root: Path, case: str) -> tuple[list[Row], list[Row], list[str]]:
    folder = root / "bits" / case
    errors: list[str] = []
    rows = _evidence(folder, "rows.jsonl", errors)
    records = _evidence(folder, "arm_records.jsonl", errors)
    expected_count = len(mm.bits_plan(case))
    if len(rows) != expected_count or len(records) != expected_count:
        errors.append(f"cell_count:rows={len(rows)},records={len(records)}")
    return rows, records, errors


def _bit_files(root: Path, case: str, rows: list[Row]) -> list[Path | None]:
    return [
        mm.contained_tensor(root, str(Path("bits") / case / "tensors" / row["tensor_file"]))
        for row in rows
    ]


def _bit_pair_errors(
    rows: list[Row],
    records: list[Row],
    items: list[Row],
    *,
    expected_sha: str | None,
    campaign_id: str,
) -> list[str]:
    reasons = [
        reason
        for row, record, item in zip(rows, records, items, strict=True)
        for reason in _bit_row_errors(
            row, record, item, expected_sha=expected_sha, campaign_id=campaign_id
        )
    ]
    if len({_environment_key(row) for row in rows}) != 1:
        reasons.append("environment_mixed")
    return reasons


def bits_report(
    root: Path,
    campaign_id: str,
    *,
    dataset_shas: dict[int, str],
    cases: tuple[str, ...] = tuple(mm.BIT_CASES),
    reference_root: Path | None = None,
    reference_id: str | None = None,
) -> Row:
    """Report complete bit pairs, with optional cross-campaign and same-run controls."""
    if reference_root is not None and not reference_id:
        raise ValueError("--reference-root requires --reference-id.")
    cells, crosses, errors = [], [], []
    fresh = {}
    for case in cases:
        plan = mm.bits_plan(case)
        rows, records, folder_errors = _bit_pairs(root, case)
        errors.extend(f"{case}:{reason}" for reason in folder_errors)
        if reference_root is not None:
            ref_rows, ref_records, ref_errors = _bit_pairs(reference_root, case)
            errors.extend(f"reference:{case}:{reason}" for reason in ref_errors)
        for offset in range(0, len(plan), 2):
            items = plan[offset : offset + 2]
            pair = rows[offset : offset + 2]
            candidate = items[1]
            seq, k, arm = candidate["seq"], candidate["k"], candidate["arm"]
            cell = {
                "case": case,
                "arm": arm,
                "seq": seq,
                "k": k,
                "verdict": None,
                "reasons": list(folder_errors),
            }
            cells.append(cell)
            if folder_errors:
                continue
            cell["reasons"] = _bit_pair_errors(
                pair,
                records[offset : offset + 2],
                items,
                expected_sha=dataset_shas.get(seq),
                campaign_id=campaign_id,
            )
            if cell["reasons"]:
                continue
            files = _bit_files(root, case, pair)
            cell.update(compare_tensors(*files, k=k, left_row=pair[0], right_row=pair[1]))
            if cell["verdict"] is not None:
                fresh[arm, k, seq] = files[1], pair[1]
            if reference_root is None:
                continue
            reference = ref_rows[offset : offset + 2]
            reasons = ref_errors or _bit_pair_errors(
                reference,
                ref_records[offset : offset + 2],
                items,
                expected_sha=dataset_shas.get(seq),
                campaign_id=reference_id,
            )
            if reasons:
                crosses.append({"case": case, "k": k, "verdict": None, "reasons": reasons})
                continue
            for side, file, ref_file, row, ref_row in zip(
                items,
                files,
                _bit_files(reference_root, case, reference),
                pair,
                reference,
                strict=True,
            ):
                crosses.append(
                    {
                        "case": case,
                        "k": k,
                        "arm": side["arm"],
                        **compare_tensors(
                            file,
                            ref_file,
                            k=k,
                            left_row=row,
                            right_row=ref_row,
                        ),
                    }
                )
    if {"decoupled", "decoupled-segmented"} <= set(cases):
        first = fresh.get(("decoupled", 2, 64))
        second = fresh.get(("decoupled-segmented", 2, 64))
        comparison = (
            compare_tensors(first[0], second[0], k=2, left_row=first[1], right_row=second[1])
            if first and second
            else {"verdict": None, "reasons": ["missing_decoupled_control"]}
        )
        crosses.append({"case": "decoupled-comparison", "k": 2, **comparison})
    return {"cells": cells, "crosses": crosses, "errors": errors}


def _paired_t(gains: list[float]) -> float | None:
    spread = statistics.stdev(gains) if len(gains) > 1 else 0
    return statistics.mean(gains) / (spread / math.sqrt(len(gains))) if spread else None


def _max_clock(record: Row) -> Any:
    return _object(_object(record.get("gpu_clock")).get("sm_clock_mhz")).get("max")


def _watch_errors(record: Row, *, speed: bool) -> list[str]:
    errors = []
    if record.get("outcome") != "ok":
        errors.append("record_outcome")
    required = record.get("required")
    checks = _object(record.get("checks"))
    for check in mm.ARM_CHECKS:
        if (
            not isinstance(required, list)
            or check not in required
            or _object(checks.get(check)).get("outcome") != "ok"
        ):
            errors.append(f"required_check:{check}")
    if speed:
        clock = _max_clock(record)
        if (
            _object(record.get("gpu_clock")).get("outcome") != "ok"
            or not mm.number(clock)
            or clock < MIN_SPEED_CLOCK_MHZ
        ):
            errors.append("gpu_clock_max")
    return errors


def block_plan(window: Window, block: int, windows: tuple[Window, ...]) -> list[Row]:
    return [
        item
        for item in mm.speed_plan(blocks=1, start_block=block, windows=windows)
        if (item["k"], item["seq"]) == window
    ]


def _plan_matches(row: Row, item: Row) -> bool:
    return all(type(row.get(key)) is int for key in ("k", "seq", "run", "block")) and all(
        row.get(key) == value for key, value in item.items()
    )


def _record_matches(record: Row, item: Row) -> bool:
    return (
        type(record.get("run")) is int
        and type(record.get("round")) is int
        and (record.get("arm"), record["run"], record["round"])
        == (item["arm"], item["run"], (item["run"] + 1) // 2)
    )


def _environment_key(row: Row) -> str:
    return json.dumps(_object(row.get("environment")), sort_keys=True)


def _environment_valid(row: Row, *, speed: bool = False) -> bool:
    env = _object(row.get("environment"))
    versions = _object(env.get("versions"))
    tracked = mm.TRACKED_VERSIONS if speed else ("torch", "transformers", "peft")
    return mm.is_hex(env.get("git_sha"), 40) and all(
        isinstance(value, str) and value not in ("", "unknown")
        for value in (env.get("gpu"), *(versions.get(name) for name in tracked))
    )


def _block_errors(
    plan: list[Row],
    rows: list[tuple[int, Row]],
    records: list[tuple[int, Row]],
    *,
    shas: dict[int, str],
    expected_id: str,
) -> list[str]:
    errors = []
    if len(rows) != len(plan) or len(records) != len(plan):
        errors.append(f"block_count:rows={len(rows)},records={len(records)},expected={len(plan)}")
    for label, entries in (("row", rows), ("record", records)):
        positions = [position for position, _ in entries]
        if positions and positions != list(range(positions[0], positions[0] + len(positions))):
            errors.append(f"nonconsecutive:{label}")
    for item, (_, row), (_, record) in zip(plan, rows, records):
        run = item["run"]
        defects = _watch_errors(record, speed=True)
        if (
            not _plan_matches(row, item)
            or row.get("mode") != "normal"
            or row.get("attention", "default") != "default"
        ):
            defects.append("row_identity")
        if type(row.get("run")) is not int or row["run"] != run:
            defects.append("row_run_id")
        if not _record_matches(record, item):
            defects.append("record_identity")
        if record.get("campaign_id") != expected_id:
            defects.append("record_campaign")
        if row.get("status") != "ok" or row.get("outcome") != "ok":
            defects.append("row_status_or_outcome")
        seconds = row.get("step_seconds")
        if not mm.number(seconds) or seconds <= 0:
            defects.append("invalid_step_seconds")
        sha = shas.get(item["seq"])
        if not mm.is_hex(sha) or row.get("dataset_sha256") != sha:
            defects.append("dataset_sha256")
        if row.get("levers") != mm.arm_runtime(item["arm"]):
            defects.append("levers")
        if not _environment_valid(row, speed=True):
            defects.append("environment")
        if _object(row.get("environment")).get("alloc_conf") != mm.EXPECTED_ALLOC_CONF:
            defects.append("allocator")
        defects.extend(
            name for name in mm.PEAK_KEYS if not mm.number(row.get(name)) or row[name] < 0
        )
        errors.extend(f"{reason}:{run}" for reason in defects)
    return errors


@dataclass
class SpeedEvidence:
    accepted: dict[Window, dict[int, tuple[int, list[Row]]]]
    reserved_slots: dict[Window, set[int]]
    invalid: dict[Window, list[Row]]
    errors: list[str]
    next_block: int
    rows: list[Row]
    records: list[Row]


def read_speed(
    folder: Path,
    expected_id: str,
    *,
    dataset_shas: dict[int, str],
    windows: tuple[Window, ...] = mm.SPEED_WINDOWS,
) -> SpeedEvidence:
    """Associate row/record identities before filtering. Each slot has a chain of attempts.
    ``expected_id`` is the campaign the evidence must belong to.
    ``windows`` is the plan the evidence must follow."""
    errors: list[str] = []
    rows = _evidence(folder, "rows.jsonl", errors)
    records = _evidence(folder, "arm_records.jsonl", errors)
    journal = _evidence(folder, ATTEMPTS_FILE, errors, optional=True)
    # Old slot-patching exclusions are never evidence of a complete replacement.
    if (folder / "excluded_blocks.json").exists():
        errors.append("unsupported_legacy_exclusions")
    if any(row.get("campaign_id") != expected_id for row in rows):
        errors.append("campaign_identity")
    if any(record.get("campaign_id") != expected_id for record in records):
        errors.append("record_campaign_identity")
    measured = [row for row in rows if row.get("status") == "ok"]
    if len({_environment_key(row) for row in measured}) > 1:
        errors.append("environment_mixed")
    shas = dataset_shas
    attempts = {window: {slot: [slot] for slot in range(PILOT_BLOCKS)} for window in windows}
    last_id = PILOT_BLOCKS - 1
    for entry in journal:
        window = (entry.get("k"), entry.get("seq"))
        slot, block = entry.get("slot"), entry.get("block")
        if (
            not all(type(part) is int for part in (*window, slot, block))
            or window not in attempts
            or slot < 0
            or block <= last_id
        ):
            errors.append("invalid_attempt_reservation")
            continue
        last_id = block
        attempts[window].setdefault(slot, []).append(block)
    plans = {
        (window, block): block_plan(window, block, windows)
        for window, slots in attempts.items()
        for chain in slots.values()
        for block in chain
    }
    run_keys = {item["run"]: key for key, plan in plans.items() for item in plan}
    by_row: dict[tuple, list[tuple[int, Row]]] = defaultdict(list)
    by_record: dict[tuple, list[tuple[int, Row]]] = defaultdict(list)
    for position, row in enumerate(rows):
        key = ((row.get("k"), row.get("seq")), row.get("block"))
        if not all(type(part) is int for part in (*key[0], key[1])) or key not in plans:
            errors.append(f"unexpected_row:{position + 1}")
            continue
        by_row[key].append((position, row))
    for position, record in enumerate(records):
        run = record.get("run")
        if type(run) is not int or run not in run_keys:
            errors.append(f"unexpected_record:{position + 1}")
            continue
        by_record[run_keys[run]].append((position, record))
    accepted: dict[Window, dict[int, tuple[int, list[Row]]]] = defaultdict(dict)
    invalid: dict[Window, list[Row]] = defaultdict(list)
    for window, slots in attempts.items():
        for slot, chain in slots.items():
            for index, block in enumerate(chain):
                key = window, block
                reasons = _block_errors(
                    plans[key], by_row[key], by_record[key], shas=shas, expected_id=expected_id
                )
                superseded = index != len(chain) - 1
                if superseded and not reasons:
                    errors.append(f"replaced_valid_block:{window}:{block}")
                if reasons:
                    invalid[window].append(
                        {"slot": slot, "block": block, "reasons": reasons, "superseded": superseded}
                    )
                elif not superseded:
                    accepted[window][slot] = (block, [row for _, row in by_row[key]])
    return SpeedEvidence(
        accepted,
        {window: set(slots) for window, slots in attempts.items()},
        invalid,
        errors,
        last_id + 1,
        rows,
        records,
    )


def _window_name(window: Window) -> str:
    return f"({window[0]},{window[1]})"


def _repeat_counts(
    evidence: SpeedEvidence, count: int, windows: tuple[Window, ...]
) -> dict[str, dict[str, int]]:
    counts = {}
    for window in windows:
        slots = evidence.accepted[window]
        if not all(slot in slots for slot in range(count)):
            continue
        blocks = [slots[slot][1] for slot in range(count)]
        counts[_window_name(window)] = {
            f"{now}_vs_{before}": repeats(blocks, before, now) for now, before in DELTAS
        }
    return counts


def speed_progress(
    evidence: SpeedEvidence, *, windows: tuple[Window, ...] = mm.SPEED_WINDOWS
) -> dict[str, Any]:
    """Pilot, one recomputation at N and at most one top-up, shared by all windows."""

    def target(counts: dict, floor: int) -> int:
        return max(floor, *(value for pairs in counts.values() for value in pairs.values()))

    def missing(count: int) -> list[tuple[Window, int]]:
        # Batch reservations so even a noisy pilot cannot allocate an enormous pending list.
        return list(
            islice(
                (
                    (window, slot)
                    for window in windows
                    for slot in range(count)
                    if slot not in evidence.accepted[window]
                ),
                PILOT_BLOCKS * len(windows),
            )
        )

    try:
        pilot = _repeat_counts(evidence, PILOT_BLOCKS, windows)
        pilot_target = target(pilot, PILOT_BLOCKS) if pilot else PILOT_BLOCKS
        initial_target = pilot_target if len(pilot) == len(windows) else PILOT_BLOCKS
        topup = (
            _repeat_counts(evidence, initial_target, windows) if not missing(initial_target) else {}
        )
        final_target = target(topup, initial_target) if topup else initial_target
    except (OverflowError, ValueError) as exc:
        return {"error": f"Invalid speed repeat calculation: {exc}"}
    pending = missing(final_target)
    extra = (
        {
            _window_name(window): sorted(slot for slot in slots if slot >= final_target)
            for window, slots in evidence.reserved_slots.items()
        }
        if not pending
        else {}
    )
    return {
        "pilot": pilot,
        "pilot_target": pilot_target,
        "pilot_blocks_to_add": pilot_target - PILOT_BLOCKS,
        "recomputed_at_pilot_target": topup,
        "final_target": final_target,
        "topup_blocks_to_add": final_target - initial_target,
        "pending": pending,
        "unexpected_slots": extra,
    }


def repeats(blocks: list[list[Row]], before: str, now: str) -> int:
    """Use original run times and pooled within-arm variance for a 10% effect."""
    control = [row["step_seconds"] for block in blocks for row in block if row["arm"] == before]
    candidate = [row["step_seconds"] for block in blocks for row in block if row["arm"] == now]
    mean = statistics.fmean(control)
    # Normalizing first avoids overflow when calculating variances from absolute times.
    sigma_sq = (
        statistics.variance(value / mean for value in control)
        + statistics.variance(value / mean for value in candidate)
    ) / 2
    return max(2, math.ceil(7.85 * sigma_sq / 0.1**2))


def _torch(rows: list[Row]) -> str:
    return rows[0]["environment"]["versions"]["torch"]


def _window_stats(blocks: list[tuple[int, list[Row]]]) -> Row:
    per_block = {
        str(block): {
            arm: statistics.mean(row["step_seconds"] for row in rows if row["arm"] == arm)
            for arm in ARMS
        }
        for block, rows in blocks
    }
    means = {arm: statistics.mean(steps[arm] for steps in per_block.values()) for arm in ARMS}
    deltas = {}
    for now, before in DELTAS:
        paired = [steps[before] - steps[now] for steps in per_block.values()]
        reductions = [100 * (1 - steps[now] / steps[before]) for steps in per_block.values()]
        ratio = means[before] / means[now]
        deltas[f"{now}_vs_{before}"] = {
            "ratio_of_arm_means": ratio,
            "ratio_speedup_pct": 100 * (ratio - 1),
            "mean_paired_difference_s": statistics.mean(paired),
            "per_block_time_reduction_pct": reductions,
            "mean_per_block_time_reduction_pct": statistics.mean(reductions),
            "paired_t_seconds": _paired_t(paired),
            "paired_t_time_reduction": _paired_t(reductions),
        }
    by_arm = {arm: [row for _, rows in blocks for row in rows if row["arm"] == arm] for arm in ARMS}
    return {
        **{f"{arm}_step_s": means[arm] for arm in ARMS},
        "per_block": per_block,
        "deltas": deltas,
        "torch": {arm: _torch(rows) for arm, rows in by_arm.items()},
        "memory": {
            arm: {
                name: max((row[name] for row in rows if mm.number(row.get(name))), default=None)
                for name in mm.PEAK_KEYS
            }
            for arm, rows in by_arm.items()
        },
    }


def speed_report(
    folder: Path,
    expected_id: str,
    *,
    dataset_shas: dict[int, str],
    windows: tuple[Window, ...] = mm.SPEED_WINDOWS,
) -> Row:
    evidence = read_speed(folder, expected_id, dataset_shas=dataset_shas, windows=windows)
    progress = speed_progress(evidence, windows=windows)
    if "error" in progress:
        return {
            "windows": {_window_name(window): {"verdict": None} for window in windows},
            "errors": [*evidence.errors, progress["error"]],
        }
    target = progress["final_target"]
    results = {}
    for window in windows:
        pending = [slot for key, slot in progress["pending"] if key == window]
        slots = evidence.accepted[window]
        unexpected = progress["unexpected_slots"].get(_window_name(window), [])
        verdict = not evidence.errors and not progress["pending"] and not unexpected
        results[_window_name(window)] = {
            "verdict": "available" if verdict else None,
            "invalid_blocks": evidence.invalid[window],
            "missing_slots": pending,
            "accepted_blocks": len(slots),
            "unexpected_slots": unexpected,
            **(_window_stats([slots[slot] for slot in range(target)]) if verdict else {}),
        }
    clocks = [_max_clock(record) for record in evidence.records]
    return {
        "windows": results,
        "errors": evidence.errors,
        "blocks_needed": progress["pilot"],
        "repeats": progress,
        "raw_runs": len(evidence.rows),
        "records": len(evidence.records),
        "runs": len(mm.SPEED_ORDER) * sum(map(len, evidence.accepted.values())),
        "outcomes": dict(Counter(str(r.get("outcome", "missing")) for r in evidence.records)),
        "gpu_clock_max_min": min((clock for clock in clocks if mm.number(clock)), default=None),
    }


def speed_complete(report: Row) -> bool:
    return not report["errors"] and all(
        window["verdict"] == "available" for window in report["windows"].values()
    )


def bits_complete(report: Row) -> bool:
    return not report["errors"] and all(
        entry["verdict"] is not None for entry in report["cells"] + report["crosses"]
    )


def parse_cases(text: str) -> tuple[str, ...]:
    cases = tuple(text.split(","))
    if len(set(cases)) != len(cases) or any(case not in mm.BIT_CASES for case in cases):
        raise argparse.ArgumentTypeError(
            "--cases must name unique bit cases: " + ", ".join(mm.BIT_CASES)
        )
    return cases


def write_json(path: Path, report: Row) -> None:
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _result_lines(report: Row) -> list[str]:
    lines = ["# MBR campaign results", ""]
    for window, stats in report.get("speed", {}).get("windows", {}).items():
        if stats["verdict"] is None:
            lines.append(f"- Speed {window} has no verdict. See analysis.json.")
            continue
        for arm in ARMS:
            seconds, blocks = stats[f"{arm}_step_s"], stats["accepted_blocks"]
            lines.append(f"- Speed {window} {arm} took {seconds:.3f} s over {blocks} blocks.")
    for cell in report.get("bits", {}).get("cells", []):
        result = cell["verdict"] or "no verdict"
        lines.append(f"- Bits ({cell['k']},{cell['seq']}) {cell['arm']} vs baseline, {result}.")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--dataset-shas", type=Path, required=True)
    parser.add_argument("--part", choices=("both", "bits", "speed"), default="both")
    parser.add_argument("--speed-windows", type=mm.parse_windows, default=mm.SPEED_WINDOWS)
    parser.add_argument("--cases", type=parse_cases, default=tuple(mm.BIT_CASES))
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--reference-id")
    args = parser.parse_args(argv)
    try:
        if not mm.is_hex(args.campaign_id) or (
            args.reference_id and not mm.is_hex(args.reference_id)
        ):
            raise ValueError("Campaign IDs must be SHA-256 digests.")
        shas = mm.read_dataset_shas(args.dataset_shas)
        result = {"campaign_id": args.campaign_id}
        passed = True
        if args.part != "speed":
            result["bits"] = bits_report(
                args.root,
                args.campaign_id,
                dataset_shas=shas,
                cases=args.cases,
                reference_root=args.reference_root,
                reference_id=args.reference_id,
            )
            passed &= bits_complete(result["bits"])
        if args.part != "bits":
            result["speed"] = speed_report(
                args.root / "speed",
                args.campaign_id,
                dataset_shas=shas,
                windows=args.speed_windows,
            )
            passed &= speed_complete(result["speed"])
        write_json(args.root / "analysis.json", result)
        (args.root / "rows.md").write_text(
            "\n".join(_result_lines(result)) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as exc:
        Console(stderr=True).print(str(exc), markup=False, highlight=False, soft_wrap=True)
        return 2
    Console().print_json(data={"complete": passed, "analysis": str(args.root / "analysis.json")})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
