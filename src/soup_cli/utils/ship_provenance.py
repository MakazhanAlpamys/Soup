"""Versioned, opt-in drift binding for trusted ship evidence (not attestation)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_SHA256 = re.compile(r"[0-9a-f]{64}")
_MISSING = object()

# Order is part of the diagnostic. These labels are the only binding details we print.
_DRIFT_FIELDS: tuple[tuple[str | None, str, str], ...] = (
    (None, "adapter_merkle_root", "adapter files"),
    (None, "task_eval_sha256", "task-eval file"),
    (None, "source_data_at_verdict_sha256", "training source"),
    (None, "training_data", "--data-sha256 value"),
    ("suites", "names", "general suites"),
    ("suites", "soup_version", "Soup version"),
    ("suites", "scorer_revision", "scorer revision"),
    ("policy", "task_mode", "task mode"),
    ("policy", "forgetting_threshold", "forgetting threshold"),
    ("policy", "general_suite", "general suites"),
    ("policy", "judge_model_sha256", "judge model"),
    ("policy", "noise_floor_runs", "noise-floor runs"),
)
_GENERIC_STALE = "stale provenance: artifact, task, training source, suites or policy differs"


def validate_data_identity(value: str | None) -> None:
    """Caller-supplied identity is an assertion, never inferred training evidence."""
    if value is not None and (not isinstance(value, str) or not _SHA256.fullmatch(value)):
        raise ValueError("--data-sha256 must be a lowercase 64-hex SHA-256")


def policy_hash(policy: dict[str, Any]) -> str:
    payload = json.dumps(policy, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def loop_gate_payload_sha256(payload: dict[str, Any] | Any) -> str:
    """Canonical SHA-256 over the serialized gated (``--gate loop-v2``) evidence blocks."""
    gate_payload = {
        key: payload[key]
        for key in ("gate", "canary_decides", "corrections", "held_out")
    }
    encoded = json.dumps(gate_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def make_binding(
    *, adapter: str | None, task_eval_sha256: str | None,
    source_data_sha256: str | None, data_sha256: str | None,
    suites: list[str], policy: dict[str, Any],
    loop_gate_sha256: str | None = None,
) -> dict[str, Any]:
    """Bind known inputs; unknown inputs stay explicit for ordinary emit flows."""
    from soup_cli.eval.gate import current_baseline_stamp
    from soup_cli.utils.adapter_sign import compute_adapter_manifest

    validate_data_identity(data_sha256)
    # Suite order is not part of score identity; verdict deltas sort names too.
    # Canonicalize both declarations before hashing, without changing callers.
    suites = sorted(suites)
    policy = {**policy, "general_suite": sorted(policy["general_suite"])}
    root = None
    if adapter is not None:
        try:
            manifest = compute_adapter_manifest(adapter)
            if manifest.files:
                root = manifest.merkle_root
        except (OSError, ValueError, TypeError):
            # Existing emit flows may refer to unavailable/non-local artifacts.
            # Opt-in verification refuses unknowns; default emission stays compatible.
            pass
    stamp = current_baseline_stamp()
    binding: dict[str, Any] = {
        "schema_version": 1,
        "adapter_merkle_root": root,
        "task_eval_sha256": task_eval_sha256,
        "source_data_at_verdict_sha256": source_data_sha256,
        "training_data": {"sha256": data_sha256, "source": "caller"}
        if data_sha256 is not None else None,
        "suites": {"names": suites, **stamp},
        "policy": policy,
        "policy_sha256": policy_hash(policy),
    }
    if loop_gate_sha256 is not None:
        binding["loop_gate_sha256"] = loop_gate_sha256
    return binding


def _split_drift_fields(binding: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    """Collect the labelled values and leave a copy of the unlabelled fields."""
    remainder = binding.copy()
    for section in ("suites", "policy"):
        if isinstance(values := remainder.get(section), dict):
            remainder[section] = values.copy()
    values_by_label = []
    for section, key, _ in _DRIFT_FIELDS:
        mapping = remainder if section is None else remainder.get(section)
        value = mapping.pop(key, _MISSING) if isinstance(mapping, dict) else _MISSING
        values_by_label.append(value)
    # Policy integrity is checked before comparison. The table names individual policy changes.
    remainder.pop("policy_sha256", None)
    return values_by_label, remainder


def _stale_provenance_message(got: dict[str, Any], expected: dict[str, Any]) -> str:
    recorded, recorded_remainder = _split_drift_fields(got)
    current, current_remainder = _split_drift_fields(expected)
    if recorded_remainder != current_remainder:
        return _GENERIC_STALE

    labels = dict.fromkeys(
        label
        for (_, _, label), before, after in zip(_DRIFT_FIELDS, recorded, current, strict=True)
        if before != after
    )
    if not labels:
        return _GENERIC_STALE
    return (
        f"stale provenance: changed since the evidence was emitted: {', '.join(labels)}. "
        "Restore what you did not mean to change, or run the evaluation again "
        "and emit new evidence with --emit-evidence."
    )


def check_binding(payload: dict[str, Any], expected: dict[str, Any]) -> None:
    """Refuse unknown/drifted identities without echoing untrusted field values."""
    provenance = payload.get("provenance")
    got = provenance.get("binding") if isinstance(provenance, dict) else None
    if not isinstance(got, dict) or type(got.get("schema_version")) is not int:
        raise ValueError("provenance binding is missing or malformed; re-emit trusted scores")
    try:
        recorded_policy = got.get("policy")
        valid_policy = (isinstance(recorded_policy, dict)
                        and policy_hash(recorded_policy) == got.get("policy_sha256"))
    except (ValueError, TypeError, RecursionError):
        valid_policy = False
    if not valid_policy:
        raise ValueError("provenance policy hash is missing or inconsistent")
    for field in ("adapter_merkle_root", "task_eval_sha256"):
        value = expected.get(field)
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise ValueError(f"provenance comparison needs a known {field}")
    if expected["source_data_at_verdict_sha256"] is None and expected["training_data"] is None:
        raise ValueError("provenance needs a known local training source or explicit --data-sha256")
    if (expected["policy"]["task_mode"] in {"judge_score", "pairwise"}
            and expected["policy"]["judge_model_sha256"] is None):
        raise ValueError("provenance for judge modes needs a declared --judge-model")
    if "gate" in expected["policy"]:
        got_gate_sha = got.get("loop_gate_sha256")
        if (
            not isinstance(got_gate_sha, str)
            or not _SHA256.fullmatch(got_gate_sha)
            or got_gate_sha != expected.get("loop_gate_sha256")
        ):
            raise ValueError(
                "stale provenance: gated evidence differs from "
                "provenance.binding.loop_gate_sha256"
            )
    if got != expected:
        raise ValueError(_stale_provenance_message(got, expected))
    # The stored descriptor must describe the scores being replayed, not merely
    # compare equal to an independent block the caller attached to other scores.
    task = payload.get("task")
    benchmarks = payload.get("benchmarks")
    if (
        not isinstance(task, dict) or task.get("mode") != expected["policy"]["task_mode"]
        or not isinstance(benchmarks, dict)
        or set(benchmarks) != set(expected["suites"]["names"])
    ):
        raise ValueError("provenance does not describe the evidence task mode or benchmark set")
    if "gate" in expected["policy"] and payload.get("gate") != expected["policy"]["gate"]:
        raise ValueError("provenance does not describe the evidence gate")
    # The reward function the scores name (``task.reward``: what the evidence's reader and its
    # replay print) must be the one the binding recorded: the binding is hash-checked above, the
    # task block is not, and a hand-edited ``fn`` or ``sha256`` would otherwise pass.
    if (expected["policy"]["task_mode"] == "reward"
            and task.get("reward") != got["policy"].get("reward")):
        raise ValueError(
            "stale provenance: task.reward is not the reward function recorded in "
            "provenance.binding.policy.reward"
        )


def judge_identity(judge: str | None) -> str | None:
    """Record endpoint identity without leaking URL paths, credentials or query values."""
    return hashlib.sha256(judge.encode("utf-8")).hexdigest() if judge is not None else None
