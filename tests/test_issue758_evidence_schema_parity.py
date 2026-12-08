"""Regression contract for issue #758: all evidence readers stay in lockstep."""

from __future__ import annotations

import copy
import json

import pytest
import typer
from typer.testing import CliRunner

from soup_cli.commands import ship as ship_cmd
from soup_cli.commands.ship import _verdict_from_evidence
from soup_cli.mcp_server.registry import McpToolError, tool_ship_evidence
from soup_cli.utils.ship_verdict import (
    DECISION_SHIP,
    EVIDENCE_SCHEMA_FIELDS,
    floor_exceeds_threshold,
    verdict_to_dict,
    verdict_to_evidence,
)

FORGETTING_THRESHOLD = 0.05
ALTERNATE_FORGETTING_THRESHOLD = 0.10
EVIDENCE_FILENAME = "evidence.json"
CLI_OUTPUT_FILENAME = "cli-verdict.json"
PROVENANCE_FIELD = "provenance"


EVIDENCE_CORPUS = (
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.72}},
    },
    {
        "task": {"mode": "judge_score", "base": 0.45, "tuned": 0.65},
        "benchmarks": {"mini_math": {"base": 0.80, "tuned": 0.72}},
        "noise_floor": {
            "runs": 2,
            "floors": {"__task__": 0.02, "mini_math": 0.10},
            "judge_inclusive": True,
        },
        "provenance": {"config_sha": "a" * 64},
    },
    {
        "task": {"mode": "pairwise", "base": 0.50, "tuned": 0.50},
        "benchmarks": {"mini_safety": {"base": 0.95, "tuned": 0.70}},
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.72}},
        "numerics": "4bit",
    },
    # schema version 2 (soup-cli 0.78): the task detail and what was judged. Truncation 5 -> 14
    # of 64 raises the truncation_growth warning, which changes neither decision nor exit code.
    {
        "schema_version": 2,
        "task": {
            "mode": "metric",
            "base": 0.59,
            "tuned": 0.72,
            "rows": {"better": 25, "worse": 17, "same": 22, "n": 64},
            "truncated": {"base": 5, "tuned": 14, "n": 64, "max_new_tokens": 256},
            "generation_failures": {"base": 0, "tuned": 2, "n": 64},
        },
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.72}},
        "judged": {
            "base": "Qwen/Qwen3-0.6B",
            "adapter": "out/checkpoint-12",
            "tuned": None,
            "base_adapter": "prod",
            "checkpoint_step": 12,
        },
    },
    # version 2 that names the per-row file written next to it (a bare file name)
    {
        "schema_version": 2,
        "task": {
            "mode": "metric",
            "base": 0.25,
            "tuned": 0.5,
            "rows": {"better": 2, "worse": 0, "same": 2, "n": 4},
        },
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.72}},
        "task_rows": "verdict.task-rows.jsonl",
    },
    # version 2, reward mode: what scored the leg (a file's name and hash) and the descriptive
    # paired summary (12 rows: not underpowered); neither decides anything
    {
        "schema_version": 2,
        "task": {
            "mode": "reward",
            "base": 0.5,
            "tuned": 0.6,
            "rows": {"better": 7, "worse": 3, "same": 2, "n": 12},
            "reward": {"fn": "rewards/score.py", "sha256": "a" * 64},
            "paired": {
                "n": 12, "better": 7, "worse": 3, "same": 2, "mean_difference": 0.1,
                "ci_low": -0.05, "ci_high": 0.25, "confidence": 0.95, "resamples": 2000,
                "seed": 20261114, "underpowered": False,
            },
        },
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.72}},
    },
    # version 2 with nothing measured: every count is null, never 0
    {
        "schema_version": 2,
        "task": {
            "mode": "judge_score",
            "base": 0.45,
            "tuned": 0.30,
            "truncated": {"base": None, "tuned": None, "n": 8, "max_new_tokens": None},
        },
        "benchmarks": {"mini_math": {"base": 0.80, "tuned": 0.79}},
        "judged": {
            "base": "base-model",
            "adapter": None,
            "tuned": "tuned-model",
            "base_adapter": None,
            "checkpoint_step": None,
        },
    },
    {
        # #2520: a reference-judged leg records its judge mode and template (schema version 2).
        "schema_version": 2,
        "task": {
            "mode": "pairwise", "base": 0.50, "tuned": 0.75,
            "judge_mode": "reference",
            "judge_template": {"id": "pairwise.reference", "version": 1},
        },
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.71}},
    },
    {
        # #2571: --gate loop-v2 gated evidence with per-edit inputs and pairwise style note.
        "schema_version": 2,
        "task": {"mode": "pairwise", "base": 0.50, "tuned": 0.70},
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.72}},
        "gate": "loop-v2",
        "canary_decides": False,
        "corrections": {
            "fixed": 5, "broken": 0, "ties": 0, "n_edits": 5, "n_paraphrases": 10,
            "p_value": 1 / 32,
            "scoring": {"method": "added_recall", "threshold": 0.5, "template": None},
            "outcome": "pass",
            "edits": [
                {"edit_id": f"e{i}", "old_hits": 0, "new_hits": 2, "n_paraphrases": 2}
                for i in range(1, 6)
            ],
        },
        "held_out": {
            "better": 1, "worse": 0, "ties": 4, "n": 5, "p_value": 1.0,
            "scoring": {"method": "added_recall", "threshold": 0.5, "template": None},
            "outcome": "weak",
            "style": {"preferred_new": 4, "preferred_old": 1, "n": 5, "p_value": 0.375},
            "edits": [
                {"edit_id": "h1", "old_recall": 0.25, "new_recall": 0.75},
                *[
                    {"edit_id": f"h{i}", "old_recall": 0.5, "new_recall": 0.5}
                    for i in range(2, 6)
                ],
            ],
        },
    },
)


def test_corpus_covers_every_registered_evidence_field():
    """Every current optional field has a non-default parity example."""
    observed = {
        "root": set().union(*(evidence.keys() for evidence in EVIDENCE_CORPUS)),
        "task": set().union(
            *(evidence["task"].keys() for evidence in EVIDENCE_CORPUS)
        ),
        "benchmark": set().union(
            *(
                entry.keys()
                for evidence in EVIDENCE_CORPUS
                for entry in evidence["benchmarks"].values()
            )
        ),
        "noise_floor": set().union(
            *(
                evidence["noise_floor"].keys()
                for evidence in EVIDENCE_CORPUS
                if "noise_floor" in evidence
            )
        ),
        # the schema-version-2 blocks nested in the task and at the root
        "rows": set().union(
            *(
                evidence["task"]["rows"].keys()
                for evidence in EVIDENCE_CORPUS
                if "rows" in evidence["task"]
            )
        ),
        "truncated": set().union(
            *(
                evidence["task"]["truncated"].keys()
                for evidence in EVIDENCE_CORPUS
                if "truncated" in evidence["task"]
            )
        ),
        "generation_failures": set().union(
            *(
                evidence["task"]["generation_failures"].keys()
                for evidence in EVIDENCE_CORPUS
                if "generation_failures" in evidence["task"]
            )
        ),
        "judged": set().union(
            *(
                evidence["judged"].keys()
                for evidence in EVIDENCE_CORPUS
                if "judged" in evidence
            )
        ),
        "reward": set().union(
            *(
                evidence["task"]["reward"].keys()
                for evidence in EVIDENCE_CORPUS
                if "reward" in evidence["task"]
            )
        ),
        "paired": set().union(
            *(
                evidence["task"]["paired"].keys()
                for evidence in EVIDENCE_CORPUS
                if "paired" in evidence["task"]
            )
        ),
        "corrections": set().union(
            *(
                evidence["corrections"].keys()
                for evidence in EVIDENCE_CORPUS
                if "corrections" in evidence
            )
        ),
        "correction_edit": set().union(
            *(
                edit.keys()
                for evidence in EVIDENCE_CORPUS
                if "corrections" in evidence
                for edit in evidence["corrections"]["edits"]
            )
        ),
        "held_out": set().union(
            *(
                evidence["held_out"].keys()
                for evidence in EVIDENCE_CORPUS
                if "held_out" in evidence
            )
        ),
        "held_out_edit": set().union(
            *(
                edit.keys()
                for evidence in EVIDENCE_CORPUS
                if "held_out" in evidence
                for edit in evidence["held_out"]["edits"]
            )
        ),
        "loop_scoring": set().union(
            *(
                evidence[section]["scoring"].keys()
                for evidence in EVIDENCE_CORPUS
                for section in ("corrections", "held_out")
                if section in evidence
            )
        ),
        "loop_style": set().union(
            *(
                evidence["held_out"]["style"].keys()
                for evidence in EVIDENCE_CORPUS
                if "held_out" in evidence and "style" in evidence["held_out"]
            )
        ),
    }

    assert observed == EVIDENCE_SCHEMA_FIELDS


MALFORMED_CORPUS = (
    [],
    {"benchmarks": {}},
    {"task": {"mode": "unknown", "base": 0.50, "tuned": 0.60}},
    {"task": {"mode": "metric", "base": 0.50}, "benchmarks": {}},
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.60},
        "benchmarks": [],
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.60},
        "benchmarks": {"mini_mmlu": {"base": 0.70}},
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.60},
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": "invalid"}},
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.60},
        "benchmarks": {},
        "noise_floor": {"runs": 1, "floors": {}},
    },
    {
        "task": {"mode": "metric", "base": "invalid", "tuned": 0.60},
        "benchmarks": {},
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.60},
        "benchmarks": {},
        "future_optional": {},
    },
    {
        "task": {
            "mode": "metric",
            "base": 0.50,
            "tuned": 0.60,
            "future_optional": True,
        },
        "benchmarks": {},
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.60},
        "benchmarks": {
            "mini_mmlu": {"base": 0.70, "tuned": 0.71, "future_optional": True}
        },
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.60},
        "benchmarks": {},
        "noise_floor": {"runs": 2, "floors": {}, "future_optional": True},
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.72}},
        "numerics": "nf4",
    },
    # schema version 2: a version this reader does not know, and v2 keys without the version
    {
        "schema_version": 3,
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {},
    },
    {
        "schema_version": True,
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {},
    },
    {
        "task": {
            "mode": "metric",
            "base": 0.50,
            "tuned": 0.80,
            "rows": {"better": 1, "worse": 0, "same": 0, "n": 1},
        },
        "benchmarks": {},
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {},
        "judged": {
            "base": "m", "adapter": None, "tuned": None, "base_adapter": None,
            "checkpoint_step": None,
        },
    },
    {
        "schema_version": 2,
        "task": {
            "mode": "metric",
            "base": 0.50,
            "tuned": 0.80,
            "rows": {"better": 1, "worse": 1, "same": 1, "n": 4},
        },
        "benchmarks": {},
    },
    # the per-row pointer must be a bare file name; under version 1 it is a version-2 key
    {
        "schema_version": 2,
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {},
        "task_rows": "../verdict.task-rows.jsonl",
    },
    {
        "schema_version": 2,
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {},
        "task_rows": "/abs/verdict.task-rows.jsonl",
    },
    {
        "schema_version": 2,
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {},
        "task_rows": True,
    },
    {
        "task": {"mode": "metric", "base": 0.50, "tuned": 0.80},
        "benchmarks": {},
        "task_rows": "verdict.task-rows.jsonl",
    },
    # reward mode must name its function, and no other mode may
    {
        "schema_version": 2,
        "task": {"mode": "reward", "base": 0.50, "tuned": 0.80},
        "benchmarks": {},
    },
    {
        "schema_version": 2,
        "task": {
            "mode": "metric", "base": 0.50, "tuned": 0.80,
            "reward": {"fn": "accuracy", "sha256": None},
        },
        "benchmarks": {},
    },
    {
        "schema_version": 2,
        "task": {
            "mode": "reward", "base": 0.50, "tuned": 0.80,
            "reward": {"fn": "a\x1b[2Jb.py", "sha256": None},
        },
        "benchmarks": {},
    },
    {
        "task": {
            "mode": "reward", "base": 0.50, "tuned": 0.80,
            "reward": {"fn": "accuracy", "sha256": None},
        },
        "benchmarks": {},
    },
    {
        # #2520: judge_mode without judge_template.
        "schema_version": 2,
        "task": {"mode": "judge_score", "base": 0.5, "tuned": 0.6, "judge_mode": "reference"},
        "benchmarks": {},
    },
    {
        # #2520: a metric leg has no judge.
        "schema_version": 2,
        "task": {
            "mode": "metric", "base": 0.5, "tuned": 0.6, "judge_mode": "reference",
            "judge_template": {"id": "judge_score.reference", "version": 1},
        },
        "benchmarks": {},
    },
    {
        # #2571: gated field without gate name, and gated block with bad count.
        "schema_version": 2,
        "task": {"mode": "metric", "base": 0.5, "tuned": 0.6},
        "benchmarks": {},
        "canary_decides": False,
    },
    {
        "schema_version": 2,
        "task": {"mode": "metric", "base": 0.5, "tuned": 0.6},
        "benchmarks": {},
        "gate": "loop-v3",
    },
)


def _write_evidence(tmp_path, payload: object) -> None:
    (tmp_path / EVIDENCE_FILENAME).write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _mcp_verdict(tmp_path, monkeypatch, payload: object) -> dict:
    monkeypatch.chdir(tmp_path)
    _write_evidence(tmp_path, payload)
    req = {
        "evidence": EVIDENCE_FILENAME,
        "forgetting_threshold": FORGETTING_THRESHOLD,
    }
    if isinstance(payload, dict) and isinstance(payload.get("gate"), str):
        req["gate"] = payload["gate"]
    return tool_ship_evidence(req)


def _cli_verdict(tmp_path, monkeypatch, payload: object):
    monkeypatch.chdir(tmp_path)
    _write_evidence(tmp_path, payload)
    args = [
        "--evidence",
        EVIDENCE_FILENAME,
        "--forgetting-threshold",
        str(FORGETTING_THRESHOLD),
        "--output",
        CLI_OUTPUT_FILENAME,
    ]
    if isinstance(payload, dict) and isinstance(payload.get("gate"), str):
        args.extend(["--gate", payload["gate"]])
    result = CliRunner().invoke(ship_cmd.app, args)
    output_path = tmp_path / CLI_OUTPUT_FILENAME
    output = (
        json.loads(output_path.read_text(encoding="utf-8"))
        if output_path.exists()
        else None
    )
    return result, output


@pytest.mark.parametrize("evidence", EVIDENCE_CORPUS)
def test_all_readers_report_every_verdict_field_identically(
    tmp_path, monkeypatch, evidence
):
    """Both public surfaces must be projections of one canonical decoder."""
    from soup_cli.utils.ship_verdict import verdict_from_evidence

    canonical = verdict_from_evidence(
        evidence,
        forgetting_threshold=FORGETTING_THRESHOLD,
        gate=evidence.get("gate"),
    )
    cli_result, cli = _cli_verdict(
        tmp_path, monkeypatch, copy.deepcopy(evidence)
    )
    mcp = _mcp_verdict(tmp_path, monkeypatch, copy.deepcopy(evidence))
    mcp_warnings = mcp.pop("warnings")

    expected = verdict_to_dict(canonical)
    expected_exit = 0 if canonical.decision == DECISION_SHIP else 2
    assert cli_result.exit_code == expected_exit, (
        cli_result.output,
        repr(cli_result.exception),
    )
    assert cli == expected
    assert mcp == expected

    widened = floor_exceeds_threshold(
        canonical.noise_floor, canonical.forgetting_threshold
    )
    assert bool(mcp_warnings) == bool(widened)
    assert ("LOOSER" in cli_result.output) == bool(widened)
    for name, value in widened:
        warning_text = "\n".join(mcp_warnings)
        for token in (
            name,
            f"{value:.4f}",
            f"{canonical.forgetting_threshold:.4f}",
            "LOOSER",
        ):
            assert token in cli_result.output
            assert token in warning_text


@pytest.mark.parametrize("evidence", EVIDENCE_CORPUS)
def test_schema_keys_are_derived_from_the_canonical_serializer(evidence):
    """A producer-added schema key cannot be silently ignored by a reader.

    SEMANTIC BACKSTOP — do not prune this as redundant with the parity cases.
    Once one decoder serves both surfaces, the parity assertions can only prove
    the two readers AGREE, not that they are right: a key dropped in the shared
    decoder is dropped identically on both sides and every parity case still
    passes. This round-trip against `verdict_to_evidence` is the only test that
    fails in that case (maintainer mutation run on #768: ignoring `noise_floor`
    in the shared decoder left 24 of 25 tests green, and only this one caught it).
    """
    from soup_cli.utils.ship_verdict import verdict_from_evidence

    canonical = verdict_from_evidence(
        evidence,
        forgetting_threshold=FORGETTING_THRESHOLD,
        gate=evidence.get("gate"),
    )
    replay = verdict_to_evidence(
        canonical,
        provenance=evidence.get(PROVENANCE_FIELD),
        task_rows=evidence.get("task_rows"),  # metadata of the file, like the provenance
    )

    assert replay == evidence


@pytest.mark.parametrize("evidence", MALFORMED_CORPUS)
def test_all_readers_refuse_the_same_malformed_corpus(
    tmp_path, monkeypatch, evidence
):
    """Malformed evidence is a refusal everywhere, never a partial verdict."""
    from soup_cli.utils.ship_verdict import verdict_from_evidence

    with pytest.raises((TypeError, ValueError)):
        verdict_from_evidence(evidence, forgetting_threshold=FORGETTING_THRESHOLD)

    cli_result, cli_output = _cli_verdict(
        tmp_path, monkeypatch, copy.deepcopy(evidence)
    )
    assert cli_result.exit_code == 3, (
        cli_result.output,
        repr(cli_result.exception),
    )
    assert cli_output is None

    with pytest.raises(McpToolError):
        _mcp_verdict(tmp_path, monkeypatch, copy.deepcopy(evidence))


_HOSTILE_EVIDENCE_VALUE = "\x1b[2J\x1b[31mPWNED-BY-EVIDENCE"


@pytest.mark.parametrize(
    "payload",
    (
        {
            "task": {"mode": _HOSTILE_EVIDENCE_VALUE, "base": 0.3, "tuned": 0.4},
            "benchmarks": {"mini_mmlu": {"base": 0.26, "tuned": 0.25}},
        },
        {
            "task": {"mode": "metric", "base": 0.3, "tuned": 0.4},
            "benchmarks": {"mini_mmlu": {"base": 0.26, "tuned": 0.25}},
            _HOSTILE_EVIDENCE_VALUE: "unsupported",
        },
    ),
    ids=("hostile-task-mode", "hostile-unknown-field"),
)
def test_mcp_refusals_do_not_echo_evidence_content(tmp_path, monkeypatch, payload):
    """`McpToolError` stays path-free/user-input-free after the reader was shared.

    The shared decoder quotes the offending value so the CLI can name it on
    stderr. That text is untrusted evidence-file content, and the MCP surface
    documents its errors as fixed strings, so the registry re-wraps the decoder
    message instead of forwarding it to the client.
    """
    monkeypatch.chdir(tmp_path)
    _write_evidence(tmp_path, copy.deepcopy(payload))
    with pytest.raises(McpToolError) as mcp_error:
        tool_ship_evidence({"evidence": EVIDENCE_FILENAME})

    message = str(mcp_error.value)
    assert "PWNED-BY-EVIDENCE" not in message
    assert "\x1b" not in message
    # The schema path survives so the refusal still says what it refused.
    assert "<redacted>" in message
    assert message.endswith("(ValueError)")

    # The CLI keeps the rich message: the convention is MCP-side, not a
    # downgrade of the operator-facing diagnostic.
    cli_result, cli_output = _cli_verdict(tmp_path, monkeypatch, copy.deepcopy(payload))
    assert cli_result.exit_code == 3
    assert cli_output is None
    assert "PWNED-BY-EVIDENCE" in cli_result.output


@pytest.mark.parametrize(
    ("raw", "expected"),
    (
        ("'only quoted'", "<redacted> (ValueError)"),
        ("", "invalid evidence (ValueError)"),
        ('evidence.task.mode; got "x"', "evidence.task.mode; got <redacted> (ValueError)"),
        # `repr()` always balances its quotes, so the decoder cannot emit this
        # today — but the boundary must not fail open if one ever does.
        ("unterminated 'PWNED", "unterminated <redacted> (ValueError)"),
        # A value holding BOTH quote characters: repr() delimits with single
        # quotes and escapes the internal ones, so a regex that pairs on bare
        # quotes slips by one and leaks the text between them (#758 review).
        (
            repr("a'LEAKED'b\"") + " needs 'x'",
            "<redacted> needs <redacted> (ValueError)",
        ),
        (
            repr('a"LEAKED"b') + " bad",
            "<redacted> bad (ValueError)",
        ),
    ),
    ids=(
        "fully-quoted",
        "empty-message",
        "double-quoted",
        "unterminated-quote",
        "both-quote-types",
        "double-inside-single",
    ),
)
def test_mcp_error_sanitizer_never_returns_an_empty_message(raw, expected):
    """A decoder message that is entirely quoted must not redact down to nothing."""
    from soup_cli.mcp_server.registry import _evidence_error_message

    assert _evidence_error_message(ValueError(raw)) == expected


def test_mcp_refusal_still_names_the_schema_block_it_refused(tmp_path, monkeypatch):
    """Redaction must not flatten the message into an unactionable string.

    The v0.73.2 contract (`test_v07302.py`) requires the MCP refusal to name
    `noise_floor`, so only quoted evidence VALUES may be stripped — the schema
    path is a constant and stays.
    """
    payload = copy.deepcopy(EVIDENCE_CORPUS[0])
    payload["noise_floor"] = {"runs": 1, "floors": {"x": 0.12}}

    monkeypatch.chdir(tmp_path)
    _write_evidence(tmp_path, payload)
    with pytest.raises(McpToolError, match="noise_floor"):
        tool_ship_evidence({"evidence": EVIDENCE_FILENAME})


@pytest.mark.parametrize("threshold", (True, -0.01, 1.01, float("nan")))
def test_all_readers_refuse_the_same_invalid_threshold(
    tmp_path, monkeypatch, threshold
):
    """Threshold validation is part of the shared evidence-reader contract."""
    from soup_cli.utils.ship_verdict import verdict_from_evidence

    evidence = copy.deepcopy(EVIDENCE_CORPUS[0])
    with pytest.raises((TypeError, ValueError)):
        verdict_from_evidence(evidence, forgetting_threshold=threshold)

    with pytest.raises(typer.Exit) as cli_error:
        _verdict_from_evidence(evidence, forgetting_threshold=threshold)
    assert cli_error.value.exit_code == 3

    monkeypatch.chdir(tmp_path)
    _write_evidence(tmp_path, evidence)
    with pytest.raises(McpToolError):
        tool_ship_evidence(
            {"evidence": EVIDENCE_FILENAME, "forgetting_threshold": threshold}
        )


def test_mcp_omitted_threshold_uses_canonical_default(tmp_path, monkeypatch):
    """The MCP default must follow the canonical decoder rather than drift."""
    from soup_cli.utils import ship_verdict

    monkeypatch.setattr(
        ship_verdict,
        "DEFAULT_FORGETTING_THRESHOLD",
        ALTERNATE_FORGETTING_THRESHOLD,
    )
    monkeypatch.chdir(tmp_path)
    _write_evidence(tmp_path, copy.deepcopy(EVIDENCE_CORPUS[0]))

    verdict = tool_ship_evidence({"evidence": EVIDENCE_FILENAME})

    assert verdict["forgetting_threshold"] == ALTERNATE_FORGETTING_THRESHOLD
