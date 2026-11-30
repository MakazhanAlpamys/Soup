"""Replayable evidence and provenance binding for ``soup ship --gate loop-v2``."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from soup_cli.cli import app
from soup_cli.commands import ship as ship_cmd
from soup_cli.mcp_server.registry import McpToolError, tool_ship_evidence
from soup_cli.utils import ship_loop_gate as gate
from soup_cli.utils.ship_verdict import (
    DECISION_DONT_SHIP,
    DECISION_SHIP,
    SCHEMA_VERSION,
    BenchmarkDelta,
    ShipVerdict,
    TaskWin,
    apply_loop_gate,
    verdict_from_evidence,
    verdict_to_evidence,
)
from tests.cli_runner import CliRunner
from tests.conftest import strip_ansi

runner = CliRunner()

_RUN_ONLY_KEYS = ("adapter_change", "task_rows")
_MISS = "I do not know."


def _plain(text: str) -> str:
    return " ".join(strip_ansi(text).split())


def _setup_workspace(tmp_path: Path, monkeypatch, *, general_suite: str = "mini_mmlu") -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_model.safetensors").write_bytes(b"local fixture weights")
    (tmp_path / "train.jsonl").write_text('{"text":"train"}\n', encoding="utf-8")
    (tmp_path / "task.jsonl").write_text(
        '{"prompt":"task","expected":"answer"}\n', encoding="utf-8",
    )
    (tmp_path / "soup.yaml").write_text(
        "base: owner/base\ndata: {train: train.jsonl}\n"
        "training: {quantization: none}\neval:\n  ship:\n"
        f"    task_eval: task.jsonl\n    general_suite: {general_suite}\n"
        "    forgetting_threshold: 0.05\n",
        encoding="utf-8",
    )
    return tmp_path


class _LoopStub:
    """Deterministic generator table exercising corrections, held-out edits, tasks, and suites."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.base_answers: dict[str, str] = {}
        self.tuned_answers: dict[str, str] = {}
        self.corrections: list[dict] = []
        self.held_out: list[dict] = []
        self.resolve_calls: list[tuple] = []
        self.task_wins = True
        self.regressed = False

    def add_correction(self, number: int, old_hits: int, new_hits: int) -> None:
        expected = f"alpha{number} bravo{number} charlie{number}"
        hit = f"alpha{number} bravo{number}"
        paraphrases = [f"c{number} p1", f"c{number} p2"]
        for idx, paraphrase in enumerate(paraphrases):
            self.base_answers[paraphrase] = hit if idx < old_hits else _MISS
            self.tuned_answers[paraphrase] = hit if idx < new_hits else _MISS
        self.corrections.append({
            "edit_id": f"e{number}", "expected": expected,
            "original": _MISS, "paraphrases": paraphrases,
        })

    def add_held_out(self, number: int, old_words: int, new_words: int) -> None:
        words = [f"delta{number}", f"echo{number}", f"foxtrot{number}", f"golf{number}"]
        prompt = f"h{number} q"
        self.base_answers[prompt] = " ".join(words[:old_words]) or _MISS
        self.tuned_answers[prompt] = " ".join(words[:new_words]) or _MISS
        self.held_out.append({
            "edit_id": f"h{number}", "prompt": prompt,
            "expected": " ".join(words), "original": _MISS,
        })

    def populate(
        self, *, fixed: int = 0, broken: int = 0, c_ties: int = 0,
        better: int = 0, worse: int = 0, h_ties: int = 0,
    ) -> None:
        c_num = 0
        for count, old_h, new_h in ((fixed, 0, 2), (broken, 2, 0), (c_ties, 1, 1)):
            for _ in range(count):
                c_num += 1
                self.add_correction(c_num, old_h, new_h)
        h_num = 0
        for count, old_w, new_w in ((better, 1, 3), (worse, 3, 1), (h_ties, 2, 2)):
            for _ in range(count):
                h_num += 1
                self.add_held_out(h_num, old_w, new_w)

    def write_inputs(self) -> None:
        (self.root / "corrections.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.corrections), encoding="utf-8",
        )
        (self.root / "held.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.held_out), encoding="utf-8",
        )

    def install(self, monkeypatch) -> None:
        from soup_cli.utils import live_eval

        def fake_resolve(*args, **kwargs):
            self.resolve_calls.append((args, kwargs))

            def base(prompt: str) -> str:
                if prompt in self.base_answers:
                    return self.base_answers[prompt]
                return "wrong" if prompt == "task" else "B"

            def tuned(prompt: str) -> str:
                if prompt in self.tuned_answers:
                    return self.tuned_answers[prompt]
                if prompt == "task":
                    return "answer" if self.task_wins else "wrong"
                return "" if self.regressed else "B"

            base.loaded = ("base", "tok", "cpu")
            tuned.loaded = ("tuned", "tok", "cpu")
            return base, tuned

        def fake_make_generator(model_id, **kwargs):
            loaded = kwargs.get("loaded")
            side = loaded[0] if loaded is not None else "base"

            def gen(prompt: str) -> str:
                table = self.base_answers if side == "base" else self.tuned_answers
                if prompt in table:
                    return table[prompt]
                return "B"

            return gen

        monkeypatch.setattr(ship_cmd, "_resolve_generators", fake_resolve)
        monkeypatch.setattr(live_eval, "make_generator", fake_make_generator)


def _strip_run_only(verdict: dict) -> dict:
    return {k: v for k, v in verdict.items() if k not in _RUN_ONLY_KEYS}


def _run_live(stub: _LoopStub, monkeypatch, *extra: str):
    stub.write_inputs()
    stub.install(monkeypatch)
    return runner.invoke(app, [
        "ship", "--base", "owner/base", "--adapter", "adapter",
        "--config", "soup.yaml", "--device", "cpu", "--gate", "loop-v2",
        "--corrections", "corrections.jsonl", "--held-out", "held.jsonl",
        "--output", "live.json", "--emit-evidence", "ev.json", *extra,
    ])


# ---------------------------------------------------------------------------
# Live emit -> offline replay exact parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("counts", "expected_code", "expected_rule", "expected_canary"),
    [
        (
            dict(fixed=6, c_ties=1, better=1, h_ties=9),
            0, None, False,
        ),
        (
            dict(h_ties=10),
            2, "no_corrections", True,
        ),
        (
            dict(fixed=3, broken=1, c_ties=1, h_ties=3),
            2, "corrections_insufficient", False,
        ),
        (
            dict(fixed=4, broken=1, h_ties=10),
            2, "corrections", False,
        ),
        (
            dict(fixed=6, worse=5, h_ties=2),
            2, "held_out", False,
        ),
    ],
    ids=[
        "ship-pass",
        "no-corrections-canary-decides",
        "insufficient-corrections-not-measured-held-out",
        "corrections-fail",
        "held-out-fail",
    ],
)
def test_live_emit_and_offline_replay_match_across_gate_outcomes(
    tmp_path, monkeypatch, counts, expected_code, expected_rule, expected_canary,
):
    root = _setup_workspace(tmp_path, monkeypatch)
    stub = _LoopStub(root)
    stub.populate(**counts)
    live = _run_live(stub, monkeypatch)
    assert live.exit_code == expected_code, (live.output, repr(live.exception))
    assert len(stub.resolve_calls) == 1

    ev = json.loads((root / "ev.json").read_text(encoding="utf-8"))
    assert ev["schema_version"] == SCHEMA_VERSION == 2
    assert ev["gate"] == "loop-v2"
    assert ev["canary_decides"] is expected_canary
    assert len(ev["corrections"]["edits"]) == len(stub.corrections)
    assert len(ev["held_out"]["edits"]) == len(stub.held_out)

    replay = runner.invoke(app, [
        "ship", "--evidence", "ev.json", "--gate", "loop-v2",
        "--config", "soup.yaml", "--output", "replay.json",
    ])
    assert replay.exit_code == expected_code, (replay.output, repr(replay.exception))
    # Offline replay never touches models.
    assert len(stub.resolve_calls) == 1

    live_out = _strip_run_only(json.loads((root / "live.json").read_text(encoding="utf-8")))
    replay_out = _strip_run_only(json.loads((root / "replay.json").read_text(encoding="utf-8")))
    assert replay_out == live_out
    assert replay_out["failed_rule"] == expected_rule
    assert replay_out["canary_decides"] is expected_canary


def test_suite_regression_and_pairwise_style_survive_replay(tmp_path, monkeypatch):
    root = _setup_workspace(tmp_path, monkeypatch)
    stub = _LoopStub(root)
    stub.populate(fixed=6, better=2, h_ties=8)
    stub.regressed = True
    stub.write_inputs()
    stub.install(monkeypatch)
    monkeypatch.setattr(ship_cmd, "_held_out_win_rate", lambda judge, triples: 0.7)
    monkeypatch.setattr(
        ship_cmd, "_build_pairwise_scorer",
        lambda task_eval, judge_model, **kw: (lambda base_gen, tuned_gen: ship_cmd.LegScore(0.7)),
    )
    live = runner.invoke(app, [
        "ship", "--base", "owner/base", "--adapter", "adapter",
        "--config", "soup.yaml", "--device", "cpu", "--task-mode", "pairwise",
        "--judge-model", "ollama://judge", "--gate", "loop-v2",
        "--corrections", "corrections.jsonl", "--held-out", "held.jsonl",
        "--output", "live.json", "--emit-evidence", "ev.json",
    ])
    assert live.exit_code == 2, (live.output, repr(live.exception))

    replay = runner.invoke(app, [
        "ship", "--evidence", "ev.json", "--gate", "loop-v2",
        "--config", "soup.yaml", "--task-mode", "pairwise", "--judge-model", "ollama://judge",
        "--output", "replay.json",
    ])
    assert replay.exit_code == 2, (replay.output, repr(replay.exception))
    live_out = _strip_run_only(json.loads((root / "live.json").read_text(encoding="utf-8")))
    replay_out = _strip_run_only(json.loads((root / "replay.json").read_text(encoding="utf-8")))
    assert replay_out == live_out
    assert replay_out["failed_rule"] == "regression"
    assert replay_out["held_out"]["style"]["preferred_new"] == 7


# ---------------------------------------------------------------------------
# Bidirectional --gate mismatch guard across CLI, reader, and MCP
# ---------------------------------------------------------------------------


def test_bidirectional_gate_mismatch_refused_on_cli_reader_and_mcp(tmp_path, monkeypatch):
    root = _setup_workspace(tmp_path, monkeypatch)
    stub = _LoopStub(root)
    stub.populate(fixed=5, c_ties=1, better=1, h_ties=4)
    assert _run_live(stub, monkeypatch).exit_code == 0

    gated_ev = json.loads((root / "ev.json").read_text(encoding="utf-8"))
    ungated_ev = {
        "task": {"mode": "metric", "base": 0.0, "tuned": 1.0},
        "benchmarks": {"mini_mmlu": {"base": 0.6, "tuned": 0.6}},
    }
    (root / "ungated.json").write_text(json.dumps(ungated_ev), encoding="utf-8")

    # 1. Gated evidence replayed WITHOUT --gate is refused everywhere.
    cli_missing = runner.invoke(app, [
        "ship", "--evidence", "ev.json", "--output", "should_not_exist.json",
    ])
    assert cli_missing.exit_code == 3, (cli_missing.output, repr(cli_missing.exception))
    assert "--gate loop-v2" in _plain(cli_missing.output)
    assert not (root / "should_not_exist.json").exists()

    with pytest.raises(ValueError, match="--gate loop-v2"):
        verdict_from_evidence(gated_ev)
    with pytest.raises(McpToolError, match="loop-v2"):
        tool_ship_evidence({"evidence": "ev.json"})

    # 2. Ungated evidence replayed WITH --gate loop-v2 is refused everywhere.
    cli_extra = runner.invoke(app, [
        "ship", "--evidence", "ungated.json", "--gate", "loop-v2",
        "--output", "should_not_exist.json",
    ])
    assert cli_extra.exit_code == 3, (cli_extra.output, repr(cli_extra.exception))
    assert "ungated evidence" in _plain(cli_extra.output)
    assert not (root / "should_not_exist.json").exists()

    with pytest.raises(ValueError, match="ungated evidence"):
        verdict_from_evidence(ungated_ev, gate="loop-v2")
    with pytest.raises(McpToolError, match="ungated evidence"):
        tool_ship_evidence({"evidence": "ungated.json", "gate": "loop-v2"})

    # 3. Positive controls: matched pairs replay cleanly on CLI & MCP.
    assert runner.invoke(app, ["ship", "--evidence", "ungated.json"]).exit_code == 0
    assert runner.invoke(app, [
        "ship", "--evidence", "ev.json", "--gate", "loop-v2",
    ]).exit_code == 0
    assert tool_ship_evidence({"evidence": "ev.json", "gate": "loop-v2"})["gate"] == "loop-v2"

    # 4. --corrections / --held-out combined with --evidence are refused (live inputs only).
    for flag, path in (("--corrections", "corrections.jsonl"), ("--held-out", "held.jsonl")):
        bad = runner.invoke(app, [
            "ship", "--evidence", "ev.json", "--gate", "loop-v2", flag, path,
        ])
        assert bad.exit_code == 3, (bad.output, repr(bad.exception))
        assert flag in _plain(bad.output)


# ---------------------------------------------------------------------------
# Provenance binding (--require-provenance) for gated evidence
# ---------------------------------------------------------------------------


def test_provenance_binding_verifies_gated_evidence_and_rejects_edits(tmp_path, monkeypatch):
    root = _setup_workspace(tmp_path, monkeypatch)
    stub = _LoopStub(root)
    stub.populate(fixed=6, c_ties=1, better=2, h_ties=8)
    live = _run_live(stub, monkeypatch)
    assert live.exit_code == 0, (live.output, repr(live.exception))

    bound = json.loads((root / "ev.json").read_text(encoding="utf-8"))
    assert bound["provenance"]["binding"]["policy"]["gate"] == "loop-v2"
    assert len(bound["provenance"]["binding"]["loop_gate_sha256"]) == 64

    # Positive control: unmodified strict provenance verification passes, and restamp preserves.
    strict_ok = runner.invoke(app, [
        "ship", "--evidence", "ev.json", "--config", "soup.yaml",
        "--adapter", "adapter", "--gate", "loop-v2", "--require-provenance",
        "--emit-evidence", "restamped.json",
    ])
    assert strict_ok.exit_code == 0, (strict_ok.output, repr(strict_ok.exception))
    restamped = json.loads((root / "restamped.json").read_text(encoding="utf-8"))
    assert restamped["provenance"]["binding"] == bound["provenance"]["binding"]

    # Control: ungated bound evidence keeps exact pre-gate binding (no gate / loop_gate_sha256).
    (root / "raw.json").write_text(json.dumps({
        "task": {"mode": "metric", "base": 0.0, "tuned": 1.0},
        "benchmarks": {"mini_mmlu": {"base": 0.6, "tuned": 0.6}},
    }), encoding="utf-8")
    assert runner.invoke(app, [
        "ship", "--evidence", "raw.json", "--config", "soup.yaml",
        "--adapter", "adapter", "--emit-evidence", "ungated_bound.json",
    ]).exit_code == 0
    ungated_bound = json.loads((root / "ungated_bound.json").read_text(encoding="utf-8"))
    assert "gate" not in ungated_bound["provenance"]["binding"]["policy"]
    assert "loop_gate_sha256" not in ungated_bound["provenance"]["binding"]

    # Mutate stored fields in multiple ways that still pass schema validation:
    def _write_tamper(fn) -> None:
        tampered = copy.deepcopy(bound)
        fn(tampered)
        (root / "tampered.json").write_text(json.dumps(tampered), encoding="utf-8")

    # (a) Per-edit hit count edited keeping summary counts unchanged (old_hits 0 -> 1, new_hits=2).
    _write_tamper(lambda d: d["corrections"]["edits"][0].__setitem__("old_hits", 1))
    # Plain replay without --require-provenance still accepts schema-valid edit...
    assert runner.invoke(app, [
        "ship", "--evidence", "tampered.json", "--gate", "loop-v2",
    ]).exit_code == 0
    # ...but --require-provenance refuses it via loop_gate_sha256.
    refused = runner.invoke(app, [
        "ship", "--evidence", "tampered.json", "--config", "soup.yaml",
        "--adapter", "adapter", "--gate", "loop-v2", "--require-provenance",
    ])
    assert refused.exit_code == 3, (refused.output, repr(refused.exception))
    assert "provenance" in _plain(refused.output).lower()

    # (b) Summary + edit count both edited consistently (6 fixed -> 5 fixed + 2 ties).
    def _edit_correction_count_consistently(d: dict) -> None:
        d["corrections"]["edits"][5]["new_hits"] = 1
        d["corrections"]["edits"][5]["old_hits"] = 1
        d["corrections"]["fixed"] = 5
        d["corrections"]["ties"] = 2
        d["corrections"]["p_value"] = gate.sign_test(5, 5)

    _write_tamper(_edit_correction_count_consistently)
    refused_corr = runner.invoke(app, [
        "ship", "--evidence", "tampered.json", "--config", "soup.yaml",
        "--adapter", "adapter", "--gate", "loop-v2", "--require-provenance",
    ])
    assert refused_corr.exit_code == 3
    assert "loop_gate_sha256" in _plain(refused_corr.output)

    # (c) Held-out edit recall edited consistently (tie h3: old=0.5 -> 0.0 => +1 better).
    def _edit_held_out_consistently(d: dict) -> None:
        d["held_out"]["edits"][2]["old_recall"] = 0.0
        d["held_out"]["better"] = 3
        d["held_out"]["ties"] = 7
        d["held_out"]["p_value"] = gate.sign_test(0, 3)

    _write_tamper(_edit_held_out_consistently)
    assert runner.invoke(app, [
        "ship", "--evidence", "tampered.json", "--config", "soup.yaml",
        "--adapter", "adapter", "--gate", "loop-v2", "--require-provenance",
    ]).exit_code == 3

    # (d) Missing loop_gate_sha256 inside binding.
    _write_tamper(lambda d: d["provenance"]["binding"].pop("loop_gate_sha256"))
    assert runner.invoke(app, [
        "ship", "--evidence", "tampered.json", "--config", "soup.yaml",
        "--adapter", "adapter", "--gate", "loop-v2", "--require-provenance",
    ]).exit_code == 3


# ---------------------------------------------------------------------------
# Direct reader / writer boundary checks
# ---------------------------------------------------------------------------


def _sample_gated_payload() -> dict:
    return {
        "schema_version": 2,
        "task": {"mode": "metric", "base": 0.2, "tuned": 0.8},
        "benchmarks": {"mini_mmlu": {"base": 0.7, "tuned": 0.71}},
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
            "edits": [
                {"edit_id": "h1", "old_recall": 0.25, "new_recall": 0.75},
                *[
                    {"edit_id": f"h{i}", "old_recall": 0.5, "new_recall": 0.5}
                    for i in range(2, 6)
                ],
            ],
        },
    }


def test_gated_evidence_schema_validation_rejects_inconsistencies(monkeypatch):
    from soup_cli.utils import ship_verdict

    calls: list[tuple] = []
    real_decide = ship_verdict.decide_loop_gate

    def spy_decide(corrections, held_out, *, suites_failed_rule):
        calls.append((corrections.fixed, held_out.better, suites_failed_rule))
        return real_decide(corrections, held_out, suites_failed_rule=suites_failed_rule)

    monkeypatch.setattr(ship_verdict, "decide_loop_gate", spy_decide)
    valid = _sample_gated_payload()
    verdict = verdict_from_evidence(valid, gate="loop-v2")
    assert calls == [(5, 1, None)]
    assert verdict.decision == DECISION_SHIP
    assert verdict_to_evidence(verdict) == valid

    # v1 rejects every gated root key.
    for key in ("gate", "corrections", "held_out", "canary_decides"):
        v1_bad = {
            "task": valid["task"], "benchmarks": valid["benchmarks"],
            key: copy.deepcopy(valid[key]),
        }
        with pytest.raises(ValueError, match="schema_version 2"):
            verdict_from_evidence(v1_bad, gate="loop-v2")

    # Contradictory summary, p-value, outcome, scoring, canary_decides, duplicates, and bounds.
    mutations = [
        lambda d: d.__setitem__("canary_decides", True),
        lambda d: d["corrections"].__setitem__("fixed", 4),
        lambda d: d["corrections"].__setitem__("outcome", "fail"),
        lambda d: d["corrections"].__setitem__("p_value", 0.5),
        lambda d: d["corrections"]["scoring"].__setitem__("threshold", 0.7),
        lambda d: d["corrections"]["edits"][1].__setitem__("edit_id", "e1"),
        lambda d: d["corrections"]["edits"][0].__setitem__("edit_id", "bad\x00id"),
        lambda d: d["corrections"]["edits"][0].__setitem__("old_hits", 3),
        lambda d: d["held_out"].__setitem__("better", 0),
        lambda d: d["held_out"].__setitem__("outcome", "pass"),
        lambda d: d["held_out"].__setitem__("p_value", 0.25),
        lambda d: d["held_out"]["edits"][0].__setitem__("new_recall", 1.5),
        lambda d: d["held_out"].__setitem__(
            "style", {"preferred_new": 4, "preferred_old": 1, "n": 4, "p_value": 0.375},
        ),
        lambda d: d["held_out"].__setitem__(
            "style", {"preferred_new": 3, "preferred_old": 1, "n": 5, "p_value": 0.375},
        ),
        lambda d: d.pop("held_out"),
    ]
    for mutate in mutations:
        broken = copy.deepcopy(valid)
        mutate(broken)
        with pytest.raises(ValueError):
            verdict_from_evidence(broken, gate="loop-v2")

    # Expecting null p_value on all-ties must refuse a non-null p_value.
    all_ties = copy.deepcopy(valid)
    all_ties["held_out"] = {
        "better": 0, "worse": 0, "ties": 0, "n": 0, "p_value": 0.5,
        "scoring": {"method": "added_recall", "threshold": 0.5, "template": None},
        "outcome": "not_measured", "edits": [],
    }
    with pytest.raises(ValueError, match="must be null"):
        verdict_from_evidence(all_ties, gate="loop-v2")

    # Direct check_binding rejects gated expected binding when payload lacks gate.
    from soup_cli.utils.ship_provenance import check_binding, loop_gate_payload_sha256, make_binding

    gate_sha = loop_gate_payload_sha256(valid)
    expected = make_binding(
        adapter=None, task_eval_sha256=None, source_data_sha256=None, data_sha256="a" * 64,
        suites=["mini_mmlu"], policy={
            "task_mode": "metric", "forgetting_threshold": 0.05,
            "general_suite": ["mini_mmlu"], "judge_model_sha256": None,
            "noise_floor_runs": None, "gate": "loop-v2",
        },
        loop_gate_sha256=gate_sha,
    )
    expected["adapter_merkle_root"] = "b" * 64
    expected["task_eval_sha256"] = "c" * 64
    payload_no_gate = copy.deepcopy(valid)
    payload_no_gate["provenance"] = {"binding": copy.deepcopy(expected)}
    payload_no_gate.pop("gate")
    with pytest.raises(ValueError, match="evidence gate"):
        check_binding(payload_no_gate, expected)

    # Direct programmatic ShipVerdict without per-edit records refuses to emit incomplete evidence.
    synthetic = apply_loop_gate(
        ShipVerdict(
            decision=DECISION_DONT_SHIP,
            task_win=TaskWin(mode="metric", base=0.1, tuned=0.9, won=True),
            benchmark_deltas=(BenchmarkDelta("mini_mmlu", 0.7, 0.7, 0.0, False),),
            failed_rule=None,
            forgetting_threshold=0.05,
            soup_version="0",
        ),
        gate.corrections_check(5, 0, 0, 10, rows=5),
        gate.held_out_check(0, 0, 0),
    )
    with pytest.raises(ValueError, match="per-edit inputs"):
        verdict_to_evidence(synthetic)
