"""Synthetic CLI probe for model lifetime ordering."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from soup_cli.cli import app
from soup_cli.eval import quant_check, quant_performance
from tests.conftest import make_cli_runner


@pytest.mark.parametrize(
    ("performance", "fails"), [(False, False), (True, False), (False, True)],
    ids=["plain", "performance", "plain-failure"],
)
def test_models_do_not_overlap(tmp_path, monkeypatch, performance, fails):
    monkeypatch.chdir(tmp_path)
    for name in ("before", "after"):
        (tmp_path / name).mkdir()
    (tmp_path / "tasks.jsonl").write_text(
        '{"prompt": "question", "expected": "ok", "scoring": "exact"}\n',
        encoding="utf-8",
    )
    events = []
    clock = [0.0]
    monkeypatch.setattr(quant_performance, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(quant_performance, "resolve_performance_device", lambda device: "cpu")

    class Generator:
        device = "cpu"
        dtype = "float32"
        last_generated_tokens = 1

        def __init__(self, model_path):
            self.name = Path(model_path).name
            events.append(f"load:{self.name}")

        def __call__(self, prompt):
            events.append(f"generate:{self.name}")
            if fails:
                raise RuntimeError("synthetic generation failure")
            clock[0] += 0.01
            return "ok"

        def close(self):
            events.append(f"close:{self.name}")

    def factory(model_path, **kwargs):
        return Generator(model_path)

    monkeypatch.setattr(quant_check, "make_model_generator", factory)
    args = [
        "eval", "quant-check", "--before", "before", "--after", "after",
        "--tasks", "tasks.jsonl", "--format", "json",
    ]
    if performance:
        args += ["--performance", "--device", "cpu",
                 "--performance-warmup", "0", "--performance-repeats", "1"]
    if fails:
        args += ["--allow-stub"]
    result = make_cli_runner().invoke(app, args)
    if fails:
        assert result.exit_code == 1 and "synthetic generation failure" in result.output
        assert events == ["load:before", "generate:before", "close:before"]
        return
    assert result.exit_code == 0, (result.output, result.exception)
    payload = json.loads(result.output)
    assert payload["rows"] == [
        {"task": "default", "before": 1.0, "after": 1.0, "delta": 0.0, "verdict": "OK"}
    ]
    assert ("performance" in payload) is performance
    assert events == [
        "load:before", "generate:before", "close:before",
        "load:after", "generate:after", "close:after",
    ]
