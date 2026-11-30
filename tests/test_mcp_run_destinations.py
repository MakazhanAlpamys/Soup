"""Training plans disclose data, output and judge destinations to MCP clients."""

import json

import pytest

from soup_cli.mcp_server.execution import ExecutionManager
from soup_cli.mcp_server.registry import build_registry


@pytest.mark.parametrize("allow_execute", [False, True], ids=["plan-only", "execute-enabled"])
@pytest.mark.parametrize("with_judge", [False, True], ids=["no-judge", "eval-gate-judge"])
def test_train_start_destinations(tmp_path, monkeypatch, allow_execute, with_judge):
    tmp_path = tmp_path / "user"
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    config = (
        "base: Qwen/Qwen2.5-0.5B\n"
        "task: sft\n"
        "data:\n"
        "  train: [first.jsonl, second.jsonl]\n"
        "  interleave: concat\n"
        "output: ./trained-model\n"
    )
    if with_judge:
        (tmp_path / "gate.yaml").write_text(
            "suite: safety\n"
            "tasks:\n"
            "  - name: judge\n"
            "    type: judge\n"
            "    prompts: prompts.jsonl\n"
            "    judge_model: 'https://judgelogin:secret@judge.example.com/private-model?key=token#fragment'\n"
            "    threshold: 0.5\n",
            encoding="utf-8",
        )
        config += "training:\n  eval_gate:\n    enabled: true\n    suite: gate.yaml\n"
    (tmp_path / "soup.yaml").write_text(config, encoding="utf-8")
    manager = ExecutionManager() if allow_execute else None
    specs = build_registry(allow_mutating=True, allow_execute=allow_execute, execution=manager)
    handler = next(spec.handler for spec in specs if spec.name == "train_start")

    result = handler({"config": "soup.yaml"})

    assert result["config_valid"] is True
    assert result["task"] == "sft"
    assert result["base"] == "Qwen/Qwen2.5-0.5B"
    assert "soup train --config" in result["would_run"]
    assert bool(result.get("confirmation_token")) is allow_execute
    assert result["data"] == ["first.jsonl", "second.jsonl"]
    assert result["output"] == "./trained-model"
    if with_judge:
        assert result["judge_hosts"] == ["judge.example.com"]
        serialized = json.dumps(result)
        for secret in ("judgelogin", "secret", "private-model", "key=token", "fragment"):
            assert secret not in serialized
    else:
        assert "judge_hosts" not in result


@pytest.mark.parametrize("allow_execute", [False, True], ids=["plan-only", "execute-enabled"])
def test_train_start_redacts_online_dpo_judge(tmp_path, monkeypatch, allow_execute):
    tmp_path = tmp_path / "user"
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "soup.yaml").write_text(
        "base: Qwen/Qwen2.5-0.5B\n"
        "task: online_dpo\n"
        "data:\n  train: prompts.jsonl\n"
        "output: ./trained-model\n"
        "training:\n"
        "  online_dpo_judge: 'https://judgelogin:secret@judge.example.com:8443/private-model?key=token#fragment'\n",
        encoding="utf-8",
    )
    manager = ExecutionManager() if allow_execute else None
    specs = build_registry(allow_mutating=True, allow_execute=allow_execute, execution=manager)
    handler = next(spec.handler for spec in specs if spec.name == "train_start")

    result = handler({"config": "soup.yaml"})

    assert result["data"] == ["prompts.jsonl"]
    assert result["output"] == "./trained-model"
    assert result["judge_hosts"] == ["judge.example.com:8443"]
    serialized = json.dumps(result)
    for secret in ("judgelogin", "secret", "private-model", "key=token", "fragment"):
        assert secret not in serialized
