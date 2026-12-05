"""Issue #3675 -- `soup adapters audit` under an ASCII locale.

`adapters audit` read `adapter_config.json` with the process default text
encoding instead of UTF-8. Under an ASCII locale a valid UTF-8 record raised
`UnicodeDecodeError`, which the `except ValueError` branch reported as
"not valid JSON" and exited 1. The sibling `trainer_state.json` read in the
same command already passed `encoding="utf-8"`.

The first test runs the real CLI in a subprocess with the issue's locale
overrides, because the default text encoding is a process-startup setting
and cannot be faked in-process. The other two pin the error branches: a
file that is not UTF-8 at all is a decode failure, and a UTF-8 file with bad
syntax is still a JSON failure.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

import soup_cli.commands.adapters as adapters_module
from soup_cli.commands.adapters import app

pytestmark = pytest.mark.unit


def _fixtures(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    record = {
        "peft_type": "LORA",
        "base_model_name_or_path": "models/München-7B",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
    }
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(record, ensure_ascii=False), encoding="utf-8"
    )
    (tmp_path / "soup.yaml").write_text(
        "base: models/München-7B\n"
        "task: sft\n"
        "data:\n"
        "  train: data.jsonl\n"
        "training:\n"
        "  lora:\n"
        "    r: 16\n"
        "    alpha: 32\n"
        "    dropout: 0.05\n"
        "    target_modules: [q_proj, v_proj]\n",
        encoding="utf-8",
    )


def test_valid_utf8_record_reads_under_ascii_locale(tmp_path, monkeypatch):
    """A valid UTF-8 record audits clean under an ASCII locale (#3675)."""
    _fixtures(tmp_path)
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    env["PYTHONCOERCECLOCALE"] = "0"
    env["PYTHONUTF8"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    # The child runs with cwd=tmp_path, so a relative "src" entry in
    # PYTHONPATH would point at tmp_path/src. Give it the absolute path.
    src = str(Path(__file__).resolve().parents[1] / "src")
    entries = [src]
    if env.get("PYTHONPATH"):
        entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(entries)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "soup_cli",
            "adapters",
            "audit",
            "adapter",
            "--config",
            "soup.yaml",
            "--json",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    payload = json.loads(result.stdout)
    assert payload["record_kind"] == "peft"
    assert payload["diverged_count"] == 0
    assert payload["checked_count"] == 2
    rows = {row["setting"]: row for row in payload["rows"]}
    assert rows["lora.r"]["status"] == "ok"
    assert rows["lora.alpha"]["status"] == "ok"


def _invoke_audit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(adapters_module, "console", Console(width=200, force_terminal=False))
    return CliRunner(env={"COLUMNS": "200"}).invoke(
        app, ["audit", "adapter", "--config", "soup.yaml"]
    )


def test_invalid_utf8_record_is_a_clean_decode_error(tmp_path, monkeypatch):
    """Bytes that are not UTF-8 are a decode failure, not bad JSON (#3675)."""
    _fixtures(tmp_path)
    (tmp_path / "adapter" / "adapter_config.json").write_bytes(
        b'{"base_model_name_or_path": "M\xfcnchen"}'
    )
    result = _invoke_audit(tmp_path, monkeypatch)
    assert result.exit_code == 1, result.output
    assert "not valid UTF-8" in result.output
    assert "not valid JSON" not in result.output


def test_invalid_json_still_reports_json_syntax(tmp_path, monkeypatch):
    """A UTF-8 file with bad syntax is still reported as bad JSON (#3675)."""
    _fixtures(tmp_path)
    (tmp_path / "adapter" / "adapter_config.json").write_text(
        '{"peft_type": "LORA",', encoding="utf-8"
    )
    result = _invoke_audit(tmp_path, monkeypatch)
    assert result.exit_code == 1, result.output
    assert "not valid JSON" in result.output
