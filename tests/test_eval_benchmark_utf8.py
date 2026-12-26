"""Issue #3681 -- `soup eval benchmark` under an ASCII locale.

`eval benchmark` read `adapter_config.json` with the process default text
encoding instead of UTF-8. Under an ASCII locale a valid UTF-8 record raised
`UnicodeDecodeError` before the adapter was detected. The fix decodes as
UTF-8 regardless of locale (accepting a UTF-8 BOM), and reports unreadable,
non-UTF-8, malformed, or non-object configs cleanly before launching
`lm-eval`.

The first test runs the real CLI in a subprocess with the issue's locale
overrides, because the default text encoding is a process-startup setting
and cannot be faked in-process. The other tests pin the error branches and
the BOM case in-process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app

pytestmark = pytest.mark.unit

runner = CliRunner()

RECORD = {
    "peft_type": "LORA",
    "base_model_name_or_path": "models/München-7B",
    "r": 16,
    "lora_alpha": 32,
}


def _adapter(tmp_path: Path, payload: bytes) -> Path:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_bytes(payload)
    return adapter


def _invoke(adapter: Path):
    return runner.invoke(
        app,
        ["eval", "benchmark", "--model", str(adapter), "--benchmarks", "mmlu"],
    )


def test_valid_utf8_config_reads_under_ascii_locale(tmp_path):
    """A valid UTF-8 record is detected under an ASCII locale (#3681)."""
    _adapter(tmp_path, json.dumps(RECORD, ensure_ascii=False).encode("utf-8"))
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
            "eval",
            "benchmark",
            "--model",
            "adapter",
            "--benchmarks",
            "mmlu",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    combined = result.stdout + result.stderr
    # lm-eval is not installed in the test env, so the run stops after
    # adapter detection -- but it must get that far, decoding the record.
    assert result.returncode == 1, combined
    assert "LoRA adapter detected. Base model: models/München-7B" in combined
    assert "lm-eval not installed" in combined
    assert "UnicodeDecodeError" not in combined


def test_non_utf8_config_is_a_clean_decode_error(tmp_path):
    """Bytes that are not UTF-8 are a decode failure, not bad JSON (#3681)."""
    adapter = _adapter(tmp_path, b'{"base_model_name_or_path": "M\xfcnchen"}')
    result = _invoke(adapter)
    assert result.exit_code == 1, result.output
    assert "not valid UTF-8" in result.output
    assert "not valid JSON" not in result.output
    assert "UnicodeDecodeError" not in result.output


def test_malformed_json_still_reports_json_syntax(tmp_path):
    """A UTF-8 file with bad syntax is still reported as bad JSON (#3681)."""
    adapter = _adapter(tmp_path, b'{"peft_type": "LORA",')
    result = _invoke(adapter)
    assert result.exit_code == 1, result.output
    assert "not valid JSON" in result.output


def test_non_object_config_is_a_clean_error(tmp_path):
    """A JSON array is a clean error, not a raw AttributeError (#3681)."""
    adapter = _adapter(tmp_path, b'["LORA"]')
    result = _invoke(adapter)
    assert result.exit_code == 1, result.output
    assert "must contain a JSON object" in result.output
    assert "AttributeError" not in result.output


def test_non_string_base_model_is_a_clean_error(tmp_path):
    """A non-string base model is a clean error, not a raw TypeError (#3681)."""
    adapter = _adapter(tmp_path, b'{"base_model_name_or_path": 7}')
    result = _invoke(adapter)
    assert result.exit_code == 1, result.output
    assert "base_model_name_or_path must be a string" in result.output
    assert "TypeError" not in result.output


def test_bom_config_reads_cleanly(tmp_path):
    """A UTF-8 BOM is accepted and the adapter is detected (#3681)."""
    adapter = _adapter(
        tmp_path,
        b"\xef\xbb\xbf" + json.dumps(RECORD, ensure_ascii=False).encode("utf-8"),
    )
    result = _invoke(adapter)
    assert result.exit_code == 1, result.output
    assert "LoRA adapter detected. Base model: models/München-7B" in result.output
    assert "lm-eval not installed" in result.output
