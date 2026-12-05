import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.ansi import AnsiDecoder

from benchmarks.harness import mbr_campaign as campaign
from benchmarks.harness import mbr_campaign_analyze as analysis
from benchmarks.harness import mbr_measure as measure


def _plain(text: str) -> str:
    """Drop Rich styling (ANSI escapes) and collapse whitespace before matching output."""
    return " ".join(" ".join(line.plain for line in AnsiDecoder().decode(text)).split())


def test_main_refuses_missing_mbr_before_touching_inputs_or_output(tmp_path, capsys, monkeypatch):
    from soup_cli.config import schema

    monkeypatch.setattr(schema, "TrainingConfig", SimpleNamespace(model_fields={}))
    out = tmp_path / "untouched"
    assert (
        campaign.main(
            [
                "speed",
                "--source",
                "missing",
                "--cache",
                "missing",
                "--dataset",
                "missing",
                "--dataset-shas",
                "missing",
                "--out",
                str(out),
                "--gate",
                "missing",
            ]
        )
        == 2
    )
    output = _plain(capsys.readouterr().err)
    assert "ordered requires training.l2l, which is absent from this Soup checkout." in output
    assert not out.exists()


def test_gate_refusal_starts_no_child(monkeypatch, tmp_path, capsys):
    def refused(command, **options):
        assert command == ["health-check"]
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(campaign, "run_process", refused)
    args = SimpleNamespace(gate=["health-check"], timeout=2)
    assert campaign.sweep(args, measure.speed_plan(blocks=1), tmp_path) is False
    output = _plain(capsys.readouterr().err)
    assert "Health gate refused run 1 (exit 1)." in output
    assert not (tmp_path / "rows.jsonl").exists()


def test_replacement_reserves_a_new_whole_block_before_sweep(tmp_path, monkeypatch):
    window = (8, 64)
    args = SimpleNamespace(
        identity="campaign", dataset_shas={64: "a" * 64}, windows=(window,), max_rounds=3
    )
    empty = analysis.SpeedEvidence({}, {}, {}, [], 5, [], [])
    monkeypatch.setattr(analysis, "read_speed", lambda *a, **k: empty)
    monkeypatch.setattr(analysis, "speed_progress", lambda *a, **k: {"pending": [(window, 0)]})

    def check_sweep(args, plan, folder):
        journal = folder / analysis.ATTEMPTS_FILE
        assert json.loads(journal.read_text()) == {"k": 8, "seq": 64, "slot": 0, "block": 5}
        assert plan == analysis.block_plan(window, 5, (window,))
        assert len(plan) == 6
        return False

    monkeypatch.setattr(campaign, "sweep", check_sweep)
    assert campaign.replace_void(args, tmp_path) is False


def test_resume_refuses_torn_evidence_before_reservation_or_launch(tmp_path, monkeypatch):
    rows = tmp_path / "rows.jsonl"
    rows.write_bytes(b'{"campaign_id":')
    args = SimpleNamespace(
        identity="campaign", dataset_shas={64: "a" * 64}, windows=((8, 64),), max_rounds=3
    )
    monkeypatch.setattr(campaign, "sweep", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    assert campaign.replace_void(args, tmp_path) is False
    assert rows.read_bytes() == b'{"campaign_id":'
    assert not (tmp_path / analysis.ATTEMPTS_FILE).exists()


def test_sweep_records_child_provenance_and_host_observations(tmp_path, monkeypatch):
    item = measure.speed_plan(blocks=1)[0]
    child = {
        **item,
        "mode": "normal",
        "attention": "default",
        "campaign_id": "campaign",
        "host_read_bytes": 12,
        "status": "ok",
        "dataset_sha256": "a" * 64,
        "levers": measure.arm_runtime("ordered"),
    }
    args = SimpleNamespace(
        gate=["gate"],
        device="cuda",
        cache=tmp_path,
        timeout=10,
        identity="campaign",
        dataset_shas={64: "a" * 64},
    )
    commands = []

    def process(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps(child), stderr="")

    class Watch:
        def __init__(self, cache, *, cuda):
            assert cache == tmp_path and cuda

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def report(self, own_reads):
            assert own_reads == 12
            return {"outcome": "ok", "peak_nvml": 3}

    monkeypatch.setattr(campaign, "run_process", process)
    monkeypatch.setattr(campaign, "ArmWatch", Watch)
    monkeypatch.setattr(campaign, "ac_online", lambda: True)
    monkeypatch.setattr(campaign, "_child_command", lambda *a: ["child"])
    assert campaign.sweep(args, [item], tmp_path)
    assert commands == [["gate"], ["child"]]
    assert measure.read_jsonl(tmp_path / "rows.jsonl") == [
        {**child, "outcome": "ok", "peak_nvml": 3}
    ]
    records = measure.read_jsonl(tmp_path / "arm_records.jsonl")
    assert [(record["run"], record["campaign_id"]) for record in records] == [(1, "campaign")]


def test_resuming_with_changed_inputs_refuses_before_sweep(tmp_path, monkeypatch):
    folder = tmp_path / "speed"
    folder.mkdir()
    marker = folder / campaign.SPEED_MARKER
    marker.write_text(json.dumps({"campaign_id": "different", "windows": [[8, 64]]}))
    args = SimpleNamespace(out=tmp_path, identity="campaign", windows=((8, 64),), resume=True)
    monkeypatch.setattr(campaign, "sweep", lambda *a, **k: pytest.fail("unexpected sweep"))
    with pytest.raises(ValueError, match="Refusing to resume: campaign identity or speed windows"):
        campaign._run_speed(args)


@pytest.mark.skipif(sys.platform != "linux", reason="campaign locking requires Linux")
def test_campaign_lock_refuses_a_concurrent_owner(tmp_path):
    with campaign.campaign_lock(tmp_path):
        with pytest.raises(ValueError, match="Another campaign holds"):
            with campaign.campaign_lock(tmp_path):
                pytest.fail("unexpected concurrent owner")


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("bash"), reason="needs Linux Bash")
@pytest.mark.parametrize("mode", ["bits", "speed"])
def test_launcher_forwards_arguments_and_keeps_failure(tmp_path, mode):
    shim = tmp_path / "python shim"
    shim.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\nexit 7\n")
    shim.chmod(0o700)
    launcher = Path(campaign.__file__).with_name(f"run_mbr_{mode}.sh")
    result = subprocess.run(
        ["bash", str(launcher), "--out", "output with spaces"],
        env={**os.environ, "PYTHON": str(shim)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 7
    assert result.stdout.splitlines() == [
        "-m",
        "benchmarks.harness.mbr_campaign",
        mode,
        "--out",
        "output with spaces",
    ]
