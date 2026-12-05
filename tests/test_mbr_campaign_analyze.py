import json

import pytest

from benchmarks.harness import mbr_campaign_analyze as analysis
from benchmarks.harness import mbr_measure as measure

SHAS = {64: "a" * 64, 512: "b" * 64}
IDENTITY = "campaign"


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def evidence(item):
    run = item["run"]
    row = {
        **item,
        "status": "ok",
        "outcome": "ok",
        "mode": "normal",
        "step_seconds": {"ordered": 22, "fused": 20, "fused-prefetch": 17}[item["arm"]],
        "dataset_sha256": SHAS[item["seq"]],
        "campaign_id": IDENTITY,
        "levers": measure.arm_runtime(item["arm"]),
        "environment": {
            "versions": dict.fromkeys(measure.TRACKED_VERSIONS, "1.0"),
            "git_sha": "f" * 40,
            "gpu": "test device",
            "alloc_conf": measure.EXPECTED_ALLOC_CONF,
        },
        "peak_allocated": 1,
        "peak_reserved": 2,
        "peak_nvml": 3,
        "peak_ram": 4,
    }
    record = {
        "arm": item["arm"],
        "run": run,
        "round": (run + 1) // 2,
        "outcome": "ok",
        "required": list(measure.ARM_CHECKS),
        "campaign_id": IDENTITY,
        "checks": {name: {"outcome": "ok"} for name in measure.ARM_CHECKS},
        "gpu_clock": {"outcome": "ok", "sm_clock_mhz": {"max": 1900}},
    }
    return row, record


@pytest.fixture
def speed(tmp_path):
    rows, records = map(list, zip(*map(evidence, measure.speed_plan())))
    write(tmp_path / "rows.jsonl", rows)
    write(tmp_path / "arm_records.jsonl", records)
    return tmp_path, rows, records


def test_speed_reports_each_window_and_paired_metrics(speed):
    folder, _, _ = speed
    report = analysis.speed_report(folder, IDENTITY, dataset_shas=SHAS)
    assert report["errors"] == []
    assert list(report["windows"]) == ["(8,64)", "(8,512)"]
    for window in report["windows"].values():
        assert window["verdict"] == "available"
        assert window["accepted_blocks"] == 5
        assert window["deltas"]["fused-prefetch_vs_ordered"]["ratio_of_arm_means"] == 22 / 17


@pytest.mark.parametrize(
    "defect, reason",
    [
        ("dataset", "dataset_sha256:1"),
        ("missing_row", "block_count"),
        ("record", "record_campaign:1"),
        ("clock", "gpu_clock_max:1"),
        ("peak", "peak_allocated:1"),
        ("identity", "row_run_id:1"),
        ("levers", "levers:1"),
    ],
)
def test_invalid_speed_block_withholds_verdict(speed, defect, reason):
    folder, rows, records = speed
    if defect == "dataset":
        rows[0]["dataset_sha256"] = SHAS[512]
    elif defect == "missing_row":
        rows.pop(0)
    elif defect == "record":
        records[0]["campaign_id"] = "other"
    elif defect == "clock":
        records[0]["gpu_clock"]["sm_clock_mhz"]["max"] = 1
    elif defect == "peak":
        rows[0]["peak_allocated"] = True
    elif defect == "identity":
        rows[0]["run"] = True
    else:
        rows[0]["levers"] = {}
    write(folder / "rows.jsonl", rows)
    write(folder / "arm_records.jsonl", records)
    result = analysis.speed_report(folder, IDENTITY, dataset_shas=SHAS)["windows"]["(8,64)"]
    assert result["verdict"] is None
    assert any(entry.startswith(reason) for entry in result["invalid_blocks"][0]["reasons"])


def test_single_custom_window_is_certified_from_its_own_plan(tmp_path):
    windows = ((64, 64),)
    rows, records = map(list, zip(*map(evidence, measure.speed_plan(windows=windows))))
    write(tmp_path / "rows.jsonl", rows)
    write(tmp_path / "arm_records.jsonl", records)
    report = analysis.speed_report(tmp_path, IDENTITY, dataset_shas=SHAS, windows=windows)
    assert report["errors"] == []
    assert report["windows"]["(64,64)"]["verdict"] == "available"


def test_bits_require_the_full_manifest_and_the_owning_row_digest(tmp_path):
    import torch

    shapes = {"left": [2], "right": [1]}
    grads = {"left": torch.tensor([1.0, 2.0]), "right": torch.tensor([3.0])}
    left, right = tmp_path / "left.pt", tmp_path / "right.pt"
    for file in (left, right):
        measure.save_bit_tensors(file, losses=[1.0, 2.0], grads=grads)
    row = {"loss": 3.0, "grad_sha256": measure.grad_digest({"left": [1, 2], "right": [3]})}
    result = analysis.compare_tensors(left, right, k=2, left_row=row, right_row=row, shapes=shapes)
    assert result["verdict"] == "equal"
    wrong_row = {**row, "grad_sha256": "0" * 64}
    result = analysis.compare_tensors(
        left,
        right,
        k=2,
        left_row=row,
        right_row=wrong_row,
        shapes=shapes,
    )
    assert result["verdict"] is None
    assert "right:row_gradient_digest_mismatch" in result["reasons"]
    measure.save_bit_tensors(right, losses=[1.0, 2.0], grads={"left": grads["left"]})
    result = analysis.compare_tensors(left, right, k=2, left_row=row, right_row=row, shapes=shapes)
    assert result["verdict"] is None
    assert "right:invalid_gradient_coverage" in result["reasons"]


def test_bit_cell_refuses_missing_tensor_even_with_complete_rows(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(measure, "MOONLIGHT_GRAD_SHAPES", {"weight": [2]})
    folder = tmp_path / "bits" / "decoupled" / "tensors"
    folder.mkdir(parents=True)
    rows, records = [], []
    for item in measure.bits_plan("decoupled"):
        name = measure.tensor_file_name(item["arm"], item["k"], item["seq"])
        measure.save_bit_tensors(
            folder / name, losses=[1.0, 2.0], grads={"weight": torch.tensor([1.0, 2.0])}
        )
        row, record = evidence({**item, "arm": "ordered"})
        rows.append(
            {
                **row,
                **item,
                "tensor_file": name,
                "mode": "deterministic",
                "loss": 3.0,
                "grad_sha256": measure.grad_digest({"weight": [1.0, 2.0]}),
                "levers": measure.arm_runtime(item["arm"]),
            }
        )
        records.append({**record, "arm": item["arm"]})
    write(folder.parent / "rows.jsonl", rows)
    write(folder.parent / "arm_records.jsonl", records)
    options = {"dataset_shas": SHAS, "cases": ("decoupled",)}
    valid = analysis.bits_report(tmp_path, IDENTITY, **options)
    assert valid["cells"][0]["verdict"] == "equal"
    (folder / rows[1]["tensor_file"]).unlink()
    invalid = analysis.bits_report(tmp_path, IDENTITY, **options)
    assert invalid["cells"][0]["verdict"] is None
    assert "right:missing_tensor_file" in invalid["cells"][0]["reasons"]
