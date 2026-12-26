import argparse
import json
import struct

import pytest

from benchmarks.harness import mbr_measure as measure


@pytest.mark.parametrize(
    "arm, field",
    [
        ("baseline", "l2l"),
        ("ordered", "l2l_route_preserving_mbr"),
        ("decoupled", "l2l_route_preserving_mbr"),
        ("decoupled-segmented", "stream_expert_gemm"),
        ("fused", "stream_expert_gemm"),
        ("fused-prefetch", "stream_expert_gemm"),
    ],
)
def test_missing_schema_field_refuses_arm(arm, field):
    fields = dict.fromkeys(measure.L2L_FIELDS + measure.MBR_FIELDS)
    fields.pop(field, None)
    assert measure.schema_problem(arm, fields) == (
        f"{arm} requires training.{field}, which is absent from this Soup checkout."
    )


def test_segmented_config_does_not_satisfy_fused_arm():
    from pydantic import BaseModel
    from typing_extensions import Literal

    class Config(BaseModel):
        stream_expert_gemm: Literal["native", "segmented"] = "native"

    fields = dict.fromkeys(measure.L2L_FIELDS + measure.MBR_FIELDS)
    fields.update(Config.model_fields)
    assert measure.schema_problem("fused", fields) == (
        "fused requires training.stream_expert_gemm='lt-fused' in this Soup checkout."
    )
    assert measure.schema_problem("decoupled-segmented", fields) == (
        "decoupled-segmented is unavailable: bounded decoupled MBR requires native expert GEMM."
    )


def test_decoupled_requires_the_step_api_even_with_mbr_fields():
    def run(*, route_preserving_mbr=False, mbr_group_size=None):
        pass

    assert measure.runtime_problem("decoupled", run, None) == (
        "decoupled requires L2LStep.run(mbr_decoupled_subwindow=...) "
        "from bounded decoupled MBR backward (#3461)."
    )


def test_speed_plan_windows_keep_palindrome_and_global_run_ids():
    windows = ((64, 64), (8, 512))
    plan = measure.speed_plan(blocks=2, windows=windows)
    assert [item["arm"] for item in plan[:6]] == [
        "ordered",
        "fused",
        "fused-prefetch",
        "fused-prefetch",
        "fused",
        "ordered",
    ]
    assert [item["run"] for item in plan] == list(range(1, 25))
    assert (plan[6]["k"], plan[6]["seq"]) == windows[1]
    with pytest.raises(argparse.ArgumentTypeError, match="unique windows"):
        measure.parse_windows("8x64,8x64")


def _trajectory_row(item, loss=1.0):
    return {
        **item,
        "status": "ok",
        "outcome": "ok",
        "campaign_id": "campaign",
        "dataset_sha256": "a" * 64,
        "loss": loss,
        "loss_hex": struct.pack("<d", loss).hex(),
        "weight_sha256": "b" * 64,
    }


def test_trajectory_checks_every_step_and_reports_the_first_difference():
    plan = measure.trajectory_plan(steps=3, k=2, seq=64)
    rows = [_trajectory_row(item) for item in plan]
    assert measure.trajectory_verdict(rows, plan)["verdict"] == "equal"
    rows[4] = _trajectory_row(plan[4], 2.0)
    result = measure.trajectory_verdict(rows, plan)
    assert result["first_difference"] == 1
    assert result["steps"] == {0: "equal", 1: "differs", 2: "equal"}
    assert measure.trajectory_verdict(rows + rows[:1], plan)["reason"] == (
        "rows do not match the trajectory plan"
    )


def test_nonzero_child_exit_refuses_even_with_a_valid_row():
    item = measure.speed_plan(blocks=1)[0]
    row = {
        **item,
        "campaign_id": "campaign",
        "status": "ok",
        "mode": "normal",
        "dataset_sha256": "a" * 64,
    }
    _, error = measure.check_child(item, 2, json.dumps(row), "failed", "campaign", "a" * 64)
    assert error == "child exited 2: failed"


def test_successful_child_must_report_the_planned_dataset():
    item = measure.speed_plan(blocks=1)[0]
    row = {
        **item,
        "campaign_id": "campaign",
        "status": "ok",
        "mode": "normal",
        "attention": "default",
        "dataset_sha256": "b" * 64,
        "levers": measure.arm_runtime(item["arm"]),
    }
    _, error = measure.check_child(item, 0, json.dumps(row), "", "campaign", "a" * 64)
    assert error == "child row has a different dataset_sha256"


def test_token_digest_covers_order_padding_and_sequence_length():
    class Tokenizer:
        eos_token_id = 9

        def __call__(self, text, *, add_special_tokens):
            assert add_special_tokens
            return {"input_ids": [ord(character) for character in text]}

    rows = [{"text": " a ", "code": " b "}, {"text": "c", "code": "d"}]
    ids, digest = measure.mbpp_records(rows, Tokenizer(), seq=4)
    assert ids == [[97, 10, 98, 9], [99, 10, 100, 9]]
    assert measure.mbpp_records(rows, Tokenizer(), seq=4)[1] == digest
    assert measure.mbpp_records(list(reversed(rows)), Tokenizer(), seq=4)[1] != digest
    assert measure.mbpp_records(rows, Tokenizer(), seq=3)[1] != digest


def test_optimizer_record_uses_updated_weights():
    import torch

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    parameter.grad = torch.tensor([1.0])
    row = measure.trajectory_step(optimizer, 0, [2.0], {"weight": parameter})
    assert row["weight_sha256"] == measure.grad_digest({"weight": parameter.tolist()})
    assert row["weight_sha256"] != measure.grad_digest({"weight": [1.0]})
