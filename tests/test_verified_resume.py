"""Real-CLI regression for verified Transformers SFT resume (#3705, first slice).

Adapted from the reporter's standalone CPU probe: a random-initialized tiny
Llama and WordLevel tokenizer, four short Alpaca rows, one epoch, batch size
and gradient accumulation 1, LoRA dropout 0. The initial run stops after
update 2; the resume arms then show what verified resume does with the same
checkpoint.

Marked smoke: it runs real training (slow), so it is skipped by default and
runs with ``pytest -m smoke`` -- on a CPU box, not in the torch-less VM.
"""

from __future__ import annotations

import json
import os
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.smoke

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("trl")
pytest.importorskip("datasets")
pytest.importorskip("tokenizers")


def _run_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    import torch
    import yaml
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        PreTrainedTokenizerFast,
        TrainerCallback,
    )
    from typer.testing import CliRunner

    from soup_cli.cli import app
    from soup_cli.trainer.sft import SFTTrainerWrapper

    torch.set_num_threads(1)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOUP_DB_PATH", str(tmp_path / "runs.db"))
    base = tmp_path / "base"
    words = [
        "<pad>", "<s>", "</s>", "<unk>", "question", "answer", "changed", "zero",
        "one", "two", "three",
    ]
    raw = Tokenizer(
        models.WordLevel(
            vocab={word: i for i, word in enumerate(words)}, unk_token="<unk>"
        )
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", bos_token="<s>", eos_token="</s>"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['content'] + ' ' }}{% endfor %}{{ eos_token }}"
    )
    tokenizer.save_pretrained(base)
    torch.manual_seed(7)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(words), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )
    ).save_pretrained(base)

    def write_config(*, verified: bool, train_file: str = "train.jsonl") -> None:
        config = {
            "base": "./base", "backend": "transformers", "task": "sft", "output": "out",
            "data": {"train": train_file, "format": "alpaca", "val_split": 0,
                     "max_length": 64, "train_on_responses_only": False},
            "training": {"epochs": 1, "batch_size": 1, "gradient_accumulation_steps": 1,
                         "quantization": "none", "lr": 0.01, "seed": 19, "data_seed": 19,
                         "save_steps": 1, "logging_steps": 1,
                         "lora": {"r": 2, "alpha": 4, "dropout": 0},
                         "verified_resume": verified},
        }
        (tmp_path / "soup.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    original_rows = [
        {"instruction": "question " + word, "output": "answer " + word}
        for word in ["zero", "one", "two", "three"]
    ]
    observations: list[dict] = []
    mode = "initial"
    setup = SFTTrainerWrapper.setup

    class Observe(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            observations[-1]["steps"].append(state.global_step)
            if mode == "initial" and state.global_step == 2:
                control.should_training_stop = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None and "loss" in logs:
                observations[-1]["losses"].append(logs["loss"])

    def real_setup(self, dataset):
        setup(self, dataset)
        self.trainer.add_callback(Observe())
        compute = self.trainer.compute_loss

        def record(model, inputs, *args, **kwargs):
            observations[-1]["batches"].append(
                {
                    "input_ids": inputs["input_ids"].detach().cpu().tolist(),
                    "labels": inputs["labels"].detach().cpu().tolist(),
                }
            )
            return compute(model, inputs, *args, **kwargs)

        self.trainer.compute_loss = record

    def write_rows(rows, filename="train.jsonl"):
        (tmp_path / filename).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    # Snapshotted after the initial arm: the missing-identity arm below
    # deliberately deletes the manifest from checkpoint-2, so the final
    # directory listing cannot prove the initial run wrote it.
    checkpoint_members: list[str] = []
    output_members: list[str] = []
    with (
        patch("soup_cli.commands.train.detect_device", lambda **kw: ("cpu", "CPU")),
        patch("soup_cli.commands.train.get_gpu_info", lambda **kw: {"memory_total": "0 GB"}),
        patch.object(SFTTrainerWrapper, "setup", real_setup),
    ):
        arms = [
            # (mode, verified, rows, train_file, resume)
            # The uninterrupted control runs first: its steps 3-4 are what a
            # resumed run must reproduce, batch for batch and loss for loss.
            ("uninterrupted", False, original_rows, "train.jsonl", None),
            ("initial", True, original_rows, "train.jsonl", None),
            ("same-data", True, original_rows, "train.jsonl", "out/checkpoint-2"),
            ("changed-data", True, None, "train.jsonl", "out/checkpoint-2"),
            ("reordered-data", True, None, "train.jsonl", "out/checkpoint-2"),
            ("moved-path", True, original_rows, "train2.jsonl", "out/checkpoint-2"),
            ("legacy-changed-data", False, None, "train.jsonl", "out/checkpoint-2"),
            ("missing-identity", True, original_rows, "train.jsonl", "out/checkpoint-2"),
        ]
        for mode, verified, rows, train_file, resume in arms:
            if rows is None and mode == "changed-data":
                rows = [
                    {**row, "output": "changed " + row["output"]}
                    for row in original_rows
                ]
            elif rows is None and mode == "reordered-data":
                rows = list(reversed(original_rows))
            elif rows is None:  # legacy-changed-data
                rows = [
                    {**row, "output": "changed " + row["output"]}
                    for row in original_rows
                ]
            if mode == "missing-identity":
                # The checkpoint's identity is gone: verified resume must
                # refuse it as unverified, not treat it as a match.
                (tmp_path / "out" / "checkpoint-2" / "effective_data_identity.json").unlink()
            write_rows(rows, train_file)
            write_config(verified=verified, train_file=train_file)
            observations.append({"case": mode, "steps": [], "batches": [], "losses": []})
            args = ["train", "--config", "soup.yaml", "--yes"]
            if resume is not None:
                args += ["--resume", resume]
            result = CliRunner().invoke(app, args)
            # A refusal raises ValueError out of the wrapper, so its text
            # lives on the exception (and in the crash bundle), not stdout.
            observations[-1].update(
                exit_code=result.exit_code,
                output=result.output,
                exception=str(result.exception) if result.exception else "",
            )
            if result.exception is not None and result.exit_code == 0:
                raise AssertionError(f"{mode}: exit 0 with exception {result.exception!r}")
            if mode == "initial":
                checkpoint_members = sorted(
                    p.name for p in (tmp_path / "out" / "checkpoint-2").iterdir()
                )
                output_members = sorted(p.name for p in (tmp_path / "out").iterdir())

    return {
        "versions": {
            name: version(name)
            for name in ("torch", "transformers", "peft", "trl", "accelerate")
        },
        "runs": observations,
        "checkpoint_members": checkpoint_members,
        "output_members": output_members,
    }


def test_verified_resume_cli_probe(tmp_path, monkeypatch):
    probe = _run_probe(tmp_path, monkeypatch)
    runs = {run["case"]: run for run in probe["runs"]}

    # The initial run wrote the identity beside the checkpoint and the final save.
    assert "effective_data_identity.json" in probe["checkpoint_members"]
    assert "effective_data_identity.json" in probe["output_members"]

    # Same data resumes and finishes updates 3-4, with the green confirmation.
    same = runs["same-data"]
    assert same["exit_code"] == 0, same["output"]
    assert same["steps"] == [3, 4]
    assert "Verified resume:" in same["output"]

    # Uninterrupted and resumed runs agree on the rows, the masks and the
    # losses for updates 3-4: the identity check disturbed neither the
    # sampler nor the dropout RNG, and the resume is an exact continuation.
    uninterrupted = runs["uninterrupted"]
    assert uninterrupted["exit_code"] == 0, uninterrupted["output"]
    assert uninterrupted["steps"] == [1, 2, 3, 4]
    assert same["batches"] == uninterrupted["batches"][2:]
    assert same["losses"] == pytest.approx(
        uninterrupted["losses"][2:], rel=1e-6, abs=1e-9
    )

    # Changed content with the same count/path is refused before update 3,
    # and the refusal names the changed component.
    changed = runs["changed-data"]
    assert changed["exit_code"] != 0
    assert changed["steps"] == []
    assert "train_rows" in changed["exception"]

    # Reordered rows are refused the same way: order is part of the identity.
    reordered = runs["reordered-data"]
    assert reordered["exit_code"] != 0
    assert reordered["steps"] == []
    assert "train_rows" in reordered["exception"]

    # Identical content at another path is the same data: it resumes.
    moved = runs["moved-path"]
    assert moved["exit_code"] == 0, moved["output"]
    assert moved["steps"] == [3, 4]

    # With verified resume off, changed data still resumes exactly as before:
    # the flag adds a check, it does not silently break intentional changes.
    legacy = runs["legacy-changed-data"]
    assert legacy["exit_code"] == 0, legacy["output"]
    assert legacy["steps"] == [3, 4]

    # A checkpoint with no identity is unverified, not a match.
    missing = runs["missing-identity"]
    assert missing["exit_code"] != 0
    assert missing["steps"] == []
    assert "unverified, not a match" in missing["exception"]
