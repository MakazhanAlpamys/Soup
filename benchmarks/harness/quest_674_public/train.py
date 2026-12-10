"""Run one arm of the #674 comparison with an audited final CPU export."""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from freeze import json_bytes, sha256_file
from transformers import Trainer

from soup_cli.cli import run
from soup_cli.utils.quest import calibration_rows_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("fp", "quest"))
    parser.add_argument("phase", choices=("smoke", "full"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The protocol requires one visible BF16-capable CUDA device")
    manifest = json.loads((args.inputs / "manifest.json").read_bytes())
    train_file = "smoke.jsonl" if args.phase == "smoke" else "train.jsonl"
    for name in (train_file, "train-tokens.jsonl"):
        if sha256_file(args.inputs / name) != manifest["generated_files"][name]:
            raise ValueError(f"{name} does not match the frozen manifest")
    train_rows = [
        json.loads(line) for line in (args.inputs / "train-tokens.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    if args.phase == "smoke":
        chosen = set(manifest["smoke_source_indices"])
        train_rows = [row for row in train_rows if row["source_index"] in chosen]
    accum = 4 if args.phase == "smoke" else 1
    expected_steps = len(train_rows) // accum
    if expected_steps != (8 if args.phase == "smoke" else 64):
        raise ValueError("Unexpected update count")
    expected_calibration = calibration_rows_sha256(train_rows[:32])
    expected = Counter(
        (tuple(row["input_ids"]), tuple(row["labels"])) for row in train_rows
    )
    trace = []
    artifact = (args.out / "artifact").resolve()
    args.out.mkdir(parents=True)
    train_cfg = {
        "epochs": 1,
        "batch_size": 1,
        "gradient_accumulation_steps": accum,
        "quantization": "none",
        "lr": 2e-5,
        "optimizer": "adamw_torch_fused",
        "scheduler": "constant",
        "warmup_ratio": 0.0,
        "seed": 42,
        "logging_steps": 1,
        "save_strategy": "no",
        "gradient_checkpointing": True,
        "lora": {"r": 0},
    }
    if args.arm == "quest":
        train_cfg["quantization_aware"] = "quest"
    cfg = {
        "base": str(args.base.resolve()),
        "backend": "transformers",
        "task": "sft",
        "modality": "text",
        "output": str(artifact),
        "data": {
            "train": str((args.inputs / train_file).resolve()),
            "format": "chatml",
            "chat_template": "chatml",
            "val_split": 0,
            "max_length": 256,
            "train_on_responses_only": True,
        },
        "training": train_cfg,
    }
    cfg_path = (args.out / "train.yaml").resolve()
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    original_train = Trainer.train
    original_step = Trainer.training_step
    original_save = Trainer.save_model
    result = {}

    def timed_train(trainer, *pos, **kwargs):
        if not trainer.args.bf16 or trainer.args.world_size != 1:
            raise RuntimeError("Resolved trainer precision or process count differs")
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        value = original_train(trainer, *pos, **kwargs)
        torch.cuda.synchronize()
        result.update(
            train_seconds=time.perf_counter() - start,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            steps=trainer.state.global_step,
        )
        return value

    def audited_step(trainer, model, batch, *pos, **kwargs):
        for ids, labels, mask in zip(
            batch["input_ids"], batch["labels"], batch["attention_mask"], strict=True
        ):
            keep = mask.bool()
            trace.append((tuple(ids[keep].tolist()), tuple(labels[keep].tolist())))
        loss = original_step(trainer, model, batch, *pos, **kwargs)
        if not bool(loss.isfinite().all()):
            raise RuntimeError("Nonfinite training loss")
        return loss

    def save_on_cpu(trainer, output_dir=None, _internal_call=False):
        if (
            _internal_call
            or output_dir is None
            or Path(output_dir).resolve() != artifact
            or trainer.args.save_strategy != "no"
            or trainer.args.world_size != 1
            or trainer.args.push_to_hub
            or trainer.state.global_step != expected_steps
            or trainer.state.max_steps != expected_steps
            or Counter(trace) != expected
        ):
            raise RuntimeError("Expected the completed local run with exactly the frozen rows")
        start = time.perf_counter()
        trainer.optimizer.state.clear()
        trainer.model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        trainer.model.to("cpu")
        saved = original_save(trainer, output_dir)
        result["cpu_export_seconds"] = time.perf_counter() - start
        return saved

    sys.argv = [
        "soup", "--no-audit-log", "--no-telemetry", "train",
        "--config", str(cfg_path), "--yes",
    ]
    with (
        patch.object(Trainer, "train", timed_train),
        patch.object(Trainer, "training_step", audited_step),
        patch.object(Trainer, "save_model", save_on_cpu),
    ):
        try:
            run()
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise
    if result.get("steps") != expected_steps or "cpu_export_seconds" not in result:
        raise RuntimeError("Training or final export did not complete")
    result["training_order_sha256"] = hashlib.sha256(json_bytes(trace)).hexdigest()
    result["manifest_sha256"] = sha256_file(args.inputs / "manifest.json")
    result["target_tokens"] = sum(sum(label != -100 for label in labels[1:]) for _, labels in trace)
    result["weights_sha256"] = sha256_file(artifact / "model.safetensors")
    if args.arm == "quest":
        from soup_cli.utils.quest import load_metadata

        metadata = load_metadata(artifact)
        if metadata["calibration"]["rows_sha256"] != expected_calibration:
            raise RuntimeError("QuEST calibration did not use the frozen prefix")
        result["calibration_sha256"] = expected_calibration
        result["route_sha256"] = sha256_file(artifact / "quest_mixed_precision.json")
    (args.out / "training.json").write_bytes(json_bytes(result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
