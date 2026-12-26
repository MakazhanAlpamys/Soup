"""Verify an exported arm or score its frozen held-out token targets."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from freeze import json_bytes, sha256_file
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM

from soup_cli.utils.quest import load_metadata, load_mixed_quest_artifact


def load_run(arm, root, inputs):
    summary = json.loads((root / "training.json").read_bytes())
    artifact = root / "artifact"
    if summary["manifest_sha256"] != sha256_file(inputs / "manifest.json"):
        raise ValueError("This artifact was not trained on the identified manifest")
    if summary["weights_sha256"] != sha256_file(artifact / "model.safetensors"):
        raise ValueError("Artifact weights do not match the training record")
    kwargs = {"dtype": torch.float32, "local_files_only": True}
    if arm == "quest":
        if summary["route_sha256"] != sha256_file(artifact / "quest_mixed_precision.json"):
            raise ValueError("QuEST sidecar differs from the training record")
        route = load_metadata(artifact)
        if (len(route["a4_modules"]), len(route["a16_modules"])) != (161, 7):
            raise ValueError("Unexpected QuEST route")
        model = load_mixed_quest_artifact(artifact, **kwargs)
    else:
        if (artifact / "quest_mixed_precision.json").exists():
            raise ValueError("The control has a QuEST sidecar")
        model = AutoModelForCausalLM.from_pretrained(artifact, **kwargs)
    return model.to("cuda").eval(), summary


def score_row(model, row):
    ids = torch.tensor([row["input_ids"]], device="cuda")
    mask = torch.tensor([row["attention_mask"]], device="cuda")
    labels = torch.tensor(row["labels"][1:], device="cuda")
    valid = labels.ne(-100)
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    if not bool(logits.isfinite().all()):
        raise ValueError("Nonfinite logits")
    loss = cross_entropy(logits[0, :-1][valid].float(), labels[valid], reduction="sum")
    count, value = int(valid.sum()), float(loss)
    if count <= 0 or not math.isfinite(value):
        raise ValueError("Invalid response-token NLL")
    return {"source_index": row["source_index"], "target_tokens": count, "nll_sum": value}


def score(args):
    manifest_path = args.inputs / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if args.smoke:
        data_path = args.inputs / "train-tokens.jsonl"
    else:
        if args.frozen_sha256 != sha256_file(manifest_path):
            raise ValueError("Supply the committed manifest's SHA-256 before scoring the panel")
        data_path = args.inputs / "panel-tokens.jsonl"
    if sha256_file(data_path) != manifest["generated_files"][data_path.name]:
        raise ValueError("Tokens differ from the frozen manifest")
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    model, training = load_run(args.arm, args.run, args.inputs)
    desired_steps = 8 if args.smoke else 64
    if training["steps"] != desired_steps:
        raise ValueError(f"Expected {desired_steps} optimizer updates")
    if args.smoke:
        chosen = set(manifest["smoke_source_indices"])
        candidates = [row for row in rows if row["source_index"] in chosen]
        rows = [max(candidates, key=lambda row: len(row["labels"]))]
    else:
        if len(rows) != 256 or [r["id"] for r in rows] != [p["id"] for p in manifest["panel"]]:
            raise ValueError("Scoring requires the 256 frozen conversations in manifest order")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        scores = [score_row(model, row) for row in rows]
    torch.cuda.synchronize()
    result = {
        "arm": args.arm,
        "manifest_sha256": training["manifest_sha256"],
        "weights_sha256": training["weights_sha256"],
        "evaluation_seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "scores": scores,
    }
    with (args.run / ("reload.json" if args.smoke else "scores.json")).open("xb") as stream:
        stream.write(json_bytes(result))
    print(f"{args.arm}: reloaded successfully and scored {len(scores)} conversation(s)")


def compare(fp_root, quest_root):
    fp, quest = [json.loads((root / "scores.json").read_bytes()) for root in (fp_root, quest_root)]
    train_fp, train_quest = [
        json.loads((root / "training.json").read_bytes()) for root in (fp_root, quest_root)
    ]
    for key in ("manifest_sha256", "training_order_sha256", "steps", "target_tokens"):
        if train_fp[key] != train_quest[key]:
            raise ValueError(f"Training arms differ in {key}")
    pairs = list(zip(fp["scores"], quest["scores"], strict=True))
    if len(pairs) != 256 or any(
        (a["source_index"], a["target_tokens"]) != (b["source_index"], b["target_tokens"])
        for a, b in pairs
    ):
        raise ValueError("Scored panel rows or masks differ between arms")
    fp_nll = np.array([a["nll_sum"] for a, _ in pairs], dtype=np.float64)
    quest_nll = np.array([b["nll_sum"] for _, b in pairs], dtype=np.float64)
    counts = np.array([a["target_tokens"] for a, _ in pairs])
    diff = quest_nll - fp_nll
    samples = np.random.default_rng(674).integers(0, len(pairs), (10_000, len(pairs)))
    lower, upper = np.quantile(
        diff[samples].sum(axis=1) / counts[samples].sum(axis=1), [0.025, 0.975]
    )
    return {
        "conversations": len(pairs),
        "target_tokens": int(counts.sum()),
        "fp_nll_nats_per_target": float(fp_nll.sum() / counts.sum()),
        "quest_nll_nats_per_target": float(quest_nll.sum() / counts.sum()),
        "quest_minus_fp_nats_per_target": float(diff.sum() / counts.sum()),
        "paired_95_ci": [float(lower), float(upper)],
        "zero_margin_gate_passed": bool(upper <= 0.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run")
    run.add_argument("arm", choices=("fp", "quest"))
    run.add_argument("--run", type=Path, required=True)
    run.add_argument("--inputs", type=Path, required=True)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--frozen-sha256")
    comparison = actions.add_parser("compare")
    comparison.add_argument("--fp", type=Path, required=True)
    comparison.add_argument("--quest", type=Path, required=True)
    comparison.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "run":
        score(args)
    else:
        result = compare(args.fp, args.quest)
        with args.out.open("xb") as stream:
            stream.write(json_bytes(result))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
