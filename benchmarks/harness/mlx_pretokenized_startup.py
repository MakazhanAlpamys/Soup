"""Measure cold Arrow production and MLX startup from cache or raw text (#1991)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from contextlib import ExitStack
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from statistics import median
from unittest.mock import patch

SEED = 42
BATCH_SIZE = 4
MAX_LENGTH = 128
VAL_FRACTION = 0.125
PATHS = ("build", "cached", "raw")
CLI_FLAGS = ["--no-telemetry", "--no-audit-log"]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_fixture(rows):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.llama import Model, ModelArgs
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    specials = ["<pad>", "<unk>", "<s>", "</s>", "<|user|>", "<|assistant|>"]
    words = [f"word{i}" for i in range(128)]
    vocab = {token: i for i, token in enumerate(specials + words)}
    core = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=core, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
        pad_token="<pad>", additional_special_tokens=specials[4:],
    )
    tokenizer.chat_template = (
        "{% for msg in messages %}"
        "{{ '<|' + msg['role'] + '|> ' + msg['content'] + ' </s> ' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|> ' }}{% endif %}"
    )
    directory = Path("model")
    directory.mkdir()
    tokenizer.save_pretrained(directory)
    config = {
        "model_type": "llama", "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5, "vocab_size": len(vocab),
        "max_position_embeddings": MAX_LENGTH, "tie_word_embeddings": True,
        "bos_token_id": 2, "eos_token_id": 3, "pad_token_id": 0,
    }
    write_json(directory / "config.json", config)
    mx.random.seed(SEED)
    model = Model(ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(directory / "model.safetensors"), weights)

    with Path("rows.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(rows):
            # Put the row number in the prompt so ordering mistakes change the IDs.
            signature = [words[(i >> shift) % 128] for shift in (0, 7, 14)]
            prompt = signature + [words[(i + 7 * j) % 128] for j in range(36 + i % 11)]
            answer = [words[(i + 13 * j) % 128] for j in range(42 + i % 19)]
            entry = {"messages": [
                {"role": "user", "content": " ".join(prompt), "train": False},
                {"role": "assistant", "content": " ".join(answer), "train": True},
            ]}
            handle.write(json.dumps(entry, separators=(",", ":")) + "\n")


def recipe(output, cache=None):
    data = {
        "train": "./rows.jsonl", "format": "chatml", "val_split": VAL_FRACTION,
        "max_length": MAX_LENGTH, "train_on_responses_only": False,
        "train_on_messages_with_train_field": True,
    }
    if cache is not None:
        data.update(format="pre_tokenized", tokenized_path=str(cache))
    return {
        "base": "./model", "backend": "mlx", "task": "sft", "output": str(output),
        "training": {
            "quantization": "none", "epochs": 1, "batch_size": BATCH_SIZE,
            "seed": SEED, "data_seed": SEED, "gradient_accumulation_steps": 1,
            "lr": 0.001, "rewind_log": False, "logging_steps": 1,
            "lora": {"r": 4, "alpha": 8, "dropout": 0, "target_modules": ["self_attn.q_proj"]},
        },
        "data": data,
    }


def timed(function, phases, key):
    @wraps(function)
    def wrapped(*args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        elapsed = time.perf_counter() - start
        phases[key] = phases.get(key, 0.0) + elapsed
        return result

    return wrapped


def train_once(mode, config, started):
    import mlx.core as mx
    from mlx_lm.tuner import trainer as native

    from soup_cli.cli import app
    from soup_cli.commands import train as command
    from soup_cli.trainer.mlx_pretokenized import PretokenizedDataset
    from soup_cli.utils import mlx, pretokenized

    phases = {}
    batch = {}
    loop_start = native.train

    def one_step(*, model, optimizer, train_dataset, val_dataset, args,
                 training_callback, iterate_batches=native.iterate_batches, **kwargs):
        if not type(model).__module__.startswith("mlx_lm.models."):
            raise RuntimeError(f"Expected a native MLX base, got {type(model)}")
        batch["counts"] = [len(train_dataset), len(val_dataset)]
        report_loss = training_callback.on_train_loss_report

        def observe_update(results):
            phases["first_update_s"] = time.perf_counter() - batch["ready_at"]
            batch["loss"] = results["train_loss"]
            return report_loss(results)

        def observe_batches(**batch_kwargs):
            stream = iter(iterate_batches(**batch_kwargs))
            start = time.perf_counter()
            pair = next(stream)
            mx.eval(*pair)
            ready = time.perf_counter()
            phases["first_batch_materialization_s"] = ready - start
            phases["startup_to_first_batch_s"] = ready - started
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            batch.update(pair=pair, ready_at=ready, rss=rss)
            yield pair
            yield from stream

        # Stop at one real optimizer update and keep validation out of its timing.
        args.iters = 1
        with patch.object(training_callback, "on_train_loss_report", observe_update):
            loop_start(
                model=model, optimizer=optimizer, train_dataset=train_dataset, val_dataset=None,
                args=args, training_callback=training_callback,
                iterate_batches=observe_batches, **kwargs,
            )
        if int(optimizer.state["step"].item()) != 1:
            raise RuntimeError("Expected exactly one native optimizer update")

    with ExitStack() as stack:
        for module, name, key in (
            (command, "load_dataset", "dataset_loader_s"),
            (mlx, "load_mlx_model", "model_load_s"),
            (pretokenized, "maybe_load_pretokenized", "cache_open_s"),
            (PretokenizedDataset, "__init__", "cached_row_validation_s"),
        ):
            observed_function = timed(getattr(module, name), phases, key)
            stack.enter_context(patch.object(module, name, observed_function))
        stack.enter_context(patch.object(native, "train", one_step))
        result = app(args=[*CLI_FLAGS, "train", "--config", str(config), "--yes"],
                     prog_name="soup", standalone_mode=False)
        if result not in (None, 0):
            raise RuntimeError(f"soup train exited {result}")

    tokens, targets = (array.tolist() for array in batch["pair"])
    if mode == "raw":
        targets = [[token if keep else -100 for token, keep in zip(row, mask, strict=True)]
                   for row, mask in zip(tokens, targets, strict=True)]
    if not math.isfinite(batch["loss"]):
        raise RuntimeError("The real LoRA update produced a nonfinite loss")
    return {
        "batch": {"input_ids": tokens, "labels": targets}, "split_counts": batch["counts"],
        "rss_at_first_batch_bytes": batch["rss"], "first_update_loss": batch["loss"], **phases,
    }


def worker(mode, directory, verification):
    started = time.perf_counter()
    config = directory / "recipe.yaml"
    if mode == "build":
        from soup_cli.cli import app

        result = app(args=[*CLI_FLAGS, "data", "preprocess", str(config),
                           "--output", str(directory / "arrow"), "--yes"],
                     prog_name="soup", standalone_mode=False)
        if result not in (None, 0):
            raise RuntimeError(f"soup data preprocess exited {result}")
        payload = {}
    else:
        payload = train_once(mode, config, started)
    if verification:
        payload = {k: payload[k] for k in ("batch", "split_counts") if k in payload}
    else:
        payload["worker_wall_s"] = time.perf_counter() - started
        payload["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(directory / "worker.json", payload)


def warm_files(inputs):
    files = set()
    for root in inputs:
        if root.is_dir():
            files.update(p for p in root.rglob("*") if p.is_file())
        else:
            files.add(root)
    total = 0
    for path in sorted(files):
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                total += len(chunk)
    return {"state": "warm by full sequential pre-read", "inputs": len(files), "bytes": total}


def run_fresh(mode, directory, cache=None, *, verification=False):
    directory.mkdir(parents=True)
    config = directory / "recipe.yaml"
    # JSON is a valid YAML document. It keeps generated recipes deterministic.
    write_json(config, recipe(directory / "adapter", cache))
    env = {
        **os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "SOUP_DB_PATH": str((directory / "runs.db").absolute()), "NO_COLOR": "1",
    }
    inputs = [Path("rows.jsonl"), Path("model"), config]
    if cache is not None:
        inputs.append(cache)
    warm = warm_files(inputs)
    args = [sys.executable, str(Path(__file__).resolve()), "_worker", mode, str(directory)]
    if verification:
        args.append("verify")
    with (directory / "worker.log").open("w", encoding="utf-8") as log:
        started = time.perf_counter()
        outcome = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        elapsed = time.perf_counter() - started
    if outcome.returncode:
        details = (directory / "worker.log").read_text(encoding="utf-8")[-6000:]
        raise RuntimeError(f"{mode} failed in {directory}:\n{details}")
    result = json.loads((directory / "worker.json").read_text(encoding="utf-8"))
    if not verification:
        result.update(process_wall_s=elapsed, os_file_cache=warm)
    return result


def cache_dir(directory):
    (metadata,) = (directory / "arrow").glob("*/metadata.json")
    return metadata.parent


def expected_first_batch(cache, width):
    import datasets
    import numpy as np

    splits = datasets.load_from_disk(str(cache))
    train = splits["train"]
    batches = len(train) // BATCH_SIZE
    start = int(np.random.RandomState(SEED).permutation(batches)[0]) * BATCH_SIZE
    rows = [train[i] for i in range(start, start + BATCH_SIZE)]
    expected = {
        name: [row[name][:width] + [pad] * max(0, width - len(row[name])) for row in rows]
        for name, pad in (("input_ids", 0), ("labels", -100))
    }
    return [len(train), len(splits["val"])], expected, list(range(start, start + BATCH_SIZE))


def digest(batch):
    encoded = json.dumps(batch, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def measure(rows, runs):
    make_fixture(rows)
    run_fresh("build", Path("qualification/build"), verification=True)
    cache = cache_dir(Path("qualification/build"))
    cached = run_fresh("cached", Path("qualification/cached"), cache, verification=True)
    raw = run_fresh("raw", Path("qualification/raw"), verification=True)
    width = len(cached["batch"]["input_ids"][0])
    counts, expected, sampled_rows = expected_first_batch(cache, width)
    split_at = int(rows * (1 - VAL_FRACTION))
    if counts != [split_at, rows - split_at] or counts != cached["split_counts"]:
        raise RuntimeError(f"Unexpected cached split: {counts}, {cached['split_counts']}")
    if cached["batch"] != expected:
        raise RuntimeError("Native MLX's first cached batch differs from the stored Arrow rows")
    for labels in expected["labels"]:
        if -100 not in labels or not any(label != -100 for label in labels[1:]):
            raise RuntimeError("First batch needs masked prompts and supervised responses")
    if raw["split_counts"] != counts or raw["batch"] != expected:
        write_json(Path("qualification-mismatch.json"), {"expected": expected, "raw": raw})
        raise RuntimeError("Native MLX raw and cached first batches differ")

    hashes = {"raw": digest(raw["batch"]), "cached": digest(cached["batch"])}
    results = []
    for repeat in range(runs):
        # Rotate order so the same path does not always run first.
        for mode in PATHS[repeat % len(PATHS):] + PATHS[:repeat % len(PATHS)]:
            directory = Path(f"runs/{repeat + 1:02d}-{mode}")
            result = run_fresh(mode, directory, cache if mode == "cached" else None)
            if mode == "build":
                new_cache = cache_dir(directory)
                metadata = json.loads((new_cache / "metadata.json").read_text(encoding="utf-8"))
                if metadata["row_count"] != counts[0] or not (new_cache / "val").is_dir():
                    raise RuntimeError(f"Cold build lost a dataset split: {directory}")
            else:
                observed = digest(result.pop("batch"))
                if observed != hashes[mode] or result["split_counts"] != counts:
                    raise RuntimeError(f"Batch or split drift: {directory}")
                result["first_batch_sha256"] = observed
            results.append({"mode": mode, "repeat": repeat + 1, **result})

    metrics = (
        "process_wall_s", "peak_rss_bytes", "startup_to_first_batch_s",
        "rss_at_first_batch_bytes", "dataset_loader_s", "model_load_s",
        "cache_open_s", "cached_row_validation_s", "first_batch_materialization_s",
        "first_update_s",
    )
    medians = {}
    for mode in PATHS:
        cases = [case for case in results if case["mode"] == mode]
        medians[mode] = {name: median(case[name] for case in cases)
                         for name in metrics if name in cases[0]}
    report = {
        "source": subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "hardware": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string", "hw.model", "hw.memsize"], text=True,
        ).splitlines(),
        "macos": platform.mac_ver()[0], "python": platform.python_version(),
        "versions": {pkg: version(pkg) for pkg in (
            "mlx", "mlx-lm", "datasets", "pyarrow", "numpy", "transformers", "tokenizers",
        )},
        "fixture": {
            "raw_sha256": hash_file(Path("rows.jsonl")),
            "model_files": {p.name: hash_file(p)
                            for p in sorted(Path("model").iterdir()) if p.is_file()},
            "rows": rows, "split_counts": counts, "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "seed": SEED, "first_batch_arrow_indices": sampled_rows, "batch_sha256": hashes,
            "first_batch_shape": [BATCH_SIZE, width],
            "supervised_targets": sum(
                label != -100 for row in expected["labels"] for label in row[1:]
            ),
        },
        "cases": results,
        "median": medians,
    }
    write_json(Path("evidence.json"), report)


def main():
    if sys.argv[1:2] == ["_worker"]:
        worker(sys.argv[2], Path(sys.argv[3]), sys.argv[4:] == ["verify"])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="New scratch directory")
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("This benchmark uses Apple Silicon and macOS peak-RSS units")
    if args.rows < 32 or args.runs < 3:
        parser.error("Use at least 32 rows and three repetitions")
    args.work_dir.mkdir(parents=True)
    os.chdir(args.work_dir)
    measure(args.rows, args.runs)


if __name__ == "__main__":
    main()
