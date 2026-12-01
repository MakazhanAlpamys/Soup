"""Freeze the public inputs for the paired QuEST experiment in Soup #674."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from soup_cli.config.schema import DataConfig
from soup_cli.data.sft_format import build_format_row
from soup_cli.utils.quest import calibration_rows_sha256

SOUP_REVISION = "7a994fa790eba00464853816f976e72498da19ea"
MODEL = ("ahxt/LiteLlama-460M-1T", "77b8a976440e7d1ea5a890eaf1e0175b1cac0078")
DOLLY = ("databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a")
ULTRACHAT = ("HuggingFaceH4/ultrachat_200k", "de4affe5a6e81509d805b555a6842b152a959825")
MODEL_SHA256 = "c5e3a81023fd29302653e5d337bb49c806a6ed7e82dea41b83947cf0944cc543"
DOLLY_FILE = "databricks-dolly-15k.jsonl"
ULTRACHAT_FILE = "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"
MAX_TOKENS = 256


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(prompt):
    return " ".join(unicodedata.normalize("NFC", prompt).casefold().split())


def encode(tokenizer, formatter, prompt, response):
    if not prompt.strip() or not response.strip():
        return None
    pair = {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
    }
    ids = tokenizer.apply_chat_template(pair["messages"], tokenize=True, return_dict=True)
    if len(ids["input_ids"]) > MAX_TOKENS:
        return None
    masked = formatter(pair)
    targets = sum(label != -100 for label in masked["labels"][1:])
    if not targets:
        return None
    if list(ids["input_ids"]) != list(masked["input_ids"]):
        raise ValueError("The formatter changed the input tokens after the length check")
    return pair, {key: list(masked[key]) for key in ("input_ids", "labels", "attention_mask")}


def source(repo, path, filename):
    return {"repo": repo[0], "revision": repo[1], "file": filename, "sha256": sha256_file(path)}


def write_rows(path, rows):
    with path.open("xb") as stream:
        for row in rows:
            stream.write(json_bytes(row))


def public_row(row, encoded):
    targets = sum(label != -100 for label in encoded["labels"][1:])
    return {
        **row,
        "input_tokens": len(encoded["input_ids"]),
        "target_tokens": targets,
        "encoded_sha256": hashlib.sha256(json_bytes(encoded)).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dolly = args.sources / DOLLY_FILE
    ultrachat = args.sources / ULTRACHAT_FILE
    model_info = source(MODEL, args.base / "pytorch_model.bin", "pytorch_model.bin")
    if model_info["sha256"] != MODEL_SHA256:
        raise ValueError("Base weights do not match the pinned LiteLlama checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    formatter = build_format_row(
        tokenizer,
        DataConfig(
            train="train.jsonl",
            format="chatml",
            chat_template="chatml",
            max_length=MAX_TOKENS,
            train_on_responses_only=True,
        ),
    )
    train = []
    train_prompts = set()
    with dolly.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            instruction, context = row["instruction"], row["context"]
            user = "\n\n".join(part for part in (instruction, context) if part)
            encoded = encode(tokenizer, formatter, user, row["response"])
            if encoded is None:
                continue
            pair, tokens = encoded
            train.append((index, pair, tokens))
            train_prompts.add(normalize(user))
            if len(train) == 64:
                break

    smoke_indexes = {
        index
        for index, _, _ in sorted(
            train, key=lambda row: (-len(row[2]["input_ids"]), row[0])
        )[:32]
    }
    smoke = [row for row in train if row[0] in smoke_indexes]
    data = pq.read_table(ultrachat, columns=["prompt_id", "messages"]).to_pylist()
    ordered = sorted(
        enumerate(data),
        key=lambda item: (
            hashlib.sha256(item[1]["prompt_id"].encode()).hexdigest(),
            item[0],
        ),
    )
    panel = []
    seen = set(train_prompts)
    for index, row in ordered:
        pair = next(
            (
                (user["content"], assistant["content"])
                for user, assistant in zip(row["messages"], row["messages"][1:])
                if user["role"] == "user" and assistant["role"] == "assistant"
            ),
            None,
        )
        if pair is None:
            continue
        key = normalize(pair[0])
        if key in seen:
            continue
        encoded = encode(tokenizer, formatter, *pair)
        if encoded is None:
            continue
        seen.add(key)
        panel.append((index, row["prompt_id"], encoded[1]))
        if len(panel) == 256:
            break
    if (len(train), len(smoke), len(panel)) != (64, 32, 256):
        raise ValueError("The pinned inputs did not yield the approved row counts")

    args.out.mkdir(parents=True, exist_ok=True)
    panel_rows = (dict(source_index=i, id=id_, **tokens) for i, id_, tokens in panel)
    for name, rows in (
        ("train.jsonl", (row[1] for row in train)),
        ("smoke.jsonl", (row[1] for row in smoke)),
        ("train-tokens.jsonl", (dict(source_index=i, **tokens) for i, _, tokens in train)),
        ("panel-tokens.jsonl", panel_rows),
    ):
        write_rows(args.out / name, rows)
    manifest = {
        "schema_version": 1,
        "soup_revision": SOUP_REVISION,
        "model": model_info,
        "train_source": source(DOLLY, dolly, DOLLY_FILE),
        "panel_source": source(ULTRACHAT, ultrachat, ULTRACHAT_FILE),
        "chat_template": "chatml",
        "max_rendered_tokens": MAX_TOKENS,
        "response_only": True,
        "seed": 42,
        "bootstrap_seed": 674,
        "bootstrap_draws": 10_000,
        "gate_upper_bound_nats_per_target": 0.0,
        "train": [public_row({"source_index": i}, tokens) for i, _, tokens in train],
        "smoke_source_indices": [i for i, _, _ in smoke],
        "calibration_sha256": calibration_rows_sha256([row[2] for row in train[:32]]),
        "panel": [public_row({"source_index": i, "id": id_}, t) for i, id_, t in panel],
        "generated_files": {
            name: sha256_file(args.out / name)
            for name in ("train.jsonl", "smoke.jsonl", "train-tokens.jsonl", "panel-tokens.jsonl")
        },
    }
    with (args.out / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(
        f"Frozen {len(train)} train, {len(smoke)} feasibility and {len(panel)} "
        f"held-out rows. Manifest SHA-256: {sha256_file(args.out / 'manifest.json')}"
    )


if __name__ == "__main__":
    main()
