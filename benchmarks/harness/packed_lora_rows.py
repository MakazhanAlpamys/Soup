#!/usr/bin/env python3
"""Build the rows of a ``packed_lora_compare.py`` run: ``--rows`` chatml conversations, every one
exactly ``--max-length`` tokens under the tokenizer of ``--model``.

    python benchmarks/harness/packed_lora_rows.py --model Qwen/Qwen3-1.7B --rows 4400 \
        --out rows.jsonl

The rule is the one of the 840 rows of ``benchmarks/packed-lora-wired-2026-11-08.md``: the first
``--rows`` conversations of ``HuggingFaceH4/ultrachat_200k`` (``train_sft``, in stored order) whose
chat-templated length is at least ``--max-length`` tokens and whose first user turn, with the
generation prompt, leaves at least 128 tokens for the answer. Every framework truncates on the
right to ``max_length``, so every row is exactly ``max_length`` tokens and a step of B rows is
B x ``max_length`` tokens with no padding in any arm. The first ``steps x batch x accum`` rows of
the file are the training rows; the rows after them are the held-out rows of
``packed_lora_heldout.py`` (no conversation is in both).

Prints one ``ROWS {json}`` line with the count, the file's sha256 and how many conversations
were scanned. Needs ``transformers`` and ``datasets`` and the network (the dataset is streamed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

DATASET, SPLIT = "HuggingFaceH4/ultrachat_200k", "train_sft"
ANSWER_ROOM = 128


def _ids(encoded):
    return encoded["input_ids"] if hasattr(encoded, "keys") else encoded


def keeps(tokenizer, messages, max_length: int) -> bool:
    """Whether a conversation is a row: long enough to fill ``max_length`` tokens, and a first
    user turn that leaves ``ANSWER_ROOM`` tokens of answer inside them."""
    full = _ids(tokenizer.apply_chat_template(messages, tokenize=True))
    head = _ids(tokenizer.apply_chat_template(messages[:1], tokenize=True,
                                              add_generation_prompt=True))
    return len(full) >= max_length and len(head) <= max_length - ANSWER_ROOM


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="the tokenizer that selects the rows")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args(argv)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    scanned = written = 0
    with open(args.out, "w", encoding="utf-8") as handle:
        for row in load_dataset(DATASET, split=SPLIT, streaming=True):
            scanned += 1
            if keeps(tokenizer, row["messages"], args.max_length):
                handle.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
                written += 1
                if written == args.rows:
                    break
    if written < args.rows:
        print(f"packed_lora_rows: only {written} of {args.rows} rows found", file=sys.stderr)
        return 2
    print("ROWS " + json.dumps({"model": args.model, "rows": written, "scanned": scanned,
                                "max_length": args.max_length, "dataset": DATASET,
                                "split": SPLIT, "sha256": sha256_file(args.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
