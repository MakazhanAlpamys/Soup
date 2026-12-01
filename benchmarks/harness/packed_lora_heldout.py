#!/usr/bin/env python3
"""Held-out loss of a trained adapter (or of the base model), the same measurement for every arm.

    python benchmarks/harness/packed_lora_heldout.py --model Qwen/Qwen3-1.7B \
        --adapter /tmp/plain/soup_out --rows rows.jsonl --skip 4000 --count 400 --out heldout.json

Loads the base model 4-bit (NF4, double quantisation, bf16 compute: what ``soup train`` loads for
this recipe), puts the adapter on it with peft, and runs the STOCK forward (no packed-LoRA hook)
over ``--count`` rows of ``--rows`` after the first ``--skip`` (the rows that no arm trained on).
The loss is the mean cross-entropy over every predicted token of the rows, truncated on the right
to ``--max-length``: the loss the recipe trains (``train_on_responses_only: false``). A run is
therefore measured by what it learned, not by the code that trained it. ``--adapter none``
measures the base model. Prints one ``HELDOUT {json}`` line and writes it to ``--out``. Requires
CUDA.
"""

from __future__ import annotations

import argparse
import json
import sys


def mean_loss(totals):
    """The mean per-token loss from ``(summed loss, token count)`` pairs."""
    loss = sum(total for total, _ in totals)
    tokens = sum(count for _, count in totals)
    if not tokens:
        raise ValueError("no tokens were scored")
    return loss / tokens


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True, help="a peft adapter directory, or 'none'")
    parser.add_argument("--rows", required=True,
                        help="chatml rows, one {\"messages\": [...]} a line")
    parser.add_argument("--skip", type=int, required=True,
                        help="rows to skip (the training rows)")
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        print("packed_lora_heldout: no CUDA device; skipping", file=sys.stderr)
        return 0
    import torch.nn.functional as functional
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = []
    with open(args.rows, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= args.skip + args.count:
                break
            if index >= args.skip and line.strip():
                rows.append(json.loads(line)["messages"])
    if len(rows) < args.count:
        print(f"packed_lora_heldout: {args.rows} has {len(rows)} rows after {args.skip}, "
              f"{args.count} needed", file=sys.stderr)
        return 2

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0})
    if args.adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    sequences = []
    for messages in rows:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True)
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        sequences.append(ids[:args.max_length])
    lengths = {len(ids) for ids in sequences}
    if len(lengths) != 1:  # the rows of packed_lora_rows.py all fill max_length
        print(f"packed_lora_heldout: rows of {sorted(lengths)} tokens; the held-out rows must all "
              f"have the same length", file=sys.stderr)
        return 2

    totals = []
    with torch.no_grad():
        for start in range(0, len(sequences), args.batch):
            batch = torch.tensor(sequences[start:start + args.batch], device="cuda")
            logits = model(input_ids=batch).logits[:, :-1].float()
            total = functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1), reduction="sum")
            totals.append((float(total), batch[:, 1:].numel()))
            del logits
    result = {"model": args.model, "adapter": args.adapter, "rows": len(sequences),
              "tokens_scored": sum(count for _, count in totals),
              "heldout_loss": round(mean_loss(totals), 6),
              "alloc_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    print("HELDOUT " + json.dumps(result))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
