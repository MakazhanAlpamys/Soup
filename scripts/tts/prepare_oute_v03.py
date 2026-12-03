"""Prepare OuteTTS v0.3 ChatML rows from JSONL {audio, transcript} rows."""

from __future__ import annotations

import argparse

from rich.console import Console

from soup_cli.utils.oute_preprocess import convert_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSONL with audio and transcript fields")
    parser.add_argument("output", help="destination ChatML JSONL")
    parser.add_argument("--device", default=None, help="default: CUDA if available")
    args = parser.parse_args()
    count = convert_jsonl(
        args.input,
        args.output,
        device=args.device,
    )
    Console().print(f"Prepared {count} Oute v0.3 rows: {args.output}")


if __name__ == "__main__":
    main()
