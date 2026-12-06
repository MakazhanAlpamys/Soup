#!/usr/bin/env python3
"""Set the arms of a ``packed_lora_compare.py`` comparison side by side, plain Soup first.

    python benchmarks/harness/packed_lora_arms.py --runs /tmp/runs --reference plain \
        --arms plain packed_default packed_exact --base base --out evidence.json

Each arm is a directory of ``--runs`` holding what ``packed_lora_compare.py`` wrote
(``steps.jsonl``, ``log.jsonl``) and, if it was measured, the ``heldout.json`` of
``packed_lora_heldout.py``. For every arm it reports the tokens per second and torch's peak, the
loss of step 1, the mean train loss over the windows named by ``--windows`` and over the last
``--last`` steps, the held-out loss, and, against the ``--reference`` arm, the relative
difference of each loss in percent. ``--base`` is a directory with the ``heldout.json`` of the
base model, printed beside the arms so a difference reads against what training changed. Writes
the numbers (with every step's loss) to ``--out``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

_COMPARE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packed_lora_compare.py")


def _summarise(out_dir: str, warmup: int) -> dict:
    spec = importlib.util.spec_from_file_location("packed_lora_compare", _COMPARE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.summarise(out_dir, warmup)


def window_mean(losses, first: int, last: int) -> float:
    """The mean of the losses of steps ``first`` to ``last`` (1-based, both included)."""
    window = losses[first - 1:last]
    if not window:
        raise ValueError(f"no loss in steps {first}-{last}")
    return sum(window) / len(window)


def percent_over(value: float, reference: float) -> float:
    """``value`` against ``reference`` as a percentage of ``reference`` (positive: higher)."""
    return 100.0 * (value - reference) / reference


def read_arm(root: str, name: str, warmup: int, last: int, windows) -> dict:
    out_dir = os.path.join(root, name)
    summary = _summarise(out_dir, warmup)
    losses = summary["loss"]
    steps = len(losses)
    arm = {"name": name, "steps": steps, "step1_loss": losses[0],
           "tokens_per_s": summary.get("tokens_per_s"),
           "step_s_median": summary.get("step_s_median"),
           "alloc_peak_mib": summary.get("alloc_peak_mib"),
           "reserved_peak_mib": summary.get("reserved_peak_mib"), "loss": losses,
           "grad_norm": summary.get("grad_norm"),
           "windows": {f"{a}-{b}": window_mean(losses, a, b)
                       for a, b in windows if b <= steps},
           f"last{last}": window_mean(losses, steps - last + 1, steps)}
    heldout = os.path.join(out_dir, "heldout.json")
    if os.path.exists(heldout):
        with open(heldout, encoding="utf-8") as handle:
            arm["heldout_loss"] = json.load(handle)["heldout_loss"]
    return arm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--base", default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--last", type=int, default=50)
    parser.add_argument("--windows", nargs="*", default=["1-50", "51-500", "1-500"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    windows = [tuple(int(part) for part in text.split("-")) for text in args.windows]
    arms = [read_arm(args.runs, name, args.warmup, args.last, windows) for name in args.arms]
    reference = next(arm for arm in arms if arm["name"] == args.reference)
    last = f"last{args.last}"
    for arm in arms:
        arm["delta_pct"] = {"step1": percent_over(arm["step1_loss"], reference["step1_loss"]),
                            last: percent_over(arm[last], reference[last]),
                            **{key: percent_over(value, reference["windows"][key])
                               for key, value in arm["windows"].items()
                               if key in reference["windows"]}}
        if "heldout_loss" in arm and "heldout_loss" in reference:
            arm["delta_pct"]["heldout"] = percent_over(arm["heldout_loss"],
                                                       reference["heldout_loss"])
    base = None
    if args.base:
        with open(os.path.join(args.runs, args.base, "heldout.json"), encoding="utf-8") as handle:
            base = json.load(handle)["heldout_loss"]

    print("| arm | tok/s | median step | peak alloc (reserved) MiB | step 1 loss | "
          f"last {args.last} | held-out |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        print(f"| {arm['name']} | {arm['tokens_per_s']:,.1f} | {arm['step_s_median']:.3f} s | "
              f"{arm['alloc_peak_mib']:,.1f} ({arm['reserved_peak_mib']:,.0f}) | "
              f"{arm['step1_loss']:.4f} | {arm[last]:.4f} | "
              f"{arm.get('heldout_loss', float('nan')):.4f} |")
    if base is not None:
        print(f"\nbase model, held-out loss: {base:.4f}")
    print("\nagainst " + args.reference + " (percent):")
    for arm in arms:
        if arm is reference:
            continue
        cells = ", ".join(f"{key} {value:+.3f}" for key, value in arm["delta_pct"].items())
        print(f"  {arm['name']}: {cells}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"reference": args.reference, "base_heldout_loss": base,
                       "arms": arms}, handle, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
