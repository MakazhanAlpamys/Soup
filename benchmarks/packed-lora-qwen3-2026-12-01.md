# Packed-LoRA kernels on dense Qwen3 through `soup train`: three seeds x 500 steps against plain Soup, RTX 5070 Laptop, 2026-12-01

The Qwen3 layers of `training.packed_lora` were ported and matched the stock forward at layer level,
but no training run on a real Qwen3 had been set beside plain Soup, so the gate was closed. This
record is that run on Qwen3-1.7B, on a `main` that already has #2609 / #2683 (the faster stock
4-bit step), started the way a user starts it (`training.packed_lora` in `soup.yaml`, then
`soup train`).

The rule was written before the first run: the gate opens if, for every seed, the held-out loss of
the packed run is less than 0.1 % above plain Soup's **and** its tokens per second are at least 1.15
times plain Soup's. The baseline is the fastest plain batch that trains at full speed on the card,
picked by an 80-step probe.

**Result: the rule holds for all three seeds.** 2.02 to 2.09 times the tokens per second of plain
Soup for packed 8 x 1; held-out loss within 0.007 %.

The loss, gradient norm and seconds of every optimizer step are in
[`evidence/packed-lora-qwen3-2026-12-01.json`](evidence/packed-lora-qwen3-2026-12-01.json).

## Setup

WSL2 Ubuntu on an RTX 5070 Laptop (8 GB, sm_120, driver 616.92), Python 3.13.16, torch 2.11.0+cu128,
triton 3.6.0, transformers 5.17.0, peft 0.20.0, trl 0.29.1, bitsandbytes 0.50.2. Code: `src/` of
`main` at `d7cfce695` plus the commit that opens the gate.

Recipe: chatml rows (sha256 `3dba155519ddcb462609a2ba7edcd3fd481c243ae39de24f9cdb73be99b99234`), all
of 512 tokens (no padding), LoRA r 16 / alpha 32 / dropout 0 on all seven projections, lr 2e-4
constant, `adamw_torch`, clipping 1.0, 4-bit NF4, 8 rows per optimizer step, 500 steps. Seeds 3407,
3408, 3409. The default numerics (`int8_backward: auto`, `int8_rounding: grad`); the start-up check
turned int8 on. Held-out loss: 400 rows no run trained on, scored by the stock forward
(`packed_lora_heldout.py`).

```
python benchmarks/harness/packed_lora_compare.py --out plain  --model Qwen/Qwen3-1.7B --data rows4400.jsonl --seed 3407 --steps 500 --batch 4 --accum 2
python benchmarks/harness/packed_lora_compare.py --out packed --model Qwen/Qwen3-1.7B --data rows4400.jsonl --seed 3407 --steps 500 --batch 8 --accum 1 --packed '{enabled: true, int8_backward: auto, int8_rounding: grad}'
python benchmarks/harness/packed_lora_compare.py --out budget --model Qwen/Qwen3-1.7B --data rows4400.jsonl --seed 3407 --steps 500 --batch 4 --accum 2 --packed '{enabled: true, int8_backward: auto, int8_rounding: grad, gpu_budget_mib: 4000}'
```

Tokens per second cover the optimizer steps after step 5, CUDA synchronised at both ends of a step.

## Which plain batch (probe, 80 steps, seed 3407)

| plain Soup | tok/s | torch peak allocated |
|---|---:|---:|
| 2 x 4 | 1,929.6 | 3,340 MiB |
| 4 x 2 (the baseline) | 2,094.8 | 5,242 MiB |
| 8 x 1 | 388.7 | 9,007 MiB (more than the card has) |

## Results

Plain and packed 8 x 1 alternated (plain first, packed first, plain first). The budget arm was run
later the same night, so its ratio to plain crosses time blocks.

| seed | arm | tok/s | against plain | torch peak allocated | held-out loss | against plain | last-50 train loss against plain |
|---|---|---:|---:|---:|---:|---:|---:|
| 3407 | plain 4 x 2 | 2,078.7 | | 5,242 MiB | 1.332055 | | |
| 3407 | packed 8 x 1 | 4,340.0 | 2.09 | 6,651 MiB | 1.332142 | +0.0065 % | +0.000 % |
| 3407 | packed 4 x 2, budget 4000 | 4,245.9 | 2.04 | 3,481 MiB | 1.332076 | +0.0016 % | -0.002 % |
| 3408 | plain 4 x 2 | 2,077.8 | | 5,242 MiB | 1.332510 | | |
| 3408 | packed 8 x 1 | 4,197.9 | 2.02 | 5,213 MiB | 1.332491 | -0.0014 % | +0.003 % |
| 3408 | packed 4 x 2, budget 4000 | 4,131.6 | 1.99 | 3,481 MiB | 1.332502 | -0.0006 % | +0.014 % |
| 3409 | plain 4 x 2 | 2,100.9 | | 5,242 MiB | 1.331594 | | |
| 3409 | packed 8 x 1 | 4,240.5 | 2.02 | 5,213 MiB | 1.331665 | +0.0053 % | -0.011 % |
| 3409 | packed 4 x 2, budget 4000 | 4,167.4 | 1.98 | 3,481 MiB | 1.331485 | -0.0082 % | +0.011 % |

Every packed run reported `0 stock` steps. The 8 x 1 peak differs between runs because the start-up
link test of the first one read a slow PCIe link and kept the activations on the GPU. With no budget
the packed run can therefore use more GPU memory than the plain 4 x 2 baseline (6,651 against
5,242 MiB); with `gpu_budget_mib: 4000` it used 34 % less than that baseline. Plain Soup at 2 x 4
needs less still (3,340 MiB, at 1,930 tok/s).

## What this does not show

- Only Qwen3-1.7B. Other dense Qwen3 sizes rest on the layer tests; Qwen3 MoE stays refused.
- One card. The kernels are not timed here on any other.
- Full 512-token rows: the packing gain from dropping padding is not part of these numbers.
- The exact mode (`int8_backward: off`) was not run in this record.
- Qwen2.5 was not re-measured against current `main`.
