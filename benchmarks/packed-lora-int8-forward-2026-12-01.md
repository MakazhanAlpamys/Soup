# Int8 gate / up forward in the packed-LoRA kernels (`int8_backward: auto_forward`), RTX 5070 Laptop, 2026-12-01

`int8_backward: auto` runs the MLP's input-gradient products of the backward on int8 tensor cores;
the forward ran in bf16. On Qwen2.5-7B the MLP's forward products were the largest part of the step
(985 of about 2,890 ms, measured with CUDA events around every kernel launch), so this record tests
running the gate and up products in int8 as well.

The rule was written before the full runs: for every seed, tokens per second at least 1.05 times
those of `auto` (raised to 1.08 for a pull request before the runs started), torch peak allocated
memory at most 2 % higher, held-out loss within **0.1 %**.

**Result: the rule holds on the pull request's own code (one seed, 1.117 times) and for all three seeds
of the prototype on Qwen2.5-7B**, 1.115 to 1.127 times the tokens per second, held-out loss within 0.036 %. On a narrower model the gain is smaller, and on the narrowest
one measured the mode is slower.

Seconds and loss of every step: [`evidence/packed-lora-int8-forward-2026-12-01.json`](evidence/packed-lora-int8-forward-2026-12-01.json).

## Setup

WSL2 Ubuntu on an RTX 5070 Laptop (8 GB, sm_120, driver 616.92), Python 3.13.16, torch 2.11.0+cu128,
triton 3.6.0, transformers 5.17.0, peft 0.20.0, trl 0.29.1, bitsandbytes 0.50.2. LoRA r 16 / alpha 32 /
dropout 0 on all seven projections, lr 2e-4 constant, `adamw_torch`, clipping 1.0, 4-bit NF4, 512-token
rows without padding, batch 4 x 2, 200 steps, `int8_rounding: grad`. Tokens per second cover the
optimizer steps after step 5. Held-out: 400 rows no run trained on, scored by the stock forward
(`packed_lora_heldout.py`).

The order alternated: `auto` first for seeds 3407 and 3409, `auto_forward` first for 3408. **The GPU
clocks were not locked**; the median SM clock of each run (sampled every 20 s) is in the table. For
the 7B pairs the two medians are within 2.2 % of each other, and the faster arm was not clocked higher
in two of the three.

The table below is the pull request's own code. The prototype seeds and the narrower models used a
prototype of it (the same kernels and formulas, an environment variable in place of the mode, no
start-up check).

## The pull request's own code (hidden size 3584, seed 3407, 200 steps, held-out 400 rows)

Head `9de0235de`, the code the pull request carries. Bar written before: at least 1.08 times the tokens
per second, held-out within 0.1 %, torch peak allocated and reserved within +2 %.

| arm | tok/s | held-out loss | torch peak allocated / reserved MiB | median SM clock |
|---|---:|---:|---:|---:|
| `auto` | 1,367.7 | 1.068396 | 6,649.6 / 7,088.0 | 2,460 |
| `auto_forward` | 1,527.3 (1.117 times) | 1.068328 (-0.006 %, bar 0.1 %) | 6,656.9 / 7,066.0 | 2,422 |

An earlier pair on `89c9c146e` (the same step code) gave 1,532.5 against 1,339.6 tok/s (1.144 times) and the
same held-out losses, but reserved 7,868 against 7,088 MiB: the start-up kernel check left fp32 copies of
one gate weight in the cache for the whole run. `9de0235de` fixes that, with a GPU test. `auto` in the two
pairs differs by 2.1 %, so read the ratios as about 1.12 to 1.14.

## Prototype seeds: Qwen2.5-7B-Instruct (hidden size 3584), `gpu_budget_mib: 7000`

| seed | `auto` tok/s | `auto_forward` tok/s | ratio | held-out `auto` | held-out `auto_forward` | delta (bar 0.1 %) | torch peak MiB | median SM clock, `auto` / `auto_forward` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3407 | 1,351.1 | 1,522.5 | 1.127 | 1.068396 | 1.068328 | -0.006 % | 6,649.6 / 6,656.9 | 2467 / 2422 |
| 3408 | 1,353.3 | 1,509.4 | 1.115 | 1.068785 | 1.068910 | +0.012 % | 6,649.6 / 6,656.9 | 2347 / 2295 |
| 3409 | 1,362.7 | 1,528.6 | 1.122 | 1.068567 | 1.068947 | +0.036 % | 6,649.6 / 6,656.9 | 2392 / 2407 |

Torch peak reserved memory was equal (7,088 MiB), host RSS too (14.6 to 15.0 GB). The held-out delta is
positive in two of three seeds; three seeds do not show whether that is a small real cost. The int8
backward was on in every run. A CPU-only job of another window ran on the same machine during part of
seed 3407.

## Narrower models

| model | hidden size | card | `auto` tok/s | `auto_forward` tok/s | ratio | held-out delta | runs |
|---|---:|---|---:|---:|---:|---:|---|
| Qwen3-1.7B, budget 4000 | 2048 | RTX 5070 Laptop | 4,111.1 | 4,382.2 | 1.066 | +0.006 % | one seed, 200 steps |
| Qwen3-0.6B, budget 3500 | 1024 | RTX 3050 Laptop (4 GB) | 2,940.6 | 2,801.8 | 0.95 | not run | one pair, 12 steps |

In the 1.7B pair the median SM clock was 2,407 MHz for `auto` and 2,070 MHz for `auto_forward`, so the
ratio is not a clock-for-clock one. The peak memory was 3,480.9 and 3,483.7 MiB.

One gate or up product on an RTX 3050 Laptop, synthetic weights, 2,048 rows, quantisation and the sum
included, NF4 decode not: bf16 over int8 1.05 to 1.22 times at hidden size 896 to 1024, 1.5 at 1536,
1.7 at 2048, 1.9 at 2560, 2.2 at 3584.

## Why these two products and 64 columns

Fake-quantised stock forward of a trained 7B adapter, held-out loss against the unquantised one.

| MLP base layers in int8 | 100 rows | 300 other rows, another adapter |
|---|---:|---:|
| gate, up and down, inputs and weights | +1.02 % | |
| down only, inputs | +1.73 % | |
| weights only | +0.05 % | |
| gate and up, 16 exact columns | +0.07 % | +0.25 % |
| gate and up, 64 exact columns | +0.04 % | +0.03 % |

`torch._int_mm` took 1.9 to 2.0 ms on the weight stored [N_out, K_in] and passed as `.t()`, and 5.6 to
6.0 ms on the same weight stored transposed (one 2048 x 3584 by 3584 x 18944 product, RTX 5070).

## What this does not show

- The pull request's own code was run for one seed on the 7B only.
- One card per row; 7B, 1.7B and 0.6B only. 1.5B and 4B were not trained.
- Full 512-token rows.
- 200 steps; longer runs may drift further.
- Nothing between hidden sizes 1024 and 2048 was trained, so the 1536 of the log line is a guess between
  measured points.
