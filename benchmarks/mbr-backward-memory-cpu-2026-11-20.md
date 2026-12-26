# Saved-tensor audit of routing-replay MBR on a tiny CPU fixture

**Measured 2026-11-20.** How does peak live saved-tensor storage scale with
the number of microbatches, and can a decoupled backward keep it near
the two-read L2L baseline?

## 1. Setup

The harness runs a synthetic DeepSeek-V3 MoE on CPU with per-expert NF4
storage, BF16 activations, hidden size 128 and sequence length 32. The
fixture has three decoder layers, eight routed experts per MoE layer and
two selections per token.
The artifact does not specify CPU model, system memory, OS, Python or
library versions. A GPU driver and CUDA do not apply.

The two-read L2L reference works per microbatch. Standard routing-replay
MBR batches all microbatches in the window. The cache-only arm also reuses
window-local NF4 decodes. The combined arm adds a one-microbatch non-expert
recompute subwindow, a direct expert backward and releases the large buffer
during decoder work. L2L (`training.l2l`) and routing-replay MBR
(`training.l2l_route_preserving_mbr`, `training.l2l_mbr_group_size`) are
pending on main. The decoupled backward step API is also pending.

## 2. Command and method

The harness is not published with this record. This invocation reconstructs
the measured grid from the result and the harness defaults.

```bash
python benchmarks/harness/p3_backward_memory_audit.py \
  --k 1 4 8 16 32 --seq-len 32 --json-out <result.json>
```

The harness clears adapter gradients and resets the RNG before each arm.
Autograd saved-tensor hooks record unique live storage and pack events.
The runtime separately accounts for the configured large buffer slot and
its allocation during the backward body.

## 3. Results

Peak saved-tensor storage in bytes.

| Microbatches | Two-read L2L | Standard MBR | MBR + window cache | Combined backward |
| --- | --- | --- | --- | --- |
| 1 | 489280 | 489536 | 489792 | 488768 |
| 4 | 499776 | 1531084 | 1174614 | 500800 |
| 8 | 518208 | 2982256 | 2150768 | 514624 |
| 16 | 540480 | 5862606 | 4078342 | 538176 |
| 32 | 589888 | 11636082 | 7953778 | 565312 |

The 32-microbatch trial also records the following ledger counters.

| Arm | Autograd pack events | Large slot bytes | Backward body slot bytes | Window decode calls | Window cache reuses |
| --- | --- | --- | --- | --- | --- |
| Two-read L2L | 13748 | 65536 | 65536 | — | — |
| Standard MBR | 8212 | 65536 | 65536 | — | — |
| MBR + window cache | 8212 | 65536 | 65536 | 48 | 1488 |
| Combined backward | 8105 | 65536 | 0 | 48 | 1808 |

**Verdict: positive.** The combined backward keeps live saved storage
near the two-read reference across the sweep and releases the large slot
during the backward body.

The ledger covers saved storage and explicit runtime counters. Allocator
peak, total RSS, throughput and numerical parity were outside this audit.
The source contains projections alongside the measured grid and is listed
by digest. No earlier measured run is identified as superseded.

Measured by @kok-o.

Evidence: benchmarks/evidence/mbr-backward-memory-cpu-2026-11-20/

The one source file listed in its `SOURCES.md` is not published, so the numbers above cannot be rechecked from this repository. The measurement code is not published with this record. Commands above that name the harness, launch scripts or original archives are shown for reference; those files are not published.
