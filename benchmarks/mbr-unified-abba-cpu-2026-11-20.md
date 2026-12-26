# Tiny CPU ABBA of unified routing-replay MBR

**Measured 2026-11-20.** Does the combined backward and native reader reduce
live saved-tensor storage in a tiny step, and do its speed and numerical
results hold across a balanced order?

## 1. Setup

CPU-only with Python 3.10.0 and PyTorch 2.13.0+cpu. The source
does not specify CPU model, RAM, OS release or the remaining library versions.
CUDA and a GPU driver do not apply. The fixture is a tiny DeepSeek-V3-style
MoE using per-expert NF4 and BF16 compute. Each run takes one optimizer
update of 8 microbatches at sequence length 32 using
native GEMM. The control uses a synchronous Python reader and full head loss.
The unified arm adds a decoupled backward, NF4 window reuse, large-buffer
release, a native reader (four I/O workers, eight ring slots, cross-layer
prefetch) and an eight-token loss chunk.

L2L (`training.l2l`), routing-replay MBR (`training.l2l_route_preserving_mbr`,
`training.l2l_mbr_group_size`) and the native reader
(`training.stream_expert_loader: cpp_async_2slot`) are pending on main.
The decoupled backward step API is also pending. The loss chunk corresponds
to `training.stream_loss_chunk` on main. The fixture used a smaller chunk
via the step API.

## 2. Commands and method

The harness is not published with this record. This invocation reconstructs the
recorded flags. The source did not preserve the working directory or original
shell invocation.

```bash
python benchmarks/harness/p3_unified_go_bench.py --case tiny --work <work-dir> \
  --device cpu --dtype bfloat16 --storage nf4 --k 8 --seq-len 32 \
  --group-size 8 --subwindow 1 --expert-gemm native --expert-loader cpp_async_2slot \
  --io-workers 4 --ring-slots 8 --cross-layer-prefetch --head-loss chunked \
  --ce-chunk 8 --track-saved-ledger --arms std_mbr unified_go unified_go std_mbr \
  --output <result.json>
```

The harness times training and tracks the peak unique live storage visible
to autograd's saved-tensor hooks. It compares the maps from each run to
the first control. The two configurations ran in one ABBA block.

## 3. Results

| Order | Arm | Wall s | tok/s | End RSS GiB | Peak saved bytes | Peak saved MiB | Loss/grad/adapter bits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Standard MBR | 0.4515 | 566.9624 | 0.5 | 2384242 | 2.274 | ref |
| 2 | Unified | 0.4212 | 607.7273 | 0.503 | 484800 | 0.462 | no/no/no |
| 3 | Unified | 0.4068 | 629.2978 | 0.5032 | 479680 | 0.457 | no/no/no |
| 4 | Standard MBR | 0.3722 | 687.8072 | 0.506 | 2382194 | 2.272 | yes/yes/yes |

The two unified arms report the same maximum absolute differences from the
first control. Loss 1.1920928955078125E-7, gradient
7.450580596923828E-9 and adapter 1.4901161193847656E-8.
The final control matches all three reference maps bitwise.

**Verdict: mixed.** Both unified arms reduce saved storage. Control timings
bracket the unified timings, and the unified maps differ from the control.

A single block supplies no repeatable speed verdict. The arms change both
the backward path and the head loss, so this study cannot isolate the
source of the numerical differences. Saved tensors are one component of
memory. End RSS for both unified arms falls between the two control values.
No earlier block is identified as superseded.

Measured by @kok-o.

Evidence: benchmarks/evidence/mbr-unified-abba-cpu-2026-11-20/

The one source file listed in its `SOURCES.md` is published there. The measurement code is not published with this record. Commands above that name the harness, launch scripts or original archives are shown for reference; those files are not published.
