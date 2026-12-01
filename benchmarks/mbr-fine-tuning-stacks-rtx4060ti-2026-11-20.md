# Soup, Unsloth and Transformers fine-tuning on RTX 4060 Ti

**Measured 2026-11-20.** Which tested 4-bit configurations can load and
start a LoRA update on a physical 8 GB GPU?

## 1. Setup

- Rented RTX 4060 Ti 8 GB (Linux, NVMe), 8188 MiB reported by NVIDIA,
  compute capability 8.9 and 62 GiB of host RAM. CUDA exposes 7.651 GiB in
  the comparison harness. The campaign's GPU fingerprint reports NVIDIA
  driver 610.57.04. The comparator environment
  records Python 3.11, PyTorch 2.14.1+cu130, CUDA toolkit 13.0, Transformers
  5.17.0, bitsandbytes 0.50.2, Unsloth 2026.11.7 and Triton 3.8.0. The
  comparator log did not record a Linux release or PEFT version.
- Model checkpoints were `Qwen/Qwen2.5-0.5B` (control, revision unpinned
  in the harness), `Qwen/Qwen3.8-27B` at `37561816` and
  `kakaocorp/kanana-2-30b-a3b-base-2601` at `0d31365a`.
- The comparator arms use 4-bit weights, BF16 compute, LoRA rank 16 and
  alpha 32. The harness uses seeded synthetic tokens in 16 microbatches of
  256 tokens and attempts one AdamW update. It starts each arm in its own
  process and polls memory every 20 ms. Unsloth arms request Unsloth gradient
  checkpointing. The Transformers arm requests NF4 without double
  quantization and uses `device_map="auto"` and
  `llm_int8_enable_fp32_cpu_offload=True`.
- The Soup rows come from completed tool-calling SFT runs on the same GPU
  model and shape, using rank-16 LoRA, NF4 and BF16 compute, and FP8 block-64
  boundary storage. Kanana also uses the routing oracle. Soup used Python
  3.11.11, PyTorch 2.6.0+cu124, CUDA 12.4, Transformers 5.23.0, PEFT 0.22.0,
  bitsandbytes 0.50.2 and Triton 3.2.0.
- L2L (`training.l2l`) and block-64 FP8 boundary storage
  (`training.l2l_activation_codec: fp8_e4m3_block64`) are pending on main.
  The Kanana setup also depends on pending routing-replay MBR
  (`training.l2l_route_preserving_mbr`, `training.l2l_mbr_group_size`),
  the native reader (`training.stream_expert_loader: cpp_async_2slot`),
  batch-invariant expert GEMM (`training.stream_expert_gemm: batch_invariant`)
  and the routing oracle (`training.l2l_routing_oracle`). Its decoupled
  backward step API is pending. The harness drove the combination directly.

## 2. Commands and method

The following harnesses are not published with this record. The
comparator ran the default arm on the control and all three arms on each
large checkpoint. The Qwen offload failure used the earlier invocation
described below. Exact external wrapper invocations were unavailable.

```bash
benchmarks/harness/p3_unsloth_4060ti_compare.py
benchmarks/harness/p3_agentic_sft_eval.py
```

The comparator records load and end-to-end wall time where available.
The timed first update includes the initial execution overhead. A missing
measurement is shown as a dash. Soup values come from the complete SFT
training interval. The [unified GPU record](mbr-unified-rtx4060ti-2026-11-20.md) has the
Soup training settings and held-out results.

## 3. Results

| Model | Arm | Status | Load s | Total s | Step s | tok/s | Allocated GiB | Reserved GiB | NVML GiB | Peak RSS GiB | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | Unsloth 4-bit | ok | 7.639 | 20.663 | 13.012 | 314.79 | 0.5177 | 0.6035 | 1.1708 | 2.7357 | Completed optimizer update |
| Qwen3.8-27B | Unsloth 4-bit | ValueError | — | 6.871 | — | — | 0.0079 | 0.0215 | 0.5341 | 1.8907 | Load: Unsloth CPU spill guard |
| Qwen3.8-27B | Unsloth 4-bit, device map | TypeError | — | 5.842 | — | — | 0.0079 | 0.0215 | 0.5341 | 1.8868 | Load: unsupported harness keyword |
| Qwen3.8-27B | Transformers + bitsandbytes NF4 offload | NotImplementedError | 82.418 | 90.251 | — | — | 4.2729 | 4.3691 | 4.8818 | 56.6899 | First forward: meta tensor |
| Kanana-2-30B-A3B | Unsloth 4-bit | ValueError | — | 8.167 | — | — | 0.0079 | 0.0215 | 0.5341 | 1.8833 | Load: Unsloth CPU spill guard |
| Kanana-2-30B-A3B | Unsloth 4-bit, device map | ValueError | — | 5.991 | — | — | 0.0079 | 0.0215 | 0.5341 | 1.8856 | Load: Unsloth CPU spill guard |
| Kanana-2-30B-A3B | Transformers + bitsandbytes NF4 offload | RuntimeError | — | 87.242 | — | — | 7.1711 | 7.3594 | 7.8173 | 40.3702 | Load: CUDA OOM during expert conversion |

The control recorded loss 14.0394. Both large default Unsloth arms
reported 7.46 GB free and stopped when the loader placed weights on the CPU.
The Kanana device-map arm used limits of 7 GiB on the GPU and 50 GiB on the
CPU and also reached the guard. The Qwen device-map arm passed the
`llm_int8_enable_fp32_cpu_offload` keyword into Unsloth and failed with a
`TypeError`. The corrected invocation was used for Kanana. The failed Qwen
arm had no corrected repeat. The Transformers run for Qwen reached its first
forward and hit `Cannot copy out of meta tensor; no data!`. For Kanana, its
log records a 768.00 MiB allocation failure while combining tensors for
`model.layers.17.mlp.experts.gate_up_proj`. The JSON records the resulting
conversion exception.

### Completed Soup runs at the same window shape

| Model | Updates | Train s | Train tok/s | Allocated GiB | Reserved GiB | NVML GiB | Peak RSS GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8-27B | 16 | 411.03 | 159.44 | 4.6303 | 4.6816 | 5.1064 | 13.2412 |
| Kanana-2-30B-A3B, body LoRA | 16 | 203.074 | 322.72 | 1.214 | 1.3516 | 1.9052 | 19.1335 |
| Kanana-2-30B-A3B, head LoRA | 16 | 206.456 | 317.43 | 1.2523 | 1.3809 | 1.9677 | 19.2694 |

**Verdict: mixed.** Soup completed updates on both large checkpoints, the
Unsloth control completed, and every tested large comparator arm stopped
before an update.

Each comparator arm ran once. The device-map arm differs from Unsloth's
`offload_layers="auto"`, which remains unmeasured here. The runtime warned
that xFormers could not load and that Unsloth was imported after Transformers.
The harness imports Unsloth in the Transformers worker as well, and its
traceback shows patched loading code. The shape matches across stacks, while
the token workload, LoRA targets, training interval and software stacks
differ. The observed comparison supports a feasibility result for these
invocations. Large-model relative throughput is unmeasured. The harness
invocation was corrected before the Kanana arm. The original Qwen failure
remains the only measurement for its device-map configuration.

Measured by @kok-o.

Evidence: benchmarks/evidence/mbr-fine-tuning-stacks-rtx4060ti-2026-11-20/

7 of the 13 source files listed in its `SOURCES.md` are published there. The training cost table that starts with Qwen3.8-27B cannot be rechecked from this repository. The measurement code is not published with this record. Commands above that name the harness, launch scripts or original archives are shown for reference; those files are not published.
