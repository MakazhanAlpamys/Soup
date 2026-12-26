# Unified routing-replay MBR and native expert loading on RTX 4060 Ti

**Measured 2026-11-20.** Can a combined layer-to-layer (L2L) stack run large NF4
models on an 8 GB GPU, and what changes in throughput, memory and numerical
agreement when it uses FP8 boundary storage?

## 1. Setup

- Rented RTX 4060 Ti 8 GB (Linux, NVMe), 8188 MiB reported by NVIDIA,
  compute capability 8.9 and 62 GiB of host RAM. NVIDIA driver 610.57.04,
  CUDA 12.4, Python 3.11.11, PyTorch 2.6.0+cu124,
  Transformers 5.23.0, PEFT 0.22.0, bitsandbytes 0.50.2 and Triton 3.2.0.
  The FP8 run log identifies an Intel Core i9-12900 host. The Linux release was unrecorded.
- Kanana uses `kakaocorp/kanana-2-30b-a3b-base-2601` at `0d31365a`, NF4
  per-expert shards without double quantization, BF16 compute and rank-4 LoRA on
  `q_b_proj`, `kv_b_proj` and `o_proj` for the step benchmarks. The reference runs
  L2L per microbatch. The unified arm combines routed-expert batching across
  microbatches (MBR), one-microbatch non-expert recompute, window-local reuse of
  NF4 decodes, release of the large head/embedding buffer during decoder work,
  and chunked cross-entropy. The main Kanana configuration uses a 3.5 GiB host
  expert cache, four native I/O workers, eight ring slots, two device slots,
  cross-layer prefetch, CUDA NF4 decode and batch-invariant Triton GEMM.
- Dense/hybrid `Qwen/Qwen3.8-27B` at `37561816` uses NF4 without double
  quantization, BF16 compute and rank-4 LoRA on `q_proj`, `k_proj`, `v_proj`,
  `o_proj`, `in_proj_qkv` and `out_proj` for the step benchmarks. It uses a
  256-token head chunk and PyTorch's Gated DeltaNet convolution fallback.
- L2L (`training.l2l`), routing-replay MBR
  (`training.l2l_route_preserving_mbr`, `training.l2l_mbr_group_size`), the
  native reader (`training.stream_expert_loader: cpp_async_2slot`),
  batch-invariant GEMM (`training.stream_expert_gemm: batch_invariant`),
  the routing oracle (`training.l2l_routing_oracle`) and block-64 FP8
  boundary storage (`training.l2l_activation_codec: fp8_e4m3_block64`)
  are pending on main. The decoupled backward step API is also pending.
  The harness drove the measured combination directly. Main exposes the
  chunked head through `training.stream_loss_chunk`.

## 2. Commands and method

These harnesses are not published with this record. The shell runner
documents the baseline configuration. It uses a different arm order and
default host-cache size from some captured trials, so the matrices below use
the recorded per-run settings. The stage scripts and complete shell history
for the rented sessions were unavailable.

```bash
benchmarks/harness/run_p3_unified_go_4060ti.sh
benchmarks/harness/p3_unified_go_bench.py
benchmarks/harness/p3_gpu_head_vram_check.py
benchmarks/harness/p3_agentic_sft_eval.py
```

The step harness times forward, backward, clipping and AdamW. Shape gives
microbatches per optimizer window × tokens per microbatch. The tables use the
JSON's wall time and throughput. Memory columns distinguish PyTorch allocated
and reserved peaks from driver-reported NVML memory. The first suite recorded
NVML snapshots. Subsequent suites polled every 20 ms. A later arm within a
process can inherit a peak established by an earlier arm. End RSS and polled
peak RSS are shown separately where recorded. Bit comparisons report loss,
LoRA gradient and adapter maps against the recorded reference. For isolated
codec trials the harness saves and loads those references with
`--save-ref` and `--compare-ref`.

## 3. BF16 boundary storage

| Shape and trial | Arm (run order) | Status | Wall s | tok/s | Allocated GiB | Reserved GiB | NVML GiB | End RSS GiB | Loss/grad/adapter bits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tiny CUDA 8 × 32 | L2L reference (1) | ok | 0.8323 | 307.5814 | 0.0632 | 0.0645 | 0.64739990234375 (snapshot) | 1.807 | ref |
| Tiny CUDA 8 × 32 | Unified, full head (2) | ok | 0.2555 | 1001.8735 | 0.0639 | 0.0645 | 0.64739990234375 (snapshot) | 1.809 | yes/yes/yes |
| Tiny CUDA 8 × 32 | Unified (3) | ok | 0.272 | 941.1524 | 0.0639 | 0.0645 | 0.64739990234375 (snapshot) | 1.8131 | no/yes/yes |
| Kanana 1 × 64 | L2L reference (1) | ok | 10.7851 | 5.9341 | 0.7133 | 0.7871 | 1.374 | 7.3958 | ref |
| Kanana 1 × 64 | L2L reference (2) | ok | 10.4235 | 6.14 | 0.7445 | 1.2754 | 1.8622 | 10.8011 | yes/yes/yes |
| Kanana 1 × 512 | L2L reference (1) | ok | 15.3138 | 33.4338 | 1.3628 | 1.5684 | 2.1552 | 7.4496 | ref |
| Kanana 1 × 512 | L2L reference (2) | ok | 15.3639 | 33.3249 | 1.394 | 1.7246 | 2.3115 | 9.4766 | yes/yes/yes |
| Kanana 4 × 64, 3 updates | L2L reference (1) | ok | 126.8375 | 6.055 | 0.7674 | 0.8105 | 1.3974 | 7.4069 | ref |
| Kanana 4 × 64, 3 updates | Unified (2) | ok | 29.1036 | 26.3885 | 0.7807 | 0.8203 | 1.4072 | 7.5151 | yes/yes/yes |
| Kanana 8 × 64 | L2L reference (1) | ok | 93.2255 | 5.4921 | 0.7524 | 0.8164 | 1.40325927734375 (snapshot) | 7.3961 | ref |
| Kanana 8 × 64 | Unified, full head (2) | ok | 11.981 | 42.7344 | 0.7688 | 0.8457 | 0.89739990234375 (snapshot) | 7.4981 | yes/yes/yes |
| Kanana 8 × 64 | Unified (3) | ok | 12.1039 | 42.3003 | 0.77 | 0.8438 | 0.89349365234375 (snapshot) | 7.5228 | yes/yes/yes |
| Kanana 64 × 64, ABBA + queue control | Synchronous MBR + window cache (1) | ok | 41.1158 | 99.6211 | 1.5141 | 1.6445 | 2.23138427734375 (snapshot) | 8.1197 | ref |
| Kanana 64 × 64, ABBA + queue control | Unified (2) | ok | 37.2492 | 109.9622 | 1.273 | 2.1348 | 1.35833740234375 (snapshot) | 8.2431 | yes/yes/yes |
| Kanana 64 × 64, ABBA + queue control | Unified (3) | ok | 37.2396 | 109.9904 | 0.8277 | 1.2617 | 1.35833740234375 (snapshot) | 8.2512 | yes/yes/yes |
| Kanana 64 × 64, ABBA + queue control | Synchronous MBR + window cache (4) | ok | 40.8049 | 100.38 | 1.5163 | 1.7559 | 2.34271240234375 (snapshot) | 10.5334 | yes/yes/yes |
| Kanana 64 × 64, ABBA + queue control | Unified, one I/O worker, no cross-layer prefetch (5) | ok | 40.4187 | 101.3392 | 0.8277 | 1.7559 | 1.35638427734375 (snapshot) | 10.4386 | yes/yes/yes |
| Kanana 64 × 64, cache ablation | Standard MBR (1) | ok | 40.7434 | 100.5315 | 3.7396 | 3.8184 | 4.4052 | 8.1464 | ref |
| Kanana 64 × 64, cache ablation | Synchronous MBR + window cache (2) | ok | 39.7252 | 103.1084 | 1.5094 | 3.8184 | 4.4052 | 10.6713 | yes/yes/yes |
| Kanana 64 × 64, cache ablation | Unified (3) | ok | 37.3881 | 109.5536 | 0.8225 | 3.8184 | 4.4052 | 10.6229 | yes/yes/yes |
| Kanana 64 × 512, initial | Synchronous MBR + window cache (1) | oom | — | — | 6.6803 | — | 7.67279052734375 (snapshot) | — | — |
| Kanana 64 × 512, initial | Unified (2) | ok | 52.5542 | 623.5088 | 2.6043 | 7.0742 | 6.71380615234375 (snapshot) | 13.4883 | ref |
| Kanana 64 × 512, initial | Unified (3) | ok | 52.6059 | 622.8956 | 2.6081 | 6.6055 | 6.68450927734375 (snapshot) | 13.5572 | yes/yes/yes |
| Kanana 64 × 512, clean rerun | Unified (1) | ok | 52.5845 | 623.1491 | 2.6045 | 6.0703 | 6.66888427734375 (snapshot) | 13.4612 | ref |
| Kanana 64 × 512, default allocator | Unified (1) | ok | 51.6884 | 633.9533 | 2.604 | 6.1465 | 6.7451 | 13.5068 | ref |
| Kanana 64 × 512, expandable segments | Unified (1) | ok | 51.771 | 632.9418 | 2.6007 | 3.1016 | 3.7001 | 13.5167 | ref |
| Kanana 64 × 512, expandable segments | Unified (2) | ok | 51.7985 | 632.6057 | 2.6007 | 3.1016 | 3.7001 | 13.598 | yes/yes/yes |

The large synchronous Kanana arm failed on a 248 MiB CUDA allocation. The
expandable-segments measurements supersede the initial snapshots as peak
evidence. Only the allocator trials at the same shape and harness revision
compare default and expandable-segments peaks directly. The two successful
expandable-segments repeats agree bitwise with each other. The three-update
Kanana trial agrees bitwise with its L2L reference. The tiny CUDA chunked-head
row has a loss-bit difference although the gradient and adapter maps agree.

## 4. FP8 boundary storage and routing replay

### Kanana and tiny CUDA control

| File prefix / row | Shape | Updates | Arm | Wall s | tok/s | Allocated GiB | Reserved GiB | NVML GiB | Peak RSS GiB | Activation MiB | Oracle MiB | Gate drift | Loss/grad/adapter bits | Grad rel L2 | Min grad cosine |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00a / 1 | Tiny 4 × 32 | 1 | Unified, BF16 | 0.5643 | 226.8346 | 0.0634 | 0.0801 | 0.663 | 1.8175 | 0.094 | 0.0 | 0.0 | ref | — | — |
| 00b / 1 | Tiny 4 × 32 | 1 | L2L reference, FP8 + oracle | 0.2621 | 488.3468 | 0.0632 | 0.0801 | 0.663 | 1.7191 | 0.05 | 0.004 | 0.0 | no/no/no | 0.04316937785507964 | 0.9978027783747474 |
| 00b / 2 | Tiny 4 × 32 | 1 | Unified, block-64 FP8 + oracle | 0.1415 | 904.7844 | 0.0633 | 0.0801 | 0.663 | 1.7767 | 0.05 | 0.004 | 0.0 | yes/no/no | 0.04316937785507964 | 0.9978027783747474 |
| 00b / 3 | Tiny 4 × 32 | 1 | Unified, block-64 FP8 | 0.1476 | 867.304 | 0.0634 | 0.0801 | 0.663 | 1.7777 | 0.05 | 0.0 | 0.026250120252370834 | yes/no/no | 0.0834281994584598 | 0.9959496002231435 |
| 00b / 4 | Tiny 4 × 32 | 1 | Unified, per-row FP8 + oracle | 0.1387 | 923.0803 | 0.0636 | 0.0801 | 0.663 | 1.7781 | 0.048 | 0.004 | 0.0 | yes/no/no | 0.04407446366742711 | 0.9980024092178621 |
| 01a / 1 | 64 × 64 | 1 | Unified, BF16 | 37.1035 | 110.3938 | 0.8225 | 0.8828 | 1.4677 | 27.7441 | 768.0 | 0.0 | 0.0 | ref | — | — |
| 01b / 1 | 64 × 64 | 1 | Unified, block-64 FP8 + oracle | 35.5356 | 115.2648 | 0.8024 | 0.8672 | 1.454 | 7.8554 | 408.0 | 7.344 | 0.0 | yes/no/no | 0.021107805152044395 | 0.9925471782153972 |
| 01c / 1 | 64 × 64 | 1 | Unified, per-row FP8 + oracle | 35.2971 | 116.0436 | 0.8024 | 0.8672 | 1.454 | 7.7754 | 384.75 | 7.344 | 0.0 | yes/no/no | 0.0237458628745313 | 0.9923590460189333 |
| 01d / 1 | 64 × 64 | 1 | Unified, block-64 FP8 | 38.0458 | 107.6596 | 0.8225 | 0.8828 | 1.4677 | 7.8233 | 408.0 | 0.0 | 0.011118615977466106 | yes/no/no | 0.021242875330897488 | 0.9925470765608946 |
| 02a / 1 | 64 × 512 | 1 | Unified, BF16 | 53.1578 | 616.4288 | 2.6007 | 3.1016 | 3.7001 | 13.5114 | 6144.0 | 0.0 | 0.0 | ref | — | — |
| 02b / 1 | 64 × 512 | 1 | Unified, block-64 FP8 + oracle | 51.9569 | 630.6761 | 2.5048 | 2.9746 | 3.5673 | 10.8885 | 3264.0 | 58.75 | 0.0 | yes/no/no | 0.01393289086804361 | 0.9947077793796391 |
| 02c / 1 | 64 × 512 | 1 | Unified, block-64 FP8 + oracle | 52.0071 | 630.0673 | 2.5048 | 2.9746 | 3.5673 | 10.8834 | 3264.0 | 58.75 | 0.0 | yes/no/no | 0.01393289086804361 | 0.9947077793796391 |
| 03a / 1 | 8 × 512 | 3 | Unified, BF16 | 38.8287 | 316.4666 | 1.1238 | 1.3398 | 1.9267 | 8.1688 | 768.0 | 0.0 | 0.0 | ref | — | — |
| 03b / 1 | 8 × 512 | 3 | Unified, block-64 FP8 + oracle | 39.1223 | 314.0921 | 1.1044 | 1.3223 | 1.9091 | 7.8542 | 408.0 | 7.344 | 0.0 | no/no/no | 0.03464620219530676 | 0.9706579495862323 |

The reported gradient screen uses relative L2 ≤ 0.05 and minimum cosine ≥
0.99. The two long-window Kanana FP8 repeats meet it with zero gate-weight
drift and matching result hashes. The tiny block-64 run without the oracle
misses the relative-L2 threshold. The three-update Kanana trial misses the
minimum-cosine threshold. The short BF16 row's RSS includes sharding.
Each tiny FP8 bundle used a single process for its listed arms. The real-model
codec files record separate invocations.

### Dense Qwen3.8-27B

| File prefix / row | Shape | Updates | Arm | Wall s | tok/s | Allocated GiB | Reserved GiB | NVML GiB | Peak RSS GiB | Activation MiB | Oracle MiB | Gate drift | Loss/grad/adapter bits | Grad rel L2 | Min grad cosine |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01a / 1 | 1 × 64 | 1 | L2L reference | 34.7577 | 1.8413 | 3.2431 | 3.3711 | 4.2314 | 10.8914 | 40.0 | 0.0 | 0.0 | ref | — | — |
| 01a / 2 | 1 × 64 | 1 | Unified, BF16 | 8.4287 | 7.5931 | 3.1511 | 3.3711 | 4.2314 | 11.0394 | 40.0 | 0.0 | 0.0 | yes/yes/yes | 0.0 | 1.0 |
| 01b / 1 | 1 × 512 | 1 | L2L reference | 14.3103 | 35.7784 | 4.3755 | 4.834 | 5.6943 | 11.1962 | 320.0 | 0.0 | 0.0 | ref | — | — |
| 01b / 2 | 1 × 512 | 1 | Unified, BF16 | 8.4313 | 60.726 | 6.6434 | 6.7754 | 7.6357 | 11.3408 | 320.0 | 0.0 | 0.0 | no/yes/yes | 0.0 | 1.0 |
| 01c / 1 | 16 × 64 | 1 | L2L reference | 24.9544 | 41.0348 | 3.2522 | 3.373 | 4.2353 | 11.7186 | 640.0 | 0.0 | 0.0 | ref | — | — |
| 01d / 1 | 16 × 64 | 1 | Unified, BF16 | 25.0992 | 40.7981 | 3.1603 | 3.2129 | 3.8154 | 11.7861 | 640.0 | 0.0 | 0.0 | yes/no/no | 0.003730620217254333 | 0.9995690218073061 |
| 01e / 1 | 16 × 64 | 1 | Unified, block-64 FP8 | 25.2718 | 40.5195 | 3.1603 | 3.2129 | 3.8134 | 11.3604 | 340.0 | 0.0 | 0.0 | no/no/no | 0.019582453787131884 | 0.9971982500525831 |
| 01f / 1 | 64 × 64 | 1 | Unified, BF16 | 79.288 | 51.6598 | 3.1897 | 3.2441 | 3.8525 | 14.6906 | 2560.0 | 0.0 | 0.0 | ref | — | — |
| 01g / 1 | 64 × 64 | 1 | Unified, block-64 FP8 | 79.4478 | 51.5559 | 3.1897 | 3.2441 | 3.8486 | 12.9494 | 1360.0 | 0.0 | 0.0 | no/no/no | 0.009034178131371317 | 0.9984041258004496 |
| 01h / 1 | 64 × 512 | 1 | Unified, BF16 | 164.1115 | 199.6691 | 4.014 | 4.3145 | 4.9775 | 42.7402 | 20480.0 | 0.0 | 0.0 | ref | — | — |
| 01i / 1 | 64 × 512 | 1 | Unified, block-64 FP8 | 164.0603 | 199.7315 | 4.014 | 4.3145 | 4.9482 | 27.8587 | 10880.0 | 0.0 | 0.0 | yes/no/no | 0.0058303637673251555 | 0.9978320071898822 |

These dense FP8 rows use no routing oracle. For the long window, both
boundary formats report the same allocated and reserved peaks, while FP8
lowers host RSS and leaves throughput close to the BF16 observation. Short
rows include differences in training maps even with BF16 boundary storage.

## 5. Chunked head capacity control

The isolated head probe uses BF16, hidden size 7168,
vocabulary 129280, 256-token chunks and expandable
segments. This is a synthetic head of DeepSeek-V3 dimensions.

| Tokens | Head | Status | Wall s | Allocated GiB | Reserved GiB | NVML GiB | Hidden-grad bit equal | Max hidden-grad difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | full | ok | 0.1669 | 2.749 | 2.8926 | 3.454 | — | — |
| 512 | chunked | ok | 0.3518 | 2.1721 | 2.1895 | 2.7509 | yes | 0.0 |
| 1024 | full | ok | 0.1153 | 3.7735 | 4.0449 | 4.6064 | — | — |
| 1024 | chunked | ok | 0.1525 | 2.1858 | 2.3262 | 2.8876 | no | 0.000001430511474609375 |
| 2048 | full | ok | 0.2267 | 5.7598 | 6.291 | 6.8525 | — | — |
| 2048 | chunked | ok | 0.3069 | 2.2132 | 2.2676 | 2.829 | no | 9.5367431640625E-7 |
| 4096 | full | oom | — | 5.7881 | 6.8184 | 7.3798 | — | — |
| 4096 | chunked | ok | 0.6198 | 2.2679 | 2.3066 | 2.8681 | — | — |

The chunked head completes at 4096 tokens. At the smaller shapes the
full head is faster, and the hidden gradients differ at 1024 and 2048 tokens.

## 6. Tool-calling SFT

Both models use NF4 with BF16 compute, block-64 FP8 boundary storage, rank-16
LoRA and 16 microbatches of 256 tokens. Kanana also uses the routing oracle.
The head-LoRA arms add adapters to the embedding and output head. Train wall
time excludes the before/after evaluations. The held-out evaluator scores
response-only tokens on 32 examples per model. The generation evaluator uses
16 greedy prompts and scores XML framing, JSON structure and exact tool-call
matches. The harness used compact single-turn tasks based on
`NousResearch/hermes-function-calling-v1`. The corrected Qwen run logged
416 of 416 unique tasks fitting the 256-token window (from an unpublished log).

| Run | Updates | LR | Head LR | Window tokens (total) | Target tokens (total) | Train s | Train tok/s | Allocated GiB | Reserved GiB | NVML GiB | Peak RSS GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8-27B | 16 | 0.0005 | — | 65536 | 7743 | 411.03 | 159.44 | 4.6303 | 4.6816 | 5.1064 | 13.2412 |
| Kanana, body LoRA | 16 | 0.0005 | — | 65536 | 7540 | 203.074 | 322.72 | 1.214 | 1.3516 | 1.9052 | 19.1335 |
| Kanana, head LoRA | 20 | 0.0005 | — | 81920 | 9426 | 256.124 | 319.84 | 1.2523 | 1.3809 | 1.9677 | 19.191 |
| Kanana, head LoRA, 30 updates | 30 | 0.0008 | — | 122880 | 14137 | 388.045 | 316.66 | 1.2523 | 1.3809 | 1.9677 | 19.2681 |
| Kanana, head LoRA, separate head learning rate | 16 | 0.0008 | 0.01 | 65536 | 7540 | 206.456 | 317.43 | 1.2523 | 1.3809 | 1.9677 | 19.2694 |

| Run | Response PPL | Response token acc % | Valid XML % | Valid JSON schema % | Exact action match % |
| --- | --- | --- | --- | --- | --- |
| Qwen3.8-27B | 1.4513 → 1.0 | 93.36 → 100.0 | 50.0 → 100.0 | 50.0 → 100.0 | 50.0 → 100.0 |
| Kanana, body LoRA | 7.9998 → 1.5735 | 79.51 → 93.21 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| Kanana, head LoRA | 8.0332 → 1.0765 | 77.6 → 96.6 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| Kanana, head LoRA, 30 updates | 8.0332 → 1.0474 | 77.6 → 96.71 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| Kanana, head LoRA, separate head learning rate | 8.0332 → 1.0014 | 77.6 → 100.0 | 0.0 → 87.5 | 0.0 → 81.25 | 0.0 → 62.5 |

The published SFT rows supersede a filtering pilot in which too few examples
fit the context. The dataset was then compacted. The Kanana arms with shared
learning rates and the body-only run are retained: each scored 0.0% on
generation exact match after SFT. The separate head learning rate changed
that outcome. The SFT JSON files are listed by digest because they also hold
run accounting and free-form samples.

**Verdict: mixed.** Both models completed long-window steps with the
unified stack. FP8 lowered host memory use, and gradient agreement and tool
generation depended on the arm.

One card and short training windows limit conclusions about repeatability,
convergence and other hosts. The precision screen is local to these
comparisons. Tool generation covers compact single-turn tasks and different
starting checkpoints. The head-only control measures head capacity.

Measured by @kok-o.

Evidence: benchmarks/evidence/mbr-unified-rtx4060ti-2026-11-20/

32 of the 43 source files listed in its `SOURCES.md` are published there. The training cost and response quality tables that start with Qwen3.8-27B cannot be rechecked in full from this repository. The measurement code is not published with this record. Commands above that name the harness, launch scripts or original archives are shown for reference; those files are not published.
