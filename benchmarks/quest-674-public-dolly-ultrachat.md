# QuEST #674: public Dolly feasibility result

The eight-update feasibility pair passed on an RTX 3060. The ordinary SFT
control also completed its 64-update run. The full mixed QuEST arm ran out of
GPU memory in backward after one completed update on the retry. This run
produced no paired held-out NLL or parity decision.

## Frozen protocol

The training data is 64 Dolly 15K conversations, and the held-out panel is 256
UltraChat test SFT conversations. The [manifest](harness/quest_674_public/manifest.json)
was committed in `8634b98b15552f8433d264106976cf1244d0a006` before scoring.
Its SHA-256 is `76faed2250e4ef0d3d6f7a38768e70d6cc6e6003df0694a7ebd74821bb9893da`.
The base is the pinned LiteLlama-460M-1T revision in the manifest. No held-out
scores were computed. FINAL256 and OASST256 were outside this experiment.

Both arms use Soup `7a994fa790eba00464853816f976e72498da19ea` on Windows with
PyTorch `2.11.0+cu128`, Transformers `5.16.1`, TRL `0.29.1` and PEFT
`0.20.0`. The table records individual processes with batch size one, fused
AdamW, BF16 compute, full-weight tuning, gradient checkpointing, seed 42, and
the same response-only loss. Only the QuEST arm enables the mixed fake-quant
route. Its calibration uses the selected phase's first 32 training rows.

## Measurements

| Arm | Updates completed | Response targets | Training time | Peak allocated CUDA memory |
|---|---:|---:|---:|---:|
| FP feasibility | 8 | 3,159 | 9.33 s | 7.80 GiB |
| QuEST feasibility | 8 | 3,159 | 41.18 s | 7.91 GiB |
| FP full | 64 | 4,187 | 17.85 s | 6.90 GiB |
| QuEST full retry | 1 | — | — | — |

The feasibility pair used gradient accumulation of four. The full runs used
no accumulation. Both feasibility training traces had the same SHA-256 of
the actual ordered token IDs and label masks. Each exported artifact reloaded
in a fresh process and gave finite logits on one training example with 229
response targets. The QuEST loader verified 161 A4 and seven A16 modules.
Both feasibility exports and the full FP export used the included final CPU
export wrapper. The earlier synthetic preflight failed during stock Windows
serialization. No production code is changed by the wrapper.

On December 1 the first full QuEST attempt logged 52 of 64 updates before
the captured log ended without a final artifact or an OOM diagnostic. On
December 10 the same frozen inputs and training settings produced the first
update, then backward requested another 198.00 MiB and raised CUDA OOM.
PyTorch's error reported 3.88 GiB free, 6.80 GiB allocated and 271.80 MiB
reserved but unallocated. These are driver/allocator diagnostics from the
failure, not peak memory or evidence of its cause. No full QuEST artifact
was produced. The stop left the full FP artifact unscored.

The [structured record](harness/quest_674_public/feasibility-result.json)
contains the training receipts, log digests and the exact OOM quantities.
The [reproduction guide](harness/quest_674_public/README.md) runs each arm in
a fresh process and verifies the freeze, final export and training trace.
The fixed gate is an upper 95% paired bootstrap bound at or below zero for
QuEST minus FP response NLL. It remains unevaluated. The measurements cover
one configuration and one GPU.
