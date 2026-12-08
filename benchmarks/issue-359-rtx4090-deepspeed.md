# #359 — DPO LoRA on two RTX 4090s under DeepSpeed ZeRO-2 and ZeRO-3

**All six arms completed four optimizer updates on both ranks.** With the
Soup guard enabled, the raw LoRA AdamW groups went from `[120, 0]` to
`[120]` before they reached DeepSpeed. With the guard disabled, AdamW
still returned `[120, 0]`. DeepSpeed had reduced it to one group by the
time `LambdaLR` was created, so both guard-disabled arms also completed.
Each ZeRO stage produced byte-identical LoRA weights with the guard on and
off. The historical scheduler exception did not reproduce on this stack.
[Issue #359](https://github.com/MakazhanAlpamys/Soup/issues/359) ·
[STEP 20](gate-h100-validation.md#step-20--77-the-multi-gpu-matrix-and-the-entry-point-that-never-worked)

## Environment and run commands

- Soup `10eb243ff8c002f648c4b5e30ed58e0ac668dd13` · Linux x86-64 · two
  RTX 4090 cards, 24 GiB each, compute capability 8.9 · NVIDIA driver
  565.57.01 · PCIe `PIX` topology. Both ranks completed BF16 CUDA math
  and a two-rank NCCL all-reduce with result 3. CUDA peer access reported
  false. [Machine-readable preflight](evidence/issue359-rtx4090/measurements.json)
- Python 3.11.15 · PyTorch 2.13.0+cu126 (CUDA 12.6 build) · DeepSpeed
  0.19.4 · Accelerate 1.15.0 · NCCL 2.29.3 · Transformers 5.17.0 ·
  TRL 0.29.1 · PEFT 0.21.2. The tested PyTorch scheduler has strict zip
  enabled. [Installed package inventory](evidence/issue359-rtx4090/dependencies.txt)
- `HuggingFaceTB/SmolLM2-135M-Instruct` revision
  `12fd25f77366fa6b3b4b768ec3050bf629380bac`, local offline snapshot.
  Both DPO arms used the same eight text preference rows, rank-16 LoRA
  on `q_proj` and `v_proj`, and no quantization. The full-fine-tuning
  controls used Soup's SFT path with rank 0 and the chosen responses in
  ChatML. Each arm used one epoch, batch size 1 per rank, no gradient
  accumulation beyond one microbatch, max length 128, seed and data seed
  1234, AdamW with weight decay 0.01, and linear scheduling from 0.0002.
  [DPO fixture](evidence/issue359-rtx4090/dpo.jsonl) ·
  [SFT fixture](evidence/issue359-rtx4090/sft.jsonl) ·
  [Exact configurations with portable paths](evidence/issue359-rtx4090/configs.json)

Place the model snapshot at `./base` and the two fixtures at
`./inputs/dpo.jsonl` and `./inputs/sft.jsonl`. Save the observer as
`./probe/sitecustomize.py`. Its guard-off case skips only
`attach_empty_param_group_guard` in the DPO trainer. The same observer
records optimizer creation, the scheduler input and first step, and
DeepSpeed stage and world size for both ranks.
[Observer source](evidence/issue359-rtx4090/observer.md)

```bash
# Use the pinned Soup checkout installed in the active Python environment.
# CONFIGS points to the configs.json linked above.
python - "$CONFIGS" <<'PY'
import json
import sys
from pathlib import Path

for case, config in json.loads(Path(sys.argv[1]).read_text()).items():
    Path(f"{case}.yaml").write_text(json.dumps(config, indent=2) + "\n")
PY

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/probe${PYTHONPATH:+:$PYTHONPATH}"
for stage in zero2 zero3; do
  for arm in guard-on guard-off full-ft; do
    case_name="$stage-$arm"
    mkdir -p "records/$case_name"
    export SOUP359_EVIDENCE_DIR="$PWD/records/$case_name"
    export SOUP359_GUARD=on
    if [ "$arm" = guard-off ]; then export SOUP359_GUARD=off; fi
    python -m soup_cli.cli train --yes --config "$case_name.yaml" --gpus 2 --deepspeed "$stage"
  done
done
```

The tested command used absolute paths and an independent output directory
for each attempt. Soup auto-reexeced through `accelerate launch
--num_processes 2 --module soup_cli.cli train` with the same config,
`--deepspeed`, `--yes`, and `--no-reexec`.

## Optimizer and training results

Counts are the lengths of the group `params` lists. Each row was observed
on both ranks. ZeRO-3 keeps partition storage separately and temporarily
attaches the FP32 partition to each optimizer group during its step, so
`[0]` is one group between steps and `[0, 0]` is two. In every arm the
scheduler's `base_lrs` length matched the count of groups, and both ranks
completed the first scheduler step. [Per-rank traces](evidence/issue359-rtx4090/optimizer-ranks.jsonl) ·
[ZeRO-3 optimizer step](https://github.com/deepspeedai/DeepSpeed/blob/v0.19.4/deepspeed/runtime/zero/stage3.py#L1159-L1178)

| Arm | Raw AdamW groups before and after the guard decision | Optimizer groups entering scheduler | `base_lrs` count | Steps | Exit |
| --- | --- | --- | ---: | ---: | ---: |
| ZeRO-2 DPO guard on | `[120, 0] → [120]` | `[1]` | 1 | 4 | 0 |
| ZeRO-2 DPO guard off | `[120, 0] → [120, 0]` | `[1]` | 1 | 4 | 0 |
| ZeRO-2 SFT full fine-tune | `[211, 61] → [211, 61]` | `[1, 1]` | 2 | 4 | 0 |
| ZeRO-3 DPO guard on | `[120, 0] → [120]` | `[0]` | 1 | 4 | 0 |
| ZeRO-3 DPO guard off | `[120, 0] → [120, 0]` | `[0]` | 1 | 4 | 0 |
| ZeRO-3 SFT full fine-tune | `[211, 61] → [211, 61]` | `[0, 0]` | 2 | 4 | 0 |

| Arm | Step 1 loss | Step 2 loss | Step 3 loss | Step 4 loss |
| --- | ---: | ---: | ---: | ---: |
| ZeRO-2 DPO, both guard settings | 0.691406250 | 0.691406250 | 0.703125000 | 0.703125000 |
| ZeRO-2 full fine-tune | 1.673034430 | 1.788466215 | 0.782977521 | 0.985803485 |
| ZeRO-3 DPO, both guard settings | 0.691406250 | 0.691406250 | 0.703125000 | 0.708984375 |
| ZeRO-3 full fine-tune | 1.673034430 | 1.788466215 | 0.782977521 | 0.983932257 |

All four DPO arms saved `adapter_config.json`,
`adapter_model.safetensors` (1,859,016 bytes) and `tokenizer.json`.
The full-fine-tuning arms saved `model.safetensors`, `config.json` and
`tokenizer.json`. The two guard-on adapters each had 60 finite, nonzero
LoRA B matrices. Fresh CPU processes loaded each adapter on the same
snapshot. The maximum absolute logit changes versus that base were
0.146820068 for ZeRO-2 and 0.146672249 for ZeRO-3. Guard-off weight
SHA-256 matched its corresponding guard-on weight file in each stage.
[File sizes, hashes, exact per-step losses and reload evidence](evidence/issue359-rtx4090/measurements.json)

## Why the historical exception did not reproduce

On this Transformers 5.17.0 path, the DeepSpeed bridge returns no
scheduler for the user-created AdamW, and `Trainer` calls
`create_scheduler` after `accelerator.prepare` has wrapped the optimizer.
The 4.57.6 integration used in STEP 20 created the scheduler earlier, in
`deepspeed_optim_sched` for the same kind of optimizer. The guard-off rank
traces show that the one-group optimizer was already in place when the
current scheduler read it. This run covers the pinned modern stack on this
workload. STEP 20 remains the record of the historical failure.
[Transformers 5.17.0 Trainer](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/trainer.py#L1666-L1706) ·
[Transformers 4.57.6 DeepSpeed bridge](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/integrations/deepspeed.py#L391-L415)

## Failed or interrupted attempts

The initial dependency installation timed out fetching
`nvidia-cusparselt-cu12` from the NVIDIA package host. The replacement used
PyPI for dependencies and kept the official PyTorch wheel pinned.
[Full install log](evidence/issue359-rtx4090/install-attempt-1.log)

The direct wheel URL selected by the index resolved to the R2 download
host, whose connection timed out from this instance. The same wheel was
downloaded from `download.pytorch.org` and verified against the SHA-256 in
the official index before installation.
[Full install log](evidence/issue359-rtx4090/install-attempt-2.log)

The environment consistency check found that the built DeepSpeed wheel
required `nvidia-ml-py`. Installing `nvidia-ml-py==13.615.71` made the
check pass for all 83 installed packages.
[Full install log](evidence/issue359-rtx4090/install-attempt-3.log)

The first ZeRO-2 guard-on launch stopped at Soup's interactive start
prompt before Accelerate launched and produced no optimizer trace.
The six measured runs used `--yes`.
[Full interrupted training log](evidence/issue359-rtx4090/interrupted-train.log)
