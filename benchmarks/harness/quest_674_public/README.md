# Public QuEST comparison for Soup #674

This pair compares ordinary full-weight SFT and Soup's mixed QuEST route on
one RTX 3060. The execution checkout is Soup
`7a994fa790eba00464853816f976e72498da19ea` with Python 3.13,
PyTorch `2.11.0+cu128`, Transformers `5.16.1`, TRL `0.29.1`
and PEFT `0.20.0`.

The [feasibility record](../../quest-674-public-dolly-ultrachat.md) shows where
the recorded run stopped. The harness below scores only after both full
exports pass the training trace check.

## Frozen inputs

- Base and tokenizer: [LiteLlama-460M-1T](https://huggingface.co/ahxt/LiteLlama-460M-1T/tree/77b8a976440e7d1ea5a890eaf1e0175b1cac0078).
  Put the original config, generation config, tokenizer files and
  `pytorch_model.bin` in the same directory.
- Training: [Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a)
  (CC BY-SA 3.0). Use `databricks-dolly-15k.jsonl` in its published order.
- Evaluation: [UltraChat test_sft](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/commit/de4affe5a6e81509d805b555a6842b152a959825).
  Only the pinned test shard is needed.

The committed `manifest.json` contains source hashes, row identities, shifted
target counts and hashes of the complete token and mask files. The generator
writes those files locally. The two starting messages are the first adjacent
user/assistant pair for each panel row. Dolly's user message joins instruction
and nonempty context with a blank line. The first 64 valid training rows stay in
source order. For feasibility, use the longest 32 of those rows and preserve their
relative source order. The panel has 256 unique normalized prompts after
excluding train overlaps. The panel was committed before evaluating either final
artifact. Neither FINAL256 nor OASST256 is involved.

## Run locally

On Windows, start in a directory with enough free space for four full-weight
artifacts and use a Python environment with the pinned training dependencies
plus PyArrow and NumPy. In PowerShell, set the absolute paths for
`$py`, `$harness`, `$checkout`, `$sources`, `$base`, `$inputs` and
`$results`. Create the results directory before launching any arms.

```powershell
$env:PYTHONPATH = Join-Path $checkout 'src'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONFAULTHANDLER = '1'
$env:OMP_NUM_THREADS = '2'
$env:SOUP_DB_PATH = Join-Path $results 'experiment.sqlite'
& $py "$harness/freeze.py" --sources $sources --base $base --out $inputs
if ($LASTEXITCODE) { throw 'Input generation failed' }
$frozenHash = (Get-FileHash "$inputs/manifest.json").Hash.ToLowerInvariant()
$expected = '76faed2250e4ef0d3d6f7a38768e70d6cc6e6003df0694a7ebd74821bb9893da'
if ($frozenHash -ne $expected) { throw 'Frozen manifest differs' }

foreach ($arm in 'fp', 'quest') {
    $name = "smoke-$arm"
    $run = Join-Path $results $name
    & $py "$harness/guard.py" --logs "$results/logs" --name $name -- $py `
        "$harness/train.py" $arm smoke --base $base --inputs $inputs --out $run
    if ($LASTEXITCODE) { throw "Training failed for $name" }
    & $py "$harness/guard.py" --logs "$results/logs" --name "$name-reload" -- $py `
        "$harness/score.py" run $arm --run $run --inputs $inputs --smoke
    if ($LASTEXITCODE) { throw "Reload failed for $name" }
}
$fp = Get-Content -Raw "$results/smoke-fp/training.json" | ConvertFrom-Json
$quest = Get-Content -Raw "$results/smoke-quest/training.json" | ConvertFrom-Json
if ($fp.training_order_sha256 -ne $quest.training_order_sha256 -or
    $fp.target_tokens -ne $quest.target_tokens -or $fp.steps -ne $quest.steps) {
    throw 'The smoke training traces differ'
}
& "$harness/full_pair.ps1" -Python $py -Checkout $checkout -Inputs $inputs `
    -Base $base -Results $results
```

Both arms use seed 42, full-weight tuning, BF16 compute, fused AdamW,
a constant learning rate of 2e-5 and full gradient checkpointing. Full runs
use batch size one with no accumulation. The eight-step feasibility runs
accumulate four microbatches. The QuEST arm calibrates on the first 32 training
rows of its phase. An audited wrapper compares the actual training batches and
loss masks against the frozen rows. The final export releases completed
optimizer state and moves the model to CPU because stock Windows final
serialization failed in the earlier synthetic feasibility run.

Each artifact is reloaded in a fresh process. Feasibility reloads use a
training prompt only. The comparison uses the pooled difference in nats per
response target and a paired percentile bootstrap over conversations
(10,000 draws, seed 674). The upper endpoint must be at or below zero.
This interval describes the panel for one trained pair, with training
seed variation outside the scope.
