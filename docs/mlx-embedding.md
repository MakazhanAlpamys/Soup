# Native MLX embedding fine-tuning

`backend: mlx` with `task: embedding` trains a dense, absolute-position
BERT-compatible encoder on Apple Silicon. The base stays frozen; query and value
projections receive LoRA adapters. Install `soup-cli[mlx]`; a local JSONL/JSON/CSV
run needs neither `[train]` nor PyTorch. Other encoder families, relative positions,
quantized bases and full fine-tuning are outside this initial slice.

```yaml
base: intfloat/e5-small-v2
backend: mlx
task: embedding
output: ./output_embedding
data:
  train: ./pairs.jsonl
  format: embedding
  max_length: 128
  val_split: 0.1
training:
  quantization: none
  rewind_log: false
  epochs: 2
  batch_size: 4
  gradient_accumulation_steps: 2
  seed: 42
  data_seed: 42
  lr: 0.00002
  embedding_loss: contrastive
  embedding_pooling: mean
  lora:
    r: 8
    alpha: 16
    dropout: 0.05
```

```bash
soup train --config soup.yaml
```

Each row contains nonblank `anchor` and `positive` strings. A `negative` is
present only when it is a nonblank string. Complete train and validation splits
are checked independently before tokenization or model loading: every row must
have a negative, or none may have one. A partial mix reports the split and both
counts. Missing, null, empty and whitespace-only values count as absent.

The existing `training.embedding_loss` selects the objective:

- `contrastive`: row-wise cross-entropy on `anchor @ positive.T / temperature`,
  with diagonal positive targets. Each microbatch has its own negative pool.
- `triplet`: mean squared-distance hinge with `embedding_margin`. If training has
  no negatives, a warning announces the existing contrastive fallback. A triplet
  training split can have a validation split without negatives; that validation
  uses contrastive loss.
- `cosine`: mean `1 - dot(anchor, positive)`; supplied negatives do not change it.

All three objectives use L2-normalized vectors. Pooling is `mean`, `cls` or
`last`, using real token masks. Only fast, right-padding BERT-compatible
tokenizers with a pad token are supported. `data.max_length` truncates inputs
and must fit the base's position embeddings. E5's `query: ` and `passage: `
prefixes are the caller's responsibility; Soup never inserts them implicitly.

## Batches, updates and evaluation

Contrastive microbatches need at least two rows. Training caps an oversized
contrastive batch at the training size and drops a short final batch, matching
the Transformers embedding path. `auto` chooses two for contrastive or validation
fallback, otherwise one; it is a legal minimum, not a memory search.
Triplet/cosine training retain short tails. Accumulation weights each microbatch
mean by its contributing row count, then clips the global gradient once and
performs one optimizer update, including the final partial accumulation window.
It does not enlarge contrastive negative pools.

The microbatch budget is `epochs * batches_per_epoch`; the existing integer
`epochs` type is unchanged and fractional values are refused. Each epoch shuffles
with a private generator seeded by `data_seed` (or `seed` if unset). Training
records completed optimizer updates, seen rows and dropped contrastive rows.
Schedulers, `save_steps`, `logging_steps`, `eval_steps` and the loss watchdog
count optimizer updates. Logged LR is the rate used for that update.

Validation evaluates every row with row-weighted loss. A singleton contrastive
tail joins the preceding batch; its actual group sizes are reported. This
changes that batch's negative pool and is disclosed rather than dropping the
held-out row. A contrastive validation split of one row is refused. With
`eval_steps`, evaluation runs after N, 2N, ... updates and the final update;
otherwise it runs at each completed epoch. Evaluation and
encoding preserve training mode and the actual MLX random stream.

## Adapter output and encoding

An output contains `embedding_model.json` and immutable payloads under
`embedding_bundles/`. A payload holds `embedding_adapters.safetensors` and
tokenizer files. The small sidecar records pooling, normalization, effective
LoRA settings/targets, maximum length and hashes of the external base. Frozen
dense weights are **not** saved. Each configured save interval and the final
update publish a complete generation; the final update is not saved twice.
A failed publication preserves the preceding complete generation.

```python
from soup_cli.utils.mlx_embedding import encode_texts, load_embedding_encoder

encoder = load_embedding_encoder("./output_embedding")
vectors = encode_texts(encoder, ["query: a scientific claim"], batch_size=8)
# float32 [number_of_texts, hidden_size], normalized, in input order
```

Reload needs the identical base. If it moved, pass
`load_embedding_encoder(output, base="/new/base/location")`; file identities
must match. Reload does not implicitly download a missing base. Empty input
returns `[0, hidden_size]`. Similarities are dot products of the encoded vectors.
Do not pass this artifact to LM chat/infer/serve/merge/export/push commands;
they refuse its marker and point to this API. Training-state resume and HF
resume are not implemented. Self-contained export is future work.
Torch profiling/LR finding, custom remote code, HF callback trackers and
CUDA/distributed/cloud launch flags are refused before their side effects.

## Configuration comparison with MLX SFT

No YAML field or schema default is added or changed. A changed setting the
encoder does not apply is refused at config load, naming the field. Defaults of
unrelated task controls remain inert. `soup doctor --config` therefore has no
ignored-setting rows for this path.

| Setting | MLX SFT | Native embedding | Reason for difference |
|---|---|---|---|
| Seed / data seed | MLX initialization and NumPy batch RNG | MLX initialization and private row shuffle | No change to global Python/NumPy shuffle state |
| Epochs / accumulation | mlx-lm microbatch budget; rounds to full accumulation groups | Integer epochs; flush partial groups with row weights | Encoder objectives average rows; no invented extra samples |
| `batch_size: auto` | Resolves to one | One or two as above | Contrastive needs in-batch negatives |
| Optimizer / scheduler / warmup / decay / clipping | Shared native planner/build/global clip | Same helpers and update units | No fallback optimizer |
| Q/V LoRA / dropout / rsLoRA | MLX-LM conversion and shared scale | Same conversion/scale; BERT query/value aliases | Frozen dense encoder scope |
| DoRA / quantization / rank zero | SFT has broader model coverage | Refused; use ordinary positive-rank LoRA and `none` | Dense encoder qualification only |
| Gradient checkpointing | Boolean/tier enables whole blocks | Whole BERT blocks; replay forward dropout keys | Correct recomputation without changing RNG sequence |
| `eval_steps` | Update cadence; token-weighted SFT loss | Same cadence; row-weighted encoder loss | Different objective unit |
| Unset `eval_steps` | mlx-lm quarter-run cadence | Each epoch | Standalone encoder loop |
| Loss watchdog | Threshold/patience at logged updates | Same helper/cadence and completed-work save | No checkpoint rollback |
| `rewind_log` | Token-loss flight recorder | `true` refused; explicitly set `false` | Token loss records do not describe embedding objectives |
| Response masking / packing / chat template / vocab expansion | SFT-specific readers or refusals | Changed unused controls refused | Raw encoder pairs have no chat/token-loss layout |
| Other unsupported training/data/LoRA controls | SFT validators and warning list | Changed unused controls refused by full schema-field audit | Never silently apply an unrelated recipe |
| Resume / HF resume | Adapter weight warm start where supported | Refused | Encoder optimizer/RNG state is not saved |
| LM evaluation gate / auto eval / push | SFT LM consumers | Enabled/changed controls refused | Use native encoding and a retrieval evaluator |

Native qualification uses an offline tiny BERT in `tests/test_mlx_embedding.py`.
E5/SciFact runs are separate manual evidence with pinned revisions, held-out
retrieval metrics and base/trained/reloaded controls, never a default download.
