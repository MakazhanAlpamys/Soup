# Backends, Platform & Ops

[← Back to the Soup README](../README.md)

> MLX/Unsloth backends, alternative hubs, HF Hub integration, autopilot, experiment tracking, plan/apply, env lockfiles, hardware-fit, shell completions, the plugin system, and the standalone utility commands.

**Contents:**

- [Autopilot (Zero-Config)](#autopilot-zero-config)
- [Apple Silicon (MLX Backend)](#apple-silicon-mlx-backend)
- [Unsloth Backend (2-5x Faster Training)](#unsloth-backend-2-5x-faster-training)
- [Chat with your model](#chat-with-your-model)
- [Push to HuggingFace](#push-to-huggingface)
- [HuggingFace Hub Deep Integration](#huggingface-hub-deep-integration)
- [Resume Training](#resume-training)
- [Run Management & Cleanup](#run-management--cleanup)
- [Alternative Model Hubs](#alternative-model-hubs)
- [TensorBoard Integration](#tensorboard-integration)
- [Weights & Biases Integration](#weights--biases-integration)
- [Ready-Made Recipes](#ready-made-recipes)
- [Hyperparameter Sweep](#hyperparameter-sweep)
- [Model Comparison](#model-comparison)
- [Quickstart Demo](#quickstart-demo)
- [Health Check](#health-check)
- [Version Info](#version-info)
- [Error Handling](#error-handling)
- [Unknown config keys](#unknown-config-keys)
- [Numeric config validation](#numeric-config-validation)
- [Config size limits](#config-size-limits)
- [External programs](#external-programs)
- [Experiment Tracking](#experiment-tracking)
- [Profiling Extras](#profiling-extras)
- [VS Code Setup (`.vscode/launch.json`)](#vs-code-setup-vscodelaunchjson)
- [Observability & Dev UX](#observability--dev-ux)
- [GPU Live Monitor](#gpu-live-monitor)
- [Soup Fetch — Bundled Examples](#soup-fetch--bundled-examples)
- [Llama 4 Delinearizer](#llama-4-delinearizer)
- [Ctrl+C Graceful Save](#ctrlc-graceful-save)
- [Checkpoint-Now Trigger File](#checkpoint-now-trigger-file)
- [Onboarding Wizard Helper](#onboarding-wizard-helper)
- [Standalone Sweep Config](#standalone-sweep-config)
- [Alternative Model Hubs (ModelScope / Modelers)](#alternative-model-hubs-modelscope--modelers)
- [Experiment Trackers (MLflow / SwanLab / Trackio)](#experiment-trackers-mlflow--swanlab--trackio)
- [Telemetry (opt-in)](#telemetry-opt-in)
- [Plugin System](#plugin-system)
- [External Integrations Catalog](#external-integrations-catalog)
- [Advanced Trainer Plugins](#advanced-trainer-plugins)
- [Soup Plugin Callbacks](#soup-plugin-callbacks)
- [Terraform-Style Plan & Apply (`soup plan` / `soup apply`)](#terraform-style-plan--apply-soup-plan--soup-apply)
- [Hermetic Env Lockfile (`soup env`)](#hermetic-env-lockfile-soup-env)
- [Hardware-Fit Calculator](#hardware-fit-calculator)
- [Shell Completions (`soup completions`)](#shell-completions-soup-completions)
- [License Advisor (`soup license-advisor`)](#license-advisor-soup-license-advisor)

---

## Autopilot (Zero-Config)

Skip the YAML entirely. Give Autopilot a base model, a dataset, and a goal — it analyzes your data, model, and hardware, then picks the task, quantization, LoRA rank, learning rate, epochs, and performance flags for you.

```bash
# Zero-config: pick everything automatically
soup autopilot --model meta-llama/Llama-3.1-8B-Instruct \
               --data ./data/train.jsonl \
               --goal chat

# Other goals: chat | code | reasoning | instruct | vision
soup autopilot --model Qwen/Qwen2.5-7B --data ./data/math.jsonl --goal reasoning

# Constrain to a GPU budget (1GB to 1TB)
soup autopilot --model <id> --data d.jsonl --goal chat --gpu-budget 24GB

# Preview the generated config without running
soup autopilot --model <id> --data d.jsonl --goal chat --dry-run
```

Autopilot writes a ready-to-run `soup.yaml`. Edit it by hand if needed, then `soup train`.

For the goals that train with SFT, Autopilot turns on FlashAttention and Liger only when the GPU has compute capability 8.0 or higher and the package is installed. When the card qualifies but a package is missing, the Autopilot Decisions panel names the package and the command that installs it.


## Apple Silicon (MLX Backend)

Fine-tune on M1-M4 Macs via Apple's [MLX](https://github.com/ml-explore/mlx) framework — no CUDA, no emulation.

```bash
# Install MLX support
pip install "soup-cli[mlx]"
```

`[mlx]` is the standalone extra for all MLX tasks listed in the [optional extras
table](models.md#optional-extras). For local data, it is sufficient on its own;
MLX training does not require `[train]`. Add `[train]` only when the same
environment also needs the PyTorch/TRL Transformers backend: both extras now share the supported
`transformers>=5.16.1,<6` range. A Hugging Face `datasets` source or streaming
dataset still needs `datasets` because that data source owns the dependency; the
local file path below does not.

The optional `[mlx-vision]` extra pins `mlx-vlm==0.7.12` with `mlx>=0.32.4` and carries
MLX-VLM's full declared dependency set (`datasets`, `opencv-python`, `fastapi`, `uvicorn`,
`mlx-audio`, `cryptography`, and its remaining runtime peers) separately from `[mlx]` so
text-only installs keep their existing floors and footprint. Native MLX vision training has
not landed yet: `backend: mlx` with `task: sft` and `modality: vision` is refused at config
load and in trainer routing. Use `backend: transformers` for image training today.

`detect_device()` and `get_gpu_info()` recognise Apple Silicon when
`backend: mlx` is set, preserving `training.quantization: 4bit` for
`mlx-community` pre-quantized checkpoints instead of silently downgrading to
`none` ([#423](https://github.com/MakazhanAlpamys/Soup/issues/423)). The
CUDA-shaped analytical VRAM preflight is skipped on the MLX path because Apple
unified memory is managed by Metal, not a fixed CUDA VRAM pool.

mlx-lm trains and evaluates in whole batches of `training.batch_size`
([#1851](https://github.com/MakazhanAlpamys/Soup/issues/1851)). A validation
split with fewer rows than one batch, which the default `data.val_split: 0.1`
produces on a small file, is not evaluated: the run warns, naming both numbers,
and records no `val_loss`. Lower `batch_size`, raise `val_split`, or set
`val_split: 0` to train on those rows instead. A training split with fewer rows
than one batch is refused before the model loads.

`training.eval_steps: N` on MLX SFT evaluates after every N completed optimizer
updates and after the last one, over every validation row including a short
tail, and is recorded in `adapter_config.json` as `eval_steps` / `eval_unit`
([#1990](https://github.com/MakazhanAlpamys/Soup/issues/1990)); with it set, a
split smaller than one batch is evaluated rather than skipped. The validation
loss uses the training loss: for plain-text rows that is mlx-lm's
`default_loss`, which also scores the first padding token after each row.
Soup triggers each evaluation when mlx-lm asks for the next training batch,
which mlx-lm 0.31 and 0.32 do only after the previous step; if a release reads
batches ahead, the run says once that the evaluation ran before its update.

MLX text SFT also supports the opt-in [loss watchdog](peft-and-efficiency.md#loss-watchdog)
with the existing threshold and patience fields. Its reports count completed
optimizer updates; a triggering report stops further updates and saves the last
adapter with the actual completed work and termination reason in
`adapter_config.json`. Recovery and watchdogs on preference tasks remain refused.

Explicit `training.lora.target_modules` names must all match the native model.
MLX SFT, native preference trainers and GRPO refuse an unmatched name before
adapter conversion or any optimizer update and list every missing target. Correct
or remove those names; training no longer silently uses only the matching subset.
Valid targets and the existing supported conversion types are unchanged. Implicit
requests (`auto`, `[auto]`, an empty string or an empty list) keep the existing
default Q/V matching behavior.

For unquantized Llama text SFT, `training.lora.r: 0` selects
[dense full fine-tuning](training.md#dense-llama-training-on-mlx), including bottom-layer
freezing and standalone model checkpoints. Trainable weights and AdamW moments use
float32; frozen weights retain their checkpoint dtype. Complete artifacts load with
`mlx_lm.load(output)` without the original base or an adapter. Dense runs write
`training_config.json`; this is also where their evaluation cadence and watchdog
outcome are recorded. Exact training-state resume remains refused.

```yaml
base: mlx-community/Llama-3.2-3B-Instruct-4bit
task: sft
backend: mlx  # Apple Silicon only

data:
  train: ./data/train.jsonl
  format: alpaca

training:
  epochs: 3
  lr: 2e-5
  lora:
    r: 16
    alpha: 32
```

MLX backend supports SFT, DPO, ORPO, SimPO, KTO, GRPO,
[dense BERT embedding fine-tuning](training.md#native-mlx-embedding-fine-tuning) and
[scalar reward-model training](training.md#native-mlx-reward-model-training).
The embedding path needs `quantization: none` and `rewind_log: false`. Its
batching, evaluation and artifact contract are documented separately. `task: preference`
with `training.preference_loss: dpo`, `orpo` or `simpo` selects the corresponding
native MLX trainer, with the same load-time restrictions and doctor support
report as the explicit native task. The configured task remains `preference`;
the saved `adapter_config.json` records `dpo`, `orpo` or `simpo`, so the adapter
can also be resumed with that explicit native task. IPO, BCO and
`training.preference_loss_weights` blends remain refused on MLX. Other tasks
without a native trainer are refused when the config is loaded, with an error
naming the task. Requires `mlx-lm >= 0.31.3`. Use `soup recipes search mlx` for
ready-made Apple Silicon configs.

Single-process native MLX `soup train` binds the actual Hugging Face base loader
to one commit across its model, tokenizer and config, including the first RoPE
config read. The original base ID, commit and source are retained in the run row
and final `soup_run.json`; see [Recorded base identity](#recorded-base-identity).
An imported non-HF provider keeps its existing loading behavior, records no Hub
revision and prints an explanatory line for a remote base. Local directories
keep the ordinary unknown-identity message; cache paths keep their unverified-hint
message. Single-process native MLX `soup sweep` uses the same identity rules per
arm. Independent inference, chat, serve, merge and export consumers resolve their
own bases.

Native MLX LoRA adapters record an existing local base directory as its absolute,
real path in `adapter_config.json`, including when training uses a relative path
or a directory symlink. Hub IDs stay as typed; the effective training config and
recorded Hub revision are unchanged. This makes chat, infer and merge independent
of their working directory. The base must remain at the recorded path: moving it
elsewhere does not make a different `--base` acceptable for an absolute identity.

For older adapters, an identity starting with `./` or `../` is a legacy relative
local path. Other non-absolute strings (such as `base` or `org/name`) name a local
directory when one exists in the caller's working directory, otherwise a Hub ID.
A legacy local identity loads from that directory with a message naming the
stored value and the absolute base used. If the directory is absent, pass
`--base /absolute/path/to/original/base` to native `soup chat`, `soup infer` or
`soup merge`. An existing absolute local `--base` wins even if the current
directory has a different same-named base; a relative `--base` still has to match.
The old metadata does not contain its training directory, so an implicit
same-named base cannot be identified as wrong: the message makes the choice
visible, and an explicit absolute `--base` disambiguates it. Mismatching overrides
for absolute identities and Hub IDs remain refused.

Native HTTP serving checks the selected local base spelling against its cwd and
symlink restrictions before announcing the resolved path or loading the model.

For native HTTP deployment, install `[mlx,serve]` and use
`soup serve --backend mlx --model ./mlx-output`. Its initial serving slice is
dense text models plus optional ordinary native LoRA; native batch inference's
4-bit support does not imply quantized serving support. See
[native MLX HTTP serving](serving-and-export.md#native-mlx-http-serving) for the
three routes, streaming, admission limits and supported request controls.

`training.lora.rank_pattern` and `training.lora.alpha_pattern` are refused on `backend: mlx` for SFT, DPO, ORPO, SimPO, KTO, GRPO, embedding and reward_model ([#1996](https://github.com/MakazhanAlpamys/Soup/issues/1996)): the MLX trainer builds every adapter from the one scalar `lora.r` and `lora.alpha`, so per-module ranks and alphas would be dropped without a word. Remove them, or use `backend: transformers`, which applies them. An empty `{}` sets nothing and still loads.

#### Vocabulary Expansion on MLX

On `backend: mlx`, text SFT supports vocabulary expansion via `data.add_new_tokens` and
`data.new_special_tokens` on dense models (`training.quantization: none`) with Llama-style
architecture (`model.model.embed_tokens` and `model.lm_head`) matching tokenizer length ([#1994](https://github.com/MakazhanAlpamys/Soup/issues/1994)).

The mechanism uses zero-allocation additive parameter slices rather than resizing the base
embedding matrix in-place:
- **Base weights frozen:** The base embedding table and LM head remain untouched and frozen.
- **Registration order:** Special tokens are registered first to ensure semantic precedence,
  whereas `backend: transformers` (`apply_vocab_expansion`) registers ordinary tokens first.
- **Additive slice:** Only a new weight matrix $\Delta V \times D$ is allocated and registered
  as trainable parameters with the optimizer, initialized with a normal distribution
  matching the base embedding's standard deviation and dtype. The draw is always seeded via
  `resolve_training_seed` (defaulting to 42 when unset), which reseeds `mx.random.seed`
  before initialization.
- **Zero-allocation gather:** The forward pass computes base and extended embeddings separately
  and merges them via `mx.where(is_new, new_out, base_out)`, avoiding concatenation of large
  weight tensors.
- **Memory footprint:** Minimal additional memory during training and on disk:
  $\Delta V \times D \times \text{sizeof(dtype)}$ bytes for tied embeddings (doubled for untied models).
  For example, adding 100 tokens to a 4096-dim bf16 model takes only 800 KB of parameters.
- **Artifacts:** Checkpoints save adapter weights in standard `adapters.safetensors` (cleaned
  of new vocabulary weights) alongside `added_tokens.safetensors`, `added_tokens_info.json`
  and tokenizer files. `soup chat --backend mlx`, `soup infer --backend mlx` (text), and
  `soup merge --backend mlx` can read those files for dense tied and untied Llama bases
  trained with ordinary linear LoRA. Keep the complete adapter directory. The merged model
  contains the enlarged embeddings and tokenizer and reloads independently of the adapter.
  Expanded adapters remain unsupported in serve, export and evaluation.
  Quantized bases, DoRA and adaptation of the vocabulary modules themselves are outside this
  loading path ([#3089](https://github.com/MakazhanAlpamys/Soup/issues/3089)).

#### DPO on MLX

`task: dpo` with `backend: mlx` runs Soup's own training loop (`mlx-lm` ships no DPO helper), with the sigmoid loss TRL uses by default and `training.dpo_beta`.

```yaml
base: mlx-community/Qwen2.5-0.5B-Instruct-4bit
task: dpo
backend: mlx

data:
  train: ./prefs.jsonl
  format: dpo
  max_length: 1024

training:
  lr: 2e-5
  dpo_beta: 0.1
  batch_size: 2
  gradient_accumulation_steps: 4
  gradient_checkpointing: true
  seed: 42
  lora:
    r: 16
    alpha: 32
```

- **No second model in memory.** LoRA `B` starts at zero, so before the first update the policy *is* the base model. Reference log-probs are computed once from it before training, which is what TRL's `precompute_ref_log_probs` does. `--resume` computes them before the checkpoint loads, so the reference is always the base model. `--resume` refuses a checkpoint without `adapter_config.json`, from another task (an MLX SFT adapter included), or from another base, before any tensor loads.
- **The rows `load_dataset` gives every backend.** Each row is read by the loader's own `format: dpo` converter, so MLX accepts exactly the layouts the transformers backend does: text (three strings) or conversational (a message-list prompt, or full `chosen` / `rejected` conversations that repeat the user turn, as the bundled examples do). Text rows get EOS appended; conversational rows go through the model's chat template. Both backends keep the whole prompt when both complete inputs fit `data.max_length`; only an overflowing pair has its prompt capped at `max_length // 2` (keeping the start) and completions at what remains. Where this differs from TRL, it does on purpose: a pair whose `chosen` equals its `rejected` is skipped with a count (TRL trains it at a constant loss and zero gradient), and a row the chat template is not prefix-stable for is skipped with a count and the first row's index (TRL warns and slices anyway). Fewer pairs than `training.batch_size` after skipping is refused, naming both.
- **Seeded.** `training.seed` seeds `mx.random` (LoRA init, dropout) and the batch order; `training.data_seed`, when set, owns the batch order instead. Two runs with the same seed reproduce each other's losses.
- **LoRA dropout applies.** `lora.dropout` (default 0.05) is active during training, as in MLX SFT; TRL's `disable_dropout` (on by default in 0.29.1) turns it off on the transformers backend. Set `lora.dropout: 0` to match it.
- **Memory.** Log-probs are computed from the first completion position on, with the vocabulary head run in checkpointed chunks, so the full-vocabulary logits of a batch are never held at once. The chunked path is checked against the full model on the first batch and dropped, with a warning, for an architecture that changes logits after the head. Set `training.gradient_checkpointing: true` for long sequences: measured once on an M4 Pro, Qwen2.5-0.5B-4bit with 792-token pairs, it took a training step from 10.05 GB to 3.63 GB.
- **Learning rate.** DPO is more sensitive than SFT. In one run on UltraFeedback pairs with Qwen2.5-0.5B-4bit, LoRA r=16 on attention, `lr: 5e-5` diverged to NaN within a dozen updates while `lr: 2e-5` trained; start at `2e-5` or below.
- **Progress.** The panel and `soup ui` show loss and validation loss. Reward accuracy and margin print per logged step when there is no live panel, and are returned in the run result; the reference precompute prints its progress before the panel starts.
- **Refused at load:** `modality: vision` / `audio` (MLX DPO trains on text and chat rows), `training.lora.r: 0` (the reference is the untrained LoRA policy, so an adapter must exist), DoRA, `dpo_beta_schedule` / `dpo_ref_regen_epochs`, LoRA+ and `data.chat_template` (MLX renders the model's shipped template only; use `backend: transformers` to apply an override).
- **Not applied on MLX:** per-row `tools` / `chat_template_kwargs` columns (TRL reads them; MLX DPO renders with the model's own template and nothing else), NEFTune, Liger, FlashAttention and the other CUDA-path options MLX SFT also warns about.

#### ORPO on MLX

`task: orpo` with `backend: mlx` runs the same loop as MLX DPO with ORPO's
objective, matched to TRL 0.29.1's ORPO trainer (the one the transformers
backend runs): the mean log-probability of each completion, the stable
odds-ratio term `log_odds = (a - b) - (log(1 - e^a) - log(1 - e^b))`, and
`loss = chosen NLL - orpo_beta * mean(logsigmoid(log_odds))`, where the NLL is a
token mean over the whole chosen sequence, prompt included. There is no
reference model and nothing is precomputed. Qualified on
Qwen2.5-0.5B-Instruct in bf16 and 4-bit on an M4 Pro.

```yaml
base: mlx-community/Qwen2.5-0.5B-Instruct-4bit
task: orpo
backend: mlx

data:
  train: ./prefs.jsonl
  format: dpo
  max_length: 1024

training:
  lr: 5e-5
  orpo_beta: 0.1
  batch_size: 2
  gradient_accumulation_steps: 4
  gradient_checkpointing: true
  quantization: 4bit
  lora:
    r: 16
    alpha: 32
```

- **Tokens.** Rows are read by the `format: dpo` converter and tokenized as
  TRL's ORPO trainer does: rendered to text with the chat template (keeping
  only the prefix the prompt and `prompt + answer` renderings share), the
  answer located even when the tokenizer merges the last prompt token into it,
  BOS prepended and EOS appended when missing. Both backends keep the whole
  prompt when both complete inputs, including BOS/EOS, fit `data.max_length`.
  If either input overflows, both prompts are capped at `max_length // 2`,
  keeping their ends with the BOS in front, and each answer to its remaining room.
  TRL's own earlier answer cut, which can leave the shorter
  answer empty, is not reproduced. A pair the template cannot split is skipped
  with a count; a row with no room for an answer is refused.
- **Ties train.** A pair whose `chosen` equals its `rejected` is kept, as in
  TRL: its odds-ratio term is the constant `log 2` and the NLL still learns.
- **Stops on a nonfinite loss** instead of training on NaN. The check reads
  the loss, not the gradient: a completion whose mean log-probability is
  exactly 0 gives a finite loss and a NaN gradient, as in TRL.
- **LoRA dropout applies**, as in MLX DPO above; set `lora.dropout: 0` to
  match TRL's `disable_dropout`.
- **Reported:** loss, NLL, log-odds ratio, mean log-odds, reward accuracy and
  margin (`orpo_beta * logp`, as TRL logs them), per logged step and in the run
  result (`val_*` for the validation split).
- **Saved:** `adapters.safetensors` and `adapter_config.json` (with `task:
  orpo`, `orpo_beta` and the base model), loadable with
  `mlx_lm.load(base, adapter_path=output)`, both written atomically and the
  metadata before the first step. A run that stops before its first save
  leaves the new `adapter_config.json` beside the previous run's adapter
  file. `--resume` refuses a checkpoint without that
  metadata, from another task, or from another base, before any tensor loads.
- **Refused at load:** `quantization: 8bit` (use `none`, or a pre-quantized
  4-bit base with `quantization: 4bit`), `training.lora.r: 0`, non-text
  `modality`, DoRA, LoRA+ and `data.chat_template`. `task: preference` with
  `training.preference_loss: orpo` uses this same native trainer and these
  same restrictions. The other settings MLX DPO does not apply
  are not applied here either.

#### SimPO on MLX

`task: simpo` with `backend: mlx` runs the same loop as MLX DPO with SimPO's
objective, matched to TRL 0.29.1's CPO trainer with `loss_type: simpo` (the one
the transformers backend runs). With `a` and `b` the mean log-probability of the
chosen and rejected completion tokens:

`loss = mean(-logsigmoid(beta * (a - b) - simpo_gamma)) + cpo_alpha * NLL`

Qualified on Qwen2.5-0.5B-Instruct in bf16 and 4-bit on an M4 Pro: one epoch on
600 UltraFeedback pairs took about 4.5 minutes and 7.5-8.6 GB, and the mean
log-probability margin on 200 held-out pairs rose 1.9x (bf16) and 3.1x (4-bit),
while held-out pairwise accuracy barely moved (0.540 to 0.565, 0.545 to 0.550).
That shows the objective moving, not alignment quality.

- **Beta is 0.1, fixed.** Soup's transformers backend passes no beta to TRL, so
  `CPOConfig`'s default 0.1 applies; MLX uses the same value and records it as
  `simpo_beta` in the adapter metadata. `dpo_beta` and `orpo_beta` are not
  read. The margin `simpo_gamma` sits outside the temperature, as in TRL (which
  writes it `beta * (a - b - simpo_gamma / beta)`). Label smoothing is TRL's
  default 0.
- **The NLL covers the chosen completion only.** CPO's labels mask the prompt,
  so the NLL is a token mean over the chosen completion tokens of the whole
  batch (not a mean of per-row means). This differs from ORPO, whose NLL
  includes the prompt. `cpo_alpha` weights it (`> 0`, as on the transformers
  backend). With `gradient_accumulation_steps > 1` the NLL is a token mean per
  micro-batch and the micro-batches are averaged with equal weight, as the
  transformers Trainer does for TRL's CPO.
- **Tokens** are ORPO's above: TRL's CPO and ORPO trainers tokenize rows with
  the same code. Both backends keep the whole prompt when both complete inputs
  fit `data.max_length`. If either input overflows, both prompts are capped at
  `max_length // 2`, keeping their ends with the BOS in front, and each answer
  to its remaining room. Soup refuses a row with no room for an answer.
- **Ties train**, as in TRL: the preference term is the constant
  `softplus(simpo_gamma)` and the NLL still learns.
- **Stops on a nonfinite loss** instead of training on NaN.
- **LoRA dropout applies**, as in MLX DPO above; set `lora.dropout: 0` to
  match TRL's `disable_dropout`.
- **Reported:** the panel and `soup ui` show loss and validation loss. Without a
  live panel each logged step prints loss, NLL, reward accuracy and margin. The
  run result has, for the validation split, `val_preference_loss` (the SimPO
  term without the NLL, which is not on the per-step line), `val_nll_loss`, the
  chosen and rejected rewards (`0.1 * logp`, as TRL logs them), reward accuracy
  and margin, and the mean chosen and rejected log-probabilities. TRL's
  mean-logit metrics are not computed: the vocabulary head runs in chunks and
  the full logits are never held.
- **Saved:** `adapters.safetensors` and `adapter_config.json` (with `task:
  simpo`, `simpo_beta`, `simpo_gamma`, `cpo_alpha` and the base model),
  loadable with `mlx_lm.load(base, adapter_path=output)`, written as MLX ORPO
  writes them. `--resume` refuses a checkpoint without that metadata, from
  another task (ORPO and DPO included), or from another base, before any tensor
  loads.
- **Refused at load:** `quantization: 8bit`, `training.lora.r: 0`, non-text
  `modality`, DoRA, LoRA+ and `data.chat_template` (as for MLX DPO and ORPO).
  `task: preference` with `training.preference_loss: simpo` uses this same
  native trainer and these same restrictions. The other settings MLX DPO does not apply
  are not applied here either.

#### KTO on MLX

`task: kto` with `backend: mlx` runs the same loop and reference precompute as
MLX DPO with KTO's objective, matched to TRL 0.29.1's KTO trainer (the one the
transformers backend runs, with `training.kto_beta` as `beta` and every other
`KTOConfig` setting at its default):

- `r` is the policy minus the reference **summed** log-probability of the
  completion;
- `z = max(0, mean(policy_KL - reference_KL))` over the batch's KL rows,
  without gradient;
- a desirable row (`label: true`) loses `1 - sigmoid(kto_beta * (r - z))`, an
  undesirable one `1 - sigmoid(kto_beta * (z - r))`, each weighted 1.0
  (`desirable_weight` / `undesirable_weight` are not exposed), and the loss is
  the mean over every row of the batch. A batch with only one label trains on
  that label's rows alone.

Qualified on Qwen2.5-0.5B-Instruct in bf16 and 4-bit on an M4 Pro: one epoch on
1,200 unpaired UltraFeedback rows (`batch_size: 4`, accumulation 2) took about
9 minutes and 8.0-9.3 GB, and the KTO loss on 400 held-out rows fell from 0.500
to 0.448 (bf16) and 0.456 (4-bit). The desirable term fell while the undesirable
one grew, the usual one-epoch KTO shape; that shows the objective moving, not
alignment quality.

```yaml
base: mlx-community/Qwen2.5-0.5B-Instruct-4bit
task: kto
backend: mlx

data:
  train: ./kto.jsonl
  format: kto
  max_length: 1024

training:
  lr: 2e-5
  kto_beta: 0.1
  batch_size: 4
  gradient_accumulation_steps: 4
  gradient_checkpointing: true
  lora:
    r: 16
    alpha: 32
    dropout: 0
```

- **KL rows, as TRL builds them.** Each row's KL row is its own prompt with the
  completion of the previous row in its group of `batch_size` consecutive rows,
  the first row taking the last one's; a shorter last group rotates within
  itself, and a last group of one row is its own KL row. Batches run in
  dataset order, the last partial batch included, because TRL's KTO samples
  sequentially: each training batch is one KL group, so its `z` is estimated
  from the same completions it scores. With `gradient_accumulation_steps`
  above 1 the plan is cut to whole accumulation windows, as in MLX DPO and
  ORPO; in dataset order that always leaves the same final batches untrained
  (TRL instead updates on the partial window at each epoch's end), and the run
  warns before training, naming those batches and their rows. `training.seed` / `data_seed` do not
  reorder rows (on either backend); shuffle the file to mix labels.
- **Reference, precomputed.** The reference log-probs of every row and of its KL
  row come from the base model before the first update, as in MLX DPO
  (`--resume` included); the policy's KL log-probs are computed live, without
  gradient, at every step.
- **Tokens.** Rows are read by the `format: kto` converter and tokenized as
  TRL's KTO trainer does: rendered to text with the chat template (keeping the
  prefix the prompt and `prompt + completion` renderings share), the
  completion located even when the tokenizer merges the last prompt token
  into it, BOS prepended to the prompt and EOS appended to the completion when
  missing. A row longer than `data.max_length` loses the end of its completion;
  the prompt is never cut (TRL 0.29.1 has no prompt cap; the transformers path
  now caps the prompt only when a row does not fit `data.max_length`). A KL row
  is re-cut to its own prompt's room.
- **Labels** are read by the loader's `format: kto` converter, exactly as on the
  transformers backend (`true` / `false`, and the strings and numbers that
  converter accepts); MLX adds no reading of its own. Only a row handed to the
  trainer without the loader is checked for a real `true` / `false`.
- **Refused before any update:** a row with no `label`; an empty completion;
  and a row whose prompt leaves no room for one completion token in
  `data.max_length` (TRL keeps such a prompt whole and trains it past
  `max_length`). A refusal names the split and row index.
- **Batch size at least 2**, as on the transformers backend: `batch_size: 1` is
  refused at load and `batch_size: auto` runs at 2. A training split smaller
  than `batch_size` trains as one partial batch and one KL group, as in TRL;
  fewer than 2 rows is refused, because a row's KL completion is another
  row's.
- **Stops on a nonfinite loss** instead of training on it (TRL's `nanmean`
  drops a NaN row silently).
- **LoRA dropout applies**, as in MLX DPO above; set `lora.dropout: 0` to match
  TRL's `disable_dropout`. With dropout on, the KL forward draws its own mask.
- **Reported:** the panel and `soup ui` show loss and validation loss. Without a
  live panel each logged step also prints `kl`, `rewards/chosen` and
  `rewards/rejected` (`kto_beta * r` averaged per label, as TRL logs them;
  `n/a` for a label the step did not see). The run result has `val_kl`,
  `val_rewards_chosen`, `val_rewards_rejected`, `val_rewards_margins`,
  `val_logps_chosen` and `val_logps_rejected` for the validation split, which
  is scored in `batch_size` chunks in order. TRL's `logits/*` and `count/*`
  metrics are not reported.
- **Saved:** `adapters.safetensors` and `adapter_config.json` (with `task: kto`,
  `kto_beta`, the loss type, both weights, the KL group size and the base
  model), loadable with `mlx_lm.load(base, adapter_path=output)`, written as
  MLX ORPO writes them. `--resume` refuses a checkpoint without that metadata,
  from another task, or from another base, before any tensor loads.
- **Refused at load:** `quantization: 8bit` (use `none`, or a pre-quantized
  4-bit base with `quantization: 4bit`), `training.lora.r: 0` (the reference is
  the untrained LoRA policy), non-text `modality`, DoRA, LoRA+ and
  `data.chat_template` (as for MLX DPO and ORPO). The other settings MLX DPO
  does not apply are not applied here either.

#### GRPO on MLX

`task: grpo` with `backend: mlx` runs Soup's own loop: each optimizer update
generates completions from the current policy, scores them with a built-in
reward, and takes one policy-gradient step. This is the objective both backends
train today: the effective `GRPOConfig` of Soup's transformers path on TRL
0.29.1, whose defaults Soup does not override.

Qualified on Qwen2.5-0.5B-Instruct in bf16 on an M4 Pro, on 400 synthetic
arithmetic prompts (`a * b ± c`, gold in `\boxed{}`) with `reward_fn: accuracy`,
`num_generations: 4`, batch 4 × accumulation 2, `grpo_beta: 0.1`: 200 updates
took about 10 minutes and 6.0 GB, and greedy accuracy on 100 held-out prompts
went from 0.04 to 0.99 as the model learned to work the product out before
answering. That task is easy and fully verifiable; it shows the loop training,
not reasoning quality in general.

**Bases.** A dense base, or one pre-quantized by mlx-lm at 4 bits in `affine`
mode, as `mlx_lm.convert -q` and the `mlx-community/...-4bit` repos write it:
every quantized layer a `QuantizedLinear` or a `QuantizedEmbedding`, so a tied
output head runs through the quantized embedding. Layers mlx-lm left dense stay
dense. The quantized weights, scales and biases stay frozen and only the LoRA
adapter trains. The run checks that no quantized tensor is trainable once the
adapter is attached, and refuses before the first update if one is. The same
loop and objective train both kinds of base. Any other quantized base is refused
right after the load, with the first layer outside the rule and its kind, bits
and mode:
- an 8-bit base, or a mixed-bit recipe with any layer that is not 4-bit;
- `mxfp4`, `mxfp8` and `nvfp4`;
- quantized MoE expert layers (`QuantizedSwitchLinear`);
- BitNet `BitLinear` layers (a `quantization_config.quant_method: bitnet`
  checkpoint), whose scale mlx-lm keeps as `weight_scale`.

The rule reads the layers mlx-lm loads, not the checkpoint's format. A 4-bit
GPTQ or AWQ checkpoint, and a `compressed-tensors` one that mlx-lm loads as 4-bit
`affine` (every one at mlx-lm 0.31.3, only the `pack-quantized` format at
0.32.2), therefore passes it as well; a `compressed-tensors` checkpoint in an
`nvfp4` or `mxfp4` format loads in that mode and is refused. The native tests
cover only bases quantized by mlx-lm's own `quantize_model`.

On MLX, `training.quantization` only names the base, since nothing is quantized
at load, so the base's own layers decide; `quantization: 8bit` stays refused at
load. The 4-bit path is covered by native tests on tiny random Llamas that
mlx-lm's own `quantize_model` quantizes, saved and loaded through `mlx_lm.load`
(Apple M6, `mlx-lm` 0.31.3 and 0.32.2). They check updates, accumulation,
gradient checkpointing, checkpoints and a fresh-process reload, quantized tensors
bit-identical after training, and the loss and gradients against an independent
reference on the same quantized base. They show behaviour, not quality or speed
on a real 4-bit model.

| setting | value |
|---|---|
| `loss_type` | `dapo`: per-token clipped surrogate, summed over every completion token of the update and divided by that token count (EOS included) |
| `scale_rewards` | `group`: advantage = (reward - group mean) / (group sample std + 1e-4) |
| `epsilon` | 0.2 on both sides |
| `num_iterations` | 1, so the old policy is the current one detached and the ratio is exactly 1 |
| `importance_sampling_level` | `token` |
| `beta` | `training.grpo_beta` (default 0.1), TRL's k3 KL; `0` runs no reference forward |
| sampling | temperature 1, top-p 1, top-k 0, no min-p, repetition penalty 1 |
| `max_completion_length` | `data.max_length` |
| `mask_truncated_completions` | false: completions with no EOS train on every token |

Exposing `loss_type` (for example the original per-sequence `grpo` loss) is not
a setting on either backend.

```yaml
base: Qwen/Qwen2.5-0.5B-Instruct
task: grpo
backend: mlx

data:
  train: ./math.jsonl        # chatml rows; the final assistant turn is the gold answer
  format: chatml
  max_length: 256            # = max_completion_length; keep it small

training:
  reward_fn: accuracy        # or format
  num_generations: 4
  # batch_size: auto (or anything below num_generations) is one group
  batch_size: 4              # completions per micro-step, as in TRL
  gradient_accumulation_steps: 2
  grpo_beta: 0.1
  lr: 1e-5
  quantization: none         # 4bit with a 4-bit MLX base, e.g. mlx-community/...-4bit
  lora:
    r: 16
    alpha: 32
```

A row of `math.jsonl`:
`{"messages": [{"role": "user", "content": "What is 2+3? End with '#### <number>'."}, {"role": "assistant", "content": "#### 5"}]}`.
The loader does not auto-detect bare `{"prompt", "answer"}` rows; use `messages`
(or Alpaca `instruction` / `output`).

- **Units are TRL's.** `training.batch_size` counts completions per
  micro-step. One update uses `batch_size x gradient_accumulation_steps`
  completions, which is that number divided by `num_generations` prompts. The
  product must be a multiple of `num_generations`. A batch smaller than one
  group is raised to `num_generations`, as on the transformers path;
  `batch_size: auto` is one group on MLX (`num_generations` completions). Prompts are shuffled each
  epoch from `training.seed`. The trailing prompts that do not fill an update
  are dropped, as TRL's sampler does, so there are `prompts // prompts per
  update` updates per epoch. `data_seed` does not change the order on either
  backend.
- **Rollouts.** Completions are generated once per update from the policy at
  that update. Generation runs in train mode, so LoRA dropout is active, as in
  TRL. There is no gradient through generation. Each prompt's group is
  prefilled once and sampled through mlx-lm's KV cache. A completion stops at
  the tokenizer's `eos_token_id`, which it keeps, or at `data.max_length`
  tokens. A prompt plus `data.max_length` longer than the model's context is
  refused; the transformers path has no such check.
- **Prompts and rewards.** Prompts are read as on the transformers path. A
  `prompt` string is the user turn. With `messages`, a final assistant turn
  becomes the gold `answer`. Alpaca `instruction` / `output` rows work too. The
  chat template is applied with `add_generation_prompt`, including
  `data.chat_template` and the transformers path's fallback template.
  `accuracy` and `format` are called with TRL's arguments except
  `trainer_state`, which the built-in rewards do not read. Each completion is
  scored against its own row's gold, with every other column passed through.
  A missing or unreadable gold, or too few prompts for one update, is refused
  before the model loads. A reward that is not a finite number for each
  completion stops the run.
- **Reference.** With `grpo_beta > 0` the reference is the base model, as TRL
  uses for a PEFT model. It is the policy with every LoRA scale set to 0, run
  on the generated tokens before each update. No second copy is loaded; on a
  4-bit base the reference is that same frozen quantized base.
- **Watchdog.** A nonfinite loss or gradient skips the update, as Soup's GRPO
  watchdog does on transformers. The weights and optimizer moments do not
  change. The skip is printed and counted in the result and in
  `adapter_config.json`. One difference: MLX has a single optimizer step that
  drives both the schedule and Adam's bias correction, so a skipped update
  also holds the learning-rate schedule. The transformers path still advances
  its scheduler.
- **Validation.** On `backend: mlx` the loader always holds out
  `data.val_split` (default 0.1) of the rows, while transformers GRPO holds
  rows out only when `training.eval_steps` is set. The run prints how many
  prompts were held out at the start. Those prompts are not trained on; they
  are scored once after training, `num_generations` completions each, at
  temperature 1 in eval mode (LoRA dropout off), seeded from `training.seed`,
  with no parameter change, and reported as `val_reward`: printed, returned
  in the run's result and logged to the run's metrics at the last update's
  step, on its own row with no training loss. MLX GRPO refuses
  `training.eval_steps`. Set `data.val_split: 0` to train on every row, as the
  transformers path does without `eval_steps`.
- **Reported per update:** loss, reward mean and sample std, per-reward mean
  and std, the fraction of groups with zero reward std, completion mean, min
  and max length, the truncated (no-EOS) fraction, KL (when `beta > 0`), clip
  ratios and skipped updates. They are printed when there is no live panel and
  returned in the run's `history`. KL and the clip ratios are token means over
  the whole update; TRL averages each micro-step's token mean, which differs
  when micro-steps hold different token counts. The truncated fraction counts
  completions without EOS; TRL also counts one that ends in the pad token as
  finished.
- **Saved:** `adapters.safetensors` and `adapter_config.json`, loadable with
  `mlx_lm.load(base, adapter_path=output)`. Both are written atomically, and the
  metadata before the first update. The metadata records every setting in the
  table above, the reward, the advantage epsilon and std, the reference and
  generation mode, and the skipped-update count. It also records the base's
  quantization as `base_quantization`: `bits`, `group_size`, `mode`, and the
  number of quantized linear and embedding layers, or `null` for a dense base.
  `save_steps` counts updates.
- **Cost.** Rollouts dominate: each update samples up to `data.max_length`
  tokens for `num_generations` completions of every prompt. Keep
  `data.max_length` small. With `grpo_beta > 0` each micro-step adds one
  reference forward. Validation adds up to `num_generations x data.max_length`
  sampled tokens per held-out prompt, one prompt after another.
- **Refused at load:** `quantization: 8bit`, `training.lora.r: 0`, DoRA,
  LoRA+, LoRA-FA, non-text `modality`, a `.py`, comma-ensemble or
  `verifiable` reward, `prm_reward`, `rollout_backend` / `rollout_func`,
  `grpo_variant` and the other stability fields, the reward-hack, echo-trap,
  RL-checkpoint and curriculum settings, `eval_steps`, vLLM options and layer
  streaming.
- **Refused at launch or after the load:** `--deepspeed` / `--fsdp`, and
  `--resume` / `--hf-resume`: only the adapter is saved, and resume is not
  implemented for MLX GRPO. A quantized base in any format but 4-bit `affine` is
  refused right after the load (see **Bases** above), and a quantized tensor left
  trainable once the adapter is attached is refused before the first update.
  `quantization: 4bit` is Soup's default and, on MLX, only names a pre-quantized
  base, so a dense base trains with it too.

#### Embedding on MLX

The [native embedding trainer](training.md#native-mlx-embedding-fine-tuning) uses
ordinary Q/V LoRA on a dense BERT-compatible text encoder and saves a native
embedding adapter. It supports `training.eval_steps` for row-weighted validation.

- **Refused at load:** Quantization, DoRA, full fine-tuning and non-text inputs.

#### reward_model on MLX

`task: reward_model` trains ordinary LoRA and a scalar reward head on a dense
Llama-compatible text base. See [MLX reward models](training.md#native-mlx-reward-model-training) for
raw preference pairs, validation, the scoring bundle and the Python scoring API.
MLX reward_model refuses `training.eval_steps` because it validates per epoch.

- **Refused at load:** Quantization, DoRA, full fine-tuning and non-text inputs.

#### DoRA on MLX

For text SFT, set `training.lora.use_dora: true` to use MLX-LM's native
weight-decomposed adapter instead of plain LoRA. Soup supports dense linear
targets on unquantized or pre-quantized 4-bit bases, with the same scalar
`lora.r`, `lora.alpha` and `target_modules` settings as MLX LoRA. The base remains
frozen; the low-rank factors and magnitude parameters train. Switch/expert layers,
embedding targets, unmatched target names and 8-bit target layers are refused
before adapter conversion. `use_rslora`, `rank_pattern` and `alpha_pattern` are
not supported with MLX DoRA. Unsloth DoRA remains refused.

The output records `fine_tune_type: dora` and is loadable with
`mlx_lm.load(base, adapter_path=output)`. `soup train --resume auto` warm-starts
the DoRA weights, including magnitudes; it refuses missing, extra or differently
shaped adapter tensors before loading any of them. This restores weights only,
not optimizer state, dataset position or the iteration counter.

To fuse the adapter, use the native MLX-LM command (this is not `soup merge`):

```bash
mlx_lm.fuse --model ./mlx-base --adapter-path ./output \
  --save-path ./fused-model --dequantize
```

Native regression tests use a local, randomly initialized one-layer Llama and
check training, frozen base weights, gradients, reload and dequantized fusion.
They require no model downloads. They establish adapter lifecycle correctness;
they do not establish pretrained-model quality or a speed advantage over LoRA.

#### Optimizers and schedules

`training.optimizer`, `training.scheduler`, `training.warmup_ratio` and
`training.weight_decay` are honoured on the MLX backend
([#686](https://github.com/MakazhanAlpamys/Soup/issues/686)). Before that they
were validated, accepted and dropped — every run built a bare AdamW at a
constant learning rate, whatever the recipe said.

Because they are honoured rather than ignored, a setting MLX cannot express is
now **refused when the optimizer is built**, rather than silently substituted:

| setting | MLX accepts | otherwise |
|---|---|---|
| `optimizer` | `adamw_torch`, `adamw_hf`, `adamw_torch_fused`, `sgd`, `adafactor`, `adagrad`, `rmsprop`, `muon` | refused by name, listing what is available |
| `scheduler` | `cosine`, `linear`, `constant`, `constant_with_warmup` | refused, naming the old constant-rate behaviour |
| `weight_decay` | any value on every optimizer above except `adagrad` and `rmsprop` | a non-zero value on `adagrad` / `rmsprop` is refused — those MLX constructors take no `weight_decay`, and dropping it silently is the defect above |

Soup's optimizer allowlist (`utils.optimizer_zoo`) is far wider than anything
MLX ships, so most valid values have no MLX equivalent. Run those recipes on
the transformers backend.

Adafactor uses `relative_step=False` and `scale_parameter=False`, so the
configured learning rate, warmup and schedule control its updates instead of
MLX's default relative step size and parameter-RMS scaling.

The schedule counts **optimizer updates**, not iterations: mlx-lm calls
`optimizer.update()` once every `gradient_accumulation_steps`, so a warmup of
`warmup_ratio × (iters // gradient_accumulation_steps)` is what actually runs.
The effective plan is written to `adapter_config.json` (`optimizer`,
`scheduler`, `warmup_updates`, `total_updates`, `weight_decay`, `peak_lr`), so
what ran is recoverable from the output directory.

`--resume auto` finds mlx-lm's step-numbered `NNNNNNN_adapters.safetensors` checkpoints and warm-starts the LoRA weights from them ([#634](https://github.com/MakazhanAlpamys/Soup/issues/634)). This restores adapter weights only, not training state: mlx-lm's LoRA trainer exposes no optimizer state or step count, so training restarts from step 0 regardless of how far the checkpoint got. See [Resume Training](#resume-training) below for the MLX-specific checkpoint shape.

### Transformers on MPS

The regular `backend: transformers` path can run more than MLX's SFT, DPO, ORPO,
SimPO, KTO and GRPO surface. On a live MPS runtime that accepts bfloat16, Soup enables BF16 autocast
for the hardware-validated text trainers: SFT, DPO, GRPO/RLVR, reward modelling,
and PRM.
The decision comes from a live MPS allocation probe rather than a macOS version
guess. CPU and an unavailable or older MPS runtime remain in FP32; FP16 is not
selected on MPS.

For BF16 checkpoints, resident SFT, DPO, GRPO, and reward-model runs preserve
the frozen base weights in BF16 while keeping LoRA parameters in FP32. PRM uses
BF16 autocast but deliberately retains FP32 master weights: loading its
trainable base in BF16 makes the Metal optimizer abort because its accumulator
and destination matrix dtypes differ. This policy was validated with one-step
runs on Apple Silicon for all five tasks. GRPO validation uses local
Transformers generation (`use_vllm: false`) and deterministic RLVR; vLLM remains
a CUDA-oriented optional path. Other Transformers trainers remain FP32 on MPS
until their task-specific kernels receive equivalent hardware coverage.

On Apple Silicon MPS hardware, Transformers' threaded weight loader has been reported to crash with SIGABRT in `_materialize_copy` on some setups (#2076). Soup sets `HF_DEACTIVATE_ASYNC_LOAD=1` by default when running on MPS to enforce synchronous model loading while preserving any explicit user environment setting. To opt out and re-enable threaded loading, export `HF_DEACTIVATE_ASYNC_LOAD=0` before training.


## Unsloth Backend (2-5x Faster Training)

Use the [Unsloth](https://github.com/unslothai/unsloth) backend for significantly faster training and up to 80% less VRAM:

```bash
# Install unsloth support
pip install "soup-cli[fast]"
```

Then add one line to your config:

```yaml
base: meta-llama/Llama-3.1-8B-Instruct
task: sft
backend: unsloth  # 2-5x faster, -80% VRAM

data:
  train: ./data/train.jsonl
  format: alpaca

training:
  epochs: 3
  lr: 2e-5
  quantization: 4bit
  lora:
    r: 64
    alpha: 16
```

Works with the tasks that have an unsloth setup: SFT (text; SFT vision and audio still run the transformers setup), DPO, GRPO, PPO, KTO, ORPO, SimPO, IPO, BCO, preference, Pretrain, Embedding and TTS. The others (`reward_model`, `prm`, `classifier`, `reranker`, `cross_encoder`, `distill`, `unlearn`, `moe_lora_routing`, `online_dpo` and `asr`) have no unsloth setup, so `backend: unsloth` is refused at config load for them (#1357). If unsloth is installed but not enabled, Soup suggests it, but only for a config that would still load with `backend: unsloth` (#1736): a config one of these refusals would stop gets no suggestion.

`quantization: 8bit` with `backend: unsloth` is refused at config load: Soup's Unsloth loader passes `load_in_4bit` only, so `8bit` used to load the model in 16-bit with no word (#1811). Use `4bit` or `none` on this backend, or `backend: transformers` for 8-bit.

`training.lora.rank_pattern` and `training.lora.alpha_pattern` are refused on `backend: unsloth` for every task that has an unsloth setup ([#2153](https://github.com/MakazhanAlpamys/Soup/issues/2153)): the unsloth loader attaches every adapter from the one scalar `lora.r` and `lora.alpha`, so per-module ranks and alphas would be dropped without a word. Remove them, or use `backend: transformers`, which applies them. An empty `{}` sets nothing and still loads.

> **Tip:** Soup auto-detects unsloth. When it is installed, `soup train` prints a hint if you haven't enabled it yet and your config would load with it.

With `training.lora.target_modules: auto`, the Unsloth loader and VRAM estimate
both use `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and
`down_proj`; explicit targets are preserved. Under 4-bit loading the estimate
prices the embedding and output head at 2 bytes per parameter, from a real load
and LoRA injection ([dtype record](../benchmarks/unsloth-4bit-weight-dtypes.md)).
The Transformers backend keeps its architecture-specific automatic targets and
fp32 k-bit embedding/head figure.

### Gradient checkpointing on Unsloth

On `backend: unsloth`, `training.gradient_checkpointing` is honoured instead of silently ignored ([#797](https://github.com/MakazhanAlpamys/Soup/issues/797)):

- `false` (the schema default) disables checkpointing and may increase activation memory.
- `true` (or a tier: `selective`, `medium`, `full`, `auto`) enables Unsloth's optimized checkpointing; throughput and maximum context depend on the workload.
- Layer streaming (`training.stream_layers: true`) already checkpoints every layer, so the Unsloth kernel stays off there whatever the flag says.

```yaml
training:
  gradient_checkpointing: true  # keep Unsloth's optimized checkpointing
```


## Cloud GPU Training

No local GPU? `soup train --cloud modal|lambda|runpod` renders a provider-specific controller
from your `soup.yaml`. The **effective** config — the loaded object with every CLI override
already applied — is base64-embedded as **data**; credentials are read from the environment only
when a live submission starts.

The provider uses the chosen `--gpu` and runs `soup train --config <yaml> --yes` with the
effective config. `--name` fills in its experiment name when the config has none.
Cloud training exits 2 before writing a stub for `--push-as`, `--gate`, `--resume`,
`--hf-resume`, `--wandb`, `--tensorboard`, `--tracker`, `--deepspeed`, `--fsdp`, `--gpus`,
`--trust-remote-code`, `--profile`, `--allow-oom-attempt`, `--diagnose-gate`,
`--diagnose-gate-require-all-modes`, `--annex-xi`, `--repro-receipt`,
`--capture-activations`, `--track-energy`, `--energy-out` and `--find-lr`.
Use the local `soup train` command for those options. `--dry-run` is accepted for
plan-only cloud runs. Combining it with `--cloud-submit` exits 2 before a submission.

Local `data.train` files are uploaded automatically for Lambda Labs and Modal cloud training. This support addresses [issue #1704](https://github.com/MakazhanAlpamys/Soup/issues/1704).
Files must be regular files inside the project directory, without symlinked path components, dotfiles, or dot-directories. The combined upload size must not exceed 256 MiB. Local `data.train` directories are refused.
For Lambda, the controller uploads the files to the instance and creates an `inputs-ready` marker after the upload completes. Cloud-init waits up to 20 minutes for this marker before starting training.
For Modal, the generated app obtains the `soup-outputs` volume using `modal.Volume.from_name(..., create_if_missing=True)`. Its local entrypoint uploads each input using `modal volume put --force` to `/<run-name>/inputs/` on that volume. Uploaded input files are not downloaded back into the local output directory when training finishes. The Modal CLI and Python SDK were not installed in the development environment, so the CLI version and a live `modal volume put` execution were not verified.
RunPod does not support uploading local training files and refuses them at plan time. Use a Hugging Face Hub dataset ID instead. Other local files referenced by dataset rows, such as image or audio files, are not uploaded automatically and remain unsupported.
The same local-path restrictions apply to model paths (`base`, `teacher_model`, `reward_model`, `mole_task_adapters`): they are refused at plan time rather than silently shipped.

```bash
pip install "soup-cli[modal]"   # only needed for live submit

# Plan-only (default): write the stub + print the `modal run` command.
soup train --config soup.yaml --cloud modal --gpu a100

# Submit live (authenticate once with `modal setup`, or set
# MODAL_TOKEN_ID + MODAL_TOKEN_SECRET).
soup train --config soup.yaml --cloud modal --gpu a100 --cloud-submit
```

`--gpu` accepts: `t4` / `l4` / `a10g` / `a100` / `a100-80gb` / `l40s` / `h100`. The rendered
`soup_modal_app.py` builds an image with `soup-cli[train]` pinned to your running version, writes
the embedded config inside the container, and runs `soup train` on the chosen GPU.

Run outputs are written to the `soup-outputs` Modal volume, declared with
`create_if_missing=True`, in a directory
named after the run (`soup-<12 hex>`), so checkpoints outlive the container. When the run ends,
including after a failed run, the app downloads every file in that directory into your local
output directory. To retry the download, use the Modal CLI's `volume get` subcommand with the
`soup-outputs` volume, the run directory, your local output directory, and `--force`. A retry
places the files under your local output directory in a subdirectory named for the run.

The app prints a command on its own line when the output path can be quoted portably. It wraps
paths with spaces or punctuation in double quotes and uses forward slashes for nested paths on
Windows. A path that requires shell-specific quoting gets prose instructions with a separate
path display.

### RunPod

`soup train --cloud runpod --gpu a100` writes `soup_runpod_app.py` without contacting
RunPod. GPUs: `a100` (80 GB SXM), `h100`, `a40`, `rtx3090`, `rtx4090`. The controller
uses Python's standard library and local OpenSSH `ssh`/`scp`; no RunPod SDK extra
is needed. For live submission, set `RUNPOD_API_KEY` and `RUNPOD_SSH_PRIVATE_KEY`
to your private key path, with its matching OpenSSH public key at `<path>.pub`.
Only ed25519 and RSA public keys are accepted:

```bash
soup train --config soup.yaml --cloud runpod --gpu rtx4090 --cloud-submit
```

The local controller creates one Secure Cloud GPU Pod with TCP SSH access (RunPod's
REST API v2: `POST /v2/pods` with a nested `gpu: {id, count}`, `disk` for the 80 GB
container disk, an explicit `22/tcp` port, and the boot command as `entrypoint` and
`cmd`; v2 attaches no volume unless asked, so `/workspace` is part of that container
disk). `/workspace` now shares the 80 GB container disk with the venv and the model
cache, and RunPod's v2 reference calls that disk ephemeral (wiped on restart); the size
is unchanged, and the controller prints one line naming it before it creates the Pod.
It waits for the Pod's `status` to reach `STARTING` or `RUNNING` and reads the
SSH address from `ssh.direct`, or from the `runtime.ports` entry for `22/tcp`; only an
IPv4 literal that is a public address is ever connected to. A Pod in `ERROR`, `EXITED`
or `TERMINATED` ends the wait at once. The controller then creates
`/workspace/venv` with `python3 -m venv --system-site-packages`, and installs the
running Soup version with `/workspace/venv/bin/python -m pip`. This keeps the
image's preinstalled torch visible and avoids installing Soup into its system
Python. Training uses `/workspace/venv/bin/soup` by absolute path, so it does not
depend on the non-login SSH command's script search path. Environment creation
and installation diagnostics go to stderr; either failure stops before training.
The controller runs training over SSH and copies the configured relative
output directory back before deleting the Pod. Choose a fresh local output path;
existing outputs, symlink/junction paths and path components starting with `-` are
refused before allocation and rechecked before copying. SCP separates options from
its operands with `--` and writes into a new, empty directory created next to the
output path for the copy; only the expected output directory, holding directories
and regular files only, is then moved to the output path. Anything else stops the
move and leaves that directory in place for inspection. A failed or timed-out copy
removes that directory when nothing was written to it; otherwise the failure notice
names it, with the partial copy inside. `ssh` and `scp` run by the
absolute path found in an absolute `PATH` entry (the current directory and relative
entries are not searched), with the controller's environment minus `RUNPOD_API_KEY`.
When either is missing, the controller prints "OpenSSH ssh and scp must be installed
and on PATH before RunPod submission." and exits 2 before creating a Pod.
Submission starts Python in isolated mode (`-I`) and passes
only the RunPod token/key path, `PATH`, `HOME`, `USERPROFILE`, proxy settings
(`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY` and their lowercase forms),
temporary-directory settings (`TEMP`, `TMP`, `TMPDIR`), Windows settings
(`SYSTEMROOT`, `SYSTEMDRIVE`, `WINDIR`, `PATHEXT`, `NoDefaultCurrentDirectoryInExePath`; on
Windows `soup` sets the last to 1 when it is not set, and the controller sets it to 1 for `ssh`
and `scp`) and `SSH_AUTH_SOCK` when present. Environment names are matched case-insensitively on Windows. The controller
reconfigures stdout/stderr to replace characters the pipe encoding cannot represent,
because isolated Python ignores `PYTHONIOENCODING` and `PYTHONUTF8`.
SSH/SCP use `IdentitiesOnly=yes` with the selected key and a temporary per-run known-hosts
file, removed even after failure; the user's known-hosts file is not modified.
The config is base64-embedded data; planning applies the
shared YAML size, nesting and alias-expansion limits, and refuses inline credential
fields. The API key and private SSH key remain local;
only the public key enters the Pod environment. Models and datasets must be publicly
accessible remotely: local input files and local credentials are not uploaded.

Deletion runs in `finally` on training/copy failure, timeout and Ctrl+C, and polls
until it has evidence that the Pod is gone: RunPod reports it as `TERMINATED`; or a
DELETE was accepted (HTTP 2xx) and the Pod is then no longer found; or, when RunPod
answered the DELETE itself with 404 (which v2 uses for "absent or not accessible"),
the Pod is absent from the paginated Pod list. A 404 alone is never taken as proof, and
the notice "RunPod termination evidence: ..." names the evidence used before
"RunPod termination verified." A 429 waits for an integer `Retry-After` (at most 60
seconds; the HTTP-date form is ignored and 5 seconds is used) and goes on inside the
same deadlines: 15 minutes for the SSH wait, five for cleanup, 60 seconds for
reconciling a lost create. The parent waits through interrupts so it does not kill
the cleanup controller. Transient transport failures, including truncated HTTP
responses during DELETE or confirmation GET, are retried within the five-minute
cleanup window. A lost or ambiguous create response (including HTTP 5xx and 408)
is reconciled by the unique run name, without repeating the create request or
deleting unrelated Pods: v2 pages the Pod list by cursor (newest first), so the
controller reads it 100 Pods at a time, follows `pagination.nextCursor` for at most
20 pages, and refuses any page that is not the documented `{"pods": [...],
"pagination": {...}}` shape, a cursor longer than 512 characters, or one that cannot
be encoded. A list read that fails (a transport error, 429, 5xx or 404) is read again
until the 60-second deadline. A definite HTTP 4xx rejection other than 408 reports the
status without claiming that cleanup of an allocated Pod failed, followed by the
title, detail and first three `errors` of RunPod's `application/problem+json` body
(RFC 9457) when it sends one. Fixed controller failure reasons are shown; arbitrary
transport/subprocess exception text is hidden, and the only RunPod text ever shown is
that problem body: it is stripped of terminal controls and credential patterns like the
remote stderr tail below, the API key is removed from it (after the controls are
stripped, in its plain, percent-encoded, base64 and lower-case spellings), and it is
capped at 400 characters. Any other error body is never shown. The key travels only
in an unredirected `Authorization: Bearer` header, and each request carries
`User-Agent: soup-cli/<version>`, which names the client and its version and nothing
about the user or the machine.
Keep the controller running; force-killing it or losing API access can leave cleanup
unconfirmed. An unconfirmed cleanup exits nonzero and prints a CRITICAL line that
names the Pod id or ids known, says the Pod "may still be running and billed", and
asks you to look for the Pod named `soup-<run>` in your RunPod console (no address is
built from anything RunPod sent). A single interrupted SSH training session is failed rather
than retried, to avoid duplicate training. Keepalive probes run every 30 seconds
with six missed probes allowed (roughly three minutes); the training command has
a 25-hour timeout. Artifacts are copied only after a successful training command,
with one SCP attempt capped at 15 minutes. A failed copy still terminates the Pod,
so an incomplete download cannot be recovered from that Pod afterward. A copy retry
window remains unimplemented.

When the remote training command exits nonzero, the controller prints the last
50 lines of its stderr, capped at 50 KB, before deleting the Pod. Unsafe terminal
controls are removed using the same character policy as `utils/terminal.py` (TAB is kept),
and Rich markup is displayed literally. URL user information and common token
patterns are replaced with `<redacted>` before local truncation. This pattern-based
masking does not cover scheme-less `user:pw@host`, raw `#` or `?` in URL user
information, or other token families such as standalone GitHub `ghp_` or AWS
`AKIA` tokens. If the remote byte limit cuts a log line, that partial line is
omitted so a credential cannot lose its identifying prefix. This preserves pip
diagnostics; when training itself fails, the remote script also sends the bounded tail of
`train.log` to stderr. A timeout names the SSH readiness probe (30 seconds) or the
remote training command (25 hours). The diagnostic tail does not preserve the Pod
or claim successful artifact retrieval.

**RunPod retired its REST API v1 on 2026-11-15.** Earlier releases of soup-cli call it,
so `--cloud runpod --cloud-submit` cannot create a Pod with them; upgrade with
`pip install -U soup-cli`. This controller uses REST API v2
(`https://api.runpod.io/v2`). If RunPod answers the Pod create with a redirect (which
the controller never follows), or with HTTP 404 or 410 whose body is not RunPod's own
`application/problem+json`, the controller stops at once with one message that says
RunPod has probably retired or moved the API, names
`soup train --cloud runpod --cloud-submit`, and points at
`pip install -U soup-cli` or a Pod you start yourself in the RunPod console. No Pod is
created and none is cleaned up, so the exit code is 1 and the notice "RunPod create
request rejected; no Pod to clean up." follows. The named message is given only when the
create itself is answered that way: an ordinary v2 not-found (an unknown GPU type, say)
carries a problem body and is shown with its text instead, still as a rejected create.
The Pod list is read only to reconcile a lost create and to confirm a deletion, so a
404 there is retried like any failed read and, if it persists, ends in the CRITICAL
line above, not in a clean exit.

**Not yet live-validated.** Tests use local mocked API/SSH transports. The v2 client is
implemented against the published v2 reference; not exercised against the live service
(its request and response fixtures are copied from RunPod's documented examples of
2026-11-15, not from a live call). The code
PR does not include a paid run; provider execution, GPU behavior, retrieval and
billing termination remain a separate live-validation task, per #264's ruling.
That first live run (#2098) should also record the image's externally-managed
Python marker and SSH `PATH`, to establish whether the image needed the venv
workaround tracked in #2192, and show whether `ssh.direct.host` is ever a host name
(the controller connects only to an IP literal and refuses anything else).
API contract: [RunPod REST v2 OpenAPI](https://docs.runpod.io/api-reference-v2/openapi.json),
[migration from v1](https://docs.runpod.io/api-reference-v2/migrate-from-v1),
[SSH setup](https://docs.runpod.io/pods/configuration/use-ssh).

### Lambda Cloud

Lambda uses an instance rather than a serverless function. The generated local controller sends a
secret-free cloud-init script as API `user_data`, waits for it over SSH, copies the configured
output back, and requests instance termination in a `finally` block. The controller polls training
status over short SSH connections with keepalive probes rather than holding a single persistent
session open. It tolerates transient network drops and disconnects for up to 15 minutes with exponential
backoff before terminating the instance to prevent runaway billing. Keep the controller running
until it reports that termination succeeded; shutting down the guest does not terminate billing.
Pressing Ctrl+C during `--cloud-submit` interrupts the controller, which still runs that `finally`
block, and `soup` waits for it to terminate the instance and exit rather than killing it; the only
way to skip that cleanup is to kill the controller process itself (for example with `kill` from
another terminal), which can leave the instance running. If remote training fails with a non-zero exit
code, the controller fetches the last 50 lines of `/home/ubuntu/soup/train.log` over SSH (capped at 50 KB
and sanitized of terminal control sequences) and prints them before terminating the instance so
the root cause is immediately visible. The log is created before the first step that can fail and
holds the `apt-get` and `pip install` output as well as `soup train` output, so an early install
failure (for example a `Requires-Python` mismatch) is shown instead of an empty tail.

Register the public half of an SSH key with Lambda first, then set:

```bash
export LAMBDA_API_KEY=...
export LAMBDA_SSH_KEY_NAME=my-lambda-key
export LAMBDA_SSH_PRIVATE_KEY=/path/to/private-key
export LAMBDA_REGION=us-tx-1  # optional; defaults to us-tx-1
soup train --config soup.yaml --cloud lambda --gpu a100 --cloud-submit
```

`--gpu` accepts: `a10` / `a100` / `a6000` / `h100`. Lambda output paths must be relative, without
`..` and without a path part starting with `-`, so the controller can copy the artifact back
safely; planning refuses any other output path. SCP separates options from its operands with `--`.
`ssh` and `scp` run by the absolute path found in an absolute `PATH` entry (the current directory
and relative entries are not searched), with the controller's environment minus `LAMBDA_API_KEY`.
When either is missing, the controller prints "OpenSSH ssh and scp must be installed and on PATH
before Lambda submission." and exits 2 before launching an instance. The API key stays on the
caller and is never embedded in cloud-init or instance logs.

The Lambda submission path still requires the paid live-validation checklist in #1280 before
it can be described as provider-validated. Plan-only rendering and the lifecycle boundaries are
covered by offline tests.


## Chat with your model

Chat displays model paths, loader diagnostics, system-prompt receipts and assistant
replies literally, with terminal controls and bidi marks removed from the display.
The model's input history and the values passed to its loaders retain their original text.

```bash
# Chat with a LoRA adapter (auto-detects base model)
soup chat --model ./output

# Specify base model explicitly
soup chat --model ./output --base meta-llama/Llama-3.1-8B-Instruct

# Adjust generation
soup chat --model ./output --temperature 0.3 --max-tokens 256
```


## Push to HuggingFace

```bash
# Upload model to HF Hub
soup push --model ./output --repo your-username/my-model

# Make it private
soup push --model ./output --repo your-username/my-model --private

# Group into a Collection
soup push --model ./output --repo your-username/my-model \
    --collection your-username/my-collection-abc123
```


## HuggingFace Hub Deep Integration

Soup treats HF Hub as a first-class artifact backend. One env var, one flag,
no token flags to plumb — all operations respect cached login credentials by
default. Run `hf auth login` with `huggingface-hub` 0.34 or newer, or
`huggingface-cli login` with older versions.

```bash
# Self-hosted Hub: set once, every command routes there.
export HF_ENDPOINT=https://hf.internal.example.com

# Auto-push each save_steps checkpoint to HF as a 'checkpoint-<N>' branch.
# A repository this creates is private.
soup train -c soup.yaml --push-as your-username/my-model

# Create that repository public instead.
soup train -c soup.yaml --push-as your-username/my-model --push-public

# Resume from the latest branch pushed above.
soup train -c soup.yaml --push-as your-username/my-model --hf-resume

# Upload a local JSONL file as an HF dataset repo.
soup data push --input train.jsonl --hf-dataset your-username/my-dataset

# Wrap your fine-tuned model in a Gradio chat Space in one command.
soup deploy hf-space \
    --model your-username/my-model \
    --space your-username/my-chat-space \
    --template gradio-chat

# Or a Streamlit app:
soup deploy hf-space \
    --model your-username/my-model \
    --space your-username/my-chat-space \
    --template streamlit-chat
```

**Repository visibility:** a repository that `--push-as` creates is private. Pass
`--push-public` to create it public instead; the flag needs `--push-as` and is refused
without it. A repository that already exists is used as it is: its visibility is not
changed whether or not `--push-public` is given. One line before training starts says
what happened:

- `Created private Hub repository <repo>.` or `Created public Hub repository <repo>.`,
  printed only when the Hub confirmed that this run created the repository;
- `Using existing Hub repository <repo> (private); its visibility is unchanged.` or
  `... (public); ...` when the repository already existed and its visibility could be
  read, and `Using existing Hub repository <repo>; its visibility is unchanged.` when it
  could not (for example a token that cannot read it). A repository another run created
  a moment earlier is reported this way too, never as created by this run.

If the Hub refuses to create a private repository (a plan limit, or a token without
permission to create one), the run says so, names the repository and turns auto-push off;
it does not create a public repository on its own. Pass `--push-public` to create a public
one, or create the repository yourself first and run again. `--hf-resume` only reads the
repository; a repository it finds missing is created by the same rule when training starts.

**Hugging Face Space hardware:** pass `--hardware <slug>` to `soup deploy hf-space` when creating a Space (for example, `--hardware zero-a10g`). The value must be a lowercase hardware slug; available tiers and account access are determined by Hugging Face. Some accounts cannot create a new Gradio or Docker Space on the default `cpu-basic` hardware and receive HTTP 402; choose a tier your account can use with `--hardware`. For an existing Space, `create_repo(..., exist_ok=True)` returns without changing its hardware, so this option applies only when the Space is created. For `zero-*` hardware, the built-in `gradio-chat` template uses `@spaces.GPU` and includes `spaces` in its generated requirements. The built-in `streamlit-chat` template is refused with ZeroGPU. A custom `--template-dir` is uploaded as-is; `--hardware` selects only the Space tier. For `zero-*` hardware, Soup warns before confirmation that the custom template must use Gradio, include `spaces` in `requirements.txt`, and decorate GPU-dependent functions with `@spaces.GPU`.

Hugging Face no longer creates new Spaces with the Streamlit SDK. Soup keeps `streamlit-chat` available for existing deployments and prints a deprecation warning for it and for custom template directories detected as Streamlit in v0.78.0. Use `--template gradio-chat` (or a custom Gradio template) for new Spaces. If the Hub response names the `sdk` field and an SDK value, Soup identifies the Streamlit refusal, suggests `gradio-chat`, and includes the Hub response; unrelated Hub errors keep their usual message.

**Auto-resume workflow:** if training crashes, the next `soup train ... --push-as
... --hf-resume` call picks up the latest `checkpoint-<N>` branch from your HF
repo and downloads it back to `output_dir`, then resumes — no manual copy /
paste of checkpoint paths. Cwd containment and `local_dir_use_symlinks=False`
prevent filesystem escape from a crafted repo.

**Auth** follows standard HF conventions: `HF_TOKEN` env var > `HUGGINGFACE_HUB_TOKEN`
> `~/.cache/huggingface/token` (set by the Hub login command) > `~/.huggingface/token`.
No custom token flags. The deprecated `--token` on `soup push` still works but emits
a warning.

**Model card v2** is auto-generated on first push: it reads sidecar
`training_config.yaml` / `soup.yaml` to surface `task` / `base` / `lr` /
`optimizer`, and accepts an optional eval scorecard (markdown table).
Markdown-active chars in task names and scores are neutralised for safe
rendering on HF Hub.


## Resume Training

Resume a training run from a checkpoint:

```bash
# Auto-detect latest checkpoint in output directory
soup train --config soup.yaml --resume auto

# Resume from a specific checkpoint
soup train --config soup.yaml --resume ./output/checkpoint-500
```

For single-process Transformers SFT and continued pretraining, an explicit local
resume checks the standard unsharded Trainer checkpoint, including a LoRA training
checkpoint. If only one of `optimizer.pt` and `scheduler.pt` is present, Soup
names the missing file and stops before training. Choose an intact checkpoint to
continue with the saved optimizer and learning-rate schedule. Both files can be
absent from an intentional model-only save. Those saves, auto and Hub selection,
and sharded or DeepSpeed checkpoints keep their existing loader behavior.

`backend: mlx` writes and resumes a different checkpoint shape: a
step-numbered `NNNNNNN_adapters.safetensors` file (or the final
`adapters.safetensors`) directly under `output`, not a `checkpoint-N`
directory. `--resume auto` and `--resume ./output/0011800_adapters.safetensors`
both work; `--resume ./output/checkpoint-500` does not, because MLX never
writes that shape. This is a weights-only warm start — mlx-lm's LoRA trainer
exposes no optimizer state or step count, so the resumed run starts counting
from step 0 regardless of how far the checkpoint got.

`task: unlearn` refuses `--resume` / `--hf-resume`, because it writes no checkpoints.

`task: ppo` refuses `--resume` / `--hf-resume` too, before it reads the dataset or loads a model: trl's PPO trainer cannot continue from a checkpoint, so a resumed run would start again from step 0 and write over the files already in `output`. `--hf-resume` is refused even when the Hub has no checkpoint branch, where it would have trained fresh. Remove the flag to start a new run, or point `output` at a new directory to keep the old one.


## Run Management & Cleanup

LLM training generates massive checkpoint files. Soup automatically manages an SQLite database of your training loss and metrics, empowering you to safely reclaim disk space once training is complete.

```bash
# List all historical training runs
soup runs

# Compare two differing experiments side-by-side
soup runs compare run_202611... run_202612...

# Intelligently clean up redundant checkpoints
# (Preserves the final model and the checkpoint with the lowest loss)
soup runs clean run_202611...

# Preview space that would be reclaimed across ALL experiments
soup runs clean --all --dry-run
```

By default, the `clean` command operates in "surgical mode" (`--keep-weights`), deleting huge optimizer state files (`optimizer.pt`) from lesser checkpoints to save gigabytes, but keeping their lightweight evaluation weights just in case you want to load them later. Pass `--no-keep-weights` to delete whole non-best checkpoints instead (the checkpoint with the lowest loss is always kept); combine it with `--dry-run` to see what would go first. The checkpoint kept whole is the one with the lowest loss recorded at its step. When no checkpoint has a recorded loss, for example in a run shorter than `logging_steps`, which logs none, it is the latest checkpoint, and `clean` says so. When several runs share an output directory, `clean` keeps that checkpoint whole for every run recorded there, including runs you are not cleaning, and deletes each file once.

`soup runs compare` keeps the side-by-side run summary and lists all differences
in the stored config, including nested settings such as `training.lora.dropout`
and `training.seed`. Lists are compared as whole values. `<not stored>` means a key
is absent; `null` is a recorded JSON null. Missing or invalid historical configs
are reported as unavailable rather than identical. The summary also shows the
recorded training-data SHA-256, or `unknown` when no hash was captured.
Evaluation comparison uses the latest stored score for each benchmark and run,
with the signed difference **right minus left**; `-` means that side has no score.
This reads local experiment records without a registry push, rerunning evaluation
or hashing the current dataset. It does not establish that two evaluation runs
used the same scorer or data. The `Code commit` and `Code state` rows show the
startup observation described under [Recorded project code](#recorded-project-code),
not proof that the code was identical.


## Alternative Model Hubs

Set `training.hub` in your `soup.yaml` to download from / push to a non-HuggingFace hub. Useful in regions where HF Hub is unreachable or blocked.

```yaml
training:
  hub: modelscope   # or 'modelers' (Openmind), default 'hf'
```

Override the endpoint via env var:

```bash
export MODELSCOPE_ENDPOINT=https://my-mirror.example.com
export MODELERS_ENDPOINT=https://corp-modelers.internal   # HTTPS only for non-loopback
soup train --config soup.yaml
```

The endpoint validator follows the same SSRF rules as `HF_ENDPOINT`: only `http`/`https` schemes; plain HTTP allowed only for `localhost` / `127.0.0.1` / `::1`; private and link-local IPs (RFC1918, 169.254/16, etc.) rejected on plain HTTP. `backend: mlx` is incompatible with non-HF hubs (`mlx-lm` only downloads from HF Hub).

ModelScope and Modelers downloads and uploads route through live, lazy-imported SDK adapters. The
HF path remains the default, and MLX remains HF-only.

`soup push --hub modelscope` authenticates with `--token` or `MODELSCOPE_API_TOKEN`; `--hub modelers`
with `--token` or `MODELERS_TOKEN`. Neither reads `HF_TOKEN`.


## TensorBoard Integration

Log training metrics to TensorBoard for local visualization:

```bash
# Enable TensorBoard logging (requires: pip install tensorboard)
soup train --config soup.yaml --tensorboard

# View logs
tensorboard --logdir ./output/runs/
```

> **Note:** `--tensorboard` and `--wandb` cannot be used together. Pick one.


## Weights & Biases Integration

Send training metrics to [W&B](https://wandb.ai/) for cloud-based experiment tracking:

```bash
# Enable W&B logging (requires: pip install wandb)
soup train --config soup.yaml --wandb
```

Make sure `WANDB_API_KEY` is set or run `wandb login` first.


## Ready-Made Recipes

80 pre-built configs for popular models — no guessing hyperparameters:

```bash
# List all recipes
soup recipes list

# Preview a recipe
soup recipes show llama3.1-8b-sft

# Use a recipe (writes soup.yaml)
soup recipes use llama3.1-8b-sft

# Search by task or keyword
soup recipes search --task grpo
soup recipes search "reasoning"
soup recipes search --size 7b
soup recipes search "medical"
soup recipes search "vision"

# Check every shipped config can attach its LoRA adapter (no weights downloaded)
soup recipes verify
soup recipes verify --config soup.yaml
soup recipes verify --json    # one row per config on stdout, for CI
```

`recipes use --output` keeps the requested filename and writes the recipe's YAML unchanged.
Receipts and errors display brackets literally and strip terminal control characters only from
the display.

**What's covered:**

| Category | Models |
|---|---|
| **General SFT / DPO / GRPO / KTO / ORPO / SimPO / IPO / PPO / Embedding / Pretrain** | Llama 3.1 / 3.2 / 4, Qwen 2.5 / 3, Mistral, Gemma 3, Phi-4, DeepSeek R1 / V3 |
| **Vision (multimodal)** | Llama-3.2-Vision (11B + 90B), Pixtral-12B, Qwen2-VL (7B + 72B), InternVL 2.5, MiniCPM-V 2.6 |
| **Audio (speech)** | Qwen2-Audio, SeamlessM4T v2 (translation), Whisper-large-v3 (ASR) |
| **Reasoning** | All 6 DeepSeek-R1-Distill sizes (Qwen 1.5B / 7B / 14B / 32B + Llama 8B / 70B), Qwen3-Coder 30B, Qwen3-30B-A3B reasoning, Phi-4 reasoning |
| **Small / edge / mobile** | SmolLM2 (135M / 360M / 1.7B), Qwen2.5 (0.5B / 1.5B / 3B), Gemma 2 2B, Phi-3.5-mini, Llama-3.2 (1B / 3B) |
| **Domain specialists** | BioMistral 7B, Meditron 7B (medical) — CodeLlama (13B / 70B), Magicoder 6.7B (code) — Mathstral 7B (math) — Llama-2-13b-finance (FinGPT-style starter) — Nemotron-4 340B |
| **Multimodal reasoning** | Llama-3.2-Vision GRPO |
| **Multi-GPU** | llama3-70b-fsdp2, qwen3-32b-zeropp, deepseek-v3-pipeline |
| **Apple Silicon (MLX)** | llama3.1-8b / qwen3-8b / gemma3-9b SFT-MLX |
| **Tool-calling / agentic** | qwen3-8b-tools, llama4-scout-tools |


## Hyperparameter Sweep

Search for the best hyperparameters:

```bash
# Grid search over learning rate and LoRA rank
soup sweep --config soup.yaml --param lr=1e-5,2e-5,5e-5 --param lora_r=8,16,32

# Random search with max runs
soup sweep --config soup.yaml --param lr=1e-5,2e-5,5e-5 --strategy random --max-runs 5

# Preview without running — validates first (#642): an unknown config key is
# refused exactly as `train --dry-run` refuses it, and a --param naming no
# config field exits non-zero before any grid is printed
soup sweep --config soup.yaml --param lr=1e-5,2e-5 --param epochs=2,3 --dry-run

# Early stopping: skip remaining runs if loss exceeds 1.5x best
soup sweep --config soup.yaml --param lr=1e-5,2e-5,5e-5 --early-stop 1.5
```

Every arm builds the trainer `soup train` builds for the config's `task` and
`backend`, so an arm on a `task: distill` config distills, and an arm on
`backend: mlx` uses the MLX wrapper.

Use only one spelling per parameter in `--param` or a standalone sweep file.
For example, supplying both `lr` and `training.lr` is refused before the grid
is shown or training starts. Use either spelling on its own.

The summary ranks the arms by their last validation loss when every ranked arm
recorded one (`data.val_split` above 0, the default 0.1). It ranks by final training
loss, as before, in two cases. One is when any ranked arm has no validation loss, or its
last one is not a finite number. The other is when the sweep changes a `data.` setting
such as `data.val_split` or `data.max_length`, because then each arm measures
validation loss on different rows.
The `data.replay` settings are the exception: replay rows go into the training split
only, so every arm keeps the same validation rows and the ranking stays on validation
loss.
Failed arms and arms with no finite training loss are listed last and never ranked, as
before. A line under the table names the metric it ranked by, and the `Best run` line
names the table's first row. The training loss keeps falling while a run memorizes its
data, so on training loss the arm with the most epochs tends to rank first.
`--early-stop` still compares final training losses.


## Model Comparison

`soup diff` displays paths, prompts and generated replies literally, preserving emoji
aliases and backslashes while removing terminal controls and bidi marks from the display.
Model loading, generation inputs, metrics and saved JSONL retain their original values.

Compare outputs of two models side-by-side:

```bash
# Compare with inline prompts
soup diff --model-a ./model_v1 --model-b ./model_v2 --prompt "Explain gravity"

# Compare with a prompts file
soup diff --model-a ./base --model-b ./finetuned --prompts test_prompts.jsonl

# Save results
soup diff --model-a ./a --model-b ./b --prompts prompts.txt --output results.jsonl
```


## Quickstart Demo

Run a complete demo in one command — creates sample data, config, and trains a tiny model:

```bash
# Full demo (creates data + config + trains TinyLlama)
soup quickstart

# Just create files without training
soup quickstart --dry-run

# Skip confirmation
soup quickstart --yes
```


## Health Check

Check your environment for compatibility issues:

```bash
soup doctor [--nccl]
```

Shows: Python version, GPU availability, system resources (RAM/Disk), all dependency versions, and fix suggestions. Use `--nccl` to measure and check multi-GPU communication bandwidth against expected hardware ceilings.

With `soup doctor --config soup.yaml`, the declared support report lists only
explicitly written, active settings that differ from their schema defaults.
Writing a default counts as leaving it unwritten, so a full YAML dump and its
minimal source have the same report; `seed: 0` still counts because the seed
default is unset. Settings refused at config load are not listed as doctor rows:
their active values fail before the report can run. This report describes the
reviewed gaps, not a guarantee that every unlisted setting is supported.
For a combination without a reviewed table, the config check says that the
task and backend (and the modality, when it is not text) have not been
reviewed for ignored settings. The
Transformers text SFT table covers 19 other-task settings, including
`dpo_beta`, `grpo_beta`, `embedding_loss` and `reward_model`. These settings can
load on text SFT but are used by other trainers.

### GPU diagnostics

When an NVIDIA GPU is available, `soup doctor` reports its compute capability
and architecture family, whether the installed PyTorch build contains native
or PTX support for that architecture, and the hardware/software gates for
BF16, FP8, and NVFP4. A missing architecture warning includes a CUDA-enabled
PyTorch reinstall hint based on the CUDA version reported by the driver. When
the driver version cannot be mapped to a supported wheel, the hint remains
actionable without constructing a `whl/None` URL.

If `nvidia-smi` detects a card but `CUDA_VISIBLE_DEVICES=-1` or an invalid
device list hides every card from PyTorch, `soup doctor` reports that setting
and recommends unsetting it, without suggesting a PyTorch reinstall. This
includes an empty value, a negative or out-of-range first index, and a word
such as `NoDevFiles`. CUDA exposes the devices before the first invalid entry:
`-1,0` hides every card, while `0,-1` leaves device 0 visible. GPU/MIG UUID
selectors retain the existing diagnostic; their validity is not checked here.


## Version Info

```bash
# Basic version
soup version

# Machine-readable output
soup version --json
# -> {"version": "0.26.0", "python": "3.11.5", "platform": "linux"}

# Full system info (useful for bug reports)
soup version --full
# -> soup v0.26.0 | Python 3.11.5 | CUDA 12.1 | extras: serve, data

# Full system info in JSON
soup version --full --json
# -> {"version": "0.26.0", "python": "3.11.5", "platform": "linux", "torch": "2.2.0", ...}
```


## Error Handling

`soup bench infer` and `soup bench train` show model names, paths, diagnostics and
report receipts literally, preserving emoji aliases and backslashes. Terminal controls
and bidi marks are removed from the display only; measurement inputs and JSON reports
keep their original values.
Backend parsing and its diagnostic messages retain their existing behavior.

If an HTTP client fails to provide status metadata, Soup can still recognize explicit
HTTP 401 or 403 wording in the error message and show an authentication or permissions hint.

Soup shows friendly error messages by default (2-3 lines with a fix suggestion). For full tracebacks:

```bash
# Global flag goes BEFORE the command
soup --verbose train --config soup.yaml

# Works with any command
soup --verbose eval benchmark --model ./output --benchmarks mmlu
```

> **Note:** `--verbose` is a global flag — it must go **before** the command name, not after.


Config-loader diagnostics display paths, keys and values literally, including emoji
aliases and backslashes. Terminal controls and bidi marks are removed only from the
display; loaded config values and API/UI exception messages retain their original text.

## Unknown config keys

Every config model used to run with Pydantic's default `extra="ignore"`, so a key the
schema did not declare was dropped without a word. `soup train --dry-run` printed
"Config valid. Ready to train!", the run exited 0, and the requested setting was simply
never applied — `quantizaton: none` trained 4-bit quantized when full precision was
what you asked for, `gradient_checkpoint: true` did no checkpointing, `max_len: 512`
truncated at 2048.

Loading a config now refuses every key it cannot place, in **one** report per load,
with the field you probably meant:

```
Config validation error:

  unknown config key 'data.max_len' - did you mean 'max_length' or 'video_maxlen'? Refused.
  unknown config key 'training.learning_rate' - use training.lr. Refused.
  unknown config key 'training.quantizaton' - did you mean 'quantization' or 'quantization_aware'? Refused.
```

Known foreign parameter names (such as Hugging Face `learning_rate` or `num_train_epochs`), and one-edit typos of them, get an authoritative `use <field>` hint instead of a guess; a name that is merely similar gets the "did you mean" ranking over the fields Soup declares. A Hugging Face name with no Soup counterpart (`per_device_eval_batch_size`, `warmup_steps`) gets a sentence saying so, at the top level and under `training:` alike, and no replacement field.

**Since v0.75 an unknown config key refuses the load.** v0.74 shipped the same report
as a warning that named this deadline, so there was exactly one release of notice —
deliberately, because a config written against a newer Soup has to keep running on an
older wheel for at least one release. The refusal is the same everywhere a `SoupConfig`
is built from a file or a string: `soup train` exits 1 before the training stack is
imported, `soup sweep` / `soup doctor --config` / `soup ship --config` / `soup plan` /
`soup apply` refuse the same way, and the Web UI / API loader raises `ValueError` with
the same text (the Web UI shows it). Nothing is defaulted and nothing is guessed: the
suggestion is a hint for you, not a substitution the loader makes. A root-level `lora:`
block is not an unknown key — the schema has accepted that spelling and moved it under
`training` since v0.40.1, and the detector applies the same remap before it looks.

A config that names a key your installed Soup does not have usually means one of two
things: a typo (take the suggestion), or a field added after your version shipped
(`soup version` against the [changelog](../CHANGELOG.md) will say which). A config
that must stay loadable on v0.74 as well needs the key removed, not renamed — v0.74
warns and ignores it, v0.75 refuses it, and neither applies it.

**`soup sweep` never had the warning period.** A `--param` that matches no config
field has been a hard error since v0.74:

```bash
soup sweep --config soup.yaml --param lora_rank=8,16   # the field is training.lora.r
# sweep parameter does not match any config field: unknown config key 'lora_rank' - refused.
# Check the spelling against the docs or a `soup init` template; a key from a newer Soup needs an upgrade (`pip install -U soup-cli`).
echo $?   # 1
```

The whole sweep is refused before the first arm starts, and the command exits non-zero, so
a scripted or CI-driven sweep fails rather than reporting a grid of arms that each failed
for the same reason. A sweep whose swept knob is never applied produces arms that are all
identical, so there is no partially-useful result to preserve by continuing.


## Numeric config validation

An integer beyond the floating-point range is refused during config validation,
with the field named: for example, `training -> grpo_beta: grpo_beta must be finite`.
This also applies to learning rates in `training.lr_groups` and probabilities in
`data.interleave`. Use a finite value in the field's documented range. Staged fields
such as `training.lr_groups` keep their existing "accepted but read by nothing"
refusal first; remove those fields from the config.


## Config size limits

A config file may be at most 1 MiB, nest mappings and lists at most 100 levels,
and expand through anchors, aliases and `<<` merge keys to at most one node per byte plus 10,000.
A file over a limit is refused with a message naming the file and the limit (`soup ship`: 4 MiB).


## External programs

Soup starts the external programs it uses (`nvidia-smi`, `git`, `docker`, `ollama`, `gh`, the
Modal CLI, `trtllm-build`, the llama.cpp binaries, `accelerate` for `soup train --gpus`, the
`soup adapters bisect --eval-command` program, and `ssh` / `scp` in the RunPod and Lambda
controllers) by the absolute path found in an absolute `PATH` directory, searching the directories
in order. Empty and relative `PATH` entries (`.`, `bin`, and on Windows `\bin` or `C:bin`) are not
searched, and neither is the current directory. A program that is only in the current directory
or in such an entry is not found: put the program's directory on `PATH` as an absolute path.
On Windows `soup` also sets `NoDefaultCurrentDirectoryInExePath=1` for itself when it is not
set, so a program started by bare name by Soup's libraries or by a program Soup starts (an eval
or reward script included) is not looked for in the current directory either, as on Linux and
macOS. A value already set is kept, and Windows leaves the current directory out for any
non-empty value, `0` included, so no setting brings the old search back: to run a program from
the current directory, give its path (`./tool.exe`, or an absolute path in quotes) or put the
directory on `PATH` as an absolute path. `soup adapters bisect --eval-command` uses native command-line splitting:
POSIX quoting on Linux/macOS and Microsoft C runtime quoting rules on Windows (where
double quotes group arguments anywhere within an option like `--opt="a b"`, a single quote
opens a group only at the start of a word like `'{ckpt}'` whereas inside a word it is an ordinary
character, and backslashes are literal unless preceding a double quote; use double quotes for
`--opt="a b"`), preserving backslashes in `.\tool.bat` and `C:\tools\tool.bat`.
Quote a program path containing spaces.
The template is split once before checkpoint substitution; checkpoint text remains one
argument even when it contains spaces or quotes. No shell interprets that text. A missing
or unstartable program is an invocation error (exit 2), with no bisect verdict or result
file; a program that starts and exits nonzero still means a failing checkpoint.


## Experiment Tracking

Every `soup train` run is automatically tracked in a local SQLite database (`~/.soup/experiments.db`).

### Recorded project code

For local `soup train` execution, Soup records the full Git HEAD commit of the
directory the command starts in, plus `clean`, `dirty` or `unknown`. The observation
is taken before dataset/model setup writes artifacts. It follows Git discovery
from that directory, including subdirectories, detached HEADs and linked worktrees;
it is not the commit of Soup's installation, the config file's directory or the
model's Hugging Face repository. `dirty` includes staged, unstaged and untracked
files; ignored files do not count. `soup runs show` and `soup runs compare` show the
saved values even after the working tree has moved on. In particular, an untracked
`soup.yaml` or output directory makes the observation dirty.

Git is optional: unavailable Git, a non-repository directory, an unborn HEAD,
failed probes or a changing HEAD record `unknown` without stopping training. The
read-only local probe has a two-second total deadline and makes no network calls.
A large repository whose status scan exceeds that deadline also records `unknown`.
`soup sweep` arms call `start_run` directly and leave both code fields unknown.
If repository-local or worktree configuration (including its includes) defines a
content-filter driver, Soup skips status and records an unknown state while keeping
the commit, so observing a run does not execute that filter.
Every Git call disables repository-configured filesystem monitoring and optional
index updates; Git's `safe.directory` ownership checks are not overridden. Only a
bounded prefix of status output is read, and the child is stopped as soon as a
change is observed. Soup stores only the full 40- or 64-digit hexadecimal commit
and the dirty flag, never a remote URL, branch name, file name or diff. The commit
is validated before recording and again before display; malformed observations
in an edited database display as unknown.

The nullable `runs.code_commit` and `runs.code_dirty` columns are added to existing
databases in place; older rows remain unknown, never backfilled from today's
checkout. Restarting a preallocated run ID clears its previous code observation.
This is startup provenance, not a reproducibility guarantee: Soup does not archive
the diff or untracked file contents, freeze concurrent edits, or add these fields
to portable model artifacts or reproducibility receipts in this version. Remote
cloud submission and direct trainer-wrapper calls do not establish this local
CLI observation.

### Recorded base identity

For single-process Hugging Face loads on the Transformers backend (resident or
layer-streamed), `soup train` resolves
the base's commit once, immediately before its first model/tokenizer/processor/config
load, and passes that commit to the run's subsequent base loads. The original `base`
name stays in the config and experiments row; unrelated teacher, reward and scorer
repositories do not receive its revision. `soup runs show` displays the revision and
its source.

Layer streaming pins its tokenizer, architecture config, probe/final meta
skeletons and both checkpoint download passes. Known Hub commits use separate
shard and materialized-weight cache slots; repeated loads of one commit reuse
its slot. Local paths and unknown revisions retain the existing cache behavior.
The config, PEFT base name and run metadata continue to name the original base.
The first pinned streamed run after upgrading re-shards and re-copies the base
into the new `<slug>@<commit>` cache slots, costing disk space and time; old slots
are left in place.

Single-process native MLX `soup train` uses the same identity on the backend's
supported text tasks and scalar preference aliases. Soup qualifies the provider
already imported by mlx-lm before the first optional revision lookup; changing
`MLXLM_USE_MODELSCOPE` after import does not change that provider. The first RoPE
`config.json` read (both cache-first and download fallback) and mlx-lm's model,
weights and tokenizer load receive the same resolved commit. A failed download
at that commit does not retry the moving default branch. Model config overrides
and dense SFT's effective-config return are preserved. Unqualified providers or
distributed launcher environments record no bound Hub revision and print why,
without initializing an Accelerate group or introducing a new load refusal.

The new nullable `runs.base_revision`, `runs.base_revision_source` and
`runs.training_data_sha256` columns upgrade existing databases in place. Historical
rows stay unknown; Soup never fills them from today's Hub state or dataset bytes.
`soup train` fills `runs.training_data_sha256` at startup for a bounded, complete local
text-training source (#2024); every other input stays unknown.

An unavailable/offline Hub metadata lookup preserves the existing load flow and
records an unknown revision. A local `snapshots/<40-hex>` directory records
`base_revision_source: cache_path`: this is a hint derived from the directory name,
**not proof that its local bytes match the Hub commit**. Other local directories
also have unknown content identity. There is no new config field or new default
offline, legacy-export or `--base` refusal.

The saving rank writes `soup_run.json` beside the final training artifact, containing
the schema version, run ID, original base ID, nullable revision/source and nullable
training-data hash. Keep that file when copying an adapter. Shared live-eval loading
and GGUF's adapter-merge path can then reuse a matching recorded Hub commit without
access to the original experiments database. An explicit different base or missing,
malformed or future-version metadata keeps the existing flow, without guessing a
historical commit. This metadata is provenance, not a signed integrity attestation.
Loading a local adapter folder directly also reuses that commit when its
`adapter_config.json` names the same base and has no conflicting explicit revision;
the tokenizer still comes from the adapter folder.

Single-process Hugging Face Transformers `soup sweep` arms use the same identity
contract. Each arm resolves its own base once, immediately before its first base
load, and pins that arm's model, tokenizer, config, processor and training-time
base loads to that outcome. Arms may name different bases or record different
commits if the Hub moves during a sweep; each arm's `runs` row shows which one it
used. Each completed arm writes `soup_run.json` beside its final artifact, so a
copied adapter retains the commit for `soup merge` and `soup export`. A sweep arm's
training-data hash stays unknown in both its row and file.

Single-process native MLX sweep arms also bind one commit per arm when the
imported MLX-LM loader uses Hugging Face Hub. The commit covers the first RoPE
config read and native model, weights and tokenizer loads. The configured base ID
stays the same in the run row and `soup_run.json`. Local, cached and unknown
identities follow the native training behavior above. If a download of a resolved
commit fails, the arm fails with the download error. Retry when that snapshot is
available.

For a multi-process Hugging Face Transformers `soup train` launch, global rank zero
resolves the base once and broadcasts its nullable result before trainer setup.
Soup initializes or reuses Accelerate's shared process group with Trainer's default
1800-second timeout. The first initialization sets the timeout for every collective,
including later Trainer operations; an existing group keeps its original timeout.
Offline/failed metadata requests
are broadcast as unknown, preserving existing loading behavior. A collective
failure stops the run rather than letting workers resolve independent moving heads.
Ranks compare identity receipts after setup and training; a conflicting loaded
model commit on any rank clears the bound revision for every rank before recording
the final artifact. CPU/Gloo coordination is covered by real two-process tests on
Linux; simulated-rank checks run on every platform. The real cases skip on macOS
and Windows because env:// rendezvous can time out on loaded macOS runners. Rank
failures include both child logs after cleanup. NCCL/FSDP hardware execution is
not established by those tests.

**Remaining boundaries:** Non-HF hubs, Unsloth, distributed MLX and MLX sweep
loads remain unbound and are recorded as such. Independent MLX inference, chat,
serve, merge and export consumers are outside this training binding; a cache-path
hint on any backend is still unverified. Standalone
wrapper invocations and distributed sweep launches do not gain a binding guarantee.
Metadata is written for the final artifact, not each intermediate checkpoint. Other exporters
(including ONNX/TensorRT and native torchao loaders), remote adapter sidecars
and independent teacher/reward/scorer repositories do not gain a binding guarantee.
Evaluation engines that bypass the shared live-eval loader (including lm-eval's
adapter benchmark path and vLLM) also remain unbound in this stage.

```bash
# List all training runs
soup runs

# Show detailed info + loss curve for a run
soup runs show run_20260223_143052_a1b2

# Compare two runs side by side
soup runs compare run_1 run_2

# Delete a run
soup runs delete run_1

# Replay an old run's summary + loss curve from history
soup runs replay run_1
```

For HF Trainer-backed `soup train` runs, `stopped` means the second Ctrl+C
ended training after a successful checkpoint and before the last planned
step. The final artifact and run summary are still saved, and the command's
exit code is unchanged. A normal finish or configured early stop stays
`completed`. `soup runs`, `soup runs show`, and `soup runs compare` show the
recorded status; a `completed` filter does not include `stopped`. Existing
database rows are not reclassified.

The final artifact's `soup_run.json` carries the `stopped` status with it.
`soup ship` and `soup eval` warn about stopped inputs without refusing them
or changing evaluation results. Emitted `soup ship` evidence carries the
notice through offline replay.

Every completed or stopped run also stores an estimated cost (`$` per run) computed from the
captured GPU device name and duration. `soup runs show` renders `—` for CPU /
MPS / unknown GPUs (no fabricated zeros).

A run that observed no loss stores NULL, not `0.0`, in `runs.initial_loss` /
`runs.final_loss`: when a trainer's summary says `loss_summary_kind: unavailable`
(its numeric `initial_loss` / `final_loss` are a `0.0` placeholder), `soup train` and
`soup sweep` persist `None` through `ExperimentTracker.finish_run`, which takes
`Optional[float]` for both. A measured `0.0` stays `0.0`, a diverged `inf` tail is
kept as logged, a NaN end stores NULL for both (SQLite cannot hold a NaN, and a half-NULL pair would contradict the kind below; the completion panel still prints it), and a run-level `train_loss` mean on a run too short to log a step is stored as
before (the trainer's `loss_summary_kind: mean`, stored as `runs.loss_summary_kind = mean`
below). `soup runs` leaves the Loss cell empty for NULL and shows a measured zero; the completion panel prints `Loss: unavailable`; a `soup sweep` arm
with no loss cannot be the best run.

Per-step metric rows follow the same rule. `ExperimentTracker.log_metrics` leaves an
omitted `loss` / `lr` NULL (a NaN reads NULL too, since SQLite cannot hold one; an infinity is kept), and HF's final runtime-summary event (`train_runtime`, the
`train_loss` mean, throughput; it carries no loss, learning rate or gradient norm) writes
no training row and pushes no live event, while the terminal panel keeps showing the last
real values. Its throughput (`train_steps_per_second`) is a measurement and is kept: it is
stored as one row of its own, `kind = summary`, with `loss`, `lr`, `grad_norm`, `val_loss`
and the reward columns NULL and `speed` set (#2810), so a reader that wants the training
curve skips rows whose `kind` is `summary`. A GRPO log that is also this summary can carry
a leftover reward (TRL merges what is still buffered into the next log, and Hugging Face
forces no log on the last step, so a run whose step count is not a multiple of
`logging_steps` has one): that log is written as two rows, the `summary` row as above and
then a `train` row at the same step that carries the leftover reward (`loss`, `lr`, `speed`
NULL), so the reward curve keeps its last point. A log whose only reward entries are not
finite numbers writes nothing beyond the summary row. Every `metrics` row has its own integer `id` (`ExperimentTracker.get_metrics`
returns it, and `GET /api/runs/{run_id}/metrics` passes it through): ids grow with each
row written, so a later measurement at the same or a lower step is a new row with a larger
`id`, and a client can poll with "rows after id N" instead of "steps after step N" (rows
come back ordered by step; sort by `id` for arrival order).

Two nullable columns say what a stored number is, so a reader need not guess. Both are
added in place to an existing `~/.soup/experiments.db` and are NULL on every row written
before they existed; nothing is backfilled. Their values are module constants in
`soup_cli.experiment.row_kinds` and are exactly these:

- `runs.loss_summary_kind` is what `initial_loss` / `final_loss` are. `per_step`: the first
  and last measured per-step loss (or the one logged step). `mean`: a run too short to log a
  step, whose two columns hold the run-level `train_loss` mean, not a per-step loss.
  `unavailable`: the run observed no loss (or only a NaN one) and both columns are NULL; a
  pair is never stored with one NULL end. `soup train` and
  `soup sweep` write it through `ExperimentTracker.finish_run(..., loss_summary_kind=...)`
  from the trainer's summary (`delta` and `single` are `per_step`).
- `metrics.kind` is what a metrics row is, and the live `metric` event beside it carries the
  same `kind`. `train`: a training log, whose loss / lr / grad norm that log measured.
  `eval`: an evaluation, carrying a `val_loss` or `val_reward`; its `loss` / `lr` are the
  last measured training values carried into the row, not a measurement of the evaluation.
  `summary`: a run-level summary row, written by the HF callback for HF's final runtime
  event when it carries `train_steps_per_second`: `loss`, `lr`, `grad_norm` and the
  validation columns are NULL, `speed` is the throughput, and `step` is the last step. Every
  in-repo writer (the HF callback and the MLX and PPO loops) states its kind through
  `ExperimentTracker.log_metrics(..., kind=...)`; `get_metrics`, `GET /api/runs/{run_id}`
  and `GET /api/runs/{run_id}/metrics` return the columns, and an unknown value raises
  `ValueError` before anything is written.

A reinforcement-style run records its per-step training reward in two more nullable columns of
`metrics`: `metrics.reward`, the mean reward over the logging window that ends at the step
(higher is better; TRL averages what it collected since the previous log), and
`metrics.reward_std`, where the trainer logs one (GRPO: the window mean of the per-batch
standard deviations). Both are appended after every
existing column, added in place to an existing `~/.soup/experiments.db`, and NULL on every row
written before they existed (nothing is backfilled). NULL means "not measured", never a zero:
every run that is not reinforcement-style, a row whose log carried no reward, a value that is
not a number (a `bool`, a string) and a value that is not finite (NaN, an infinity; the row is
kept and the cell is NULL) all read NULL. The tracker, the callback and the live event share one
allowlist of the trainer's log keys, exact names only, in `soup_cli.experiment.reward_columns`
(the keys are those TRL 0.29.1 writes, read from its source; PPO and online DPO have not
been run end to end against this mapping):

| trainer | log key | column |
|---|---|---|
| `grpo` | `reward` | `reward` |
| `grpo` | `reward_std` | `reward_std` (NaN for a batch of one, stored as NULL) |
| `ppo`, and `online_dpo` scored by a reward model or function | `objective/scores` | `reward` |

When a log carries both `reward` and `objective/scores`, `reward` wins. Nothing else is
mapped: DPO's implicit `rewards/chosen` / `rewards/margins`, the KL-shaped
`objective/rlhf_reward`, a per-function `rewards/<name>/mean` and `frac_reward_zero_std` are
other numbers with "reward" in their name, and a pairwise judge ranks completions without
scoring them, so an `online_dpo` run on a judge has no reward. A held-out evaluation's
`eval_reward` is `val_reward`, not this column. MLX GRPO does not write the per-step
reward: its rows carry `val_reward` only.

What a program reads. A reward curve is `SELECT step, reward FROM metrics WHERE run_id = ? AND
reward IS NOT NULL ORDER BY step, id`, or `ExperimentTracker.get_metric_series(run_id,
"reward")`; `get_reward_summary(run_id)` gives `{"first", "last", "steps"}` or None.
Only `kind = train` rows carry a reward: skip `eval` rows (their held-out number is
`val_reward`) and `summary` rows (throughput only). A step that logs a reward and no loss is
still a `train` row, with `loss` NULL (the previous step's loss is not carried into it), and
a PPO row has NULL `loss`, `lr` and `grad_norm`: TRL logs PPO's learning rate as `lr` and
its loss as `loss/policy_avg`, neither of which is read, so a PPO run records its reward
and nothing else per step (`soup why` says that, and `soup runs show` says it recorded a
reward and no loss instead of that there is no loss data). `soup runs show` prints a `Reward: first -> last (N steps)` line under `Loss:` (N counts the
logged rows, one per logging window) and
`soup runs compare` adds `Initial Reward` / `Final Reward` rows, only for a run that has a
reward, so the output for any other run is unchanged. `GET /api/runs/{run_id}/metrics` returns
both columns on every row (null when unset), and the live `metric` event carries `reward` /
`reward_std` only when set. They are training-time series, so `benchmark:reward` and
`benchmark:reward_std` are refused by `soup eval against`, like `benchmark:val_reward`.

As of v0.71.5, the metric-series lookup that powers replay (`ExperimentTracker.get_metric_series`)
transparently falls back to the `eval_results` table when a metric has no per-step
rows — so you can plot a benchmark-score curve (e.g. `mmlu`, `gsm8k`) the same way
you plot `loss`, without caring which table holds the series.

### Tracker integrations (--tracker mlflow / swanlab / trackio)

```bash
# Stream metrics to MLflow (set MLFLOW_TRACKING_URI to your server URL)
soup train --config soup.yaml --tracker mlflow

# Or SwanLab (cloud or local)
soup train --config soup.yaml --tracker swanlab

# Or Trackio (offline-friendly batched upload)
soup train --config soup.yaml --tracker trackio
```

`--tracker` is mutually exclusive with `--wandb` and `--tensorboard`. Soup
validates the tracker name against a closed allowlist (`mlflow` / `swanlab` /
`trackio` / `wandb` / `tensorboard` / `none`); the upstream package itself is
loaded by HF Trainer at run time, so install the one you need separately:

```bash
pip install mlflow      # or: swanlab / trackio
```

### Telemetry (opt-in)

Soup ships a hardware-info-only telemetry payload (Soup version + command +
Python major.minor + OS + arch + duration + anonymous distinct ID). It is **off by default** and never
sends model names, dataset paths, or config contents.

To opt in, set the environment variable:

```bash
SOUP_TELEMETRY=1 soup train --config soup.yaml
```

When `SOUP_TELEMETRY` is unset, `0`, or any value other than `1`/`true`/`yes`/`on`, Soup performs
zero telemetry network requests.

You can also explicitly disable telemetry for a specific invocation using the `--no-telemetry` flag:

```bash
soup --no-telemetry train --config soup.yaml
```

As released, opting in sends nothing: the bundled PostHog key is a placeholder, so the command prints `Notice: telemetry is not yet live.` and makes no network request. Only with an operator's own `SOUP_POSTHOG_KEY` (and optionally an HTTPS `SOUP_POSTHOG_ENDPOINT`) does telemetry perform a synchronous fire-and-forget HTTPS POST with a 1-second connect and read timeout (DNS resolution excluded) on command exit. The anonymous identifier is stored at `~/.soup/telemetry_id`; deleting `~/.soup/telemetry_id` regenerates it on the next opt-in. See [Privacy Policy](#privacy-policy) for details.


## Profiling Extras

CUDA memory snapshots, anomaly tracing, and an NCCL bandwidth reference table:

```python
from soup_cli.utils.profiling_v0_43 import (
    memory_snapshot_context, detect_anomaly_context, nccl_bandwidth_check,
)

with memory_snapshot_context("run-123") as path:
    train_step()
    # On CUDA, dumps profiles/run-123.snapshot.pickle on exit.

with detect_anomaly_context():
    train_step()
    # torch.autograd.set_detect_anomaly(True)

result = nccl_bandwidth_check(
    gpu="h100", link="nvlink", measured_gb_per_sec=400.0,
)
# {'expected_gb_per_sec': 450.0, 'measured_gb_per_sec': 400.0,
#  'ratio': 0.8889, 'status': 'OK'}
```


## VS Code Setup (`.vscode/launch.json`)

One-shot writer for a sane debugger config:

```python
from soup_cli.utils.vscode_setup import write_vscode_launch
write_vscode_launch(config_path="soup.yaml")
# Writes ./.vscode/launch.json with `soup train` + pytest entries.
```

Symlink-rejected at the target path regardless of `force=True` to defend
against pre-placed symlinks redirecting the write outside cwd.


## Observability & Dev UX

Tools that explain *why* a run misbehaved instead of dumping a stack trace.

### `soup why`

Heuristic explainer — reads the most recent (or named) run and surfaces
plain-English diagnoses with concrete next steps.

The summary keeps recorded zero losses and step counts; `-` means the value was not recorded.

```bash
soup why                 # most recent run
soup why run_2026_abc    # specific run id (or prefix)
```

Detects: NaN/Inf loss, plateau (≥30 steps with <0.5% change), divergence
(loss > 3× initial), persistent high gradient norm, learning rate outside the
typical `[1e-6, 5e-3]` band, and a validation loss that ended at least 5% above
its lowest value when the lowest came at an earlier evaluation (`val_loss_rose`).
That finding names the epoch with the lowest validation loss, the minutes the run
spent after it, and the `training.epochs` value to try next. It does not change the
run: the saved adapter is still the one from the end of training. Pure rule-based —
no model calls.

### `soup tui`

Full-screen Textual dashboard. Two-pane: run list (left) + selected-run detail
(right). `r` refreshes, `q` quits.

```bash
pip install "soup-cli[tui]"
soup tui --refresh 1.0 --limit 50
```

### Auto-profiling — `soup train --profile`

Records a `torch.profiler` Chrome-trace over an early-steps window (default
`wait=1, warmup=1, active=5, repeat=1`). Output: `<output>/profiles/<run_id>.trace.json`.
Open in `chrome://tracing` or Perfetto.

### Crash bundles — `.crash` files

When training fails, Soup auto-writes a self-contained `.crash` JSON to
`./.soup-crashes/crash_<utc>_<hex>.crash` containing: redacted error trace,
classified failure kind (`oom` / `nan` / `cuda` / `dataloader` / `nccl` /
`other`), GPU state at crash time, env summary, last-50 metric rows, and the
config. The error message, traceback, metric rows, config and env values are
redacted before anything is written: the userinfo of a URL and the values of
sensitive query parameters, common API-token shapes (`hf_*`, `sk-*`, GitHub, AWS
access-key ids, Google, Slack), `Authorization` / `Bearer` headers, JWTs,
private-key blocks, and values stored under credential-named keys (`token`,
`secret`, `password`, `api_key`, ...; W&B keys and AWS secret keys are caught under
their key name, and `max_new_tokens` and `tokenizer` stay readable). A string
longer than 256 KiB is cut before redaction. Redaction is pattern-based and
best-effort: read a bundle before sharing it. The bundle's `redaction` block
records how many values were replaced, as counts only. The output_dir is reduced
to `os.path.basename` so `$HOME` doesn't leak.

### `--log-level quiet|normal|verbose|debug`

Global flag on the root `soup` command. Wires a Rich-formatted logger on the
`soup` namespace; `debug` enables timestamps + module paths.

```bash
soup --log-level verbose train --config soup.yaml
soup --log-level debug runs show <id>
```


## GPU Live Monitor

```bash
soup monitor                # 2s refresh, Util / Mem / VRAM / Temp / Power per GPU
soup monitor --refresh 0.5  # faster polling
soup monitor --once         # single snapshot, no Live panel
```

On NVIDIA systems, Soup calls `nvidia-smi` via a list-args subprocess (no shell)
with a 5-second timeout. On Apple Silicon, it reads GPU utilization and power
from `/usr/bin/powermetrics --samplers gpu_power --format plist`. Run `sudo -v`
in a terminal before starting the monitor: Soup uses `sudo -n`, so it can reuse
the cached credential without ever prompting for or reading a password. If the
credential or utility is unavailable, the command exits with an Activity
Monitor fallback rather than reporting an NVIDIA error.

macOS does not expose NVIDIA-style dedicated VRAM, memory-utilization, or GPU
temperature fields through this sampler. Those columns therefore remain `—`
instead of guessing values from unified memory or unrelated thermal sensors.


## Soup Fetch — Bundled Examples

```bash
soup fetch examples                          # list bundled entries
soup fetch examples llama-3.1-8b-lora        # write to ./llama-3.1-8b-lora.yaml
soup fetch examples qwen2.5-7b-dpo -o ./my-config.yaml --force
soup fetch deepspeed_configs zero3-cpu-offload
```

Closed catalog (`MappingProxyType`) of ready-to-edit YAML / JSON. Output path cwd-contained, bundled-source `os.path.commonpath` check (defends against catalog escape), `os.lstat + S_ISLNK` symlink-reject at the write target.


## Llama 4 Delinearizer

```bash
soup delinearize-llama4 ./llama4-checkpoint --target ./out-delinearized [--num-experts N] [--plan-only]
```

LIVE (v0.71.21): reshapes fused Llama-4 expert weights `[E*din, dout]` → `[E, din, dout]` shard-by-shard (atomic writes, per-shard 16 GiB cap, cwd containment) and copies the JSON sidecars so the target stays loadable. The expert count defaults from `config.json` (`text_config.num_local_experts`); pass `--num-experts` when the config doesn't carry it (exit 2 otherwise). `--plan-only` keeps the original preview flow and writes nothing. `is_llama4_model` uses a word-boundary regex matching the `is_gemma4_model` pattern — `ungemma-llama-4ish` is rejected.


## Ctrl+C Graceful Save

For HF Trainer-backed runs, the first SIGINT requests a checkpoint after the
next completed optimizer step and training continues. The second requests a
checkpoint and stops after that save. A third SIGINT restores the prior signal
handler and raises `KeyboardInterrupt` immediately, without waiting for a safe
step or a checkpoint to finish. Requests survive gradient accumulation
and TrainerControl resets. Initialized distributed ranks share the save/stop
decision at the safe step. The prior signal handler is restored on normal
completion and on startup, training or checkpoint errors. The controls work
without a live display. Signal installation is unavailable on non-main threads;
the file trigger still works there.

Native MLX training and custom loops that do not use HF Trainer (including
`task: unlearn`) do not implement these manual-save controls.


## Checkpoint-Now Trigger File

```bash
touch ./out/.checkpoint_now    # save after the next optimizer step; remove after success
```

The HF Trainer lifecycle polls this file at optimizer-step boundaries. A failed
save leaves the trigger in place for a retry. The saving rank consumes it only
after the checkpoint succeeds. Path containment uses `is_under_cwd`; trigger
symlinks and non-regular files are neither followed nor consumed.


## Onboarding Wizard Helper

```python
from soup_cli.utils.onboarding import render_onboarding_yaml

text = render_onboarding_yaml({
    "base": "meta-llama/Llama-3.2-1B",
    "dataset": "./train.jsonl",
    "task": "sft",
    "quantization": "4bit",
    "epochs": 3,
})
```

Five-question wizard input → fully-validated `soup.yaml`. Literal allowlists on `task` (`sft` / `dpo` / `kto` / `orpo` / `simpo` / `ipo` / `bco` / `preference`) and `quantization` (`4bit` / `8bit` / `none`); `epochs ∈ [1, 10]`; `output` cwd-contained; null-byte rejection on every string.


## Standalone Sweep Config

`--config` stays the base `soup.yaml` to train against; `--sweep-config` points at a
separate file holding the strategy, run count, seed and swept parameters, in place of
repeating `--param` on the command line.

```bash
soup sweep --config soup.yaml --sweep-config sweep.yaml
```

```yaml
# sweep.yaml
strategy: random
n_runs: 20
seed: 42
params:
  lr: [0.0001, 0.0005, 0.001]
  epochs: [1, 3, 5]
```

Strict scalar allowlist on values (`str` / `int` / `float` / `bool`); `_MAX_FILE_BYTES=256KB`, `_MAX_PARAM_KEYS=32`, `_MAX_VALUES_PER_KEY=64`; `SweepSpec.params` is `MappingProxyType[str, Tuple[Any, ...]]` for genuine immutability.

`--param` and `--sweep-config` are mutually exclusive. With `--sweep-config`:

- The file's `strategy` and `seed` win over `--strategy`.
- A non-zero `n_runs` wins over `--max-runs`; `0` or absent falls back to `--max-runs`.
- `n_runs` only caps the run count, so a grid smaller than `n_runs` runs every combination
  (the example above is 3 x 3 = 9, so it runs 9 trials, not 20).
- `seed` seeds the random sampler.

A file that omits `strategy`, combined with `--strategy random --max-runs 2` on the command
line, silently runs grid, because the file's default `grid` wins over both flags.


## Alternative Model Hubs (ModelScope / Modelers)

Set `training.hub` to fetch the base model from a non-HF Hub:

```yaml
base: baichuan-inc/Baichuan2-7B
task: sft
training:
  hub: modelscope     # or "modelers"
```

`soup train` pre-fetches the model into `./.soup_hub_cache/<sanitized-slug>/` via the matching SDK (`modelscope.snapshot_download` / `openmind_hub.snapshot_download`) and rewrites `cfg.base` to the local snapshot. Re-runs reuse the cached snapshot. Both `huggingface-hub`, `modelscope`, and `openmind-hub` are lazy-imported — install only what you need.

Programmatic API:

```python
from soup_cli.utils.hubs import download_repo, upload_repo

local_path = download_repo("modelscope", "baichuan-inc/Baichuan2-7B", local_dir="./snap")
upload_repo("modelers", "my-org/my-model", folder_path="./output", commit_message="Soup v0.53.8")
```

The dispatcher enforces shape validation on every input (bool / null-byte / leading-slash / `..` segments / control characters / oversize all rejected) and runs cwd-containment on `local_dir` / `folder_path`.


## Experiment Trackers (MLflow / SwanLab / Trackio)

Pick a tracker on the CLI; Soup threads it into HF Trainer's `report_to`:

```bash
soup train --tracker mlflow
soup train --tracker swanlab
soup train --tracker trackio
```

If the package is not installed, Soup now surfaces a friendly advisory before training starts instead of a mid-run ImportError:

```
--tracker mlflow requires the 'mlflow' package. Install with: pip install soup-cli[trackers] (or pip install mlflow)
```

```bash
pip install soup-cli[trackers]   # mlflow + swanlab + trackio
```


## Telemetry & Privacy Policy

Soup contains opt-in, hardware-info-only telemetry in `utils/trackers.py` (`build_telemetry_payload` / `send_telemetry_payload`).

### Privacy Policy

Soup's telemetry is strictly anonymous and hardware-focused. When opted in via `SOUP_TELEMETRY=1`, the payload carries only the following fields to understand what environments we need to support (it is sent only with an operator's own `SOUP_POSTHOG_KEY`, see below):

- `soup_version`: the version of Soup being run
- `command`: the top-level command executed (e.g. `train`, `data`, validated against known commands; unknown commands or paths are masked as `(unknown)`)
- `python`: Python major.minor version
- `os`: OS platform name (`platform.system()`)
- `arch`: System architecture (`platform.machine()`)
- `duration_seconds`: Command execution duration in seconds
- `distinct_id`: Anonymous UUID4 generated locally on first run and stored at `~/.soup/telemetry_id` to deduplicate events. Deleting `~/.soup/telemetry_id` regenerates it on the next opt-in.

We **NEVER** collect:
- Dataset paths or contents
- Model names or architectures
- Config file contents or hyperparameters
- Usernames, local file paths, or directory names
- IP addresses (the payload carries none; the receiving server sees the client address of any HTTPS request), tokens, or credentials

With the bundled placeholder key nothing is uploaded: an opted-in command prints `Notice: telemetry is not yet live.` and makes no request. With an operator's own `SOUP_POSTHOG_KEY`, uploads use HTTPS, a 1-second connect and read timeout (DNS resolution excluded), and defensive SSRF validation. Any network or filesystem exception is silently swallowed so telemetry can never fail or interrupt your work.


## Plugin System

Soup discovers bundled modules under `soup_cli.plugins` and installed Python
distributions that publish the `soup_cli.plugins` entry-point group. An external
plugin exposes a zero-argument registration function:

```python
from soup_cli.plugins import register_plugin

class MyPlugin:
    def pre_train(self, ctx):
        ...
    def post_train(self, ctx):
        ...

def register():
    register_plugin(
        name="my-plugin",
        version="1.0.0",
        plugin=MyPlugin(),
        description="Hooks into pre/post-train",
        templates=["my-template"],         # optional metadata
        model_groups=["my-arch-family"],   # optional metadata
    )
```

Declare it in the plugin distribution's `pyproject.toml`:

```toml
[project.entry-points."soup_cli.plugins"]
my-plugin = "my_package.soup_plugin:register"
```

Bundled Soup plugin modules are enabled by default. Installed third-party entry points
are **disabled by default**: discovery reads their names and versions from package
metadata without importing or executing their modules. `soup plugins enable <name>` is
the explicit boundary that loads the selected entry point; its entry-point name must
match the plugin name it registers. The choice is stored atomically in
`~/.soup/plugins.json` and is reused by later Soup processes.

Set `SOUP_PLUGIN_STATE_PATH` to use a different trusted local state file, for example in
an isolated test environment. This explicit path is not confined to the current
workspace; Soup rejects NULs, oversized paths, symlink state files, oversized content,
and malformed JSON.

```bash
soup plugins                       # discover and list plugins
soup plugins enable my-plugin      # opt in persistently
soup plugins disable my-plugin
```

`soup plugins install` deliberately exits with status 2: Soup does not run a package
installer on the user's behalf. Install the distribution with your trusted Python
package workflow, then enable it explicitly.

Plugin names are kebab-case (`^[a-z0-9][a-z0-9-]{0,39}$`); versions are semver-ish (`MAJOR.MINOR.PATCH`); registry caps `_MAX_PLUGINS=64`, `_MAX_TEMPLATES_PER_PLUGIN=32`, `_MAX_MODEL_GROUPS_PER_PLUGIN=32`. Re-registering the same `(name, version, plugin, templates, model_groups, description)` is idempotent; any field mismatch is rejected with a clear error. `templates` and `model_groups` are descriptive metadata surfaced by `soup plugins`; Soup does not apply them to model configuration automatically.


## External Integrations Catalog

```python
from soup_cli.utils.integrations import list_integrations, get_integration

list_integrations()                       # 15 entries
get_integration("lm-studio").target_artifacts   # ("gguf",)
```

15 ecosystem targets covered: `lm-studio`, `comfyui`, `stable-diffusion-cpp`, `open-webui`, `ollama`, `tei`, `pgvector`, `faiss`, `weaviate`, `sentence-transformers`, `claude-code`, `cursor`, `continue`, `cline`, `sillytavern`. Auto-detect + launch wiring lands with v0.46.0 Deploy Autopilot.


## Advanced Trainer Plugins

```python
from soup_cli.utils.trainer_plugins import validate_trainer_plugin_list

validate_trainer_plugin_list(["grokfast", "spectrum"])
# returns ("grokfast", "spectrum") — canonical lowercase, dedup, ≤ 8 entries
```

6-entry allowlist (`cce_plugin`, `grokfast`, `spectrum`, `llmcompressor`, `sonicmoe`, `math_verify`) so a future `training.trainer_plugins: [...]` schema field has a stable surface. Live callbacks in v0.45.1.


## Soup Plugin Callbacks

Register a plugin once via the v0.45.0 registry API; v0.53.6 wires it into every
transformer-backend trainer as a real HF `TrainerCallback`:

```python
# my_package/soup_plugin.py — discovered only by plugin-aware commands/training
from soup_cli.plugins import register_plugin

class MyPlugin:
    def pre_train(self, ctx):
        print("training about to start, args =", ctx["args"])

    def post_step(self, ctx):
        if ctx["state"].global_step % 100 == 0:
            print(f"step {ctx['state'].global_step}")

def register():
    register_plugin(name="my-plugin", version="0.1.0", plugin=MyPlugin())
```

A misbehaving plugin hook is swallowed at WARNING — one bad plugin must never crash
a multi-hour training run. The hook snapshot is taken at callback-construction time,
so a plugin registered MID-run does not retroactively receive events. Discovery is
lazy, so importing the CLI or running an unrelated light command does not load plugin
entry points.


## Terraform-Style Plan & Apply (`soup plan` / `soup apply`)

A training run is a one-shot infrastructure-shaped operation: spot price, expected cost, base SHA, dataset SHA, peak VRAM. v0.64 borrows Terraform's plan-apply split so you can review the numbers before committing money.

Both commands refuse unreadable inputs before creating or changing the state file.
Malformed YAML reports the config path and line/column; invalid UTF-8 reports the
byte offset; an OS read error names its cause. These refusals exit 2. A missing config
keeps exit 1, and schema validation keeps its existing validation messages and exit code.

Plan and apply display model names, paths and diagnostics literally, including emoji
aliases and backslashes. Terminal controls and bidi marks are removed only from the
display; config values, hashes and state-file contents keep their original values.

```bash
# Render a pre-flight summary + write soup.tfstate
soup plan --config soup.yaml

# Apply — refuses on drift (exit 3) if the YAML changed since `plan`
soup apply --config soup.yaml

# Validate without actually running anything
soup apply --config soup.yaml --dry-run
```

For a MiniLLM distillation config that needs on-policy rollout, pass the same flag to
both commands:

```bash
soup plan --config soup.yaml --minillm-on-policy
soup apply --config soup.yaml --minillm-on-policy
```

The flag requires `training.minillm_enabled: true` on `task: distill` and overrides
`training.minillm_on_policy` before config validation. It participates in the plan hash,
so using a different flag value at apply time can cause drift. The suggested `soup train`
command carries the flag when it was given. Apply records the reviewed plan and does not
start training or rewrite the config.

The state file is a thin JSON envelope; the actual training is still driven by `soup train`. The gate prevents the "wait, why did I spend another $0.50 on the wrong config" surprise.

`peak_vram_gb` is the `soup train` pre-flight's own estimate for the run, before its 10% margin ([Hardware-Fit Calculator](#hardware-fit-calculator)). When the plan cannot price the run, it records `null` and says why in `peak_vram_reason`, naming the field that stops the estimate where one does: `training.batch_size` (`auto`, or outside 1 to 1,024), `training.quantization` (no memory model) or `base` (over 1,000B parameters); otherwise the model's `config.json` could not be read, layer streaming (sized by the streaming planner when it starts) or `backend: mlx`. Until #2049 it recorded a fixed 8.0 GB for every run. A state file written before that still loads, and `peak_vram_gb` is not part of the drift check.


## Hermetic Env Lockfile (`soup env`)

The "CUDA hell" problem: a fine-tune that worked on Friday breaks on Monday because PyPI silently upgraded `transformers` past the trainer's compat band. v0.34 `soup doctor` surfaces some of this; v0.64 makes it lockable.

```bash
# Snapshot the current env into soup-env.lock
soup env lock

# Print the locked env summary
soup env status

# Compare current env to the lock — exit 3 on ABI-sensitive drift
soup env check
```

`soup-env.lock` captures Python + platform + CUDA + 15 ABI-sensitive packages (torch / transformers / peft / trl / accelerate / bitsandbytes / flash-attn / xformers / deepspeed / unsloth / vllm / sentencepiece / tokenizers / datasets / huggingface-hub). Wire `soup env check` into your CI to refuse silent ABI breakage.

The `soup env` commands display lock metadata, package versions, drift descriptions
and paths literally, with terminal control characters and bidi marks removed. This
only affects terminal output: lock files and generated requirements keep their original
contents.


## Hardware-Fit Calculator

One peak-VRAM estimate (`soup_cli/utils/vram_estimate.py`) serves the `soup train` pre-flight, `soup profile`, the MCP `profile` tool and `soup plan`, so the same config gets the same number from each (#2049). The pre-flight adds a 10% margin and refuses a run whose estimate does not fit the card when the run is inside the range the coefficients were fitted on (below); outside that range it prints the estimate as a warning and continues, unless its weights, the CUDA context and the state of the parameters it trains (adapters, gradients and, for AdamW, optimizer state) alone are more than the card holds, which is refused there too. `--allow-oom-attempt` launches a refused run anyway. It skips layer-streaming runs, which the streaming planner sizes, and `backend: mlx`. A refusal of a text SFT run that pads each micro-batch to its longest row is held until the data is loaded and re-decided on that run's longest row ([below](#the-pre-flight-and-short-rows)).

The estimate is per term, in bytes (GB in the output is 1e9 bytes):

| term | what it prices |
|---|---|
| `weights` | the base at its loaded precision: 2 bytes a parameter in bf16, 4 under full fine-tuning (fp32 master weights, #339). Under `4bit` and `8bit` loading only the decoder's linear layers are quantized (0.53 and 1.02 bytes a parameter); Transformers casts the embeddings and output head to fp32 for training. Unsloth `4bit` prices those two weights at the observed 2 bytes per parameter ([dtype record](../benchmarks/unsloth-4bit-weight-dtypes.md)) |
| `adapters` | LoRA's A and B, `r * (in + out)` per adapted module per layer, from the model's own dims and `lora.target_modules`, in fp32. `auto` uses peft's default for the architecture on Transformers, and the loader's seven projections on Unsloth |
| `gradients`, `optimizer` | per trainable parameter: 4 bytes of gradient, and 8 for AdamW, 2 for the 8-bit optimizers, 4 for Adafactor |
| `activations` | what the backward pass keeps per layer; the estimate charges saved inputs for the backend's resolved LoRA targets, including all seven projections for Unsloth `auto`, unless checkpointing is full. With `gradient_checkpointing`, one hidden-sized tensor per layer plus one layer recomputed. Under `8bit` loading a checkpointed layer also keeps the inputs of its int8 linear layers, which bitsandbytes holds outside checkpointing: 3 bf16 values per hidden unit and 1 per intermediate unit a token with the bf16 norms of a card with bf16 hardware, 5 and 2 where the estimate prices the norms as fp32 (a card without bf16 hardware, `grpo_fp16`). `medium` keeps every other layer; `selective` is priced as no checkpointing, an upper bound. `auto` is resolved on the card as the `sft` trainer resolves it (`full` below 24 GB, `medium` to 80 GB, `selective` above), and only `sft` and `tts` apply the tiers: every other task checkpoints fully. With `activation_offloading: cpu` or `disk` it is still charged as resident, since what offloading moves off the card is not measured, and the output says so (#2327) |
| `logits` | the output head's logits and the loss over them, 12 bytes an element (14 under `4bit` / `8bit` for the Transformers fp32 head). The 14-byte charge is also retained for Unsloth `4bit`, whose head was observed in 16-bit; its logits and loss allocations have not been measured. Checkpointing does not reduce it, and on a 150k vocabulary it is often the largest term. Not charged for the tasks without an LM head (`classifier`, `reranker`, `cross_encoder`, `embedding`, `reward_model`). On `prm`, whose step runs the causal-LM forward without labels and takes its loss from the reward head, only the logits are charged, 6 bytes an element: the half-precision output and the fp32 copy Accelerate makes of it, both live at the end of the forward. That forward passes `logits_to_keep=1` where the model takes it, so the logits cover one position, `vocab * batch * 6` bytes; the model types whose forward has no such argument (`gemma4_assistant`, `gemma4_unified_assistant`, `musicgen`, `musicgen_melody`, `prophetnet`, `trocr`, `whisper`, `xlstm`) and a base whose `config.json` has an `auto_map` (remote code) are charged every position. With `use_liger` or `use_cut_ce` on `sft` or `tts` it is still charged, since the fused loss may not apply, and the output says it may overstate the peak |
| `dequant` | under `4bit`, the bf16 copy of the largest weight a matmul dequantizes |
| `teacher` | `task: distill` only (#2909): `training.teacher_model`, which the run loads frozen beside the student at the dtype its checkpoint stores, 2 bytes a parameter for a bf16 or fp16 `config.json` (or one that names none) and 4 for float32. With `distill_mode: token` (the default) it is resident for the whole run, through the optimizer step. It is not part of the floor below: the teacher is frozen and loaded with `device_map: auto`, which can keep part of it in CPU memory, so a run whose teacher alone exceeds the card can still start. With `distill_mode: sequence` it is 0: that teacher is priced in `teacher_generation` |
| `distill` | `task: distill` with `distill_mode: token` (#2909): what each step builds over the vocabulary on top of the student's own logits and loss: the teacher's logits, the fp32 copies of both models' logits, their masked selections, the two log-softmaxes and the divergence's products. Per element of batch x sequence x vocabulary, a part the step keeps whatever the chunk size, plus what one chunk of `distill_chunk_size` positions builds; unset, the divergence is one chunk of every position. In one chunk: 38 bytes an element for `forward_kl` and `reverse_kl` and 50 for `js`, and with `distill_checkpoint: true` 38 and 46 (one checkpointed chunk is recomputed whole in the backward, so for the KL divergences it saves nothing). The kept part: 26 bytes an element for the KL divergences and 38 for `js` without checkpointing, 18 with it. So 128-token chunks of a 4,096-token step cost 18.6 to 18.9 bytes an element with `distill_checkpoint` and 26.4 to 38.4 without. A batch of one holds about 4 bytes an element less. `uld_strategy` and `minillm_enabled` compute their own loss, which reads none of `distill_divergence`, `distill_chunk_size` and `distill_checkpoint`; neither is measured, so both are priced at 50 bytes an element, the largest measured figure, and a note says so |
| `optimizer_step` | how far the optimizer step's peak exceeds the forward and backward pass, or 0. The step holds the weights, adapters, gradients and optimizer state plus, for `adamw_torch`, 4 bytes a trained parameter of foreach scratch, after the activations and logits are freed. It sets the peak on a short full fine-tune (#2277) and stays out of the floor below |
| `teacher_generation` | `distill_mode: sequence` only (#2909): the teacher writes each row's answer during setup, at most `min(data.max_length, 256)` new tokens, and is freed before the first step, so its weights belong to that phase and not to the step. Writing holds the student and its adapters, the teacher's weights, its key/value cache for `data.max_length` prompt tokens plus the new ones, four of its MLP's intermediate-sized tensors over the prompt, and the 9.1 MiB of cuBLAS workspaces the first matmul allocates. The term is how far that exceeds training, or 0, so the total is the larger of the two phases. A prompt longer than `data.max_length` is generated from in full, and that is not priced |
| `overhead` | the CUDA context and allocator slack, which `max_memory_allocated()` does not see |

The coefficients come from 42 two-step `soup train` runs on an RTX 3060 Laptop across seven models from 135M to 3B parameters ([`gate-2049-resident-vram.md`](../benchmarks/gate-2049-resident-vram.md)); `tests/test_vram_estimate_calibration.py` holds the estimate to a stated band of every measured peak (0.98 to 1.10 of it for bf16 LoRA, wider for 4-bit, 8-bit and full fine-tuning). The 8-bit runs with checkpointing are held to the 8-bit band by `tests/test_vram_estimate_int8_checkpointing.py`, on runs measured on an RTX PRO 5000 Blackwell with both norm dtypes ([`gate-int8-checkpointing-vram.md`](../benchmarks/gate-int8-checkpointing-vram.md)). The `teacher`, `distill` and `teacher_generation` terms come from 38 two-step distillation runs on an RTX PRO 5000 Blackwell and the two arms of the H200 record of #722 ([`gate-distill-teacher-vram.md`](../benchmarks/gate-distill-teacher-vram.md)); `tests/test_vram_estimate_distill_teacher.py` holds each token-level row to 1.00 to 1.16 of its measured peak (1.001 to 1.134, the H200 arms 1.047 and 1.024), and the generation of each `distill_mode: sequence` row to the same band of the setup that ran it (1.001 to 1.007). Where the training step, not the generation, sets a sequence-level run's peak, the student's own terms price it: 0.973 and 0.988 of the two such rows. Before these terms the estimate read only `base` and priced a distillation run at 0.11 to 0.45 of its peak. One student architecture (a 2-layer Qwen2 with the 151,936 vocabulary), one real teacher (Qwen2.5-1.5B-Instruct) and one card were measured, and `uld_strategy` and MiniLLM were not. So a distillation step counts as outside the calibrated range: a run whose student fits the card but not with its teacher gets the estimate as a warning, which names the teacher's terms, and starts. The student's own estimate is judged as it was before #2909, since a teacher only adds to it: a run whose student alone does not fit the card is refused inside the range (`--allow-oom-attempt` launches it anyway) and warned outside it, and a run whose floor alone is more than the card holds is refused either way.

What those numbers do not cover: the rows are seven dense decoders of 135M to 3B parameters, at up to 4,096 tokens and batch 4, on one 6 GB card under WSL2 with one software stack (torch 2.14.0+cu130, transformers 5.17.0). The coefficients are fitted on 39 of the 42 rows the test checks, so the bands show how well they fit those rows, not an error on runs they were not fitted to. Mixture-of-experts models are sized as dense ones, no model of 7B or more was measured, and neither were the `medium` and `selective` checkpointing tiers, the fused losses (`use_liger`, `use_cut_ce`) or `backend: unsloth`, which replaces the loss and the checkpointing. So the pre-flight refuses a peak that does not fit only inside the measured range, dense models of 3.5B parameters and below. A run above that size, a mixture-of-experts model, a `medium` or `selective` tier, a fused-loss flag or `backend: unsloth` that does not fit gets the estimate as a warning ("outside the calibrated range ...; the estimate may overstate the peak") and starts, unless its floor alone is more than the card holds, and that run is refused. The floor is the weights, the CUDA context and the state of the parameters the run trains (adapters, gradients and optimizer state): each is bytes per parameter times a count, or a constant, so none is an extrapolation (a full fine-tune of a 7B model holds 27 GB of weights, as much again in gradients and twice that in AdamW state, whatever its sequence length). A term is left out where the estimate prices more than the run holds or has no exact figure. On a full fine-tune, Spectrum, LISA, `freeze_layers`, `freeze_ratio` and `expand_layers` train a subset of the parameters, so only the weights and the CUDA context count; with LoRA these settings change nothing in the floor, and the adapters with their gradients and optimizer state count as usual. `lomo` and `adalomo` keep no full gradient. Optimizer state counts only for `adamw_torch`, `adamw_torch_fused`, `schedule_free_adamw` and `adamw_bnb_8bit`. Adafactor, `lion_8bit` and `adalomo` hold less than the estimate's figure, a paged optimizer moves its state to host memory, and an optimizer without a figure is priced as AdamW, so none of them has a state term. On `sft`, `tts` and `pretrain`, `use_galore` replaces the optimizer with `galore_adamw`, which keeps low-rank state for the attention and MLP projections and full AdamW state for the other parameters (embeddings, output head, norms); the estimate has no figure for that mix, so the floor counts no optimizer state there, which can only understate it. On other tasks `use_galore` changes nothing and the optimizer's state counts as usual. Activations, logits and the allocator slack never enter the floor. A run sharded across more than one process (`WORLD_SIZE` in a launched rank, otherwise `--gpus` times `--nodes`) is checked against its floor per card: `--fsdp full_shard`, `full_offload` and DeepSpeed ZeRO-3 divide the weights and the adapters by the process count, those and `--fsdp shard_grad` and ZeRO-2 divide the gradients and optimizer state, and the CUDA context is not divided. The stage is read from `zero_optimization.stage` of the preset or JSON given to `--deepspeed`, and an offload preset is priced as its stage without offload. The estimate is fitted on one card, so for such a run it is a warning, and the panel says the run is sharded and that only the floor is per card (#2300). `--gpus N` without `--fsdp` or `--deepspeed` is checked as one card. Inside the range the refusal says so and names `--allow-oom-attempt`, which launches the run anyway. The shipped `longcontext` template (an 8B model at 131,072 tokens) is outside the range: it warns and launches, and its header says how to turn on the fused loss.

The model's shape comes from its `config.json` (a local directory, then the Hugging Face cache, then the Hub unless `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` is set), and its exact parameter count from the safetensors headers (local files, a cached snapshot, or the Hub's header-only metadata call on `huggingface-hub` 0.20 or later; otherwise it is counted from `config.json`). No weight is downloaded and torch is not imported. Reaching the Hub writes the model's `config.json` into the Hugging Face cache; the size is checked with a HEAD request first, each request has a timeout, and the metadata lookup as a whole has a deadline. `soup plan`, `soup profile` and the `soup train` pre-flight print one line before the first request to the Hub, and nothing offline, for a local directory or for a cached snapshot with its weights (#2306). The line says "Reading the model's details from the Hub to size the run (HF_HUB_OFFLINE=1 skips this)..."; the train pre-flight leaves out the offline hint because the model download comes next. The MCP `profile` tool never reaches the Hub: it reads a local directory or the local cache, and prices any other model from a guessed shape. When no `config.json` can be read, the shape is guessed from the parameter count (`model_size_from_name`), the logits term is not counted, and the output says so. That count:
- A local checkpoint path is measured directly from safetensors metadata headers. The files measured are the checkpoint's own: the ones `model.safetensors.index.json` names; without an index `model.safetensors`, else the `model-*-of-*.safetensors` shards, else every `*.safetensors` except `consolidated*`. The Hub download for layer streaming and `soup spectrum scan` fetches by the same rule, so what is downloaded is what is counted. A `consolidated.safetensors` beside the checkpoint (the mistral-inference copy Mistral's repositories ship, which transformers never loads) is not counted, not downloaded for layer streaming or `soup spectrum scan`, not copied out of the HF cache, and not sharded; a directory holding only such a file is refused with its name (#1806).
- A Hub id is parsed: e.g. `72B`, `8x7B` → `46.7` total, `17B-16E` → `109` total, with active-parameter markers (`-A22B`) ignored.
- An id with no size token (e.g. `DeepSeek-V3`, `Kimi-K2`, `GLM-5`, `MiniMax-M2`) still falls back to `7B`, which under-predicts these models (they have 229B to 1T parameters). Point `base:` at a local download to have the checkpoint measured instead.

`soup profile --model <id or directory>` asks the same question without a `soup.yaml`, for example `soup profile --model Qwen/Qwen2.5-7B-Instruct --gpu rtx5070 --seq 2048 --method qlora`. The run comes from `--seq` (default 2048), `--batch` (4), `--method` `lora`, `qlora` or `full` (`qlora`), `--lora-r` (64), `--optimizer` (`adamw_torch`) and `--gradient-checkpointing` `off`, `full`, `medium`, `selective` or `auto` (`off`): a `soup.yaml`'s defaults, with batch 4 for `auto` as `soup profile` prices it. It is the same estimate, so a `soup.yaml` describing the same run gets the same bytes. The shape is read as above and works offline once the model's `config.json` is cached. When no `config.json` can be read, it stops and says why (not cached while offline, not reachable on the Hub, gated, or not a directory or model id) instead of guessing the shape from the name. `--model` together with `--config` is refused, and so are the run flags without `--model` and `--lora-r` with `--method full`, which trains no adapters (the JSON's `lora_r` is `null` for any full fine-tune).

On Apple Silicon, `soup profile` and the MCP `profile` tool check the fit against Metal's recommended working-set size (`max_recommended_working_set_size`, read through mlx), not the whole unified memory, and report `gpu_memory_source: "mlx working set"`. If mlx is missing or cannot read it, the memory is reported as assumed, and `--gpu` still overrides it. The terms were measured with PyTorch on CUDA; how close they come to an MLX run's peak is not measured, and the output says so. The `soup train` pre-flight still skips `backend: mlx`.

```python
from soup_cli.utils.hardware_fit import HardwareFitInput, decide_hardware_fit

inp = HardwareFitInput(
    params_b=7.0, seq_len=2048, batch_size=4,
    optimizer="adamw_torch", quant="4bit", peft="lora",
    gradient_checkpointing=True,
)
report = decide_hardware_fit(inp, available_vram_gb=24.0)
print(report.ok, report.reason)
# True | 'fits: peak 9.09 GB + 10% margin <= 24.00 GB available'
```

That input carries no shape, so it is guessed from `params_b` and the logits term is left out; `hardware_fit_input_from_config(cfg)` builds the input `soup train` uses, with the model's own shape. When the run doesn't fit, the report names actionable knobs: `--batch-size halve`, `--quantization 4bit`, `--gradient-checkpointing auto`. Composes with v0.40.3 live CUDA OOM probe (`make_cuda_probe_fn`) which still runs when `auto_batch_size_strategy: probe`.

`mxfp4` and `fp8` are dequantized on load, so they are priced as bf16. `gptq`, `awq`, `aqlm` and `eetq` stay packed and are priced at their own figures (0.55, 0.55, 0.5 and 1.0 bytes a parameter). `soup train` has no figure for `hqq:*` and says it skipped the check ([Quant Menu](performance-and-quantization.md#quant-menu--9-quantization-formats)).

### The pre-flight and short rows

The estimate prices rows that fill `data.max_length`, so a run on short rows is priced far above what it needs and was refused on a card it fits: Qwen3-0.6B with LoRA r16 on rows of at most 79 tokens peaked at 2,108 MiB allocated and is priced at 9,718 MiB (10.19 GB) at `data.max_length: 1024` with batch 2 (below). For `soup train`, a run that pads each micro-batch to its longest row (the runs `profile_from_config(seq_len=)` honours: `task: sft`, text, the transformers backend, with no packing, multipack, streamed data or layer streaming) is priced once more when the pre-flight would refuse it:

1. **The refusal is held back.** It is not printed, and the run goes on to load its data. A run that fits at `data.max_length` reads no data and loads no tokenizer. A run that would not fit even at 64 tokens, the shortest length the estimate prices, is refused at once, as before, and so is every run this does not apply to (another task, backend or modality, packed or streamed data, RAFT or pre-tokenized data, a hub other than `hf`, a model that ships its own code), a run that only warns because it is outside the calibrated range, and a run started with `--allow-oom-attempt`, which prints the panel it always printed.
2. **The longest row is measured.** Once the data is loaded and before a run is registered, the pre-flight reads every row of both splits through the function the trainer tokenises with: the base model's own tokenizer (tokenizer files only, from the cache or the Hub; `trust_remote_code` is the run's own `--trust-remote-code` and nothing else), the chat template, `data.chat_template`, the reasoning-effort prefix, `data.prompt_strategy` and the truncation at `data.max_length`. No model is loaded. It reads at most 20,000 rows and about 90 seconds (the clock is looked at every 64 rows and starts before the tokenizer is loaded): a sample is not a maximum, so past either, or when the tokenizer cannot be loaded or a row has no chat messages, nothing is measured. The tokenizer is read at the Hub commit the run will bind its base to: the pre-flight resolves it once and the run keeps it (under a distributed launch rank zero resolves it as before, and the measurement reads the current revision).
3. **The run is priced again** at the longest row (at most `data.max_length`, at least 64 tokens). If it fits, it starts and the pre-flight prints one line with both numbers: `Pre-flight: priced at 79 tokens, the longest row; data.max_length is 1024 (72 rows read). Predicted peak VRAM 2.9 GB (+10% margin = 3.1 GB) fits 8.5 GB available; at data.max_length it would be 10.2 GB (11.2 GB with the margin).` If it still does not fit, if nothing could be measured, or if the longest row reaches `data.max_length`, the run is refused with the panel it always got and one more line after the advice: the numbers at the longest row and at `data.max_length`, or why the longest row was not used. The decision to refuse is the one made at `data.max_length`: this step can lift a refusal and cannot add one, and the estimate itself is not changed.

For such a run the refusal now comes after the data is loaded and before the run is registered, and the "Start training?" prompt follows the verdict instead of preceding it, so a refused run is never asked about. A micro-batch holds `batch_size` rows padded to the longest row **of that micro-batch**, so `batch_size` times the longest row is an upper bound for any shuffle, and a row longer than `data.max_length` is cut to it. The longest validation row is counted, but evaluation batches are not priced as their own peak. The estimate at the longest row is the number `profile_from_config(cfg, seq_len=n)` returns, so the pre-flight and the function below agree at both lengths.

Two things to know. A Hub or remote dataset is downloaded and loaded in full before the verdict, so a refusal that came at once now comes after the load (a set of more than 20,000 rows is loaded and then refused as before). And a lifted run is priced by the same estimate and the same 10% margin as every other run, so the limits listed under "Asking for the estimate from a program" apply to it: one model family (Qwen3) on one 8 GB card, nothing measured above 1,024 tokens per micro-batch, and a micro-batch that fills 512 tokens priced below its need (5,930 MiB against 6,160 to 6,510 MiB) that only the margin covers. The lifted path itself has not been run on a GPU.

### Asking for the estimate from a program

`soup_cli.utils.profiler.profile_from_config(cfg, *, allow_network=True, gpu_memory_gb=None, on_hub_request=None, seq_len=None, shape=None)` is what a program calls for the estimate when it has no `soup train` to run. `cfg` is a `SoupConfig` (`load_config_from_string(yaml_text)` in `soup_cli.config.loader`; `batch_size: auto` is priced at 4, as `soup profile` does). `soup profile --config` and the MCP `profile` tool call it, and it builds the same input as the train pre-flight, with one exception: on a CUDA card without bf16 hardware the pre-flight passes `kbit_fp32` (`commands/train.py:551`), which this function cannot take, so there the pre-flight prices fp32 embeddings and head under 4-bit and 8-bit loading where this function prices bf16.

It returns a dict, or a `soup_cli.utils.hardware_fit.FitUnavailable` with `.field` (the soup.yaml field that stops it) and `.reason` for a run it cannot price: a `batch_size` outside 1 to 1,024, a model over 1,000B parameters, or inputs the estimate otherwise refuses (`.field` is then `None`). `allow_network=False` reads only a local directory and the Hugging Face cache. `soup_cli.utils.profiler.estimate_total` was removed in 0.77.2 and has no replacement with its signature: it priced a run from a parameter count, with no vocabulary and so no logits.

**Limits of the numbers, first.**

- The estimate alone is below the whole-card peak on three of the eleven clean runs measured on an RTX 5070 Laptop before #2683. Keep the pre-flight's 10% margin: `total_memory_bytes * (1 + VRAM_SAFETY_MARGIN)` was at least 1.002 times the peak on all eleven, and 1.002 is the tightest, a filled 1,024-token micro-batch. These are uncapped peaks, which include allocator cache (the third item).
- Only the five `soup bench train` runs behind those eleven (including the three tight rows, M3, M4 and M6) have 200 ms device samples. The six downstream readings are lower bounds: one is sampled about every 5 s, three every second (gaps up to 2 s), two are not described.
- **An uncapped whole-card peak includes allocator cache, so the need is lower than it, except for large filled micro-batches.** The peaks above are of runs with torch's allocator uncapped: they include blocks it only caches and gives back when a request would otherwise fail. The same recipes re-run with the allocator capped (`torch.cuda.set_per_process_memory_fraction`, origin/main `a6f5e7246`, one run per cap) train in less. The 4-bit run (M4: Qwen3-0.6B, LoRA r16, rows of at most 79 tokens, embeddings and head in bf16 since #2683) peaked uncapped at 1407 MiB allocated, 2248 MiB reserved and 2410 MiB on the whole card, against an estimate of 2003 MiB: 1.033 of its allocated peak, 0.83 of the uncapped whole-card peak and 0.91 of it with the margin. Capped at 1,500 MiB it trains and the card shows 1,646 MiB, which the estimate is 1.22 times (1,700 MiB trains too); at 1,450 MiB it fails while the model is being prepared, before the first step. Right after that preparation torch holds 514 MiB allocated and 598 MiB reserved, and emptying the cache there changes no peak, so the reserved memory above the allocated peak builds up during training and is not left over from the cast. The five 4-bit runs among the eleven were measured before #2683 and are priced with fp32 embeddings and head.
- Capped, the short-row bf16 runs agree. The helpdesk run (M1) trained at a 2,150 MiB cap (2,312 MiB on the card) against an estimate of 2,728, and failed at 2,200, so one cap's outcome is one run, not a boundary. The r64 run on rows of at most 147 tokens (M3) trained at 3,150 MiB (3,312 on the card) against 3,716.
- **One measured case is below the need: the micro-batch that fills 512 tokens (M6, 1,024 tokens per micro-batch).** It failed at allocator caps of 5,700, 5,850 and 6,000 MiB, each time on a 594 MiB block (its fp32 logits copy, which has to be contiguous), and trains uncapped at 6,510 MiB on the card, so its need is between about 6,160 and 6,510 MiB; the estimate is 5,930 MiB. The 10% margin matters most for large filled micro-batches. It is not known where between those figures the need lies; no capped run of a filled 4-bit micro-batch or of a 256-token one exists, and every capped row is one run of one model on one card.
- The coefficients were fitted on rows that fill `max_length` (below). The 2,048-token case the pre-flight prices by default was not run on that card: its estimate, 10.19 GB, is over the card.
- Parameters are counted from the safetensors header, so a checkpoint that stores a tied `lm_head.weight` (Qwen3-0.6B and Qwen3-1.7B do) has it counted twice: 0.31 GB too many in bf16 for 0.6B, 0.62 GB for 1.7B. It is not corrected on its own: at short lengths the measured peaks hold a fixed 0.35 GB or so that the estimate does not price, and the double count happens to cover it.
- The fixed overhead is 0.5 GB; a CUDA process that had allocated nothing held 226 MiB on that card, and the whole-card peak was 162 MiB above torch's reserved peak in every `soup bench train` run. Reserved peaks depend on the runner (one recipe gave 3388 MiB in a downstream runner and 3732 MiB in `soup bench train`), so compare the estimate's terms with the allocated peak. The 4-bit allocated terms were 16% under `max_memory_allocated` on the one 4-bit run measured before #2683 (priced with fp32 embeddings and head), which the margin covers and the estimate alone does not; on current main they are 1.03 of the allocated peak.
- Nothing here prices generation by the model being trained: there is no KV cache and no context length in these terms. The one generation priced is a `distill_mode: sequence` teacher's, in `teacher_generation` (#2909).

**The estimate prices rows that fill the length it is given.** Every micro-batch is `data.max_length` tokens in each of its `batch_size` rows, because the runs its coefficients come from did that. The activations and the logits are proportional to those tokens, and they are most of the estimate of a small model with a large vocabulary: 74% of the 9,718 MiB (10.19 GB) for Qwen3-0.6B at `max_length: 1024`, `batch_size: 2` (1.87 and 1.82 MB per token).

Training data with short rows peaks far lower. On an RTX 5070 Laptop (8 GB), Qwen3-0.6B with LoRA r16 on rows of at most 79 tokens peaked at 2108 MiB allocated and 2462 MiB on the whole card; with `max_length: 256` the peak was the same to the MiB (`soup bench train`). Seventeen more runs from a downstream application (2114 to 3388 MiB of torch-reserved peak, rows of at most 63 to 147 tokens) are in `benchmarks/evidence/vram-qwen3-0.6b-realised-length.json`, held by `tests/test_vram_estimate_realised_length.py`. Priced at the longest row, the estimate's allocated terms were 0.96 to 1.02 of `max_memory_allocated` on the three bf16 runs measured that way (0.84 on the 4-bit run), and its total was 0.91 to 1.23 times the whole-card peak over the eleven clean runs.

For short data, `soup train` does this itself when its pre-flight would refuse the run ([above](#the-pre-flight-and-short-rows)). For anything else, either set `data.max_length` to the longest row rounded up (the pre-flight then prices that length, and nothing is truncated), or pass `seq_len`: an int of at least 1 (a bool or a non-int raises `TypeError`, a value below 1 raises `ValueError`), clamped to `[64, data.max_length]`. The result has `seq_len_requested`, a note, and `seq_len_source`, and its `seq_len` is the length priced. `seq_len=None` is the estimate it always was, and `soup profile` does not take it; the pre-flight prices a length through the same estimate only in the case above.

**When `seq_len` applies.** Only for a run that pads each micro-batch to its longest row: `task: sft`, `modality: text`, `backend: transformers`, with `training.packing`, `training.multipack`, `data.streaming` and `training.stream_layers` off. Then the longest row of the data is the figure to pass, `seq_len_source` is `"caller"`, and a longer row in the data is not priced. Any other run is priced at `data.max_length`, `seq_len_source` is `"max_length"` (so is it when the value is above `data.max_length`), `seq_len_requested` keeps the value, and a note names the reason:

- packing and multipack fill every sequence of a micro-batch to `data.max_length`;
- grpo, ppo and online_dpo generate tokens on top of the prompt; the preference tasks (dpo, kto, orpo, simpo, ipo, bco, preference) and reward_model run a chosen and a rejected sequence per row; distill and unlearn run a second model or set; pretrain's rows are long documents cut to `max_length`; tts, asr, vision and audio carry media tokens; the classifier family, embedding, prm and moe_lora_routing have their own collators. None of those is measured, so `sft` is the only task listed;
- the longest row of a streamed dataset is not known before the run, and layer streaming has its own planner.

**`shape`** is for a model whose `config.json` cannot be read (not in the cache, no network, a gated repository), where the estimate otherwise guesses a shape from the name and prices no logits (`shape_source: "guessed"`, `vocab_size: None`, a note says so). Pass a mapping with `hidden_size`, `num_layers`, `intermediate_size`, `vocab_size` and `params`, all together; a parameter count alone is refused, since it is that blind spot. `num_attention_heads`, `num_key_value_heads` and `head_dim` (for a model whose attention is not `hidden_size` wide, such as Qwen3) and `tie_word_embeddings` are optional. Each field must be a positive int (a bool is refused) and each refusal names the field.

- `params` is a raw parameter count, not billions. The other four numbers are not checked against it beyond a floor: it must be at least `vocab_size * hidden_size`, the embedding table alone.
- Which count to pass depends on the checkpoint, because whether a tied output head is stored once or twice varies. SmolLM2-135M and Qwen2.5-0.5B store it once (the header sum is the loaded count: 134,515,008 and 494,032,768); Qwen3-0.6B and Qwen3-1.7B store it twice (751,632,384 and 2,031,739,904, against 596,049,920 loaded for the 0.6B). Pass the sum of the tensors stored in the checkpoint (the safetensors header sum) when the files are at hand: it is what the evidence rows of this change use, and what the estimate itself reads for a model it can see (`utils/gpu.py:42`; the Hub's header-only metadata call sums the same headers), so the two agree by construction. With only a loaded count of a tied model, add `vocab_size * hidden_size`: that is never too small and at most one head matrix too large. A loaded count passed as it is for a checkpoint that stores the head twice prices `2 * vocab_size * hidden_size * 1.05` bytes lower (about 312 MiB for Qwen3-0.6B) and takes the tightest clean row from 1.002 to about 0.95 of the peak with the margin.
- A wrong `tie_word_embeddings: true` under-prices 4-bit and 8-bit loading (a tied head is one table, an untied one two). Omitting it is the safe choice.
- The shape is used only when the model's own `config.json` cannot be read; a readable one wins and a note says the supplied shape was not used. Weights on disk without a `config.json` keep their measured parameter count over the supplied one. The result has `shape_source: "caller"`. For `task: distill` this is the student's shape; the teacher's is read from `training.teacher_model` the same way, and when its `config.json` cannot be read it is guessed from its parameter count and a note says so.

**The result's keys:** `total_memory_gb`, `total_memory_bytes` (the sum of `memory_terms_bytes`, one entry per term of the table above, which is the exact figure; the `*_gb` fields are rounded to two decimals), `model_memory_gb`, `lora_memory_gb`, `gradients_memory_gb`, `optimizer_memory_gb`, `activation_memory_gb`, `logits_memory_gb`, `dequant_memory_gb`, `optimizer_step_memory_gb`, `teacher_memory_gb`, `distill_memory_gb`, `teacher_generation_memory_gb` (the three `task: distill` terms, 0 for any other task), `overhead_gb`, and what the run was priced on: `model_name`, `model_params_b`, `trainable_params`, `quantization`, `peft`, `lora_r`, `lora_targets`, `batch_size`, `seq_len`, `gradient_checkpointing`, `gradient_checkpointing_tier`, `hidden_size`, `num_layers`, `vocab_size`, `shape_source` (`config.json`, `guessed`, or `caller`), `params_source` and `notes`. `total_memory_gb` is the estimate before the pre-flight's 10% margin; GB are 1e9 bytes.


## Shell Completions (`soup completions`)

Tab-completion for `soup` + every subcommand. The generated script is Click/Typer-backed so new commands are picked up automatically.

Scripts use the installed Typer's completion protocol and response format. Regenerate
an installed script after upgrading Soup or Typer.

```bash
# Bash
eval "$(soup completions bash)"        # current shell
soup completions bash >> ~/.bashrc     # permanent

# Zsh
soup completions zsh > "${fpath[1]}/_soup"

# Fish
soup completions fish > ~/.config/fish/completions/soup.fish
```

Command names and option names complete, straight from the live command tree: `rec` + Tab gives `recipes`, and after `soup train`, `--res` + Tab gives `--resume`. Values do not complete yet — recipe names after `soup recipes show`, for instance — because no option or argument is wired to a value completer. Two are ready for that wiring in `soup_cli/utils/completions.py`: `complete_recipe_name`, and `complete_target_modules`, which since v0.71.1 looks the base model's architecture up in its Hugging Face config when that config is already in the local cache (config only, never a download) and offers that architecture's module names, falling back to the canonical Llama-shape defaults (`q_proj` / `k_proj` / `v_proj` / etc.).


## License Advisor (`soup license-advisor`)

Picking a license-clean base for a specific deployment target is a recurring legal-review pain point. v0.64 captures the three most common deploy contexts as a closed allowlist and surfaces the per-license downstream risk.

```bash
# What licenses are safe for a B2C consumer product?
soup license-advisor --target b2c

# Defense — restricted-use community licenses forbidden
soup license-advisor --target defense

# Per-license check: Llama community license + 800M MAU = block (exit 3)
soup license-advisor --target b2c --license llama-3 --monthly-active-users 800000000
```

The Llama-family allowlist is tight (no `.startswith` over-match), so a hypothetical future `llama-permissive-2030` won't false-trigger the 700M-MAU gate. Composes with v0.60 `soup adapters merge --license <id>` for the merge-time conflict gate.

## Troubleshooting

```bash
soup doctor    # GPU, system resources, dependencies, and version in one place
```

- **`ImportError: DLL load failed while importing _C` (Windows).** PyPI's torch
  wheel is CPU-only. Reinstall a CUDA build; `soup doctor` prints the
  `pip install` command for the wheel your driver can run.
- **`soup version` ≠ `pip show soup-cli`** — multiple Python installs; use a virtualenv.

A core CLI installation can run `soup doctor` and `soup init` with PyTorch absent.
Use [the training extra](models.md#optional-extras) when you are ready to train.
The chat template creates `soup.yaml` with `data.train: ./data/train.jsonl`.
Provide that dataset or update `data.train` to an existing source before training.
