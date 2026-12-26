# Serving, Inference & Export

[← Back to the Soup README](../README.md)

> The OpenAI-compatible inference server, batch inference, benchmarking, merge/export (GGUF/ONNX/TensorRT/BitNet/TorchAO), the Anthropic Messages endpoint, speculative decoding, deploy autopilot, the Web UI, and Agent Forge.

**Contents:**

- [Merge LoRA Adapter](#merge-lora-adapter)
- [Export to GGUF](#export-to-gguf)
- [Batch Inference](#batch-inference)
- [Native MLX text generation](#native-mlx-text-generation)
- [Inference Benchmarking](#inference-benchmarking)
- [Inference Server](#inference-server)
- [Web UI](#web-ui)
- [Inference Server Trace Log](#inference-server-trace-log)
- [Response IDs and Feedback](#response-ids-and-feedback)
- [Soup Quantize — Ergonomic Export Alias](#soup-quantize--ergonomic-export-alias)
- [Llama.cpp Proxy](#llamacpp-proxy)
- [Tail-Latency Stats + Tool-Call Timer](#tail-latency-stats--tool-call-timer)
- [Deploy Autopilot](#deploy-autopilot)
- [Agent Forge](#agent-forge)
- [HF Space SDK Auto-Pick](#hf-space-sdk-auto-pick)
- [Anthropic Messages API Converter](#anthropic-messages-api-converter)
- [Server-Side Tools](#server-side-tools)
- [Anthropic Messages Endpoint](#anthropic-messages-endpoint)
- [Train + measure your own draft (`soup draft`)](#train--measure-your-own-draft-soup-draft)
- [N-gram Speculative Decoding](#n-gram-speculative-decoding)
- [Server-Side Tool Endpoints](#server-side-tool-endpoints)

---

## Merge LoRA Adapter

Merge a LoRA adapter with its base model into a standalone model:

```bash
# Auto-detect base model from adapter_config.json
soup merge --adapter ./output --output ./merged

# Specify base model and dtype
soup merge --adapter ./output --base meta-llama/Llama-3.1-8B --dtype bfloat16

# Merge tensor by tensor without loading the model into RAM
soup merge --adapter ./output --output ./merged --low-memory
```

Both merge paths reuse the base commit recorded in the adapter's `soup_run.json`
when its base ID matches and its revision source is `hub_commit`, and print
`Base revision: <commit> (recorded run)`. A different `--base` override, a local
base, a non-Hugging-Face source or a legacy adapter keeps its existing loading
behavior and prints the revision as unknown; Soup does not query today's Hub
head to fill missing training history.

Standard Transformers merge and the shared live-evaluation loader reconstruct
vocabulary-expanded PEFT adapters on unquantized bases. Keep the saved tokenizer
and full embedding/head weights beside the adapter: Soup checks existing token
IDs and tensor dimensions, resizes the base, then loads the saved weights.
Incomplete or incompatible expanded artifacts fail before merged output is written.
Quantized-base reconstruction is refused; it never falls back to a different
precision. This support does not extend to `--low-memory`, native MLX (#3089),
or the separate `chat`, `diff`, `infer`, `serve` and `export` loaders (#3425).

`--low-memory` reads the base `.safetensors` files and writes the merged files
one tensor at a time, so peak RAM is about one shard (the largest `.safetensors`
file; a single-file model is memory-mapped as a whole, so it saves little). The
tensor values are the same as the regular merge, but the output keeps the base's
shard layout instead of a single `model.safetensors`. It needs the default
`fp16` save format and a plain LoRA adapter; DoRA, `modules_to_save`, rank or
alpha patterns, adapters on embeddings or `lm_head`, an `init_lora_weights`
outside the values below, and base weights stored in a quantized dtype are
refused with a message to run the regular merge. `init_lora_weights` is accepted
when it is `true`, `false`, `0`, `null` or left out, `"gaussian"` or `"mica"` in any
letter case, or `"eva"` or `"orthogonal"` in lower case, as peft spells them;
none of these changes the base weights. Any other value is refused, any other
non-string included (`1`, a list): `"pissa"` (and `"pissa_niter_<n>"`), `"olora"`, `"corda"`, `"loftq"`
and `"lora_ga"` rewrite the base weights at initialization (`lora.init_strategy`
writes `"pissa"`, `"olora"` and `"loftq"`), and peft rejects other spellings
such as `"EVA"`. The merge is
written to a staging directory next to `--output` and moved into place only when
complete; an existing non-empty `--output` is not overwritten, and base-model
files that are symlinks pointing outside the model directory (other than a
Hugging Face cache snapshot) are refused. Only tokenizer and config files
(`.json`, `.model`, `.txt`, `.tiktoken`, `.jinja`) are copied from the base, plus
`.py` files when `--trust-remote-code` is given. Adapter values that cannot be
used safely (a non-positive `r`, a non-finite `lora_alpha`, non-boolean flags,
mismatched LoRA shapes) are refused before anything is written.
Measured on a 1.4 GB Llama-shaped model: 1635 MiB of working memory for the
regular merge against about 190 MiB with `--low-memory`.

ReLoRA training outputs are already standalone dense models: Soup merges the
final active adapter into the accumulated in-memory base before writing the
training output. Load or export that directory directly; `soup merge` is only
for adapter-only outputs and must not be used to reconstruct a ReLoRA run.


### Native MLX adapter fusion

On Apple Silicon, merge an ordinary native text LoRA into a standalone dense checkpoint:

```bash
soup merge --backend mlx --adapter ./mlx-adapter --output ./fused --dtype float32
# Explicit opt-in for a genuinely 4-bit source; output remains dense:
soup merge --backend mlx --adapter ./mlx-4bit-adapter --output ./fused --dequantize
soup infer --backend mlx --model ./fused --input prompts.jsonl --output results.jsonl
```

The shared native loader resolves the saved base identity and validates all adapter
keys/shapes before applying tensors. `--base`, if supplied, must match that identity.
Fusion uses MLX-LM's linear LoRA fusion and dequantizes the whole model, including
untargeted embeddings. `--dtype` chooses float16 (default), bfloat16 or float32;
`--save-format fp16` names the standard dense format, independently of this dtype.
`--dequantize` is a no-op for an already dense base. There is no automatic
requantization. The saved weights, model configuration and
tokenizer reload without the original base/adapter directories; quantization metadata
and live adapter tensors are removed, while tied-weight configuration is preserved.
Saving uses the local base snapshot already loaded, including for a Hub identifier,
with the same file filters as the model loader; uncached README or repository
metadata files are not required, including with MLX-LM 0.31.3. It does not fetch a
Hub README. MLX-LM copies the base's top-level `*.py` files and
`generation_config.json` when present and generates a local README. An `auto_map`
entry still requires explicit `--trust-remote-code` when loading the result.

Output must be new, contained under the current directory and disjoint from both
inputs, including through symlinks. Writes are staged in its parent; failed or
interrupted saves do not publish an incomplete checkpoint. Inputs remain unchanged.
DoRA and other unqualified adapter variants, BNB save formats and explicit
`--double-quant` controls, `--low-memory`, and non-HF hubs are refused on the native path.
Native fusion loads the full model; it does not implement tensor-streaming merge.
`--trust-remote-code` remains opt-in. This qualifies the bounded native lifecycle on
tiny dense/affine 4-bit text fixtures, not general model quality or GGUF conversion.


## Export to GGUF

Export models to GGUF format for use with [Ollama](https://ollama.com/) and [llama.cpp](https://github.com/ggerganov/llama.cpp):

```bash
# Export LoRA adapter (auto-merges with base, then converts)
soup export --model ./output --format gguf --quant q4_k_m

# Export with different quantizations
soup export --model ./output --format gguf --quant q8_0
soup export --model ./output --format gguf --quant f16

# Export a full (already merged) model
soup export --model ./merged --format gguf

# Specify llama.cpp path manually
soup export --model ./output --format gguf --llama-cpp /path/to/llama.cpp

# Show the converter and quantizer's stdout/stderr while they run
soup export --model ./output --format gguf --verbose

# The environment manages its own conversion packages: never attempt pip
soup export --model ./output --format gguf --no-install-deps --verbose
```

Supported quantizations: `q4_0`, `q4_k_m`, `q5_k_m`, `q8_0`, `f16`, `f32`

When export merges a LoRA adapter, it checks the local base model's `config.json`
and the adapter's `tokenizer_config.json` independently. TorchAO export of a full
local checkpoint checks both files in that checkpoint. Export can use a native
Transformers model config or tokenizer when local metadata includes an `auto_map`
entry. A tokenizer that has only a custom mapping requires explicit
`--trust-remote-code`.

GGUF export prints phase lines for toolchain lookup, dependency checking, adapter
merge when needed, conversion and quantization when needed. `--verbose` additionally
streams the converter and quantizer's combined stdout/stderr as lines arrive; the
child tool may buffer its own output. Without the flag, successful child-tool logs
stay quiet. Both modes retain a failure summary; verbose mode keeps a bounded tail
of the last 100 lines (up to 2,000 characters per line) for that summary.

`--no-install-deps` checks `gguf`, `sentencepiece` and `protobuf` in Soup's Python
environment and refuses with the missing package names before merging an adapter
or cloning/running the toolchain. It never runs pip. Install the packages through
your environment manager and retry. This flag does not disable toolchain lookup or
cloning; use `--llama-cpp` to supply your own checkout. Both new flags apply only to
`--format gguf`; other formats refuse them rather than ignore them.

### MTP checkpoint inspection

When a model declares `mtp_num_hidden_layers` but its saved safetensors headers
contain no `mtp.*` or `model.mtp.*` tensors, Soup passes `--no-mtp` to conversion
(including the f16 intermediate for quantized exports). It reads headers only,
including indexed shards, and leaves the model/config unchanged. Actual MTP tensors
are preserved. Malformed or missing checkpoint metadata is refused rather than
treated as absent weights. The selected converter must advertise `--no-mtp` in a
successful `--help` probe (allowed 120 s, because the converter imports
`transformers` before printing help); otherwise choose a compatible checkout with
`--llama-cpp`.

A merged LoRA adapter is the common case: `transformers` drops `mtp.*` tensors when it
loads and saves the model, so the merge has none. LoRA does not train the MTP head, so
the GGUF export copies the base model's head back into the temporary merge before
conversion. The head is cast to the merged dtype, and the export reports `Kept the base
model's MTP head (N tensors)`. The GGUF can then draft with `llama-server --spec-type
draft-mtp`. The base is read from a local directory or the local Hugging Face cache,
never downloaded. The graft is skipped, with a one-line reason, and `--no-mtp` applies
when:
- the adapter's `target_modules` name MTP modules (the trained head cannot be saved);
- the base is not cached locally;
- the base checkpoint cannot be read.

Measured on Qwen3.5 with llama.cpp b12833 on CPU, f16 greedy outputs are identical with
and without drafting. A grafted head drafts 53–57% of tokens after a Kazakh-instruction
LoRA, against 43% for the untouched base. Drafting pays off from 2B up (+10–25% decode
speed). On 0.8B the extra layer costs about as much as it saves. The default `b12423` pin advertises the flag (as the alias of
`--no-nextn`); older pins do not support it.
The shared safetensors header reader currently refuses unsupported dtypes such as
`F8_E4M3`; this inspection can therefore refuse an FP8 checkpoint even when its MTP
tensors are present.

### Converter compatibility

For a fresh default auto-clone, Soup checks the effective text architecture in
`config.json` against capability data generated from the exact `b12423` converter.
`text_config.architectures`, when present, takes precedence over the root's
architecture, as in that converter. Known unsupported architectures are refused
before cloning, installing dependencies, converting or quantizing, with a
`--llama-cpp <dir>` hint. Malformed metadata has a separate diagnostic; metadata
reads are limited to 1 MiB. An adapter is checked after its temporary merge, and
that temporary directory is cleaned up on refusal.

Explicit `--llama-cpp`, `LLAMA_CPP_PATH` and cached checkouts can be newer than the
default pin. Soup probes their own `--print-supported-models` output (TEXT group,
including stderr), with a 15-second timeout. A failed or unrecognized probe is
inconclusive: conversion remains the final check, without applying the default
pin's capability set to that checkout. No runtime network lookup is added.

The shared pin `b12423` registers Qwen3.5 dense and MoE text models, so they pass
this diagnostic on a fresh default checkout. An existing `~/.soup/llama.cpp`
checkout is not updated automatically; remove it to have the next export clone the
pinned tag, then rebuild the quantizer. Older or otherwise selected converters
may still lack support, and the MTP boundary remains tracked in
[#1912](https://github.com/MakazhanAlpamys/Soup/issues/1912).

To regenerate capabilities when changing the pin, obtain the unmodified
`convert_hf_to_gguf.py` and its `conversion/` package from the immutable
upstream commit, then run:

```bash
python scripts/gen_llama_cpp_capabilities.py --converter /path/to/convert_hf_to_gguf.py \
  --package-dir /path/to/conversion \
  --tag b12423 --commit f4d0673917c75493c73fc9b64ab42841600ba944
```

The generated `src/soup_cli/utils/llama_cpp_capabilities.json` records the tag,
commit, source URL, SHA-256 and Git blob identity for the entry script and each
top-level `conversion/*.py` file used to derive the maps. The generator parses registered
classes and inherited model kinds without importing or executing upstream code.
The pin/data guard rejects a changed pin until its capabilities are regenerated.
GGUF export needs `transformers`, which the converter imports at load. Soup now
reports it missing before cloning for default GGUF export rather than letting the
converter fail later; it does not install it automatically. Install the compatible
training extra with `pip install "soup-cli[train]"`.

### Building llama.cpp (required for quantized GGUF)

Soup auto-clones llama.cpp (pinned tag `b12423`) to `~/.soup/llama.cpp` on first use,
but it does **not** build it. The conversion step (`f16` / `f32`) works from the
Python script alone; every *quantized* type additionally needs the `llama-quantize`
binary, so build it once:

```bash
cd ~/.soup/llama.cpp
cmake -B build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-quantize -j 4
```

Soup finds the binary in both single-config (`build/bin/llama-quantize`, Make/Ninja)
and multi-config (`build/bin/Release/llama-quantize.exe`, MSVC/Xcode) layouts, or on
`PATH`. Point at an existing checkout with `--llama-cpp /path/to/llama.cpp` or the
`LLAMA_CPP_PATH` env var.

**Toolchain validated on Windows** (all six quants, then `soup deploy ollama` →
inference): Visual Studio 2022 Build Tools with the *Desktop development with C++*
workload (`Microsoft.VisualStudio.Component.VC.Tools.x86.x64`) + CMake ≥ 3.14, CPU-only.
Linux/macOS need only a C++ toolchain + CMake. CUDA llama.cpp builds are untested
(see [#144](https://github.com/MakazhanAlpamys/Soup/issues/144)).

> Do **not** run `pip install -r ~/.soup/llama.cpp/requirements.txt` — it pins
> `torch~=2.2.1` against the CPU wheel index and will downgrade a CUDA PyTorch,
> breaking training. Soup deliberately installs only the convert script's extra
> dependencies (`gguf`, `sentencepiece`, `protobuf`), unpinned.

### ONNX Export

Export models to ONNX format for use with [ONNX Runtime](https://onnxruntime.ai/).
The supported path uses **two environments**: keep training and adapter merging
in the training environment, and install only `soup-cli[onnx]` in a separate
export environment. Installing `[train]` and `[onnx]` together is unsupported.

For an adapter-only output, merge it in the existing training environment first;
a standalone dense checkpoint can be exported directly. For compatible model
configurations and tokenizers, the POSIX workflow is:

```bash
# In the existing training environment, for an adapter-only output:
soup merge --adapter ./output --output ./merged

# Switch to a fresh export-only environment:
python3 -m venv .venv-onnx
source .venv-onnx/bin/activate
```

Install the [qualified export-only pins below](#qualified-export-only-setup),
including CPU PyTorch and the compatible Optimum/Transformers versions, in this
environment before exporting:

```bash
soup export --model ./merged --format onnx --output ./model_onnx
```

On Windows, activate the export environment with
`.venv-onnx\Scripts\Activate.ps1` in PowerShell instead of `source`.

To check a causal-LM export numerically on your own inputs, add `--validate-onnx`:

```bash
soup export --model ./merged --format onnx --validate-onnx \
  --prompts ./prompts.txt --atol 0.0001 --output ./model_onnx
```

The prompt file is UTF-8, one text per line, or `.jsonl` with one
`{"prompt": "..."}` object per line. Convert a JSON array to one of these formats.
If you previously used a plain-text file named `prompts.json`, rename it to `prompts.txt`.
The check uses the same token IDs for the source
model and ONNX Runtime, compares **all logits**, and prints maximum absolute error,
element-weighted mean absolute error, the tolerance and PASS/FAIL. It runs both models
on CPU in float32, one prompt at a time, without a chat template, padding or truncation.
The default absolute tolerance, `0.0001`, is a configurable starting point for an FP32
smoke check; it is not a model-independent quality threshold. There is no additional
relative tolerance. Non-finite logits never pass.

Allow RAM for both the source model and ONNX Runtime: the source's float32 weights
alone need roughly four bytes per parameter, plus logits and runtime buffers.
A large merged checkpoint can therefore need substantially more RAM than its file size.

The first version supports `--onnx-task text-generation` with exactly one ONNX graph,
standard integer token inputs and a float32 `logits` output. Cached decoding, split
graphs, other tasks and unknown inputs are refused. Inputs are limited to 1 MiB,
32 non-empty prompts and 512 tokens per prompt; exceeding a limit refuses the check
rather than silently checking a subset. A check on these inputs says nothing about
held-out accuracy or generation with a KV cache.

After the requested validation runs, exit **0** means PASS and **2** means a numerical
FAIL: logits exceeded the tolerance or were non-finite. Exit **3** means invalid
validation input, missing validation dependencies or an unsupported/failed comparison.
Exporter failures retain their existing exit code **1**.

Exit **2** is also an existing export usage code: for example, `--verbose` or
`--no-install-deps` with ONNX is refused before export because those options require
GGUF. A script must not classify exit 2 alone as numerical drift. The numerical case
prints the `ONNX Logits Validation` report with `FAIL` and error figures; option
conflicts print their option-specific diagnostic and no validation report. Invalid
validation arguments print `ONNX validation input error` and exit 3; an unusable
comparison prints `ONNX validation could not run` and exits 3. These existing export
option-conflict codes are unchanged with or without the validation flag.

If the numerical check fails or cannot run after export, the diagnostic names the
output directory and says validation did not pass. The exported files remain for
inspection. The command skips the completion panel and registry attachment. For an adapter,
the reference is its freshly merged model, checked before the temporary merge is removed.
Without `--validate-onnx`, export behaviour is unchanged; `--prompts` and `--atol` require
the flag.

**Supported exporter/dependency policy.** ONNX export and the opt-in validation
check use the separate export-only environment described above. The `[onnx]`
extra remains `optimum[onnxruntime]>=1.16.0`; this feature does not change any
dependency bounds or select a different export backend. The policy is confirmed
in [the exporter support decision](https://github.com/MakazhanAlpamys/Soup/issues/2676#issuecomment-6816046820).

#### Qualified export-only setup

**Why the environments are separate.** The tested
`optimum-onnx==0.1.0` requires Transformers below 4.58, while Soup's training extra requires
Transformers 5.16.1 or newer. These requirements do not fit in one environment. For a
merged checkpoint whose model configuration and tokenizer are supported by Transformers 4.57.6,
the following separate, export-only environment was checked on Linux / Python 3.12:

```bash
python3 -m venv .venv-onnx
.venv-onnx/bin/python -m pip install "torch==2.6.0" \
  --index-url https://download.pytorch.org/whl/cpu
.venv-onnx/bin/python -m pip install -e ".[onnx]" \
  "optimum==2.1.0" "optimum-onnx==0.1.0" "transformers==4.57.6"
.venv-onnx/bin/python -m pip check
.venv-onnx/bin/python -m soup_cli.cli export --model ./merged --format onnx \
  --validate-onnx --prompts ./prompts.txt --output ./model_onnx
```

Install only the ONNX extra there; keep training and merging in their training environment.
**Known tokenizer limit:** a checkpoint saved by Transformers 5 may have a tokenizer
that the export environment's 4.x loader cannot read. For example, a tokenizer saved
as `TokenizersBackend` cannot be loaded by the tested 4.x loader. Such a checkpoint
is outside this export path's compatibility scope; do not rename its tokenizer
class to bypass the error. Transformers-5-only architectures are likewise not
qualified by these checks.

The compatibility report and a separate native-PyTorch lab prototype are in
[the ONNX qualification record](../benchmarks/onnx-export-compatibility-2026-11-11.md).
That prototype remains a lab harness. A native exporter for Transformers 5 would
require a separate issue and optional-dependency decision; it is outside this feature.

### TensorRT-LLM Export

Export models to TensorRT-LLM format for high-throughput GPU inference:

```bash
pip install "soup-cli[tensorrt]"
soup export --model ./output --format tensorrt
soup export --model ./output --format tensorrt --output ./model_trt
```

`pip install tensorrt_llm` pins its own `torch`/`transformers`/`numpy`/`datasets`
versions, which can downgrade a training environment's stack. Install it in a
separate environment from the one you trained in, and export there.

### BitNet 1.58 TQ1_0 GGUF Export (live in v0.71.20)

Export a BitNet 1.58-bit model as a `TQ1_0` (1.58-bit ternary) GGUF via
llama.cpp's convert→quantize pipeline. Both the `bitnet` alias and the explicit
`tq1_0` flavour map to the same `TQ1_0` quantization (no importance matrix is
needed — ternary weights export directly):

```bash
soup export --model ./output --format bitnet   # → TQ1_0 ternary GGUF
soup export --model ./output --format tq1_0     # same flavour
soup export --model ./output --format bitnet --llama-cpp /path/to/llama.cpp
```

A built llama.cpp toolchain is required; LoRA adapters are auto-merged before
export. See [Performance & Quantization → BitNet](performance-and-quantization.md)
for the training side.

After export, use with Ollama manually or auto-deploy:
```bash
# Manual (3-step)
echo 'FROM ./my-model.q4_k_m.gguf' > Modelfile
ollama create my-model -f Modelfile
ollama run my-model

# Auto-deploy (1-step)
soup export --model ./output --format gguf --deploy ollama --deploy-name my-model
```

### Deploy to Ollama

Deploy a GGUF model directly to your local [Ollama](https://ollama.com/) instance:

```bash
# Deploy a GGUF model
soup deploy ollama --model ./output/model.q4_k_m.gguf --name soup-my-model

# Deploy with system prompt and parameters
soup deploy ollama --model ./model.gguf --name soup-chat \
  --system "You are a helpful assistant." \
  --template chatml \
  --parameter temperature=0.7 \
  --parameter top_p=0.9

# Export + deploy in one command
soup export --model ./output --format gguf --deploy ollama

# List Soup-deployed models
soup deploy ollama --list

# Remove a model
soup deploy ollama --remove soup-my-model
```

Auto-detected chat templates: `chatml`, `llama`, `mistral`, `vicuna`, `zephyr` (or `auto` to infer from soup.yaml).

### Registry Attachment and Deploy Options

`soup export` integrates with Soup's local artifact registry and deployment workflows:

- **Deploying on export (`--deploy`)**: `--deploy ollama` is supported for GGUF-family formats (`gguf`, `gguf-ud`, `bitnet`, `tq1_0`). For non-GGUF formats (`onnx`, `tensorrt`, `torchao`), `--deploy` fails fast with an informative error because Ollama cannot load non-GGUF weight files. Use `--deploy-name` to assign a custom model name in Ollama.
- **Registering exports (`--registry-id`)**: Pass `--registry-id <id>` to record and attach exported artifacts to a local registry entry across all export formats (`gguf`, `gguf-ud`, `bitnet`, `tq1_0`, `onnx`, `tensorrt`, `torchao`). Without the flag, `soup export` looks for the entry registered from the run that wrote `--model`: it compares each entry's run `output_dir` in the experiment tracker with `--model` (resolved paths, the newest 1000 entries). Entries without a run id never match, and when several match (one run registered twice, or several runs trained into the same directory) the most recently registered entry wins; the attach line names the entry it chose, and nothing is attached when no entry matches. A run whose output directory was recorded as a relative path (as the tracker stored the default `./output` until #2725) is resolved against the current directory, so it matches when you export from the directory it trained in. If the registry or the experiment tracker database cannot be read, the export still succeeds and prints a warning instead of attaching; pass `--registry-id` to attach explicitly. When an export produces a directory (such as multi-shard safetensors, ONNX data, or TensorRT engine files in `<output>/engine/*.engine`), all produced weight and engine files are discovered and attached to the registry entry.


## Batch Inference

Run a model on a list of prompts and save results:

```bash
# JSONL input (each line: {"prompt": "..."})
soup infer --model ./output --input prompts.jsonl --output results.jsonl

# Plain text input (one prompt per line)
soup infer --model ./output --input prompts.txt --output results.jsonl

# Custom generation settings
soup infer --model ./output --input prompts.jsonl --output results.jsonl \
  --max-tokens 512 --temperature 0.3
```

Output is JSONL with `prompt`, `response`, and `tokens_generated` fields. Shows a progress bar and throughput summary.


### Native MLX text generation

On Apple Silicon, install `soup-cli[mlx]` and select the native backend explicitly:

```bash
soup infer --backend mlx --model ./mlx-adapter --input prompts.jsonl --output results.jsonl
# A local native base model also works without an adapter:
soup infer --backend mlx --model ./mlx-base --input prompts.jsonl --output results.jsonl
```

Interactive chat uses the same component and artifact contract:

```bash
soup chat --backend mlx --model ./mlx-adapter --temperature 0
soup chat --backend mlx --model ./mlx-base
```

Chat preserves conversation history, `/quit`, `/clear` and `/system`.
Ctrl-C or end-of-input during native generation ends the session with `Goodbye!`;
its in-memory conversation history is discarded.
Native adapters passed to the default chat backend are refused with a backend hint.

Inference uses a shared MLX loader and generation implementation. Native Soup
adapters carry `model`, `num_layers` and resolved `lora_parameters` in
`adapter_config.json`, alongside `adapters.safetensors`. The base identity comes from
that metadata; `--base`, if supplied, must identify the same base. A relative base
path in the metadata is resolved from the inference command's current directory,
so run from the training directory or use an absolute base path when training.
All saved tensor names and shapes must exactly match the reconstructed adapter. Missing, extra,
nonfinite or incompatible tensors fail before generation. A native adapter supplied
to the default Transformers backend is refused with a backend hint.

The initial native consumer supports ordinary linear text LoRA (including the saved
rsLoRA scale), with dense or genuinely 4-bit MLX bases, and base-only generation.
Adapters trained with native linear RoPE scaling record `rope_scaling` in `adapter_config.json`,
which is re-applied during generation and fusion for unquantized base models (quantized bases
with RoPE scaling are refused). DoRA, full-finetune adapters, embedding/switch-layer targets
and other quantized adapter targets are refused.
Native HTTP serving has its own dense-only [supported slice](#native-mlx-http-serving).
See [native MLX adapter fusion](#native-mlx-adapter-fusion) for standalone checkpoints.
Use the base tokenizer's chat template; rendered special tokens are encoded once.
Temperature zero selects greedy decoding; positive temperature uses nucleus sampling
with `top_p=0.9`, matching the Transformers inference default. `--max-tokens`
limits generation to 1–16384 tokens. No seed flag or reproducibility promise for
sampling is introduced. Declared model and tokenizer EOS IDs terminate generation; batch
`tokens_generated` includes a sampled terminating token, while `response` contains
completion text only.

MLX selects its native device: omit `--device`. Only the HF/local source path,
`--task text` and `--batch-size 1` are supported; CUDA graphs are refused. Batch
rows retain their input order and JSONL schema. If generation fails, already flushed
rows remain available and the command fails without reporting completion.
Model loading remains subject to `--trust-remote-code`; it is disabled by default.
The shared remote-code policy refuses a local base that declares custom code
unless the flag is supplied, and prints the same opt-in warning as Transformers.
The MLX path does not import Torch, PEFT or TRL.


## Inference Benchmarking

Quickly measure your model's generation speed and memory footprint before deployment:

```bash
# Benchmark local speed and VRAM usage on 3 automatically generated prompts
soup bench ./output

# Customizing benchmarking parameters
soup bench ./output --num-prompts 5 --max-tokens 256

# Use custom prompts from a text file (one per line) or JSONL
soup bench ./output --prompts-file my_prompts.txt
soup bench ./output --prompts-file bench_suite.jsonl
```

This acts as a built-in "speedometer," outputting Tokens-Per-Second (TPS), Total Latency, and Peak VRAM allocations into a clean status table.

`soup bench <model>` is shorthand for `soup bench infer <model>`; both take the same flags.

### Training benchmark

`soup bench train` runs a short, fixed-length SFT job from your config and writes a JSON report.
It exists so a throughput number carries evidence that the model was training while it was
measured (#836):

```bash
soup bench train --config soup.yaml --steps 20 --warmup 3 -o bench-train.json
```

The run trains for exactly `--steps` optimizer steps, logs every step, saves nothing, and writes
into a scratch directory, not the config's `output`. The first `--warmup` steps are measured but
left out of the timing. It measures `task: sft` on the transformers backend and refuses any other
task or backend by name.

It exits **1** in two different ways, and only one of them leaves a report:

- **Pre-flight refusals write no report.** A task or backend it does not measure, `--steps` not
  above `--warmup`, and a model with zero trainable parameters are all refused before training
  starts. Nothing is written to `-o`; the reason is printed.
- **Post-run check failures write the report**, with `valid: false` and one entry per failed
  check in `failures`. A run that did not train is a result, and the file keeps the evidence.

The checks, all run on the finished report (`trainable_parameters` is also the pre-flight
refusal above, so in ordinary use it fires there and writes nothing):

| check | fails when |
|---|---|
| `trainable_parameters` | no `requires_grad` tensor has real storage (`meta` ones are counted apart). Checked before training too, because the Trainer would otherwise die in autograd without naming the cause |
| `grad_norm` | a counted step logged `grad_norm == 0.0` or a non-finite norm. A backend that logs no norm is `"not reported by this backend"`, never `0.0` |
| `parameters_changed` | the trainable parameters are bit-identical before the first step and after the last. This check needs no `grad_norm`, so it also covers backends that log none |
| `step_count` | fewer optimizer steps ran than were requested |

Only post-warm-up steps are checked for `grad_norm`. Under fp16 the GradScaler can skip its first
steps on overflow and log a non-finite norm; raise `--warmup` past them rather than reading that
as divergence.

Report fields:

| field | meaning |
|---|---|
| `valid`, `failures` | the verdict, and one `{check, message}` per failed check |
| `checks` | `trainable_parameters` (count), `grad_norm` (state), `parameters_changed` (bool) |
| `timing` | `median_seconds`, `p95_seconds` (nearest-rank), `counted_steps`, `warmup_steps_discarded`, `total_seconds`, and `step_seconds`: every counted step's time in run order, so a run that changed mode mid-flight shows where |
| `tokens` | `useful` (supervised: `labels != -100`), `total`, and `utilisation` (`useful / total`), counted from the batches `training_step` received |
| `throughput` | `useful_tokens_per_second` and `total_tokens_per_second` |
| `memory` | `max_memory_allocated_bytes` and `max_memory_reserved_bytes`, kept separate and read after `reset_peak_memory_stats`. Both are `null` off CUDA. Never read from `nvidia-smi` |
| `provenance` | device, card, CUDA runtime, compute capability, driver version, SM clock during the counted steps (`sm_clock_mhz_busy`: `min`, `median`, `max` and `sample_count` of `nvidia-smi` samples kept only from the post-warm-up steps. Queries start on a 100 ms schedule, and a slower query skips ticks. Each is timestamped at the midpoint of its query, taken for torch's own device by PCI bus id (nvidia-smi's first GPU when torch does not report one); memory is never read this way. With no sample in the window the numbers are `null`, and `unavailable_reason` says why: `"not a CUDA run"`, `"no nvidia-smi tool found"`, `"nvidia-smi returned no readable SM clock"`, or `"no sample fell inside the counted steps"` (a run too short for the schedule). It is `null` whenever there are numbers), platform, Python, package versions (torch, transformers, peft, trl, bitsandbytes, accelerate), dtype, optimizer, seed, data seed |
| `config_hash`, `resolved_config` | sha256 of the fully resolved config, and the config itself, so a schema-default change that moves a run shows up (#716) |
| `steps_requested`, `steps_measured` | what was asked for and what ran |

A step's time runs from the previous step's end to its own end, so data loading counts. The first
step runs from its own start. On CUDA each boundary is read after `torch.cuda.synchronize()`.
`parameters_changed` proves that something moved, not that the model learned anything useful. It
is a floor, not a quality gate.


## Inference Server

`--auto-quant` currently refuses with exit code 2. Soup cannot compare GGUF, AWQ,
GPTQ, FP8, and an unquantized baseline before a serving engine has loaded them;
timing an unevaluated stub would make the result depend on timer noise and could
force a format the checkpoint does not contain. Quantize the checkpoint explicitly,
then serve that checkpoint without `--auto-quant`.

Start a local OpenAI-compatible inference server:

```bash
# Install server dependencies
pip install "soup-cli[serve]"

# Start server
soup serve --model ./output --port 8000

# With custom settings
soup serve --model ./output --port 8080 --host 127.0.0.1 --max-tokens 1024
```

Endpoints:
- `POST /v1/chat/completions` — chat completions (streaming supported)
- `GET /v1/models` — list available models
- `GET /health` — health check

On the Transformers backend, `"stream": true` on `/v1/chat/completions` sends the reply
as the model generates it (word by word), so the first chunk arrives before generation
ends. The chunk fields, final chunk, `[DONE]` and `finish_reason` are the same as for a
reply generated in full. A request served with `--reasoning-parser`, a draft model
(`--speculative-decoding`), n-gram lookup or MoLE routing is generated in full first and
sent afterwards, and so is a request to a model whose generation config sets beam search
(`num_beams` above 1) or several return sequences. A `/v1/messages` request with
`"stream": true` follows the same rules (see [Anthropic Messages Endpoint](#anthropic-messages-endpoint)).
Use `--backend vllm` for token streaming with speculative decoding.

When serving a LoRA adapter with `--backend vllm`, Soup uses the `hub_commit`
in the adapter's `soup_run.json` if its base ID matches the selected Hugging Face
base and `adapter_config.json` has no conflicting revision. The commit pins
the engine's model and tokenizer and Soup's base-tokenizer
fallback for chat templates. An adapter-local tokenizer still has priority for
the chat template. For an older adapter with no matching recorded commit, a local
base, a different `--base` override, or a ModelScope base, startup reports the
base revision as unknown and uses the existing loaders.
If vLLM cannot load the recorded commit, server startup fails without retrying
at the current Hub revision. Cache that exact commit before serving offline.

Compatible with OpenAI SDK:
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
response = client.chat.completions.create(
    model="output",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

On the default Transformers backend, including a MoLE runtime, `finish_reason` is `"length"` when generation used the whole `max_tokens` budget without an end token and `"stop"` otherwise, even when the end token is the last one the budget allows. `/v1/messages` reports the same as `stop_reason` `max_tokens` / `end_turn`, or `stop_sequence` when a stop string ended the reply (and then `stop_sequence` carries the matched string, `null` otherwise), in the reply and in the final `message_delta` event.

**Stop strings.** `/v1/chat/completions` takes the OpenAI `stop` field and `/v1/messages` the Anthropic `stop_sequences` field:

- `stop` is a string, a list of at most 4 non-empty strings, or `null`. `stop_sequences` is a list only (a bare string is refused). Each string is at most 256 characters; an empty list means no stop string.
- A value outside that is answered with a 400 whose message names the field (`stop` or `stop_sequences`) and the rule it broke; it never repeats the value.
- The reply is cut before the first stop string to complete, and the stop string and everything after it are never returned, in a streamed reply as well. Whitespace left before the cut is dropped.
- A match gives `finish_reason` `"stop"` (`stop_reason` `"stop_sequence"` on `/v1/messages`), even when the reply also used its whole `max_tokens` budget.
- On the plain Transformers path generation ends at the match. With `--reasoning-parser`, a draft model, n-gram lookup, MoLE routing, or a model that sets beam search or several return sequences, the reply is generated in full and cut afterwards (with `--reasoning-parser`, after the reasoning block is removed).
- Only the Transformers backend honours the field: the vLLM, SGLang and MII backends do not forward it, so their replies are not cut.

### KV Cache Quantization (`soup serve --kv-cache-type`)

Shrink the inference-time KV cache on the transformers backend:

```bash
soup serve --model ./output --kv-cache-type bf16   # cache in the model compute dtype
soup serve --model ./output --kv-cache-type q8_0   # 8-bit quantized cache (needs `hqq`)
```

`bf16` and `f16` need no extra dependency. Install `hqq` for `q8_0`. Soup currently
refuses `fp8` on every serving backend. See
[KV Cache Types](performance-and-quantization.md#kv-cache-types-v0530) for details.

### Native MLX HTTP serving

On Apple Silicon, install both extras and serve a local dense text causal model or
an ordinary native Soup LoRA adapter:

```bash
pip install "soup-cli[mlx,serve]"
cd /path/containing/your/models
soup serve --backend mlx --model ./mlx-base
# Or load the base named by a native adapter's metadata, once at startup:
soup serve --backend mlx --model ./mlx-adapter
```

This uses the existing HTTP app and the shared MLX loader/template/generator. It
supports `/health`, `/v1/models` and `/v1/chat/completions` only. There are no tool,
adapter-switching, legacy completions, Anthropic messages or metrics routes. One
fixed model and optional standard LoRA stay loaded for the process; the request's
`model` must match `/v1/models` (or be omitted). There is no Transformers fallback.
A missing MLX-LM dependency is refused by the public CLI with an installation hint
before server startup. Readiness is reported only after successful native loading;
startup failure stops the server. Quantized bases are currently refused by serving, although native batch
inference retains its separately qualified 4-bit support.

Generation is serialized on one native worker with at most **8 waiting requests**.
An additional request receives **503** with `Retry-After: 1`. Each request has a fresh
decode iterator, KV cache and private random seed. Disconnecting cancels queued work
or stops an active decode at the next safe step, closes its iterator and releases the
next request. A running native prefill/kernel is not interrupted mid-call. A slow
stream reader buffers at most 8 native increments before applying backpressure.
Each increment waits at most **30 seconds** for an output-queue slot
(`OUTPUT_PUT_TIMEOUT_SECONDS`). On expiry, the job is cancelled, its iterator is
closed and the worker proceeds to the next request. A streamed response blocked on
ASGI send is also cancelled; it does not fabricate a successful finish or `[DONE]`.
This is an output-backpressure deadline, not a total generation or kernel timeout.
A warning names the configured put deadline when a stalled reader is cancelled.

Messages accept text-only `system`, `user` and `assistant` roles. Supported controls
are `temperature` (0–2; zero is greedy), `top_p` (greater than 0, at most 1),
`max_tokens` (1–16384),
`stream`, and `stop` (one string or up to four, each 1–256 characters). Stops can span
increments and are excluded from content. Requests are capped at **1 MiB**, **128
messages**, **65536 characters per message**, and **16384 input tokens**. These caps
do not extend a checkpoint's context window. Invalid/extra fields, including tools,
multimodal content, `n`, `seed`, logprobs, per-request adapters and `stream_options`,
are refused rather than ignored. `top_p: 0` is refused: MLX-LM treats zero as
disabled nucleus filtering, not a zero-mass nucleus. Model/adapter paths are operator startup inputs,
not request parameters. Validation errors expose only location, message and error
type, without echoing input or exception context. Local paths and their files must stay under the working
directory without symlinks; a base Hub identity may come from adapter metadata.
`--trust-remote-code` retains the shared default-deny policy.

Streaming is incremental SSE: assistant role, content deltas, a terminal chunk with
`finish_reason` and `usage`, then `[DONE]`. Usage counts actual prompt and sampled
tokens, including a sampled EOS or a token containing a suppressed stop string.
Nonstreamed responses use the same accounting. `stop` covers EOS and stop strings;
`length` means the generation limit was reached. An error before the first increment
returns an HTTP error; after headers it emits a sanitized SSE error and `[DONE]`.
Among generation errors, only empty or over-limit tokenized prompts are 422;
internal engine failures,
including other `ValueError`s, are 500 errors. Client disconnects end quietly rather
than being raised as ASGI task cancellations.

The existing bind/token, CORS and browser-Origin policy is unchanged. In particular,
generation routes do **not** authenticate bearer tokens, even on a non-loopback bind:
the startup token requirement is not an inference access-control layer. Keep the
loopback default or protect an exposed service at the proxy/network layer. A proxy
Host is allowed on generation routes; a foreign browser Origin is refused.

Omit `--device` (MLX selects its native device). Backend-specific flags such as
tensor parallelism, speculative decoding, prefix caching, KV-cache overrides,
structured output, steering, tracing, dashboards and non-HF hubs are refused.
Runtime adapter loading (`--adapter-dir`) and feedback recording (`--feedback-log`)
are also refused at startup.
See the [native qualification and route review](../benchmarks/mlx-serve-2001.md).

### vLLM Backend (2-4x Faster Inference)

Use [vLLM](https://github.com/vllm-project/vllm) for significantly better throughput in production:

> **Install `[serve-fast]` in a separate environment from `[train]`.** Their
> accelerator stacks can still resolve different `torch` builds. `soup env
> check` flags an installed package that violates this distribution's declared
> bounds (exit code 3), so you can catch a contaminated venv before a run relies
> on it.

```bash
# Install vLLM support (in its own environment, not the training one)
pip install "soup-cli[serve-fast]"

# Start with vLLM backend
soup serve --model ./output --backend vllm

# Multi-GPU with tensor parallelism
soup serve --model ./output --backend vllm --tensor-parallel 2

# Control GPU memory usage
soup serve --model ./output --backend vllm --gpu-memory 0.8

# Cap the sequence length when the KV cache does not fit
soup serve --model ./output --backend vllm --max-model-len 8192
```

> **Tip:** Soup auto-detects vLLM. When installed, you'll see a hint during `soup serve` if you haven't enabled it yet.

The vLLM backend applies the **model's own chat template**, exactly like the
transformers backend, and encodes the rendered prompt itself so the engine
receives the same token ids Soup trains on rather than re-tokenizing the string.
(The MII backend also tokenizes through a wrapper around the same tokenizer, so
a templated prompt reaches its engine with the ids the template implies, #891.)
A model that ships no chat template falls back to a generic `User:` /
`Assistant:` prompt, and the server says so at startup. `finish_reason` reports `"length"` when a response
hits `max_tokens` and `"stop"` otherwise (`/v1/messages` maps those to
`max_tokens` / `end_turn`).

### SGLang Backend

Use [SGLang](https://github.com/sgl-project/sglang) as an alternative high-throughput backend:

```bash
# Install SGLang support
pip install "soup-cli[sglang]"

# Start with SGLang backend
soup serve --model ./output --backend sglang

# Multi-GPU with tensor parallelism
soup serve --model ./output --backend sglang --tensor-parallel 2
```

The backend needs SGLang 0.5.1 or later, which the `[sglang]` extra installs: older
releases refuse to start an engine with a LoRA adapter unless its radix cache is turned
off, and Soup leaves it on.

Like the transformers and vLLM backends, the SGLang backend applies the
**model's own chat template** via the same shared prompt builder (falling back
to a generic `User:` / `Assistant:` prompt for template-less models). When the
template rendered the prompt, Soup encodes it itself and posts the token ids to
the runtime's `/generate` endpoint, so the engine cannot add a second BOS to
the one the template already rendered (#890); the template-less fallback is
still sent as a string and tokenized by the engine as before. `finish_reason`
reports `"length"` when a response hits `max_tokens` and `"stop"` otherwise, so
a client doing continue-on-length can tell a truncated answer from a completed
one (#360).

A LoRA adapter passed as `--model` is served on its base model (read from
`adapter_config.json`, or `--base`), with the adapter registered in the engine
under the name `adapter`. SGLang applies an adapter only to the requests that
name it and runs every other request on the base weights, so the backend names
it in every request, streaming or not. **This changed:** the adapter used to be
registered but never named, so every answer came from the base model while the
response reported the adapter's name (#1724). A full model's requests name no
adapter.

When an adapter's recorded Hugging Face commit matches the selected base and
the adapter config has no conflicting revision, SGLang uses that commit for the
base and runtime tokenizer. Soup still checks the adapter-local tokenizer first
and uses the recorded commit for the base fallback. The startup output reports
the commit or an unknown revision. ModelScope keeps its existing resolution.
If the recorded commit cannot be loaded, startup fails without retrying at the
current Hub revision.

It also honours `--trust-remote-code` like every other backend. **This changed:**
the SGLang runtime and its tokenizer previously loaded with `trust_remote_code`
hardcoded on, so a model's custom repo code executed whether or not you opted in
— the pre-flight panel announced it but offered no way to decline. A model that
needs custom code now **fails to load** on this backend unless you pass the flag:

```bash
soup serve --model ./output --backend sglang --trust-remote-code
```

### Speculative Decoding

Use a smaller draft model to speed up generation. **Measure before you trust it** — see
[Train + measure your own draft](#train--measure-your-own-draft-soup-draft) below. Speculative
decoding is only a win when the draft agrees with the target often enough to pay for its own
forward pass; on a small target it is frequently a *slowdown*.

```bash
# Transformers backend — uses HF assisted generation
soup serve --model ./output --speculative-decoding small-draft-model --num-speculative-tokens 5

# vLLM backend — uses vLLM native speculative decoding
soup serve --model ./output --backend vllm --speculative-decoding small-draft-model

# Auto-pair: Soup picks the draft for you based on the target family
soup serve --model meta-llama/Llama-3.1-70B-Instruct --backend vllm --auto-spec
# → auto-paired: meta-llama/Llama-3.2-1B-Instruct (target: Llama-3.1-70B-Instruct)
```

`--auto-spec` handles Llama 3.1/3.3/4, Qwen 2.5/3, Mistral Large, Mixtral, DeepSeek V3/R1, and Gemma 2/3. Models without a known draft pairing (e.g. 8B-or-smaller targets where draft+target overhead outweighs the gain) print a yellow "no draft" note and fall back to standard decoding. A draft you trained yourself with `soup draft distill` is picked up **before** this built-in table.

Cross-tokenizer speculative decoding is supported on the Transformers backend via Universal Assisted Decoding (UAD). When target and draft models use different tokenizers, Soup loads the draft tokenizer and routes through Transformers' cross-tokenizer candidate generator. This requires a `transformers` version supporting cross-tokenizer assisted decoding (Soup raises a clear error if the installed version lacks this capability). Same-tokenizer pairs continue using the native single-tokenizer assisted generation path.

Soup compares the loaded tokenizer pair once at server startup. Both ordinary and streaming
requests reuse that decision. Transformers may still read the vocabularies to initialize its
own translation table on the first sampled cross-tokenizer request.
Transformers 5.16.1 also checks the models' configured vocabulary sizes. With equal sizes it
rejects a cross-tokenizer request even if token IDs differ. With different sizes it requires
both tokenizers, even if they have identical token IDs.

### Train + measure your own draft (`soup draft`)

The question nobody answers before enabling speculative decoding: *would the draft actually
propose the tokens my model is going to emit?* `soup draft measure` answers it.

```bash
# Would this draft pay off? Acceptance rate + REAL plain-vs-assisted throughput.
soup draft measure --target ./my-tuned-model \
  --draft HuggingFaceTB/SmolLM2-135M-Instruct \
  --prompts prod-prompts.jsonl

# Distil a draft from your own target, then serve it automatically.
soup draft distill --target ./my-tuned-model \
  --draft-base HuggingFaceTB/SmolLM2-135M-Instruct \
  --data traffic.jsonl -o draft/
soup serve --model ./my-tuned-model --auto-spec     # picks up ./draft
soup draft list
```

**Acceptance rate** is the fraction of the target's own greedy tokens the draft would have
proposed correctly (teacher-forced argmax agreement — the metric the Medusa/EAGLE papers report).
Higher is better, and the STRONG / MODERATE / WEAK band (≥70% / ≥50%) grades the rate alone. **It
does not say whether the pair is faster.** That depends on how much faster the draft is than its
target: on the one pair measured at scale (Llama-3.1-8B target, Llama-3.2-1B draft, one H100),
81.3% acceptance was STRONG and assisted generation ran at 0.48x of plain.
`--min-acceptance 0.6` exits **2** below the floor, so CI can gate on it (exit 0 = ok, 2 = below
floor, 1 = error).

**Break-even and draft length.** `measure` also times the draft decoding alone and reports:

- **Latency ratio** `c` = plain tok/s ÷ draft-alone tok/s: what one draft token costs in target
  steps.
- **Break-even acceptance** at the `--num-assistant-tokens` in use: the rate at which assisted
  generation would stop being slower. "None" means no rate pays, which is always the case once the
  draft is no faster than the target.
- **Best k**: the draft length in 1..64 that maximises the modelled speedup at your measured
  acceptance.

These three are **modelled, not measured**. They use the standard expected-tokens model:
per-position acceptance `a` independent across positions, `E = (1 − a^(k+1)) / (1 − a)` tokens per
step at a cost of `k·c + 1` target steps. So they're a ceiling that excludes framework overhead.
On the H100 pair above the model gave 0.955x at k=5 against a measured 0.481x. To measure
instead, add `--sweep-k 1,2,3,5,8` (at most 8 values). It times assisted generation at each k and
reports the measured best k beside the modelled one. The numbers are a single greedy run, and
`soup serve` samples at temperature 0.7 by default, so treat the best k as a starting point.

For cross-tokenizer drafts, Soup credits complete target tokens covered by the matching prefix of
each proposal round. A mismatch ends credit for that round. A target token whose alignment cannot
be verified stays in the denominator and earns no credit.

`distill` runs logit KD through the existing `task: distill` trainer and emits a **dense** model
(a PEFT adapter directory cannot be loaded as an `assistant_model`). When draft and target share a
tokenizer, standard distillation is used. When tokenizers or vocabularies differ, `soup draft distill`
automatically routes through cross-tokenizer Universal Logit Distillation (`uld_strategy: wasserstein_aligned`).
A `soup shrink` output makes a good draft base: same tokenizer by construction.

**Cross-tokenizer measurement.** When tokenizers differ, raw token IDs cannot be compared directly.
Soup compares raw IDs only when both tokenizers report the same base vocabulary size, the same
token-to-ID map (including added tokens), and matching encodings on its five probe strings.
`soup draft measure` checks the draft's decoded continuation from the verified target prefix.
After a mismatch, later tokens can earn credit when proposed again from the corrected prefix.
JSON reports identify the method in `scoring_method` (`cross_tokenizer_prefix_v1` or
`shared_token_ids_v1`). Older reports without this field retain their recorded values.
An older cross-tokenizer score can be higher than a rerun. To update a CI baseline, rerun
the same model and tokenizer revisions with the same prompts and generation settings.
For both same-tokenizer and cross-tokenizer pairs,
target generation neutralizes only `repetition_penalty` with `repetition_penalty=1.0` (Refs #345) so that draft proposals
and target continuations are evaluated under consistent argmax rules; other generation processors
(`no_repeat_ngram_size`, `encoder_repetition_penalty`, `min_new_tokens`, `bad_words_ids`, `suppress_tokens`,
and `sequence_bias`) are left untouched. Cross-tokenizer support expands the choice of draft models,
but cross-tokenizer speculative decoding adds tokenization alignment overhead and does not guarantee
a speedup — use `soup draft measure` to verify real throughput on your specific pair.

**Measured reality check (be sceptical of speedup claims, including ours).** On
`SmolLM2-360M-Instruct` with a `SmolLM2-135M-Instruct` draft, the *stock* draft already scored
**69.3%** acceptance, distilling it changed nothing (69.7% after 2 epochs, 69.3% after 10), and
assisted decoding came out **0.55–0.64×** — a net slowdown. A small same-family draft is already
near its ceiling for agreeing with the target, and the draft's forward pass costs more than the
tokens it saves. Whether distillation pays off on a larger or genuinely diverged target/draft pair
is unproven on a 4 GB box. Run `soup draft measure` on *your* pair rather than assuming.

### Prefix Caching

For RAG and agent workloads with a shared system prompt, enable vLLM's automatic prefix cache:

```bash
soup serve --model ./output --backend vllm --prefix-cache
```

The first request with a given prefix warms the cache; subsequent requests skip the shared prefix compute entirely. Big latency win when 100+ requests share the same system prompt.

### Dynamic LoRA Hot-Swap

Switch the active adapter at runtime without restarting the server:

```bash
soup serve --model base-model --adapters chat=./chat-adapter --adapters code=./code-adapter
```

`--adapters` needs a full model as `--model`: a request that selects no adapter
runs that model with every adapter disabled. A LoRA adapter as `--model` together
with `--adapters` exits 2 at startup, before any model loads; pass its base as
`--model` and list the adapter in `--adapters` too, or merge it first with
`soup merge` (#2729).

```bash
# Activate an adapter
curl -X POST http://localhost:8000/v1/adapters/activate/chat
# → {"active": "chat", "status": "ok"}

# Return to base model
curl -X POST http://localhost:8000/v1/adapters/deactivate
# → {"active": null, "status": "ok"}

# List loaded adapters with active flag
curl http://localhost:8000/v1/adapters
# → {"adapters": [{"name": "chat", "active": true}, ...], "active": "chat"}
```

A server started with `--tool-auth-token` requires that token on all three adapter
routes, loopback included, and answers 401 without it. A non-loopback bind always has
one, since `soup serve` refuses to start there without it:

```bash
soup serve --model base-model --adapters chat=./chat-adapter --host 0.0.0.0 --tool-auth-token "$TOKEN"

curl -X POST -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/v1/adapters/activate/chat
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/v1/adapters
```

Names are validated against `^[a-zA-Z0-9][a-zA-Z0-9-]*$`; activate/deactivate calls are thread-safe behind a lock. Activate/deactivate also check the `Host` and `Origin` headers (see [Server-Side Tool Endpoints](#server-side-tool-endpoints)).

#### Loading an adapter into a running server

A continual-learning loop trains a fresh adapter while the server runs. `POST /v1/adapters/load` adds it to the running server without a restart, so it can then be activated or canaried. The route is off unless the server was started with `--adapter-dir`, the one directory adapters may be loaded from:

```bash
soup serve --model ./base --adapter-dir .soup-loops/adapters --tool-auth-token "$TOKEN"

curl -X POST http://localhost:8000/v1/adapters/load \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name": "v2", "path": ".soup-loops/adapters/loop-train-1a2b3c4d"}'
# → {"name": "v2", "status": "loaded"}
```

- **A token is required on every bind**, loopback included: a server started without `--tool-auth-token` answers 401 and names the flag. A server started without `--adapter-dir` answers 404, and only to a caller that sent the token.
- **The path must be inside `--adapter-dir`.** A relative path is resolved against the server's working directory; a `..` or a symlink that leaves the directory is refused with 403. At the 16-adapter cap the OLDEST loaded runtime adapter that is not in use is unloaded to make room (never the active one, nor what `loop.yaml` names as production, its rollback target or the canary); when every one is in use the load answers `409 runtime adapter limit reached (16)`. **Known limit:** after a server restart a promoted adapter is not loaded again by the server (`soup loop` does not replay `loop.yaml`), so the stable side is the base model until the loop deploys the next version or the adapter is loaded by hand with `POST /v1/adapters/load`. On Windows a UNC path (`\\host\share\x`) or a drive-relative one (`C:x`) is refused with 403 without being resolved. `--adapter-dir` itself may not be a filesystem root (`/`, a drive root, a share root): the server refuses to start (exit 2, naming the flag), as every path would be inside it. The directory must hold an `adapter_config.json` (400 otherwise). Adapters stored as pickle (`adapter_model.bin`) are refused: use safetensors.
- **Loading does not activate.** The adapter shows up in `GET /v1/adapters`; select it with `POST /v1/adapters/activate/v2` or the `adapter` field of a request.
- **Name rules:** the pattern above, at most 64 characters; a name that is already loaded (at startup or at runtime, or the `default` adapter of a `--model` that is itself an adapter) answers 409.
- **At most 16 adapters** are loaded this way at once per server process (adapters given with `--adapters` do not count). The 17th load unloads the oldest unused one first (see the cap rule under the path check above) and answers 409 when none can be unloaded: every loaded adapter is reserved by a queued/running request or is the active one, production, its rollback target or the canary, the unload fails, or `loop.yaml` cannot be read. A busy-cache refusal names queued/running reservations; retry after requests finish or keep fewer adapters loaded.
- A load that fails answers 400 `adapter could not be loaded` (the cause goes to the server log). The failed name is not published; at the cap, an unused victim may already have been evicted. Reserved adapters remain loaded.
- **Transformers backend only.** `--adapter-dir` with `--backend vllm`, `sglang` or `mii`, or together with `--mole`, is refused at startup (exit 2); on a server started with `--bank` the route answers 409.

Each request captures its adapter once, including an automatic canary or active-adapter
choice. Runtime adapters remain reserved through queuing and generation, so subsequent
activation or canary changes apply to later requests. The internal stable-base sentinel
reserves nothing; an omitted or empty public `adapter` field keeps normal routing.
Startup `--adapters` names are never runtime eviction candidates.

If the captured adapter is unavailable, the server refuses before generation: HTTP 409
before headers, or an SSE error after streaming headers, with
`Selected adapter is no longer available; retry with a loaded adapter`. OpenAI streams
close without `[DONE]`; Anthropic streams send an `error` event without `message_stop`.
No conversation record or canary outcome is written for this refusal. Retry with an
adapter listed by `GET /v1/adapters`. Other generation errors retain their existing
`Internal server error` message. A token-stream disconnect preserves its partial
conversation record only if generation started, and keeps the reservation until the
worker exits; cancelling before generation starts leaves no conversation record.
Activation is ordered with eviction: activation that completes first protects the name;
activation after its eviction receives the existing unknown-adapter 404.

### Multi-Tenant Vector Bank (`soup serve --bank`)

Serve many per-user personas from one model at KB-per-user instead of a full LoRA each.
A VeRA / VB-LoRA bank stores a shared random projection (reconstructed deterministically
from a seed — never stored on disk) plus a small per-user scaling vector. The active user
is chosen **per request** via the `X-User-Id` header:

```bash
# bank.json carries {name, base_model, projection_seed, vector_dim, entries: [{user_id, scaling}, ...]}
soup serve --model base-model --bank ./bank.json --bank-strength 1.0
```

```bash
# Apply alice's persona to this request
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "X-User-Id: alice" \
  -d '{"messages": [{"role": "user", "content": "hi"}]}'

# No / unknown X-User-Id → zero-delta no-op (plain base model, no cross-request leak)
curl -X POST http://localhost:8000/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "hi"}]}'
```

The per-token delta is `v_user ⊙ (x @ Pᵀ)`, added to the last decoder layer's residual by a
decode-time forward hook. `--bank-strength` scales the delta (magnitude capped at 100). The
`--bank` path must live under your cwd. The active user is resolved **per request** via a
`contextvars.ContextVar`, so concurrent requests on a threaded server never race on shared state
— each request (streaming and non-streaming) gets its own isolated active-user selection, and an
absent / unknown id self-clears to the clean baseline. (v0.71.12 / per-request v0.71.17)

### Serve a Trained MoLE (`soup serve --mole`)

Serve a Mixture-of-LoRA-Experts adapter trained with `task=moe_lora_routing`. The training run
writes a self-describing `mole_manifest.json` next to `mole_gate.pt`; `soup serve --mole <dir>`
loads the base model + the N frozen task LoRAs + the trained gate and blends them **per token**
at decode time (a custom blend loop — both non-streaming and SSE streaming):

```bash
# <dir> is the MoLE training output (contains mole_gate.pt + mole_manifest.json)
soup serve --model ./mole_out --mole ./mole_out --device cuda
```

The base model comes from `--base` if set, otherwise the base recorded in the manifest. `--mole`
requires `--backend transformers` and is mutually exclusive with `--bank` / `--steer` /
`--adapters` / `--speculative-decoding`. The manifest + gate are cwd-contained, symlink-rejected,
and size-capped, and the gate loads with `weights_only=True`. Because the blend recomputes the
sequence each step (no KV cache), this path is best for small / demo models. Concurrent requests
under `--mole` are decoded sequentially via an internal lock, as each decode step switches the
active adapter on the shared PEFT model. (v0.71.17)

### Structured Output (JSON Schema / Regex)

Constrain model output to a valid JSON schema or regex pattern:

```bash
# JSON schema (schema file must live under your cwd)
soup serve --model ./output --structured-output json --json-schema product.json

# Regex (length-capped at 2048 chars, null bytes rejected)
soup serve --model ./output --structured-output regex --regex-pattern '\d{3}-\d{4}'
```

The `validate_json_schema` helper caps serialised size at 64KB and requires a top-level `type` field so malformed schemas fail fast at server startup, not per-request.

Structured output, `--reasoning-parser`, `--trace-log` and `--record-thumbs` are applied on `--backend transformers` only. With `--backend vllm`, `sglang`, `mii` or `mlx` they are refused with exit 2, naming the flag, instead of serving unconstrained, unparsed, untraced responses (#1811).

### Continuous-Batching Dashboard + `/metrics`

Track live server health:

```bash
soup serve --model ./output --dashboard
```

```bash
curl http://localhost:8000/metrics
# → {
#   "requests_total": 1234,
#   "tokens_generated_total": 456789,
#   "active_requests": 3,
#   "latency_p50_ms": 185.2,
#   "latency_p95_ms": 720.0,
#   "latency_samples": 1000
# }
```

`/metrics` is served by the **transformers** and **vLLM** backends (on both,
whether or not `--dashboard` is passed — the flag only records intent). The
**SGLang** and **MII** backends do not expose it; passing `--dashboard` there
prints a warning at startup rather than silently collecting nothing.

Latency percentiles are computed from the last 1000 requests; counters include failure paths so the dashboard shows true reliability, not just success rate.

### OpenTelemetry Request Tracing

Emit per-request spans to your OTLP collector:

```bash
pip install opentelemetry-sdk opentelemetry-exporter-otlp

soup serve --model ./output \
  --trace \
  --trace-endpoint http://localhost:4317
```

The OTLP endpoint is SSRF-hardened: only http/https schemes, plain HTTP only for loopback (`localhost`/`127.0.0.1`/`::1`), and RFC1918 / link-local / shared `100.64.0.0/10` / site-local `fec0::/10` / `0.0.0.0` all rejected via `ipaddress.ip_address`; a host written only as numbers that is not a valid IPv4 address is rejected too. When the SDK is missing the flag is a no-op with a warning — the server starts fine without spans.

> **Note:** `max_tokens` is capped at 16,384 per request. `--max-tokens`, the default for a request that omits `max_tokens`, must be between 1 and 16384, the same range: `soup serve` refuses a value outside it at startup with exit 2, on every backend. Error details are never exposed in HTTP responses.


## Web UI

Launch a local web interface to manage experiments, start training, explore data, and chat with models — all from your browser.

```bash
pip install "soup-cli[ui]"
soup ui
# -> opens http://127.0.0.1:7860/?token=<token> in your browser
# -> prints the same URL and the token in the startup panel (also with --no-browser)
```

The URL `soup ui` opens and prints already carries the token, so the first tab
authenticates on its own. On a loopback bind the server swaps that token for an
HttpOnly session cookie and redirects, as described below, so the address bar
ends up clean and a reload or a new tab stays signed in. Your browser's history
still records the URL it was given.

> **v0.75.0 through v0.75.2: add the token to the URL yourself.** In these
> releases the tab `soup ui` opens carries no token, so it shows
> `Error loading dashboard: Unauthorized` and no page can load data (#1194).
> Open `http://127.0.0.1:<PORT>/?token=<TOKEN>` instead, with the port from
> the startup panel's `URL:` line and the value on its `Token:` line. The page
> keeps the token for that tab, so a reload works, and removes it from the
> address bar; your browser's history still records the URL. A new tab or
> another browser needs the URL again, and the token changes every time
> `soup ui` starts unless you pass `--auth-token`. Releases with the session
> cookie keep a new tab signed in as well; see "Session cookie on a loopback
> bind" below. Later versions open and print that URL themselves.

**Pages:**
- **Dashboard** — view all experiment runs, loss charts, system info, multi-run comparison
- **New Training** — create configs from templates or 188 ready-made recipes, validate, start training with live SSE log streaming and progress bar
- **Data Explorer** — browse and inspect datasets (JSONL, JSON, CSV, Parquet)
- **Model Chat** — chat with streaming responses, configurable temperature/top_p/max_tokens, system prompt, adapter selection, markdown rendering, chat export
- **Export & Deploy** — export fine-tuned models or LoRA adapters to GGUF and register them directly with local Ollama, with first-reply verification

**Live monitoring + enhanced UX:**
- **Training Live Monitor** — real-time SSE log streaming, live metrics, progress bar with ETA
- **Enhanced Metrics** — 2x2 chart grid (loss, LR, grad_norm, throughput) + GPU memory chart, eval results table
- **Multi-Run Compare** — overlay loss curves from up to 5 runs side-by-side
- **Chat Upgrade** — SSE streaming via proxy, typing indicator, cancel button, markdown renderer (bold, italic, code blocks), chat export as JSON
- **Config Builder** — recipe dropdown (188 recipes), config schema API for dynamic form generation
- **Export to Ollama** — UI deployment flow to convert models/adapters to GGUF, register them with Ollama, and test first reply

Gradient norm is nullable: backends or steps that do not report it store and
stream `null`, and the Web UI chart leaves a gap instead of drawing a false
zero. An actually logged `0.0` remains a measured value and appears in the
terminal panel.

**Export to Ollama in Web UI:**
The Web UI includes an Export & Deploy view to export fine-tuned models or LoRA adapters into GGUF format (`q4_k_m`, `q8_0`, `f16`), create a Modelfile, register the model with local Ollama, and verify registration with an optional first-reply test prompt. Model paths are constrained to the current working directory, and first-reply verification honors `OLLAMA_HOST` when configured (defaulting port to `11434` and mapping wildcard binds to `127.0.0.1`). Note that export runs `soup export` without `--no-install-deps`, so clicking **Export & Deploy to Ollama** may install missing packages or fetch `llama.cpp` tools automatically.

**Security:** The Web UI generates a random auth token at startup (printed to console). Every private endpoint — mutating (start/stop training, delete runs, inspect data, validate config) and reading (runs, metrics, system, recipes, SSE streams) — requires an `Authorization: Bearer <token>` header. `/` and `/api/health` stay open so the dashboard can load. CORS is restricted to the served origin. Data inspection is sandboxed to the working directory.

**The page never stores the token.** The page reads the token from `?token=…` — the URL `soup ui` opens and prints, and the `--public` phone URL — whenever a non-loopback bind leaves that parameter in the URL; on a loopback bind the cookie below has already consumed it. Otherwise it asks for the token the first time a request is refused, then holds it in page memory only: never `sessionStorage`, `localStorage`, a cookie or a `window` property. Without the session cookie below, a reload or a new tab therefore asks for it again; paste the token `soup ui` printed (the whole `Authorization: Bearer …` line works too). If you cancel the prompt, the page stays signed out until your next click, which asks again. That is deliberate: a token persisted where page script can read it would turn a future rendering mistake into a token disclosure. It does not protect against script already running in the page; the content policy below is the defence there.

**Session cookie on a loopback bind (#1191).** Opening `http://127.0.0.1:<PORT>/?token=<TOKEN>` checks the token, sets an `HttpOnly; SameSite=Strict; Path=/` cookie named `soup_ui_session_<PORT>` and redirects to the same URL without `token`. The cookie holds a random session id, never the token, so page script cannot read a credential, and a reload or a new tab in that browser stays signed in. The cookie belongs to the hostname you opened: signing in at `127.0.0.1` does not sign in `localhost`, so keep using the same one. It has no expiry, so it ends when the browser session does, and the server keeps the ids only in memory, so every `soup ui` restart ends every session; open the `?token=` URL again to sign back in. A request authenticated by the cookie that is not a `GET` or `HEAD` must carry an `Origin` naming this exact server (scheme, host and port) or it is refused with 403: every port of `127.0.0.1` counts as one site, so `SameSite=Strict` alone would let a page served by another local app on a different port use the cookie. The `Authorization: Bearer` header works exactly as before and needs no `Origin`, so scripts and API clients are unchanged. A wrong token sets nothing and loads the page as before. A browser that blocks cookies for `127.0.0.1` gets the token prompt after the redirect, because the token has already left the URL; paste the token there. With `--public` (or any non-loopback `--host`) no cookie is set or accepted: the phone page keeps the token in page memory, and a reload asks for it again or you re-scan the QR code. **What this does not cover:** cookies are not isolated by port, so any other server on `127.0.0.1` that your browser sends a same-site request to also receives the session cookie. Such a server can replay it outside a browser with any `Origin`, since the `Origin` check only stops browsers, and act as you in the UI, including starting training, until `soup ui` restarts.

YAML-entry request bodies are capped at 1 MiB on `/api/config/validate`,
`/api/train/start`, and `/api/config/from-form`. Larger bodies return HTTP 413
before JSON/YAML validation. The server checks both `Content-Length` and the
bytes actually received, so chunked requests and understated headers cannot
bypass the limit.

**Content policy.** Every Web UI response carries a `Content-Security-Policy` that allows scripts only from the UI's own origin and the pinned Chart.js file (no inline script, no `eval`), plus `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` and `X-Frame-Options: DENY`. Chart.js is loaded with a Subresource Integrity hash, so the browser refuses it if the CDN serves different bytes. The UI's markup carries no inline event handlers, and every server- or dataset-derived value is escaped before it is rendered. The loopback-only `/docs`, `/docs/oauth2-redirect` and `/redoc` pages are the one exception to the policy header, because FastAPI's interactive docs start from an inline script.

**Interactive API docs are loopback-only.** `/openapi.json`, `/docs`, `/docs/oauth2-redirect` and `/redoc` serve on a loopback bind and are **absent** (404) on any other, including `soup ui --public`. This is deliberate rather than incidental: the schema exposes no run data, configuration or logs, but it does describe every route, parameter and request/response shape, and on a LAN bind that is free reconnaissance. Gating them behind the token instead was rejected — `/docs` is a browser navigation and Swagger cannot attach a Bearer header to it, so gating would break the page for a developer while leaving `/openapi.json` readable by any HTTP client. If you need the schema while bound publicly, read it from a loopback instance of the same version.

**Host names on a loopback bind (#1829).** Use the bound host or `localhost`,
`127.0.0.1` or `[::1]`, with the bound port. An omitted port means HTTP port 80;
on any other port it must be included. Any other name or port gets
`403 {"detail": "Host not allowed"}` before authentication, body reads or routes.
This includes a proxy that rewrites `Host`, an SSH tunnel whose local port differs
from the server's, or a custom DNS name. Missing, malformed or duplicate `Host`
headers are also refused. These refusals carry the same security headers as other
UI responses, including on the interactive docs paths. `--public` and other
non-loopback binds keep the Bearer gate and do not apply this Host allow-list.

```bash
# Custom port, don't auto-open browser
soup ui --port 8080 --no-browser
```


## Inference Server Trace Log

`soup serve --trace-log <path>` writes a passive append-only JSONL log per chat completion:

```bash
soup serve --model ./out --trace-log ./serve-trace.jsonl --trace-log-cap-mb 100
```

Each line is one conversation record in the version 1 format of [Loop data formats](loop-formats.md#conversation) (`soup_cli/schemas/loop/conversation.schema.json`): `schema_version`, `id` (the [response id](#response-ids-and-feedback) of that answer), `conversation_id`, `ts` (ISO 8601, UTC), `model`, `version`, `adapter`, `canary_bucket`, `messages`, `response`, `finish_reason`, `latency_ms`, `tokens` and `source` (`soup-serve`).

- `messages` is the whole conversation the model saw, without the answer; `response` is the answer. `prompt` (the last user message) is kept at the top level so readers of the earlier line keep working.
- `conversation_id` is the request body's `conversation_id`, else the `X-Conversation-Id` header, else `null` (also `null` when the header is empty or longer than 512 characters).
- `adapter` is the adapter that generated the answer (`null` for the base model); `canary_bucket` is `stable` or `canary` when the canary router routed the request, else `null`. `version` is always `null`: `soup serve` does not know loop versions.
- `tokens` is `{"prompt": ..., "completion": ...}`; a count the engine did not report is `null`, never `0`.
- A request whose messages use a role outside `system`, `developer`, `user`, `assistant` and `tool` is answered but not logged (the reason goes to the server log), so every written line is valid against the schema.
- Lines written before this format have no `schema_version`, a bare integer `tokens` and no `id`. `soup data from-traces --format soup-serve` and `soup loop` read both; a line with a `schema_version` other than 1 is skipped.

Path-containment validated, hard rotation cap (default 100 MB, one backup retained as `serve.jsonl.1`; `soup loop` reads the rotated files too, oldest first), symlink-reject on the backup path (TOCTOU defence), and `hf_*` / `sk-*` / `Bearer …` token shapes redacted to `<redacted>` in `messages`, `response` and `prompt` before write. Failures (disk full, serialisation errors) never crash the request handler. A streamed answer is logged once it is generated, before its first chunk is sent.


## Response IDs and Feedback

With the default Transformers backend every answer to `/v1/chat/completions` and `/v1/messages` gets a fresh UUID4 in canonical lowercase form. It comes back as the body field `response_id` and as the response header `X-Response-Id`; the `id` field (`chatcmpl-…`) is unchanged, so OpenAI clients see nothing new.

- A streamed `/v1/chat/completions` answer carries the header and a `response_id` field in every `data:` chunk.
- `/v1/messages` carries the header and a `response_id` field in the reply (a stream: in `message.response_id` of the `message_start` event). It reads the `X-Conversation-Id` header as `/v1/chat/completions` does but has no `conversation_id` body field, so a request without the header has `conversation_id: null` in its trace record.
- A page served from `localhost` can read the header: `X-Response-Id` is in the CORS exposed headers.
- A failed generation (500) returns no id and writes no record.
- The id is what `--trace-log` writes as `id`, so a feedback record points at the answer through `response_id`. The ids exist whether or not `--trace-log` is set.

`soup serve --feedback-log <path>` turns on `POST /v1/feedback`, which appends one line per call to a JSONL file in the feedback format of [Loop data formats](loop-formats.md#feedback) (`feedback.schema.json`). The path must stay under the current directory; the file is append-only and is never rotated, so it has a size cap instead: once it is 256 MiB or more, `POST /v1/feedback` answers `507` naming the file and appends nothing (the cap is a constant, not a flag). The file is created readable by its owner alone (`0600`) on POSIX; on Windows the folder's permissions apply and the mode is not set.

```bash
soup serve --model ./out --trace-log .soup-loops/traces/serve.jsonl \
  --feedback-log .soup-loops/feedback.jsonl

curl http://localhost:8000/v1/feedback -H "Content-Type: application/json" -d '{
  "response_id": "0de3d93e-f426-4096-8ba2-14f7fb992421",
  "kind": "thumb",
  "value": 1
}'
# {"status": "ok", "id": "7df14f7b-8af9-497d-bd8b-2b1e3d397ac9"}
```

| `kind` | Also required | Meaning |
|---|---|---|
| `thumb` | `value`: `1`, `-1` or `null` | Thumbs up, down, or cleared |
| `rating` | `value`: an integer 1-5 or `null` | A rating, or cleared |
| `edit` | `edited_text`: a non-empty string or `null` | The answer as the person corrected it; `null` withdraws an earlier edit |
| `comment` | `comment`: a non-empty string, at most 10000 characters | Free text |

`edited_text` (at most 20000 characters), `comment` (non-empty, at most 10000 characters, or `null`) and `user_ref` (1-256 characters or `null`, an opaque reference the application chose) are optional next to any kind. A key that does not belong to the kind, such as `value` on an `edit`, is ignored. The server adds `schema_version`, `id` (also returned), `ts` and `source` (`soup-serve`); secrets in `edited_text`, `comment` and `user_ref` are redacted like the trace log's (Hugging Face, OpenAI-style, GitHub, AWS access key, Slack and Bearer tokens, JWTs, PEM private keys, and `api_key=...` / `secret=...` / `password: ...` / `token=...` assignments). [Loop data formats](loop-formats.md#feedback) says which line counts when a person changes their mind.

- **Refused:** a body that breaks the schema gets `400 {"detail": "Invalid request: <field>"}` (`body`, `response_id`, `kind`, `value`, `edited_text`, `comment` or `user_ref`) and writes nothing. A body over 64 KiB gets `413`. A `response_id` this server process did not issue gets `404 unknown response_id`: the server remembers the last 100000 ids it handed out, in memory, so after a restart feedback for an answer given before it is refused. A request that carries an `Origin` header is refused with `403` unless that origin is the server's own (a page served by this server); a request without one (curl, an SDK, a desktop app) is allowed. A line that cannot be written (disk full, file removed) gets `500`, never `ok`.
- **Not enabled:** without `--feedback-log` the route answers `404 feedback recording not enabled; start soup serve with --feedback-log`.
- **Access:** the `Host`/`Origin` check of `POST /v1/thumbs`, plus the own-origin rule above, then `Authorization: Bearer <token>` when `--tool-auth-token` is set (and always on a non-loopback bind, which needs the token).
- **Feedback text is training data.** `soup loop` trains on what `POST /v1/feedback` records: an `edit` becomes the answer the model is trained to give (sft) or the preferred answer (dpo), and it is also what the loop-v2 gate checks the candidate against. Whoever can post to this route steers the next model. On a loopback server started without `--tool-auth-token` that is every user and process on the machine (the Host and Origin checks keep out web pages, not local programs), so on a shared machine start `soup serve` with `--tool-auth-token` and give the token only to the application that collects feedback. The loop checks the size and shape of each record, drops secrets, and counts at most 3 rated answers per conversation on a side of a canary; it does not judge whether an edit is right or well meant, so review the feedback log before you rely on it, and keep `soup loop rollback` in reach.
- **Ids:** the id is checked against the ids this process issued, not against the trace log (which is not read per request), so it works with or without `--trace-log`. The loop's own internal check (`X-Soup-Internal`) issues no id.
- `POST /v1/thumbs` and `--record-thumbs` are unchanged.

`--trace-log`, `--record-thumbs` and `--feedback-log` belong to the Transformers backend. With `--backend vllm`, `sglang`, `mii` or `mlx` they are refused at startup (exit 2, naming the flag) instead of being ignored.


## Internal Calls (`X-Soup-Internal`)

`soup loop` sometimes asks the model it serves a question of its own: before it trains, the pre-wired train stage has the served model write [paraphrases](loop-formats.md#paraphrase) of the prompts people corrected. Such a call must not look like a user's: logged as a conversation it would come back as training data in the next run, and counted against a canary it would skew the quality verdict. So `POST /v1/chat/completions` honours one extra request header:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $SOUP_TOOL_AUTH_TOKEN" \
  -H "X-Soup-Internal: loop-check" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "..."}]}'
```

With `X-Soup-Internal: loop-check` and a valid tool token the request is answered as usual, except that it:

- writes **no conversation record** (nothing in `--trace-log`, a streamed answer included);
- writes **no thumbs** (it never could: thumbs arrive through `POST /v1/thumbs`);
- is **never routed to a canary bucket**: `conversation_id` and `X-Conversation-Id` are ignored for routing, and the answer comes from the same side unkeyed traffic gets (the active adapter, else the base model);
- is **not counted** in the canary statistics, whether it succeeds or fails;
- is **echoed**: the response carries `X-Soup-Internal: loop-check` too. That is how the loop tells a server that honours the header from an older `soup serve` that ignores it and would have recorded the call: without the echo the loop stops asking and says so in the iteration's notes (restart `soup serve` from the same version).

The header is honoured only together with the token, on every bind, loopback included:

| Request | Answer |
|---|---|
| header, valid `Authorization: Bearer <token>` | `200`, not recorded, header echoed |
| header, no or wrong token | `401` `Invalid or missing bearer token: X-Soup-Internal is honoured only with a valid tool token...` |
| header, server started without `--tool-auth-token` | `401` `Authentication required: X-Soup-Internal is honoured only with a valid tool token. Start soup serve with --tool-auth-token ...` |
| header with a value other than `loop-check`, valid token | `400` `Unknown X-Soup-Internal value: the only one is 'loop-check'.` |
| no header | unchanged: recorded and routed as before |

Nothing is generated for a refused request. `/v1/messages` and the other routes ignore the header. The loop sends it with `SOUP_TOOL_AUTH_TOKEN` (set by `soup loop watch --tool-auth-token`) to `SOUP_LOOP_SERVE_ENDPOINT`; see [Adapters, Registry & Governance](adapters-and-governance.md#data-flywheel-soup-loop) for the paraphrase step and `soup loop init --paraphraser-endpoint`.


## Soup Quantize — Ergonomic Export Alias

```bash
soup quantize ./out --to gguf --bits 4
soup quantize ./out --to onnx -o ./out-onnx
```

Prints the equivalent `soup export …` invocation (escaped via `shlex.quote`) for copy-paste. Intentionally does NOT in-process call `soup export` — Typer commands aren't safe to re-enter.

Under `--to gguf`, `--bits` maps widths to `soup export --quant` defaults (`4` → `q4_k_m`, `5` → `q5_k_m`, `8` → `q8_0`, `16` → `f16`) and exits `2` for other widths; pass `q4_0` or `f32` directly to `soup export --quant` when needed. For `--to onnx` and `--to tensorrt`, `--bits` retains the `[1, 16]` check.


## Llama.cpp Proxy

```bash
soup llama --help                  # list supported subcommands
soup llama cli -m model.gguf -p "Hello"
soup llama gguf-split --merge a.gguf b.gguf out.gguf
soup llama server -m model.gguf
soup llama quantize model.gguf model-q4_k_m.gguf q4_K_M
```

### `soup llama quantize`

Forwards every trailing argument to the `llama-quantize` binary on `PATH` (same
closed allowlist / filtered-env rules as the other `soup llama` subcommands). Use
it when you already have a GGUF and want llama.cpp's quantizer directly, rather
than going through `soup export --format gguf` / `soup quantize`.

Closed allowlist: `cli` / `mtmd-cli` / `gguf-split` / `server` / `quantize`. Forwards to the `llama-*` binary found in an absolute `PATH` directory (empty and relative entries and the current directory are not searched) with a **filtered child env** — `HF_TOKEN` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` and other secrets are dropped before exec; only `PATH` / `PATHEXT` / `SYSTEMROOT` / `NoDefaultCurrentDirectoryInExePath` (on Windows set to 1 for the child, whatever the parent has), `HOME` / `USER` / `USERPROFILE` / `TMP` / `TEMP`, locale (`LANG` / `LC_ALL` / `LC_CTYPE`), `TERM` / `COLORTERM` and the llama.cpp-recognised `LLAMA_CPP_HOME` / `GGML_CUDA` / `GGML_METAL` / `OMP_NUM_THREADS` are forwarded. Names are matched without regard to case on Windows.


## Tail-Latency Stats + Tool-Call Timer

```python
from soup_cli.utils.tail_latency import summarise_latency
from soup_cli.utils.tool_outputs import ToolOutputsBuffer, ToolCallTimer

stats = summarise_latency([12.3, 14.1, 9.7, 18.8, 11.2])
# TailLatencySummary(count=5, mean=..., p50=..., p95=..., p99=..., ema=...)

buffer = ToolOutputsBuffer()
with ToolCallTimer(buffer, name="fetch_url") as timer:
    timer.set_output("...")
```

Pure-Python EMA + linear-interp percentiles (DoS cap: `MAX_SAMPLES=1_000_000`). `ToolOutputsBuffer` is a thread-safe `collections.deque(maxlen=1000)` ring with truncated previews; `ToolCallTimer` records duration / output / error per invocation for tool-calling SFT runs.


## Deploy Autopilot

Pick the optimal PEFT + quantisation + speculative-decoding combo for your hardware target in one command:

```bash
soup deploy autopilot --target rtx-4090-24gb --base meta-llama/Llama-3.2-1B
# Writes:
#   deploy_autopilot.yaml  — ready-to-train soup.yaml recipe
#   deploy_autopilot.sh    — planned deploy shell script
```

Profiles ship out of the box for Apple Silicon (`mac-m3`, `mac-m4-pro`), consumer NVIDIA (`rtx-3060-12gb`, `rtx-4090-24gb`), mobile (`iphone-16`, `pixel-9`), local runtimes (`ollama-local`, `lm-studio`), and cloud (`runpod-a100`, `hf-jobs-h100`). `--list` shows the full table. Every profile is a frozen dataclass with closed allowlists on runtime / quant / PEFT — bad config values fail at import time. The generated bash uses `shlex.quote` on the model path and writes are protected by cwd containment + `os.lstat + S_ISLNK` TOCTOU rejection.


## Agent Forge

Turn an OpenAPI 3.x, MCP server manifest, or GraphQL introspection JSON straight into a tool-calling SFT dataset — no manual labelling, no scaffolding:

```bash
# 1. Parse spec + synthesise a tool-calling dataset
soup agent synth --spec api.yaml --output ds.jsonl --examples-per-endpoint 4

# 2. Plan the training run (prints the soup train invocation)
soup agent train --spec api.yaml --base meta-llama/Llama-3.2-1B

# 3. Score model predictions against the spec catalog
soup agent eval --spec api.yaml --predictions preds.jsonl
```

Each row of the synthesised dataset is `{messages: [user, assistant_with_tool_call], tool: <name>, source_endpoint: <path>}`. `$ref` strings in OpenAPI are left opaque (no external resolution — defends against file-read SSRF), `yaml.safe_load` only, 5 MiB spec cap, 10 000-endpoint cap, atomic JSONL write via staged-tempfile + `os.replace`. `eval` enforces a 1 000 000-line cap on predictions and rejects symlinks at every read/write boundary.


## HF Space SDK Auto-Pick

When you deploy a custom Space template directory, Soup now picks `space_sdk="streamlit"` / `"gradio"` from the rendered `requirements.txt`:

```bash
soup deploy hf-space --space my-org/my-app --model my-org/my-model --template-dir ./my-template
```

If `requirements.txt` lists `streamlit`, the Space is created with the Streamlit SDK. Otherwise (no requirements, gradio listed, etc.), Soup falls back to the Gradio default. The HF Hub allows `docker` and `static` SDKs too, but those cannot be inferred from `requirements.txt` alone — use the built-in templates or supply a custom one with an explicit `--sdk` override.

Hugging Face no longer creates new Spaces that use the Streamlit SDK. In v0.78.0, Soup prints a deprecation warning for the built-in `streamlit-chat` template and for custom template directories detected as Streamlit; Gradio templates have no warning. Existing Streamlit Spaces remain deployable. For a new deployment, use `--template gradio-chat` or a custom Gradio template. If the Hub response names the `sdk` field and an SDK value, Soup explains the Streamlit refusal, suggests the Gradio alternative, and includes the Hub response; unrelated Hub errors retain their original message.


## Anthropic Messages API Converter

Pure-Python converters between OpenAI chat-completions and Anthropic Messages payload shapes:

```python
from soup_cli.utils.anthropic_messages import to_anthropic, from_anthropic

anthropic_payload = to_anthropic({
    "model": "claude-haiku-5-5",
    "messages": [
        {"role": "system", "content": "you are helpful"},
        {"role": "user", "content": "hi"},
    ],
    "max_tokens": 256,
})
```

Multiple `system` messages join with `\n\n`. `tool` role with structured (list) content is concatenated into a single `tool_result` text block, never silently dropped. `max_tokens` capped at 16384, `temperature` bounded `[0.0, 2.0]`, `top_p` bounded `[0.0, 1.0]`. `soup serve` exposes this converter as a live `POST /v1/messages` endpoint on both the transformers and vLLM backends; with `"stream": true` it answers in the Anthropic event shape.


## Server-Side Tools

```python
from soup_cli.utils.server_tools import (
    SUPPORTED_TOOLS, WebSearchConfig, is_domain_allowed, validate_web_search_config,
)

# SUPPORTED_TOOLS == frozenset({"python", "bash", "web_search"})
config = WebSearchConfig(
    domain_allowlist=("example.com", ".docs.example.com"),
    rate_limit_per_minute=30,
)
validate_web_search_config(config)
is_domain_allowed("a.docs.example.com:443", config.domain_allowlist)  # True
is_domain_allowed("[::1]", config.domain_allowlist)                   # False
```

`python` and `bash` reuse the v0.25.0 RLVR sandbox; `web_search` is gated by an explicit domain allowlist (default empty = deny all). `is_domain_allowed` strips `:port` suffixes before matching and rejects IPv6 literals so `Host: api.example.com:443` matches `api.example.com`. Live HTTP tool endpoints in v0.45.1.


## Anthropic Messages Endpoint

`soup serve --backend transformers` and `soup serve --backend vllm` expose
a POST `/v1/messages` route that accepts Anthropic Messages-shaped payloads
(the **SGLang** backend does not — it serves `/v1/chat/completions`, `/v1/models`
and `/health` only):

```bash
curl http://localhost:8000/v1/messages -H "Content-Type: application/json" -d '{
  "model": "my-model",
  "messages": [{"role": "user", "content": "hello"}],
  "max_tokens": 64
}'
```

Non-streaming requests return Anthropic-shaped envelopes. Streaming (`stream: true`)
returns Anthropic event-shape SSE. On the Transformers backend the events follow the
Anthropic SDK order and the text is sent as the model generates it: `message_start`,
`content_block_start`, one `content_block_delta` per piece of text, `content_block_stop`,
`message_delta` (carrying `stop_reason`, `stop_sequence` and the `output_tokens` count) and
`message_stop`. A failure after the stream has started ends it with an `error` event. The
requests that are generated in full first are the ones listed under
[Inference Server](#inference-server). The vLLM backend generates in full and sends
`message_start`, a `content_block_delta` per word, `message_delta` and `message_stop`.
`stop_sequences` is read on the Transformers backend only (see Stop strings under
[Inference Server](#inference-server)); a bad `stop_sequences` is a 400 that names the
field. Other validation errors return a generic
`"Invalid request"` 400 body with details logged server-side at DEBUG. CORS restricted
to loopback-only (`localhost` / `127.0.0.1`) on both backends, and on both a request whose
`Origin` names another site is refused with 403 (see
[Server-Side Tool Endpoints](#server-side-tool-endpoints)).


## N-gram Speculative Decoding

When a server is configured with an `NgramSpecConfig`, every chat completion forwards
`prompt_lookup_num_tokens=N` into `model.generate(...)` (HF Transformers ≥ 4.38
prompt-lookup decoding — no draft model required). Mutually exclusive with a real
`assistant_model`; if both are set, the real draft model wins.


## Server-Side Tool Endpoints

v0.53.7 ships live server-side tool calling on `soup serve`.
Three POST routes are now available on `soup serve`:

- **`POST /v1/tools/python`** — runs caller-supplied Python code in an isolated
  sub-process. Bounded by 512 MB memory, 5-second wall-clock timeout, and a
  cap of four concurrent runs (shared with the code-execution rewards). Like `/v1/tools/bash`, it runs the code only under
  OS-level isolation: on Linux with Python 3.12+ when `os.unshare` creates new user,
  network and PID namespaces for the run, and on macOS when `/usr/bin/sandbox-exec` exists.
  Anywhere else it answers HTTP 501 without running the code, including on Windows, on
  Linux with Python 3.11, and on a Linux host or container that refuses those namespaces.
  This is not a filesystem sandbox: the code runs as the server's user, with the network
  cut and a scrubbed environment, and can read and write every file that user can (SSH
  keys, Hugging Face tokens, configs) and, on Linux, send signals to that user's processes.
  On macOS the profile allows reading every file, writing in the temporary directories and
  sending signals only to the run itself. Run
  `soup serve` in a container, a VM or under a dedicated unprivileged account for any
  caller you do not fully trust.
  Returns the real stdout, stderr, exit code, and timeout state. A timeout returns
  `timed_out: true` and `exit_code: 124`; an output overflow returns
  `timed_out: false` and `exit_code: 1`. Other process failures retain their exit
  code and report `timed_out: false`. The combined stdout/stderr cap is 10 KB. When a
  run times out, overflows or ends, every process it started that is still in its process
  group (Linux, macOS) or its job (Windows) is ended with it; a Windows host that does not
  allow job objects ends the direct child only.
  The code is compiled under the file name `<code>`, so a traceback gives the caller's
  own line numbers (`File "<code>", line 2` for an error on the second line). Tool
  authentication failures return HTTP 401 with `WWW-Authenticate: Bearer`.
- **`POST /v1/tools/web_search`** — searches the web and returns domain-filtered results
  as `[{url, title, snippet}]` with snippets sanitized (null bytes stripped).
  Deny-by-default via `WebSearchConfig.domain_allowlist`.

- **`POST /v1/tools/bash`** — runs a bash command with strict OS-level network
  isolation (`unshare` on supported Linux runtimes, `sandbox-exec` on macOS).
  Enforces the `--tool-auth-token` Bearer token on every bind,
  a 5-second wall-clock timeout, a minimal secret-scrubbed environment, and a combined
  10KB stdout/stderr streaming kill limit. Returns the real stdout, stderr, exit code,
  and timeout state. This is not a filesystem sandbox: as with `/v1/tools/python`, the
  command runs as the server's user and can read and write every file that user can and,
  on Linux, send signals to that user's processes (on macOS the same profile limits writes
  to the temporary directories and signals to the run itself); only the network is cut.
  The endpoint fails closed with
  HTTP 501 when strict OS isolation is unavailable (including on Windows or restricted
  Linux containers).

When the sandbox cannot start, `/v1/tools/python` answers 501 with
`python sandbox requires OS-level isolation` and `/v1/tools/bash` with
`bash sandbox requires OS-level isolation`, whatever the cause; the cause is logged on the
server at DEBUG level.

**`/v1/tools/python` and `/v1/tools/bash` need `--tool-auth-token` on every bind.** A
server started without it answers both routes with 401 on loopback too, as it already did
on any other bind, and the reply names the fix. The token is checked before the OS-level
isolation requirement above, so without it the reply is 401 even on a host where the route
would answer 501; with it, the isolation rule decides. Start the server with a token, from
the option or from `SOUP_TOOL_AUTH_TOKEN` (which keeps it off the command line and out of
the shell history), and send it as a Bearer header:

```bash
export SOUP_TOOL_AUTH_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
soup serve --model ./output

curl -X POST http://127.0.0.1:8000/v1/tools/python \
  -H "Authorization: Bearer $SOUP_TOOL_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"code": "print(1)"}'
```

The token is the only thing between a caller and code execution as the server's user. Use
a long random one, such as the one generated above
(`python -c "import secrets; print(secrets.token_urlsafe(32))"`), and keep the server on
loopback or behind a proxy that terminates TLS: the Bearer header is sent in clear text
over plain HTTP.

The token must be 16 to 128 characters from `A-Z`, `a-z`, `0-9`, `_` and `-`, the rule
`soup ui` and `soup mcp serve` apply to theirs. `soup serve` checks the value from the
option or from `SOUP_TOOL_AUTH_TOKEN` first, on every bind, and exits with status 2 before
loading the model when it does not match; the message names the rule, never the value. An
empty value counts as no token.

`/v1/tools/web_search`, `/v1/thumbs`, `/v1/feedback` and the adapter routes keep their
rule: on a loopback bind they take a token only when the server has one.

Tool routes, `/v1/thumbs`, `/v1/feedback` and adapter activate/deactivate accept requests
only when the `Host` header names the bound address (any loopback name for a loopback
bind) and any `Origin` header names the same; otherwise they answer 421 or 403. That check
runs first. The tool routes, `/v1/thumbs`, `/v1/feedback` and all three adapter routes
(`GET /v1/adapters`, activate, deactivate) then also require
`Authorization: Bearer <token>` whenever `--tool-auth-token` is set, on loopback too, and
answer 401 without it.

The generation routes (`/v1/chat/completions`, `/v1/messages`) and the adapter listing
(`GET /v1/adapters`) carry the narrower half of that check: a request whose `Origin` names
another site is refused with 403, so a page the operator merely visits cannot drive
generation on their server or enumerate the loaded adapters — CORS alone would only stop
that page *reading* the reply, not sending the request. Requests that carry no `Origin` at
all — curl, the OpenAI/Anthropic SDKs, a reverse proxy — are unaffected, and `Host` is not
checked on these routes, so a proxy can still front them under its own hostname. The
`--backend vllm`, `sglang` and `mii` servers apply the same `Origin` check to their
generation routes (`/v1/chat/completions`, and `/v1/messages` on vLLM).

**What `--tool-auth-token` does not cover.** `soup serve` refuses a non-loopback `--host`
without `--tool-auth-token`, but the token is checked on the tool routes, `/v1/thumbs`,
`/v1/feedback` and the adapter routes only. `/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/health` and
`/metrics` take no token on any bind, so they answer every client that can reach the port;
put a proxy that authenticates in front of the server if that is not intended. With
`--backend vllm`, `sglang` or `mii` there are no tool or adapter routes, so no route checks
the token. On a wildcard bind (`0.0.0.0`, `::`) there is no single name to compare `Host`
against, so the routes that otherwise compare it check only that an `Origin` header, when
sent, names the same host as `Host`. Every route speaks plain HTTP: `soup serve` has no
TLS, so terminate TLS in a proxy in front of a server other machines reach. `soup serve`
prints these notes at startup whenever it binds beyond loopback.
