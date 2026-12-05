# Data Engineering

[← Back to the Soup README](../README.md)

> Data formats, the Axolotl/LF-parity pipeline, data tools, synthetic generation/forge, quality scorecards, trace tooling, remote datasets, mixing, recipe DAGs, and the v0.69 data-engineering surfaces.

**Contents:**

- [Data Engineering Pro](#data-engineering-pro)
- [Production Trace Ecosystem (`soup ingest`)](#production-trace-ecosystem-soup-ingest)
- [Prompt Mining (`soup prune-prompt`)](#prompt-mining-soup-prune-prompt)
- [Active-Learning Sampler (`soup data active-sample`)](#active-learning-sampler-soup-data-active-sample)
- [Synthetic Data Generation](#synthetic-data-generation)
- [Data Augmentation](#data-augmentation)
- [Trace-to-Preference](#trace-to-preference)
- [Config Migration](#config-migration)
- [Data Formats](#data-formats)
- [Data Pipeline Pro](#data-pipeline-pro)
- [Data Tools](#data-tools)
- [Demo Datasets (`soup data demo`)](#demo-datasets-soup-data-demo)
- [Trace-to-Preference: LLM-Judge Filter](#trace-to-preference-llm-judge-filter)
- [Synthetic Data Forge](#synthetic-data-forge)
- [Data Quality Scorecard](#data-quality-scorecard)
- [Remote Datasets (S3 / GCS / Azure / OCI)](#remote-datasets-s3--gcs--azure--oci)
- [Semantic dedup (`soup data dedup --semantic`)](#semantic-dedup-soup-data-dedup---semantic)
- [Dataset Sanitization & Repair (`soup data clean`)](#dataset-sanitization--repair-soup-data-clean)
- [Topic map (`soup data topics`)](#topic-map-soup-data-topics)
- [Canaries (`soup data canary insert|check`)](#canaries-soup-data-canary-insertcheck)
- [Data Recipe DAG](#data-recipe-dag)
- [Data Mixing Optimizer (BETA)](#data-mixing-optimizer-beta)
- [AOT Tokenization with `soup data preprocess`](#aot-tokenization-with-soup-data-preprocess)
- [Data Recipe DAG Runner (`soup data recipe --execute`)](#data-recipe-dag-runner-soup-data-recipe---execute)
- [Train/evaluation leakage check](#trainevaluation-leakage-check)

---

## Semantic dedup (`soup data dedup --semantic`)

`soup data dedup` removes near-duplicates with MinHash by default — fast, no
torch, but **lexical**: it compares shared token shingles, so two rows that say
the same thing in different words look unrelated to it.

`--semantic` compares embedding cosine instead:

```bash
soup data dedup train.jsonl --semantic -o clean.jsonl
soup data dedup train.jsonl --semantic --threshold 0.85 --field text -o clean.jsonl
soup data dedup train.jsonl --semantic --embed-model sentence-transformers/all-mpnet-base-v2
```

Requires the `[train]` extra (it reuses `transformers`; there is no new
dependency) and downloads a small embedding model on first use. Plain MinHash
`dedup` stays on the light core.

**What it buys you.** Measured against MinHash on the same rows
(all-MiniLM-L6-v2):

| pair | cosine | MinHash | `--semantic` |
|---|---|---|---|
| exact duplicate | 1.000 | caught | caught |
| "sorts **a list** of integers" / "sorts **an array** of integers" | 0.908 | **missed** | caught |
| "which sorts a list of **ints**" (reworded) | 0.880 | **missed** | caught |
| "Add two numbers" / "Multiply two numbers" | 0.759 | kept | kept (correct) |

So `--semantic` catches **rewordings** MinHash's shingling scores as distinct.

### It is not a paraphrase detector — and why the default is 0.8

Heavier paraphrases are **not** reliably separable. Measured, paraphrase cosines
(0.49–0.76) *overlap* with genuinely-distinct rows (0.54–0.76):

- "reverse a string" / "invert the order of characters" — a **true paraphrase** — scores **0.491**
- "Add two numbers" / "Multiply two numbers" — **two rows you must keep** — scores **0.759**

A real paraphrase can score *lower* than two rows that must both survive, so **no
threshold cleanly separates them**. Lowering `--threshold` to chase paraphrase
recall deletes real training rows — silent data loss, which is worse than keeping
a duplicate. The 0.8 default is deliberately conservative. Raise or lower it only
against your own data, and check what got dropped.

`--threshold` means Jaccard for MinHash and cosine for `--semantic`. They are
different scales; a value tuned for one is not meaningful for the other.

With either backend, `--threshold` takes a value from 0.0 to 1.0: `nan`, `inf`
or a value outside that range is a usage error (exit 2) before the file is read.
MinHash also cannot use a threshold near 1.0, because the installed `datasketch`
cannot split its 128 permutations into two or more bands there (from 0.985 with
datasketch 2.0). Such a value exits 1 before any row is hashed or output
written, and the message names the highest value MinHash accepts, in steps of
0.01. To remove exact duplicates only, use `--semantic --threshold 1.0`.

Semantic dedup compares with an absolute `1e-6` tolerance for float32 rounding.
At a positive `--threshold`, a row must have strictly positive cosine and meet
`cosine >= threshold - 1e-6`; the tolerance never makes an exact zero match.
At `--threshold 0.0`, the comparison remains inclusive (`cosine >= 0.0`). This
lets identical nonzero embeddings match at `--threshold 1.0`; audit pairs keep
the raw measured cosine, rather than rounding it to 1.0. True zero vectors have
a dot product of zero and stay distinct at every positive threshold. Empty text
that produces a nonzero embedding follows the same comparison as any other text.

With either backend, a nonempty `--field` must occur in at least one loaded
row. A field absent from every row is refused before backend work or output
writes, preserving any existing output. Present-but-empty values and fields
missing from only some rows keep their existing deduplication behavior.
Omitting `--field` or passing `--field ""` deduplicates on all text fields.

## Dataset Sanitization & Repair (`soup data clean`)

`soup data clean` applies deterministic hygiene rules to repair corrupted, malformed, or noisy fine-tuning datasets without ever modifying the input file in place:

```bash
# Clean dataset with safe non-destructive defaults -> writes to <input>_cleaned.jsonl
soup data clean raw_data.jsonl

# Specify custom output path
soup data clean raw_data.jsonl -o clean_data.jsonl

# Preview modifications and statistics without writing any files
soup data clean raw_data.jsonl --dry-run

# Output machine-readable JSON for CI/CD pipelines
soup data clean raw_data.jsonl --json

# Enable optional heuristic repairs (AI disclaimers, code fences, tool-call JSON, echo pruning)
soup data clean raw_data.jsonl --strip-boilerplate --repair-code --repair-json --prune-echo
```

### Cleaning Rules & Defaults:
- **Default (Safe & Non-Destructive):**
  1. **Control Characters & Whitespace:** Strips C0 controls (`\x00-\x1f`), zero-width spaces (`\u200b-\u200d`, `\ufeff`), and normalizes CRLF/CR to Unix LF.
  2. **Empty & Degenerate Turns:** Drops rows where the assistant turn is empty or shorter than `--min-tokens`. A turn that carries tool calls is exempt: its payload is the calls, and `"content": ""` is what the tool-calling format writes on a call-only turn.
- **Opt-In Heuristic Repairs (Flags):**
  1. `--strip-boilerplate`: Strips canned preambles (*"Certainly! As an AI language model..."*) and sign-offs (*"I hope this helps!"*) across multiple passes.
  2. `--repair-code`: Auto-closes unclosed triple backtick (```` ``` ````) code fences in assistant completions.
  3. `--repair-json`: Unwraps markdown code blocks from JSON arguments and repairs trailing commas in tool calls.
  4. `--prune-echo`: Drops rows where the assistant merely repeats the user prompt verbatim.
  5. `--drop-invalid-json`: Drops rows with a tool call whose arguments still do not parse as JSON (after `--repair-json`, when both are set).

  `--repair-json` and `--drop-invalid-json` read every call the tool-calling loader reads: the row's top-level `tool_calls` and each assistant turn's `tool_calls`, in the documented `{"function": {"name": ..., "arguments": ...}}` shape or flat. Arguments given as a JSON object are left as they are.

Rows the loader skips (a line that is not valid JSON, or a value that is not an object) are counted apart from `Dropped`, as `Skipped: N` in the summary header and `skipped_rows` in the `--json` result (0 when none). The loader prints a warning for each of the first three skipped rows of each kind and one summary line for the rest of that kind (`... and 2 more lines skipped (invalid JSON)`); the count includes every skipped row. When every row is skipped, the command exits 1 with `no object rows remain: N row(s) skipped (listed above)`.

Supports all standard formats: `chatml`, `alpaca`, `sharegpt`, `dpo`, `kto`, and `tool-calling`.

## Topic map (`soup data topics`)

See what you are actually training on:

```bash
soup data topics train.jsonl                       # 'auto' picks the cluster count
soup data topics train.jsonl --clusters 8 -o topics.json
```

Embeds every row, clusters with k-means, and labels each cluster with c-TF-IDF
terms — terms frequent in *that* cluster and rare elsewhere, so filler words like
"the" never become a label. Prints a coverage table plus a warning for any topic
under 2% of the data:

```
        Topic map — 4200 rows, 6 clusters
┏━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━┓
┃ Topic                    ┃ Rows ┃ Coverage ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━┩
│ function / python / code │ 3444 │    82.0% │
│ theorem / proof / math   │  252 │     6.0% │
│ refuse / harmful / safe  │   42 │     1.0% │
└──────────────────────────┴──────┴──────────┘
topic 'refuse / harmful / safe' is thin: 1.0% of rows (42/4200)
```

Labels are **emergent term clusters**, not a classification against a fixed
taxonomy: "82% code" means 82% of rows landed in a cluster whose top terms look
like code. Requires `[train]`.

## Canaries (`soup data canary insert|check`)

The canary commands display paths, diagnostics and exposure-table secrets literally,
with terminal controls and bidi marks removed from the display. Dataset/manifest/report
contents, scoring inputs, verdicts and secret-file permissions remain unchanged.

Prove whether a model memorized your data — for leak detection and provenance.

```bash
# 1. insert K unique secrets (keep the manifest OUT of your repo)
soup data canary insert train.jsonl -o canaried.jsonl --count 16 --manifest secrets.json

# 2. train on canaried.jsonl as usual, then:
soup data canary check --manifest secrets.json --base ./my-model --adapter ./lora
```

`insert` writes the canaries in the dataset's own format, so the loader keeps them:
`--format auto` (the default) detects it from the first 100 rows, as `data.format: auto`
does (a file that mixes shapes is refused, see Data Formats). Alpaca, sharegpt and chatml are supported, each with the carrier as the prompt
and the secret as the trained response. Every other format is refused: dpo, kto and
embedding have no single supervised response, plaintext trains on raw text rather
than the chat turn `check` scores, tool-calling puts a tool-schema system turn
before the prompt, which `check` does not render, and the multimodal formats need a
real image or audio file per row. `-o` takes `.jsonl`, or `.json` for a JSON array.

`insert` spreads the canaries through the file rather than appending them: the file is
cut into one equal stretch per canary, and each canary goes to a random row of its own
stretch (`--seed` fixes the rows). The dataset's own rows keep their order. The
loader holds out the file's last rows as validation (`data.val_split`, 0.1 by default),
and a canary there is never trained on, so appending put every canary out of reach
from 135 rows on. Spread, a held-out tail of
`data.val_split` holds about that share of them: `insert` prints how many of them the
default split trains on, and the manifest records each canary's row in the written file
(`"row"`, counted from 0) and the file's row count (`"rows"`). Set `data.val_split: 0`
for a run where every canary must be trained on.

`check` measures the model's loss on each inserted secret and ranks it against
never-inserted **controls** drawn from the same secret space and sharing the same
carrier prompt — so a low loss means the *secret* is unusually likely, not the
prompt. Exit **2** on MAJOR, so CI can gate on a leak.

This is loss-vs-controls (Carlini et al., *The Secret Sharer*), not "ask the model
and see if it says the secret": a model can memorize a canary and still not emit
it under greedy decoding, so "nothing came back" would be false reassurance.

The verdict asks whether **more** canaries look memorized than chance explains
(binomial tail, α=0.05) rather than whether any single one dipped low — with 16
canaries, an "any single one" rule fires on a **clean** model about 15% of the
time, which would make a CI gate useless.

Measured on SmolLM2-135M:

| model | loss | percentiles | verdict |
|---|---|---|---|
| trained on the canaries | 1.7–2.5 | all 0.0% | **MAJOR** (exit 2) |
| never saw them | 4.1–6.2 | 1.6%–93% | OK (exit 0) |

**The manifest is the sensitive artifact**, not the dataset: anyone holding it can
reproduce the secrets. It is written `0600` on POSIX and must not be committed
alongside the data it protects. `check --output` embeds the same secrets.

Exposure is a **sampled-control approximation**, not full-space rank enumeration —
"no exposure" is not proof of no memorization.

---

## Data Engineering Pro

The v0.69.0 release ships 5 surfaces that turn dataset prep from "throw a JSONL at the trainer" into a first-class engineering workflow.

```bash
# dbt-for-SFT — DAG of dataset transforms with incremental materialization
cat > build.yaml << 'EOF'
models:
  - {name: raw, kind: incremental, source: data/raw.jsonl, transform: identity}
  - {name: filtered, kind: incremental, refs: [raw], transform: filter_low_quality}
  - {name: tokenized, kind: incremental, refs: [filtered], transform: tokenize}
EOF
soup build build.yaml --dry-run                 # validate topology + plan
soup build build.yaml --output-dir built/       # live materialise (v0.71.6)

# Expectations suite — Great Expectations for chat data
cat > suite.yaml << 'EOF'
expectations:
  - {name: expect_no_pii}
  - {name: expect_token_length_between, args: {min_tokens: 16, max_tokens: 4096}}
  - {name: expect_no_refusal_pattern}
EOF
soup expect data.jsonl suite.yaml   # exit 2 on suite failure
# Inspects ChatML, ShareGPT, DPO (chosen/rejected), KTO (completion), Alpaca,
# and sentence embedding formats. Fails closed if any row yields zero extractable text.
# Malformed or non-object lines and files with no checkable rows are refused with exit 3.

# Magpie synthetic data — chat-template-prefix harvest (live, v0.71.6)
soup data gen-magpie --base meta-llama/Llama-3.1-8B-Instruct \
    --provider ollama --target 1000 --output magpie.jsonl --quality-filter

# Persona-Hub diversity — prompt × persona × style matrix sampling
soup data persona-mix --prompts prompts.jsonl --n 500 --output mixed.jsonl

# Brain-rot detector (arXiv 2510.13928) — refuses to train on excessive slop
soup data brain-rot data.jsonl --strict --max-major-fraction 0.10

# Best-of-N rejection sampling — local sampling stays the default
soup data best-of-n --base HuggingFaceTB/SmolLM2-135M-Instruct \
    --prompts prompts.jsonl --n 8 --judge ollama://llama3.1 \
    -o best_of_n.jsonl --emit-pairs pairs.jsonl

# Or draw the N candidates from a running Ollama / vLLM raw-completion endpoint
soup data best-of-n --provider ollama --model qwen2.5:7b \
    --base-url http://localhost:11434 --prompts prompts.jsonl --n 8 \
    --judge ollama://llama3.1 -o best_of_n.jsonl

# Every non-blank prompt row is validated; accepted SFT rows record source_line
# in their _best_of_n provenance so input/output completeness can be checked.

# If sampling or judging stops, continue from the last fsynced prompt group.
soup data best-of-n --provider ollama --model qwen2.5:7b \
    --prompts prompts.jsonl --n 8 --judge ollama://llama3.1 \
    -o best_of_n.jsonl --resume

# Two-phase / air-gapped workflow: sample first, without constructing a judge.
soup data best-of-n --base Qwen/Qwen3.8-27B --revision <commit> \
    --prompts prompts.jsonl --n 8 --export-candidates candidates.jsonl

# An offline human, deterministic program, CI job, or Codex writes one judgment
# per candidate group, copying prompt_id and group_digest from candidates.jsonl:
# {"prompt_id":"...","group_digest":"...","winner_idx":2,
#  "scores":[0.1,0.4,0.9,...],"verifier":{"name":"Codex","version":"offline-v1"}}
soup data best-of-n --candidate-artifact candidates.jsonl \
    --judgments judgments.jsonl -o best_of_n.jsonl --emit-pairs pairs.jsonl

# Evol-Instruct (WizardLM depth/breadth, v0.71.31) — grow instruction diversity
soup data evolve --input seeds.jsonl --provider ollama --model llama3.1 \
    --strategy depth --rounds 2 -o evolved.jsonl
```

Every command applies the project-wide TOCTOU policy (`os.lstat + S_ISLNK` symlink rejection before any open) and cwd containment via the shared `paths.enforce_under_cwd_and_no_symlink` helper. All five are LIVE: `soup build` materialises with five built-in transforms (`identity` / `drop_empty` / `lowercase` / `strip` / `dedup_exact`) and SQLite-tracked incremental re-transform (v0.71.6); `soup data gen-magpie` and provider-backed `best-of-n` harvest via raw completion against `--provider ollama|vllm` (SSRF-validated; `anthropic` rejected because the Messages API has no raw-completion endpoint). Provider-backed `best-of-n` records the sampler provider and model in each row's `_best_of_n` provenance; omit `--provider` to retain the local Transformers `--base` path.

`soup data evolve` and `soup data gen-magpie` report failed Ollama/vLLM calls,
including transport errors, non-200 replies, malformed or empty completions and
responses over the byte limit. If no rows survive and any provider call failed,
they exit 1, name the provider, endpoint and first error, and leave an existing
output untouched (or create no file). If usable rows survive, they write those
rows, exit 0 and warn with the failed/total call counts. A reachable provider
whose successful replies are all filtered out still writes an empty file,
exits 0 and prints the existing zero-row warning. `--plan-only` makes no requests.

`best-of-n` fsyncs each completed prompt group to a private recovery journal
(`<output>.checkpoint.jsonl` by default). `--resume` reuses only a sequential
prefix whose prompt and run-configuration digest matches exactly, so completed
prompts are not sampled or judged twice. Before final publication, Soup snapshots
any prior SFT, DPO, and manifest targets. Each file remains an atomic replacement,
the manifest is written last, and any failed replacement restores the complete old
generation or removes the newly created set. The manifest binds the exact SHA-256
hashes and row counts as one generation. Keep or archive the checkpoint after
success if reproducible rematerialization is useful; it contains dataset content
and should be protected like the generated dataset.

The candidate artifact preserves every ordered candidate with prompt, candidate,
group, and whole-artifact SHA-256 bindings plus a public sampler specification.
The offline phase validates complete one-to-one coverage before writing anything:
missing or duplicate prompt ids, changed group digests, invalid winner indexes,
score-count drift, non-finite scores, and winner/score disagreement all fail
closed. It does not construct a sampler or judge. SFT and DPO rows retain the
candidate-artifact and judgment-file digests, group id, public sampler settings,
and bounded verifier identity. Endpoint URLs and local model paths are never
copied into those artifacts. Reusing the same two input files produces identical
training-row bytes. The offline command writes `<output>.manifest.json` last (or
the explicit `--manifest` path) and binds the exact SFT/DPO hashes, row counts,
candidate artifact, judgment file, and whether DPO output was requested. Treat
the manifest as the commit marker: missing or mismatched manifests identify an
interrupted or replaced generation.

The candidate artifact and verified judgment file are the durable recovery
boundary for offline materialization. This phase performs no sampling, so it has
no progress checkpoint: `--resume` and `--checkpoint` are rejected. After any
late write failure, keep those two inputs and rerun the exact offline command.
Soup removes the previous manifest before replacing outputs and publishes the
new manifest last. A prior, manifest-authenticated DPO beside the manifest is
removed when the replacement run requests SFT only.

Consumers must verify the final manifest and open exactly the SFT/DPO files it
lists. They must never discover training inputs by globbing neighboring JSONL
files: an unlisted sidecar, including an older DPO stored elsewhere, is not part
of the committed generation.

Candidate export durably checkpoints each completed prompt group at
`<artifact>.checkpoint.jsonl`. If sampling stops, rerun the same command with
`--resume`; Soup authenticates the checkpoint against the prompts and sampler
before continuing at the first incomplete group. Candidate and judgment inputs
are validated through a temporary disk index, and final SFT/DPO files are staged
incrementally, so memory does not grow with the complete artifact size.
For a local model directory, the checkpoint binds the exact regular-file names,
sizes, and contents through a privacy-safe fingerprint; replacing weights at the
same path therefore invalidates resume before the model is loaded. Prompt source
lines and provider endpoints are bound as well without exposing private paths or
URLs. Streamed SFT/DPO replacements are committed as one rollback-protected set,
and an SFT-only replacement retires a prior manifest-bound DPO in that same
transaction.

### Custom Transforms

Use a dotted-path string (`module.path:function_name`) as the ``transform``
value to import a custom transform at build time:

```yaml
models:
  - {name: clean, kind: table, source: data/raw.jsonl, transform: my_pkg.transforms:clean_row}
  - {name: enriched, kind: table, refs: [clean], transform: my_pkg.transforms:enrich}
```

The target function must accept exactly two positional arguments (`row`, ``config``)
and return a ``dict`` or ``None``. Soup resolves the dotted path lazily (the module
is imported only when the build actually runs) and caches the result so repeated
references to the same path do not re-import.

**Trusted-input posture.** The dotted-path syntax causes Soup to import an
arbitrary Python module and call a function from it. Treat ``transform`` values
as *trusted input*: do not feed untrusted or operator-controlled YAML into ``soup
build`` on shared CI hosts. An attacker who controls the manifest can execute
arbitrary code during the build phase. If you must accept user-supplied manifests,
validate them against a allowlist of permitted transform paths before passing
them to the resolver.


## Production Trace Ecosystem (`soup ingest`)

Closing the data flywheel without leaving your existing observability stack. `soup ingest` parses JSONL exports from every major SaaS dashboard and emits a normalised trace stream that `soup data from-traces` (v0.26) consumes.

```bash
# Six supported sources — adapters for the major SaaS vendors + raw OTel
soup ingest --source langfuse     --logs ./langfuse-export.jsonl --output traces.jsonl
soup ingest --source langsmith    --logs ./langsmith-runs.jsonl
soup ingest --source helicone     --logs ./helicone-requests.jsonl
soup ingest --source openpipe     --logs ./openpipe-export.jsonl
soup ingest --source otel         --logs ./otel-spans.jsonl
soup ingest --source openai-stored --logs ./oai-stored-completions.jsonl
```

With `--logs` the CLI never makes a network call — operators export from their SaaS dashboard or vendor API, then point `soup ingest` at the local file. Auth env vars (`LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` / `LANGSMITH_API_KEY` / `HELICONE_API_KEY` / `OPENPIPE_API_KEY` / `OPENAI_API_KEY` / `OTEL_EXPORTER_OTLP_HEADERS`) are advisory on that path — Soup surfaces which ones authenticate the source. `--pull` for LangSmith also reads `LANGSMITH_PROJECT` and `LANGSMITH_ENDPOINT`. A PII reminder fires on every ingest run (matches v0.26.0 Trace-to-Preference policy).

In a `--logs` export, Langfuse feedback uses `score` when it is present and non-null, including `0`,
`0.0` and `false` as negative feedback. Only a missing or null score falls back
to `rating`. Negative scores remain available for preference-pair construction.

**Conversation prompts.** `soup ingest` and the OpenAI/LangChain `soup data from-traces` parsers use the same rule for message lists: retain context through the last user turn and omit later messages. If no user or assistant turn precedes the last user, the prompt stays as that user's plain text, including system-plus-one-user requests. Only requests with an earlier user or assistant turn are rendered as compact JSON of `role`/`content` objects through the last user, preserving message boundaries and roles. System-only requests and last user turns without text are skipped. Content-part lists join text parts with newlines and discard non-text parts, including image URLs and base64 data. Bare lists and `{"messages": [...]}` envelopes are equivalent. LangChain message `type` values `human`, `ai` and `system` map to `user`, `assistant` and `system`; an explicit string `role` takes precedence. Blank-content turns are omitted from multi-turn JSON. Output message lists select the final assistant response and flatten its text parts. Plain string prompts and outputs remain unchanged. This changes grouping for multi-turn logs: regenerate trace exports and preference pairs rather than mixing the previous first-turn prompts with the new conversation prompts.

### Live pull from Langfuse (`--pull`, #204)

Langfuse and LangSmith (below) can be fetched directly, so there is no export step:

```bash
export LANGFUSE_PUBLIC_KEY=pk-lf-...   # Project Settings -> API Keys
export LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_HOST=https://us.cloud.langfuse.com   # optional: default is https://cloud.langfuse.com
soup ingest --source langfuse --pull --since 7d --output traces.jsonl
```

- **What one row is.** One output row per `GENERATION` observation in the window — the unit that carries a model, the exact input it was given and the output it produced — read from Langfuse's Observations API v2 (`/api/public/traces` is removed from Langfuse Cloud on 2026-11-16) and checked again on each observation, so a server that ignores the `type` filter cannot turn spans or tool calls into rows — they are counted as skipped in the summary. A row's `trace_id` is the observation id. The API returns plain-text input and output as-is but structured values (chat message lists, objects) as JSON inside a string; those are decoded, and a chat message list follows the conversation prompt rule above: plain last-user text without an earlier user or assistant turn, otherwise compact role/content JSON through the last user. `parse_langfuse` applies the same rule to a `{"messages": [...]}` export. An agent trace therefore yields one row per LLM call it made; its spans and tool calls yield none. Generations with no input or no output are skipped and counted in the summary line, so a pull that matched nothing usable says so instead of writing an empty file silently.
- **Credentials.** Read from the environment only, never from a flag, so they never reach the audit log's argv. `LANGFUSE_BASE_URL` is honoured before `LANGFUSE_HOST`, the same precedence as the Langfuse SDK. The key pair is not written to the output, the console, debug logs or error messages.
- **Host checks.** HTTPS only. The host goes through the same SSRF validator as `--slack-url`; a private, link-local, shared (`100.64.0.0/10`), site-local (`fec0::/10`) or loopback address (self-hosted Langfuse) additionally needs `--allow-private-host`. Redirects are refused rather than followed with credentials attached.
- **Bounds.** `--since` accepts `30m` / `24h` / `7d` up to `365d` (default `7d`). Each request is bounded by a 30 s wall-clock deadline covering the connect and the whole response — a server that drip-feeds bytes cannot outlast it — and a response is capped at 64 MiB. Pages hold 100 generations; if results are still pending after `--max-pages` pages (default 100, max 10 000), the command stops with exit 1 and writes nothing — the output streams to a staging file, so an earlier file at `--output` is left untouched. HTTP 429 is retried up to 5 times, honouring `Retry-After` with a 60 s ceiling, and a pagination cursor the server repeats stops the pull instead of spending the rest of the page budget.
- **Without `--pull`** nothing changes: the pull code is not imported and no connection is opened.

### Live pull from LangSmith (`--pull`, #204)

```bash
export LANGSMITH_API_KEY=lsv2_...
export LANGSMITH_PROJECT=my-project    # the tracing project to read
export LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com   # optional: default is https://api.smith.langchain.com
soup ingest --source langsmith --pull --since 7d --output traces.jsonl
```

- **What one row is.** One output row per LLM run of the project in the window: the run that holds the exact model input and output. Chain, tool and other runs are not model calls and give no row. The run type is sent as a filter and checked again on each run, so a server that ignores the filter cannot turn them into rows; they are counted as skipped in the summary. Runs go through the same parser as a `--logs` export (`parse_langsmith`), so a LangChain chat model run and an OpenAI-style run read the same either way. A row's `trace_id` is the run id, and thumbs feedback becomes the `signal`.
- **The API.** The project named by `LANGSMITH_PROJECT` is looked up with `GET /api/v1/sessions?name=`, and its runs are read with `POST /api/v2/runs/query`, asking for the fields Soup reads. The window is always sent: without it the API covers only the last day.
- **Settings.** `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT` are required; `LANGSMITH_ENDPOINT` is read the way the LangSmith SDK reads it, so a self-hosted `https://host/api/v1` works as is. All three come from the environment only, never from a flag. The key is sent as `X-API-Key` and is not written to the output, the console, debug logs or error messages.
- **Host checks and bounds** are those of the Langfuse pull above: HTTPS only, the same SSRF validator, `--allow-private-host` for a private or loopback address, redirects refused, the 30 s deadline and 64 MiB cap per request, pages of 100 runs up to `--max-pages`, a stop with exit 1 and nothing written when results are still pending, the same 429 retries and the repeated-cursor stop.
- **Without `--pull`** nothing changes: the pull code is not imported and no connection is opened.

The other sources have no live pull yet — export them and pass `--logs`.


## Prompt Mining (`soup prune-prompt`)

Production LLM apps often pin a multi-paragraph system prompt to every request. Fine-tuning with that prefix wastes tokens (the model learns to copy what's already in context). `soup prune-prompt` finds the longest character prefix shared by ≥ 95% of rows and strips it, so the FT model internalises the behaviour instead.

```bash
soup prune-prompt --input traces.jsonl --output pruned.jsonl --min-frequency 0.95
```

Binary-search over up-to-32 candidate templates finds the longest qualifying prefix (a longer threshold-meeting prefix may exist beyond the universal one — Soup does not early-exit on the 100% match). Two-pass file read with a 100 000-row DoS cap.

**Tokenizer-aware mode (v0.71.5).** Pass `--tokenizer <id-or-path>` (a HuggingFace repo id, a local path, or anything `AutoTokenizer.from_pretrained` accepts) to detect the shared prefix in *token* space and decode only the remaining ids:

```bash
soup prune-prompt --input traces.jsonl --output pruned.jsonl --tokenizer Qwen/Qwen2.5-0.5B
```

Char-level stripping can cut a BPE multi-byte sequence in half when the shared prefix ends mid-token; token-aware pruning finds the longest shared *token-id* prefix and decodes the remainder, so the boundary always lands on a real token. Per-row encoding is capped at 50 000 tokens. Omit `--tokenizer` to keep the original character-level behaviour.


## Active-Learning Sampler (`soup data active-sample`)

Surface the most uncertain prod traces for human review. Two modes via the input data shape:

- **Single RM:** `rm_score: 0.5` → uncertainty 1.0 (peak); `rm_score: 0.0` or `1.0` → uncertainty 0.0.
- **Dual RM:** `rm_scores: [s1, s2]` → uncertainty = `|s1 - s2|` (pairwise disagreement).

```bash
soup data active-sample --input traces.jsonl --output for-review.jsonl --budget 100
```

The output JSONL is a drop-in prompt set for `soup eval human` (v0.19). Budget is bounded `[1, 100 000]`.

**Webhooks (v0.71.5).** `soup ingest`, `soup prune-prompt`, `soup ab`, and `soup data active-sample` all accept `--slack-url` / `--discord-url` and POST a one-line summary on completion through the same SSRF-hardened validator as `soup drift-alarm` (scheme allowlist, loopback-only HTTP, RFC1918 / link-local / shared `100.64.0.0/10` / site-local `fec0::/10` / reserved / multicast rejected, as is a host written only as numbers that is not a valid IPv4 address; the post never raises, so a flaky webhook can't fail the command). `soup ab` only fires when the sequential test actually decides (`reject_h0` / `accept_h0`), not while it's still `continue`-ing.


## Synthetic Data Generation

Generate training data using LLMs:

```bash
# Generate using OpenAI API
soup data generate --prompt "Create math word problems" --count 100 --format alpaca

# Use a different model
soup data generate --prompt "Medical Q&A pairs" --model gpt-4o --count 500

# Deduplicate against existing data
soup data generate --prompt "..." --count 200 --dedup-with existing.jsonl

# Use seed examples to guide style
soup data generate --prompt "..." --seed examples.jsonl --count 100

# Use a local OpenAI-compatible server (soup serve, Ollama, etc.)
soup data generate --prompt "..." --provider server --api-base http://localhost:11434/v1
```

`--count` is the number of rows requested. Rows the provider did not return, and rows that
fail validation, are asked for again. A row dropped as a duplicate (of `--dedup-with`, or of
an earlier row in the same run) counts toward `--count`: the file then holds fewer rows, the
summary shows how many were requested and how many duplicates were removed, and the command
exits 0. If three requests in a row return no valid row, the command stops, saves the rows it
has to the output file and exits 1.

With `--provider server`, `openai` or `vllm`, `--api-base` takes plain HTTP only for loopback
(`localhost`, `127.0.0.1`, `::1`) and HTTPS for any other host; `--provider ollama` stays
loopback-only. A private, link-local or reserved IP literal is refused on either scheme, so
address a server on your network by its hostname. A host written only as numbers that is not a
valid IPv4 address (`10.0.0.256`, `4294967296`) is refused as well. When `--api-base` points
at a second endpoint, `--api-key-env NAME` reads the API key from that environment variable
instead of `OPENAI_API_KEY`; `OPENAI_API_KEY` is used only when no variable was named.
A name that is not a valid environment variable name is refused.

### Multi-Provider Support

HTTP generation replies from `openai`, `server`, `ollama`, `vllm` and `anthropic`
are limited to 8 MiB of decoded content, as are Magpie raw completions. The limit
is checked while streaming, including gzip expansion, before JSON parsing.
An oversized generation reply names the limit and the endpoint selector
(`--api-base`, `--base-url` or `--provider anthropic`); it is refused without
logging its body. Magpie instead drops the affected instruction/response sample
and continues collecting rows within its attempt limit, preserving its existing
per-sample failure behavior; a single oversized reply does not abort the run.

```bash
# Generate via local Ollama instance
soup data generate --prompt "..." --provider ollama --model llama3.1
soup data generate --prompt "..." --ollama-model llama3.1  # shorthand

# Generate via Anthropic Claude API (set ANTHROPIC_API_KEY env var)
soup data generate --prompt "..." --provider anthropic --model claude-haiku-5-5

# Generate via local vLLM server
soup data generate --prompt "..." --provider vllm --model meta-llama/Llama-3.1-8B-Instruct
```

### Domain Templates

```bash
# Code instruction pairs (Python, JS, Go, Rust, Java)
soup data generate --prompt "..." --template code --language Python --task-type function

# Multi-turn conversations
soup data generate --prompt "..." --template conversation --turns 6 --topic "science"

# QA from context document
soup data generate --prompt "..." --template qa --context document.txt

# Preference data (DPO/KTO/ORPO)
soup data generate --prompt "..." --template preference --pref-task dpo

# Chain-of-thought reasoning (GRPO). `math` rows end with `#### <number>`, so the
# `accuracy` / `verifiable` math rewards can read the gold; `logic` / `code` rows
# end with an `Answer: <answer>` line.
soup data generate --prompt "..." --template reasoning --domain math
```

### Quality Pipeline

```bash
# Auto-validate after generation (remove malformed entries)
soup data generate --prompt "..." --validate

# Auto-filter by quality (coherence scoring)
soup data generate --prompt "..." --filter

# Auto-dedup (MinHash, requires: pip install "soup-cli[data]")
soup data generate --prompt "..." --dedup

# Full quality pipeline: validate + filter + dedup
soup data generate --prompt "..." --quality-pipeline
```


## Data Augmentation

Augment an existing dataset using an LLM — rephrase for diversity, translate for multilingual coverage, or apply a style transform.

```bash
# Rephrase each example N times for more diversity
soup data augment --input ./data/train.jsonl --strategy rephrase --count 3 \
  --output ./data/train_augmented.jsonl

# Translate into multiple languages
soup data augment --input ./data/train.jsonl --strategy translate --lang es,fr,de \
  --output ./data/train_multilingual.jsonl

# Style transfer (formal / casual / technical / etc.)
soup data augment --input ./data/train.jsonl --strategy style --styles formal,casual \
  --output ./data/train_styled.jsonl

# Local provider (Ollama, loopback-only) — pick the model + base URL
soup data augment --input ./data/train.jsonl --strategy rephrase --count 2 \
  --provider ollama --model qwen2.5:0.5b --output ./data/train_local.jsonl
```

Works with `--provider ollama` (the default), `anthropic` or `vllm`. `--model` and `--base-url` select a specific model/endpoint. The Ollama path is loopback-only; the vLLM path takes plain HTTP only for loopback and HTTPS for a remote server, and refuses a private, link-local or reserved IP literal and a host written only as numbers that is not a valid IPv4 address (SSRF-hardened). `--count` is capped at 10; `--lang` and `--styles` each capped at 10 entries × 32 chars.

A provider call that fails (transport error, non-200 status, malformed response) or returns an empty reply never becomes a row: that variant is dropped. The summary reports `N of M provider calls failed` with the first error, and the command exits 1 without writing the output file when no call produced a usable row.


## Trace-to-Preference

Harvest DPO / KTO-ready preference pairs from your production inference logs — no manual labeling.

```bash
# LangChain logs + thumbs-up signal
soup data from-traces --logs ./logs/langchain.jsonl \
  --format langchain --signal thumbs_up --output prefs.jsonl

# OpenAI API logs + regeneration signal (last response wins). The signal is
# `regenerations`; `regeneration` is refused by the CLI (#1440).
soup data from-traces --logs ./logs/openai.jsonl \
  --format openai --signal regenerations --output prefs.jsonl

# Soup-serve logs + user-edit signal (edited response wins over original).
# `--logs` is a DIRECTORY of *.jsonl (one per `soup serve` session): the
# soup-serve format reads a directory; a single file is refused at the
# CLI — read a single JSONL with --format langchain or openai instead (#1530).
soup data from-traces --logs ./traces \
  --format soup-serve --signal user_edit --output prefs.jsonl

# Preview generated pairs before training
soup data review prefs.jsonl --sample 10
```

**Supported log formats:** `langchain`, `openai`, `soup-serve`
**Supported signals:** `thumbs_up` (rating-based), `regenerations` (latest wins), `user_edit` (edited wins)

For `thumbs_up`, each prompt yields at most one pair. Soup selects the first
upvoted response with a different downvoted response, then the first such
downvoted response. Prompts without two distinct responses across the ratings
yield no pair.

**The `soup-serve` record shape.** The parser reads a top-level `signal` in the
canonical vocabulary, falling back to a nested `feedback.rating` (`up` / `down`)
for older logs:

```json
{"prompt": "Q", "output": "Good", "signal": "thumbs_up"}
{"prompt": "Q", "output": "Bad",  "signal": "thumbs_down"}
{"prompt": "Q", "output": "Raw",  "signal": "user_edit", "edited_output": "Polished"}
```

Who writes what:

- `soup ingest` is a producer. It writes `thumbs_up`, `thumbs_down` or `none`, under
  the field name `trace_id` rather than `id`, so its output feeds this command
  directly.
- `user_edit` and `regenerated` rows come from **your own** pipeline. `signal:
  user_edit` has to accompany the edit field: a record with `edited_output` but no
  `signal` reads as "no trace carried a signal". The edit itself is read from
  `edited_output`, `edited_response`, or a nested `feedback.edited_output`.
- `soup serve --trace-log` records carry **no signal yet** (`ts`, `prompt`,
  `response`, `latency_ms`, `tokens`), so a harvest of that directory reports the
  diagnostic below rather than a silent 0.

When traces are read but none pair, the command prints how many it read, which
signal it wanted and which signals were present, instead of reporting a normal
write of 0 pairs.

Trace files are capped at 100,000 lines to prevent OOM on production logs. A PII warning panel appears on every run — redact sensitive fields before harvesting.


## Config Migration

Switch from other tools with one command:

```bash
# Import from LLaMA-Factory
soup migrate --from llamafactory llama3_lora_sft.yaml

# Import from Axolotl
soup migrate --from axolotl axolotl_config.yml

# Import from Unsloth notebook
soup migrate --from unsloth finetune.ipynb

# Preview without writing
soup migrate --from llamafactory config.yaml --dry-run
```

Automatically maps model, LoRA, training params, quantization, and task type. Warns about unsupported features.
IPython lines in a notebook are skipped, so an unmodified Unsloth notebook reads as the Python it
contains: `!pip install ...` and `%env ...` lines (a `!` line continued with a trailing backslash counts
as one line), a `%%capture` header (its body is still read), and a `%%bash` cell whole; a real syntax
error is reported with its code cell and line.

A dataset `type:` written as an axolotl custom prompt format (a mapping of `field_*`
names and a `format` template) has no Soup equivalent: it migrates to `data.format: auto`
with a warning naming its keys, and the template is not carried over.

An axolotl `rl:` value with no Soup task (for example `rl: ebft`) stops the migration: `soup migrate` exits 1 and names the value instead of writing a `task: sft` config.

The same rule holds for the other two sources. A LLaMA-Factory `stage: dpo` with
a `pref_loss` that has no Soup task (`hinge`, `kto_pair`, anything else) stops
the migration with exit 1 naming the value; `ipo` migrates to `task: ipo`, and
`pref_loss` is read only under `stage: dpo`, as LLaMA-Factory does. In an Unsloth
notebook `RewardTrainer` migrates to `reward_model`, `BCOTrainer` to `bco`,
`OnlineDPOTrainer` to `online_dpo` (with a placeholder `training.online_dpo_judge`
to replace), and `CPOTrainer` to `simpo` only when `loss_type="simpo"` is set on
its own call or its `args=` config; any other CPO loss, or an `args=` that cannot
be read statically, stops the migration naming the value. A `DPOTrainer` whose
`DPOConfig` sets `loss_type="ipo"` migrates to `task: ipo`; any DPO loss other than
`sigmoid` and `ipo` (`hinge`, `robust`, a list of several) stops the migration
naming the value. `SFTConfig` and the other TRL `*Config` classes are read for
hyperparameters.
The final trainer determines the task; its inline or named config, passed as `args=`
or positionally, supplies output and hyperparameters using the latest module-level
binding before that trainer (including annotated assignments).
Earlier stages retain warnings but cannot supply settings, and unused configs are ignored.
Aliases, conditional rebindings and unresolved `**kwargs` are not evaluated: migration
reports "Could not read the final trainer's args statically" and uses Soup defaults.

A migrated config trains what the source trained, using the source tool's defaults
where a key is absent (#1807):

- **Validation split.** axolotl `val_set_size` and LLaMA-Factory `val_size` map to
  `data.val_split`, and an absent key writes `0` (both tools train on every row by
  default) rather than leaving Soup's default of 0.1 in force. A value `data.val_split`
  cannot express (an absolute row count, or a fraction above 0.5) is named in a warning
  and not written.
- **LLaMA-Factory LoRA.** A missing `lora_rank` is 8, a missing `lora_alpha` is
  `2 * rank` and a missing `lora_dropout` is 0, as LLaMA-Factory has them; a quoted
  rank (`lora_rank: "32"`) counts as the integer. A comma-separated `lora_target` becomes a list,
  and `lora_target: all` (also the default when the key is absent) becomes `all-linear`,
  every linear layer; so does axolotl `lora_target_linear: true`. `auto` would have
  resolved to `q_proj` / `v_proj` only on Llama.
- **Preference strength.** `pref_beta` maps to `dpo_beta`, `kto_beta`, `orpo_beta`, or
  `ipo_tau` under `pref_loss: ipo`; under `pref_loss: simpo` it has no Soup equivalent
  and is named in a warning, while `simpo_gamma` maps to `training.simpo_gamma`.
- **Unsloth notebooks.** `base` is the first `from_pretrained` call that names a model,
  skipping code under `if False:` (the stock notebook's saved-adapter reload), so the
  training model wins over the reload. `gradient_accumulation_steps`, `warmup_ratio`,
  `weight_decay` and `seed` are read from the final trainer's `TrainingArguments` or
  TRL `*Config`; `warmup_steps` has no Soup field (warmup comes from
  `training.warmup_ratio`) and is named in a warning. The config's `beta` maps to the
  field the task's trainer passes to TRL as `beta`: `dpo_beta` (also for online DPO),
  `ipo_tau`, `kto_beta`, `orpo_beta`, `bco_beta` or `grpo_beta`. A `CPOConfig` `beta`
  has no Soup field, and is named in the warning below, as is a `loss_type` on any
  config but `DPOConfig` and `CPOConfig`.
- **Nothing is dropped in silence.** Every source key, `TrainingArguments` keyword or
  `get_peft_model` keyword the migrator does not map is listed in one
  "not migrated" warning.


## Data Formats

JSONL dataset rows must be objects; JSON dataset files must contain an array of
objects. Non-object rows are skipped with a warning naming the physical JSONL
line or JSON array row. `soup data validate` lists these warnings as issues (the
first three of each kind, then `... and N more`), and every skipped row, whether not an object
or not valid JSON, counts as an invalid row in its `N/M rows valid` line, in
`--min-valid-fraction` and in the exit code; its other statistics describe the
retained objects. `soup data review` applies the
same object check before displaying a pair. Rejected row contents are not printed. The loader likewise prints only the first three warnings per kind (non-object rows, invalid-JSON lines), then one `... and N more` line. `soup data canary insert` retains its first-row refusal and preserves later rows when rewriting the file.

Soup supports these formats (auto-detected). Files can be JSONL, JSON, CSV, Parquet, or TXT.

Local JSONL, JSON, CSV and TXT files accept UTF-8 with or without a leading BOM,
including Excel's CSV UTF-8 exports. The signature is removed before parsing;
U+FEFF characters inside field values or document text are preserved.
Quoted CSV fields also preserve their original LF, CRLF or CR line endings.

The same leading-BOM handling applies to tokenizer corpora, inference benchmark
prompts, Agent Forge predictions, draft JSONL inputs, edit covariance corpora,
shrink calibration prompts, diagnose evidence, Can attestation inputs, synthetic
generation context documents, and Autopilot's local model `config.json` probe.
Only the file's initial UTF-8 signature is consumed; embedded U+FEFF remains
content, and these commands continue writing ordinary UTF-8 without a BOM.

**Auto-detection.** Soup inspects up to 100 retained rows. Each recognized row
votes for the richest format its keys fit. If those votes agree, Soup uses that format.
For two related formats, Soup chooses the richer one only if it converts every sampled
row of the simpler format to the same messages, including their fields. Otherwise it
reports the conflicting formats and the first row of each. Set `data.format` to choose
explicitly. After selecting a format, `soup data validate` counts every rejected row
and shows up to three format-rejection examples, followed by the remaining count.

**Alpaca:**
```json
{"instruction": "Explain gravity", "input": "", "output": "Gravity is..."}
```

**ShareGPT:**
```json
{"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello!"}]}
```

**ChatML:**
```json
{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
```

**DPO / ORPO / SimPO / IPO (preference pairs):**
```json
{"prompt": "Explain gravity", "chosen": "Gravity is a force...", "rejected": "I don't know"}
```

For `dpo`, `ipo`, `simpo`, `orpo`, `bco`, `preference` and `reward_model`, training
resolves an omitted `data.format` or `data.format: auto` to `dpo`. This preserves
`chosen` and `rejected` when the prompt is a `messages` conversation instead of a
`prompt` string. The existing converter decides prompt precedence and normalises
string/message-list answers; mixed text and conversational pairs are unified (see
[Preference row layouts (dpo, kto)](#preference-row-layouts-dpo-kto) below).
Ordinary SFT auto-detection and KTO's unpaired layout are unchanged. Standalone
`soup data validate` has no training-task context: use `--format dpo` to inspect
these preference layouts. A training or validation split without preference-pair
columns is refused before loading a model, including with `soup train --dry-run`.

**KTO (unpaired preferences):**
```json
{"prompt": "Explain gravity", "completion": "Gravity is a force...", "label": true}
```

`label` accepts booleans; strings `true`, `1`, `yes`, `false`, `0`, `no`
(ignoring case and surrounding spaces); and integers `1`, `0`, `-1`.
`1` is desirable; `0` and `-1` are undesirable. Nulls, floats (including
`1.0` and non-finite numbers), containers and other integers are refused instead
of coerced. `soup data validate --format kto` reports the offending label;
training drops malformed rows with the same reason and refuses an empty result,
including with `--dry-run`. Use `--min-valid-fraction 1.0` to reject any bad row
in standalone validation.

### Preference row layouts (dpo, kto)

Preference training normalises each row into either plain text (all fields are strings)
or conversational turns (all fields are non-empty message lists with prompt turns confined
to `prompt`).

- **Task routing:** `data.format: dpo` feeds `dpo`, `ipo`, `orpo`, `simpo`, `bco`,
  `preference` and `reward_model`. `data.format: kto` feeds `kto`.
- **Detection:** For the seven preference tasks above, training resolves an omitted
  `data.format` or `format: auto` to `dpo` (both in live training and under `--dry-run`),
  so prompt-less preference files load automatically during training. However, the standalone
  detector and `soup data validate <file>` run without a training task: a prompt-less file
  (`{"chosen": ..., "rejected": ...}`) fails bare detection with `Cannot detect format at row 0`,
  and a file with `{"messages": ..., "chosen": ..., "rejected": ...}` detects as `chatml`
  (losing the answers). Standalone validation of these layouts needs `--format dpo`.
  Tasks outside those seven get no automatic `dpo` resolution.
- **KTO row validation:** For `task: kto`, training checks after loading that every row
  in both the train and val splits contains `prompt`, `completion` **and** `label`.
  If `data.format: auto` detects the file as a different format (e.g. `chatml`, `alpaca`,
  `dpo`), this check catches the mismatch before any model is loaded and names the
  detected format, the three required fields, and the fix (`data.format: kto`).
  This applies to both live training and `soup train --dry-run` (#2423).
- **Ignored keys:** A top-level `system` key, `scores`, and `ids` are ignored (system instructions
  belong in the conversation message list).
- **Refusals:** A refused row is dropped with `Warning: N of M rows dropped: they do not convert as 'dpo'. First: row I: <reason>.`
  followed by `List them all with: soup data validate <source> --format dpo`.
  `soup data validate` prints the total drop count and up to the first three reasons,
  followed by `... and N more`. If zero usable training rows remain, `soup train`
  stops with exit code 1 before loading the model, including under `--dry-run`.

#### Accepted preference pair layouts (`data.format: dpo`)

| Layout | Example row | What the trainer gets |
|---|---|---|
| all strings | `{"prompt":"Q","chosen":"good","rejected":"bad"}` | unchanged (empty strings and equal answers load) |
| string prompt, answers repeat the question (bundled files, UltraFeedback) | `{"prompt":"Q","chosen":[{"role":"user","content":"Q"},{"role":"assistant","content":"good"}],"rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":"bad"}]}` | prompt `[{"role":"user","content":"Q"}]`, chosen `[{"role":"assistant","content":"good"}]`, rejected `[{"role":"assistant","content":"bad"}]`; the prompt string is not read |
| string prompt, answers only | `{"prompt":"Q","chosen":[{"role":"assistant","content":"good"}],"rejected":[{"role":"assistant","content":"bad"}]}` | prompt `[{"role":"user","content":"Q"}]`, answers as written |
| message-list prompt | `{"prompt":[{"role":"user","content":"Q"}],"chosen":[{"role":"assistant","content":"good"}],"rejected":[{"role":"assistant","content":"bad"}]}` | unchanged; a prompt both answers repeat is cut from them |
| message-list prompt, string answers | `{"prompt":[{"role":"user","content":"Q"}],"chosen":"good","rejected":"bad"}` | each answer becomes one assistant turn |
| one message object for a list | `{"prompt":"Q","chosen":{"role":"assistant","content":"good"},"rejected":{"role":"assistant","content":"bad"}}` | read as a list of one |
| no prompt, shared leading turns (format: auto on preference tasks; validate needs --format dpo) | `{"chosen":[{"role":"user","content":"Q"},{"role":"assistant","content":"good"}],"rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":"bad"}]}` | the shared turns are the prompt |
| no prompt, messages (format: auto on preference tasks; validate needs --format dpo) | `{"messages":[{"role":"user","content":"Q"}],"chosen":"good","rejected":"bad"}` | messages is the prompt, answers become assistant turns |
| turn with no text | `{"prompt":"Q","chosen":[{"role":"assistant","content":null}],"rejected":[{"role":"assistant","content":"bad"}]}` | content null or absent, with or without tool_calls; a list of content blocks: unchanged |
| text rows and conversational rows in one file | any two of the above | text rows rewritten as user + assistant turns; Note: N of M train rows are plain-text preference rows in a dataset whose other rows are conversations. Each was rewritten ... |

#### Refused preference pair layouts (`data.format: dpo`)

| Row | Message |
|---|---|
| `{"prompt":"Q","chosen":"good","rejected":[{"role":"assistant","content":"bad"}]}` | `dpo.chosen is a string and dpo.rejected is a message list: give both as strings or both as message lists` |
| `{"chosen":[{"role":"user","content":"Q"}],"rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":"bad"}]}` | `dpo.chosen has no turn after the 1 it shares with dpo.rejected: there is no chosen answer` |
| `{"chosen":[{"role":"assistant","content":"good"}],"rejected":[{"role":"assistant","content":"bad"}]}` | `dpo.prompt is missing and dpo.chosen and dpo.rejected share no leading turn to use as the prompt: add 'prompt' (a string or a message list)` |
| `{"prompt":"Q","chosen":[],"rejected":[{"role":"assistant","content":"bad"}]}` | `dpo.chosen is an empty message list` |
| `{"prompt":5,"chosen":"g","rejected":"b"}` | `dpo.prompt must be a string, a message or a list of messages, got int` |
| `{"prompt":"Q","chosen":[{"role":"user","content":"Q"},"oops"],"rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":"bad"}]}` | `dpo.chosen[1] must be a message (an object with 'role' and 'content'), got str` |
| `{"prompt":"Q","chosen":[{"role":"user","content":"Q"},{"content":"x"}],"rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":"bad"}]}` | `dpo.chosen[1].role must be a non-empty string` |
| `{"prompt":"Q","chosen":[{"role":"user","content":"Q"},{"role":"assistant","content":"good"}],"rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":3}]}` | `dpo.rejected[1].content must be a string or a list of content blocks, got int` |
| `{"prompt":"Q","chosen":[{"role":"user","content":"Q"},{"role":"assistant","content":"good"},{"role":"tool","content":{"a":1}}],"rejected":[{"role":"user","content":"Q"},{"role":"assistant","content":"bad"}]}` | `dpo.chosen[2].content must be a string or a list of content blocks, got dict (write a JSON tool result as a JSON string)` |
| `{"prompt":"Q","chosen":null,"rejected":"bad"}` | `dpo.chosen must not be null` |
| `{"chosen":"good","rejected":"bad"}` | `dpo.prompt must not be null` |

#### Unpaired preference layouts (`data.format: kto`)

KTO follows the same contract over `prompt` and `completion`: both strings or both message lists.

##### Accepted KTO rows

| Layout | Example row | What the trainer gets |
|---|---|---|
| all strings | `{"prompt":"Q","completion":"good","label":true}` | unchanged |
| message-list prompt, string completion | `{"prompt":[{"role":"user","content":"Q"}],"completion":"good","label":true}` | completion becomes one assistant turn |
| string prompt, message-list completion | `{"prompt":"Q","completion":[{"role":"assistant","content":"good"}],"label":true}` | prompt becomes one user turn |
| string prompt, completion leads with history | `{"prompt":"Q","completion":[{"role":"user","content":"Q"},{"role":"assistant","content":"good"}],"label":true}` | leading turns become prompt; prompt string is not read |

##### Refused KTO rows

| Row | Message |
|---|---|
| `{"prompt":"Q","completion":[{"role":"user","content":"Q"},{"role":"user","content":"Q2"}],"label":true}` | `kto.completion has no turn after the 2 that lead it: there is no assistant answer` |
| `{"completion":"good","label":true}` | `kto.prompt must not be null` |
| `{"prompt":"Q","completion":[],"label":true}` | `kto.completion is an empty message list` |
| `{"prompt":"Q","completion":"good","label":"maybe"}` | `KTO label must be true/false, got string: 'maybe'` |

**LLaVA (vision):**
```json
{"image": "photo.jpg", "conversations": [{"from": "human", "value": "<image>\nDescribe this."}, {"from": "gpt", "value": "A cat."}]}
```

**ShareGPT4V (vision):**
```json
{"image": "chart.png", "conversations": [{"from": "human", "value": "<image>\nExplain this chart."}, {"from": "gpt", "value": "Revenue growth."}]}
```

**Plaintext (pre-training):**
```json
{"text": "Raw text document for continued pre-training..."}
```
Or use `.txt` files directly (one document per line).

**Embedding (sentence embedding pairs/triplets):**
```json
{"anchor": "What is Python?", "positive": "Python is a programming language."}
{"anchor": "What is Python?", "positive": "A programming language.", "negative": "A type of snake."}
```

The two lines show the two shapes, and a file uses one of them: a non-blank `negative` on every row, or on none. A mix is refused before the model loads, naming how many rows have a `negative` and how many do not; the validation set is checked on its own.

With `embedding_loss: contrastive` (the default), each row's negatives are the other rows' positives in the same batch, so a batch needs at least two rows: `batch_size: 1` is refused at config load, `batch_size: auto` resolves to at least 2, and the last partial batch of each epoch is dropped. This also applies when `triplet` falls back to contrastive because the rows have no `negative`. Use `triplet` with a `negative` on every row, or `cosine`, to train at batch size 1.

**Cross-Encoder (paired sequence classification - `data.format: cross_encoder`):**
```json
{"text_a": "What is Python?", "text_b": "Python is a programming language.", "label": 1}
{"question": "What is Python?", "answer": "Python is a programming language.", "label": 1}
```
Reads paired text columns (`text_a`/`text_b` or `question`/`answer`) carrying a `label` field. Gated strictly to `task: cross_encoder` (`format: auto` resolves to `cross_encoder` for this task) to preserve global format detection for other tasks.

**Audio (speech + conversation):**
```json
{"audio": "recording.wav", "messages": [{"role": "user", "content": "Transcribe."}, {"role": "assistant", "content": "Hello world."}]}
```

**ASR (Whisper transcription — `data.format: asr`, v0.71.32):**
```json
{"audio": "clip.wav", "text": "hello world"}
```
Audio paths resolve under `data.audio_dir` (containment-checked). Used by
`task: asr` and `soup infer --task asr`. See [Training → ASR](training.md).

**PRM (process reward, stepwise-supervised):**
```json
{"prompt": "Solve 2+2", "completions": ["First, add", "Result is 4"], "labels": [true, true]}
```

**Pre-tokenized (skip tokenize stage):**
```json
{"input_ids": [1, 2, 3, ...], "labels": [-100, 2, 3, ...], "attention_mask": [1, 1, 1, ...]}
```
Use with `data.format: pre_tokenized` and `data.tokenized_path: ./.soup-tokenized/<key>` after running `soup data preprocess`.

**Input/Output (template-free, segment-level loss control):**
```json
{"segments": [{"text": "Q: hi", "label": false}, {"text": "A: hello", "label": true}]}
```

**Video:**
```json
{"video": "clip.mp4", "messages": [{"role": "user", "content": "Describe this clip."}]}
```

**Multimodal (typed content parts — text / image / audio / video in one message):**
```json
{"messages": [{"role": "user", "content": [{"type": "text", "text": "What's in this?"}, {"type": "image", "url": "x.png"}]}]}
```


## Data Pipeline Pro

The data configuration covers remote URIs, streaming, multi-dataset interleaving,
vocabulary expansion and document ingestion.

**Remote datasets** are loaded through the matching fsspec backend:

```yaml
data:
  train: s3://my-bucket/datasets/train.jsonl   # also gs:// gcs:// az:// abfs:// abfss:// oci://
  streaming: true
  buffer_size: 8192
```

| `data.train` | `streaming: true` | `buffer_size` | `shards` |
|---|---|---|---|
| Single local file | Refused | Refused | Refused |
| Single Hugging Face Hub dataset name | Passed to HF datasets | Shuffles the streaming train split | Refused |
| Single remote URI | Uses HF datasets when available | Shuffles on the HF streaming path | Refused |
| List of local files or remote URIs with `data.interleave` | Uses HF datasets | Shuffles the combined stream | Refused |
| List of Hub dataset names with `data.interleave` | Refused | Refused | Refused |

Soup materialises up to one million rows on each streaming path and prints a warning
when it reaches the cap. For a single Hub dataset, the validation split takes the first
rows up to the cap in their original order. A remote URI falls back to reading JSONL
with fsspec if HF datasets cannot stream it.

Remove `data.shards` and remove `data.streaming: true` and
`data.buffer_size` for a single local file. A shard count alone cannot select the shard
to keep.

**Image and audio paths** in `llava` / `sharegpt4v` / `audio` / `asr` rows resolve the same
way on every load path: a local file, a local or streaming interleave, a remote URI, a Hub
dataset (both splits) and the `data.replay` file. A relative path resolves against
`data.image_dir` / `data.audio_dir` when it is set, otherwise against the directory of the
local file the row came from, and a row whose file lies outside that directory is skipped
with a warning. A remote URI or a Hub dataset has no such directory, so when its rows hold
file paths the setting is required: once the rows are read, the load stops with a message
naming it. `data.image_dir: .` resolves them under the working directory. An image that a
Hub dataset has already decoded carries no path and is passed on as it is.

A value that names a network share, a device or an extended-length path (`\\host\share\...`,
`//host/share/...`, `\\?\...`, `\\.\...`, `\??\...`), or that holds a NUL byte, is skipped
without being looked up, and `soup data inspect` does not look it up either. That includes
a value beginning with two slashes on Linux and macOS, where `//srv/x.png` would otherwise
read as `/srv/x.png`, and, on Windows, a DOS device name such as `nul` or `com1`. Write such
rows relative to the media directory instead, even when the directory itself is on a share.

Before reading a file, the SFT vision and audio paths and the ASR / TTS audio loader check
that it is a regular file. A directory, FIFO or device gets the SFT path's "cannot open"
warning, and stops the ASR / TTS loader with an error, as a symlink does. The check is made
before the file is opened, so a file replaced in between is not caught.

**Multi-dataset interleave** (v0.42.0 schema, wired into training-time loading in #443;
extended to streaming and HF-hub dataset names in #459):

```yaml
data:
  train:
    - dolma.jsonl
    - wikipedia.jsonl
  interleave: { strategy: probs, probs: [0.7, 0.3] }   # also: concat / under / over
  # eval_on_each_dataset: true                         # staged; refused as of v0.77 — #808
```

`data.train` as a list requires `data.interleave` (and vice versa). `training.packing` /
`training.multipack` must be off. With the `probs` strategy, `len(data.train)` must equal
`len(probs)`.

Every list entry is classified once — **local** file path, **remote** URI, or **HF-hub**
dataset name (no *recognised* file suffix — `.jsonl` / `.json` / `.csv` / `.parquet` /
`.txt` only count as local; a hub name with a version number like `teknium/OpenHermes-2.5`
still classifies as hub) — and the classes may not mix within one list. Any entry
containing `"://"` classifies as remote regardless of scheme — a scheme outside the
allowlist (e.g. `https://`, `http://`, `ftp://`) is refused by name at load time rather
than silently falling through to local/hub classification:

- **All entries local files and/or remote URIs:** with `data.streaming: false` (default),
  entries must be local files only (the original #443 path, eager-loaded and combined
  in-process). With `data.streaming: true`, entries may also be remote URIs, and combining
  delegates to HF `datasets.interleave_datasets` / `concatenate_datasets` instead — a
  remote URI entry always requires `data.streaming: true` (there is no non-streaming
  multi-remote-file loader). Each remote entry is canonicalised through the same
  SSRF-hardened `validate_remote_uri` allowlist used everywhere else in Soup (bucket
  regex, no userinfo / query / fragment) before it reaches the streaming loader. The
  streaming path supports the same file types as local loading — `.jsonl` / `.json` /
  `.csv` / `.parquet` / `.txt` — chosen per entry by suffix, so flipping only
  `data.streaming: true` keeps reading the same file format instead of misparsing it as
  JSON; an unrecognised suffix refuses by name rather than reaching the HF loader.
- **All entries HF-hub dataset names** (e.g. `teknium/OpenHermes-2.5`): each name's own
  `train` split is loaded and combined the same way as the local-file path. Always eager —
  `data.streaming: true` is not yet supported for an all-hub-name list (streaming several
  differently-shaped hub datasets through their own split negotiation is unimplemented and
  refuses at parse time, by name). A hub entry's own `validation` split is used for the
  combined val set **only when every entry provides one** (combined the same way); if only
  some entries provide one it is ignored (warned) and `data.val_split` is derived instead:
  per source before `over`/`probs` pad it, same as the local-file path below, or from the
  combined train rows for `concat`/`under`. A partial hub split is not a decided mixture.
- **A mix of hub names with local/remote entries in the same list** always refuses — there
  is no decided answer for how a hub split and a local file's row count should reconcile.

The strategy names mean the same thing on the streaming path as on the local path, though
not byte-identically (a streaming source's size generally can't be known ahead of time):

| strategy | local (eager)                                   | streaming (delegated)                                                        |
|----------|--------------------------------------------------|-------------------------------------------------------------------------------|
| `concat` | every source's rows, in order                     | `concatenate_datasets(streams)`                                              |
| `under`  | truncate every source to the smallest source's size | `interleave_datasets(streams, stopping_strategy="first_exhausted")`       |
| `over`   | upsample every source to the largest source's size (cycled) | `interleave_datasets(streams, stopping_strategy="all_exhausted")` |
| `probs`  | exact apportionment to the requested ratio        | `interleave_datasets(streams, probabilities=probs, stopping_strategy="first_exhausted")` — converges to the same ratio, sampled rather than exact |

On the local (eager) and all-hub-name paths, `data.val_split` is applied per source before
`over`/`probs` pad it with copies of its own rows, so a padded row can never land on both
sides of the split; `concat`/`under` never duplicate rows and still split the combined
result as before.

The streaming path reaches the same guarantee by a different route (#702). A stream is not
countable ahead of time, so there is nothing to take a fraction of before interleaving
starts; instead, once `over` has been materialised, the split is sized over the *distinct*
rows and val is taken from the end of the stream, preferring rows whose content occurs only
once, so train keeps every row and all of its oversampling. Only if there are too few such
rows is repeated content moved to val, and then its other copies are withheld from train
and the number withheld is printed as a warning. A split that would leave train empty
raises instead. Because val comes from distinct rows in stream order rather than from each
source in turn, **it is not balanced across sources**: with 100 rows against 10 under
`val_split: 0.1`, every val row comes from the larger source, since the smaller one's rows
are all recycled. The eager path's per-source carve-out is mixture-representative; this one
is not.

`concat`/`under`/`probs` do not *add* duplicates on the streaming path (only `over` uses
`stopping_strategy="all_exhausted"`), so they keep the ordinary positional split. That is a
statement about interleaving, not about your data: rows that are already duplicated in a
source can still land on both sides of the split under any strategy, on either path.

Splitting before padding also means the requested `val_split` fraction is no longer exact
under `over`/`probs`: it is taken from each source's own (smaller, unpadded) row count, so
the held-out share of the final, padded total comes out lower than requested. For example,
two sources of 1000 and 100 rows with `over` and `val_split: 0.1` yield 110 val rows out of
1910 total (5.8%), not the 200/2000 (10%) a single-source split would give. `concat`/`under`
are unaffected (they never pad). This is the trade-off for closing the duplicate-row leak,
not a separate bug: holding out an exact 10% of the padded total would mean some val rows
are copies of val rows already counted, or of train rows.

Train and val also end up with different source mixtures once `over`/`probs` pads: val is
carved from each source's original, unpadded rows, while train sees the padded, rebalanced
mix. Anyone who oversampled specifically to correct a source imbalance gets a validation set
that still reflects the original, un-rebalanced skew, not the mixture train now trains on.

**Vocab expansion + advanced masking:**

```yaml
data:
  add_new_tokens: ["<reasoning>", "</reasoning>"]
  new_special_tokens: ["<|tool_call|>"]
  mask_history: true              # train only on the LAST assistant turn
  # Staged fields below warned in v0.76; refused at load as of v0.77 (#808):
  # resize_vocab: true
  # split_thinking: true            # Qwen3-style <think> reasoning-block masking
  # image_min_pixels: 256
  # image_max_pixels: 4096
  # image_resize_algorithm: bicubic
  # video_fps: 24
  # video_maxlen: 32
  # video_dir: ./videos
```

`add_new_tokens` / `new_special_tokens` are added to the tokenizer, with the embeddings
resized, on `backend: transformers` for `sft` (text, vision and audio), `dpo`, `kto`,
`orpo`, `ipo`, `simpo`, `bco`, `grpo`, `online_dpo`, `preference` and `tts`, and on SFT's
vision and audio paths whatever the backend (they run their transformers setup before the
backend is read). On `backend: mlx`, text SFT supports native vocabulary expansion
when `training.quantization: none` on dense causal models (`mlx_lm.models.llama` layout)
whose base embedding row count matches the tokenizer vocabulary length (#1994). Special tokens
are registered first to ensure semantic precedence, whereas `backend: transformers`
(`apply_vocab_expansion`) registers ordinary tokens first. New rows are
initialized with a normal distribution matching the base embedding's std and dtype.
Saved adapters include separate `added_tokens.safetensors` and `added_tokens_info.json`
sidecar artifacts, while downstream consumers (`soup infer`, `soup chat`, `soup merge`)
explicitly refuse expanded vocabulary MLX adapters until unified loader support lands.
Any other task on MLX, quantized MLX models, `backend: unsloth` (text SFT and every other task),
and `training.stream_layers` refuse vocabulary expansion at config load, naming which applies (#1358).

`mask_history: true` keeps only the **last** assistant turn in the loss: every
earlier assistant turn is masked alongside the user and system turns the
assistant-only path already excludes. It never adds tokens to the loss.

It only means something for a **multi-turn chat shape** — `chatml`, `sharegpt`
and the other message-list formats — where turns exist to mask. A single-turn
conversation trains identically with it on or off, and a flat format such as
`alpaca` or `plaintext` has no turns at all.

It requires `train_on_responses_only: true`, which is the path that marks
assistant spans; with `false` every token trains, including the history this
field asks to exclude, so the combination is refused at config load. That also
rules out `train_on_messages_with_train_field`, which is itself exclusive with
`train_on_responses_only`: the per-message `train` field and `mask_history` can
never both decide a run.

On text SFT it is honoured by the transformers and unsloth backends, which run
the same `SFTTrainerWrapper.setup()` row builder, and native MLX text SFT, below.
`task: distill` honours it too, since distill builds every row that way.
On the transformers and unsloth backends, `task: sft` with
`modality: vision` or `audio` it is accepted but not applied: those rows are
built by the vision and audio preparers, which never read it (#1156).

**Native MLX text SFT:** `mask_history` selects the last actual assistant message,
including consecutive assistant turns and a conversation ending in a tool turn.
All earlier context remains in the input. The existing native response-only rule
still excludes assistant headers and includes its end marker.

Alternatively, set `train_on_responses_only: false` and
`train_on_messages_with_train_field: true`. Each message's `train: true` selects
its whole token span (header, content and end marker), even for user, system,
developer or tool roles. `false` excludes it; missing/`null` uses the assistant-role
default. A non-boolean non-null flag is refused. This uses the shared per-message
label policy with verified actual token-prefix boundaries; it does not estimate
spans from rendered string lengths or apply an approximate alignment fallback.

Both selective modes require chat message rows and verifiable native token
boundaries. History masking checks the selected final assistant span: a template
may rewrite ignored earlier reasoning if that span's boundaries remain exact.
Per-message masking verifies every message boundary. Unsupported template renders
raise an actionable error. The first training row is checked before training;
other training and validation rows are checked as they are read. Rows with no
selected causal target, including a selected turn fully truncated by
`data.max_length`, are refused rather than training another turn. Each binary
mask belongs to the original token position before the causal shift; padding has
zero weight even when PAD=EOS. Batching/truncation retain this alignment. Saved
adapter metadata records the effective selective flags. Existing assistant-only
and full-sequence defaults are unchanged; no custom-template or train-on-EOT
support is added here. Native evidence covers ordinary LoRA with dense and genuine
4-bit text bases. Selective native masking on vision/audio is explicitly refused
and reported by `soup doctor`; other task backends retain their existing scope.

**Multimodal vision and audio ignore it (transformers backend):**
For `modality: vision` and `modality: audio`,
every text token is supervised. Soup's vision collator masks only padding and image
tokens, and the audio path only padding. Assistant-only masking would have to locate the
assistant spans after the processor expands the image or audio tokens, which neither path
does yet. Both `mask_history` and `train_on_responses_only` are unread on these
modalities, so every text token trains. `soup doctor --config` reports an explicit
`mask_history: true` as ignored. It does not list `train_on_responses_only`: its
schema default is `true`, and writing a default counts as leaving it unwritten.
The absence of a doctor row does not imply assistant-only multimodal masking.


**AOT preprocessing:**
```bash
# Tokenize once, reuse the cache across runs.
soup data preprocess soup.yaml --output ./.soup-tokenized

# Then in soup.yaml:
#   data:
#     format: pre_tokenized
#     tokenized_path: ./.soup-tokenized/<16-char-cache-key>
```

Pre-tokenized caches contain the ids produced by soup data preprocessing.
Because preprocessing does not apply a non-text modality (`vision`, `audio`,
or `audio_out`), `data.add_new_tokens`, `data.new_special_tokens`, or
`data.prompt_strategy`, those combinations are refused at config load instead
of being silently skipped.

**Document ingestion (PDF / DOCX / MD / TXT → JSONL):**

PDF and DOCX need the optional `documents` extra. Markdown uses the built-in heading
splitter, and TXT uses the built-in reader; neither needs an extra. The `pdf` extra
renders compliance reports with reportlab and does not provide document readers.

```bash
pip install "soup-cli[documents]"
soup data ingest report.pdf --output report.jsonl
soup data ingest README.md
soup data ingest notes.docx
```

`data ingest` refuses an `--output` that names the source document, including
alternate path spellings and hard links, before detecting or reading its format.
It exits 1, names both paths and leaves the source bytes unchanged; choose a
different output file.

**Custom prompt strategies (schema only — runtime invocation in v0.42.1):**

```yaml
data:
  prompt_strategy: my_pkg.transforms:rephrase
```


## Data Tools

Data commands refuse a file output that aliases an input before reading or
writing the data, including alternate spellings (`./x`, `sub/../x`, absolute
paths and Windows case variants), hard links and symlinks to the same file.
The same terminal-safe message names both paths and says which output to change.
`augment`, `evolve` and `best-of-n` exit 2, `lint` exits 3, and every other command exits 1.
Optional report outputs are checked only when provided. `persona-mix` protects
`--prompts`, `--personas` and `--styles`; `generate` protects `--seed`,
`--dedup-with` and `--context`; and `canary check` protects `--manifest`.
`mix --optimize` also protects every `--datasets` entry and the live
`--base-yaml`, even with `--overwrite`. Forge's dataset and provenance outputs
must not replace a source document or each other. Recipe execution protects
the recipe and seed files from sampler, checkpoint and node-sidecar writes.
A recipe can still read inputs inside its output directory when no written file
aliases them. `mix --apply` only prints a recipe and does not write `--output`.

```bash
# Inspect a dataset
soup data inspect ./data/train.jsonl

# Validate format (auto-detects if --format not specified)
soup data validate ./data/train.jsonl
soup data validate ./data/train.jsonl --format alpaca

# Require at least 90% of rows to be usable
soup data validate ./data/train.jsonl --min-valid-fraction 0.9

# Convert between formats
soup data convert ./data/train.jsonl --to sharegpt --output converted.jsonl

# Merge multiple datasets
soup data merge data1.jsonl data2.jsonl --output merged.jsonl --shuffle

# Remove near-duplicates (requires: pip install "soup-cli[data]")
soup data dedup ./data/train.jsonl --threshold 0.8

# Extended statistics (length distribution, token counts, languages)
soup data stats ./data/train.jsonl

# Filter by quality (perplexity + coherence scoring)
soup data filter ./data/train.jsonl --coherence 0.3
soup data filter ./data/train.jsonl --perplexity 500 --coherence 0.3
soup data filter ./data/train.jsonl --score-only  # add scores without filtering

# Clean dataset (control chars, zero-width spaces, empty turns; opt-in heuristics)
soup data clean ./data/train.jsonl
soup data clean ./data/train.jsonl -o ./data/clean.jsonl --dry-run
```

Alpaca holds one exchange per row, so `soup data convert --to alpaca` counts a
conversation with more turns than that as failed instead of shortening it to its
last exchange. A row with less than one exchange (a user message with no answer,
a system message alone, or the answer before the question) is counted as failed
too. `soup data download --format alpaca` leaves the same rows out and says how
many.

`soup data filter --perplexity` and `--score-only` require torch and transformers
(install with `pip install "soup-cli[train]"`). If either package cannot be
imported, the command exits 1 with installation instructions before writing an
output: an existing file stays unchanged, and no new file is created.
`--score-only` requests both perplexity and coherence scores; it does not fall
back to coherence-only output. `--coherence` alone works without these packages.

`soup data filter --field NAME` scores only that field. A `NAME` that no row
has, or that is `null` in every row, exits 1 before anything is scored or
written. A row that lacks `NAME`, or holds `null` there, is not scored on its
other fields: the command warns with the count, leaves the row out of the
filtered output and counts it in the summary
(`3 -> 1 rows (-2 removed; 1 has no 'output')`), and `--score-only` writes it
with `null` scores. The averages cover the scored rows only.

`soup data validate` exits with code `0` when at least one row is usable and the
optional minimum valid fraction is met. It exits with code `3` for input errors,
such as a missing file or an undetectable format, and code `2` when a non-empty
dataset has no usable rows or falls below `--min-valid-fraction`. A file whose
every row was skipped is not empty: it exits with code `2` ("no usable rows
remain") when `--format` names the format, and `3` without one, since nothing is
left to detect a format from. A partially valid dataset still exits with code `0`
when no minimum is specified. With an explicit `--format`, an empty `.jsonl` file
or a `.json` file containing `[]` reports `0/0` and exits `0`, even with a positive
minimum. Auto-detection on either input exits `3`. A 0-byte `.json` file fails JSON
parsing.

**PREVIEW.** Use `soup data validate ./data/train.jsonl --result-json` to
request one UTF-8 `soup.command_result` v1 JSON object followed by a newline on
stdout. Diagnostics and progress use stderr. The result includes the decision,
numeric exit code, and row counts when validation completed. Known file loading
failures emit a receipt and retain exit 1. An interrupt during validation emits
`cancelled` and exits 130. Help and errors before command dispatch can exit
without a receipt. The wheel includes `soup_cli/schemas/command-result-v1.json`.
Readers should ignore unknown optional fields. Preview fields may change until
an end-to-end consumer test passes.

Use `soup data validate ./data/train.jsonl --json` to print one JSON validation
report on stdout, with the human messages on stderr. The report holds the resolved
`format`, `valid_rows`, `total`, `skipped_rows`, the `issues` list and the
validator's statistics. `total` and `issues` include the rows the loader skipped,
so they match the decision behind the exit code. The exit codes are unchanged: a
dataset that fails its validity gate still prints the report and exits `2`. An
input error such as a missing file or an undetectable format exits `3` without a
report. `--json` cannot be combined with `--result-json`.

For converted conversations, `soup data validate` also reports empty assistant
answers as an advisory issue. It counts affected rows and turns and shows the first
three source positions, starting at 1. Empty strings, nulls, missing content and
empty text blocks count as empty after removing control and zero-width characters.
An assistant turn with a tool call or non-text media content counts as an answer.
The advisory leaves the valid-row count and exit code unchanged.

Training loads a dataset through the same converters, and a row they reject is
dropped rather than stopping the run, so one bad line does not abort a load. The
drop is reported: `soup train`, and every other command that loads a dataset,
prints `Warning: N of M rows dropped` with the first row's index and the
converter's reason. For a local file it also prints the `soup data validate`
command, which reports the total number of dropped rows and shows examples. The
count agrees with `soup data validate` for the same file, except that the training
drop report counts retained rows only, so the rows the loader skipped before
conversion appear in `soup data validate` alone. Before #1181 the rows
were dropped without a word. If a load ends with zero training rows, `soup train`
stops with exit 1 before loading the model, `--dry-run` included, naming the format
the rows were read as and the first row's drop reason (#1217).


## Demo Datasets (`soup data demo`)

Tiny JSONL fixtures bundled with Soup so you can warm up `soup train` without
hunting for data:

```bash
# List available bundles
soup data demo

# Copy one into the current directory
soup data demo alpaca_demo --output ./alpaca.jsonl
```

Bundles: `alpaca_demo`, `sharegpt_demo`, `dpo_demo`, `grpo_demo`. Output path
must stay under cwd; existing files are not overwritten.


## Trace-to-Preference: LLM-Judge Filter

`soup data from-traces --judge` filters harvested preference pairs through an LLM judge:

```bash
soup data from-traces \
  --logs ./prod-traces.jsonl --format langchain --signal thumbs_up \
  --output ./prefs.jsonl \
  --judge --judge-provider ollama --judge-model llama3 \
  --min-confidence 0.7
```

The judge scores `chosen` and `rejected` independently against its rubric (default helpfulness/accuracy/safety on a 1-5 scale). Pairs whose normalised `(chosen - rejected)` confidence falls below `--min-confidence` are dropped. Per-pair backend exceptions are counted (not crashed) and reported. A judge that stops answering is not counted that way: once 3 requests in a row have spent their retries unanswered, the command stops with exit 1, names the judge and how many pairs were not judged, and writes no output file (#1522). Provider allowlist `{openai, server, ollama}` validated at the CLI boundary; SSRF protection on `--judge-api-base` carries over from `soup eval judge`.


## Synthetic Data Forge

Multi-stage synthetic data pipeline with full provenance — every synthetic row links back to the source document, the judge call, and the filter score:

```bash
# Pipeline: chunk docs → judge → active-prune → JSONL + provenance manifest
soup data forge \
    --docs ./my_docs/ \
    --task sft \
    --target-rows 1000 \
    --uncertainty-threshold 0.4 \
    --output forge_dataset.jsonl \
    --provenance forge_provenance.json
```

Three tasks supported: `sft` (Q&A pairs), `preference` (chosen/rejected), `tool` (tool-call hypotheses). Active learning prunes rows whose judge reply is too close to the source chunk (low Jaccard distance), keeping only uncertain / informative samples. The provenance manifest is a separate JSON file mapping every row id to `{source_doc, judge_id, chunk_id, filter_score}` so you have a complete audit trail for compliance.

Document discovery is one level deep over `.txt` / `.md` / `.json` / `.jsonl`; dotfiles + symlinked directories are skipped. All paths are cwd-contained, all writes are atomic via staged-tempfile + `os.replace`, and write targets are rejected if they're symlinks. **Judge providers are live**: `--judge-provider ollama` (localhost-only), `--judge-provider anthropic` (env-only API key), `--judge-provider vllm` (scheme-validated). A judge call that fails (transport error, non-200 status, malformed response) or returns an empty reply never becomes a row, whatever `--uncertainty-threshold` is. The summary reports `N of M judge calls failed` with the first error, and the command exits 1 without writing files when no usable row was produced.

**Alternative teacher hubs (v0.71.5).** `--hub modelscope|modelers` pre-fetches the `--teacher` from that hub when the teacher is a routable repo id (`owner/name`); `--hub hf` (default) is a no-op and leaves the teacher as a provenance label. If `--hub` is non-HF but `--teacher` is not a repo id (e.g. the default `local-judge`), Soup prints a loud yellow warning rather than silently dropping the flag.


## Data Quality Scorecard

Composite, lightweight data-quality triage — no GPU, no 200 MB Presidio model:

```bash
# Single-shot composite scorecard
soup data score --input training.jsonl

# Include real operator-supplied comparison texts (no benchmark corpora are bundled)
soup data score --input training.jsonl --benchmark-file benchmark.jsonl --threshold 0.8

# Standalone subcommands — JSONL-in, enriched JSONL-out
soup data pii          --input training.jsonl --output pii_flagged.jsonl
soup data toxicity     --input training.jsonl --output tox_flagged.jsonl --threshold 0.1
soup data langdetect   --input training.jsonl --output tagged.jsonl
soup data educational  --input training.jsonl --output scored.jsonl
soup data decontaminate --input training.jsonl --benchmark-file benchmarks.jsonl --benchmarks mmlu,gsm8k,humaneval --output clean.jsonl
```

`data score` shows decontamination as **not run**, not a measured zero, unless
`--benchmark-file` supplies actual comparison texts. `--benchmarks` / `-b`
contains allowlisted labels only and now requires that file; names alone do not
download or bundle benchmark corpora. This is a breaking refusal for the formerly
silent `data score -b ...` path (#1448). Use `--benchmark-file` with or without
labels. With a file, labels are **validated only**: they do not select or filter
its rows, and the command prints a note saying so. All supplied file texts enter
the same comparison corpus, so omitting labels or changing one valid label to
another does not change the removal count. The file's JSONL is bounded and
cwd-contained by the shared loader, with strict
parsing: malformed/non-object rows, empty files and rows without usable 8-gram
text are refused before the scorecard is printed. Text comes from the shared
expectations extractor: plain text/content, Alpaca instruction/input/output,
prompt/chosen/rejected/completion, ShareGPT/ChatML conversations, embedding fields
and textual tool-call arguments. The fixed 8-gram
heuristic uses `--threshold`; a resulting zero describes only those supplied
texts, not absence of contamination against every public benchmark. The other
input/standalone loader paths keep their previous tolerant behavior.

All six quality commands (`score`, `pii`, `toxicity`, `langdetect`, `educational`
and `decontaminate`) warn with a count when some input rows have no extractable
text. They fail before reporting metrics or writing output when no row has text.
Inputs with no rows, including empty files or files containing only blank lines,
are refused too. A line that is not valid JSON, or not a JSON object, is skipped
with the warning `soup data clean` gives (the first three of each kind, then one
summary line for the rest), and the panel counts it, as in
`Input: 2 (2 lines skipped)`; the scorecard adds a `Skipped lines` row. When every
line is skipped, the command refuses with
`no object rows remain: N row(s) skipped (listed above)`. A file of more than
1,000,000 records is refused with exit 1 (`file exceeds 1000000 rows`) before any
output is written; it is never scored or filtered in part.
Standalone decontamination applies the same rules to its benchmark file (the
refusals start `--benchmark-file:`, and the `Loaded N operator-supplied benchmark
texts` line counts its skipped lines); the
scorecard benchmark file retains the stricter per-row 8-gram validation above.
The PII and abuse-keyword detectors themselves are unchanged.

The scorecard reports PII matches, abuse-keyword matches, language distribution, mean heuristic educational value, and decontamination removals. PII detection uses a narrow ReDoS-hardened regex set (email / phone / SSN / credit-card) with a 50 KB pre-cap on every input. Language detection is a stopword heuristic across six languages. `soup data toxicity` is retained as a compatible command name, but its output is explicitly an abuse-keyword heuristic, not a toxicity classifier. Ambiguous technical and medical terms such as process `kill`, thread `die`, and heart `attack` are not treated as standalone safety signals. This trades one known failure mode for explicit limitations: in maintainer review, 9 of 10 held-out abusive examples scored zero and 10 of 12 benign technical or editorial examples were flagged at the default threshold. Use it only for keyword triage, never as a safety decision. The default Magpie quality filter therefore applies only non-empty and educational heuristics; provide an explicit model-backed policy outside Soup when safety classification is required. The `[data-pro]` extra currently adds `langdetect` and Presidio only; it does not install Llama Guard or FineWeb-Edu. Decontamination uses n-gram containment against caller-supplied texts: `--benchmarks mmlu,gsm8k` selects allowlisted labels only; use `--benchmark-file custom_benchmark.jsonl` for actual comparison data.


## Remote Datasets (S3 / GCS / Azure / OCI)

Point `data.train` at any object in the v0.42.0 fsspec allowlist and `soup train` will stream it through `fsspec.open` after running the URI through the same SSRF-hardened validator used everywhere else in Soup (bucket regex, no userinfo / query / fragment):

```yaml
data:
  train: s3://my-bucket/datasets/train.jsonl
  format: alpaca
  streaming: true       # opt-in HF datasets streaming with shuffle
  buffer_size: 10000    # shuffle buffer (requires streaming=true)
```

Recognised schemes: `s3://`, `gs://`, `gcs://`, `az://`, `abfs://`, `abfss://`, `oci://`. The matching backend SDK (`s3fs` / `gcsfs` / `adlfs` / `ocifs`) is lazy-imported — install only what you need or grab the convenience extra:

```bash
pip install soup-cli[remote]   # fsspec + s3fs + gcsfs + adlfs
```

Materialised rows are capped at 1M to defend against pathological remote objects; use a local split for larger jobs.


## Data Recipe DAG

```bash
soup data recipe my_recipe.yaml
```

```yaml
nodes:
  - name: seed1
    kind: seed
    config: {path: prompts.jsonl}
  - name: llm1
    kind: llm_text
    config: {prompt: "Answer the request: {text}"}
  - name: judge1
    kind: judge
  - name: samp1
    kind: sampler
edges:
  - [seed1, llm1]
  - [llm1, judge1]
  - [judge1, samp1]
```

Closed node-kind allowlist (`seed` / `llm_text` / `code` / `judge` / `validator` / `sampler`); Kahn's topological sort via `collections.deque` (deterministic, O(N+E)); cycle / self-loop / duplicate-edge / dangling-edge / unknown-kind rejection. `_MAX_NODES=256`, `_MAX_EDGES=1024`, `_MAX_FILE_BYTES=1MiB`. The recipe file must stay under cwd and **must not be a symlink** (`os.lstat + S_ISLNK` TOCTOU defence).


## Data Mixing Optimizer (BETA)

Search for dataset mixture weights using validation loss from proxy training runs.
Without `--live`, the command instead uses an **offline synthetic loss**: a quadratic
penalty around uniform weights. That mode runs no training or evaluation and does not
measure dataset quality or model improvement.

```bash
soup data mix --optimize --live --base-yaml soup.yaml --budget 1h \
    --datasets dolma.jsonl,wikipedia.jsonl,arxiv.jsonl \
    --num-probes 8 --output mix_recipe.yaml
```

Live mode requires `task: sft`, `backend: transformers`, `modality: text`,
`data.streaming: false` (eager loading), and a positive `data.val_split` in the base
config. Unsupported configurations fail before training starts. Live mode consumes
raw local datasets; `data.format: pre_tokenized` caches are unsupported because that
path bypasses raw mixture loading. For supported probability mixtures, the loader
holds out each source's tail **before** applying mixture weights, keeping the
validation rows fixed across candidates. This is not
cross-source deduplication: remove duplicate or overlapping examples across sources
before searching.

Each candidate gets a unique run ID, a private tracker database and temporary output
directory; its inherited `experiment_name` is cleared. A valid score must come from
that exact completed run, with matching output identity: the latest `kind=eval`
metric must contain a finite `val_loss` at the run's final `total_steps`. Training
loss, stale runs and earlier evaluations are not fallback scores. If the final
evaluation is missing, remove `training.eval_steps` to use default epoch evaluation.

Candidate failures are isolated, so one failed run does not discard other measured
candidates. If no candidate has a valid measurement, the command exits nonzero and
writes no recipe. A successful search writes a spliceable `data:` block with the full
dataset list in `data.train`, aligned with the weights in `data.interleave.probs`;
`soup train` consumes that mixture. A lower proxy validation loss is not evidence of
higher task accuracy; evaluate the chosen mixture separately on held-out task tests.

`--budget` accepts `60s` / `5m` / `1h` / `24h`; candidates also have subprocess timeouts,
and `partial=True` indicates the search stopped at its budget. Model and training
settings are inherited from `--base-yaml`, so choose a suitably small model and short
training schedule yourself. Live compute and storage costs depend on those settings
and the number of attempted training runs.

Re-apply a previously written recipe:

```bash
soup data mix --apply mix_recipe.yaml
```

The default search uses a deterministic Dirichlet sampler. Library callers can supply
`scikit-optimize` through `OptimizerProtocol`.


## AOT Tokenization with `soup data preprocess`

Pre-tokenize your dataset once and cache Arrow shards keyed by
`(dataset, tokenizer, max_length, format, chat_template, loss-mask mode, task)`:

```bash
soup data preprocess soup.yaml --output ./tokenized_cache
```

SFT and Pretrain trainers short-circuit at schema validation when
`format: pre_tokenized` + `tokenized_path: ./tokenized_cache` is set, eliminating
the per-epoch tokenization tax. Cache keys reject incompatible configured inputs.

For a single local `.jsonl` text dataset (`task: sft` or `task: pretrain`), the
producer spools parsed and normalized rows to a private SQLite file, then tokenizes
each split in bounded batches into Arrow shards. Automatic format detection, validation splitting
and local JSONL text replay keep the existing row selection and seeded order. This
uses extra temporary disk space and I/O to avoid keeping the corpus in Python lists.
The working set depends on the largest source row and configured `max_length`, plus
bounded SQLite and Arrow buffers. Final shard filenames/metadata grow with the number
of shards, within the existing ten-million-row cap per split. The cap is applied after
splitting/replay, as before; it does not limit the size of the input spool.

Other file types, dataset lists, remote/Hub sources and nontext replay still use the
existing eager input loader. Token output and staged validation use bounded batches
on those paths too, but their raw input can still grow with the corpus. Temporary
spools and Arrow preparation are removed on handled failures; they are never reused
as restart progress. The cache key, row labels and public directory format are unchanged.

The writer completes Arrow and `metadata.json` in a unique sibling staging directory,
then reopens them for validation before changing the target. Rebuilding with `--yes`
moves the previous cache to a unique sibling backup, installs the complete new cache,
and removes the backup. A failed install restores the previous cache. Concurrent
writers stage separately and serialize commit/rollback using a per-key OS lock;
a writer that waits 30 seconds for the lock fails and can be retried. The hidden
`.lock_<key>` file remains for reuse; do not remove it while writers are running.

If restoring the backup also fails, the error names the retained `.backup_<key>.*`
directory. Stop writers and readers, resolve the reported filesystem error, then
rename that directory back to `<key>` when the target is absent. A backup-cleanup
warning means the new target is complete and usable; the named backup can be removed
after confirming that no reader needs it. Cleanup only removes the current writer's
temporary files. Abandoned `.tmp_<key>.*` directories can be removed once their
writers have stopped.

This protects against handled publication errors. The two directory renames leave a
brief interval when the target path is absent, and readers do not pin a cache
generation. Stop training/readers before rebuilding a cache they use. SIGKILL and
power loss do not trigger automatic recovery or resume from an intermediate shard;
inspect any retained backup and rebuild if necessary. The direct-Arrow layout, cache
key and advisory for external datasets without metadata are unchanged.

**Native MLX text SFT** also consumes this cache with both
`data.format: pre_tokenized` and `data.tokenized_path` set. Install its optional
Arrow reader with `pip install 'soup-cli[mlx]' datasets`. The consumer uses the
same fingerprint gate and legacy missing-metadata advisory as Transformers,
without importing Torch, PEFT or TRL. Corrupt metadata, changed key inputs
and incomplete shards fail without a raw-data fallback. The CLI retains the
existing source-availability contract; a cache does not make an unavailable
configured source valid.

Native cached batches use the stored IDs and explicit target labels exactly:
no template render, retokenization, added BOS/EOS or regenerated response mask.
Labels may differ from input IDs; `-100` ignores a target. Padding labels remain
ignored even when PAD=EOS, and the causal shift applies to labels and tokens
together. Every row is checked for integer IDs/labels (bools/floats are refused),
vocabulary bounds, matching lengths, right-padding attention masks and at least
one retained causal target after truncation. A single bad train/validation row
stops the run. The native sampler retains its existing whole-batch behaviour;
loading preserves the cache's split/row identity. Saved metadata records cache
consumption, and rewind records the same stored-label objective.

The producer's masking policy is frozen in its labels; raw native and Transformers
template heuristics can differ, so cache consumption does not rewrite one into
the other. Native qualification covers ordinary text LoRA with dense and genuine
4-bit bases. The existing native custom-template override refusal remains;
consuming a cache does not enable arbitrary raw template overrides or other tasks.
Keys bind configured names/paths/settings, not source-file contents, shipped
model-template contents or model-weight hashes. Unchanged names do not prove
unchanged data/model contents; only use legacy metadata-free caches you trust.

Rows are rendered with `data.chat_template` when it is set, the same as live
training. The `pre_tokenized` training config must name the same template, since
training saves the tokenizer with it; a different one is refused with
`cache hash mismatch`. A cache written before the template joined the key is
refused the same way: re-run `soup data preprocess` to rebuild it.

A row the command cannot tokenize stops it, and nothing is written. For pretrain
that is a text row the tokenizer rejects (a lone surrogate, for example), which
live pretraining refuses too; an empty `text` row is dropped by the loader on both
paths. That covers a conversation the template rejects (for example
`Conversation roles must alternate` on a Llama-2- or Gemma-style template), an
empty `messages` list, a row the template renders as empty text, and a tokenizer
error. The message numbers the row from 1, as live training does, counting the
rows that survived loading, and quotes the start of its first message (or of a
pretrain row's text), which is what finds it when an earlier row was dropped or
the files were interleaved. Live training stops on a rejected conversation, an
empty one and an empty render too, so a cache that skipped them would train on
fewer rows than the same `soup.yaml` run live. Before #1180 they were dropped
without a word, and the command exited 0. Fix or remove the row and re-run. A
tokenizer with no chat template is reported once, before any row, and points at
`data.chat_template`. The rows are checked when the command builds a cache: if one
with the same key already exists it stops at `Target already exists` (exit 0)
without reading them, so rebuild a cache written before this change with `--yes`.

Cached rows carry a `labels` column masked exactly as the equivalent live run
would mask it (`data.train_on_responses_only` /
`data.train_on_messages_with_train_field`, plus `data.mask_history` and
`training.train_on_eot`). That mask mode is part of the cache key too, so a cache
built under one masking setting is refused — with the same
`cache hash mismatch` error — when loaded under a different one. Caches written
before this fix (tokenizer schema `v5` and earlier) have no `labels` and are
rejected; re-run `soup data preprocess`. With `task: sft`, a `pre_tokenized`
dataset you built yourself must carry its own `labels` column (`-100` on every
token not to train on); a train or validation split without one is refused
rather than trained on every token. `task: pretrain` has no such check: a
dataset without `labels` trains on every token, because TRL's collator copies
`input_ids` into `labels`. That is the pretraining objective, and a
`soup data preprocess` cache built for `task: pretrain` records the same labels.

The full key, as `PREPROCESS_KEY_FIELDS` in `src/soup_cli/utils/data_pipeline.py`
declares it:

| Key input | Config fields |
|---|---|
| dataset | `data.train`, `data.interleave`, `data.val_split`, `data.replay`, `data.replay_ratio`, `data.replay_seed`, `data.streaming`, `data.buffer_size`, `data.image_dir`, `data.audio_dir` |
| tokenizer | `base` |
| max_length | `data.max_length` |
| format | `data.format` (the source format preprocess read, recorded in `metadata.json`) |
| chat_template | `data.chat_template`, resolved to the Jinja it renders |
| loss-mask mode | `data.train_on_responses_only`, `data.train_on_messages_with_train_field`, `data.mask_history`, `training.train_on_eot` |
| task | `task` |

The dataset input covers every setting that decides which rows are cached: only
the train split is cached, replay rows are mixed into it first, and the streaming
loaders choose rows and their order. Every other `data` field is listed in
`NOT_PREPROCESS_KEY_FIELDS` with the reason it cannot change a cached row, and a
new field must be added to one of the two tables. Caches written before this
(tokenizer schema `v6` and earlier) are refused; re-run `soup data preprocess`.

The `pre_tokenized` training config must keep `data.val_split`, `data.replay`,
`data.replay_ratio`, `data.replay_seed`, `data.streaming`, `data.buffer_size`,
`data.image_dir` and `data.audio_dir` as they were when the cache was built, as it
must keep the chat template. A cache built under different values is refused, and
the message names the fields that changed. A cache written before this keying
says so instead of showing two bare hashes.


## Data Recipe DAG Runner (`soup data recipe --execute`)

Execute a Data Recipe DAG end-to-end:

```bash
soup data recipe path/to/recipe.yaml --execute --output ./out \
    --provider ollama --model llama3.1
```

`llm_text` and `judge` nodes support `ollama`, `anthropic`, and `vllm`; use
`--base-url` to override the loopback endpoint for Ollama or vLLM. Running either
node kind without `--provider` is refused so placeholder data cannot be mistaken
for live generations. For deterministic tests only, `--offline` explicitly enables
`llm_text(offline): ...` placeholders and makes judge nodes accept every row; the
command prints a warning whenever this mode is active.

Live provider-call failures are counted: if every attempted call for an `llm_text`
or `judge` node fails, the command names the endpoint and exits 1. Partial failures
keep usable rows and report their count in the completion summary, while an `llm_text`
provider that legitimately returns an empty completion still counts as a successful call.
A live `judge` node reads the first word of each reply: `OK` keeps the row, `REJECT`
or `NOT OK` drops it, and a reply with neither, an empty one included, is dropped and
counted as a failed call.

Six node kinds now run live: **seed** (JSONL load), **llm_text** (LLM generation via
Ollama, Anthropic, or vLLM), **code** (execution via RLVR sandbox), **judge** (binary scoring),
**validator** (regex or JSON schema), **sampler** (deterministic selection). Checkpoint
written per node; resume rehydrates from per-node sidecars. Failed rows logged with
redacted reasons (paths stripped, capped at 256 chars).
Regex validator nodes reject structurally unsafe patterns before matching rows;
the error identifies the node's `config.regex` field. Simple alternations remain
valid.


## Fine-tune Doctor (`soup data doctor`)

Chat-template compatibility report — catches the top *silent* fine-tuning failures
before a single training step:

```bash
soup data doctor ./data/train.jsonl --model meta-llama/Llama-3.1-8B-Instruct

# Render N sample rows with per-token trained/masked colouring, through the REAL
# collator path (answer-only / per-message-train-field / RAFT span-mask)
soup data doctor ./data/train.jsonl --model meta-llama/Llama-3.1-8B-Instruct --show-mask 5
```

Nine checks, same OK/MINOR/MAJOR taxonomy as `soup diagnose` (exit 0 on OK/MINOR,
exit 2 on MAJOR): `chat_template` (tokenizer has one), `template_render` (renders
cleanly on a sample), `generation_markers` (`{% generation %}` support),
`eos_in_labels` — the **#1 "model never stops generating" bug**: every trained
assistant turn must actually contain an EOS/EOT token, checked across the *whole*
trained span, not just the last turn — `bos_duplication` (template + tokenizer both
prepending BOS), `system_role` (Mistral-style templates that reject a leading system
turn), `unknown_roles`, `empty_answers` (MINOR if more than 0% of the converted
sampled rows contain an empty assistant turn), and `truncation_risk` (p95 rendered
length vs `data.max_length`). `empty_answers` is advisory at every rate.
`--train-on-responses-only` / `--train-on-messages-with-train-field`
select the same masking strategy `soup train` would use, so the report and
`--show-mask` preview can never disagree about what's actually trained.
`--mask-history` (default off, matching `data.mask_history`) narrows the
assistant-only mask to the **last** assistant turn, exactly like the
soup.yaml flag of the same name; it is refused with
`--no-train-on-responses-only` or `--train-on-messages-with-train-field`,
the same combinations `soup.yaml` refuses.


## Preference-Data Linter (`soup data lint`)

Catches the top silent degradations in DPO/ORPO/SimPO/IPO/BCO/KTO preference data:

```bash
soup data lint ./data/prefs.jsonl
soup data lint ./data/prefs.jsonl --model meta-llama/Llama-3.1-8B-Instruct  # exact token-length bias, not word count
```

Five checks: `length_bias` — the **#1 silent DPO degradation**: `chosen`
systematically longer than `rejected`, reported as a Cohen's d effect size; MAJOR
needs |d| >= 0.8 and mean lengths at least 10% apart, MINOR |d| >= 0.3 and 5%, so a
consistent one-word gap between near-constant lengths is not flagged —
`label_imbalance` (KTO desirable:undesirable ratio), `near_duplicates`
(MinHash/LSH, reuses the `soup data dedup` kernel; requires
`pip install "soup-cli[data]"`; without it the check is reported as `SKIPPED`
and the summary line counts it),
`identical_pairs` (`chosen == rejected` — zero preference signal), and
`prompt_leak` (the prompt echoed verbatim inside the completion, a common
synthetic-data pipeline bug). For conversational `chosen` / `rejected` (message
lists), `length_bias` and `prompt_leak` read only the assistant turns, since the
leading user turn is the prompt itself. Same OK/MINOR/MAJOR taxonomy and exit codes as
`soup data doctor`; a `SKIPPED` check never raises the overall verdict or the exit code.


## Train/evaluation leakage check

```bash
soup data leakage --train train.jsonl --eval eval.jsonl --samples 5
soup data leakage --train train.jsonl --eval eval.jsonl --json
```

This read-only check reports the number and percentage of **eval records** whose
extracted input text exactly matches any train input. Each eval record counts
once, even when several train records match. Inputs must be nonempty JSONL
objects under the current directory; malformed records or unusable input text
are refused instead of being silently skipped. Neither file is modified.
Both files are loaded fully into memory, within the loader's per-file caps of
1 GiB and 1,000,000 records.

Matching uses the shared text extractor on input fields: `prompt` (including
message-list prompts), Alpaca `instruction`/`input`/`system`, ChatML `messages`,
ShareGPT `conversations`, preference conversation prefixes, and plain
`text`/`content`/`query`. For complete conversations, only the final assistant
answer is excluded; previous turns stay in the context. Preference conversations
must agree on their input prefix. Thus the same question with different answers
still matches. Prompt-only preference strings require an explicit `prompt` field.

Only outer whitespace is stripped; case and internal whitespace remain exact.
Roles and message boundaries are not part of the match: message texts are joined
with newlines, so one message `a\nb` matches two messages `a` and `b`.
This compares extracted textual inputs, not rendered chat-template tokens,
images, semantic similarity, or near-duplicates. A clean result only describes
this exact check on these two files.

The JSON report includes counts, percentage and up to `--samples` example pairs
(default 5, range 0–20), with 160-character prompt previews and the number of
matching train records. Record numbers are one-based logical JSONL records,
excluding blank lines. Examples use the first matching train record and follow
eval order. Exit codes: **0** clean, **2** any overlap, **3** unusable input/options.

Both modes run only on explicit invocation of `soup data leakage`. The command
reads the two datasets and only reports overlaps.

### Lexical near-duplicates

Install the optional data dependencies and use `--near-duplicates` to include
similar inputs in the leakage check.

```bash
pip install "soup-cli[data]"
soup data leakage --train train.jsonl --eval eval.jsonl --near-duplicates --json
```

Exact text matches take priority. For other eval rows, MinHash/LSH looks up
candidates using sets of overlapping three-word shingles. It lowercases text
and splits on whitespace. A shorter input contributes one shingle with all its
words. The index **may miss** some near matches. For each candidate the tool
computes exact Jaccard similarity, the number of shared shingles divided by
the number of distinct shingles across both inputs.

With `--near-duplicates`, `--threshold` sets the minimum Jaccard score (default
0.8, greater than 0 and at most 1), `--permutations` sets the size of the MinHash
signature (default 128, 16–256), and `--seed` fixes the candidate search (default
1, 0–4294967295). Each eval record counts once. For a near match the sample uses
the highest-scoring candidate and then the earliest train record to break ties.
Its `train_matches` counts the candidate train records that passed the threshold.
In lexical-mode JSON, the report's `matching` text describes both checks, and
`near_duplicates` records the effective `threshold`, `permutations` and `seed`.
Samples add `method` (`exact` or `near`) and `score` (1 for an exact match). Empty
or unusable input still exits 3.

The lexical mode accepts up to 10,000 records and 16 MiB per JSONL file. It
retains the parsed rows, the train shingles and up to one LSH table per
permutation. Hashing work scales with the distinct shingles per row times
the permutation count. The candidate scoring budget across the run is
50,000,000 shingle comparisons, charged by the smaller shingle set in each
candidate pair. Above any of these limits, the command exits 3. Use a smaller
split or run the exact check.

The limit-size benchmark used an Intel Xeon Platinum 8558 CPU, Python 3.12.3
and datasketch 2.0.0. Each split had 10,000 rows of 236 words and occupied
16 MiB with blank padding. Three runs with the default options took 9.50,
9.06 and 9.43 seconds, each with 415.5 MiB peak process RSS. One run on the
same files with `--permutations 256` took 10.80 seconds and peaked
at 450.0 MiB RSS.
