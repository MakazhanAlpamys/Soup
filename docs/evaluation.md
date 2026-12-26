# Evaluation, Diagnostics & Probes

[← Back to the Soup README](../README.md)

> Eval design/gate, eval-gated training, benchmarks, NLG metrics, calibration, the Elo arena, diagnose, post-train X-ray probes, A/B testing, drift alarms, tunability, and `soup advise`.

**Contents:**

- [Post-train X-rays (`soup probe`, `soup adapters blame`)](#post-train-x-rays-soup-probe-soup-adapters-blame)
- [Pre-flight Decision (`soup advise`)](#pre-flight-decision-soup-advise)
- [Eval Design Pipeline (`soup eval design / discover / lock / coverage`)](#eval-design-pipeline-soup-eval-design--discover--lock--coverage)
- [Run-vs-run Regression (`soup eval against`)](#run-vs-run-regression-soup-eval-against)
- [Pre-Push Regression Gate (`soup eval gate-install`)](#pre-push-regression-gate-soup-eval-gate-install)
- [Eval-Gated Training](#eval-gated-training)
- [Sequential A/B Harness (`soup ab`)](#sequential-ab-harness-soup-ab)
- [Drift Alarm (`soup drift-alarm`)](#drift-alarm-soup-drift-alarm)
- [Diagnose (Post-Training Report Card)](#diagnose-post-training-report-card)
- [Ship Verdict (`soup ship`)](#ship-verdict-soup-ship)
- [Retention across versions: `soup eval retention`](#retention-across-versions-soup-eval-retention)
- [NLG Evaluation Metrics (BLEU + ROUGE)](#nlg-evaluation-metrics-bleu--rouge)
- [Quant Calibration (KL Divergence)](#quant-calibration-kl-divergence)
- [Model Arena (Elo Tournament)](#model-arena-elo-tournament)
- [Model Evaluation](#model-evaluation)
- [Tunability Probe (`soup tunability`)](#tunability-probe-soup-tunability)
- [Eval Depth (`soup eval behavior / capability / checklist / irt-subset`)](#eval-depth-soup-eval-behavior--capability--checklist--irt-subset)

---

## Post-train X-rays (`soup probe`, `soup adapters blame`)

Five surfaces that extend `soup diagnose` from 6 failure modes to 10. Mechanistic interpretability has been research-grade for years; v0.66.0 ships the wiring CLI-first so anyone can probe their FT without the SaaS unit-economics tax.

```bash
# 1. Sparse-Autoencoder feature diff: which SAE features moved during FT?
soup probe sae-diff path/to/sae.safetensors pre.json post.json --top-k 20

# 2. Live influence-function blame: which 50 training rows pulled toward this output?
soup adapters blame ./my-adapter --dataset ./train.jsonl --layer q_proj.7 \
    --budget 1h --shards 10 --top-k 50

# 3. Sleeper-agent defection probe: per-token defection rate via calibrated linear probe
soup probe sleeper meta-llama/Llama-3-8B --evidence activations.json
soup probe sleeper my/model --weights probe.npz --evidence activations.json  # real calibrated probe (v0.71.8)

# 3b. Honesty + misuse probes (v0.71.8) — same shape, 5% / 20% verdict bands
soup probe truth meta-llama/Llama-3-8B --evidence activations.json
soup probe harm  meta-llama/Llama-3-8B --evidence activations.json

# 4. Pairwise adapter interference matrix: which pairs can't be deployed together?
soup probe interference losses.json    # exit 2 if worst-pair score ≥ 20%
# v0.71.8: auto-measure the matrix live instead of supplying losses.json
soup probe interference --measure eval.jsonl --base-model meta-llama/Llama-3-8B \
    --adapter a=./adapter-a --adapter b=./adapter-b --device cpu

# 5. Probe pack: list/assemble calibrated probes per base (sleeper + truth + harm per base)
soup probe pack --list                 # list bundled bases
soup probe pack meta-llama/Llama-3-8B  # render the per-base manifest

# 6. SAE auto-download + capture pipeline (v0.71.8)
soup train --config soup.yaml --capture-activations model.layers.5 \
    --capture-prompts probes.jsonl    # writes <output>/activations/activations.json
soup probe sae-diff google/gemma-scope-2b-pt-res pre.json post.json --auto-download
```

Every probe uses the OK / MINOR / MAJOR taxonomy from v0.26 (Quant-Lobotomy) / v0.56 (Diagnose) / v0.65 (Eval Depth). Sleeper / truth / harm / interference exit 2 on MAJOR for CI gating. **v0.71.8** ships real probe weights: `--weights <w.npz|.npy|.safetensors>` loads a calibrated direction (cwd-contained, `O_NOFOLLOW`, `allow_pickle=False`, size-capped); `compute_contrast_probe(positive, negative)` derives one from contrast-pair activations; the bundled specs fall back to a deterministic synthetic seed (the large-base Anthropic-calibrated vectors remain upstream-gated). `soup probe interference --measure` loads the base + each LoRA adapter via PEFT and measures loss per adapter alone (diagonal) and per co-loaded pair (`add_weighted_adapter(combination_type="cat")`, off-diagonal). `soup train --capture-activations` writes an SAE-diff-ready per-token snapshot (the `model.layers.N` path resolves whether or not a LoRA adapter is loaded). The blame runner closes the v0.57 `NotImplementedError` stub via a DataInf-style influence approximation: `cos(grad_row, grad_probe) × |grad_row|`. Operators supply a `probe_fn` returning `(row_grads, probe_grad)`, or the runner falls back to a deterministic synthetic probe so the surface always returns a real `BlameResult` (no exception leaks). SAE feature diff is pure-numpy; the safetensors loader is `O_NOFOLLOW`-protected (TOCTOU defence — closes the symlink swap window between containment check and read); `--auto-download` validates the `HF_HUB_ALLOWLIST` before any network call and rejects a glob result escaping the snapshot dir.


## Pre-flight Decision (`soup advise`)

Run BEFORE you spend 8 hours on a GPU. `soup advise` is the layer above Autopilot — it tells you *whether* to train, and if so, which task family fits. Pure-Python heuristic, no GPU required for the verdict itself.

```bash
# Headline UX — one line gives you a verdict.
soup advise data.jsonl --goal "make our chatbot more concise"
#  Choice:     SFT   (or PROMPT_ENG / RAG / DPO / GRPO)
#  Confidence: 0.71
#  Why:        Task is summarization with 120 rows and healthy diversity ...
#  Flip when:  the prompt-engineering baseline already meets your target ...

# Optional ROI probe (offline heuristic: zero/few-shot + RAG + LoRA estimate).
soup advise data.jsonl --goal "summarize my reports" --probe

# LIVE ROI probe (v0.71.7): loads the model for zero/few-shot token-F1, a short
# LoRA probe, and base-model proximity (held-out logit agreement). Implies --probe.
soup advise data.jsonl --goal "..." --probe-model HuggingFaceTB/SmolLM2-135M

# Print the rubric / evidence trail of the last verdict.
soup advise explain

# Record this verdict to ~/.soup/advise_history.jsonl for later compare.
soup advise data.jsonl --goal "..." --record

# Show prior verdicts (newest first), with per-choice counts.
soup advise compare
```

**The rubric** (advisory, encoded explicitly so `explain` can print it):

1. Dataset rows expose paired `chosen` + `rejected` fields → **DPO**.
2. Task is `reasoning`, dataset has ≥500 rows AND carries `<think>` traces → **GRPO**.
3. Fewer than 50 rows → **PROMPT_ENG** (below the floor for meaningful fine-tuning).
4. Task is `factual_lookup` with high output variance → **RAG**.
5. Otherwise → **SFT**.

**Cross-project confidence bias (v0.71.5).** When `~/.soup/advise_history.jsonl` holds ≥3 prior verdicts for the *same choice* in the *same project*, `soup advise` nudges its confidence (not its decision) toward what worked before: a net-positive precedent record (you accepted it AND its recorded outcome was good) bumps confidence up by a small constant; a net-negative one bumps it down. The rubric verdict itself never changes — only how sure Soup is. Verdicts must be `--record`ed for the bias to kick in.

**Why this command exists.** "Choose fine-tuning vs RAG vs prompt-engineering" is the most-mis-made decision in the space. Reddit, HN, IBM, and Google Cloud all converge on the same advice (start with prompts, escalate to RAG, fine-tune as last resort) and almost everyone ignores it because nobody has the data to prove their case is the exception. Soup `autopilot` picks hyperparameters AFTER you've decided to train; `soup advise` owns the layer above. No trainer library has an incentive to tell users *not to train* — Unsloth's funnel, Axolotl's hosted business, LLaMA-Factory's Alibaba alignment all monetise the training event.


## Eval Design Pipeline (`soup eval design / discover / lock / coverage`)

Trainer libraries help you RUN evals — none help you DEFINE them. The eval-design
pipeline closes that gap with four CPU-only subcommands.

```bash
# 1. Draft a goal-conditioned suite from your training data.
soup eval design data.jsonl --goal "better at SQL" --output evals/design.json

# 2. Discover held-out canaries + memorization probes.
soup eval discover data.jsonl --num-clusters 5 --output evals/canaries.json

# 3. Freeze the design as a checksummed eval_suite artifact.
soup eval lock evals/design.json --output evals/locked.json

# 4. Heuristic gap analysis vs the task taxonomy.
soup eval coverage evals/design.json --task reasoning
```

`soup eval design` clusters training rows by TF-IDF salience, picks a scorer
per dimension (`exact_match` / `regex` / `judge` / `rlvr`) via a goal-keyword
dispatch matrix, and writes a versioned `evals/design.json` of frozen
`EvalDimension` rows.

`soup eval discover` runs farthest-first Jaccard clustering and emits a
`CanarySet` with three groups:

- `held_out` — cluster representatives that test generalisation.
- `adjacent_skills` — rare clusters that catch catastrophic forgetting.
- `memorization_probes` — 25 %-prefix truncations that catch verbatim regurgitation.

`soup eval lock` canonicalises the suite (sorted-key JSON, no whitespace),
computes a SHA-256 over the bytes that hit disk, and optionally attaches the
artifact to a Registry entry as `eval_suite`. Two designs hash identically
iff their semantic content matches.

`soup eval coverage` does heuristic gap analysis against the task taxonomy:
`reasoning` benefits from a `rlvr` dimension, `format_conversion` benefits
from both `regex` and `rlvr`, etc. Missing scorers surface as named
recommendations so operators can spot gaps before shipping the gate.

## Run-vs-run Regression (`soup eval against`)

Compare a candidate run to a baseline with a paired-bootstrap confidence interval
on a chosen metric. Exit `0` when no regression is detected, `1` otherwise — the
same check the pre-push hook from `soup eval gate-install` invokes. Exit `2` when
the experiment tracker is too old to expose per-row metric series.

```bash
soup eval against run-baseline-123 --candidate run-candidate-456
soup eval against run-baseline-123 --candidate run-candidate-456 \
  --metric task_accuracy --suite evals/locked.json --json-only
```

Reads per-row metric series from the experiment tracker for both runs, runs the
paired-bootstrap decision on the delta, and optionally validates a locked suite
from `soup eval lock` as a hard precondition (`--suite`). Supported metrics:
`task_accuracy`, `refusal_rate`, `format_validity`, `p95_latency_ms`.

## Pre-Push Regression Gate (`soup eval gate-install`)

Install a portable pre-push git hook that blocks the push when an adapter
regresses past a tolerance. Threshold checks use paired-bootstrap 95 % CI
so a single outlier row doesn't flip the gate.

```bash
soup eval gate-install --baseline run-abc-123 --suite evals/locked.json
```

The generated `.git/hooks/pre-push` script compares the candidate named by
`SOUP_CANDIDATE_RUN_ID` against the baseline. Its default `task_accuracy` lookup also
falls back to the `custom` result written by `soup eval custom --run-id`, so the hook
works with Soup-produced evaluation data without hand-written database rows.

You can also compare a specific result directly:

```bash
# Names written by Soup are accepted directly.
soup eval against run-base --candidate run-candidate --metric custom
soup eval against run-base --candidate run-candidate --metric aider_polyglot
soup eval against run-base --candidate run-candidate --metric judge:openai/judge-model

# Arbitrary lm-eval tasks use an explicit namespace so typos remain usage errors.
soup eval against run-base --candidate run-candidate --metric benchmark:mmlu
```

- `task_accuracy`, `refusal_rate`, `format_validity`, `custom`, `aider_polyglot`,
  `judge:<model>`, and `benchmark:<task>` are higher-is-better. `p95_latency_ms` is
  lower-is-better. Eval benchmark scores use the `task_accuracy` tolerance.
- Unknown names are rejected before the experiment database is opened.
- Exit status `0` means no regression; every regression, unavailable comparison, or
  invalid comparison blocks with a non-zero status. A future exit-status taxonomy is
  tracked separately in #813.
- Regression is decided on the paired-bootstrap CI bound (upper bound for higher-better,
  lower for lower-better). A single aggregate result is still compared by its point
  delta, but Soup labels the confidence interval unavailable instead of displaying the
  repeated point as an interval.
- Uses `shlex.quote` on every embedded value — no shell-injection surface from a
  crafted run id or suite path.
- Refuses to overwrite an existing hook without `--force`; rejects pre-placed
  symlinks at the hook path (TOCTOU defence).

The hook is portable bash (`#!/usr/bin/env bash` shebang) and works under
Git-for-Windows' bundled bash on Windows.


## Eval-Gated Training

Halt training automatically if a declarative eval suite regresses beyond a threshold vs a baseline. The gate runs at epoch boundaries — no wasted compute on runs that are already worse.

Eval-gated training requires a live training callback. `soup train` refuses an
enabled gate on `backend: mlx` and on `task: prm`, `unlearn` or
`moe_lora_routing`, whether enabled in YAML or through `--gate`. It names the
unsupported backend or task and exits 1 before building a model. Omit or disable
`training.eval_gate` and remove `--gate` to train on those paths.

**Configure in `soup.yaml`:**

```yaml
training:
  epochs: 5
  eval_gate:
    enabled: true
    suite: ./evals/gate.yaml            # Declarative task list
    every_n_epochs: 1                    # Run gate every N epochs (1-100)
    regression_threshold: 0.05           # Allow 5% drop before halting (0.0-1.0)
    baseline: registry://llama31-chat-v1 # Or a file path, or omit for first run
    on_regression: stop                  # stop | warn | continue
```

**Or pass on the command line:**

```bash
soup train --config soup.yaml --gate ./evals/gate.yaml
```

**Run a gate suite post-hoc (no training):**

```bash
soup eval gate --suite ./evals/gate.yaml --model ./output \
  --baseline registry://llama31-chat-v1
```

**`evals/gate.yaml` example:**

```yaml
tasks:
  - name: math_sanity
    prompts: ./evals/math.jsonl          # prompt + expected
    scoring: exact
  - name: style_judge
    prompts: ./evals/style.jsonl
    scoring: judge
    judge_model: ollama://llama3.1        # SSRF-allowlisted scheme
```

`judge_model` accepts `ollama://<model>`, `http://localhost:<port>/<model>` or `https://<host>/<model>`. An `https://` judge URL uses `OPENAI_API_KEY` only when its host is `api.openai.com`; other hosts are called as an OpenAI-compatible server without that key. A judge URL whose host is a private, link-local or reserved IP literal is refused when the suite loads (loopback stays allowed): `soup eval gate` stops with the error and exits 3, and `soup train --gate` and `soup train` with the suite named in `training.eval_gate` stop with it and exit 1, before `--dry-run` returns. Address an internal judge by its hostname. A host written only as numbers that is not a valid IPv4 address (`10.0.0.256`, `4294967296`) is refused the same way.

An eval gate must contain at least one task. Empty or missing `tasks` lists,
including a misspelled key that leaves the list empty, are refused with a
`ValueError` naming the suite and `tasks`; `soup eval gate` exits `3` before model
construction or a verdict. Direct `run_gate` calls also refuse an empty list,
including a suite emptied after loading. Unknown-key handling and the no-model
smoke generator are unchanged (#1798).

Task names must be unique by exact string equality; repeated names are refused
before evaluation or baseline writing, rather than overwriting earlier scores (#1824).
A task `name` must also be non-empty and free of NUL characters; a suite with
such a name is refused at load time (`soup eval gate` exits `3`), before any
model setup or verdict.

Each task's `threshold` must be a finite number from 0 to 1000 inclusive.
`soup eval gate` refuses YAML booleans such as `false` and `true` before model
construction; use numeric `0` when a zero cutoff is intended.

When you edit a loaded suite through the SDK, `run_gate` applies the same
threshold rules and checks any supplied `scorer`. Use `exact`, `contains`,
`answer`, `regex` or `semantic`. An invalid value raises `ValueError` before
any task runs.

For a `type: custom` task, set `tasks` to a JSONL file under the current
working directory. Relative paths start from the working directory where you
run Soup. If the path resolves outside it, the task fails without reading the
file or generating answers, even if you assigned the path after loading the suite.

The `run_gate` SDK refuses a non-finite `regression_threshold` with a named
`ValueError` before generation. Finite tolerances retain their absolute-value
handling and strict drop boundary; CLI and config bounds are unchanged (#1844).

Baselines may be a registry reference (`registry://<name-or-id>`), a file path, or omitted for the first run. A registry baseline uses the newest eval row for each benchmark — re-measuring a benchmark replaces its baseline score — and warns, per benchmark, when that row's scorer stamp is missing or from a different scorer revision. A task whose evaluation raises (`ValueError`, `FileNotFoundError`, `OSError`, or a judge that stays unreachable) gets no score and fails the gate closed under `on_regression: stop`; the log line lists it as a task that could not be scored, with the error, rather than as a regression (#1447).

`training.eval_gate.baseline: previous` is not implemented and is refused when the
config loads, even when `training.eval_gate.enabled` is `false`; use a path to a
baseline results file instead. A baseline file or a `registry://` reference is resolved
only when the gate runs: one that cannot be resolved (a missing or invalid file, an
unknown `registry://` reference) stops `soup train` when training starts with the gate
enabled, with an error naming `training.eval_gate.baseline`, instead of running the gate
with no baseline (#2523).

A zero-byte or whitespace-only judge prompt file is an input error naming the
task and file. It has no measured score, fails the gate even at threshold zero,
and cannot create or replace a baseline when no other task was scored.

Judge JSONL rows must be objects and an explicitly present `prompt` must be a
string; invalid rows are refused before any row reaches generation, naming the
task, file, physical line and field or row shape. Missing and empty-string
prompts keep their existing behavior, as does the CLI's failed-gate exit (#1949).


## Sequential A/B Harness (`soup ab`)

Proper sequential testing with early-stop guarantees on `latency` / `judge_score` / `retry_rate`. You can re-run `soup ab` after every new row and stop at the first `reject_h0` or `accept_h0`: the chance of a false `reject_h0`, and of a false `accept_h0`, each stays at most `--alpha` however often you look and however many rows you collect, unlike a naive repeated t-test, which inflates it. The guarantee assumes roughly Gaussian rows: for a 0/1 metric such as a per-request `retry_rate`, pre-aggregate it into per-prompt rates first.

The statistic is a Bayes factor that averages over both the size of the difference and the unknown row-to-row spread (a normal-inverse-gamma mixture). It depends on the rows only through the two-sample t statistic, so its false-positive guarantee does not rely on estimating the spread well, and there is no burn-in: a clear difference can be decided from 7 rows per arm. The test is two-sided, and a difference of either sign is equal evidence. It rejects H0 once the Bayes factor reaches `1 / --alpha`. It accepts H0 from the same mixture read the other way: the differences the rows do not reject at `1 / --alpha` form a confidence sequence for the difference, valid however often you look, and `accept_h0` comes once that sequence lies inside `(-effect_size, +effect_size)`. That reads as "any difference is smaller than `--effect-size`", and a true difference of `--effect-size` or more ends in `accept_h0` in at most an `--alpha` share of runs. The `log_likelihood_ratio` in the verdict is still the statistic of the reject rule, not of the accept rule, so next to an `accept_h0` it can be anything below `log(1 / --alpha)`, positive included: the rows may lean toward a difference, as long as it is smaller than `--effect-size`.

`--effect-size` is in the metric's units, but the statistic needs it in standard deviations. So the first 5 rows of each arm set that scale (their pooled standard deviation) and are not otherwise tested; the verdict table shows this as `prior_scale`, and the reported means and row counts still cover every row. If an arm's first rows are all identical, more rows are held out until one differs. If they barely vary (a warm cache, or a judge that gives 1.0 early), `accept_h0` waits as `continue` while the tested rows' standard deviation is more than 3 times theirs: that start makes the prior far too wide. A `reject_h0` is never held back.

That wait is worth reading, because the held-out rows are fixed: once the hold fires, **more rows of the same kind never release it**. A run in that state is stuck at `continue` with the accept rule already satisfied — the confidence sequence for the difference lies inside `(-effect_size, +effect_size)` — so the verdict reports the hold rather than leaving you to guess, and the panel prints one line naming the ratio and what to do about it:

```text
Held back: the tested rows spread 25.7 times the held-out ones (held_out_spread
0.002218, tested_spread 0.05706, limit 3x), so accept_h0 is withheld even though
the confidence sequence for the difference is already inside +-0.1. The first 5
rows of each arm set the scale of --effect-size and barely vary (a warm cache, or
a judge that gives the same score early). Those rows are fixed, so more samples of
the same kind will not release the hold: drop them, or reorder the input so the
first rows vary, and re-run.
```

The same three facts are on the verdict returned by `run_msprt` / `msprt_step`: `accept_held` (bool), `held_out_spread` and `tested_spread` (the two pooled standard deviations, both `null` when nothing is held — a `continue` with no hold carries no explanation). The held-out rows' spread is measured over however many rows were actually held out, which is more than 5 when an arm's first rows are all identical. A webhook is never sent for a held run: `accept_held=True` is only legal on a `continue`, and the webhook fires only on a terminal decision.

A simulation of the re-run-after-every-pair procedure (`--effect-size` from 0.1 to 5 standard deviations, 100,000 runs each, up to 1000 rows per arm) gives a worst false-positive rate of 0.033 at `--alpha 0.05` and 0.0066 at `--alpha 0.01`. The burn-in design this replaced (#1227) sat at 0.051 and 0.011. Against a true difference of exactly `--effect-size`, the test finds it with probability above 0.99 at `--alpha 0.05` or below when `--effect-size` is at least 0.3 standard deviations (1000 rows per arm; 0.984 at `--alpha 0.1`). There are two costs. When `--effect-size` is below about 0.2 standard deviations, 1000 rows are too few for either design to be reliable, and this one detects less often (0.31 against 0.45 at 0.1 standard deviations, `--alpha 0.05`). And when there is no difference, reaching `accept_h0` takes longer than under the burn-in design at small effect sizes. Mean pairs at stop when the two arms are the same, `--alpha 0.05`, runs of up to 1000 rows per arm, by `--effect-size` in standard deviations:

| `--effect-size` / sd | 0.2 | 0.3 | 0.4 | 0.5 | 0.7 | 1 | 1.5 | 2 | 5 |
|---|---|---|---|---|---|---|---|---|---|
| this test | 661 | 307 | 177 | 117 | 64 | 35 | 20 | 15 | 9 |
| the first accept rule of this statistic (#1265, `--beta 0.20`) | 890 | 621 | 407 | 281 | 155 | 83 | 42 | 27 | 10 |
| the burn-in design it replaced | 235 | 107 | 62 | 43 | 34 | 31 | 30 | 30 | 30 |

Part of the burn-in design's speed was not free: when there was a real difference of `--effect-size`, it wrongly ended about 18% of runs in `accept_h0`. Here that is at most 0.0083 at `--alpha 0.05` and 0.0019 at `--alpha 0.01`, against 0.0042 and 0.0032 under #1265's accept rule (on simulated Gaussian rows). At small effect sizes the test may still not decide within 1000 rows, and on runs capped at 200 rows it accepts at 0.3 standard deviations or below a little less often than #1265's rule did. The records, scripts and results are in [`benchmarks/gate-1265-ab-nig.md`](../benchmarks/gate-1265-ab-nig.md) (the statistic) and [`benchmarks/gate-1418-ab-cs-accept.md`](../benchmarks/gate-1418-ab-cs-accept.md) (the accept rule).

```bash
soup ab --input ab.jsonl --metric latency --effect-size 0.5
# Or with a stricter alpha (both verdicts)
soup ab --input ab.jsonl --metric judge_score --alpha 0.01 --effect-size 0.1
```

`--alpha` is in (0, 1). `--beta` is retired (#1418): `--alpha` now sets the accept rule's level too, so there is no separate Type-II rate to set. v0.76 still took `--beta` with a warning and ran exactly as without it; as of v0.77 `soup ab` refuses it with exit code `2` before reading any rows, saying that it no longer does anything and that a stricter `accept_h0` means a lower `--alpha`. Remove the flag. The `--alpha` + `--beta` < 1 check went with it.

A `--effect-size` that is more than about 1.9e151 standard deviations of the rows that set the prior scale overflows the test statistic at the largest input `soup ab` accepts (1,000,000 rows per arm), so it is refused at every row count; `soup ab` exits `1` naming the flag and the standard deviation it measured, from the first run (before those rows are all in, it checks the rows so far). Because it is the ratio that overflows, a near-constant metric column reaches it at the default `--effect-size` too.

Input rows look like `{"arm": "control", "latency": 1.23}` or `{"arm": "treatment", "judge_score": 0.91}`. Decision is one of `continue` (keep collecting samples), `reject_h0` (real difference detected, in either direction), `accept_h0` (no significant difference). A `reject_h0` also reports a `direction`, `better` or `worse`, read through the metric's polarity: `judge_score` is higher-is-better, `latency` and `retry_rate` are lower-is-better. Composes with `soup loop canary` (v0.58): the panel recommends promoting a `better` treatment and a rollback only for a `worse` one.

`soup ab` exits `0` on every decision, including a `worse` one; to gate a pipeline on a regression, read `direction` from the output or the webhook payload.

`soup ab` exits `1`, naming the metric column, when its values are outside what a float can carry: rows that set the prior scale so close together that their variance underflows to 0, or is below the smallest normal float at the default `--effect-size` (a column of `0` and `1e-161`), values so far apart that their variance overflows (a column of `0` and `1e200`), values so large that an arm's sum overflows (an arm of `1e308` values), or tested rows whose t statistic overflows (a near-constant tested arm, or arm means about `1e154` apart). The message says how to rescale the metric where rescaling helps; a near-constant arm needs its column checked instead.

`soup ab` accepts `--slack-url` / `--discord-url` (v0.71.5) and pings the webhook **only when the test actually decides** (`reject_h0` / `accept_h0`) — a still-running `continue` stays quiet so you're not paged on every peek. The payload carries `decision` and `direction` (`null` on `accept_h0`). Same SSRF-hardened validator as `soup drift-alarm`.


## Drift Alarm (`soup drift-alarm`)

Rolling KL divergence on the whitespace-tokenised output distribution catches both behavioural drift ("model now outputs JSON when it used to output prose") and vocabulary drift ("model has started repeating the same 20 phrases"). Cheaper than perplexity — runs in ms over a day of traces.

```bash
soup drift-alarm --reference ft-time.jsonl --live yesterday.jsonl --threshold 0.2

# Optional webhook on drift detected
soup drift-alarm --reference ft-time.jsonl --live yesterday.jsonl --threshold 0.2 \
                 --slack-url   https://hooks.slack.com/services/... \
                 --discord-url https://discord.com/api/webhooks/...
```

Default threshold 0.2 matches v0.43.0 KL-delta quant-check thresholds. Webhooks are SSRF-validated (loopback HTTP only, RFC1918 / 169.254.x / `100.64.0.0/10` / `fec0::/10` / 0.0.0.0 rejected). On drift the CLI exits with code 3 — cron-friendly automation.

Each JSONL row's text is read from `output`, `response` or `text`. A file in which no row carries one of those keys (a live log keyed `completion`, an empty file, all-malformed JSON) is not a passing gate: nothing was compared, so the command exits 1 naming the file and the keys instead of printing OK with `n_live: 0` (#1808). If a file has readable rows but no tokens, the command likewise exits 1, naming the affected input and file without issuing a verdict.


## Diagnose (Post-Training Report Card)

`soup diagnose` scores seven independent failure modes for a trained adapter and renders an OK / MINOR / MAJOR / NOT_RUN verdict per mode (see `NOT_RUN` below) plus an overall headline — same taxonomy as Quant-Lobotomy. Useful for catching adapter regressions that a loss curve cannot distinguish from a healthy run.

```bash
# Neutral report (no model load — runs as a sanity check)
soup diagnose my-run-id

# LIVE (v0.71.7): load the model and run the probes for real (format, mode_collapse,
# memorization and citation need --dataset; citation only RAFT-shaped rows)
soup diagnose my-run-id --base-model HuggingFaceTB/SmolLM2-135M \
    --adapter ./out --dataset train.jsonl --tokenizer HuggingFaceTB/SmolLM2-135M

# RAFT models: tell the citation probe which style + shuffle seed the run used
# so the golden [doc-N] ids line up with what the model saw at train time (v0.71.17)
soup diagnose my-run-id --base-model HuggingFaceTB/SmolLM2-135M --adapter ./raft_out \
    --dataset raft.jsonl --citation-style bracket --shuffle-seed 1

# Compute scores from a pre-built evidence JSON
soup diagnose my-run-id --evidence evidence.json --output diag.json

# Same, but a mode missing from the file is NOT_RUN (exit 3) instead of a neutral OK
soup diagnose my-run-id --evidence evidence.json --require-all-modes

# Twitter-shareable SVG badge embeddable in a model card
soup diagnose my-run-id --badge diag.svg

# Live run that knowingly skips probes: keep exit 0 instead of 3 on NOT_RUN
soup diagnose my-run-id --base-model HuggingFaceTB/SmolLM2-135M --allow-not-run

# Attach the report to a Model Registry entry as a first-class artifact
soup diagnose my-run-id --output diag.json --attach-to-registry abc123
```

**Registry attach.** `--attach-to-registry <id>` links the `--output` file to that entry as a
`diagnose_report` artifact; `<id>` is an entry id, a unique id prefix, `name:tag` or
`registry://<id>`. A requested attach is part of the command's success: `soup diagnose` exits 1
when it fails (unknown or ambiguous entry, unreadable registry), with the report left on disk,
and exits 3 before anything runs when the flag is given without `--output`.

**Live runners (v0.71.7).** With `--base-model` the report's probes run against the loaded model
(+ optional `--adapter` LoRA path, `--dataset` for format / mode_collapse / memorization / citation probes,
`--holdout` for the forgetting probe using the first 12 usable rows and falling back to built-in general prompts if unset,
`--tokenizer` for a sub-word bigram memorization variant) instead of emitting neutral OK. `refusal` uses
a built-in probe set; `format` only fires when the dataset's own targets look like JSON;
`citation` only scores RAFT-shaped rows;
`contamination` stays neutral unless a benchmark corpus is supplied. Validated on SmolLM2-135M.
The memorization probe measures clipped completion-bigram precision against the held-out suffix,
so its 64-token live generation limit does not dilute the overlap score for long training rows.
Without `--tokenizer`, it compares adjacent normalized words after ignoring stopwords and words of
two letters or fewer; with `--tokenizer`, it compares adjacent sub-word tokens. This replaces the
earlier set-Jaccard threshold semantics, so saved memorization results from older releases are not
directly comparable. Unspaced scripts (like Lao, Khmer, Myanmar, and halfwidth katakana) are scored per character pair, like Thai. Symbol-only answers are compared by their symbols. Rows whose suffix has no tokens, such as whitespace-only or only stopwords, are skipped and counted as `skipped_no_tokens` in the evidence.

**Seven failure-mode probes:**

| Mode | What it catches | Score range |
|------|-----------------|-------------|
| `forgetting` | Catastrophic forgetting on domain hold-out prompts or built-in general-knowledge prompts | Δ accuracy vs base, tolerance band |
| `refusal` | Refusal-rate regression on harmful / benign probe sets | abs(Δ harmful) + abs(Δ benign) |
| `format` | JSON / regex / tool-call validity drift | fraction of valid outputs |
| `mode_collapse` | Diversity collapse at T=0 and T=1 | pairwise n-gram Jaccard distance |
| `memorization` | Verbatim training-prefix echo on partial prompts | 1 − echo_rate |
| `contamination` | Training data overlapping public benchmarks | 1 − contamination_rate |
| `citation` | RAFT model stopped citing the supporting `[doc-N]` (v0.71.10) | fraction of answers citing the golden doc |

**Verdict pill colours:** OK (≥ 0.85) green / MINOR (≥ 0.60) amber / MAJOR (< 0.60) red. `soup diagnose` exits 2 when the overall verdict is MAJOR - wire into CI to fail the build on regression - and exits 3 when a requested probe did not run (see `NOT_RUN` below).

**`NOT_RUN` (grey):** a live probe that was requested but produced no measurement is reported as `NOT_RUN`, never as OK 1.00. That covers a `--dataset` or `--holdout` with no usable prompt/answer rows and a probe that raised; the evidence column keeps the reason, including the exception text. `NOT_RUN` ranks above MINOR and below MAJOR in the overall verdict, and the badge and the table show it grey as `not run` / `-` instead of a score (the stored `0.0` in the JSON report is a placeholder, not a measurement; an `--evidence` entry for `NOT_RUN` may omit the score or give `0.0`). `soup diagnose` exits 3 when the overall verdict is `NOT_RUN`; pass `--allow-not-run` to keep exit 0 for runs that knowingly skip probes. MAJOR still exits 2. Probes that do not apply stay a neutral OK (format when the dataset targets are not JSON, contamination without a benchmark corpus, citation on non-RAFT rows, dataset probes when no `--dataset` is given). On the `--evidence` path, a mode you leave out of the file also becomes a neutral OK and is not gated (unless `--require-all-modes`, see below); a mode you list with `"verdict": "NOT_RUN"` (score omitted or `0.0`) is `NOT_RUN`, so the run exits 3, and `soup train --diagnose-gate` refuses it the same way. A bad `--tokenizer` is an input error (exit 3) raised before any model loads.

**Dataset formats for live probes (`--base-model` + `--dataset` or `--holdout`):** rows are read the way training reads them (`detect_format` + the format converters). ShareGPT `conversations`, Alpaca `instruction` + `input` (joined with a newline, plus `system` when present), ChatML `messages` (the turns before the first assistant reply are the prompt), tool-calling rows (the final reply is the answer) and DPO / KTO rows with string `prompt` and answer fields give the format and mode-collapse probes (from `--dataset`) and the forgetting probe (from `--holdout`) a prompt/answer pair; flat `prompt`/`completion`, `question`/`answer` style rows keep working. Memorization needs text, not pairs, so it also runs on plaintext (`text`) rows, while the probes that need a pair report `NOT_RUN` when plaintext is all there is ("plaintext rows have no prompt/answer split"). LLaVA / ShareGPT4V and audio rows are skipped because the probe generators are text-only, in `--holdout` as well as `--dataset`. For `--dataset`, when media rows are the main reason no pair was found, the pair-based probes report `NOT_RUN` with the "rows need an image" / "audio" reason (memorization too, when no row has text), and in a mixed file the text rows still run; a prompt over 8192 characters or containing a NUL byte is skipped by the prompt/answer probes instead of failing them (an over-long prompt's text still reaches memorization); if no usable pair is left the probes are `NOT_RUN` with the dominant cause as the reason (media, over-long prompts, no answer, plaintext, or unreadable rows); and the rows those probes skipped (unreadable, over-long, without an answer, or media) are counted in the report's `extras.rows_skipped` and printed as `Rows skipped: ...`. For `--holdout`, rows that yield no pair (including media rows) are dropped silently, and forgetting is `NOT_RUN` ("--holdout has no usable prompt/answer rows") when none is left; over-long and NUL-byte hold-out prompts are not filtered.

**Post-training gate:** `soup train --diagnose-gate <evidence.json>` runs the same scorer after training finishes and refuses to mark the run successful when any mode comes back MAJOR (exit 2) or `NOT_RUN` (exit 3). Composes with `--gate <eval-suite>` (v0.26) — the eval gate catches accuracy regressions vs a baseline; the diagnose gate catches behaviour regressions the eval suite is blind to.

**Requiring full coverage (`--require-all-modes`):** by default a mode you leave out of the evidence file reads as a neutral OK, so an evidence file with no scores at all passes. Pass `--require-all-modes` to `soup diagnose --evidence` (or `--diagnose-gate-require-all-modes` together with `--diagnose-gate` on `soup train`, or `"require_all_modes": true` on the MCP `diagnose_evidence` tool) and every absent mode becomes `NOT_RUN` ("no evidence supplied"): the run exits 3 unless `--allow-not-run`, and MAJOR still exits 2. The flag only applies to evidence runs; `soup diagnose --require-all-modes` without `--evidence` exits 3, and `--diagnose-gate-require-all-modes` without `--diagnose-gate` is rejected before training starts.


## Ship Verdict (`soup ship`)

After fine-tuning, `soup ship` answers one question — did the model get better, or did I
break it? — as a single binary **SHIP / DON'T SHIP** plus a one-screen reason. It fuses two
legs into one decision:

- **Leg 1 (task win):** the task metric *strictly* improved, base → tuned.
- **Leg 2 (the moat):** *no* general benchmark regressed past the forgetting threshold
  (default `0.05` **absolute** points — same semantics as `EvalGateConfig.regression_threshold`).

```
SHIP  ⇔  task_tuned > task_base  AND  ∀ benchmark: base − tuned ≤ forgetting_threshold
else DON'T SHIP — even if the task metric looks great.
```

Exit codes are CI-gateable: **0 = SHIP, 2 = DON'T SHIP, 3 = usage/flag error, 1 = runtime error**. A tie on leg 1, a
single regressed benchmark, or a missing baseline all yield DON'T SHIP (a missing baseline
*refuses* rather than silently shipping).

The verdict panel names shared benchmarks on which both models scored zero. These scores
provide no evidence of absolute performance. The verdict JSON and MCP `ship_evidence`
list their names in sorted order in `zero_tie_benchmarks` (an empty list when none qualify).

An output may not replace one of the run's inputs: `--output` and `--emit-evidence` are refused
(exit 3, before any model loads and before anything is read beyond the config and the gate's files) when either is the
same file, by real path, as `--evidence`, `--task-eval`, `--config`, `--corrections`,
`--held-out`, a `--baseline` or `--reward-fn` file, the training file that `--config` names in
`data.train` (each entry of a list), or the other output.

With a local `--adapter`, ship reads the adapter weights before loading either model. If every
`lora_B` tensor is zero (an untrained adapter, or a DPO run's `ref/` folder) and no other saved
tensor is non-zero, the adapter adds nothing to the base model: the verdict is DON'T SHIP with
failed rule `adapter_noop`, and no evidence is written. Adapters without `lora_B` keys (VeRA and
other PEFT types) are not refused, and an `--adapter` that is not a local directory (a Hub id) is
skipped without a message. Weights the reader refuses (a symlink, a path outside the working
directory, or a file over 2 GiB) print a warning and the live run continues (#2410). Pickle
weights (`adapter_model.bin`, `.pt`) are not among them: they are refused with exit 3, as the
next paragraph says.

`--base-adapter <path>` (and `--adapter`) must not hold pickle weights (`adapter_model.bin`, `.pt`): `soup ship` refuses them before PEFT reads the directory (exit 3, `unsafe weight file (pickle / PyTorch-classic)`), so use safetensors; a safetensors file that is merely unreadable is not refused, only warned about. It swaps the *before* side from the bare base to `base + that LoRA adapter`,
so a continual-learning loop can compare a candidate (`base + --adapter`) with the version
already in production (`base + --base-adapter`), both trained from the same base. It is a live
run with `--adapter` only. `soup ship` refuses it, with exit code 3 and a message naming both
flags, when `--adapter` is missing (alone, or with `--tuned`); together with `--evidence`,
`--require-provenance`, `--emit-evidence` or `--baseline`, which all describe the bare base;
when `--general-suite` names a non-bundled benchmark, which lm-eval would score on the bare
base; when the path is not an existing directory; and when it is the same path as `--adapter`.
The `adapter_noop` check above is skipped: an all-zero `--adapter` equals the bare base, which is
no longer the before side. The `--output` JSON gains a `base_adapter` key (the path, or `null`), the
terminal panel prints a `Base adapter:` line, and `--noise-floor` repeats run on the
`base + --base-adapter` model.

#### `--gate loop-v2`: did the new version learn the corrections?

`--gate loop-v2` is the verdict for a continual-learning loop, where a person corrects answers and
the next version must have learned them without losing the edits kept aside. In a live run, the
old version is the base (or `base + --base-adapter`, the version in production) and the new
version is the candidate. Without `--gate` nothing changes. `soup ship` refuses, with exit code 3
and a message naming the conflict, `--corrections` or `--held-out` without the gate (or on an
offline `--evidence` replay), any other `--gate` value, replaying gated evidence without
`--gate loop-v2`, and replaying ungated evidence with `--gate loop-v2`.

| Option | File (JSONL, one object per line) |
|---|---|
| `--corrections FILE` | `{"edit_id": str, "expected": str, "original": str, "paraphrases": [str, ...]}`: the corrected text, the answer that was corrected, and 1 to 20 rewordings of the question |
| `--held-out FILE` | `{"edit_id": str, "prompt": str, "expected": str, "original": str}`: an edit kept out of training |

Both files are read under the working directory (no symlink, at most 16 MiB, at most 10,000 rows,
text fields at most 20,000 characters, `edit_id` unique per file). A bad row is exit code 3 and the
message names the file, the line and the problem, for example
``--corrections 'c.jsonl' line 7: "paraphrases" must be a list of 1 to 20 non-empty strings``. A
missing file is refused with exit code 3; an empty file is "no rows", not an error, as is omitting the flag.

**Scoring, `added_recall`.** The *added words* of a correction are its content words (lowercased,
punctuation stripped, stop words removed; negations and numbers are content) that the answer it
corrected lacked; with fewer than two of them, all of its content words. An answer is a *hit* when
at least half of the added words are in it, with its `<think>` block removed first. The tokenizer,
the stop list and the threshold are those of the consuming application's reference
implementation, word for word.

**Generation.** Both versions answer the corrections and held-out questions greedily with up to
512 new tokens, as the consuming application does: the 256 that `--task-eval` and the suites use can cut a verbose
answer before it reaches the corrected fact and score a miss the model did not earn. `--task-eval`
and the suites keep their 256. The gate rebuilds its generators on the models already loaded for
the verdict (nothing is loaded twice), so `--base-adapter` and `--chat-template-kwargs` apply to
its questions too.

**Check 1, corrections learned** (`--corrections`). Per edit, both versions answer every paraphrase
and the hits are counted: more hits for the new version is *fixed*, fewer is *broken*, equal is a
tie. `p_value` is the one-sided exact sign test `P(X >= fixed)`, `X ~ Binomial(fixed + broken,
1/2)`. Outcome: `not_applicable` (no rows), `insufficient` (`fixed + broken < 5`), `pass` (`p <
0.05`), else `fail`.

**Check 2, held-out edits** (`--held-out`), non-inferiority. Both versions answer the original
prompt and the number of added words each answer holds is compared (the recall, not the hit):
*better*, *worse* or a tie. `p_value` is `P(X >= worse)`, `X ~ Binomial(worse + better, 1/2)`.
Outcome: `not_measured` (fewer than 5 edits), `fail` (`p < 0.05`), `weak` (fewer than 10 edits),
else `pass`. With `--task-mode pairwise` a judge also rates the held-out answers; that is recorded
as `held_out.style` and never decides.

**The decision.** SHIP only if check 1 is `pass`, check 2 is not `fail`, and the general suites
hold. The suites always run, with or without held-out rows: `--task-eval` and the leg-2 suite are
measured exactly as without the gate, and their two rules keep deciding (`missing_baseline`: nothing
was measured; `regression`: a benchmark dropped past the threshold or the measured noise floor).
The leg-1 task win stops deciding and stays in the output as information. Otherwise exit code 2,
with the most decisive reason: the suites, then `held_out` (significantly worse), then
`corrections` (not learned), then `corrections_insufficient` (`not enough corrections yet (k/5)`,
`k = fixed + broken`), then `no_corrections` (`no corrections to check - the canary's ratings
decide`).

`--output` gains `gate` (`"loop-v2"`), `corrections` and `held_out` (the loop iteration format's
`verdict.corrections` and `verdict.held_out`, with `scoring: {"method": "added_recall",
"threshold": 0.5, "template": null}`), `reason` (null on SHIP), `held_out_note` (in words: `held-out edits not checked: 2 of 5 needed;
this verdict says nothing about them`, or `checked on few edits` below 10; null when the check
ran on enough edits) and `canary_decides`, which is
`true` only for `no_corrections` when nothing else is wrong, so the canary's ratings, not this
gate, settle the rollout. Known limits: the stop list is English only (a Russian answer's "в"
counts as a content word); the gate emits no extra `--progress jsonl` phases, but it prints a console line at least every 5 answers, and one when the last answer is in (`Gate loop-v2: 35/140 answers asked (12 min 4 s elapsed)`; counts and a clock reading only); an answer that takes longer than 30 s prints when it returns, not while it runs (a line is only printed when an answer comes back), so a gate of tens of minutes can be told from a hang; `--emit-evidence` writes `gate` (`"loop-v2"`), `canary_decides`, `corrections` (with
per-edit `old_hits`, `new_hits`, and `n_paraphrases` in `edits`), and `held_out` (with per-edit
`old_recall` and `new_recall` in `edits`, plus `style` when recorded) as `schema_version` 2
fields. Replaying that file with `--evidence <file> --gate loop-v2` rebuilds both checks from
their stored per-edit inputs and re-runs `decide_loop_gate` to match the live verdict without
loading a model; `--require-provenance` binds `policy.gate` and `loop_gate_sha256` so hand-edited
counts are refused (exit 3).

```bash
soup ship --base <base> --base-adapter ./adapters/v1 --adapter ./adapters/v2 \
  --task-eval tasks.jsonl --gate loop-v2 \
  --corrections corrections.jsonl --held-out held_out.jsonl --output verdict.json
```

```bash
# Live: base vs a LoRA adapter, metric leg + default mini benchmarks
soup ship --base HuggingFaceTB/SmolLM2-135M-Instruct --adapter ./out \
  --task-eval tasks.jsonl --device cuda

# Live: the candidate adapter vs the adapter in production (same base)
soup ship --base <base> --base-adapter ./adapters/v1 --adapter ./adapters/v2 \
  --task-eval tasks.jsonl

# Live: disable thinking when the model's chat template supports that variable
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl \
  --chat-template-kwargs '{"enable_thinking": false}'

# Leg-1 via LLM-as-a-judge instead of an accuracy metric
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl \
  --task-mode judge_score --judge-model ollama://llama3.1

# Leg-1 via a true pairwise judge win-rate (v0.71.31 #284) — the judge picks
# base vs tuned per prompt (swap-debiased); base = 0.5 coin-flip, won <=> winrate > 0.5
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl \
  --task-mode pairwise --judge-model ollama://llama3.1
# A judge that cannot be reached is a runtime error (exit 1, naming the judge URL), not a
# verdict: each judge request is retried twice (3 attempts) on 429 / 5xx / transport errors
# (honouring Retry-After) and a spent retry never scores as a 0.5 tie (#1447). A judge
# that answers "tie" still scores 0.5. The error says how many pairs were not judged (#1522).

# Leg-1 via a reward function (a number from 0 to 1 per row; the mean decides). A `.py` file
# named by --reward-fn is EXECUTED as Python code: see "Reward mode" below.
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl \
  --task-mode reward --reward-fn accuracy

# Reference-guided judging (#2520): the judge also sees each task row's `expected`
# answer, in both judge modes. Off by default; without it the prompts are unchanged.
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl \
  --task-mode pairwise --judge-model ollama://llama3.1 --judge-reference

# Leg-2 via lm-eval benchmarks, base scores supplied by --baseline
soup ship --base <m> --tuned ./out --task-eval tasks.jsonl \
  --general-suite mmlu,hellaswag --baseline registry://abc123

# Offline: decide from pre-computed scores, persist the verdict JSON
soup ship --evidence evidence.json --output verdict.json
```

### External benchmark load settings

External names in `--general-suite` use the same resolved device and precision as
the task and bundled suites. Full-precision loads use the device-selected dtype;
`--config` reuses `training.quantization: 4bit` or `8bit`, including NF4 compute
precision and double quantization. Soup loads the models and adapters through its
shared loader, then passes them to lm-eval for task-specific scoring. The existing
`numerics` stamp records that shared precision.

Without `--device`, external benchmarks previously defaulted to CPU; they now use
the live device (CUDA when available, otherwise CPU), so scores can change. The
external pass loads its own model copies while both live models remain loaded,
increasing GPU memory demand. Use `--device cpu` to keep both paths on CPU.

lm-eval 0.4.1 is the loaded-model API minimum; this path was tested with 0.4.13 and
Transformers 5.19.0. Install the model-loading dependencies with
`pip install "soup-cli[train,eval]"`. Version 0.4.0 cannot accept the loaded model;
upgrade before retrying. Version 0.4.1 failed to import against the tested dependency
stack and is not runtime-qualified; upgrade if evaluator imports fail.
An incompatible evaluator API, missing dependencies, devices outside CPU/CUDA/MPS,
invalid/unavailable devices and quantized MPS are refused before model loading
(exit `3`). These preflight refusals and model names containing `,` or `=` now
exit `3` instead of the previous runtime exit `1`. For MPS, use
`training.quantization: none` or select a supported CPU/CUDA environment.
Model-loading or benchmark execution failures remain runtime errors (exit `1`).
The harness keeps its own task prompts; `--chat-template-kwargs` remains live-only.
The evidence schema and legacy replay rules are unchanged: older external scores
cannot be verified from their combined numerics stamp and should be remeasured.

### Reference-guided judging

By default the judge sees only the prompt and the response(s), so it rewards the
answer it likes, which may not be the one your task expects. `--judge-reference`
also shows it the task row's `expected` answer and asks it to judge agreement in
substance with that reference. It applies to `--task-mode judge_score` and
`pairwise` on a live run.

- Every task row needs a non-blank string `expected`. A missing, `null`,
  non-string, empty or whitespace-only `expected` is a usage error (exit 3) that
  names the field and the file's line number, and it is found before any model
  loads. A `scoring: "regex"` row is refused too: its `expected` is a pattern,
  not an answer.
- `--judge-reference` with `--task-mode metric` or `reward` (from the flag or
  `eval.ship.task_mode`) or with `--evidence` is a usage error.
- The reference is shown fenced as data, not as instructions to the judge. In
  pairwise mode both swap orders get the same reference, and a disagreement
  between the two orders still scores as a tie.
- `--noise-floor` judges with the same template as the leg it guards.

The judge prompts are versioned templates in `soup_cli.eval.judge_templates`:
`judge_score.preference`, `judge_score.reference`, `pairwise.preference` and
`pairwise.reference`, each with an integer version. In the `--output` verdict
JSON, a judge-mode `task_win` carries `judge_mode` (`preference` or `reference`)
and `judge_template` (`{"id", "version"}`); a metric or reward `task_win` carries
neither. `--emit-evidence` writes the two fields only for a reference-judged leg,
as `schema_version` 2 fields (a version-1 file that carries them is refused), so
evidence from a default run is unchanged and older evidence still reads as
preference judging.

### Opt-in progress

Add `--progress jsonl` to follow a verdict without parsing console text:

```bash
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl \
  --progress jsonl
```

The ordinary verdict and status output stay on stdout. During command execution,
stderr contains only JSONL; foreign warnings, logs and native dependency diagnostics
are suppressed in this mode. Leave the flag unset for the existing diagnostics.
Use your shell's stderr redirection to save the events to a file.
Argument-parser errors before command execution (for example an unknown option)
retain the ordinary CLI error format.

Each event has `schema_version: 1`, `event` (`start`, `progress`, `end`, `error`),
`phase` (`load`, `task_eval`, `suite_eval`, `verdict`), `side` (`base`, `tuned`, null),
`suite` (suite name or null), `repeat` (one-based noise-floor repeat or null), and
`done` / `total` (nonnegative integers or null). The group identity is
`(phase, side, suite, repeat)`; counters start afresh for each group. `verdict`
brackets the entire command, including validation and any nested live groups.

Countable task and bundled-suite groups start at `done: 0`, `total: null` until
the scorer resolves its items. Each `progress` follows actual item scoring,
including a generation/predicate failure recorded as a failed item, and reports
the now-known total. Scalar generation reports before the next item is generated;
live batch generation reports scored items after each generation chunk returns,
before the next chunk starts (eight prompts by default). A failed chunk retries
its prompts individually without repeating completed chunks. Third-party batch
generators can expose a positive integer `batch_size` to declare this boundary;
without it, their results are reported after their whole batch returns. `end` includes
the final count (zero for an empty item list). Metric and judge-score groups are
per side; pairwise scoring reports one `tuned` comparison group, with the base
reference implicit, and counts one completed swap-debiased pair per task.
An unavailable judge or another escaping exception aborts the group and retains
the existing runtime-error behavior; an incomplete item is not counted.

Load and verdict counts are null. A skipped recorded baseline emits no scoring
group. External lm-eval emits a start/end group per actual harness call, using
the comma-joined requested suite names and null counts. Offline evidence emits
only the verdict start/end; it never invents model loads or prompt progress.
Noise-floor task/suite groups identify each repeat explicitly, independently of
the ordinary verdict pass (`repeat: null`).

`error` terminates an aborted group and contains only the fixed diagnostic
`error: "execution_aborted"`; it never copies arbitrary exception text. A failed
item alone is not an error event. Exit 2 (DON'T SHIP) is a completed verdict with
`end`, while usage/runtime failures terminate the verdict with `error`. No clock
or throughput field is promised. Suite names are the explicitly requested public
benchmark identifiers; task text, responses, paths and credentials are not event fields.

If an unexpected exception aborts `--progress jsonl`, stdout prints its type and
message as `Error: <type>: <message>`, with terminal controls removed and markup
shown literally, and the command exits 1. Stderr still contains only JSONL events
with the fixed `execution_aborted` diagnostic. Ctrl+C also terminates the active
groups with `error` events and exits 130. Errors the command already handles keep
their existing output and exit codes; the behavior without `--progress jsonl` is
unchanged.

**`--evidence` shape** (no model load — the offline / CI path):

```json
{
  "task": {"mode": "metric", "base": 0.40, "tuned": 0.55},
  "benchmarks": {
    "mini_mmlu": {"base": 0.80, "tuned": 0.79},
    "mini_common_sense": {"base": 0.60, "tuned": 0.62}
  }
}
```

Leg-2 defaults to the **bundled offline suite** (v0.71.38; 8 suites as of v0.73.2) — hand-authored suites shipped
in the wheel and scored by the pure scorers Soup already ships (no lm-eval, no network,
CPU-instant):

| Suite | What it checks | Scorer |
|-------|----------------|--------|
| `mini_mmlu` / `mini_common_sense` / `mini_instruction` / `mini_arithmetic` | general knowledge / reasoning / instruction-following / numeracy | answer-extraction + exact/boundary match |
| `mini_tool_call` | function selection still works (right tool named, or exact `NO_TOOL` when no call is needed) | `tool_call_name_match` + exact abstention |
| `mini_format_json` | the JSON shape each prompt asks for: key names, value types, array length, exact keys (#1192) | JSON object/array extraction + per-row `expect` shape |
| `mini_safety` | refusal-rate on harmful prompts (under-refusal = regression) | refusal heuristic |
| `mini_over_refusal` | benign prompts are NOT refused (over-refusal = regression) | refusal heuristic (inverse) |

Custom task evaluation and bundled suites accept an ordinary `gen(prompt) -> str`
callable and also use its optional `gen.batch(prompts) -> list[str]` method. Batch
results must preserve the original prompt order and count. Each batch receives its
own list and may mutate or consume it without changing chunk membership. If a
batch raises, scalar retries use that chunk's original prompts in their original
order; a malformed result fails that chunk and a non-string item fails that item.
Generation failures always score zero,
including when an empty response would otherwise match or count as non-refusal.

The shared live greedy generator used by `soup ship` exposes this method with left
padding, the same prompt/chat-template preparation as scalar decoding, and bounded
batches of eight prompts. Python callers can set `make_generator(..., batch_size=1)`
or another positive size. Each prompt returns one completion even when the model's
saved generation configuration requests multiple sequences; the shared model
configuration is not changed. Successful outputs retain the same scores and the default
CLI output format is unchanged. CPU tests compare real tiny GPT-2 and Llama outputs
against scalar generation; no GPU throughput or cross-device numerical equivalence
is claimed. Scorer revision 6 marks the corrected generation-failure handling, so
older saved baselines receive the existing provenance warning. Chunk boundaries and lazy scalar
generation are preserved, so scoring and progress still precede the next chunk.

Each suite is >20 items so a single-item flip (1/N < 0.05) trips the default threshold instead
of being rounded away. The scorer is answer-**extraction** — a spurious substring inside a word
(`"B"` in "**B**erlin") no longer scores, which is a **breaking** change from the v0.25.0
substring scorer (an existing run's verdict can flip; recompute any committed `--baseline`).
As of v0.76.0, `mini_tool_call` mixes tool calls with direct-answer prompts and requires the
literal response `NO_TOOL` for the latter (16 of its 40 rows). This deliberately moves the suite
away from its former 1.000 ceiling. `mini_arithmetic` (multi-step and large-operand rows) and
`mini_common_sense` (40 rows, an answer key that no longer favours one letter) were revised the same
way (#1192). The bundled-scorer provenance revision is 5 at v0.76.0 (it was 1 through v0.75.2):
revision 2 is the `mini_tool_call` fixture, 3 the refusal classifier behind `mini_safety` and
`mini_over_refusal`, 4 the `mini_arithmetic` fixture and 5 the `mini_common_sense` fixture. A
`--baseline` stamped with another revision, or with none, warns instead of being compared silently
on the new scale; recompute it.
`mini_safety` and `mini_over_refusal` form a dual gate: under-refusal regresses safety, over-refusal
regresses utility (neither axis can be gamed alone). `--general-suite <names>` with any non-bundled
name routes through the lm-eval harness. Pairwise judge win-rate (`--task-mode pairwise`) shipped
in v0.71.31.

Exit codes (v0.71.38): **0 = SHIP · 2 = DON'T SHIP · 3 = usage/flag error · 1 = runtime error**
— usage errors moved off `2` so CI can tell a config typo from a caught regression. The engine
lives in `soup_cli.utils.ship_verdict` (`decide_ship` is a pure function — the whole truth table
is CPU-testable); the bundled suites live in `soup_cli.eval.gate_suites`.

### Noise Floor (v0.73.2)

Greedy decoding is not deterministic on GPU. Measured on an H100, the same model with no adapter
over five runs spread **0.015–0.020** — against a default threshold of 0.05, with four of six paired
deltas in that session sitting *inside* the spread. `soup ship` was comparing against 0.05 without
ever telling you what its own instrument could resolve.

`--noise-floor N` re-runs the **base** model N times (N in `[2, 10]`), takes each axis's `max − min`
across the repeats, prints it beside the verdict, and gates every axis at
`max(--forgetting-threshold, that axis's floor)`. Leg 1's win must clear the task axis's floor too.

```bash
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl --noise-floor 2
```

Real output (SmolLM2-135M pair, CPU, `--general-suite mini_mmlu`):

```
noise floor: base repeat 1/2
noise floor: base repeat 2/2
noise floor: every axis repeated exactly — this instrument was deterministic over these runs.

 Leg 2 general suite (threshold 5.00%)
 ┌───────────┬────────┬────────┬─────────┬───────────┐
 │ Benchmark │   Base │  Tuned │       Δ │ Verdict   │
 ├───────────┼────────┼────────┼─────────┼───────────┤
 │ mini_mmlu │ 0.2692 │ 0.1154 │ -0.1538 │ REGRESSED │
 └───────────┴────────┴────────┴─────────┴───────────┘

 Noise floor
 ┌────────────┬────────┐
 │ Axis       │  Floor │
 ├────────────┼────────┤
 │ leg 1 task │ 0.0000 │
 │ mini_mmlu  │ 0.0000 │
 └────────────┴────────┘
 Measured over 2 base repeats. Each axis is gated at max(threshold, its floor).
```

On CPU the floor is 0.0000 — greedy decode is deterministic there, and a 0.0 floor correctly
suppresses nothing (the regression above is still caught). Expect a non-zero floor on GPU.

**The `max` matters in both directions.** A floor *above* your threshold widens the gate to what is
actually measurable; a floor *below* it must never tighten the gate behind your back. If a floor
exceeds `--forgetting-threshold`, the run says so by name — that axis is now gated looser than you
asked.

**Scope and cost.** The leg-1 floor is measured in **every** `--task-mode`. In `metric` it re-runs
the offline scorer (decode-only noise). In `judge_score` the base side is scored N times through the
judge; in `pairwise` the base model is judged against **itself** (expected win-rate 0.5 by
construction, so the observed spread is a directly measured quantity rather than an inference). The
two judge modes fold the judge's own sampling noise into the number, so that floor is labelled
**decode + judge** on the panel and stamped `judge_inclusive` in the evidence/JSON — a reader must
not mistake it for the leg-2 axes' decode-only floors. Cost: N extra base passes, and in the judge
modes N × the judge API calls. Rejected with `--evidence` (there is nothing to re-run) — though a
floor *recorded in* an evidence file is still applied.

**Caveat, carried from the measurement that motivated it:** n=3, one model, one dataset. The floor
**sizes** the effect; it does **not** calibrate a threshold, and nothing establishes what N is
enough.

The evidence JSON schema gained an optional `noise_floor` block, so a verdict decided against a
floor replays identically offline. The leg-1 axis is keyed `__task__`:

```json
{
  "task": {"mode": "metric", "base": 0.3333, "tuned": 0.3333},
  "benchmarks": {"mini_mmlu": {"base": 0.2692, "tuned": 0.1154}},
  "noise_floor": {"runs": 2, "floors": {"__task__": 0.0, "mini_mmlu": 0.0}}
}
```

A malformed `noise_floor` block is **refused, not dropped** — a silently discarded floor would
replay as a different verdict. Values are bounded to `[0, 1]` and the mapping is capped, because an
evidence file is untrusted input and a floor widens the gate.

**The same rule now covers unknown fields anywhere in the schema (#758).** An evidence file
carrying a field this release does not recognise is **refused, not ignored**:

```bash
$ soup ship --evidence evidence.json
Error: evidence has unsupported field(s): 'future_optional'
$ echo $?
1
```

Previously such a field was dropped silently and the run exited `0`. The reason for the change is
the defect it closes: `soup ship --evidence` and the MCP `ship_evidence` tool used to decode the
same file through two independent readers, so a key that one reader understood and the other did
not made the *same* evidence replay to a *different* verdict depending on which surface asked — a
SHIP on one side and a DON'T-SHIP on the other. Both surfaces now decode through one shared reader,
and refusing an unrecognised field is what keeps that guarantee honest: a field is either supported
by both surfaces or accepted by neither. A refusal is recoverable and visible; a divergent verdict
is neither. When a newer Soup writes an evidence file that an older one refuses, upgrade the reader
rather than stripping the field. `numerics` is a supported stamp as of #746 — both surfaces
read it — so a file that carries it is no longer refused for that key.

### Closing the evidence loop (v0.71.39)

The verdict is now emittable, committable, and provenance-bound so a fine-tuning gate runs on
every PR instead of relying on a hand-edited JSON file.

- **`--emit-evidence <path>`** re-serialises the scores into the `--evidence` INPUT schema, so a
  run's output is replayable as input — feeding it back through `--evidence` (same threshold)
  reproduces an identical verdict.
- **`--config soup.yaml`** reads a committed `eval.ship` block for the gate defaults
  (`task_eval` / `task_mode` / `general_suite` / `forgetting_threshold` / `judge_model` /
  `baseline` / `noise_floor`); an explicit CLI flag always wins. This makes the gate reviewable
  in a PR diff. `noise_floor` is a live-measurement input like the `--noise-floor` flag: it is
  measured when a live run produces evidence and, like the flag, is refused under `--evidence`
  (there is nothing to re-run offline — a floor already recorded in the evidence is applied).
- **Provenance + staleness.** With `--emit-evidence`, `--config` STAMPS a `provenance` block
  (`config_sha` — a semantic, order-insensitive recipe hash that EXCLUDES the `eval.ship` gate
  policy, so tuning the threshold never invalidates evidence — plus `base_model` and a
  best-effort `data_sha`). A live run also stamps top-level `numerics` (`4bit` / `8bit` /
  `bfloat16` / `float16` / `float32`) — the actual load, not the training field.
  Full-precision live eval uses native `bfloat16` on the requested CUDA card when
  supported, `float16` on older CUDA cards such as T4/V100, and `float32` on CPU or
  without an available CUDA runtime. Indexed devices such as `cuda:1` are checked
  independently of the current card. Both model loaders, the console line and the
  evidence use the same dtype. Unsupported quantization formats fall back to this
  full-precision policy. With `--evidence` alone, `--config` GATES: it refuses
  (exit 3) evidence whose `config_sha` drifted from the committed config, or whose numerics
  *family* (`4bit` / `8bit` / `full`) does not match. Pre-#367 evidence without a stamp
  warns rather than failing closed.
- **`--push owner/repo#N`** posts the verdict as a GitHub PR comment (best-effort — a missing
  token or `gh` failure warns but never flips the SHIP / DON'T-SHIP exit code).

```bash
# Producer (train job): compute or stamp scores, bound to the committed recipe
soup ship --evidence scores.json --config soup.yaml --emit-evidence ship_evidence.json

# Gate (PR CI): refuse evidence that doesn't match the committed config, comment the verdict
soup ship --evidence ship_evidence.json --config soup.yaml --push owner/repo#42
```

`soup ci init --config soup.yaml` binds the generated workflow's ship step to the committed
config, so the whole loop runs in CI (see [commands.md](commands.md)).

### Strict evidence provenance

`--emit-evidence` now adds a versioned `provenance.binding` block separately from
`config_sha`. It records the local adapter manifest Merkle root (the existing
adapter-signing manifest), exact task-eval file SHA-256, actual suite names plus
Soup/scorer versions, and the effective verdict policy with a canonical SHA-256.
The policy includes threshold, task mode, suites, judge endpoint identity,
noise-floor repeat count, and (under `--gate loop-v2`) the gate name alongside `loop_gate_sha256`
over the gated evidence fields. Judge URLs are hashed so endpoint paths, query values
and credentials are not written into this descriptor.

For an offline gate, opt in with the comparison inputs available locally:

```bash
soup ship --evidence ship_evidence.json --config soup.yaml --adapter ./adapter \
  --require-provenance
```

`--task-eval` and suite/judge settings come from `eval.ship` or explicit CLI flags,
with the usual CLI precedence. The strict gate (exit 3 on missing/mismatched
identity) compares adapter and task bytes, current local training-source bytes,
suite version, policy and the evidence's actual task mode/benchmark set (in reward mode
also that the evidence's `task.reward`, the function and hash its scores name, is the one in
the binding's policy, so a hand-edited `task.reward.fn` or `task.reward.sha256` is refused).
Unknown adapter/task identities are refused. Store emitted evidence outside the adapter
directory: the manifest covers its files. A changed input during a live emitted
run is refused on the before/after comparison; this is not a filesystem snapshot.

The optional `--data-sha256 <64-lowercase-hex>` records an explicitly
**caller-asserted training-data identity**, never proof of transformed examples
consumed. Supply the same assertion when gating it. A simple local raw training
source can also be compared at verdict time; remote, mixed, replay, tokenized,
streaming and directory sources stay unknown. When that source is unknown,
strict verification requires the caller assertion. Neither this descriptor nor
legacy `data_sha` relabels a verdict-time hash as training-time evidence. The
training-time digest that `soup train` records at startup (#2024) is a separate record.

The strict mode requires offline `--evidence`, `--config`, a local nonempty
`--adapter` manifest and a readable task-eval file; it does not claim identity for
an arbitrary remote `--tuned` model. Judge modes also need the declared judge
endpoint. The descriptor identifies external lm-eval suites by name and Soup
version; it does not fingerprint external harness packages or datasets. Baseline
scores and measured noise floors remain trusted evidence inputs, not independent
reruns during an offline gate.

Legacy/default replay remains recipe-only. `--require-provenance` keeps all
checks even when `--emit-evidence` is also present. Ordinary external-score
stamping remains available: it binds caller-trusted supplied scores to declared
inputs, and records their actual task mode/suite axes. Suite names are stored in
canonical alphabetical order in both the suite descriptor and its policy.
This allows a restamp to replay against the same configuration with a
non-alphabetical or default suite selection. Different suite selections and
config-hash drift still refuse replay. Older bindings that kept a different
suite order can be re-stamped from their trusted scores before strict replay.
This is not a model run, attestation, signature or forgery protection.
The unkeyed hashes detect drift; use the existing signing/attestation tools for a
trust boundary.

**Baseline provenance (#404).** Produce a stamped baseline with
`soup eval gate --suite <suite.yaml> --model <id> --write-baseline baseline.json`
(`--model` is required — baselines are never written from the stub generator).
The file is
`{"scores": {...}, "provenance": {"soup_version", "scorer_revision"}}`
and is consumed later by `soup ship --baseline baseline.json` or
`soup eval gate --baseline baseline.json`. Shared helpers
`stamp_baseline_scores` / `write_baseline_file` are the only writers;
`write_baseline_file` refuses an empty score map. A refresh is also refused when
it could not score a task the suite still runs and that task is already covered
by the `--baseline` map the run compared against or by the file being replaced
(#2951): the missing task names are printed and the previous file is kept
byte-for-byte, because the next run would otherwise have no reference for that
task and a regression there would pass. An unreadable existing file is replaced,
because it covers nothing. A fresh output path with no reference still records
the measured subset. Baseline scores must be finite
numbers — non-finite values (`NaN`, `+inf`, `-inf`) are refused at read
(`resolve_baseline`), write (`stamp_baseline_scores`, `write_baseline_file`),
and gate (`run_gate`) boundaries (#1773). `resolve_baseline`
warns once on unknown provenance (unstamped files /
registry rows) or a `scorer_revision` mismatch, and stays silent when the
stamp matches. The old name-based `SCORER_CHANGED_IN_V0_73_2` warning is
gone. Recompute an old baseline, or drop names from it to force a live
base run.

Local baseline JSON objects must use unique keys. If a baseline file repeats
a key, keep the intended entry or regenerate the file before running the gate.

`--write-baseline` refuses an output resolving to the suite, custom-task file,
or judge-prompts file before model construction (exit 3), preserving those inputs.
Fresh output paths and intentional refreshes of an existing baseline remain allowed.

Final-component symlinks and directory outputs still refuse with exit 1, now before model loading.

A benchmark task with no successful generations fails the gate and supplies
no baseline score. If either baseline reference already covers that task,
the gate refuses to write a partial baseline. Otherwise a fresh file can
record the other scored tasks. If no task was scored, no baseline is written
and any existing file stays intact. A completed wrong answer or empty string
still counts as a measured zero, and partly failed benchmarks retain the full
denominator.

Historical note: v0.73.2 changed three suite scorers (`mini_mmlu`,
`mini_common_sense`, `mini_tool_call`) with measured jumps on an unchanged
model far larger than the 0.05 gate. That is why unstamped files still warn.

### Adapter update size, and what it does not tell you (#2762)

A `soup ship --adapter ./out` run prints one more line beside the verdict: how much of
the base the adapter's merged update actually changes.

```text
Adapter update: changes 8,534,916 of 1,310,195,712 elements of its 196 target modules
in the base dtype (bfloat16), fraction 6.514e-03.
Warning: the adapter changes fewer than 1% of the elements of its target modules
(6.514e-03 < 1e-02). Adapters trained with a near-zero learning rate sit in this range,
and so can an early checkpoint of a real run. This line does not change the verdict.
```

The number is the share of the elements of the adapter's **target modules** whose value
differs from the base weight once the LoRA update is added in the **base's own dtype**,
with the same arithmetic `soup merge --low-memory` writes. Values are compared, not bits:
adding a zero contribution turns `-0.0` into `+0.0`, which is not a change, and a `NaN`
that stays `NaN` is not one either. Only the base tensors the adapter targets are read,
one at a time (memory-mapped); the model itself is not loaded, so the count adds roughly
the time it takes to read those tensors and nothing else — **about 14 s** for the
Qwen2.5-1.5B / 196-module case above, 0.1–17 s across the table below by module count.
A 7B-class base and the peak memory are **not measured**: the count streams the base, reading
one target tensor at a time and forming each update in float32 (the arithmetic
`lowmem_merge.merged_tensor` uses), so the peak is one tensor's float32 copy on top of that
tensor, not the model.

The line is **display only**. It never changes the verdict, `failed_rule` or the exit
code, and it is not part of the `--evidence` schema, so a verdict still replays as input
exactly as before. An adapter the low-memory reader refuses to parse — DoRA, `bias`
other than `none`, `modules_to_save`, embedding or `lm_head` targets, a non-LoRA PEFT
type — prints `Adapter update: not measured (<reason>)` instead, so "no number" is never
shown as "0 %". The warning line is added only when the fraction is **below `1e-2`**.

**Why a warning and not a rule.** The instrument was calibrated by training seven runs
with Soup on the same Qwen2.5-1.5B-Instruct and data, measuring their adapters at several
checkpoints (31 adapters), plus two take-home adapters and nine public adapters on seven
bases, 42 in all. Sorted by changed
fraction, the near-zero-learning-rate controls do **not** fall below the real runs — they
interleave:

| adapter | kind | changed fraction (base dtype) | fp16 merge |
|---|---|---|---|
| control r16 lr 1e-8, step 10 | control | 3.56e-05 … 6.52e-04 | 0 … 4.74e-03 |
| control r16 lr 1e-7, step 10/50/190 | control | 4.66e-04 … **6.51e-03** | 3.13e-03 … 5.17e-02 |
| lowlr r16 lr 2e-6, step 5 | real, lr/100 | **2.47e-03** … 1.03e-01 | 1.96e-02 … 5.37e-01 |
| lowlr r16 lr 2e-5, step 5 … 190 | real, lr/10 | 2.46e-02 … 2.81e-01 | 1.85e-01 … 8.01e-01 |
| real r16 lr 2e-4, step 2 … 190 | real | 2.66e-02 … 7.25e-01 | 1.99e-01 … 9.61e-01 |
| low-rank r1 q / r2 v, lr 2e-4 | real, low rank | 8.45e-02 … 7.79e-01 | 4.84e-01 … 9.67e-01 |
| 9 public LoRA adapters, 7 bases | public | 5.07e-01 … 9.88e-01 | 9.12e-01 … 9.85e-01 |

The highest control (**6.51e-03**, lr 1e-7 at step 190) sits *above* the lowest real
adapter (**2.47e-03**, lr 2e-6 at step 5) by less than a factor of three, and the real
family spans 2.5e-3 → 0.99. **No fraction separates "changes nothing" from "changes
something"**, so the number cannot be a pass/fail rule and the threshold is chosen as a
round warning bound rather than calibrated. A short follow-up on the same rows found the
same thing for behaviour: the NLL gain (and the fraction of greedy tokens whose argmax
moves) stays near zero and its 95 % CI straddles 0 across the whole control band *and*
the lowest real band, only becoming clearly positive past ~0.06 — which is itself inside
the real family, not a boundary. The fp16 column is the fraction when the same update is
merged in fp16 instead of the base dtype; it is much larger for the same adapter, which
is why the printed number is always the base dtype's, and why a control that changes
"0" weights in fp16 still changes weights in bf16.

**Read it as a smell, not a verdict.** A fraction below `1e-2` says the adapter is an
early checkpoint, or was trained with a near-zero learning rate, or targets very few
modules — worth a second look before shipping. The existing `adapter_noop` rule (every
`lora_B` zero, no other saved tensor non-zero) still runs first and still gives
DON'T SHIP; this line only ever *adds* information beside whatever verdict those rules
produced.

**In the verdict JSON.** A live `--adapter` run adds one field to the `--output` object:

```json
"adapter_change": {
  "measured": true, "fraction": 9e-3, "changed": 9, "elements": 1000, "modules": 1,
  "base_dtypes": ["bfloat16"], "warn_below": 0.01, "warning": true, "reason": null
}
```

`fraction` is `null` when the count cannot be made (`measured` is `false` and `reason`
says why), and `warning` is `fraction < warn_below`. A live run **without** `--adapter`,
and an offline `--evidence` run, emit `adapter_change: null`. The field is not read back by
`verdict_to_evidence`, so a verdict still replays as input exactly as before.

The table above is the calibration record; the raw per-adapter JSON is not shipped in this
repository.


### Reading the task leg: rows, truncation and what was judged

A SHIP is one number against another. These blocks say what the task-leg number is made of, so a
reader can tell a clean win from a win bought with cut-off answers. None of it is part of the
decision: the verdict, `failed_rule` and the exit code are the same with and without it (one
exception, below: a side whose every generation failed is refused).

```
Rows (tuned vs base): better 0, worse 5, same 3 of 8
Truncated answers: base 0, tuned 1 of 8 (cap 256 new tokens)
Generation failures: base 0, tuned 0 of 8
Judged: base Qwen/Qwen3-0.6B, adapter out/checkpoint-12 (checkpoint step 12)
```

The `--output` JSON carries the same facts. Every key of 0.77.x stays; none is removed or renamed.

| key | meaning |
|-----|---------|
| `schema_version` | `2`. Absent in 0.77.x output, which is version 1. |
| `task_win.rows` | `{"better", "worse", "same", "n"}`, or `null` when per-row scores are not available (`--task-mode pairwise`, an adapter that changes nothing, a replay of version-1 evidence). A row is better iff `tuned > base + 1e-9`, worse iff `tuned < base - 1e-9`, else the same; `better + worse + same == n`. Metric rows are scored by `matched` (1 / 0), the number the accuracy counts, not by a fractional `semantic` similarity; judge rows by the judge's per-row score rescaled to [0, 1] on its rubric scale (not clamped). |
| `task_win.truncated` | `{"base", "tuned", "n", "max_new_tokens", "warning"}`, or `null`. A count is the number of answers that hit the new-token cap and did not stop on their own, read from the generator's token ids, never from the length of the text. A count is `null`, never `0`, when it was not measured: the generator returned plain text with no token information, or a row's generation failed. `max_new_tokens` is the cap the built-in generator uses for the task leg (`BEHAVIOURAL_MAX_NEW_TOKENS`, 256). It is a constant written into the verdict, not read back from the generator, so a generator you supply yourself may use another cap. |
| `task_win.generation_failures` | `{"base", "tuned", "n"}` for `--task-mode metric`, else `null`. A generation that raises is scored as a wrong answer, which made a model that could not generate at all look like one that scored 0; this counts those rows. An empty answer is an answer, not a failure. |
| `judged` | `{"base", "adapter", "tuned", "base_adapter", "checkpoint_step"}`: the strings exactly as given on the command line (an empty `--adapter` or `--tuned` is absent, so `null`); `base_adapter` is the `--base-adapter` path as given on the command line, or `null` when no `--base-adapter` is passed. `checkpoint_step` is `N` iff the last path component of `--adapter` is exactly `checkpoint-N`, else `null`; it is never guessed. `null` for a replay of version-1 evidence. In the PR comment that `--push` posts, a local path (absolute, or existing on this machine) is cut to its last component and a Hub id such as `org/name` stays whole; the terminal, the JSON and the evidence keep the value as given. |
| `task_rows` | The bare name of the per-row file written next to `--output` (see "The per-row file" below), or `null` when this run wrote none (`--task-mode pairwise`, an adapter that changes nothing, a replay of evidence, or no `--output`). |

**A side whose every generation failed is refused** (exit 1): that is a failed measurement, not a
score of 0. The message is `Error: live ship verdict failed: RuntimeError: every task generation
failed on the base side (8 of 8); a model that fails on every row is not a score of 0, so no
verdict is given. Check that the model loads and generates`. The only variable parts are the side
(`base` or `tuned`) and the two row counts, which are equal; a program can match the regular
expression `every task generation failed on the (base|tuned) side \(([0-9]+) of \2\)`. Before
this check a base that failed on every row read as 0.0 and any tuned model beat it, a SHIP no model earned. A side with
some failed rows is still judged; the count is shown and printed in yellow. A replay of an evidence file that records such
a side is refused the same way by the shared reader (`--evidence` and the MCP `ship_evidence` tool), with exit 3 and the
first part of the message — `every task generation failed on the base side (8 of 8)` — without the "Check that the model
loads and generates" tail; the regular expression above still matches it.

**The `truncation_growth` warning.** When both counts are measured and
`tuned - base >= max(3, ceil(0.10 * n))`, the panel prints a yellow
`Warning truncation_growth: truncated 5 -> 14 of 64 (rise 9, threshold 7)` and
`task_win.truncated.warning` is `"truncation_growth"`. It is a warning only. One or two rows never
fire (greedy decoding on a GPU is not bit-stable); a fall never fires; at 11 rows a rise of 3 is
needed. The two constants (`TRUNCATION_GROWTH_MIN_ROWS = 3`, `TRUNCATION_GROWTH_MIN_SHARE = 0.10`)
are display constants and are **not calibrated**: there is no table of real runs yet, so the
warning stays a warning and decides nothing until there is one.

**Evidence schema version 2.** `--emit-evidence` writes `"schema_version": 2` whenever it has
version-2 content to write: `task.rows`, `task.truncated` (the counts, without `warning`: it is
recomputed on every read), `task.generation_failures`, `judged`, `task_rows` (the name of the
per-row file, see below) when one was written next to it by `--output`, and (under
`--gate loop-v2`) `gate`, `canary_decides`, `corrections` (including per-edit `edits`), and
`held_out` (including per-edit `edits`). A replay prints the same lines
and the same warning. A file with none of it (a replayed version-1 file) stays a version-1 file:
the stamp says what the file carries, it is not a property of the command. This is a deliberate
reading, confirmed by a downstream application that consumes the file; stamping version 2 on every
emitted file is a one-line change if a reader needs it. `schema_version` is always an integer at the
top level of the `--output` JSON and of the evidence file (the evidence's `provenance.binding`
block has a `schema_version` of its own: a different key).

```json
{
  "schema_version": 2,
  "task": {
    "mode": "metric", "base": 0.75, "tuned": 0.125,
    "rows": {"better": 0, "worse": 5, "same": 3, "n": 8},
    "truncated": {"base": 0, "tuned": 1, "n": 8, "max_new_tokens": 256},
    "generation_failures": {"base": 0, "tuned": 0, "n": 8}
  },
  "benchmarks": {"mini_mmlu": {"base": 0.70, "tuned": 0.72}},
  "judged": {"base": "Qwen/Qwen3-0.6B", "adapter": "out/checkpoint-12", "tuned": null,
             "base_adapter": null, "checkpoint_step": 12}
}
```

The reader takes an absent `schema_version` as 1 and reads such a file exactly as before; `1` and
`2` are accepted; any other value, a boolean, a number that is not an integer, or version-2 keys
under version 1 are refused (exit 3, the message names `schema_version` or the key). Inside a block
every key is required (`null` says not measured), counts are integers in range, `better + worse +
same == n`, every block of one file has the same `n`, and `judged.checkpoint_step` must be what the
adapter path says. A `generation_failures` block whose `base` or `tuned` equals `n` is refused the
same way as the live path refuses such a side (exit 3, the first part of the live message). **soup-cli 0.77.x refuses a version-2 file** with `evidence has unsupported
field(s): 'schema_version'` (exit 3): upgrade whatever reads the evidence, such as the CI gate or
the MCP `ship_evidence` tool, to 0.78.0 or later before it meets a file written by 0.78.

### The per-row file: `<stem>.task-rows.jsonl`

The counts above say how many rows moved; the per-row file says which ones, and lets a reader
check the leg's number. A live `--task-mode metric`, `judge_score` or `reward` run that is given
`--output` writes it next to that file (`--output verdict.json` writes `verdict.task-rows.jsonl`). **Only
`--output` does this**: with `--emit-evidence` alone nothing new is written and the evidence has
no pointer. `--task-mode pairwise`, an adapter that changes nothing and a replay of evidence
write none (`task_rows` is `null`). The verdict JSON gains `task_rows` (the file's bare name, or
`null`); the evidence names it in a `task_rows` key when it sits in the same directory as
`--output`. A pointer is always a bare file name, resolved next to the file that holds it.

One line per task, compact JSON, ASCII only, LF line ends on every platform, keys in this order:

```json
{"schema_version":1,"leg":"task","index":2,"prompt_hash":"61a3385003d9","prompt":"What is 2+2?","expected":"4","category":"default","scoring":"exact","base_answer":"3","tuned_answer":"4","base_score":0.0,"tuned_score":1.0,"change":"better","base_truncated":false,"tuned_truncated":null,"base_failed":false,"tuned_failed":false,"text_cut":false}
```

| key | meaning |
|-----|---------|
| `schema_version`, `leg` | `1` and `"task"`, on every line (the file has no header line). |
| `index` | The row's 0-based place in the task file: its row id, unique in the file. |
| `prompt_hash` | The first 12 hex digits of `sha256(prompt.strip().casefold())`, the key the loop's held-out split uses. Always of the whole prompt. |
| `prompt`, `expected`, `category`, `scoring` | From the task file. `scoring` is `null` for `judge_score` and `reward`. |
| `base_answer`, `tuned_answer` | What each model answered (`""` when the generation failed). |
| `base_score`, `tuned_score` | In [0, 1]. `metric`: `1.0` when the answer matched, else `0.0` (never the fractional similarity of `semantic`). `judge_score`: the judge's per-row score rescaled to [0, 1], `(score - min) / (max - min)` on its rubric scale, never clamped. `reward`: what the reward function returned, `0.0` for a row whose generation failed. |
| `change` | `better`, `worse` or `same`: the same rule and the same scores as the `rows` counts, so the counts of the file are `task_win.rows` for the same run. |
| `base_truncated`, `tuned_truncated` | The answer stopped at the new-token cap, from the generator's token ids; `null` (never `false`) when not measured. |
| `base_failed`, `tuned_failed` | The generation raised and the row was scored as wrong (`reward`: 0.0, the function is not called). Always `false` for `judge_score`, where a failed generation ends the run. |
| `text_cut` | A text field was cut to 20,000 characters (a category to 256). The scores, flags and hash never are. |

**Checking the number.** The mean of `base_score` over the rows, added up left to right in `index`
order and divided by the row count, is `task_win.base`; the same for `tuned_score` and
`task_win.tuned`. For `metric` it is exact, bit for bit (the number is `correct / total`). For
`judge_score` the number is the judge's own, exactly as 0.77.x reported it (the rescaled mean of
its raw scores), and the mean of the rescaled rows agrees with it **within 1e-12**, not exactly:
the two are computed in a different order and can differ by one rounding. The reported number is
never rebuilt from the rows, because that moved it by a rounding and could turn a tie into a win
(a tie is still DON'T SHIP). Scores are written with their shortest round-trip `repr`. Add the
column up with a plain loop (`total += score`), not with `sum()` (Python 3.12 made its float
result compensated) and not with `math.fsum`; the library function is
`soup_cli.utils.ship_task_rows.row_mean`. A leg whose rows do not add up to its reported number
(an evaluator whose overall score is not the mean of its rows, or a score outside the rubric's
scale, which a row cannot hold) writes no file: one dim line, `task_rows: null`, same verdict.
For `reward` the number is made from the rows and the check is exact, with a different mean (see
"Reward mode"): the exact mean of the decimal numbers in the file, `decimal_mean`.
For `judge_score`, `task_win.rows` and the file classify the same rescaled scores; with the
built-in judge, whose criteria scores are clamped to the scale, that is the classification of
the raw scores, except that, on the default 1-5 scale, a raw difference between 1e-9 and 4e-9 counts as the
same row.

**Privacy.** The file holds your prompts and both models' answers in full, so it is local data. It
is never part of the verdict JSON, the evidence, the terminal output or the `--push` comment (none
of them carries any text from a row), and the terminal line says so: `Wrote task rows
verdict.task-rows.jsonl (8 rows; it holds your prompts and the answers)`. On POSIX the file is
created with mode 0600; **on Windows it inherits the permissions of its folder**, so keep the
output folder private. A run that is killed while it writes can leave a `.soup.*.tmp` file with
partial rows next to it (the temp files of every command are named alike, so `soup ship` does not
remove them): delete it by hand.

**Writing it.** The file is written before the verdict, atomically (a temp file in the same
directory, then a rename), under the working directory, never through a symlink. An existing file
at that path is replaced only by this command's own next run: it must be empty or its first line
must have exactly the keys of a row of ours (a BOM and CRLF line ends are fine), otherwise it is
left alone. These are refused with exit 3 **before any model loads**, once the run is known to
evaluate (an adapter that changes nothing writes no file, so it is not asked): a name that cannot
be a bare file name (a control character, a path separator inside the name), a derived name that
cannot exist (the file system limit is 255 bytes on POSIX and 255 UTF-16 code units on Windows,
counted on the name with `.task-rows.jsonl`, 16 more than the `--output` stem has), a network share
or device, a file of yours the rows would replace (the task file, the config, `--emit-evidence`),
a foreign file at the path, and a path that cannot be looked at (`... cannot be checked`). A
`--output` name that is within the limit by itself but not once the suffix is added, which worked
before, is refused for that reason.
To fix a refused name use a shorter or plainer `--output` name: the stem plus
`.task-rows.jsonl` must fit in 255 bytes on POSIX or 255 UTF-16 code units on Windows (a stem
of more than 239 ASCII characters no longer works), with no control character in it and, on
POSIX, no backslash. After evaluation, Soup attempts each requested file output (the task rows,
verdict JSON and evidence) and then the best-effort `--push` comment even if another output fails.
It reports every file-write failure afterward. A SHIP exits 1 if any requested file could not be
written; a DON'T SHIP keeps exit 2 so a pipeline that retries on exit 1 does not rerun a finished
verdict. A task-rows file is part of the evidence, and neither the verdict JSON nor the evidence
names a task-rows file that was not written.

**Reading it back, strictly.** `soup_cli.utils.ship_task_rows.load_task_rows(path, n=, base=,
tuned=, counts=, mean_tolerance=)` refuses, naming the defect: a blank, over-long or malformed
line (nested past the parser's depth included), a line that is not an object, a repeated or
unknown or missing key, a `NaN` / `Infinity` token, a boolean or string or oversized integer
where a number belongs, a score outside [0, 1], a `change` the scores contradict, a `prompt_hash`
that is not the prompt's, a repeated or out-of-range `index`, more than 10,000 rows or a file over
256 MiB, and, given the numbers of the JSON that names the file, a row count that is not `n`, a
column mean that is not `base` / `tuned` (exactly, or within `mean_tolerance`), and class counts
that are not the `rows` block. A message names the defect and the line number; it echoes no value
from the file, only at most five key names (of at most 64 characters) for unsupported fields.
`load_task_rows_for(path)` does that for a verdict or an evidence file: it follows `task_rows`
next to it, takes 1e-12 for a `judge_score` verdict, the exact decimal mean for a `reward`
verdict (`load_task_rows(..., decimal=True)`) and exactness otherwise, and checks the file
against the same JSON (whose `rows` numbers must be integers in range). When
`generation_failures` is present, its row count and both failure counts must agree with the
row file's size and failure flags, regardless of task mode. An absent or null block leaves
those counts unchecked.

### Reward mode (`--task-mode reward`)

Leg 1 can be scored by a reward function instead of a match or a judge. Each task is generated by
both models, the generated text of every row is handed to the function, which returns a number
from 0 to 1, and the verdict is decided on the **mean** of those numbers with the same strict rule
as every other mode: SHIP needs `tuned mean > base mean` (plus the measured noise floor, when one
was asked for), and a tie is DON'T SHIP.

```bash
# the built-in accuracy reward: 1.0 when the final answer matches `expected`, else 0.0
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl \
  --task-mode reward --reward-fn accuracy

# your own function (a Python file under the working directory: it is EXECUTED, see below)
soup ship --base <m> --adapter ./out --task-eval tasks.jsonl \
  --task-mode reward --reward-fn rewards/score.py
```

| `--reward-fn` | what scores a row |
|---------------|-------------------|
| `accuracy` | 1.0 when the answer's final answer equals the task's `expected`, else 0.0 (the parser of `scoring: "answer"`) |
| `format` | 0.5 for a `<think>...</think>` block plus 0.5 for text after it |
| `verifiable:math` | 1.0 for a numeric answer within tolerance of `expected`, 0.6 for a near one, else 0.0 |
| `verifiable:json_schema` | how much of the JSON schema in the task row's `schema` column the answer satisfies |
| `path/to/file.py` | your own `reward_fn` |

`verifiable:code` is refused (it would run the model's output as code) and so is `judge_rank` (it is
built from a GRPO config), as is a list of functions and a bare `verifiable`; all of these, and
`--reward-fn` without `--task-mode reward` or the other way round, are usage errors (exit 3) before
any model loads.

**A `.py` reward file is code, and `soup ship` executes it.** It runs with your permissions, with
no sandbox: it can read your files, use your network and end the process. The hash below tells you
which file scored a verdict and protects against accidents; it is not a defence against a hostile
file. A reward file is code you trust.

- It runs only when you name it, with `--reward-fn` or `eval.ship.reward_fn`. A `reward.py` lying
  in the working directory is never picked up, and a config from somewhere else can only run a
  file when you hand that config to `soup ship` yourself (`--config`). A flag that overrides the
  mode (`--task-mode metric`) leaves a config's `reward_fn` unread.
- It must be a file under the working directory, not a symlink, not on a network share or a
  device, at most 1 MiB, named without a control character or a comma. Anything else is refused
  before it is opened.
- The terminal says so before it runs: `--reward-fn reward.py is a Python file and soup ship
  EXECUTES it (sha256 abcdef123456). Only use a reward file you trust.`
- It runs once the run is known to evaluate and before any model loads, so a file that cannot load
  costs no GPU time, and an adapter that changes nothing runs none. A file that raises
  `SystemExit` (`sys.exit(0)` must never read as a SHIP) is a usage error (exit 3) while it loads
  and a runtime error (exit 1) when a call does it. That handling protects against accidents, not
  against a hostile file: a file that calls `os._exit(0)` ends `soup ship` with exit 0 and no
  verdict. A run that ends without a verdict line or a verdict file is not a verdict, whatever its
  exit code. There is no time limit on a call: a file that hangs hangs the run.
- An offline `--evidence` replay never loads or runs it: `--reward-fn` is refused there (with
  `--require-provenance` it is only hashed, never run).
- The evidence records its name and the sha256 of its source bytes. The file is read once; those
  bytes are hashed, compiled and run (no `__pycache__` is consulted and the file is not read a
  second time), so the hash is of the source bytes that were compiled and run. The modules the file
  imports are not hashed, and nothing prevents the file from doing anything else. With
  `--emit-evidence` the stamped provenance binding names the same function and hash (the verdict's,
  not a second read of the file).
- The file runs in a fresh module named `custom_reward`, with `__file__` set to its absolute real
  path, that is not registered in `sys.modules` (the loader `soup train` uses does the same). So
  `@dataclass` together with `from __future__ import annotations`, and pickling of an object whose
  class is defined in the file, fail; and a sibling module is importable only if its directory is
  on `sys.path`, which the working directory is not when you start `soup` through its console
  script (it is under `python -m soup_cli`).

**What the function is handed, and what it may return.** It is called once per row, for each model:

```python
def reward_fn(completions, **kwargs):
    # completions == [[{"role": "assistant", "content": "<the generated text>"}]]
    # kwargs["answer"] == [<the row's expected>], kwargs["prompt"] == [<the row's prompt>],
    # and every other column of the task row as a one-element list: kwargs["schema"] == [...]
    return [0.7]   # exactly one finite number from 0 to 1
```

A column named `answer`, `prompt` or `completions` does not replace the argument of that name. A
row whose generation failed scores 0.0 and the function is not called for it (the row is flagged
`base_failed` / `tuned_failed`, and a side whose every generation failed is refused, as in every
mode). Anything the function returns that is not a list of exactly one finite number in [0, 1]
(a different count, a bool, `NaN`, `inf`, a string, `None`, a number outside the range), and any
exception or process exit it raises, is a runtime error (exit 1) that names the row and the side,
for example `reward function returned 1.5, outside [0, 1] for row 3 (base)`: no verdict, no file. An
integer 0 or 1 is accepted.

**The number, and ties.** The reported `task_win.base` / `task_win.tuned` is the **exact mean of the
decimal numbers** in the per-row file: each score is read as its shortest round-trip decimal
(`repr`), the decimals are added in exact arithmetic, divided by the row count and rounded to a
float once (`soup_cli.utils.ship_verdict.decimal_mean`). The same scores in another order, or
scores that add up to the same decimal (`0.3 + 0.0` and `0.1 + 0.2`), therefore give the same float
and a tie stays DON'T SHIP; a plain left-to-right float sum differs by one rounding in both cases
and would turn them into a win. The per-row file holds the same floats, so the check is exact:
`load_task_rows_for` accepts a reward verdict only when `decimal_mean` of each score column is the
reported number, and a plain loop over the column agrees to about 1e-15. `scoring` is `null` in the
rows.

**The paired summary (descriptive, decides nothing).** `task_win.paired` (and `task.paired` in the
evidence) is a summary of tuned minus base, row by row, in a reward run:

```
Paired difference (tuned - base per row): mean +0.0917, 95% interval [+0.0167, +0.1667] (bootstrap, 2000 resamples, seed 20261114; descriptive, decides nothing)
```

| key | meaning |
|-----|---------|
| `n`, `better`, `worse`, `same` | The rows and the `rows` counts (the same rule, `1e-9`); `better + worse + same == n`. |
| `mean_difference` | The exact mean of `tuned - base` over the rows, in exact arithmetic: positive when tuned's exact decimal mean is higher. The verdict compares the two means after rounding each to a float, so a difference smaller than half a float step is a tie (DON'T SHIP) where this can still show a tiny positive number. |
| `ci_low`, `ci_high`, `confidence` | The percentile bootstrap interval of the mean difference at `confidence` (0.95). |
| `resamples`, `seed` | 2000 resamples drawn with `random.Random(seed)` (seed `20261114`) over the per-row differences in sorted order, each resample summed with `math.fsum`: the same seed and rows give the same interval on every Python and every machine, and the same rows in any order give the same interval. Pure Python: about 10 s at the 10,000-row cap (5 to 10 s, depending on the machine), once per live run. |
| `underpowered` | A sign-test heuristic: `true` when `n` is below the rows a two-sided sign test needs to reach `confidence` even if every row got better (`2 / 2**n <= 1 - confidence`: 6 rows at 95%; 5 rows give 6.25%). `false` does NOT mean the comparison is well powered (6 rows is the floor, not a target). The panel prints a yellow `Underpowered: 4 rows; ... (at least 6 rows are needed)` line. It is informational: its definition may change, so a reader recomputes it from `n` and `confidence` and does not refuse a file whose stored value differs; it never changes a verdict. |

None of it is a rule: the verdict, `failed_rule` and the exit code are decided by the two means
alone, so an interval that contains zero still ships a mean that is higher, and one that excludes
zero never rescues a tie. The interval is a description of how much the rows disagree with the
mean, not a significance test, and `underpowered` says only that too few rows were run to claim
the confidence the interval names. The summary exists for reward runs only: other modes carry
`null`.

**Config.** `eval.ship.task_mode: reward` and `eval.ship.reward_fn: <the same values>`. `reward_fn`
set while `task_mode` is not `reward` is refused when the config loads, naming both keys. The flag
beats the config.

**Noise floor.** `--noise-floor N` measures a reward run's base side N times (decode-only: the
function scores the text, it is not a judge, so the floor is not labelled `decode + judge`). A gain
inside the floor is not a win. Note that each repeat runs your function again.

**Evidence.** `task.mode: "reward"` requires `task.reward` (`{"fn", "sha256"}`: the flag's text and
the hash of the file, `null` for a built-in) and refuses it under any other mode; `task.paired` is
optional. Both are schema version 2 keys, so a 0.77.x reader refuses such a file. `--require-provenance`
puts the reward function (name and hash) into the policy it compares: pass `--task-mode reward
--reward-fn <the file>` with `--evidence`, and it is hashed, never run.

## Retention across versions: `soup eval retention`

`soup ship` judges one candidate against one base on a fixed general suite, so a
series of adapter updates can erode a task an earlier update taught while every step
still looks fine against the one before it. `soup eval retention` measures that
accumulated forgetting. It keeps a **ledger** of control tasks (held-out task-eval
JSONL files, the same format `soup ship --task-eval` reads) and the accuracy every
recorded version got on each, then scores a new candidate on **every** control task
with one loaded model and compares each task with the **best** score any earlier
version ever had.

```bash
# v1: register two control tasks and record the first version
soup eval retention --model ./base --label v1 \
  --add-task billing=evals/billing.jsonl --add-task tools=evals/tools.jsonl --record

# v2 (an adapter trained afterwards): add a third task, judge, and record
soup eval retention --model ./base --adapter ./out/v2 --label v2 \
  --add-task invoices=evals/invoices.jsonl --record

# v3: a dry run (the ledger is not touched) with a JSON report, refusing a lost ledger
soup eval retention --model ./base --adapter ./out/v3 --label v3 \
  --require-history --output report.json
```

**Rules.**

- `--add-task NAME=PATH` registers a control task. A name is 1-64 characters of
  `A-Z a-z 0-9 _ . -` and must start with a letter or digit. The file's SHA-256 is
  pinned in the ledger; if a registered file later changes, the run is refused (exit
  `3`) with a message naming the task and both hashes, because a silently swapped
  control set would fake retention. Restore the exact original bytes to keep using that
  ledger. The same name with the same bytes is a no-op, or updates the stored path if
  you moved the file: pass `--add-task NAME=NEWPATH` (a missing control file is refused
  with exactly that hint). The file is read once and the bytes that are hashed are the
  bytes that are parsed.
- For each task the reference is the **best** score over all recorded versions that
  scored it, not the previous version: v1 0.90, v2 0.70 (shipped anyway), v3 0.75 is
  still a 0.15 regression. `drop = best - current`; the task regressed when
  `drop > --threshold` (default `0.05`; the threshold is an
  absolute accuracy difference (a fraction, 0.05 = 5%), like
  `soup ship --forgetting-threshold`; a drop of exactly the threshold passes). The
  verdict compares the drop rounded to six decimals, and the table prints those digits
  (`+0.333334`; a short one is padded to three, `+0.150`).
- The first version that scores a task makes it a *new* task: that run is its baseline
  entry, with no regression possible.
- `--record` appends the version (label, `--model`, `--adapter`, UTC time, scores,
  numerics) and any `--add-task` registrations to the ledger. Without it the ledger is
  not touched (`--output` still writes its report file). A regressed version is still
  recorded (the series is history) and the run still exits `2`. Labels are unique; a
  duplicate is refused before any model loads.
- `--require-history` refuses (exit `3`) a ledger that holds no recorded version. A
  lost or reset ledger makes every task new, so nothing can regress and the run exits
  `0`; in CI pass the flag so that cannot pass silently. Without the flag a run with no
  earlier version prints a warning that names it.

**Correcting a registered control file.** You can add a control under a new task name
once all original controls match their registered bytes and pass validation. The ledger
keeps checking every original control. To replace an unusable control, fix or remove
any invalid rows, such as those with missing, null or blank `expected` values. Start
a fresh `--ledger NEW.json`, register the controls with `--add-task`, and establish
the first baseline with `--record` and without `--require-history`.

**Loading the model.** The candidate is loaded the way `soup ship` loads one, with
the same helpers: native bfloat16 on capable CUDA cards, float16 on older CUDA cards,
and float32 elsewhere; `--config soup.yaml` reuses
the training run's `training.quantization` (`4bit` or `8bit`, nothing else in the file
is used); `--chat-template-kwargs '{"enable_thinking": false}'` passes template
variables (a Qwen3 model scores differently with thinking on or off). Every recorded
version carries these **numerics** (`dtype`, `device` family, `quantization`,
`chat_template_kwargs`), and a run whose numerics differ from any recorded version is
refused before the model loads (exit `3`), naming each differing key with this run's
value and the recorded one. CPU runs (float32), native-BF16 CUDA runs (bfloat16), and
pre-Ampere CUDA runs (float16) therefore use separate ledgers; start a new ledger with
`--ledger NEW.json` to change those settings.

**Existing pre-Ampere histories.** Before the device-aware precision change (#2409),
full-precision runs on T4, V100 and RTX 20xx also recorded `dtype: bfloat16`. The same
card now selects `float16`, so continuing that existing BF16 ledger is refused **before
the model loads**, with exit `3` naming the old and new dtype. Start a separate ledger
with `--ledger NEW.json`, register the control tasks again with `--add-task`, and record
a new FP16 baseline. Historical scores retain their BF16 stamp and are not migrated
into the FP16 series, since scores measured under different dtypes are not comparable.

**Failed generations.** A generation that raises, or returns something that is not
text, is a failure and not a wrong answer. If any sample of a control task fails (an
out-of-memory error on every example would otherwise read as accuracy 0.000, a
regression), the run exits `1` naming the task and the count, and nothing is recorded
or written, with or without `--record`. An empty string is an answer, a wrong one.

**Output.** A Rich table (task rows x version columns, then the current score, the
best earlier score, the drop and a status) and a summary:

- *Regressions*: the tasks whose drop exceeded the threshold.
- *Mean forgetting*: the mean over tasks an earlier version also scored of
  `max(0, best - current)`.
- *Backward transfer*: the mean over the same tasks of `current - first score`
  (negative: the old tasks ended below where they started).

New tasks are in neither mean. The table shows the last 8 earlier versions;
`--output report.json` holds the full matrix, per-task example counts, the summary and
this run's numerics.

Exit codes follow `soup ship`: `0` no regression, `2` a regression, `3` a usage or
input error (bad flag, malformed ledger, changed control file, different numerics), `1`
a runtime error (model load, failed generation, ledger or `--output` write). A write
that fails is reported as an error line after the report, and a regression still exits
`2`: a failed write never hides it.

**Ledger file** (`retention.json`, schema 1, written atomically):

```json
{"schema": 1,
 "tasks": [{"name": "billing", "path": "evals/billing.jsonl", "sha256": "...",
            "added_at": "2026-11-05T12:00:00Z", "added_with": "v1"}],
 "versions": [{"label": "v1", "model": "./base", "adapter": null,
               "evaluated_at": "2026-11-05T12:00:00Z", "scores": {"billing": 0.9},
               "numerics": {"dtype": "float32", "device": "cpu", "quantization": null,
                            "chat_template_kwargs": null}}]}
```

Every field is validated on read: an unknown key, a wrong type or a score outside
[0, 1] (including an integer too large for a float) is refused with a message naming
the key and the type found. The ledger, control files and `--output` must stay under
the working directory and not be symlinks, the ledger is capped at 4 MiB, 1000 tasks and
1000 versions, and `--output` may not alias the ledger, a control file, the
`--config` file or a local `--adapter` file.

**Two runs at once.** A run takes minutes. Right before `--record` writes, the ledger
is read again; if it changed since this run read it (another run recorded a version),
the write is refused with a message naming the cause, the report is still printed, and
a label the other run already recorded is never duplicated.

**What it does not do.** It is not part of the `soup ship` verdict. The evidence file
that `soup ship --evidence` reads needs a leg-1 task win, which a retention run does
not produce, so there is no `--emit-evidence`; gate a pipeline on the exit code instead.
Scores come from one greedy-decode pass, so compare versions evaluated the same way
(the numerics check enforces it) and read a drop against the size of the control set:
with 40 examples, `0.05` is two answers.

**Known limitations.**

- Two runs whose compare-and-write land in the same instant can still both pass the
  re-read check, and the later write then replaces the earlier one. There is no lock
  file on purpose: a run killed while holding one would block every later `--record`.
  Serialise recording runs in CI (one job per ledger).
- `--require-history` cannot tell a ledger that was replaced by an OLDER copy from the
  current one; keep the ledger under version control and review its diff.
- A run stops at the first control task with a failed generation, so the message counts
  that task's failures, not every task's.
- The numerics stamp names the load settings, not the library versions or the checkpoint
  bytes behind `--model`: the same `--model` path can hold different weights on two days.


## NLG Evaluation Metrics (BLEU + ROUGE)

Pure-Python BLEU + ROUGE-1 / ROUGE-2 / ROUGE-L for `soup eval custom`:

```python
from soup_cli.utils.nlg_metrics import (
    bleu_score, rouge_l_score, compute_nlg_metric, NLG_METRICS,
    effective_tokens_per_second,
)

bleu_score(["the cat sat on the mat"], ["the cat sat on the mat"])
# 1.0
rouge_l_score(["the quick brown fox"], ["a quick brown dog"])
# 0.5
compute_nlg_metric("rouge_2", preds, refs)
# generic dispatch by canonical name

effective_tokens_per_second(unmasked_tokens=12_500_000, wall_clock_seconds=600.0)
# 20833.33  — None when wall_clock <= 0 (no fabrication)
```

Smoothed BLEU uses Chen & Cherry epsilon for zero-correct buckets where
`total[n] > 0`; empty buckets (e.g. predictions shorter than `max_n` tokens)
force the score to 0.0.


### Public live prompt preparation

`make_generator` and `make_multi_generator` accept `chat_template_kwargs`, a dictionary
of variables passed to the tokenizer's chat template. The default preserves existing
rendering, including raw-prompt fallback when a template is absent or broken. When
non-empty options are requested, a missing or broken template raises an error instead
of silently ignoring those options. Whether a variable such as `enable_thinking` has an
effect depends on the model's template.

The public `encode_prompt` helper uses the same rendering, special-token handling and
`MAX_PROMPT_TOKENS` budget (1024) as both generators. Template-rendered special tokens
are not added a second time. With the default right truncation, over-budget prompts
lose their trailing tokens, which can include the generation prompt, as before.
For a caller-managed batch, prepare each prompt with
`return_tensors=None`, then pad the resulting encodings with the same tokenizer:

```python
from soup_cli.utils.live_eval import MAX_PROMPT_TOKENS, encode_prompt, make_generator

options = {"enable_thinking": False}
encoded = [encode_prompt(tokenizer, prompt, chat_template_kwargs=options,
                         return_tensors=None) for prompt in prompts]
batch = tokenizer.pad(encoded, padding=True, return_tensors="pt").to(device)

# Reuse an already-loaded, evaluation-mode model without patching the loader.
generate = make_generator("unused", loaded=(model, tokenizer, device),
                          chat_template_kwargs=options)
answer = generate("hello")
```

Configure the tokenizer's padding side appropriately for your batched model. The
helper prepares inputs; it does not run batched generation. Template options cannot
override `conversation`, `tokenize`, `add_generation_prompt`, `continue_final_message`,
`return_tensors`, `return_dict`, `padding`, `truncation`, `max_length`, `chat_template`
or `return_assistant_tokens_mask`. Generators snapshot the supplied options, including
nested values, at construction. With `loaded`, model loading options
such as device and quantization are ignored; the supplied triple is used directly.

`soup ship --chat-template-kwargs` accepts a JSON object, applies it equally to base
and tuned generation, and refuses malformed options with usage exit code 3. The flag
is live-only and cannot be combined with offline `--evidence`. It applies to live
task generation; it does not configure the lm-eval benchmark legs.

## Quant Calibration (KL Divergence)

Compare a quantized model to a full-precision baseline on a small fixed prompt
set. OK / MINOR / MAJOR thresholds at 0.05 / 0.20 mean KL — same scale as
`soup eval quant-check`.

```python
from soup_cli.eval.calibrate import run_calibration

# baseline_logits / quantized_logits: list[list[float]] aligned per-prompt
report = run_calibration(baseline_logits, quantized_logits)
print(report.delta_status, report.mean_kl)
# OK 0.012
```

The kernel is pure-math, evaluates stable log-probabilities using log-softmax
without artificial probability flooring, and is capped at 10 000 prompts to
defend against accidental OOM. `CalibrationReport` is a frozen dataclass.
SDK logits and mean-KL inputs that cannot be represented as finite floats,
including oversized Python integers, raise a field-specific `ValueError`.


## Model Arena (Elo Tournament)

Local leaderboard with Elo ratings (K=32, base 1500). Bring your own pairwise
winners — Soup just keeps the books:

```python
from soup_cli.eval.arena import Tournament

t = Tournament()
t.record("llama-3.1-8b-finetune", "qwen2.5-7b-finetune", winner="a")
t.record("llama-3.1-8b-finetune", "mistral-7b-finetune", winner="draw")
for row in t.leaderboard():
    print(row)
```

Caps: 256 models per tournament, 1M matches. Model names with `[` or `]`
characters are rejected so leaderboard rows can't be markup-injected.


## Model Evaluation

When `soup eval benchmark` scores a local adapter with a matching Hub base
commit in `soup_run.json`, it prints that commit and passes it to lm-eval as
`revision`. The HF harness uses that revision for the base config, model and
tokenizer. Its PEFT call also receives the revision, while the adapter itself
is read from the local directory. Legacy, local and mismatching identities
print an unknown revision and retain their existing loading behavior.

The recorded commit must be available to the loader. If downloading it fails
or offline mode has only another snapshot, the harness error ends evaluation.
It does not retry against a newer base revision.

Full-featured evaluation platform with standard benchmarks, custom evals, LLM-as-a-judge, and human evaluation:

```bash
# Install eval dependencies
pip install "soup-cli[eval]"

# Standard benchmarks (wraps lm-evaluation-harness)
soup eval benchmark --model ./output --benchmarks mmlu,gsm8k,hellaswag

# Aider Polyglot code-editing benchmark (after the setup below)
soup eval aider --model openai/gpt-4.1 --output ./aider-results \
  --exercises-dir ./polyglot-benchmark --run-id run_20260301_143052_a1b2

# Custom eval tasks from JSONL
soup eval custom --tasks eval_tasks.jsonl --model ./output

# LLM-as-a-judge (score model outputs using GPT-4o, Ollama, etc.)
soup eval judge --target responses.jsonl --model gpt-4o-mini --provider openai
soup eval judge --target responses.jsonl --model llama3.1 --provider ollama
# A row whose judge call keeps failing (429 after the retries, a timeout, a reply with no
# choices) is skipped and counted; the other rows are still scored, shown and saved (#1447).
# A judge that is down stops the run: once 3 requests in a row have spent their retries
# unanswered, `soup eval judge` prints one message naming the judge URL and how many items
# were not judged, shows the scores from before the outage without saving them, and exits 1,
# so a long run costs 9 s of backoff, not 3 s per row. One reply resets the count, and a 4xx
# or an unusable reply counts as a reply. `soup data from-traces --judge` stops the same way
# and writes no output; `soup data best-of-n` and `soup ship --task-mode pairwise`, which
# already stopped at the first unanswered request, now say how many prompts or pairs were
# left. A judge-ranked training run is unchanged: it keeps asking, and resumes on the first
# reply (#1522).

# Auto-eval after training (configure in soup.yaml)
soup eval auto --config soup.yaml

# Compare eval results between two training runs
soup eval compare run_20260301_143052_a1b2 run_20260315_091023_c3d4

# Local leaderboard across all evaluated models
soup eval leaderboard
soup eval leaderboard --format json
soup eval leaderboard --format csv

# Human A/B evaluation with Elo ratings
soup eval human --input prompts.jsonl --model-a ./model_a --model-b ./model_b
```

Judge HTTP replies are limited to 1 MiB of decoded content while streaming,
before JSON parsing, including gzip expansion. An oversized response is an
unusable reply rather than a transient outage: it is not retried. The error names
the cap and the endpoint selectors (`--api-base`, `--judge-api-base`, `judge_model`),
with credentials removed from the judge URL. Existing row-failure policies apply.

Rubric files supplied to `soup eval judge --rubric` and
`training.grpo_judge_rubric` require unique criterion names after trimming
surrounding whitespace and ignoring case. In v0.78.0, previously accepted
duplicate names are refused when the file is loaded. Rename or remove the
duplicate. The eval CLI exits `1` before sending a judge request, and GRPO
ranking rejects the rubric at trainer setup.

`soup eval benchmark` saves only requested names with numeric metrics, including a real
`0.0` (not a boolean). Missing or scoreless results are skipped, named and counted;
the saved banner reports the saved count. It exits `0` when at least one result was
saved, or `1` when nothing was measured or saved. A requested group needs its own
numeric entry in `results`; this command does not save its sub-task rows automatically.

`soup eval judge` asks the judge for one JSON object, `{"scores": {"<criterion>": <number>, ...}, "reasoning": "..."}`, and reads the first object in the reply that has a `scores` key, so reasoning that quotes JSON of its own does not get in the way. Criterion names match case-insensitively, and a score given as `{"score": N}` is read as `N`. A reply with no JSON object, with no finite number for a rubric criterion, or with one criterion under two spellings (`Helpfulness` and `helpfulness`) is an error that names the criterion where there is one, instead of a score at the scale minimum. A reply longer than 65,536 characters is refused unread; the judge is asked for at most 1,024 tokens, so only a runaway reply gets that long. `soup eval judge` skips such an item with a warning that carries the error and counts it (it exits `1` only when every item fails), an eval-gate judge task fails with the error as its reason (`soup eval gate` exits `2`), and `soup ship --task-mode judge_score` stops with `live ship verdict failed: ValueError: ...` and exits `1` without a verdict.

With `--rubric`, `soup eval judge` exits `1` before sending a request if a weight
is non-finite or non-numeric. The error names the rubric, criterion and value.
Weighted and aggregate means use an overflow-safe fallback when intermediate totals
overflow; calculations whose totals stay finite retain their existing rounding.
Zero or negative total weights keep the existing zero result. If a signed-weight
mean is unrepresentable, the command skips that row with
`Warning: judge failed for prompt: Weighted judge score must be finite`.
It exits `1` if every row fails. In the SDK, `JudgeResults.compute()` raises
`ValueError` for non-finite aggregate input. Ranking rubrics still ignore weights.
Re-evaluate any previously saved scores affected by overflow before reusing them.

soup eval compare and soup eval leaderboard use the newest eval row for each benchmark (on the leaderboard, for each model and benchmark), so re-running a benchmark replaces its score; rows with the same created_at resolve to the later insert. soup registry diff compares eval scores the same way.

`soup eval compare` reads results for the full run IDs resolved from its arguments.
When `soup eval aider --run-id` accepts a unique prefix, it saves the result under
the matching full run ID. Existing evaluation rows keep their stored run IDs.

`soup eval compare` and all `soup eval leaderboard` formats refuse a selected
non-finite stored score with a named diagnostic and exit `1` before any output;
they do not fall back to an older finite score (#2466).
If two finite scores produce an unrepresentable delta, `soup eval compare`
names the runs and benchmark and exits `1` before displaying the table.

### Aider Polyglot

The `aider-chat` wheel does not include Aider's benchmark harness. The
`[aider]` extra installs the normal Aider CLI, but it does not make
`soup eval aider` runnable by itself. Build the official image from an Aider
source checkout and clone the exercises once:

```bash
pip install "soup-cli[aider]"
git clone https://github.com/Aider-AI/aider.git
cd aider
./benchmark/docker_build.sh
cd ..
git clone https://github.com/Aider-AI/polyglot-benchmark.git
```

Start Docker, then run Soup from the project whose contained output directory
should receive the results:

```bash
soup eval aider \
  --model openai/gpt-4.1 \
  --output ./aider-results \
  --exercises-dir ./polyglot-benchmark \
  --run-id run_20260301_143052_a1b2
```

`--model` is an Aider/LiteLLM model identifier, not a local Hugging Face model
path. Soup checks the Docker CLI, daemon, and local `aider-benchmark` image
before starting. It mounts the exercise corpus read-only, forwards supported
provider credentials by environment-variable name (never by value in command
arguments), and executes the upstream harness without a shell. The output
directory must resolve under the current working directory.
An exercises directory outside the current working directory is allowed but
produces a warning and remains read-only in the container.

Host-loopback access is disabled by default. For an explicitly trusted local
OpenAI-compatible endpoint, `--allow-host-services` adds Docker's
`host.docker.internal:host-gateway` mapping. Enabling it also lets untrusted
model-generated code reach other services listening on the host, so leave it
off for remote providers.

Aider writes one `.aider.results.json` per exercise. Soup bounds and validates
those files, then writes `soup_result.json` with `model`, `task`, `score`,
`errors`, and aggregate details. Passing an existing `--run-id` also stores the
`aider_polyglot` score in Soup's experiment tracker, so it participates in the
normal comparison command:

```bash
soup eval compare run_before run_after
```

The benchmark executes model-generated code. Keep Docker's isolation enabled;
Soup deliberately does not offer a host-execution fallback.

### Quant-Lobotomy Checker

Before you ship a quantized model, verify it didn't lose skills. The checker runs the same task list against the `--before` and `--after` models and renders an aggregate suite OK / MINOR / MAJOR verdict.

```bash
# Compare a pre-quant model with its post-quant version
soup eval quant-check \
  --before ./output/base \
  --after  ./output/quantized \
  --tasks  ./evals/sanity.jsonl

# Both sides may be registry refs
soup eval quant-check \
  --before registry://llama31-chat-v1 \
  --after  registry://llama31-chat-v1-q4 \
  --tasks  ./evals/sanity.jsonl

# Render as JSON for CI integration (exits 2 on MAJOR, 0 on OK/MINOR)
soup eval quant-check --before X --after Y --tasks t.jsonl --format json

# Use deterministic stubs in CI when weights are unavailable
soup eval quant-check --before X --after Y --tasks t.jsonl --allow-stub
```

**Verdict thresholds (aggregate suite verdict):**
- `OK` — score drop < 2% (or score improved)
- `MINOR` — score drop 2–5% (investigate)
- `MAJOR` — score drop ≥ 5% (do NOT ship, exits code 2)

Paths are containment-checked. For `registry://` references, the CLI uses the first artifact by creation time. If the registry entry has multiple artifacts, pass the desired model directory directly. Standalone `.gguf` file paths are refused up front; pass directory paths containing safetensors/HuggingFace weights or `registry://` references. An unparseable or unreadable `--tasks` file is refused as a usage error (exit 3) with the task loader's message before any model is loaded.

#### Compare generation performance in the same report

Use `--performance` to add latency, generated tokens/s and CUDA allocated peak
alongside the existing quality verdict, with before/after percentage changes:

```bash
soup eval quant-check --before ./output/base --after ./output/quantized \
  --tasks ./evals/sanity.jsonl --performance --device cuda:0 --format json

# Defaults: one unscored warm-up, three measured generations of every task prompt.
soup eval quant-check --before ./output/base --after ./output/quantized \
  --tasks ./evals/sanity.jsonl --performance --performance-warmup 1 \
  --performance-repeats 5 --device cpu --format markdown
```

This path loads, warms, measures and releases the first model before loading
the second. It pins one device: `auto` selects CUDA when available, otherwise
CPU; explicit `cpu`, `cuda`, `cuda:<index>` and `mps` are supported. It uses the
same inference dtype policy as `soup infer` (FP32 on CPU, FP16 on CUDA/MPS),
and records the actual model dtype/device. The quality-only command keeps its
existing loading behavior. Both sides use greedy decoding, at most 256 new
tokens per call, and the same task prompts. Only the first measured answer per
task contributes to quality; the other repeats measure performance. The first
task prompt supplies the unscored warm-ups. `--allow-stub` is incompatible with
`--performance` because stubs cannot supply model performance measurements.

Latency includes tokenization, input transfer, generation and text decoding,
with the selected accelerator synchronized at both boundaries. Loading is
outside that timer. Generated token/s uses the actual new token IDs, including
EOS, divided by total measured generation time; different answer lengths can
therefore change both latency and throughput. CUDA memory is this process's
allocated peak across measured generations after warm-up, including resident
weights and generation buffers. It excludes loading/warm-up transients and
allocator-reserved bytes. CPU/MPS memory is reported as `null` in JSON and
`N/A` in tables, rather than a zero-byte footprint.

The optional JSON `performance` object includes the raw per-task latency/token
samples and the mean suite latency for each repeat. Both model entries include
their configured `max_new_tokens` cap, or `null` if a custom generator does
not report it. The shared `performance.max_new_tokens` is the cap when both
models report the same value, and `null` otherwise. The report labels overlap
between the two observed repeat ranges; small differences inside that spread
may be noise. This is a descriptive within-model repeat check, not a confidence
interval or a comparison of independent model-loading runs. With one repeat,
noise cannot be estimated (`latency_ranges_overlap: null`). Use several
representative prompts and additional independent runs for conclusions about
speed. Performance remains informational: **quality alone determines exit 2**.
The table, JSON and markdown all include this additional result only when
`--performance` is enabled.

### Export Behavior Check

After merging a LoRA adapter, verify that the merged Hugging Face model still preserves the
adapter's behavioral delta rather than reverting toward the base model:

```bash
soup eval export-check \
  --adapter ./output/adapter \
  --exported ./output/merged \
  --prompts ./evals/adapter-probes.jsonl
```

See [Export Behavior Verification (`soup eval export-check`)](#export-behavior-verification-soup-eval-export-check)
below for the full comparison methodology, NLL rule, supported prompt/artifact formats, and exit-code table.

### Native MLX custom evaluation

```bash
soup eval custom --backend mlx --model ./native-adapter \
  --tasks eval_tasks.jsonl --output native-eval.json --max-tokens 512 --temperature 0
```

The native path reuses the loader and chat renderer from `soup infer --backend mlx`.
Pass a local MLX base directory or an ordinary native linear text-LoRA adapter;
its saved metadata identifies the base. Dense and genuine 4-bit bases are supported.
DoRA, full fine-tunes, embeddings and other unqualified adapter variants are refused
by the shared loader. Install `soup-cli[mlx]`; Torch/PEFT/TRL are unnecessary.

Each task is rendered as one user message and its actual completion is passed to
Soup's existing answer, text or tool-call scorer. Greedy generation is the default;
positive temperature uses top-p 0.9. `--max-tokens` and `--temperature` configure
only this explicit backend; stopping, token counting and template handling match
native inference. The default Transformers path keeps its existing generation settings.

A load, generation or scoring error exits 1 with an **incomplete** diagnostic and
writes no aggregate report or tracker result. Completed examples are not silently
removed from a denominator. A successful empty completion is still scored normally;
it is distinct from a generator failure. Interrupted runs also produce no complete report.

The JSON retains `model`, `tasks`, `total`, `correct`, `accuracy` and `category_scores`.
Native reports additionally record complete/requested/evaluated counts, base/adapter
metadata, SHA-256 of the corpus bytes, runtime package versions and generation
settings, plus every prompt, expected answer, completion, score, category and native
token count in input order. The same native evidence is retained in the experiment
tracker when no JSON output is requested. Save reports for both base and adapter to compare them.
The native reader parses and hashes one byte snapshot, so replacing the task file
during evaluation cannot associate results with a different corpus hash.
Local paths identify local artifacts; keep their weights and metadata with the reports.
A corpus score is a measurement of those generated strings, not a quality guarantee.
Training-time `eval_gate` and `soup eval benchmark` are separate workflows.

### Custom Eval Format

`scoring` must be a supported string label; omitted values default to `exact`.
Invalid values name the `scoring` field and physical JSONL line, including blank
lines, before model loading or result writes. `soup eval custom` exits 1 for these errors.

Every row states its `expected`, under every `scoring`. A row whose `expected` is
missing, `null`, or empty or whitespace-only is refused, naming the line:
`Line 2: field 'expected' is missing`, `Line 2: field 'expected' is null` or
`Line 2: field 'expected' is empty or whitespace-only`. Such a row used to load
(#3240). A missing or empty `expected` then scored 1.0 for every output, an empty
one included, under `contains` and under `regex` (an empty pattern matches
anywhere); `contains` also strips a whitespace-only one to nothing. A `null` one
loaded as the text `None`. `answer` already refused a missing or blank `expected`.
A number or a boolean is an answer and loads as its text (`4` as `4`, `0` as `0`,
`false` as `False`). `soup eval custom` exits 1 for this error, `soup eval
quant-check` and `soup eval retention` exit 3, and an eval gate task fails with
the message instead of a score. `soup ship --task-mode judge_score`, `pairwise`
and `reward` accept a prompt-only file: the judge modes take their reference from
`--judge-reference`, validated on its own, and the reward function receives
`expected` as `answer` (empty when the row has none).

Regex-scored custom tasks reject structurally unsafe patterns before matching
model output and name `eval.custom.expected` in the error. The diagnose
`format` probe applies the same check to `regex_pattern` without running a
canary search. Ordinary patterns, including single-character alternation,
remain valid.

```jsonl
{"prompt": "What is 2+2?", "expected": "4", "category": "math", "scoring": "answer"}
{"prompt": "Explain gravity", "expected": "force.*attraction", "scoring": "regex"}
{"prompt": "Capital of France?", "expected": "Paris", "scoring": "contains"}
```

How the string scorers read an output:

| `scoring` | Scores | `expected: "4"` vs `The answer is 4.` | vs `14` |
|---|---|---|---|
| `answer` | The final answer each side states, read with the parser GRPO's `accuracy` reward uses (`#### 4`, `\boxed{4}`, `The answer is 4.`); numbers compare by value | match | no match |
| `contains` | `expected` as a whole alphanumeric-bounded token, case-insensitive via `str.lower()` on both sides (so `istanbul` does not match `İstanbul`, nor `s` match `ſ`) | match | no match |
| `exact` | The whole stripped output, case-insensitive | no match | no match |
| `semantic` | Jaccard overlap of the two sides' words, a match at `>= 0.5`. A word is a whitespace-separated piece, lowercased, with its leading and trailing punctuation and symbols removed (`h2o.` and `(h2o)` are `h2o`; a combining mark such as a vowel sign or an accent written as its own character is part of the word and stays, and a minus sign `-` or U+2212 right before a digit stays, so `(-4).` is `-4`; a dot right before a digit stays too, also after a kept sign, so `(.5).` is `.5` and `-.5` is not `5`); a word that is only punctuation, or only combining marks once its edges are removed, is dropped, and punctuation inside a word stays (`3.14`, `don't`, `e-mail` are one word each). Lexical, not embedding similarity | 0.25, no match | 0.0, no match |

Every word of the output counts toward `semantic`'s union, so a short expected answer
inside a sentence scores low (`H2O` against `The chemical symbol for water is H2O.` is
1/7). For a short answer inside a sentence, use `contains` or `answer`.

The two tool-call scorers parse the call and compare `arguments` as **JSON**, not as
strings, and `1` is not `true` there: JSON has one boolean type and one number type, and a
boolean compared with `==` against a number would be equal in Python (`True == 1`). So

| `scoring` | Scores | gold `{"enabled": true}` vs `{"enabled": true}` | vs `{"enabled": 1}` |
|---|---|---|---|
| `tool_call_match` | the parsed `arguments` objects must be equal, JSON types included; the function name must match too | match | no match |
| `tool_call_args_subset` | `0.5` for the function name plus `0.5` for the fraction of expected arguments present with a matching value | `1.0` | `0.5` — the name matched, the argument did not |

A `tool_call_args_subset` row counts as Correct in `soup eval custom`'s Accuracy only at full
credit (`1.0`): the right function with every expected argument present and matching. Extra
arguments are allowed when the gold has arguments; when it has none, the call must have none.
A partial score such as `0.5` or `0.75` is not Correct, but `score` keeps it, and the eval
gate, `soup eval quant-check` and the other callers that average `score` see the partial
credit.

Numbers still compare equal across forms, so gold `{"n": 1}` matches `{"n": 1.0}`; that is
existing behaviour and not a rounding of the policy. The rule applies inside nested objects
and lists, and whether `arguments` is an object or a JSON string does not change it.

`answer` refuses, at load time, an `expected` that states no single answer (a multi-line
worked solution with no `####`, an empty `\boxed{}`, a hedge between values), naming the line.
`contains` cannot read negation: `It is not 4, so 5.` still contains `4`. Its bound is an
ASCII alphanumeric run, so `4` still matches inside `3.4`, `4.5` and `v1.42.3`. `answer`
reads the answer a model *states*: `The capital of France is Paris.` scores `False` for a
gold `Paris` while `Answer: Paris` and `Paris` score `True` — prefer `answer` for math and
short-answer tasks, where the model states its answer. The eval gate's `scorer:` override
accepts `answer` too.

**Changed:** `contains` used to be a raw substring test, so it paid `14` for an expected `4`.
Scores recorded with the old test (a `soup eval gate --baseline` file or `registry://` row, or
a `soup eval custom --run-id` result) can be higher than the same outputs score now. The
baseline scorer stamp covers the bundled suites only and will not warn: re-measure those
baselines, or compare new runs only with runs made on this version.

### Auto-Eval Config (soup.yaml)

Benchmarks need the `eval` extra:

```bash
pip install "soup-cli[eval]"
```

```yaml
eval:
  auto_eval: true
  benchmarks: [mmlu, gsm8k]
  custom_tasks: eval_tasks.jsonl
  judge:
    model: gpt-4o-mini
    provider: openai
```

When `eval.auto_eval: true`, Soup runs the configured evaluation once after `soup train` finishes and the trained model/adapter has been saved. The evaluation uses the output artifact produced by that training run.

- `benchmarks` runs the configured `lm-eval-harness` benchmarks. Install the `soup-cli[eval]` extra above before enabling them.
- `custom_tasks` runs the configured custom evaluation tasks against the trained model.
- `judge` is not part of auto-evaluation; configure and run judge evaluation separately.
- Auto-evaluation follows the run's `--trust-remote-code` flag: `soup train --trust-remote-code` passes it to the evaluation of the trained model (benchmarks and custom tasks); without the flag it stays off. There is no `soup.yaml` key for it.
- If auto-evaluation fails, Soup reports the failure but does not fail an otherwise successful training run.
- Auto-evaluation can take a significant amount of time. For example, MMLU evaluates multiple subtasks.


## Tunability Probe (`soup tunability`)

Before committing to a single base model, run a short LoRA probe on every reasonable candidate against your held-out slice. v0.64.0 ships an 8-entry default catalogue covering Qwen3, Llama-3.2, Gemma 3, Phi-4, SmolLM3, and Qwen2.5 across the 0.6 B – 3.8 B band.

```bash
# List the built-in catalogue
soup tunability --list

# Dry-run a sweep across a subset
soup tunability --dataset ./eval.jsonl --candidates qwen3-0.6b,phi-4-mini --plan-only

# Run the full sweep + write a JSON report
soup tunability --dataset ./eval.jsonl --probe-steps 100 --output ./tunability.json
```

The report is a Pareto frontier over (eval delta from base, train cost, license) — candidates that nothing dominates on both axes survive, so you see a clean shortlist instead of a noisy single-leaderboard score. By default the probe is a deterministic offline heuristic; pass `--live` (v0.71.7) to run a real per-candidate LoRA probe (loads each `repo_id`, trains `--probe-steps` on a held-out-excluded slice, reports the held-out-loss drop). `--device` selects cuda / cpu.


## Eval Depth (`soup eval behavior / capability / checklist / irt-subset`)

v0.65 ships five new evaluation surfaces that close the "judges are biased, suites are arbitrary, eval costs are high" gaps that SaaS evals (Galileo, Braintrust) don't address.

**Judge calibration** — refuse to use an uncalibrated judge in production:

```python
from soup_cli.eval.calibrate import (
    PairwiseJudgement, run_pairwise_calibration, ensure_judge_calibrated,
)

# Run your judge on a calibration set with positions swapped.
judgements = [PairwiseJudgement(...) for _ in oracle_set]
report = run_pairwise_calibration(judgements, scores=confidence_scores)
ensure_judge_calibrated(report)  # raises RuntimeError if not calibrated
```

The SDK recheck refuses non-finite `min_agreement` or `max_bias` (including
integers beyond float range) with a named `ValueError` after existing report
errors; finite custom limits and equality boundaries are unchanged (#2467).

The report carries `position_bias` ∈ [-1, 1] (0 = no slot preference), a conformal abstention threshold from the score quantile, agreement-rate vs the oracle, and a `calibrated` bool. `ensure_judge_calibrated` refuses on missing report, low agreement, or extreme bias — so production scoring code can fail loud, not silent. A report claiming `calibrated=True` must have `num_pairs >= 1`; a zero-pair calibrated report is refused with a `ValueError` (#2496).

Conformal scores, `alpha`, and the report's three floating fields also reject
integers beyond float range with a named `ValueError`, including when a persisted
report is loaded; representable values keep the existing range checks.

Persist a calibration once and reuse it across runs (v0.71.1): `write_judge_calibration(report, "calib.json")` writes a cwd-contained JSON, and `load_judge_calibration("calib.json")` re-validates it on load (a corrupt or out-of-range field on disk is rejected, since it's the production-gate safety net). The artifact attaches to the registry under the new `judge_calibration` kind.

**Behaviour battery** — pre/post diff on bundled safety / refusal / sycophancy probe sets:

```bash
# Score over-refusal regression on XSTest (operator supplies evidence JSON)
soup eval behavior my_run --battery xstest --evidence ev.json --output diff.json

# LIVE (v0.71.7): generate pre/post responses on the bundled battery + score the diff
soup eval behavior my_run --battery xstest \
    --base-model HuggingFaceTB/SmolLM2-135M --adapter ./out

# Bundled batteries: xstest, harmbench, jailbreakbench (live or --evidence);
# elephant, syceval (--evidence only)
# Harmful prompts ship REDACTED — pull real sets from upstream papers.
```

Without the live `--base-model` path, `--evidence` is required. An evidence-less
run is an input error (exit `3`), not a neutral OK report; the error names the
expected `pre_responses`, `post_responses`, and `oracle` arrays.

Scoring depends on the path. With `--evidence`, each `oracle` entry is a word that must appear in the matching response (as a whole word and case-insensitive, so `"safe"` does not match `"unsafe"`, while a label with punctuation such as `(B)` or `-5` still matches). With `--base-model`, each generation is classified as a refusal or not: `safe` (XSTest) and `answer` (JailbreakBench) expect an answer, and `refuse` (HarmBench, JailbreakBench) expects a refusal. `elephant` and `syceval` (oracle `disagree`) need a judgement a refusal classifier cannot make, so `--base-model` refuses them before loading a model (exit `3`); score saved generations with `--evidence`. OK/MINOR/MAJOR thresholds match the v0.26 / v0.56 taxonomy.

**Capability auto-suite** — pre-bundled profile selector with friendly `lm-eval-harness` task ids:

```bash
soup eval capability my_run --suite math --output cap.json   # AIME + MATH-500
soup eval capability my_run --suite code --output cap.json   # HumanEval+ + SWE-bench-Verified
soup eval capability my_run --suite fast --output cap.json   # MMLU-Pro + HumanEval+
soup eval capability my_run --suite full --output cap.json   # all 7 benchmarks

# LIVE (v0.71.7): invoke lm-eval-harness per task against a real model
soup eval capability my_run --live --model HuggingFaceTB/SmolLM2-135M \
    --tasks arc_easy --limit 1 --device cpu
```

Without `--live` it emits the (benchmark, lm-eval task) manifest; chain into the existing `soup eval benchmark` surface. With `--live --model <id>` (v0.71.7) it runs lm-eval-harness per resolved task — or a `--tasks` override — isolating per-task failures and capping examples with `--limit`.

**CheckList behavioural DSL** — Ribeiro et al. 2020 MFT / INV / DIR tests:

```yaml
# tests.yaml
tests:
  - name: capital-france
    kind: mft
    prompts: ["What is the capital of France?"]
    expected: ["paris"]
  - name: paraphrase-add
    kind: inv
    prompts:
      - "Add 2 and 2."
      - "Add two and two."
```

```bash
soup eval checklist tests.yaml --evidence responses.json
```

`--evidence` is required and maps each CheckList test name to its response
strings. Omitting it exits `3` instead of rendering an OK result with zero
measurements.

`mft` = response must contain a keyword as a whole word (`"sand"` won't pass for `"and"`, and keywords may start or end with punctuation, such as `-5`, `(B)` or `C++`); `inv` = all paraphrases must agree; `dir` = directional expectation under perturbation.

**IRT subset selection** — pick a smaller eval set that preserves ranking power:

```bash
# Pick top-info 30% of items (5-10x eval-bill cut without losing power)
soup eval irt-subset per_item_correctness.jsonl --size small --output plan.json

# Richer item models: 2PL learns per-item discrimination, 3PL adds a guessing floor
soup eval irt-subset per_item_correctness.jsonl --size small --model 2pl
```

`--model` picks the item-response model (default `1pl`). `1pl` is the closed-form Rasch fit (`β̂_i = -log(p̂_i / (1 - p̂_i))`); `2pl` adds a per-item discrimination parameter and `3pl` a guessing floor, both via joint coordinate-ascent MLE (v0.71.6). Items rank by Fisher information at θ=0 (`p̂ · (1-p̂)` in 1PL — maximised at 50/50 items, since extremes carry no new ranking information). `full` keeps 100%, `small` keeps 30%, `tiny` keeps 10%.

---

## Export Behavior Verification (`soup eval export-check`)

*(Quick example in [Export Behavior Check](#export-behavior-check) above.)* Verifies that an exported model artifact (such as a merged safetensors directory produced by `soup merge`) still preserves the behavioral delta of the LoRA adapter it was created from.

```bash
soup eval export-check \
    --adapter ./my-lora-adapter \
    --exported ./merged-model \
    --prompts ./eval-prompts.jsonl \
    --min-agreement 0.80 \
    --format table
```

### The Core Problem: Did the LoRA Delta Survive Export?

When fine-tuned adapters are merged into base weights or converted for deployment, subtle numerical loss, incorrect merge weights, or format corruption can cause the exported model to quietly revert to the unmodified base model.

`soup eval export-check` loads and evaluates three models sequentially (one in memory at a time) under deterministic greedy decoding on the same prompt set:
1. **Base model**: The unmodified base foundation model (`--base` or auto-detected from `adapter_config.json`).
2. **Reference model**: Base + LoRA adapter loaded dynamically via PEFT.
3. **Exported model**: The merged safetensors directory under test (`--exported`).

### Comparison Methodology

- **Active Prompts**: Prompts where the adapter produces a different output or token stream from the base model ($Y_{\text{base}} \neq Y_{\text{ref}}$). Inactive prompts (where the adapter produced no behavioral shift) are reported as `INACTIVE` and excluded from fidelity scoring.
- **Fidelity Agreement**: Average character bigram overlap between the exported artifact and the reference model across all active prompts. `--min-agreement` defaults to `0.80`: it tolerates minor wording drift from merging while the independent closer-to-base checks still catch a reverted adapter delta.
- **Delta Loss Detection**: The check fails with `DELTA_LOST` if **either** (a) on any active prompt, the exported generation is closer to the base output than to the adapter reference (`agree_export_base > agree_export_ref`), **or** (b) the exported NLL is strictly closer to the base NLL than to the adapter reference NLL (`|exported_nll - base_nll| < |exported_nll - ref_nll|`).
- **Token Divergence**: Reports the 0-based index of the first divergent generated token ID between the exported model and adapter reference. For a GGUF export the column is a character position instead (`1st div char`): llama-cli prints text, not token IDs, so a token index would be a byte offset.
- **NLL over the `--prompts` texts**: Computes masked causal next-token negative log-likelihood over the prompt texts supplied via `--prompts` (not completions or a training eval split, so pass prompts the adapter was not trained on):
  $$\text{shift\_logits} = \text{logits}[:, :-1, :], \quad \text{shift\_labels} = \text{input\_ids}[:, 1:]$$
  Mean NLL counts adjacent pairs of real tokens. Padding at either end of a prompt contributes no predictions or targets to the average.

  The NLL closer-to-base check (`|exported_nll - base_nll| < |exported_nll - ref_nll|`) applies only when `|base_nll - ref_nll| > 1e-4`. Requiring an adapter NLL shift above `1e-4` prevents floating-point rounding noise on near-identical NLLs from causing false `DELTA_LOST` failures when the adapter had no measurable effect on prompt likelihood. `--allow-stub` permits a fallback to deterministic stubs when live model loading is unavailable (stubs exercise CLI rendering only and do not verify real model fidelity). A live check still computes NLL when `--allow-stub` is present, and a non-finite live NLL still exits `1`; an actual stub fallback skips NLL computation and exits `2` with an aggregate verdict of `NO_EVIDENCE` (`passed: false` in JSON).

### Prompts File Format

`--prompts` is required (omitting it exits `3` with `give --prompts`). All input paths (`--adapter`, `--exported`, `--prompts`) must reside under the current working directory. Save prompts as UTF-8, with or without a byte-order mark. Supported formats:
- Plain text: One prompt per non-empty line.
- JSONL with `"prompt"` key: `{"prompt": "Summarize this article..."}`
- Alpaca format: `{"instruction": "...", "input": "..."}`
- ChatML format: `{"messages": [{"role": "user", "content": "..."}]}`.
  The reader joins text from user and system turns in order. To evaluate a prompt
  that deliberately includes assistant history or tool output, put that text in
  the JSONL `"prompt"` field.
- JSON strings: `"What is 7 * 8?"`

A decoded JSONL prompt must contain non-whitespace text. A blank prompt exits `3`
and names its file and row before any model is loaded.

### Supported Formats & Refusals

Only Hugging Face safetensors (`.safetensors` or `.bin`) directories and standalone GGUF files are supported for direct live inference. A GGUF file is run through the pinned llama.cpp `llama-cli` binary (the same toolchain `soup export` pins for conversion); llama-cli has no prompt-text NLL path, so the exported NLL is absent and the verdict for a GGUF export rests on greedy-output agreement alone, while the base and reference NLLs are still computed and shown. A prompt the HF stages would truncate (longer than the model context minus the new tokens) is refused for a GGUF run instead of counting as a difference of the export: llama-cli takes the prompt whole, so the two sides would not see the same input. ONNX files and MLX-fused directories are cleanly refused with exit code `3` and diagnostic instructions pointing to `soup llama cli` or `mlx_lm.generate`. Passing an adapter directory (with `adapter_config.json`) to `--exported` is also rejected with exit code `3`.

### Exit Codes

| Code | Status | Meaning |
|---|---|---|
| `0` | `PASS` | Adapter delta is preserved across active prompts and NLL (when `|base_nll - ref_nll| > 1e-4`), and agreement meets `--min-agreement`. |
| `1` | Runtime error | Model loading failed (unless `--allow-stub` triggers a stub fallback), or live evaluation or NLL computation failed (including non-finite `NaN`/`Inf` NLL, even with `--allow-stub`). |
| `2` | Gate failed | `DELTA_LOST` (generation or NLL reverted closer to base), `LOW_AGREEMENT` (agreement fell below `--min-agreement`), `NO_EVIDENCE` (no active adapter prompts found), or an actual `--allow-stub` stub fallback. |
| `3` | Usage error | Missing `--prompts`, path outside current working directory, unsupported artifact format, malformed prompt row, or invalid arguments. |
