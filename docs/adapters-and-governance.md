# Adapters, Registry & Governance

[← Back to the Soup README](../README.md)

> Adapter lifecycle/management, the model registry, Soup Cans, the data flywheel (`soup loop`), knowledge editing, activation steering, and the supply-chain / governance surfaces (scan, sign, BOM, attest, audit, airgap).

**Contents:**

- [Adapter Lifecycle (`soup adapters {merge,pr,bisect}`, `soup lock`)](#adapter-lifecycle-soup-adapters-mergeprbisect-soup-lock)
- [Data Flywheel (`soup loop`)](#data-flywheel-soup-loop)
- [Knowledge Editing (`soup edit set`, ROME / MEMIT / AlphaEdit)](#knowledge-editing-soup-edit-set-rome--memit--alphaedit)
- [Activation Steering (`soup steer`)](#activation-steering-soup-steer)
- [GRACE Codebook — Lifelong Knowledge Edits](#grace-codebook--lifelong-knowledge-edits)
- [Model Registry & Lineage](#model-registry--lineage)
- [Adapter Management (git for LoRA)](#adapter-management-git-for-lora)
- [Soup Cans (Shareable Recipes)](#soup-cans-shareable-recipes)
- [Bill of Materials (`soup bom emit`)](#bill-of-materials-soup-bom-emit)
- [Provenance Attestations (`soup attest emit`)](#provenance-attestations-soup-attest-emit)
- [EU AI Act Annex XI/XII Auto-Doc (`soup train --annex-xi`)](#eu-ai-act-annex-xixii-auto-doc-soup-train---annex-xi)
- [Audit Log (`soup audit-log`)](#audit-log-soup-audit-log)
- [Reproducibility Receipt (`soup train --repro-receipt`)](#reproducibility-receipt-soup-train---repro-receipt)
- [Adapter Backdoor Scanner (`soup adapters scan`)](#adapter-backdoor-scanner-soup-adapters-scan)
- [Adapter Sign + Verify (`soup adapters sign` / `verify`)](#adapter-sign--verify-soup-adapters-sign--verify)
- [Strict Safetensors Mode (`soup adapters check-safetensors`)](#strict-safetensors-mode-soup-adapters-check-safetensors)
- [Pre-Flight Adapter Health Audit (`soup adapters check`)](#pre-flight-adapter-health-audit-soup-adapters-check)
- [Namespace Pinning (Anti-AI-Jacking)](#namespace-pinning-anti-ai-jacking)
- [License-Conflict Matrix at Merge](#license-conflict-matrix-at-merge)
- [Airgap Bundle (`soup airgap-bundle`)](#airgap-bundle-soup-airgap-bundle)

---

## Adapter Lifecycle (`soup adapters {merge,pr,bisect}`, `soup lock`)

v0.57 shipped `adapters diff / merge / blame / branch`. v0.67 finishes the lifecycle: evolutionary merge driven by your eval, GitHub-shaped PRs for adapter review, a shared `soup.lock` for team reproducibility, and binary-search bisect over training history.

`adapters merge` and `adapters arithmetic` refuse an `--output` that names one of their input adapters (including `./A`, an absolute path, a case alias on Windows or a hard link) and exit before touching it; write to a new directory instead.

```bash
# 1. Evolutionary merge: search the simplex of merge weights via CMA-ES.
#    v0.71.4 makes this a LIVE loop — each candidate is merged, scored against
#    --eval, and the best blend is written to --output.
soup adapters merge \
  adapter-finance/ adapter-medical/ adapter-legal/ \
  --strategy cmaes \
  --eval evals/domain_mix.yaml \
  --budget 1h \
  --population 8 \
  --max-generations 20 \
  --output merged/

# 1b. One-shot merge with a live canary verdict (v0.71.4). Scores the merged
#     adapter vs the first input → OK / MINOR / MAJOR; --strict-verdict exits 2
#     on a MAJOR regression. A pre-scored canary suite needs no model load.
soup adapters merge adapter-a/ adapter-b/ -o merged/ \
  --canary evals/canary.json --strict-verdict

# 2. Render the merge as a GitHub PR for review (eval deltas + sample diffs).
soup adapters pr "merge: 3-domain blend" \
  --base-sha $(git rev-parse HEAD) \
  --adapter merged/ \
  --eval evals/deltas.json \
  --samples evals/samples.json \
  --dataset-diff data/diff.txt \
  --format markdown -o pr.md

# 2b. Post it straight to a GitHub PR comment (v0.71.4). Auth via GITHUB_TOKEN
#     / GH_TOKEN; uses `gh api` under the hood (no secret leaks to the child).
soup adapters pr "merge: 3-domain blend" \
  --base-sha $(git rev-parse HEAD) --adapter merged/ \
  --eval evals/deltas.json --push your-org/your-repo#42

# 3. Lock a reproducible run state. Closure = sha(base + dataset + env).
soup env lock                                     # v0.64 — capture env hash
soup lock write \
  --base-model meta-llama/Llama-3.1-8B \
  --base-sha $BASE_SHA \
  --dataset-sha $DATA_SHA \
  --env-hash $(jq -r .closure soup-env.lock) \
  -o soup.lock
# Teammates re-check the lock; exit 2 on drift.
soup lock check soup.lock \
  --base-model meta-llama/Llama-3.1-8B \
  --base-sha $BASE_SHA --dataset-sha $DATA_SHA --env-hash $ENV_HASH

# 4. Bisect a training history to find the step that broke an eval.
soup adapters bisect \
  ckpt-step-100 ckpt-step-200 ckpt-step-400 ckpt-step-800 \
  --eval-command "soup eval custom --model {ckpt} --tasks eval.jsonl" \
  -o bisect.json
# Exits 2 on BROKEN_AT — pipe into `soup adapters blame` for attribution.
```

CMA-ES is pure-Python (no `cma` dependency); the eval is operator-supplied via a closure so any scoring code works. PR rendering escapes Markdown table cells, so crafted metric names cannot inject table rows or links. The lockfile composes with v0.64 `soup env lock` — drift in any of `{base_model, base_model_sha, dataset_sha, env_hash, closure_sha}` exits 3 (`soup_version` and `created_at` are advisory-only). Bisect splits its command template with native platform quoting before replacing
`{ckpt}` inside each argument, and runs an argv list without a shell. A fixed program is
checked before the first probe, including a program given with its path; bare names use
only absolute `PATH` directories. An unstartable program exits 2 without a verdict or
output file, including one named by the checkpoint. An actual nonzero exit or a timeout
still counts as a failed probe.

VeRA / VB-LoRA bank storage (`soup_cli.utils.vector_bank`) supports live multi-tenant serving,
and `task='moe_lora_routing'` trains the live sparse per-token MoLE gating kernel.


## Data Flywheel (`soup loop`)

The full *production traces → preference pairs → Eval-Gated DPO → canary deploy → rollback* loop, driven from a single CLI. Connects v0.26 Trace-to-Preference + Eval-Gated Training + Registry lineage + Quant-Lobotomy verdicts + Soup Cans + v0.25 Autopilot + v0.54 Advise + v0.55 Eval Design + v0.56 Diagnose.

```bash
# One-time setup
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --monthly-budget 50usd --max-runs-per-day 3

# The check before rollout (--verify, default ship) is a soup ship verdict of
# the newly trained adapter against the production version: the base model, or
# base + the production adapter when the served model is one. --eval is then a
# soup ship task-eval JSONL (one {"prompt", "expected"} object per line);
# with --verify eval-gate it is an eval-gate suite YAML (suite + tasks).
# init --pre-wired and watch --pre-wired refuse an --eval file the check cannot
# run, a `soup eval lock` design file included. A verdict that could not be
# reached is SKIPPED: nothing rolls out, and the reason is saved in the
# iteration record (soup loop replay <iteration-id>).

# Inspect counters + status
soup loop status

# Run the daemon (foreground)
soup loop watch --poll-interval 300

# Pre-wired production stages (v0.71.4): real traces → training → eval-gate → canary,
# instead of the v0.58 no-op stubs. Opt in once via `loop init --pre-wired` or
# per-run via --pre-wired. Pack each iteration as a shareable Soup Can with
# Registry lineage via --pack-cans.
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod --pre-wired
soup loop watch --pre-wired --pack-cans --poll-interval 300

# The train stage starts from --base-model, the registry entry's base model
# (registry://<id>), the base_model_name_or_path of a served LoRA adapter
# directory, or the served model itself. When none is known,
# `init --pre-wired` and `watch --pre-wired` refuse instead of training a stand-in.
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --pre-wired --base-model Qwen/Qwen2.5-0.5B-Instruct

# The harvest reads conversation logs from SOUP_LOOP_TRACE_DIR, else --trace-dir
# (saved in loop.yaml), else .soup-loops/traces. The served model path is never
# read as a trace directory. `soup loop init` prints which one applies.
# A pair needs a thumbs-up and a thumbs-down answer to one prompt; serve trace lines
# carry no feedback yet, so today the pairs come from --thumbs-db.
soup serve --model ./base --trace-log .soup-loops/traces/serve.jsonl
soup loop init ./base --eval evals/tasks.jsonl --baseline registry://prod --pre-wired

# Learn from Soup's own serving (#1440): the pre-wired harvest also reads the
# thumbs `soup serve --record-thumbs` captures through POST /v1/thumbs, pairing
# the latest thumbs-up and thumbs-down answer per prompt. Matching answer
# texts yield no pair, even when older distinct answers exist. The database must
# stay under cwd and exist as a thumbs database: start the serve first, or
# `soup loop watch` refuses, naming the field.
soup serve --model ./base --record-thumbs ./rl.db
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --pre-wired --thumbs-db ./rl.db
# or per run, overriding loop.yaml:
SOUP_LOOP_THUMBS_DB=./rl.db soup loop watch --pre-wired

# Train only on news: loop.yaml keeps a data cursor (`soup loop status` shows it as
# new_data_since), the newest feedback the version in PRODUCTION was trained on. A pair is
# new when the newer of its thumbs-up and thumbs-down is later than the cursor. An iteration
# trains once at least --min-new-pairs (default 1) pairs are new, else it is skipped
# (not_enough_new_data in its record; an sft loop with a feedback log counts new edits and
# new rated answers instead, see below); it then trains on ALL pairs, since every run starts
# a fresh LoRA from the base model. The cursor follows production: it moves when the canary
# that used the rows is PROMOTED, and `soup loop rollback` returns it to the previous
# production's; the rows of a candidate that was thrown away (DON'T SHIP, a withdrawn or
# rolled-back canary, a canary that never started) are new again. What triggers training
# counts feedback newer than the later of that cursor and the newest feedback a training run
# read, promoted or not (attempt_cursor_ts in loop.yaml), so a rejected run is not repeated on
# its own rows every poll, and never after a skipped or failed one. Without the cursor the
# cycle after a promotion would retrain on the same feedback and start another canary.
# A loop.yaml from before takes its cursor as production's.
# A serve log line without a usable "ts" counts as new only until the cursor is first set.
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --pre-wired --thumbs-db ./rl.db --min-new-pairs 20

# Learn from feedback, with any method. An application writes one conversation record per
# answer to the trace directory (id, ts, messages, response, adapter, ...) and one feedback
# record per action to .soup-loops/feedback.jsonl (response_id = the answer's id; kind thumb,
# rating, edit or comment). --feedback-log (saved in loop.yaml) or SOUP_LOOP_FEEDBACK_LOG
# names another file. For thumb, rating and edit the latest line per answer wins; a null
# value or a null edited_text clears it; comments accumulate; feedback about an answer that
# is not logged is ignored (and counted); a line with an unknown schema_version is skipped.
# One harvest builds three datasets, and --train-method picks the one the loop trains on:
# sft for a NEW loop (a loop.yaml that has no train_method, or says dpo, keeps training dpo).
# --min-new-pairs then counts new rows of that dataset, except for an sft loop with a
# feedback log (below).
#   sft  the edited text as the answer to the prompt, and every answer without a real edit
#        whose newest label is good: a thumb up or a rating of 4-5 in the feedback log, an
#        `up` thumb in the --thumbs-db database (the newest thumb per prompt and answer), a
#        `thumbs_up` serve trace. An answer that was only rated bad gives no training row. The
#        same prompt and answer count once. It trains with the recipe below (lr 2e-4, 8 epochs,
#        LoRA r 64 / alpha 128 on all linear modules, micro-batch 2 x accumulation 4, seed 42);
#   dpo  an edit is a pair (chosen = the edited text, rejected = the answer), next to the
#        pairs from serve traces and the thumbs database;
#   kto  the answer as given, labelled by thumbs (+1 good, -1 bad) and ratings (4-5 good,
#        1-2 bad, 3 nothing), the newest of them deciding, and an edit's text as a good row
#        next to the original as a bad one.
# An edit wins, for every method: for an answer with a real edit (one that differs from the
# answer after trimming) the latest edit decides, whatever thumbs or ratings say before or
# after it. sft trains on the edit and not on the original, dpo takes the edit as chosen and
# the original as rejected, kto labels the edit good and the original bad; a later thumbs-up
# never makes the original good, and an answer a person corrected is not trained on as it was
# when a thumbs database or a serve trace liked it. Thumbs and ratings decide only for an
# answer without a real edit, by the newest of them in file order. A prompt is the logged
# conversation without the answer (a thumbs-database or serve-trace prompt is one user turn).
# A row is new when the newest feedback line it came from is later than the data cursor. The
# kto config trains with batch_size 2: soup train refuses a KTO batch of 1 (#1420).
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --pre-wired --feedback-log ./app-data/feedback.jsonl --train-method kto

# Init creates .soup-loops/adapters (owner-only) for the trained adapters, so the
# serve command below starts without making the directory by hand.
# When an sft loop has a feedback log (the file exists), training starts at --min-new-edits
# (default 8) NEW edits or --min-new-rated (default 30) NEW rated answers, whichever comes
# first; --min-new-pairs does not apply to it. A new edit is a real edit whose feedback is
# later than the data cursor; a rated answer is one with any thumb, rating (a 3 too) or real
# edit, in force. An answer with a real edit counts by its edit alone: a thumb added to it
# later is not news. Both counts are in the harvest result as new_edits and new_rated. A
# skipped iteration says: not_enough_new_data: 3 new edits (needs 8) and 12 new rated answers
# (needs 30) since the last training run. A run consumes every rated answer, also the ones
# that gave no sft row (a thumb down), so the cursor moves past them. `soup loop status` shows
# both thresholds. Without a feedback log, and for dpo and kto, --min-new-pairs applies.
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --pre-wired --feedback-log ./app-data/feedback.jsonl --min-new-edits 4 --min-new-rated 20

# The sft training recipe is configurable. The pre-wired train stage renders it into the
# soup.yaml it trains with (training.lora.target_modules, .r, .alpha, training.lr, .epochs,
# .batch_size, .gradient_accumulation_steps, .seed, .quantization); dpo and kto keep their own
# fixed settings. Nine keys, each set by a flag at init and stored in .soup/loop.yaml under
# "sft_recipe" only when given:
#   --sft-target-modules  all-linear, auto (the config schema's default: no target_modules
#                         is written) or a comma-separated list of module names, for example
#                         q_proj,v_proj (loop.yaml: "all-linear" or a list; null = auto)
#   --sft-lora-r          LoRA rank, 1 to 1024            (loop.yaml: lora_r)
#   --sft-lora-alpha      LoRA alpha, 1 to 4096           (loop.yaml: lora_alpha)
#   --sft-lr              learning rate, above 0 and at most 1, for example 2e-4 (loop.yaml: lr)
#   --sft-epochs          epochs, 1 to 100                (loop.yaml: epochs)
#   --sft-batch-size      per-device micro-batch, 1 to 1024 (loop.yaml: batch_size)
#   --sft-grad-accum      gradient accumulation steps, 1 to 1024
#                         (loop.yaml: gradient_accumulation_steps)
#   --sft-seed            training seed, 0 to 4294967295  (loop.yaml: seed)
#                         The last three are always written into the config, so a run
#                         inherits none of them from the schema (batch "auto", no seed): the
#                         built-in recipe is micro-batch 2 x accumulation 4 (8 rows per
#                         optimizer step) and seed 42. A run that inherited batch 1 trained
#                         the same rows for 152 optimizer steps instead of 80 at lr 5e-4, and
#                         its quality fell (format_json 1.00 to 0.775).
#   --sft-quantization    4bit, none or auto              (loop.yaml: quantization)
#                         4bit and none are written as they are and never overridden. auto
#                         is decided when training starts, right before the soup.yaml is
#                         written: need = parameter count x 2 bytes x 5 (a bf16 base plus
#                         its adapter, optimizer state, gradients and activations); free =
#                         free VRAM of the CUDA device, asked of torch (mem_get_info) in a
#                         short-lived subprocess with a 60 s timeout, so the loop process
#                         itself never imports torch or holds a CUDA context. With CUDA and
#                         need <= free the config says quantization: none, otherwise 4bit.
#                         So auto picks none only when the model fits, and with none soup
#                         train loads the frozen base in the checkpoint's own dtype.
#                         The parameter count is read without loading weights: the
#                         safetensors headers of a local model directory (a symlink is
#                         refused), else the Hub's header-only metadata for a repo id (not
#                         asked when HF_HUB_OFFLINE is set), else what the Hugging Face cache
#                         holds of the repo: its cached safetensors headers, else its cached
#                         config.json (an estimate). So offline, a cached base is still
#                         measured; a size in the repo name is not a count. An unknown count,
#                         no CUDA device, no torch, or a probe that fails or times out also
#                         gives 4bit. The iteration's notes and the train line of
#                         progress.jsonl say which, for example "sft quantization auto:
#                         none (need 3.0 GB, free 7.1 GB)" or "sft quantization auto: 4bit
#                         (parameter count unknown: the Hub is offline and the cache has no
#                         config.json or weights to count)".
# The recipe also writes data.max_length from the rows it just built, so that soup train's
# hardware-fit gate prices the run that will happen and not 2048 tokens per row: the longest row
# of the dataset in tokens of the BASE model's tokenizer (the chat template applied for sft), plus
# 16, rounded up to a multiple of 64, never below 64 and never above the schema default (2048;
# a longer row is cut by the trainer as before). The tokenizer is loaded in a short-lived child,
# not in the daemon. The iteration's notes say which value and why ("max_length: 64 (longest of
# 26 rows is 25 tokens, +16, rounded up to a multiple of 64, ceiling 2048)"), or that the
# default stayed because the tokenizer could not be loaded ("max_length: 2048 kept, the longest
# row could not be measured (...)"). The gate is not bypassed, and the loop never passes
# --allow-oom-attempt. On an 8 GB card the unmeasured default is refused by the gate: a 0.6B
# model on 26 rows of 25 tokens was predicted at 21.7 GB there and peaks at 1.2 GB.
# A key the loop.yaml does not name keeps the built-in value, so a partial recipe overrides only
# what it names, and a loop.yaml from before the field loads with the built-in recipe. The
# built-in recipe is the one the fit runs of 2026-11-06 chose (candidate B in bf16):
# all-linear, LoRA r 64 / alpha 128, lr 2e-4, 8 epochs, micro-batch 2 x accumulation 4, seed
# 42, quantization auto, where the loop used to train lr 1e-4, 5 epochs, LoRA r 64 / alpha 16
# on the schema's default modules. The learning rate is 2e-4, not the fit runs' 5e-4: in a study
# on one project (13 harvested rows, one seed, a 0.6B model), both runs at 5e-4 regressed a format
# suite by 0.10 to 0.175 with and without replay, and all five runs at 2e-4 or 1e-4 kept both
# quick suites within 0.05; whether the lower rate still learns the corrections as well was not
# measured. A loop.yaml that stores its own lr keeps it, and --sft-lr overrides. A loop that must not move if a later release changes the
# built-in recipe names every key. A value out of range, a bool where a number goes, or a key
# that is not one of the nine is refused (init exits 2 naming the flag; reading a loop.yaml
# with a bad "sft_recipe" fails the command with the reason). The flags are refused for a
# loop that does not train sft: they would change nothing. `soup loop status` shows the
# effective recipe in one sft_recipe row and which keys come from loop.yaml.
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --pre-wired --sft-target-modules all-linear --sft-lora-r 16 --sft-lora-alpha 32 \
    --sft-lr 2e-4 --sft-epochs 5 --sft-batch-size 2 --sft-grad-accum 4 --sft-seed 42 \
    --sft-quantization none

# Paraphrases of the corrections (for the loop's verdict). Before it trains, the pre-wired
# train stage asks a chat model for two paraphrases of the prompt (the last user message) of
# every edit it trains on that has none yet, and appends them to
# .soup-loops/paraphrases.jsonl (docs/loop-formats.md, paraphrase). A later check asks the NEW
# version the paraphrases instead of the original prompt, to see whether it learned the
# correction. An edit is asked once: its line is reused by every later iteration, so every
# version is checked against the same questions (only an edit whose prompt changed is asked
# again). They are never training data: no dataset reads that file. A paraphrase is dropped
# when it is the prompt again apart from case, punctuation and spacing (same_as_prompt) or
# holds at least half of the words the correction added (leaks_answer: the content words of
# the edit that the answer it corrected lacked, all of its content words when that is fewer
# than two). When fewer than two survive, the model is asked once more; an edit with none
# left gets no line. The iteration's notes say what happened, for example
#   paraphrases: 12 new for 6 edits, 3 dropped (same_as_prompt 1, leaks_answer 2)
# and, when more than half of the paraphrases asked for were dropped,
#   paraphrases mostly dropped: a small served model paraphrases poorly; set soup loop init
#   --paraphraser-model
# Who writes them:
#   --paraphraser-endpoint <url> --paraphraser-model <name>
#       an OpenAI-compatible chat endpoint (a base URL, with or without /v1) and the model
#       name sent to it; both or neither, stored in loop.yaml. The URL is checked like
#       SOUP_LOOP_SERVE_ENDPOINT: http on this machine, https on the LAN, no credentials, no
#       query. It is sent no token. Name a larger model than the served one here: a small
#       served model paraphrases poorly.
#   neither flag
#       the loop's own serve endpoint (SOUP_LOOP_SERVE_ENDPOINT), with the tool token
#       (SOUP_TOOL_AUTH_TOKEN) and the header "X-Soup-Internal: loop-check". soup serve then
#       answers as it answers unkeyed traffic (the stable side), writes no conversation record, writes no
#       thumbs, never routes the request to a canary bucket and does not count it in the
#       canary statistics (docs/serving-and-export.md). Without the header the questions the
#       loop asks would be logged like a user's and could come back as training data.
#       Naming the loop's own server as --paraphraser-endpoint is the same: the call is made
#       the internal way. The response must echo the header: a soup serve older than the
#       header ignores it and would record the call, so without the echo the step stops and
#       the note says to restart soup serve from the same version.
# With neither reachable (no endpoint, or no token), no paraphrases are written and the
# note says so and names the flags. The step never stops training: an endpoint that does not
# answer ends the step (the first failure is the note) and training goes on. Every request
# reads at most 64 KiB of the reply and times out after 120 s.
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --pre-wired --paraphraser-endpoint http://127.0.0.1:11434 --paraphraser-model qwen2.5:7b

# The loop's verdict (--verify ship, the default for a new loop) is `soup ship --gate loop-v2
# --corrections FILE --held-out FILE`: did the new version learn the corrections people made,
# and did it keep the edits held out of training? Both files are built from the iteration's
# edits and written atomically under .soup-loops/verdicts/ (<run>.corrections.jsonl,
# <run>.held-out.jsonl; both are passed even when empty); the evidence soup ship measures goes
# into the iteration line (verdict.gate, .corrections, .held_out; docs/loop-formats.md). The
# rules are shared with the consuming application, so both programs split the same
# edits:
#   the holdout split  the key of a corrected answer is the content of the last user message of
#                      its conversation, text.strip().casefold(); the edit is held out iff
#                      int(sha256(key), 16) % 100 < 30 ("How do I reset my password?" is 87,
#                      "Straße öffnen – wie?" 12). Thumbs and ratings are never held out.
#   one iteration      a held-out edit is kept out of training in exactly ONE iteration, the
#   aside, then        first one that trains (one that trains nothing, or whose training
#   graduation         failed, does not use it up) and is that iteration's held-out check.
#                      From the next iteration on it trains, counts in the corrections check
#                      and is never kept aside again, whatever the verdict was
#                      (dataset.graduated counts them). The held-out check is `not_measured`
#                      below 5 edits and `weak` below 10, and it fails only on a significant
#                      worsening, so at the default trigger it is often not measured at all:
#                      the verdict then says `held-out edits not checked: N of 5 needed` and a
#                      SHIP must not be read as "the held-out edits passed".
#                      .soup-loops/holdout.jsonl records which
#                      edit was kept aside or graduated in which iteration (append only).
#   the plan-time wait the edits that would train in a cycle are the new ones (newer than the
#                      lineage cursor above) left after the keep-aside, plus the graduated ones.
#                      None: nothing to check, the usual trigger (30 rated answers) decides.
#                      One to four: nothing is trained and no GPU is spent, the iteration's
#                      note, a progress line and the `waiting` row of `soup loop status` say
#                         Waiting: 4/5 trainable corrections (2 more kept aside for checking) · 41 new ratings
#                      and the edits keep accumulating. Five or more: it trains, if the usual
#                      trigger allows it.
#   canary_decides     with no corrections to check and the general suites holding, soup ship
#                      says DON'T SHIP with canary_decides: true. The loop still deploys the
#                      candidate to a canary and its ratings decide ("No corrections to check -
#                      the canary's ratings decide"). Any other DON'T SHIP stops. A loop without
#                      a feedback log has no ratings, so such a canary is judged by request
#                      errors alone.
# A loop on --verify eval-gate keeps nothing aside and does not wait for corrections.
soup loop init registry://abc12 --eval evals/tasks.jsonl --baseline registry://prod \
    --pre-wired --verify ship

# Unpack a recorded iteration's Soup Can for what-if analysis (v0.71.4). The iteration ID is
# required: --extract without one exits 2 and creates nothing (plain `soup loop replay` lists IDs).
soup loop replay iter-20260515T120000-abcdef01 --extract ./iter-dump

# Background subprocess (no shell). It writes .soup/loop.pid, next to loop.yaml, as JSON:
# {"pid": N, "started_at": "<UTC ISO 8601>", "log": ".soup/loop.log"}; read it with
# `jq .pid .soup/loop.pid`. The child's stdout and stderr are appended to .soup/loop.log
# (never truncated). The log is rotated at 10 MB, and one old file is kept as
# .soup/loop.log.1 (an older one is replaced): when --detach starts, and by the running
# daemon itself at each watch cycle, without stopping. A foreground watch rotates
# nothing. The PID file is created exclusively before the daemon is spawned, so two --detach started at once cannot both win. While the PID file names a live process a second --detach is
# refused (exit 2, naming the pid and the file), and so is a foreground `soup loop watch`
# (it only reads the file and never writes it, so two foreground watches in two terminals are
# not guarded against each other); a stale file, whose process is gone or
# that does not parse, is replaced with a notice. A recycled pid reads as alive, so if
# the pid in the file is not a loop daemon, delete the file. The child removes the file
# when it exits normally, but only if the file still holds its own pid; a killed child
# leaves a stale file, which the next --detach replaces. The child runs in its own session
# (POSIX) or process group without a console (Windows), with stdin on the null device, so
# closing the terminal or Ctrl+C there does not reach it. There is no `stop` command yet.
# A loop.yaml that is gone or invalid stops the daemon with a reason in its log and exit 1; a
# permission denial or a locked file is retried next cycle. The status, pause, resume, set,
# canary, and rollback commands print one diagnostic and exit 1 if a loop.yaml read or update
# error such as permission denial persists after any I/O retries. A writer lock timeout still
# exits 1; a missing state file or invalid state or setting still exits 2. The train and ship
# children write their output to
# .soup-loops/adapters/<run>.train.log and .soup-loops/verdicts/<run>.ship.log (iteration.json:
# train_log, verify_log); only the last lines go into a failure note. On Windows every child
# the loop starts (train, ship, and the short probes for free VRAM and for the tokenizer) gets
# CREATE_NO_WINDOW: a detached daemon has no console, and a child that got a console window of its
# own died with exit 3221225786 (0xC000013A, STATUS_CONTROL_C_EXIT) and no message. A child that
# ends by a signal or an NTSTATUS is named in last_failure (for example "train failed (exit code
# 3221225786 (STATUS_CONTROL_C_EXIT 0xC000013A: ...)"); POSIX is unchanged.
# A top-level key that loop.yaml does not support is invalid too: `soup loop status` names the
# key and, when possible, the closest supported field, and leaves the file untouched. Every
# `soup loop` command that reads this state exits 2; a running `soup loop watch` stops, and
# `soup serve` disables canary traffic and logs a warning. Remove or correct the key before
# resuming the loop; the canary route stays off until then.
# A training run that failed is not started again on every poll: the same inputs (the dataset,
# the method, the base model and the recipe) wait 5 minutes after the first failure, 30 minutes
# after the second, and after the third the loop holds. A held loop trains again when the inputs
# change (new feedback makes a new dataset) or when `soup loop resume` clears the hold. The notes
# of a waiting cycle start train_backoff: or train_held:, and `soup loop status` shows a
# train_retry row. A dataset over 256 MiB is fingerprinted from its size and its first
# and last chunks, and an unreadable one from its path, so their failures are held too;
# over the cap a change keeping the size and both ends is not seen, and such a hold ends
# only with `soup loop resume`.
# A refused deploy keeps its trained candidate and waits 5 minutes before its second attempt,
# then 30 minutes before its third. After a third refusal, it holds the candidate until
# `soup loop resume`; for a SHIP candidate, the data cursor advances on success or that terminal
# hold, not while the deploy is waiting.
# `soup loop status` shows a `pending_deploy` row for the waiting, due or held state, and the
# cycle notes start with deploy_backoff: or deploy_held: while applicable.
# If `SOUP_LOOP_SERVE_ENDPOINT` is missing when a saved deploy retry is due, the candidate,
# cursor and retry count are kept. The status shows why the last poll waited. When the endpoint
# is available again, the loop retries that same candidate.
# A stage that RAISES (the cost, harvest, train or gate stage: a locked thumbs database, a
# directory that went away) does not stop the daemon. The cycle is recorded as failed with the
# stage's name and the exception's type in last_failure and the iteration, the traceback goes to
# .soup/loop.log, and non-deploy failures share one loop-wide streak: 5 minutes after the first,
# 30 minutes after the second, then held after the third if the streak includes a raised non-deploy
# stage, including a raised train stage, even when stages alternate. Returned training failures
# also count in that streak, but a streak made only of those does not hold the loop: `failed_train`
# still owns its dataset-specific retry and hold, so a changed dataset can run without
# `soup loop resume`. This
# retry record does not replace the dataset-specific training retry; waiting notes start
# `stage_backoff:` or `stage_held:`. A deploy that raises is retried like a refused deploy (three
# attempts). Ctrl+C and SystemExit still stop the daemon. The streak counts consecutive cycles
# ending in a raised non-deploy stage or failed training. Any cycle with no failure clears it,
# including an idle poll and a non-OK gate. A cycle skipped by a retry hold preserves it. Pending
# deploy retries do not add a failure and clear the streak if nothing else failed; deploy failures
# use their own record. `soup loop status` shows it in `stage_retry`; `soup loop resume` clears both
# `stage_retry` and `train_retry`.
# Every Python child of the loop (the detached daemon, train, ship and the probes) starts with -P,
# so a file in the project directory named like a library is not imported by it, and the loop's
# JSONL logs are created owner-only (0600) on POSIX; on Windows the folder's permissions apply.
soup loop watch --detach

# A poll that finds nothing to train (not enough new feedback, a wait, a hold) writes no
# iteration line and no iter-* directory and bumps no counter, so it does not use up
# --max-runs-per-day: .soup/loop.yaml keeps the time and the reason of the latest one,
# and `soup loop status` shows it as last_idle_poll. A failed train, a DON'T SHIP verdict
# and a deploy retry did something: each is an iteration and keeps its line.
# `soup loop status` has a daemon row: "running (pid N), log .soup/loop.log",
# "not running", or "not running (stale pid file)". It only reads the file. When loop.yaml
# names a production adapter it also has a server row: it asks SOUP_LOOP_SERVE_ENDPOINT's /health
# which adapter is active and says "serving production NAME", "NOT serving production NAME" (a
# restarted server answers with the base model; the row names how to go on), "serving OTHER",
# "not reachable", or "not checked" (no endpoint in that shell).
soup loop status

# The deploy stage loads a SHIP-verdict adapter into the running server
# (POST /v1/adapters/load on SOUP_LOOP_SERVE_ENDPOINT, which needs soup serve
# --adapter-dir and its --tool-auth-token) and starts a canary: the adapter gets
# --canary-traffic (default 5%) of keyed traffic; unkeyed traffic stays on
# production. While the canary runs, watch starts no new iteration. At 30 canary
# answers the next cycle decides: OK promotes it (unkeyed traffic is switched to
# it and it becomes the router's stable side), MAJOR withdraws it and production
# never changed. A promotion is written in this order: the server switch (if the
# server refuses, nothing is recorded as promoted and the cycle ends there: nothing is
# harvested or trained on top of the refused canary, no counter moves, no data cursor
# advances, `soup loop status` shows the refusal as `last_failure` and the next poll asks
# the server again), then .soup/loop.yaml (atomic, under
# the lock, at the moment of the promotion, not when the cycle ends: the cycle goes on
# into the next harvest, train and ship), then versions.jsonl and the iteration's
# closing line. loop.yaml decides which version is production. A watch that was
# stopped between two of those writes finishes the promotion when it starts (the version
# line and the closing line are written from loop.yaml, or loop.yaml is promoted
# from a version line it lacks, if nothing moved meanwhile) and says so in progress.jsonl;
# a mismatch it cannot finish is reported, not touched. `soup loop status` has a
# `promotion` row that names the mismatch (it writes nothing), and its `server` row names a
# server that serves a canary loop.yaml has not promoted. Give the loop the server's token: --tool-auth-token, or
# SOUP_TOOL_AUTH_TOKEN to keep it out of the shell history. A --detach child gets
# it through its environment (so does the train stage's `soup train` child, which
# ignores it). soup serve has no TLS and the loop refuses plain http off-loopback,
# so run the loop on the serving box against loopback, or put a TLS-terminating
# proxy in front.
soup serve --model ./base --adapter-dir .soup-loops/adapters --tool-auth-token "$TOKEN" &
SOUP_LOOP_SERVE_ENDPOINT=http://127.0.0.1:8000 SOUP_TOOL_AUTH_TOKEN="$TOKEN" soup loop watch --detach

# Go back to the version that was production before the last promotion (points
# unkeyed traffic back and withdraws a running canary). With nothing promoted yet it
# withdraws a running canary and the served model keeps all traffic; with no canary
# either, it is refused.
SOUP_LOOP_SERVE_ENDPOINT=http://127.0.0.1:8000 SOUP_TOOL_AUTH_TOKEN="$TOKEN" soup loop rollback

# Start serve with the candidate loaded, then promote it at 5% traffic. The command refuses an
# adapter whose last verdict was DON'T SHIP (the latest line of the iteration that trained it in
# iterations.jsonl, or a verdict file .soup-loops/verdicts/<adapter>.json) and exits 2 naming the
# adapter. The check also recognises paths to a direct checkpoint directory and spelling variants
# of the adapter name on a case-insensitive filesystem.
# --allow-dont-ship canaries it anyway, and the override is recorded in loop.yaml
# (canary_override), in the canary start line of progress.jsonl and, if the canary is promoted,
# in the promotion's note and its line in versions.jsonl. An adapter the loop has no verdict for
# (trained by hand, verified by a hand-run soup ship with another file name) is not checked.
soup serve --model ./base --adapters candidate=./candidate
soup loop canary candidate --traffic 5% --autoroll-on-regress

# Pause/resume the daemon between iterations (atomic state flip). resume also clears a
# failed-train hold (`train_retry`), a raised-stage hold (`stage_retry`), and a deploy hold
# (`pending_deploy`); it resets saved-candidate deploy attempts and reports `deploy hold cleared`,
# paused or not.
soup loop pause
soup loop resume

# Replay any recorded iteration
soup loop replay iter-20260515T120000-abcdef01
```

The data formats the cycle passes between serving, feedback, training and rollout are defined in [Loop data formats](loop-formats.md).

The whole cycle on a real model (a CUDA card, SmolLM2-135M, DPO, real `soup train` and `soup ship`, a real adapter load, canary, promotion and rollback; minutes) is `tests/test_loop_end_to_end_smoke.py`. Run it with `python -m pytest -m smoke tests/test_loop_end_to_end_smoke.py -q --no-cov -p no:cacheprovider`: `-m smoke` is required, because the repository's default `-m 'not smoke'` deselects the file and the same command without it exits 5 with `1 deselected`.

State lives in `.soup/loop.yaml` (atomic write, cwd-contained, symlink-rejected). Per-iteration manifests under `.soup-loops/<iter-id>/iteration.json` are laid out so a v0.26 Soup Can can wrap them directly.

**What the loop writes.** Besides the manifests, `soup loop` appends to three logs in
`.soup-loops/`, in the formats of [Loop data formats](loop-formats.md):

- `iterations.jsonl`: one line when an iteration is recorded, and another for the same
  `iteration_id` whenever its outcome changes later (canary, promoted, rolled back); the
  latest line wins. The line and the manifest are built from the same record.
- `versions.jsonl`: one line per change of the active version. `soup loop init --pre-wired`
  (or the first `soup loop watch` cycle) writes the `initial` line; a promotion by the
  watch daemon is `promote`, actor `loop`; `soup loop rollback` back to an earlier version
  is `rollback`, actor `user`. A canary that is withdrawn, or started with `soup loop
  canary`, changes no version and adds no line. The version number lives in `loop.yaml`
  (`production_version`, `latest_version`).
- `progress.jsonl`: stage events (`harvest`, `train`, `verdict`, `deploy`, `canary`,
  `promote`, `rollback`). While a canary waits for ratings, each watch cycle adds one
  `canary` line whose `done` is the rated canary answers and `total` the 30 the verdict
  needs. An iteration with nothing to train adds no stage lines.

The files are append only, each line written by one `write` call, so another program
(a desktop application) can append to the same files. **Run one loop per project:** two
`soup loop watch` processes on one `.soup/loop.yaml` would race on the version counter, and
the loop takes no lock. A log that cannot be written (disk full, a symlink in the way) is a
warning and a note on the iteration, and never stops the loop. Do not run two `soup`
versions against one project: an older one drops the version counter when it saves
`loop.yaml`. See [Loop data formats](loop-formats.md#what-soup-loop-writes) for how each
file is filled.

Canary routing is available on the transformers backend when the candidate name was
loaded with `soup serve --adapters` or `POST /v1/adapters/load`. Send a stable key as the
`conversation_id` field or `X-Conversation-Id` header on
`POST /v1/chat/completions`; requests without a key keep the normal active-adapter
behavior. The router hashes the key, so every request in one conversation stays in
the same stable or canary bucket. An explicit `adapter` field still takes precedence.

Completed generations and generation errors are accumulated separately for the two
buckets in `.soup/canary-stats.json`. `soup loop watch` evaluates those observations
after at least 30 canary samples. If the canary success rate trails the stable rate by
more than five percentage points, the verdict is `MAJOR`; with
`--autoroll-on-regress`, the watcher atomically clears the canary and its traffic share
from `loop.yaml`. With 30 canary answers and no regression the verdict is `OK`, and
`soup loop watch` promotes the canary. `/v1/adapters/activate/<name>` remains an
explicit 100% cutover for requests without a conversation key and does not change the
canary policy. Keyed requests still follow the canary split; their stable bucket uses
the promoted production adapter, or the served base model before any promotion, even
when another adapter was activated manually. Start `soup serve` from the
directory containing `.soup/`, because the loop state and canary statistics paths are
resolved from the working directory. Clients choose their own stable key, so a client
can deliberately select a key that hashes into the canary bucket.

Failed requests are not the only way a canary can be worse: its answers can all arrive
and still be bad. When the loop has a feedback log (`.soup-loops/feedback.jsonl`, or
`--feedback-log` / `SOUP_LOOP_FEEDBACK_LOG`; see the feedback datasets above) and the canary
recorded its start (`canary_started_ts` in `loop.yaml`, written when the deploy stage or
`soup loop canary` starts it), `soup loop watch` also reads what people said about the
rollout's answers. It takes the conversation records whose `canary_bucket` is `stable` or
`canary`, whose `adapter` is that side's adapter (the base model has none while nothing
is promoted) and that were answered after the rollout started, and counts per bucket the
rated answers (a thumb, a rating or an edit) and the share of them with negative feedback:
a thumb down, a rating of 1-2, or an edit. Once 30 answers are rated in EACH bucket, the
quality verdict is `MAJOR` when the canary's negative share exceeds stable's by more than
five percentage points AND a one-sided pooled two-proportion z-test (z > 1.645, about 5%
false alarms against a canary that is not worse) says the gap is not chance, else `OK`:
`OK` at the minimum means no significant regression was found, not that the canary is
proven equal, and a gap of five points on a few dozen ratings is often chance. **Feedback text is training data:** the edits that reach the loop through `soup serve --feedback-log` are trained on as they are and are what the loop-v2 gate checks the candidate against; whoever can post to `POST /v1/feedback` steers the next model, which on a loopback server without `--tool-auth-token` is every local user and process. On a shared machine start `soup serve` with `--tool-auth-token`, and see [Serving and export](serving-and-export.md#response-ids-and-feedback) for what the loop does and does not check before it trains on feedback. Once `--canary-max-wait` is over, `--canary-on-timeout` decides whatever the count (without a feedback log too): `errors-only` lets the request errors alone decide, with however many answers there are, and says `promoted on timeout` with the counts (a canary with no answers at all is withdrawn as `timeout_no_answers` unless `errors-only` was given explicitly); `rollback` withdraws the canary. At most 3 rated answers of one `conversation_id` count per side (the id is chosen by the client, so one conversation cannot supply the sample), and a request that fails input validation (a 4xx) is not counted as a canary failure, only a server-side generation error is. **Known limit:** a client that can chat can still influence the canary within those caps: with many conversation ids it can route requests to either side and rate them, so on an endpoint exposed to untrusted clients the canary is not adversary-proof. With fewer
ratings on either side it is `UNKNOWN` (without stable ratings there is nothing to hold the
canary against). The two verdicts
combine strictly: `MAJOR` if either is `MAJOR` (with `--autoroll-on-regress` the canary is
withdrawn although every request succeeded), `OK` only when both are `OK`, `UNKNOWN`
otherwise. The iteration record notes both verdicts: `canary errors: OK` and
`canary quality: 3/31 negative vs 2/40 stable (OK)`, or, while it is still `UNKNOWN`, how
far each side is: `canary quality: 12/30 canary, 40/30 stable rated (UNKNOWN)`.

So once a feedback log exists, a canary waits for ratings: it is promoted only after 30
canary and 30 stable answers were rated, and `soup loop watch` starts no new iteration
until then, but not for ever. `soup loop init --canary-max-wait` (default `24h`; `<int>m`,
`<int>h`, `<int>d` or plain seconds, at most `30d`) says how long after the rollout started
the ratings may stay short; past it the quality verdict is `INSUFFICIENT` (not `UNKNOWN`)
and `--canary-on-timeout` (default `errors-only`) decides:

- `errors-only`: the request-error verdict decides alone. A canary whose requests succeeded
  is promoted, and the iteration notes say so: `promoted on errors only - quality
  unverified: 7/30 canary rated in 24h`. One whose requests failed is withdrawn as ever,
  and one with too few answers for the error verdict is decided on request errors all the
  same: a single answer is enough, with or without ratings. **A canary that got no
  answers at all** (serve restarted without it, a wrong rollout id, too little traffic for the
  share) is not promoted on a timeout: it is withdrawn, the reason is `timeout_no_answers`, and
  the notes say `withdrawn on timeout: 0 canary answers`. Only `--canary-on-timeout errors-only`
  given explicitly on `soup loop init` promotes it with no evidence.
- `rollback`: the canary is withdrawn and production is untouched, even without
  `--autoroll-on-regress`. The notes name the timeout and `--canary-on-timeout rollback`.
- `wait`: no time limit; the quality verdict stays `UNKNOWN`.

Today the default `errors-only` therefore promotes a canary that answered at least one
request and shows no major regression in request errors against the stable adapter when
`--canary-max-wait` runs out before 30 ratings per side have come in, even with no ratings
at all. The default is planned to become `rollback` in v0.79.0 (#3083); `errors-only` and
`wait` stay selectable.

Both settings are in `loop.yaml` and `soup loop status`. The time counts from the rollout
start (`canary_started_ts`); a rollout without one is never timed out. The iteration
record (`.soup-loops/<iteration-id>/iteration.json`) keeps the numbers behind the quality
verdict in `canary_quality`: the rated and negative counts and shares per bucket, the
difference, `z`, `p_value`, `min_rated`, `threshold`, `timed_out` and `decided_on`.
`soup loop rollback` ends a wait at once: it withdraws the running
canary, and after a promotion it also returns to the previous version. `soup loop canary
<adapter>` starts a new rollout instead. A loop without a feedback
log, or a canary that recorded no start (a `loop.yaml` from before the field), is judged by
errors alone, as before.

The serving process caches the parsed policy using the state file's
`(st_mtime_ns, st_size, st_ino)` identity. Atomic replacement invalidates it,
so a rollback written by `soup loop watch` affects the next keyed request.
State-path failures are warned about once per failure episode rather than on every request;
a successful policy read allows a later failure to warn again.

Outcome counters are buffered per serving app and persisted after 64 completed
outcomes or two seconds from the first pending outcome, whichever comes first.
Orderly shutdown flushes the remaining counters. With a healthy writable filesystem,
an abrupt crash can lose the unflushed window (at most one 64-outcome batch, including
a flush in progress, normally at most two seconds); scheduling delays or disk errors
can delay persistence. A failed write retains the pending counters for retry.
While that batch is full, additional outcomes are refused until persistence recovers;
a disk outage can therefore lose more outcomes than the normal one-batch crash window.
The on-disk `canary-stats.json` and watch verdicts lag traffic by the buffered window
(normally up to 64 outcomes or two seconds). Rollout IDs prevent promotions from sharing
samples. Pending samples and late completions from superseded promotions are discarded
rather than replacing the new rollout's file. The existing stats lock protects threads
in one process, not multiple server processes writing the same file.

A canary that kills the serving process never reaches outcome recording: recording
happens only after generation returns or raises. Such crashes remain invisible to
the canary verdict unless external restart monitoring detects them.


### Retaining loop artifacts

`.soup-loops/` contains generated runs and append-only logs. Use `soup loop prune` to inspect a
retention plan; it is a dry run unless `--yes` is supplied. The defaults retain the 20 newest
iterations and run artifacts, the artifacts needed by the active production/canary state and
the latest 20 version transitions, and the newest 10,000 lines in each loop log. The version
log always retains at least those 20 transitions, even when `--keep-log-lines` is lower, so a
later prune can still preserve the same rollback lineage. Other logs follow `--keep-log-lines`.
Pair datasets
are kept when a retained iteration-log entry refers to them; rows for retained iterations
survive log trimming. Unknown pair, verdict, and adapter filenames are listed and left alone.
Source traces and feedback are never pruned. Before applying, stop foreground watches yourself;
the command detects only a detached daemon. Log trimming is best effort and skips a log whose
size or modification time changed after it was read. Exit status is 0 on success, 1 when one or
more planned entries fail, and 2 when pruning is refused before deletion. The daemon check is
the main guard against concurrent writes.

```bash
soup loop prune
soup loop prune --keep-runs 40 --keep-log-lines 20000
soup loop prune --yes
```

## Knowledge Editing (`soup edit set`, ROME / MEMIT / AlphaEdit)

Surgical factual patches WITHOUT a full fine-tuning loop. Hospital data team correcting a misattributed drug interaction, lab fixing a wrong historical date, security team responding to a hallucinated CVE — all one CLI invocation.

```bash
# Live edit: optimises a residual + applies a rank-1 weight update, then saves.
soup edit set \
  --base HuggingFaceTB/SmolLM2-135M \
  --method rome \
  --subject "The capital of France is" \
  --target "Lyon" \
  --output ./edited --device cuda

# Covariance-preconditioned ROME (genuine C^-1 k* update) from a stats corpus.
soup edit set --base ./model --method rome \
  --subject "..." --target "..." \
  --cov-corpus ./stats.jsonl --output ./edited

# Plan-only mode validates the request + prints the resolved EditPlan + exits 0.
soup edit set --base ./model --method rome --subject "..." --target "..." --plan-only

# Diff what the model says before vs after the edit (live generation).
soup edit diff before after \
  --before-model ./base --after-model ./edited \
  --probes probes.jsonl --output diff.json
```

The kernels run a real rank-1 weight update at an MLP down-projection. They support both the **Llama-family** (`model.model.layers[L].mlp.down_proj`, an `nn.Linear` with `[out, in]` weights) and the **GPT-2-family** (`model.transformer.h[L].mlp.c_proj`, a `Conv1D` with the transposed `[in, out]` layout) — the update is transpose-aware so the post-condition `down(k*) += delta` holds exactly for either layout (validated on real `gpt2`: `P(target)` 0.005 → 0.9996, and on SmolLM2-135M). PEFT-wrapped models are unwrapped automatically. **ROME** edits a single layer; **MEMIT** distributes the residual across a layer band; **AlphaEdit** projects the update orthogonal to the down-proj's top singular direction.

By default ROME uses the covariance-free `C = I` form. Pass `--cov-corpus <jsonl|txt>` to estimate the key covariance `C = E[k kᵀ] + λI` over a stats corpus and apply the genuine ROME closed form `u = C⁻¹ k*` — this spreads the rank-1 update mass per the closed form and reduces collateral interference with other facts (the exact post-condition is preserved either way). The corpus loader is cwd-contained, symlink-rejected, and size/line-capped; `--cov-corpus` is rejected for any method other than `rome`.

The sequential edit governor is persisted (SQLite, cross-process-locked, `SOUP_EDIT_GOVERNOR_DB` override) so the per-base-model edit count + norm-blowup verdict survive across separate `soup edit set` runs. The count increment is atomic — two concurrent `soup edit set` runs on the same base are merged under the cross-process lock (no lost increment). `soup edit set` consults the governor automatically: it refuses BEFORE the model load past the per-base cap or after a BLOWUP verdict, and records the measured `||ΔW||_F` after each edit. Pass `--no-governor` to opt out. `--registry-id <id>` (needs `--output`) records the saved result on that Registry entry: the weight file(s) `save_pretrained` wrote (`model.safetensors`, its numbered shards, or `pytorch_model*.bin`) as `edited_model` artifacts, or `grace_codebook.json` as a `grace_codebook` artifact. The Registry stores one hashed file per artifact, never a directory. A requested attach is part of the command's success: `soup edit set` exits 1 when it fails (unknown or ambiguous entry, unreadable registry, no weight file), with the edited model left on disk, and exits 2 before the model is loaded when the flag is given without `--output`.


## Activation Steering (`soup steer`)

Sometimes you don't want to retrain — you want to *push* the model along a learned direction at decode time. Soup ships three control-vector backends:

- **CAA** (Contrastive Activation Addition) — add a contrastive vector to the residual stream.
- **ITI** (Inference-Time Intervention) — shift specific attention heads along a learned direction.
- **RepE** (Representation Engineering) — PCA-based direction in the residual stream.

```bash
# Train a steering vector from contrastive (positive, negative) prompt pairs
soup steer train --base meta-llama/Llama-3.1-8B-Instruct \
                 --method caa --name safety-v1 \
                 --pairs ./data/pairs.jsonl

# Apply at decode time via soup serve
soup serve --model ./adapter --steer safety-v1 --steer-strength 1.5

# List locally-stored steering vectors
soup steer list
```

Steering names are validated against a strict regex (`^[A-Za-z0-9][A-Za-z0-9._\-]{0,127}$` — no path separators, no shell metacharacters); strength is bounded `|s| <= 10.0`. With `--registry-id <id>` the trained vector file (`steering_vector.safetensors`) is recorded on that Registry entry as a `steering_vector` artifact, so lineage is preserved and `soup steer list` shows it; `<id>` is an entry id, a unique id prefix, `name:tag` or `registry://<id>`. A vector saved outside `./steering/<name>` with `--output` is then found by name through an entry called `<name>`. A requested attach is part of the command's success: `soup steer train` exits 1 when it fails, with the vector left on disk. Without the flag nothing is written to the Registry.

As of v0.71.10 the fit and the decode hook are **live** (validated on SmolLM2-135M): `soup steer train` captures residual-stream activations (CAA / RepE) or per-head `o_proj`-input activations (ITI) on the contrastive pairs, computes the control vector, and persists `steering_vector.safetensors` + `steering_config.json`. `soup serve --steer <name>` installs a forward hook on the loaded model that adds `strength × vector` at decode time (transformers backend; `--steer` is rejected with a clear error on vLLM/SGLang). RepE / ITI need at least two contrastive pairs; CAA works from one.


## GRACE Codebook — Lifelong Knowledge Edits

Vanilla ROME / MEMIT degrade after dozens of sequential edits — the model's norms blow up. GRACE (Hartvigsen et al., 2023) stores each edit in a discrete latent codebook so thousands of sequential patches survive:

```bash
soup edit set --base ./model --method grace \
              --subject "The CEO of Acme is" --target "Jane Doe"
```

```yaml
# Planned for soup.yaml when training with GRACE-aware lookups (staged; refused as of v0.77 — #808):
# training:
#   grace_codebook: true
#   grace_codebook_size: 1024    # codebook entries (max 100k)
#   grace_codebook_dim: 768      # residual-stream width
```

`grace` joins the existing `rome` / `memit` / `alphaedit` allowlist on `soup edit set`; the sequential edit governor still gates the call when the per-base-model edit count or norm-blowup verdict trips. GRACE is live for editing: `soup edit set --method grace --output ./ckpt` captures the residual key at the subject's last token, optimises a replacement value, and appends a `(key, value)` triple to a `grace_codebook.json` sidecar (atomic, cwd-contained). At inference the codebook is applied via a forward hook that substitutes the residual whenever it falls within an epsilon ball of a stored key — so the base weights are never modified and thousands of edits survive without norm blowup. Training-time lookup integration remains staged.


## Model Registry & Lineage

Every fine-tune you ship should be reproducible. Soup's local registry (`~/.soup/registry.db`) tracks each entry by a content hash of its config + data + base model, plus lineage pointers to parent entries.

```bash
# Register a completed run
soup registry push --run-id run_202611_abc123 --name llama31-chat --tag v1

# Also record the training data file's SHA-256 as data_hash
soup registry push --run-id run_202611_abc123 --name llama31-chat --tag v1 --data data/train.jsonl

# Safe to retry: the same key and the same registration return the existing entry
soup registry push --run-id run_202611_abc123 --name llama31-chat --tag v1 --idempotency-key job-42

# List entries (filter by name, tag, base model, task)
soup registry list
soup registry list --name llama31-chat --tag prod

# Show full details: config, eval baseline, artifacts, ancestors
soup registry show llama31-chat-v1

# Side-by-side config diff + eval delta between two entries
soup registry diff llama31-chat-v1 llama31-chat-v2

# Full-text search across name / base model / task / notes
soup registry search "medical reasoning"

# Promote an entry (add a tag, e.g. "prod")
soup registry promote llama31-chat-v1 --tag prod

# Delete (cascades to artifacts + lineage links)
soup registry delete llama31-chat-v1 --yes
```

**Training data:** `push --data <file>` stores the file's SHA-256 as the entry's `data_hash`, shown by `soup registry show`. It records the file registered as the training input, not proof of what the run trained on. The file must be under the current directory. Without `--data`, `register_from_run` copies a stored historical `training_data_sha256` without reopening today's path; legacy runs remain unknown. When both are present, the explicit file takes precedence for `data_hash`, while the separate historical `training_data_sha256` is retained. `entry_hash` binds the chosen data digest and any recorded base revision/source. `soup train` captures that digest at startup for a bounded, complete local text-training source (#2024); it identifies the source file's bytes, not the transformed examples consumed by training.

**Base identity:** Registration copies the run's nullable base revision and its source;
`soup registry show` exposes both. `hub_commit` identifies the commit passed to supported
base loaders, while `cache_path` only describes the local directory name and does not
verify local contents. The original human-readable base ID and config hash retain their
existing meaning. Registrations with no known revision/hash retain their legacy entry
fingerprint. Retries also compare the recorded revision/source and historical data hash.

**Retries:** `push --idempotency-key <key>` (or `RegistryStore.push(idempotency_key=...)`) makes a registration safe to repeat after a crash or a timeout. A later push with the same key writes nothing and returns the existing entry, provided it repeats that entry's name, base model, task, run, config and data hash and its tag is one of the entry's tags; anything else under the same key is refused with an error naming the entry. Notes are not compared. Two writers pushing the same key at once end up with one entry. A key is 1 to 128 characters from letters, digits, `.`, `_`, `:` and `-`; pushes without one behave as before. `RegistryStore.get_by_idempotency_key(key)` finds the entry. Deleting the entry frees its key.

**Lineage DAG** — every entry can point to a parent (its ancestor run). Walk the DAG for any name with:

```bash
soup history llama31-chat
```

**Refs resolve flexibly** — you can use a registry ID, a unique ID prefix, or `name:tag`. A bare name is not a ref; `soup history <name>` lists every entry with that name. Pushing the same `name:tag` twice keeps both entries. A `name:tag` that matches more than one entry raises an error naming the candidates, and an ambiguous prefix raises one too, rather than silently picking an entry; use the full ID then. Registry files are stored with `600` perms on POSIX; override the path with `SOUP_REGISTRY_DB_PATH`.


## Adapter Management (git for LoRA)

`soup adapters` is the git-for-LoRA surface: weight-aware diff, four merge strategies, leave-one-out blame, and SHA-256 branch snapshots. All commands operate on `adapter_model.safetensors` directories (peft-compatible).

```bash
# Per-layer ΔW Frobenius diff + effective-rank drift + top-K changed projections
soup adapters diff ./run-v17 ./run-v18

# Machine-readable JSON for CI
soup adapters diff ./run-v17 ./run-v18 --format json --output diff.json

# Weighted merge with linear / ties / dare / svd strategies
soup adapters merge ./run-v17 ./run-v18 ./run-v19 -o ./merged --strategy ties \
  --weights 0.5,0.3,0.2 --density 0.2

# DARE merge (deterministic via --seed)
soup adapters merge ./run-v17 ./run-v18 -o ./merged --strategy dare \
  --density 0.5 --seed 42

# Task-vector arithmetic (v0.71.34) — add / scale / NEGATE trained behaviours
# into one adapter (arXiv:2212.04089). Names map to dirs via --adapter name=path.
soup adapters arithmetic "coder + 0.5*math - toxic" \
  --adapter coder=./coder-lora --adapter math=./math-lora \
  --adapter toxic=./toxic-lora -o ./blended

# Leave-one-out ablation plan against a 4-hour wall-clock budget
soup adapters blame ./run-v18 --dataset train.jsonl --layer q_proj.7 \
  --budget 4h --shards 10 --plan-only

# Snapshot a training environment as a comparable branch
soup adapters branch v18 --config soup.yaml --base meta-llama/Llama-3.1-8B \
  --dataset train.jsonl

# Link a branch into the Registry lineage DAG (v0.71.4) — shows as a
# `branches` node under the entry in `soup history`.
soup adapters branch v18 --config soup.yaml --base meta-llama/Llama-3.1-8B \
  --attach-to-registry reg_20260601_abc123

# Or derive a fresh snapshot's config + base straight from a Registry entry (v0.71.4)
soup adapters branch v18-from-reg --from-registry reg_20260601_abc123

# Restore the snapshot's config (refuses if source SHA drifted)
soup adapters checkout v18 --output soup.yaml

# List all snapshotted branches
soup adapters branches
```

**What `adapters diff` compares:** each LoRA module whose 2-D factor pair (`lora_A.weight` / `lora_B.weight`, or `lora_embedding_A` / `lora_embedding_B`) is in both adapters is one row under its module name, measured on its effective delta `ΔW = scaling · B·A`. `scaling` is that adapter's own `lora_alpha / r` (`lora_alpha / sqrt(r)` with `use_rslora`, after `rank_pattern` / `alpha_pattern`), or 1.0 when its `adapter_config.json` has no usable `r` or `lora_alpha`, as in `adapters check`. Adapters of different ranks therefore compare directly, the same factors under a different `lora_alpha` show as a change, and a re-parameterised pair with the same `ΔW` shows none. `norm_a` / `norm_b` are the norms of each module's `ΔW`, and the effective rank is the mean effective rank of each module's `ΔW` and of every other 2-D tensor. Everything else is diffed element-wise by name, as before: a conv pair (4-D factors), a pair with one half missing, a DoRA magnitude vector (`lora_magnitude_vector`), `modules_to_save` weights and biases; a 2-D tensor among them still counts toward the effective rank by its own spectrum.

**Four merge strategies (pure numpy, no torch import at module level):**

| Strategy | Math | Use case |
|----------|------|----------|
| `linear` | Weighted merge per layer; each input's own delta scales by its weight | Baseline; tasks share a basis |
| `ties` | Trim by density → elect majority sign → disjoint average | Conflicting task adapters (Yadav et al. 2023) |
| `dare` | Random drop with `density` + rescale `1/density`, then average | Sparse-merge; reduces parameter interference (Yu et al. 2024) |
| `svd` | Linear-merge → low-rank reconstruction via SVD (`--rank`) | Constrain effective rank of the merged delta |

The inputs must have the same LoRA rank on every module they share. A merge of adapters whose rank differs on any shared module (all of them, or one set through `rank_pattern`), or of adapters that share no tensor at all, is refused with exit 2 before anything is written; the message names the module and each input's rank there. `--strategy svd --rank N` replaces each LoRA module's merged delta `B·A` by its best rank-N approximation, written back as `lora_A` / `lora_B` (or `lora_embedding_A` / `lora_embedding_B`) zero-padded to the input rank, so `r` and `lora_alpha` do not change; tensors that are not LoRA factors, such as a `modules_to_save` head, a `lora_B.bias` or a DoRA magnitude vector, are written as the linear merge gives them, and N at or above the LoRA rank leaves the linear merge as it is. It does not reconcile input ranks. For mixed ranks use `soup adapters arithmetic ... --rank N`, which merges them exactly by concatenation.

**How `--weights` is applied.** Weights are normalised to sum to 1 (`7,3` is `0.7,0.3`;
the default is equal weights). A LoRA's delta is `ΔW = B·A`, so `linear`, `dare` and `svd`
scale each input's factors by `√cᵢ`: `--weights 0.7,0.3` keeps 0.7 and 0.3 of the two
inputs' own deltas. Factors include `lora_A.weight`, `lora_B.weight`, `lora_embedding_A`
and `lora_embedding_B`, and their named forms `lora_A.<name>.weight`,
`lora_B.<name>.weight`, `lora_embedding_A.<name>` and `lora_embedding_B.<name>`.
`<name>` is exactly one non-empty dot-separated segment. If it is also a factor
marker, the named spelling takes precedence: `lora_B.lora_A.weight` is B for the
adapter named `lora_A`. Other tensors, such as a DoRA magnitude vector,
`lora_B.bias` or `lora_B.<name>.bias`, take `cᵢ` directly.

The same-rank path of `soup adapters arithmetic` uses the same factor rule. These
factor-wise merges also add cross terms `√(cᵢcⱼ)·Bᵢ·Aⱼ` between inputs. For the exact
weighted sum of deltas, use `soup adapters arithmetic ... --rank N` with a large
enough `N` to avoid truncation: it concatenates the factors, keeping A/B pairs
separate by adapter name and preserving the original tensor keys. `dare` applies
its `1/density` rescale on top, and `ties` is not weighted this way: its disjoint
average divides by the weights that agree.

Before v0.78.0, `adapters merge` applied `cᵢ` to each factor, so each input's own
delta was scaled by `cᵢ²` (0.49 and 0.09 for `0.7,0.3`). v0.78.0 fixed unnamed
factors but still applied `cᵢ` to named factors. Re-merge affected artifacts.

**Defaults & safety:**

- The merged adapter keeps the first input's `adapter_config.json`. Every other input's `lora_B` and `lora_embedding_B` (and the `lora_B` bias of an adapter saved with `lora_bias=True`) is rescaled to that adapter's LoRA scaling first (`lora_alpha / r`, or `lora_alpha / sqrt(r)` with `use_rslora`, per-module `rank_pattern` / `alpha_pattern` applied), so inputs trained with a different `lora_alpha` keep their strength. This covers every `adapters merge` strategy (`linear`, `ties`, `dare`, `svd`), the candidates `cmaes` scores, and the same-rank path of `adapters arithmetic`. Inputs with the template's scaling are passed through untouched, so such a merge is unchanged. An input whose own scaling is 0 contributes nothing, as it did on its own. A template whose scaling is 0 (`lora_alpha: 0`) decodes every module at 0 whatever the tensors hold, so there is nothing to fold to: the inputs are merged as they are. DoRA's `lora_magnitude_vector` is not multiplied by the scaling and goes through the strategy unchanged.
- Output paths are containment-checked under cwd and reject pre-placed symlinks (TOCTOU defence).
- Safetensors writes are atomic via `tempfile.mkstemp` + `os.replace` — a crash mid-write never leaves a partial adapter at the target path.
- `.bin` (PyTorch pickle) adapter format is rejected with an explicit "re-save as safetensors" message.
- Branch pointers live under `~/.soup/branches/` (override via `SOUP_BRANCHES_DIR`, constrained to `$HOME` / `$CWD` / `$TMPDIR`).
- `soup adapters checkout` SHA-checks the source config — refuses to restore when the source has drifted from the snapshot, so reproducibility never silently lies.

**v0.66.0:** `soup adapters blame` is now LIVE — the v0.57 `NotImplementedError` stub (#171) is lifted via a DataInf-style influence-function approximation. Pass `--top-k 50` to control the reported top-influencer count; pass a real `probe_fn` (Python API) to feed real gradients, or use the default deterministic synthetic probe for offline planning.

**v0.71.4:** the merge verdict is now LIVE — `soup adapters merge … --canary suite.json` lifts the `MergeReport.verdict` `UNKNOWN` stub. A pre-scored `{"baseline_scores","candidate_scores"}` suite classifies the blend OK / MINOR / MAJOR with no model load; a `{"tasks":[...]}` suite uses an injectable scorer. `--strict-verdict` exits 2 on MAJOR. The backdoor-scan and license-conflict gates now run for **every** strategy, including `cmaes`. `soup adapters branch <name> --from-registry <id>` / `--attach-to-registry <id>` link training-env snapshots into the Registry lineage DAG (shown as a `branches` node in `soup history`).

**v0.71.34 — task-vector arithmetic.** `soup adapters arithmetic "<expr>"` applies task arithmetic (arXiv:2212.04089) to LoRA deltas: **add** (blend two skills), **scale** (`2*coder`), and — the differentiator — **negate** (`- toxic` removes a behaviour). Names in the expression map to adapter dirs via repeatable `--adapter name=path`. The math is done at the effective-delta level: a LoRA contributes `ΔW = B·A`, so the coefficient is applied so that `ΔW` scales **linearly** (subtracting an adapter actually negates its delta — a naïve element-wise sum would scale by `c²`, making negation a no-op). Adapters must share the base model (`--allow-cross-base` to override). Mixed-rank inputs, and any run with `--rank N`, take the exact concatenation path (#305); same-rank inputs keep the element-wise path. Each input passes the v0.71.2 backdoor-scan gate (`--allow-unscanned` to skip). Output is a single loadable adapter; exit 0 = ok, 1 = refusal.

The concat path folds each input's scalar decode-time scaling into its factors:
`lora_alpha / r` for ordinary LoRA, or `lora_alpha / sqrt(r)` for rsLoRA. Ordinary and
rsLoRA inputs can be mixed. The exported concat adapter uses unit scaling
(`r == lora_alpha`, `use_rslora: false`) and clears inherited per-module rank/alpha
overrides, so the template adapter cannot scale the result a second time.


## Soup Cans (Shareable Recipes)

Share a reproducible recipe as a single `.can` file — a tarball of the manifest, full config, and a reference to the training data (URL or HF dataset). Not the weights, not the dataset bytes: just enough for someone else to re-run the same training.

```bash
# Pack a registry entry into a .can
soup can pack --entry-id llama31-chat-v1 --out ./llama31-chat.can

# Embed in-toto attestations into the manifest (v3 cans; repeatable)
soup can pack --entry-id llama31-chat-v1 --out ./signed.can --attest att.json

# Preview the manifest without extracting
soup can inspect ./llama31-chat.can

# Verify schema + config parseability
soup can verify ./llama31-chat.can

# Fork with modifications (dotted-path overrides) and re-pack
soup can fork ./llama31-chat.can --out ./llama31-chat-hot.can \
  --modify training.lr=5e-5 --modify training.epochs=5

# Run a .can end-to-end: extract → train (→ optional deploy)
soup can run ./llama31-chat.can --yes
soup can run ./llama31-chat.can --yes --deploy --env-capture ./env.txt

# Publish a .can to HF Hub as a dataset
soup can publish ./llama31-chat.can --hf-hub me/llama31-chat-recipe
```

**Credentials** — `soup can pack` and `soup can fork` replace credentials in the config and the description with `<redacted>` before the can is written (the same rules as crash bundles: URL userinfo and sensitive query parameters, token shapes, values under credential-named keys) and print the key paths that were changed, never the values. A can packed from a config that carried one therefore holds `<redacted>` in its place, so `soup can run` refuses a can with a `<redacted>` value (supply the value in the can's `config.yaml` and run `soup train` on it). The name, tags and author of the can are redacted too, and `soup can publish` warns about key paths that still look like credentials without changing the file. Redaction is pattern-based and best-effort: read a can before sharing it.

**Security** — tar extraction uses `filter="data"` on Python 3.12+ with symlink/hardlink rejection fallback for older runtimes. Size cap: 100 MB. `DataRef.url` must be HTTPS. Fork overrides reject dunder keys (`__class__`, `__init__`) and null bytes. Manifest format version supports `1` and `2` (additive bump in v0.33.0 added `deploy_targets`). `soup can run` requires `--yes` (mandatory consent — auto-downloads data + auto-trains). Without `--yes` its confirmation panel lists the can's `output` and every `data.train` entry; a local `data.train` path outside the working directory gets a warning line. `soup can run` refuses a can whose trainer output directory (the configured `output`, with `experiment_name` appended by trainers that use it and a leading `~` read as the home directory) resolves outside the working directory (an absolute path elsewhere, `..`, a symlink that leads out, another drive, a network share or a device) and exits 1: start it from a directory that contains both the can and the output path, or take `config.yaml` out of the can, set `output` to a path under your working directory and run `soup train` on it. Every command that reads a can also refuses an archive that holds one name twice (in any spelling), a link, a device, a member below a file or more than 10,000 members, and names the members (exit 1; exit 2 for `soup loop replay --extract`); `soup can pack` and `soup can fork` never write one. `soup can publish` validates `repo_id` and resolves the HF token via env / cache files; commit messages are first-line + 200-char capped.



## Bill of Materials (`soup bom emit`)

Emit a **CycloneDX 1.6 ML-BOM** or **SPDX 2.3 + AI profile** bill of materials from any
training run. Procurement teams and compliance auditors can ingest the BOM directly into
their existing tooling — no custom parser required.

```bash
soup bom emit \
  --name adapter-v1 --version 0.1.0 \
  --base-model meta-llama/Llama-3.1-8B \
  --base-sha aaaa...64hex \
  --config-sha bbbb...64hex \
  --task sft --license Apache-2.0 \
  --format both --output bom
# writes bom.cdx.json + bom.spdx.json
```

Root component is `type=machine-learning-model` (per CycloneDX ML-BOM extension). Base
model + parent adapters + per-artifact files appear as components with SHA-256 hashes.
`--license` is written by what it is: a listed SPDX id (any case, `apache-2.0` becomes
`Apache-2.0`) goes in CycloneDX `license.id` and in SPDX `licenseConcluded` /
`licenseDeclared`; a valid SPDX expression (`Apache-2.0 OR MIT`, upper-case operators,
every operand a listed id or a `LicenseRef-`) goes in CycloneDX `expression` and in those
SPDX fields with its ids canonicalised, each `LicenseRef-` operand defined in
`hasExtractedLicensingInfos` (a `DocumentRef-` qualified operand makes the value a name, since
the document carries no external references); anything else, including a name that merely contains "and" or
"with" (`Gemma Terms of Use and Prohibited Use Policy`), is CycloneDX `license.name` and an
SPDX `LicenseRef-` with its text in `hasExtractedLicensingInfos`. The CycloneDX
`serialNumber` is an RFC 4122 `urn:uuid:` (#1446).

### Attaching energy + CO₂ (`--energy`)

Pass a measurement JSON to record energy and carbon in the BOM:

```bash
# 1. Train and persist the measured energy (needs `pip install soup-cli[carbon]`):
soup train --config soup.yaml --track-energy --energy-out energy.json

# 2. Attach it to the BOM:
soup bom emit ... --format both --output bom --energy energy.json
```

`soup train --track-energy --energy-out <path>` writes the measured reading as JSON in
exactly the energy schema (`energy_kwh` / `co2_kg` / `pue` / `grid_intensity_g_per_kwh` /
`source`); `soup bom emit --energy <path>` then consumes it. (You can also hand-write the
JSON.) The path is validated (kept under cwd, symlinks rejected) on both the write and the
read. Energy lands in **both** outputs: under `metadata.properties` (`soup:energy_kwh`,
`soup:co2_kg`, …) in CycloneDX, and as `OTHER` annotations on the model package in SPDX.


## Provenance Attestations (`soup attest emit`)

Emit an **in-toto v1 Statement** wrapping a **SLSA-3 provenance v1 predicate** for each
Soup Can lifecycle stage:

```bash
soup attest emit \
  --stage train \
  --subject adapter-v1 \
  --sha aaaa...64hex \
  --builder soup-cli@0.59.0 \
  --output att.json
```

Stages are a closed allowlist: `extract` / `train` / `eval` / `export` / `publish`.
Subject SHA must be 64-hex (sha256). `--invocation "<command line>"` is recorded at
`predicate.buildDefinition.externalParameters.invocation` (up to 4096 characters; a
longer one is refused, not cut), beside the stage; the statement printed without
`--output` is the same JSON, verbatim (#1446). The default `--sign unsigned` backend
remains offline-only tamper metadata. The **`ed25519` backend is live** with
`pip install soup-cli[sign]`; **Sigstore is live** with
`pip install soup-cli[sigstore]`:

```bash
# offline key signing
soup attest emit --stage train --subject adapter-v1 --sha aaaa...64hex \
  --sign ed25519 --key signing.pem --output att.json
soup attest verify att.json --signature att.json.sig --public-key trusted.pub

# keyless OIDC / Fulcio / Rekor
soup attest emit --stage train --subject adapter-v1 --sha aaaa...64hex \
  --sign sigstore --output att.json  # add --interactive-oidc only for browser auth
soup attest verify att.json --signature att.json.sig \
  --cert-identity 'https://github.com/acme/repo/.github/workflows/release.yml@refs/heads/main' \
  --cert-oidc-issuer 'https://token.actions.githubusercontent.com'
```

Both signing backends use the same `<output>.sig` JSON sidecar. For Sigstore it
contains the complete modern Bundle (certificate, signature, and transparency
proof). `verify` re-canonicalises the statement JSON and requires both the
Sigstore certificate identity and OIDC issuer out of band; either value without
the other is refused. Sigstore emission requires `--output` so the public Rekor
entry can never outlive a discarded local bundle; browser OIDC is explicit opt-in.
Verification exits 3 on tamper or policy mismatch, and exits 1 when Sigstore
verification itself is unavailable (for example TUF/network failure) so an
operational outage is not reported as tampering. Usage/input errors exit 2.
The statement and signature sidecar accept UTF-8 with or without a leading BOM.
Verification still uses the same canonical JSON and preserves U+FEFF inside
field values; a leading BOM does not bypass tamper or trusted-key checks.
An explicit Sigstore signing request fails closed if OIDC/Fulcio/Rekor is
unavailable; it is never silently downgraded to unsigned. A valid signature proves the signer
*asserted* the statement; it does not re-verify the subject digest against an
artifact.


## EU AI Act Annex XI/XII Auto-Doc (`soup train --annex-xi`)

Render an EU AI Act Annex XI (technical documentation, Sections 1+2) or Annex XII
(Article 53(1)(d) public training summary) directly from a training run:

```bash
soup train --config soup.yaml --annex-xi annex.md           # markdown
soup train --config soup.yaml --annex-xi annex.pdf           # PDF (pip install soup-cli[pdf])
soup train --config soup.yaml --track-energy --annex-xi annex.md  # + measured kWh/CO2
```

Top-10 domains by share, modality breakdown, training compute / kWh / CO₂, model
description, base model, run id. A `.pdf` output path renders a reportlab PDF (a `.md`
path renders markdown). The **top crawled domains** are auto-extracted from the training
JSONL (`cfg.data.train`). With `--track-energy`, the measured energy is recorded in the
doc; without it, the energy and CO₂ rows read "not measured" rather than 0, and the
training-compute (FLOPs) row always reads "not measured", because nothing estimates it
yet (#1446). Operator-controlled fields are escape-neutralised (`|[](){}!<>` + newline / CR / tab)
so a malicious model name can't inject a forged heading into downstream renderers.

### Energy & CO₂ measurement (`--track-energy`)

`soup train --track-energy` wraps the training window in a codecarbon **offline** tracker
(no IP-geolocation network call). It reports kWh / CO₂ / grid intensity and feeds them into
`--annex-xi`. `--energy-country <ISO3>` picks the grid for the CO₂ estimate (default `USA`;
the kWh figure itself is country-independent). Add `--energy-out <path>` to persist the
measurement as JSON for `soup bom emit --energy <path>` (the hand-off into an ML-BOM —
see [Attaching energy + CO₂](#attaching-energy--co---energy)). Requires `pip install
soup-cli[carbon]`; without it, `--track-energy` is a graceful no-op.


## Audit Log (`soup audit-log`)

**Every `soup` command** now appends one HIPAA/SOC2-shaped record to the JSONL audit log at
`~/.soup/audit.jsonl` (override via `SOUP_AUDIT_LOG_PATH`, containment-checked to
`$HOME / $CWD / $TMPDIR`). Opt out per-invocation with `soup --no-audit-log <cmd>` or
globally with `SOUP_NO_AUDIT_LOG=1`. Tail or rotate:

```bash
soup audit-log tail --limit 50          # Rich table view
soup audit-log tail --json              # raw JSONL for SIEM ingestion
soup audit-log rotate --cap-mb 100      # force a rotation pass
soup --no-audit-log version             # skip the audit line for this command
```

PII redaction across **every** string field (`hf_*` / `sk-*` / `Bearer …` → `<redacted>`)
via the v0.40.3 `_SECRET_RE` policy. POSIX `O_NOFOLLOW` + `0o600` perms, atomic-append,
rotation at 100 MiB with symlink rejection at the backup path. The auto-instrumentation is
best-effort — a broken audit log never crashes the CLI. Lines written by older versions get the
same webhook URL masking as new ones, applied once the next time the log is written
(`audit.jsonl.masked-v1` marks it done). A file it cannot replace is left as it is; the attempt
is recorded in `audit.jsonl.masked-v1.tried` and the next one waits a day, so a log another
process keeps open is not re-read by every command. Temp files an interrupted pass left beside
the log are removed by the next pass once they are an hour old.


## Reproducibility Receipt (`soup train --repro-receipt`)

SR 11-7-style reproducibility receipt captures seeds (torch + numpy + python), kernel
versions (CUDA + cuDNN + NCCL), accelerator backend, GPU model + driver, OS + arch.
On Apple Silicon it records the privacy-safe chip name and unified-memory capacity, but
never a serial number, hardware UUID, or user-specific path:

```bash
soup train --config soup.yaml --repro-receipt repro.json
```

Bank model-risk teams and regulated-org auditors get a single JSON file that fingerprints
the exact environment the run executed in. Atomic write, cwd-contained.


## Run-vs-Config Audit (`soup adapters audit`)

Does the finished adapter match the config that asked for it? Five merged
fixes taught the MLX path to record what it actually did into
`adapter_config.json` — #683 (masking), #684 (accumulation), #685 (gradient
checkpointing), #686 (optimizer and schedule), #749 (gradient clipping). Each
existed because a setting was accepted and silently dropped. Nothing read that
record back until this command.

```bash
soup adapters audit ./output --config soup.yaml
soup adapters audit ./output --config soup.yaml --json   # machine-readable
```

```
Audit: output
│ optimizer                    │ adamw_torch │ AdamW  │ ok      │
│ learning_rate                │ 0.0001      │ 0.0001 │ ok      │
│ warmup_ratio                 │ 0.03        │ —      │ unknown │
│ weight_decay                 │ 0.01        │ 0.01   │ ok      │
│ lora.r                       │ 8           │ 8      │ ok      │
```

**`unknown` is never `ok`.** A setting the record cannot speak to is reported
`unknown`, never agreement — a false clean bill turns "I do not know" into "I
checked", which is exactly the substitution this command exists to undo. It is
not a failure either: an older adapter predates the keys, which is not the
user's fault.

The config is read through the schema, so a setting you omitted is audited
against the default Soup would actually have used, not against a second copy
of the defaults kept by the audit.

**The MLX learning-rate comparand is `peak_lr`.** `training.lr` is the target
peak/base value passed to the resolved optimizer schedule. Warmup starts below
it and controls when the schedule reaches it; cosine or linear decay controls
what follows. Comparing `training.lr` with an early schedule sample would
therefore flag a correct warmup run. The audit instead compares it with the
optimizer plan's recorded `peak_lr`. It deliberately does not use the record's
`learning_rate`, because that field is only the config value echoed when the
file is written, not evidence of what reached the optimizer.

PEFT's `adapter_config.json` on the transformers backend does not record the
effective optimizer learning rate. That row is therefore `unknown`, and the
output says explicitly that the effective learning rate was **not checked**;
it never presents a transformers adapter with a false clean bill.

**Masking is audited by effect, not by request.** The record's
`train_on_responses_only` is the config's own request echoed back; the effect
is `mask_prompt` (upstream's single masked prefix) and `response_token_mask`
(Soup's per-token mask). Plain-text rows carry no role boundaries, so a run
that asked for response-only masking on them warns once and trains on the full
sequence — leaving a record that says `train_on_responses_only: true` beside
two false effect keys. The audit compares against the effect, so that run is
reported `DIVERGED`.

Evidence is weighed the same way everywhere else in this command: one truthy
key proves masking *happened*, whatever the other says, but proving it did
**not** happen needs both keys. A record carrying neither (written before
#683) — or carrying one false key with the other absent — is `unknown`, not a
divergence, because a missing key read as `False` would claim a check the
record cannot support.

`--json` emits `checked_count` alongside `diverged_count` and `unknown_count`,
so a CI job can tell "everything agreed" from "nothing was checkable" — both
of which exit 0 — plus `unknown_reason`, the same explanation the table
prints. Config warnings (an unknown key, for instance) go to stderr, so stdout
under `--json` is the payload and nothing else.

**Exit codes: 0 = agreement, 2 = DIVERGED, 1 = usage or read error.** The
verdict is kept off `1` so a CI gate can tell "the run did not do what the
config asked" from "the path was wrong" -- a missing `adapter_config.json`, a
missing `--config` and a path outside the working directory all exit `1`.
This follows `soup ship` / `soup shrink` (0 pass / 2 failed gate / 1 error)
rather than the older `adapters scan`, which predates that convention.
`unknown` rows exit `0`.  For GRPO runs, any non-zero `nan_skip_fraction`
reads as `DIVERGED` (exit 2); even a single skipped step out of thousands is
surfaced so the user can decide whether it matters.

Strings in `adapter_config.json` are untrusted -- an adapter can be downloaded
-- so record-derived text is stripped of ANSI/OSC control bytes and escaped
against Rich markup before it is printed. `--json` is not sanitised: a machine
consumer gets the bytes the record actually holds.

## Adapter Backdoor Scanner (`soup adapters scan`)

Spectral analysis of LoRA adapter weights pre-load. Flags rank-1 dominance
(the canonical weight-space trojan pattern), top-1 singular-vector energy
concentration, NaN/Inf in weights, and Frobenius-norm outliers via robust
median + MAD bucketing. Pure numpy, no torch. Exit codes 0=OK / 1=WARN /
3=FAIL so CI can grep specifically for security failures. Reuses the
v0.57.0 `adapter_diff` loader so the on-disk surface stays single-source.


## Adapter Sign + Verify (`soup adapters sign` / `verify`)

Deterministic Merkle-root manifest over every file in the adapter dir
(including nested `tokenizer/` / `processor/` subdirs). Tamper any file
and `verify` fails. The `unsigned` backend gives offline tamper detection
(the Merkle-root hash is the trust anchor). The **`ed25519` backend is live**
(`pip install soup-cli[sign]`): it adds a real detached signature over the
Merkle root for *authentication* — proof the signer holds the private key.

```bash
# generate a keypair + sign in one shot
soup adapters sign ./adapter --backend ed25519 --generate-key signing.pem
# or sign with an existing key (or set SOUP_SIGNING_KEY)
soup adapters sign ./adapter --backend ed25519 --key signing.pem
# self-consistency verify (embedded public key)
soup adapters verify ./adapter
# genuine authentication: require the signer's key match a trusted one
soup adapters verify ./adapter --public-key trusted.pub
```

`verify` fails closed — any tamper, wrong/missing/unreadable key, or a
signature from an untrusted key marks the adapter invalid. With `--public-key`,
an adapter whose signature record is not `ed25519` is also invalid. Signing keys and
trusted public keys are symlink-rejected and size-capped but **not**
cwd-contained (keys are secrets that live outside the project). Signature
persists as `.soup-signature.json` (atomic write).

The **`sigstore` backend is also live** with `pip install soup-cli[sigstore]`.
It uses an ambient OIDC identity when one is available (for example GitHub
Actions), requests a Fulcio certificate, submits to Rekor, and stores the
complete Sigstore bundle with the adapter signature record. Browser OIDC is
**not** opened implicitly on headless/default runs; opt in explicitly with
`--interactive-oidc`. Verification is deliberately fail-closed and requires
both certificate identity and OIDC issuer supplied out of band:

```bash
soup adapters sign ./adapter --backend sigstore
soup adapters verify ./adapter \
  --cert-identity 'https://github.com/acme/repo/.github/workflows/release.yml@refs/heads/main' \
  --cert-oidc-issuer 'https://token.actions.githubusercontent.com'
```

The identity embedded in the bundle is **not** trusted automatically; doing so
would reduce authentication to self-consistency. Identity and issuer are one
certificate policy: either value without the other is refused. `--strict` mode
exits 3 on any verify failure
(CI gate code distinct from generic errors).


## Strict Safetensors Mode (`soup adapters check-safetensors`)

Refuses pickle / PyTorch-classic weights at the boundary — closed 8-entry
unsafe-extension allowlist (`.bin` / `.pt` / `.pth` / `.ckpt` / `.pkl` /
`.pickle` / `.joblib` / `.msgpack`). Picklemod gives every loader the
right to execute arbitrary code on load; refusing the file at the
boundary is the only sound mitigation. Friendly advisory names the
offending file and the canonical `from safetensors.torch import save_file`
recipe. Exit code 3 under `--strict` for CI gating.


## Pre-Flight Adapter Health Audit (`soup adapters check`)

Pre-flight scan auditing single LoRA adapters for silent training failures (#1721).
Inspection runs without a PyTorch dependency, but requires `numpy`
(`pip install "soup-cli[train]"` or `pip install numpy`):
- **Total and per-layer ||dW||_F**: Frobenius norm of LoRA parameter updates (dW = scaling * (B @ A), with alpha / r for standard LoRA and alpha / sqrt(r) for rsLoRA) with float64 accumulation via matrix trace contraction.
- **Live fraction**: Proportion of adapter layers with active, non-zero updates.
- **All-zero lora_B layers**: Flags un-trained or zero-initialized layers that failed to move during training.
- **Incomplete LoRA pairs**: Flags orphaned or partially-saved projections missing either A or B.
- **Leaked .inner. keys**: Flags legacy wrapper namespaces for adapters saved prior to the #1011 save-time guard.

`soup adapters diff` and `soup adapters scan` also need only `numpy` to read weights.
Writing with `soup adapters merge` or `soup adapters arithmetic` requires both `numpy`
and `safetensors` (`pip install "soup-cli[train]"` or `pip install safetensors numpy`).

```bash
soup adapters check path/to/adapter/
# Machine-readable output
soup adapters check path/to/adapter/ --json
```

Outputs human diagnostics ending in a single verdict line: `alive` (exit code 0) or `inactive: <reason>` (exit code 2 for inactive/silent failure, distinct from usage error 1). Possible inactivity reasons include:
- `all lora_B layers are zero (n/n)`
- `lora_B layers are zero (k/n)`
- `total ||ΔW||_F is 0.0`
- `leaked .inner. keys detected (<n> tensors)`
- `incomplete LoRA pairs detected (<n> orphans)`
- `shape mismatch in LoRA projections (<n> layers)`
- `non-finite weights detected (NaN/Inf)`
- `no lora weights found`


## Namespace Pinning (Anti-AI-Jacking)

Trust-on-first-use SQLite cache: records `(repo_id, author, created_at)`
the first time Soup sees a HuggingFace repo. Subsequent loads compare
the current Hub fingerprint to the recorded pin — refuses author change
or backward `created_at` jump unless the caller passes the
`allow_namespace_shift` argument, the `<new-author>` string, to the download path
(`utils/namespace_pin.py` validates it; it is a Python keyword argument, not a CLI
option) (case-insensitive author match;
bool rejected so callers can't smuggle a free-for-all bypass). Threat
model: an attacker watches a popular repo, waits for the original owner
to delete or expire it, then re-creates the same `owner/name` with
malicious weights. Without this control, anyone with Soup pinned to that
namespace silently pulls poison on the next run. **The gate is wired into
Hub model downloads** — it consults the pin before fetching and refuses a
mismatch (raising before any weights land). It fails **open** when repo
metadata can't be fetched (offline / rate-limited) so a transient hiccup
never blocks a legitimate download. The pin store uses SQLite WAL + a
cross-process file lock so concurrent fetches don't lose the trust anchor.


## License-Conflict Matrix at Merge

Closed compatibility table over 33 SPDX-ish licenses spanning Apache /
MIT / BSD / LGPL / MPL / GPL / AGPL / CC-BY / CC-BY-NC / Llama-2/3.x /
Gemma / Qwen-research / Mistral-research / OpenRAIL / OpenAI-ToS /
Anthropic-AUP. `soup adapters merge --license apache-2.0 --license
cc-by-nc-4.0 -o merged` refuses (non-commercial cannot combine with
permissive). When you don't pass `--license`, the license is
**auto-detected** from each adapter's `adapter_config.json` / `config.json`
/ model-card frontmatter (HF `llama3.1`-style ids map to canonical) and the
gate runs automatically when every adapter resolves to a known license. To
proceed past a flagged conflict, pass `--license-override "legal-cleared
2026-05-19 by alice"` (8-char min, 4096-char max reason) — the decision is
**recorded to the audit log** for later legal review.

Merge is additionally gated by the backdoor scanner: any input that
`soup adapters scan` flags FAIL (or that can't be scanned) refuses the
merge with exit 3 unless you pass `--allow-unscanned`.


## Airgap Bundle (`soup airgap-bundle`)

Single signed tarball with model + datasets + wheels + CUDA kernels +
embedded `manifest.json` listing SHA-256 per file. Sized for one-way
physical-media transfer through a data diode. A reproducibility receipt is
embedded as a top-level `repro-receipt.json` when you pass
`--repro-receipt <receipt.json>` (or auto-detected from
`<model>/repro-receipt.json`):

```bash
soup airgap-bundle --model ./out --output bundle.tar --repro-receipt repro.json
```

Default 100 GiB cap;
refuses oversize. Deterministic dataset labeling by sorted basename
(NOT argv order) so the same inputs in different argv order produce
identical manifests. TOCTOU defence: `os.lstat + S_ISLNK` re-check on
parent + final output path before `mkstemp`; atomic `os.replace` from a
sibling tempfile. `tarfile.data_filter` set on Python 3.12+ so any
future caller adding `tar.extractall` automatically gets the safe-mode
extraction filter. `soup airgap-bundle` is intentionally a top-level
command (not `soup deploy airgap-bundle`) — it's an export operation,
not a deploy target.
