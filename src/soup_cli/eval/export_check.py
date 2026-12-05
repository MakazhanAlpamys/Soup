"""Export behavior checker — issue #2048.

Verifies that an exported model artifact (merged safetensors, or a
directory produced by ``soup merge``) still behaves like the LoRA
adapter it came from.

The core question: *did the LoRA delta survive the export?*

Three models are compared on identical prompts with greedy decoding:

  base     — the unmodified base model.
  ref      — base + LoRA adapter (the reference behavior).
  exported — the exported artifact under test.

A prompt where the adapter did *not* change the base output is
uninformative (the delta is silent there).  For prompts where the
adapter *did* change the output, we check whether the exported artifact
follows the adapter (delta preserved) or reverts to the base (delta
lost).

Verdict taxonomy (matching the Soup gate taxonomy):
  PASS          — exported model matches the adapter on every active prompt,
                  at least one prompt is active, and overall agreement meets
                  the threshold.
  DELTA_LOST    — on at least one prompt where the adapter changed the
                  output the exported model reverted to the base; exit 2.
  LOW_AGREEMENT — agreement fell below ``min_agreement`` without a clean
                  delta-lost case; exit 2.
  NO_EVIDENCE   — no live prompts exposed an adapter change, or only stubs
                  ran, so fidelity cannot be verified; exit 2.

Only HuggingFace safetensors directories and standalone GGUF files are
supported for live generation. A GGUF file is run through the pinned
llama.cpp ``llama-cli`` binary (the same toolchain ``soup export`` pins
for conversion); its verdict rests on greedy-output agreement alone,
because llama.cpp's perplexity tool is not wired through the llama proxy
allowlist and the logprobs of a generated continuation are not the
prompt-text NLL the HuggingFace stages report. ONNX, TensorRT, and
MLX-fused artifacts are refused with exit 3 and a diagnostic naming the
limitation.
"""

from __future__ import annotations

import math
import os
import subprocess  # noqa: S404 — list-args invocation only, never a shell
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol, Union

from soup_cli.utils.terminal import for_terminal, strip_control

if TYPE_CHECKING:
    from rich.table import Table


# ---------------------------------------------------------------------------
# Supported-format guard
# ---------------------------------------------------------------------------

#: Suffixes that belong to formats we cannot run live generation against.
#: (GGUF is handled separately above — it runs through llama-cli.)
_REFUSED_SUFFIXES: frozenset[str] = frozenset({
    ".onnx", ".plan", ".engine", ".trt",
})

#: Weight filenames that indicate an MLX-fused directory.
_MLX_WEIGHT_NAMES: frozenset[str] = frozenset({
    "weights.npz",
})


def classify_artifact(path: Path) -> str:
    """Return a short format label or raise ValueError for unsupported formats.

    Returns ``'hf'`` for directories that look like HuggingFace
    safetensors models (or merged LoRA outputs) and ``'gguf'`` for
    standalone GGUF files, which are run through ``llama-cli``.

    Raises ``ValueError`` with a human-readable message for ONNX,
    TensorRT, and MLX-fused artifacts so the CLI can exit with
    EXIT_USAGE_ERROR (3) and a clear diagnostic.
    """
    if not path.exists():
        raise ValueError(f"path not found: {path}")

    # --- Standalone file formats ---
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".gguf":
            return "gguf"
        if suffix in _REFUSED_SUFFIXES:
            raise ValueError(
                f"'{path}' has suffix '{suffix}'. "
                "export-check only supports HuggingFace merged-model directories "
                f"(safetensors) and standalone GGUF files. "
                f"Unsupported format: '{suffix}'."
            )
        raise ValueError(
            f"'{path}' is a file with an unrecognised suffix '{path.suffix}'. "
            "export-check expects a directory containing safetensors weight files."
        )

    # --- Directory: check for MLX-fused weights ---
    try:
        dir_files = {entry.name for entry in os.scandir(path)}
    except OSError as exc:
        raise ValueError(f"cannot list '{path}': {exc}") from exc

    if "adapter_config.json" in dir_files:
        raise ValueError(
            f"'{path}' is a LoRA adapter directory, not a merged model. "
            "Pass the merged artifact to --exported, not the adapter."
        )

    if _MLX_WEIGHT_NAMES & dir_files:
        raise ValueError(
            f"'{path}' appears to be an MLX-fused model directory (contains "
            f"{_MLX_WEIGHT_NAMES & dir_files}). "
            "export-check does not support MLX-fused artifacts; "
            "use mlx_lm.generate directly to validate MLX models."
        )

    # Presence of at least one safetensors file is the HF signal.
    # (adapter_model.safetensors, model.safetensors, model-00001-of-*.safetensors …)
    has_safetensors = any(
        name.endswith(".safetensors") or name.endswith(".bin")
        for name in dir_files
    )
    if not has_safetensors:
        raise ValueError(
            f"'{path}' does not look like a HuggingFace model directory — "
            "no *.safetensors or *.bin weight files found."
        )

    return "hf"


# ---------------------------------------------------------------------------
# Text-distance helper (no extra dependencies)
# ---------------------------------------------------------------------------

def _char_overlap_ratio(a: str, b: str) -> float:
    """Return the character-level Jaccard overlap between *a* and *b*.

    Returns 1.0 when both strings are identical, 0.0 when they share no
    characters.  Uses a simple set-of-positions approach (bigrams over
    characters) for a stable, no-dependency distance that works well for
    short generation outputs.
    """
    if a == b:
        return 1.0
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    # Build character bigrams
    def bigrams(s: str) -> list[str]:
        return [s[i:i + 2] for i in range(len(s) - 1)] or list(s)

    bg_a = bigrams(a)
    bg_b = bigrams(b)
    set_a = set(bg_a)
    set_b = set(bg_b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0


def _first_divergent_pos(a: str, b: str) -> Optional[int]:
    """Return the character index of the first difference, or None if equal."""
    for idx, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            return idx
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GenerationOutput:
    """Generation output including raw decoded text and token IDs."""

    text: str
    token_ids: list[int]


class ModelEvaluator(Protocol):
    """Protocol for model evaluation in export-check."""

    #: False when this evaluator cannot report prompt-text NLL (the GGUF
    #: evaluator runs through llama-cli, which has no prompt-NLL path).
    #: The run functions then skip NLL for that stage and the verdict rests
    #: on greedy-output agreement alone.
    supports_nll: bool

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationOutput:
        """Run greedy decoding on prompt and return text and generated token IDs."""
        ...

    def compute_nll(self, texts: list[str]) -> float:
        """Compute mean next-token negative log-likelihood on texts."""
        ...


class FunctionModelEvaluator:
    """Adapts a text or token-aware callable into a ModelEvaluator."""

    supports_nll = True

    def __init__(
        self,
        gen_fn: Callable[[str], str | GenerationOutput],
        nll_fn: Optional[Callable[[list[str]], float]] = None,
    ) -> None:
        self._gen_fn = gen_fn
        self._nll_fn = nll_fn

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationOutput:  # noqa: ARG002
        output = self._gen_fn(prompt)
        if isinstance(output, GenerationOutput):
            return output
        # Approximate tokens via utf-8 bytes for synthetic / stub functions without a tokenizer
        token_ids = list(output.encode("utf-8"))
        return GenerationOutput(text=output, token_ids=token_ids)

    def compute_nll(self, texts: list[str]) -> float:
        if self._nll_fn is not None:
            return self._nll_fn(texts)
        return 0.0


def _coerce_evaluator(
    evaluator_or_callable: Union[
        ModelEvaluator, Callable[[str], str], Callable[[str], GenerationOutput]
    ],
) -> ModelEvaluator:
    """Ensure an evaluator object conforms to ModelEvaluator."""
    if hasattr(evaluator_or_callable, "generate") and hasattr(evaluator_or_callable, "compute_nll"):
        return evaluator_or_callable  # type: ignore[return-value]

    # It's a callable
    def _adapted(prompt: str) -> str | GenerationOutput:
        res = evaluator_or_callable(prompt)  # type: ignore[operator]
        return res if isinstance(res, GenerationOutput) else str(res)

    return FunctionModelEvaluator(_adapted)


def _first_divergent_token(a: list[int], b: list[int]) -> Optional[int]:
    """Return the 0-based token index of the first difference, or None if equal."""
    for idx, (ta, tb) in enumerate(zip(a, b)):
        if ta != tb:
            return idx
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


@dataclass(frozen=True)
class ExportCheckPromptRow:
    """Per-prompt comparison result."""

    prompt: str
    base_output: str
    ref_output: str
    exported_output: str
    #: True when the adapter changed the base output on this prompt.
    adapter_active: bool
    #: Similarity of exported vs reference (1.0 = identical).
    agree_export_ref: float
    #: Whether the exported output exactly matches the adapter reference output.
    exact_match_export_ref: bool
    #: Similarity of exported vs base (1.0 = identical).
    agree_export_base: float
    #: 0-based index of first divergent token between exported and ref (None if identical).
    #: None for GGUF runs: llama-cli prints text, not token IDs, so the
    #: exported token list is UTF-8 bytes and the column would report a
    #: divergence at 0 even when the texts are equal. The character
    #: position below is reported instead.
    first_divergent_token: Optional[int]
    #: Position of first divergent character between exported and ref (legacy char offset).
    first_divergent_char: Optional[int]
    #: "DELTA_LOST" | "PASS" | "INACTIVE" (adapter did not change output here)
    verdict: str


class NonFiniteNLLError(RuntimeError):
    """Raised when a model stage produces a NaN or infinite NLL."""

    def __init__(self, stage: str, value: float) -> None:
        self.stage = stage
        self.value = value
        super().__init__(
            f"Computed NLL for {stage} model is non-finite ({value!r}); "
            "cannot evaluate export fidelity."
        )


def _validate_finite_nll(stage: str, value: float) -> float:
    """Validate that a computed NLL for *stage* is finite."""
    if isinstance(value, bool) or not math.isfinite(value):
        raise NonFiniteNLLError(stage, value)
    return value


@dataclass(frozen=True)
class ExportCheckResult:
    """Aggregate result returned by :func:`run_export_check`."""

    rows: list[ExportCheckPromptRow]
    overall_agreement: float
    exact_match_rate: float
    active_prompt_count: int
    delta_lost: bool
    passed: bool
    base_nll: Optional[float] = None
    ref_nll: Optional[float] = None
    exported_nll: Optional[float] = None
    verdict: str = "PASS"
    stub: bool = False
    #: Absolute path of the llama-cli binary that ran the exported stage,
    #: for GGUF runs; None for safetensors runs and stub runs.
    llama_cli: Optional[str] = None

    def to_json(self) -> str:
        import json

        for stage, val in (
            ("base", self.base_nll),
            ("reference", self.ref_nll),
            ("exported", self.exported_nll),
        ):
            if val is not None:
                _validate_finite_nll(stage, val)

        # JSON is emitted directly to the terminal by the CLI. Sanitize only
        # this render-time copy so model comparison and result objects retain
        # their original prompt/output strings.
        rows = [asdict(row) for row in self.rows]
        for row in rows:
            for field in ("prompt", "base_output", "ref_output", "exported_output"):
                row[field] = for_terminal(row[field])

        # What the verdict rested on: without an exported NLL (GGUF runs —
        # llama-cli has no prompt-text NLL path) it is greedy-output
        # agreement only; with one, the NLL closer-to-base check also ran.
        if self.stub:
            verdict_basis = "stub generators"
        elif self.exported_nll is None:
            verdict_basis = "greedy agreement only"
        else:
            verdict_basis = "greedy agreement and NLL"

        payload: dict[str, Any] = {
            "overall_agreement": self.overall_agreement,
            "exact_match_rate": self.exact_match_rate,
            "active_prompt_count": self.active_prompt_count,
            "delta_lost": self.delta_lost,
            "passed": self.passed,
            "verdict": self.verdict,
            "verdict_basis": verdict_basis,
            "base_nll": self.base_nll,
            "ref_nll": self.ref_nll,
            "exported_nll": self.exported_nll,
            "llama_cli": self.llama_cli,
            "rows": rows,
        }
        if self.stub:
            payload["stub"] = True
        return json.dumps(payload, indent=2, allow_nan=False)


# ---------------------------------------------------------------------------
# Core comparison logic
# ---------------------------------------------------------------------------

# Default prompts used when the caller does not supply a prompts file.
# These are intentionally generic — they probe basic instruction-following
# without requiring any specific fine-tuning domain.
_DEFAULT_PROMPTS: tuple[str, ...] = (
    "Summarise this text in one sentence: The quick brown fox jumps over the lazy dog.",
    "What is 7 multiplied by 8?",
    "List three primary colors.",
    "Translate 'hello' to Spanish.",
    "Complete the sentence: The capital of France is",
)


def load_prompts_file(path: str) -> list[str]:
    """Read prompts from a JSONL or plain-text file.

    Supports:
    - JSONL objects with a ``"prompt"`` key.
    - Alpaca-format objects with an ``"instruction"`` key (and optional ``"input"``).
    - ChatML-format objects with a ``"messages"`` key (extracts user/system messages).
    - JSONL bare JSON strings (e.g. ``"Hello world"``).
    - Plain text files (one prompt per non-empty line).

    Raises ``ValueError`` on parse failures with file name and line number.
    """
    import json

    result: list[str] = []
    with open(path, encoding="utf-8-sig") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue

            prompt = line
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{lineno}: invalid JSON — {exc}"
                    ) from exc
                if not isinstance(obj, dict):
                    raise ValueError(
                        f"{path}:{lineno}: JSONL row must be a JSON object, "
                        f"got {type(obj).__name__}"
                    )
                if "prompt" in obj:
                    prompt = obj["prompt"]
                    if not isinstance(prompt, str):
                        raise ValueError(
                            f"{path}:{lineno}: 'prompt' field must be a string, "
                            f"got {type(prompt).__name__}"
                        )
                elif "instruction" in obj:
                    # Alpaca format: instruction + optional input
                    instruction = obj["instruction"]
                    if not isinstance(instruction, str):
                        raise ValueError(
                            f"{path}:{lineno}: 'instruction' field must be a string, "
                            f"got {type(instruction).__name__}"
                        )
                    inp = obj.get("input", "")
                    if inp and isinstance(inp, str):
                        prompt = f"{instruction}\n\n{inp}".strip()
                    else:
                        prompt = instruction
                elif "messages" in obj:
                    # ChatML format: list of messages dicts [{"role": ..., "content": ...}]
                    msgs = obj["messages"]
                    if not isinstance(msgs, list):
                        raise ValueError(
                            f"{path}:{lineno}: 'messages' field must be a list, "
                            f"got {type(msgs).__name__}"
                        )
                    content_parts = [
                        m["content"] for m in msgs
                        if isinstance(m, dict) and m.get("role") in ("user", "system")
                        and isinstance(m.get("content"), str)
                    ]
                    if not content_parts:
                        raise ValueError(
                            f"{path}:{lineno}: 'messages' needs text from a user or system turn"
                        )
                    prompt = "\n\n".join(content_parts)
                else:
                    raise ValueError(
                        f"{path}:{lineno}: JSON object missing recognizable prompt key "
                        f"(expected 'prompt', 'instruction', or 'messages')"
                    )
            elif line.startswith('"') and line.endswith('"') and len(line) >= 2:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    pass
                else:
                    if isinstance(obj, str):
                        prompt = obj
            if not prompt.strip():
                raise ValueError(f"{path}:{lineno}: prompt must not be blank")
            result.append(prompt)
    if not result:
        raise ValueError(f"'{path}' contains no prompts.")
    return result


def _normalize_completion(text: str) -> str:
    """Strip trailing newlines for comparison — one rule, both sides.

    The GGUF parser used to strip them while the HF stages did not, so a
    completion ending in newlines counted as a difference of the export
    even when the text was the same. The rule lives here only and is
    applied to all three stages in the comparison functions; the raw
    generation text stays untouched everywhere else.
    """
    return text.rstrip("\n")


def _compare_one(
    *,
    prompt: str,
    base_eval: ModelEvaluator,
    ref_eval: ModelEvaluator,
    exported_eval: ModelEvaluator,
) -> ExportCheckPromptRow:
    """Run a single prompt through all three evaluators and compute metrics."""
    base_res = base_eval.generate(prompt)
    ref_res = ref_eval.generate(prompt)
    exp_res = exported_eval.generate(prompt)

    # One trailing-newline rule for both sides (see _normalize_completion):
    # the rows hold the compared text, so the rule is applied here, before
    # any agreement, exact-match, or divergence is computed.
    base_out = _normalize_completion(base_res.text)
    ref_out = _normalize_completion(ref_res.text)
    exp_out = _normalize_completion(exp_res.text)

    adapter_active = (base_out != ref_out) or (base_res.token_ids != ref_res.token_ids)
    agree_exp_ref = _char_overlap_ratio(exp_out, ref_out)
    agree_exp_base = _char_overlap_ratio(exp_out, base_out)
    first_div_char = _first_divergent_pos(exp_out, ref_out)
    # A GGUF run has no token IDs: llama-cli prints text, so the exported
    # token list is UTF-8 bytes and comparing it against HF token IDs
    # reports a divergence at 0 even when the texts are equal. The row
    # keeps the character position instead; the token column stays empty.
    first_div_tok = (
        None
        if isinstance(exported_eval, LlamaCppGGUFBackendEvaluator)
        else _first_divergent_token(exp_res.token_ids, ref_res.token_ids)
    )

    if not adapter_active:
        verdict = "INACTIVE"
    elif agree_exp_ref >= agree_exp_base:
        # Exported is at least as close to reference as to base → delta survived.
        verdict = "PASS"
    else:
        # Exported is closer to base than to reference → delta was lost.
        verdict = "DELTA_LOST"

    return ExportCheckPromptRow(
        prompt=prompt,
        base_output=base_out,
        ref_output=ref_out,
        exported_output=exp_out,
        adapter_active=adapter_active,
        agree_export_ref=agree_exp_ref,
        exact_match_export_ref=(exp_out == ref_out),
        agree_export_base=agree_exp_base,
        first_divergent_token=first_div_tok,
        first_divergent_char=first_div_char,
        verdict=verdict,
    )


def _aggregate_rows_and_nll(
    *,
    prompts: list[str],
    base_outputs: list[GenerationOutput],
    ref_outputs: list[GenerationOutput],
    exp_outputs: list[GenerationOutput],
    base_nll_val: Optional[float],
    ref_nll_val: Optional[float],
    exp_nll_val: Optional[float],
    min_agreement: float,
    stub: bool,
    llama_cli: Optional[str] = None,
) -> ExportCheckResult:
    """Shared aggregation logic used by run_export_check and
    run_export_check_from_factories.
    """
    rows: list[ExportCheckPromptRow] = []
    for prompt, base_res, ref_res, exp_res in zip(prompts, base_outputs, ref_outputs, exp_outputs):
        # One trailing-newline rule for both sides (see _normalize_completion).
        base_out = _normalize_completion(base_res.text)
        ref_out = _normalize_completion(ref_res.text)
        exp_out = _normalize_completion(exp_res.text)

        adapter_active = (base_out != ref_out) or (base_res.token_ids != ref_res.token_ids)
        agree_exp_ref = _char_overlap_ratio(exp_out, ref_out)
        agree_exp_base = _char_overlap_ratio(exp_out, base_out)
        first_div_char = _first_divergent_pos(exp_out, ref_out)
        # A GGUF run has no token IDs (llama_cli is set only for GGUF
        # runs): the exported token list is UTF-8 bytes, and comparing it
        # against HF token IDs reports a divergence at 0 even when the
        # texts are equal. The row keeps the character position instead.
        first_div_tok = (
            None
            if llama_cli is not None
            else _first_divergent_token(exp_res.token_ids, ref_res.token_ids)
        )

        if not adapter_active:
            row_verdict = "INACTIVE"
        elif agree_exp_ref >= agree_exp_base:
            row_verdict = "PASS"
        else:
            row_verdict = "DELTA_LOST"

        rows.append(ExportCheckPromptRow(
            prompt=prompt,
            base_output=base_out,
            ref_output=ref_out,
            exported_output=exp_out,
            adapter_active=adapter_active,
            agree_export_ref=agree_exp_ref,
            exact_match_export_ref=(exp_out == ref_out),
            agree_export_base=agree_exp_base,
            first_divergent_token=first_div_tok,
            first_divergent_char=first_div_char,
            verdict=row_verdict,
        ))

    active_rows = [row for row in rows if row.adapter_active]
    delta_lost_generation = any(row.verdict == "DELTA_LOST" for row in active_rows)

    overall_agreement = (
        sum(row.agree_export_ref for row in active_rows) / len(active_rows)
        if active_rows
        else 0.0
    )
    exact_match_rate = (
        sum(row.exact_match_export_ref for row in active_rows) / len(active_rows)
        if active_rows
        else 0.0
    )

    for stage, val in (
        ("base", base_nll_val),
        ("reference", ref_nll_val),
        ("exported", exp_nll_val),
    ):
        if val is not None:
            _validate_finite_nll(stage, val)

    nll_delta_lost = False
    all_nlls_present = (
        base_nll_val is not None and ref_nll_val is not None and exp_nll_val is not None
    )
    if not stub and all_nlls_present:
        adapter_nll_delta = abs(base_nll_val - ref_nll_val)  # type: ignore[operator]
        if adapter_nll_delta > 1e-4:
            dist_exp_ref = abs(exp_nll_val - ref_nll_val)  # type: ignore[operator]
            dist_exp_base = abs(exp_nll_val - base_nll_val)  # type: ignore[operator]
            if dist_exp_base < dist_exp_ref:
                nll_delta_lost = True

    delta_lost = not stub and (delta_lost_generation or nll_delta_lost)

    if delta_lost:
        verdict = "DELTA_LOST"
        passed = False
    elif stub or not active_rows:
        verdict = "NO_EVIDENCE"
        passed = False
    elif overall_agreement < min_agreement:
        verdict = "LOW_AGREEMENT"
        passed = False
    else:
        verdict = "PASS"
        passed = True

    return ExportCheckResult(
        rows=rows,
        overall_agreement=overall_agreement,
        exact_match_rate=exact_match_rate,
        active_prompt_count=len(active_rows),
        delta_lost=delta_lost,
        passed=passed,
        base_nll=base_nll_val,
        ref_nll=ref_nll_val,
        exported_nll=exp_nll_val,
        verdict=verdict,
        stub=stub,
        llama_cli=llama_cli,
    )


# Type alias for a model factory callable.
ModelFactory = Callable[[], ModelEvaluator]


def _validate_min_agreement(value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError("min_agreement must be between 0 and 1.")


def run_export_check_from_factories(
    *,
    base_factory: ModelFactory,
    ref_factory: ModelFactory,
    exported_factory: ModelFactory,
    prompts: Optional[list[str]] = None,
    min_agreement: float = 0.80,
    compute_nll: bool = True,
    stub: bool = False,
) -> ExportCheckResult:
    """Load, evaluate, and unload each model sequentially to avoid concurrent memory use.

    Each factory is called exactly once.  The model it returns is used for
    all prompts, then explicitly released before the next factory is called.
    This keeps only one model in memory at a time.

    Parameters
    ----------
    base_factory:
        Zero-argument callable that loads and returns the base ModelEvaluator.
    ref_factory:
        Zero-argument callable that loads and returns the reference (adapter) ModelEvaluator.
    exported_factory:
        Zero-argument callable that loads and returns the exported ModelEvaluator.
    prompts:
        Prompts to run. Defaults to :data:`_DEFAULT_PROMPTS` when ``None``.
    min_agreement:
        Minimum required average ``agree_export_ref`` score across active prompts. Range [0, 1].
    compute_nll:
        Whether to calculate causal next-token NLL over the ``--prompts`` texts
        (prefer prompts the adapter was not trained on).
    stub:
        True when synthetic stubs are used instead of live models.

    Returns
    -------
    ExportCheckResult
    """
    import gc

    _validate_min_agreement(min_agreement)
    effective_prompts = prompts if prompts is not None else list(_DEFAULT_PROMPTS)
    if not effective_prompts:
        raise ValueError("No prompts provided.")

    # --- Pass 1: base model ---
    base_eval = base_factory()
    base_outputs = [base_eval.generate(p) for p in effective_prompts]
    base_nll_val: Optional[float] = None
    if compute_nll and not stub and getattr(base_eval, "supports_nll", True):
        base_nll_val = _validate_finite_nll("base", base_eval.compute_nll(effective_prompts))
    # Keep the base tokenizer and its prompt limit for the GGUF check in
    # pass 3: the model itself is released, the tokenizer is small.
    base_tokenizer, base_prompt_limit = _hf_prompt_tokenizer_and_limit(base_eval)
    del base_eval
    gc.collect()

    # --- Pass 2: reference (adapter) model ---
    ref_eval = ref_factory()
    ref_outputs = [ref_eval.generate(p) for p in effective_prompts]
    ref_nll_val: Optional[float] = None
    if compute_nll and not stub and getattr(ref_eval, "supports_nll", True):
        ref_nll_val = _validate_finite_nll("reference", ref_eval.compute_nll(effective_prompts))
    del ref_eval
    gc.collect()

    # --- Pass 3: exported model ---
    exp_eval = exported_factory()
    _refuse_gguf_overlong_prompts(
        prompts=effective_prompts,
        exported_eval=exp_eval,
        tokenizer=base_tokenizer,
        max_prompt_tokens=base_prompt_limit,
    )
    exp_outputs = [exp_eval.generate(p) for p in effective_prompts]
    exp_nll_val: Optional[float] = None
    if compute_nll and not stub and getattr(exp_eval, "supports_nll", True):
        exp_nll_val = _validate_finite_nll("exported", exp_eval.compute_nll(effective_prompts))
    # The report names the binary that ran the exported stage (GGUF runs).
    exp_llama_cli = getattr(exp_eval, "llama_cli_path", None)
    del exp_eval
    gc.collect()

    return _aggregate_rows_and_nll(
        prompts=effective_prompts,
        base_outputs=base_outputs,
        ref_outputs=ref_outputs,
        exp_outputs=exp_outputs,
        base_nll_val=base_nll_val,
        ref_nll_val=ref_nll_val,
        exp_nll_val=exp_nll_val,
        min_agreement=min_agreement,
        stub=stub,
        llama_cli=exp_llama_cli,
    )


def run_export_check(
    *,
    base_gen: Union[ModelEvaluator, Callable[[str], str], Callable[[str], GenerationOutput]],
    ref_gen: Union[ModelEvaluator, Callable[[str], str], Callable[[str], GenerationOutput]],
    exported_gen: Union[ModelEvaluator, Callable[[str], str], Callable[[str], GenerationOutput]],
    prompts: Optional[list[str]] = None,
    min_agreement: float = 0.80,
    compute_nll: bool = True,
    stub: bool = False,
) -> ExportCheckResult:
    """Compare base, reference (adapter), and exported model on *prompts*.

    Parameters
    ----------
    base_gen:
        Evaluator or generator for the unmodified base model.
    ref_gen:
        Evaluator or generator for the reference model (base + LoRA adapter).
    exported_gen:
        Evaluator or generator for the exported artifact under test.
    prompts:
        Prompts to run. Defaults to :data:`_DEFAULT_PROMPTS` when ``None``.
    min_agreement:
        Minimum required average ``agree_export_ref`` score across prompts
        where the adapter changes the base model's output. Range [0, 1]. The default 0.80
        allows minor wording drift while the closer-to-base check still
        rejects an export that has reverted to base behavior.
    compute_nll:
        Whether to calculate causal next-token NLL over the ``--prompts`` texts
        (prefer prompts the adapter was not trained on).
    stub:
        True when synthetic stubs are used instead of live models.

    Returns
    -------
    ExportCheckResult
    """
    _validate_min_agreement(min_agreement)
    effective_prompts = prompts if prompts is not None else list(_DEFAULT_PROMPTS)
    if not effective_prompts:
        raise ValueError("No prompts provided.")

    base_eval = _coerce_evaluator(base_gen)
    ref_eval = _coerce_evaluator(ref_gen)
    exp_eval = _coerce_evaluator(exported_gen)

    _base_tokenizer, _base_prompt_limit = _hf_prompt_tokenizer_and_limit(base_eval)
    _refuse_gguf_overlong_prompts(
        prompts=effective_prompts,
        exported_eval=exp_eval,
        tokenizer=_base_tokenizer,
        max_prompt_tokens=_base_prompt_limit,
    )

    base_outputs = [base_eval.generate(p) for p in effective_prompts]
    ref_outputs = [ref_eval.generate(p) for p in effective_prompts]
    exp_outputs = [exp_eval.generate(p) for p in effective_prompts]

    # NLL over the --prompts texts (all three evaluators are still in scope here).
    # A stage whose evaluator cannot report NLL (supports_nll False, e.g. the
    # GGUF evaluator) keeps None; the aggregate then skips the NLL
    # closer-to-base check and the verdict rests on generation agreement.
    base_nll_val: Optional[float] = None
    ref_nll_val: Optional[float] = None
    exp_nll_val: Optional[float] = None
    if compute_nll and not stub:
        if getattr(base_eval, "supports_nll", True):
            base_nll_val = _validate_finite_nll("base", base_eval.compute_nll(effective_prompts))
        if getattr(ref_eval, "supports_nll", True):
            ref_nll_val = _validate_finite_nll("reference", ref_eval.compute_nll(effective_prompts))
        if getattr(exp_eval, "supports_nll", True):
            exp_nll_val = _validate_finite_nll("exported", exp_eval.compute_nll(effective_prompts))

    # The report names the binary that ran the exported stage (GGUF runs).
    exp_llama_cli = getattr(exp_eval, "llama_cli_path", None)

    return _aggregate_rows_and_nll(
        prompts=effective_prompts,
        base_outputs=base_outputs,
        ref_outputs=ref_outputs,
        exp_outputs=exp_outputs,
        base_nll_val=base_nll_val,
        ref_nll_val=ref_nll_val,
        exp_nll_val=exp_nll_val,
        min_agreement=min_agreement,
        stub=stub,
        llama_cli=exp_llama_cli,
    )


# ---------------------------------------------------------------------------
# Model generator factory (lazy — avoids module-level heavy imports)
# ---------------------------------------------------------------------------

class HFCausalLMEvaluator:
    """Evaluates a causal LM: greedy text generation and masked NLL computation."""

    supports_nll = True

    def __init__(self, model: Any, tokenizer: Any, *, max_new_tokens: int = 128) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._max_new_tokens = max_new_tokens
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def max_prompt_tokens(self, max_new_tokens: Optional[int] = None) -> int:
        """Longest prompt, in tokens, that :meth:`generate` passes uncut.

        generate() truncates the prompt to the model context minus the new
        tokens it will generate; a longer prompt loses its head there.
        """
        if max_new_tokens is None:
            max_new_tokens = self._max_new_tokens
        max_pos = getattr(self.model.config, "n_positions", None) or getattr(
            self.model.config, "max_position_embeddings", 2048
        )
        return max(1, max_pos - max_new_tokens)

    def generate(self, prompt: str, max_new_tokens: Optional[int] = None) -> GenerationOutput:
        if not prompt:
            return GenerationOutput(text="", token_ids=[])

        if max_new_tokens is None:
            max_new_tokens = self._max_new_tokens
        max_prompt_len = self.max_prompt_tokens(max_new_tokens)
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_prompt_len
        )
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        prompt_len = inputs["input_ids"].shape[1]
        new_token_ids = outputs[0][prompt_len:].tolist()
        text = self.tokenizer.decode(new_token_ids, skip_special_tokens=True)
        return GenerationOutput(text=text, token_ids=new_token_ids)

    def compute_nll(self, texts: list[str]) -> float:
        import torch
        from torch.nn import functional as torch_f

        if not texts:
            return 0.0

        max_pos = getattr(self.model.config, "n_positions", None) or getattr(
            self.model.config, "max_position_embeddings", 2048
        )
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=max_pos
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        # A left pad cannot predict the first real token, even though its label is unmasked.
        shift_mask = attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()

        loss_flat = torch_f.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        )
        loss_flat = loss_flat.view(shift_labels.shape).masked_fill(~shift_mask, 0)
        total_loss = float(loss_flat.sum().item())
        total_tokens = float(shift_mask.sum().item())
        return total_loss / total_tokens if total_tokens > 0 else 0.0


def _hf_prompt_tokenizer_and_limit(
    evaluator: ModelEvaluator,
) -> tuple[Optional[Any], Optional[int]]:
    """Return (tokenizer, prompt-token limit) for an HF evaluator.

    Returns (None, None) for evaluators without a tokenizer or a prompt
    limit (stubs, the GGUF evaluator): there is nothing to check a prompt
    length against. The tokenizer alone is small (no model weights), so
    callers may hold it while the model itself is released.
    """
    tokenizer = getattr(evaluator, "tokenizer", None)
    limit_fn = getattr(evaluator, "max_prompt_tokens", None)
    if tokenizer is None or not callable(limit_fn):
        return None, None
    return tokenizer, limit_fn()


def make_hf_evaluator(
    model_path: str,
    *,
    max_new_tokens: int = 128,
) -> HFCausalLMEvaluator:
    """Return a HuggingFace evaluator for *model_path*."""
    if max_new_tokens < 1 or max_new_tokens > 4096:
        raise ValueError("max_new_tokens must be in [1, 4096]")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=False)
    model.eval()
    return HFCausalLMEvaluator(model, tokenizer, max_new_tokens=max_new_tokens)


def make_hf_adapter_evaluator(
    adapter_path: str,
    base_model: str,
    *,
    max_new_tokens: int = 128,
) -> HFCausalLMEvaluator:
    """Return a HuggingFace+PEFT evaluator for *adapter_path* on *base_model*."""
    if max_new_tokens < 1 or max_new_tokens > 4096:
        raise ValueError("max_new_tokens must be in [1, 4096]")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=False)
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return HFCausalLMEvaluator(model, tokenizer, max_new_tokens=max_new_tokens)


def make_hf_generator(
    model_path: str,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,  # noqa: ARG001
) -> Callable[[str], str]:
    """Return a greedy HuggingFace generator for *model_path*.

    Raises ``ImportError`` when transformers is not installed, or
    ``OSError`` / ``ValueError`` on a bad path.
    """
    evaluator = make_hf_evaluator(model_path, max_new_tokens=max_new_tokens)

    def _generate(prompt: str) -> str:
        return evaluator.generate(prompt, max_new_tokens=max_new_tokens).text

    return _generate


def make_hf_adapter_generator(
    adapter_path: str,
    base_model: str,
    *,
    max_new_tokens: int = 128,
) -> Callable[[str], str]:
    """Return a greedy HuggingFace+PEFT generator for *adapter_path* on *base_model*.

    Raises ``ImportError`` when transformers / peft are not installed.
    """
    evaluator = make_hf_adapter_evaluator(
        adapter_path=adapter_path,
        base_model=base_model,
        max_new_tokens=max_new_tokens,
    )

    def _generate(prompt: str) -> str:
        return evaluator.generate(prompt, max_new_tokens=max_new_tokens).text

    return _generate


# ---------------------------------------------------------------------------
# GGUF evaluation through llama.cpp (#2048, GGUF slice)
# ---------------------------------------------------------------------------

#: Default per-prompt wall-clock budget for one llama-cli run, in seconds.
#: A tiny CPU model answers in seconds; 120 s bounds a hung binary without
#: failing a slow cold start, and the whole GGUF stage stays bounded by
#: prompts x timeout.
_DEFAULT_LLAMA_CLI_TIMEOUT_SECONDS = 120

#: Maximum stderr tail kept in a llama-cli failure message, in characters.
#: The binary prints model-load lines on failure; the tail is where the
#: cause is, and the cap keeps the diagnostic readable.
_LLAMA_CLI_STDERR_TAIL_CHARS = 500

#: Jinja chat template passed to llama-cli so it feeds the prompt through
#: untouched. llama-cli wraps ``-p`` in a chat template — the model's own,
#: or its ChatML default when the GGUF carries none — so without this the
#: model sees ``<|im_start|>user ... <|im_end|>`` around the prompt and
#: generates template echo instead of a continuation. This template renders
#: only the message content, which is exactly the raw prompt the HF stages
#: run. Verified on b12423: with it, llama-cli's greedy output matches the
#: HF greedy output byte-for-byte on real GPT-2 and on the tiny trained
#: models; without it, the same runs diverge (the GGUF answered
#: ``<|im_end|>`` on real GPT-2).
_LLAMA_CLI_CHAT_TEMPLATE_PASSTHROUGH = (
    "{%- for message in messages -%}{{ message.content }}{%- endfor -%}"
)


def find_llama_cli(*, explicit: Optional[str] = None) -> str:
    """Return the absolute path of the llama-cli binary export-check runs.

    Search order (first hit wins):
    1. ``explicit`` — a path passed by the caller (e.g. ``--llama-cli``).
    2. The ``build/bin``, ``bin``, and top-level directories of the
       llama.cpp checkout named by ``$LLAMA_CPP_PATH`` — the same variable
       ``soup export`` reads for its ``--llama-cpp`` checkout.
    3. The same three directories of ``~/.soup/llama.cpp`` — the pinned
       build ``soup export`` creates when it converts a model.
    4. The directories on PATH — the same lookup ``soup llama cli`` uses.

    The pinned build wins over PATH on purpose: the completion parser is
    written against llama.cpp b12423, the tag ``soup export`` pins, and a
    newer binary may print its output differently.

    Raises FileNotFoundError naming every place searched when nothing is found.
    """
    from soup_cli.utils.llama_proxy import resolve as _resolve_llama_cli

    if explicit:
        candidate = Path(explicit)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return os.path.realpath(candidate)
        raise FileNotFoundError(
            f"llama-cli not found at '{explicit}': not an executable file."
        )

    search_entries: list[str] = []
    llama_cpp_path = os.environ.get("LLAMA_CPP_PATH")
    if llama_cpp_path:
        checkout = os.path.abspath(llama_cpp_path)
        search_entries.append(os.path.join(checkout, "build", "bin"))
        search_entries.append(os.path.join(checkout, "bin"))
        search_entries.append(checkout)
    from soup_cli.utils.constants import SOUP_DIR

    soup_llama = Path.home() / SOUP_DIR / "llama.cpp"
    search_entries.append(str(soup_llama / "build" / "bin"))
    search_entries.append(str(soup_llama / "bin"))
    search_entries.append(str(soup_llama))
    search_entries.append(os.environ.get("PATH", os.defpath))
    search_path = os.pathsep.join(entry for entry in search_entries if entry)
    try:
        return _resolve_llama_cli("cli", [], binary_search_path=search_path).binary_path
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "llama-cli not found. Install llama.cpp (the pinned b12423 build "
            "from 'soup export' lands in ~/.soup/llama.cpp), put llama-cli on "
            "PATH, or set LLAMA_CPP_PATH to the llama.cpp checkout. Searched: "
            f"{search_path}"
        ) from exc


def _echo_prompt(prompt: str) -> str:
    """Return *prompt* as it appears in llama-cli stdout.

    The binary's stdout is decoded with universal newlines and then
    stripped of control characters, so the ``> {prompt}`` echo line holds
    the prompt with those two steps applied — not the raw prompt. A prompt
    with ``\\r\\n`` or a control character would otherwise never match its
    own echo.
    """
    return strip_control(prompt.replace("\r\n", "\n").replace("\r", "\n"))


def _extract_completion(stdout: str, prompt: str) -> str:
    """Return the generated completion from llama-cli stdout.

    The pinned binary always enters its REPL after the first generation, so
    stdout holds the banner, the ``> {prompt}`` echo, the completion, and a
    ``[ Prompt: ... | Generation: ... ]`` stats line. The completion is the
    text between the echo and the stats line. Raises RuntimeError when the
    echo is absent, so a format change fails loudly instead of comparing
    banner text. The raw text is returned as-is, trailing newlines
    included: the comparison strips them under one rule for both sides
    (see :func:`_normalize_completion`), so the parser must not strip
    them first.
    """
    marker = f"> {_echo_prompt(prompt)}\n"
    start = stdout.find(marker)
    if start < 0:
        raise RuntimeError(
            "llama-cli output did not contain the expected prompt echo; "
            "the binary's output format may have changed."
        )
    rest = stdout[start + len(marker):]
    end = rest.find("\n[ Prompt:")
    if end < 0:
        end = rest.find("\n> \n")
    if end >= 0:
        rest = rest[:end]
    return rest


class LlamaCppGGUFBackendEvaluator:
    """Runs a GGUF file through the pinned llama.cpp ``llama-cli`` binary.

    Greedy generation only (``--temp 0``), one subprocess per prompt. The
    binary is resolved once in :meth:`__init__`; the same argv shape is
    reused for every prompt.

    The flags are the pinned b12423 set, verified against that binary's
    ``--help``: ``--temp 0`` for greedy decoding, ``--no-display-prompt``
    and ``--log-disable`` to keep the run log out of stdout, ``--simple-io``
    for plain subprocess capture, and ``--chat-template`` with a
    passthrough template (see :data:`_LLAMA_CLI_CHAT_TEMPLATE_PASSTHROUGH`)
    so the prompt reaches the model raw instead of wrapped in ChatML.

    The prompt reaches the binary through a file (``-f``), never as an
    argv value: a prompt starting with ``-`` or ``@file`` would otherwise
    be read by the binary's option parser instead of as the prompt. ``-f``
    feeds the file through the same chat template and the binary echoes
    the prompt the same way, so the completion parser is unchanged
    (verified on b12423: identical echo and completion for the same
    prompt via ``-p`` and ``-f``).

    Two behaviours of the binary are handled explicitly. It enters its REPL
    after the first generation and waits on stdin, so stdin is
    ``DEVNULL``: end-of-file there makes it exit after one generation
    instead of waiting forever. And its stdout still carries the banner,
    the prompt echo and a stats line, so :func:`_extract_completion` cuts
    the completion out of those instead of comparing the whole stream.

    NLL is not supported (``supports_nll = False``): llama.cpp's
    perplexity tool is not wired through the llama proxy allowlist, and the
    logprobs of a generated continuation are not the prompt-text NLL the
    HuggingFace stages report, so the verdict for a GGUF export rests on
    greedy-output agreement alone. The base/reference NLLs are still
    computed and shown.

    Token IDs are the UTF-8 bytes of the completion, the same approximation
    :class:`FunctionModelEvaluator` uses for generators without a tokenizer:
    llama-cli prints text, not token IDs. They are not used as a token
    position: the comparison reports a character position for GGUF runs
    instead (see :func:`_compare_one`), because byte offsets are not
    token offsets.

    The prompt file is written with ``newline=""`` so a multiline prompt
    reaches the binary exactly as the HF stages see it: without it, the
    file write would translate ``\\n`` to ``\\r\\n`` on Windows. The file
    payload is the prompt plus one transport LF: the pinned b12423 binary
    strips exactly one final LF from a ``-f`` file (common/arg.cpp), so
    the strip consumes the transport LF and the model receives every byte
    of the prompt, trailing newline included. And the
    binary's output is decoded as UTF-8 with replacement characters
    (``encoding="utf-8"``, ``errors="replace"``): llama-cli prints UTF-8,
    and the locale code page on Windows would otherwise change a
    non-ASCII completion or raise on an undefined byte.
    """

    supports_nll = False

    def __init__(
        self,
        gguf_path: str,
        *,
        llama_cli: Optional[str] = None,
        timeout_seconds: int = _DEFAULT_LLAMA_CLI_TIMEOUT_SECONDS,
    ) -> None:
        if timeout_seconds < 1:
            raise ValueError("timeout_seconds must be at least 1")
        self._gguf_path = gguf_path
        self._llama_cli = find_llama_cli(explicit=llama_cli)
        self._timeout_seconds = timeout_seconds
        from soup_cli.utils.llama_proxy import LLAMA_ENV_ALLOWLIST
        from soup_cli.utils.tool_paths import filtered_environment

        self._env = filtered_environment(LLAMA_ENV_ALLOWLIST, os.environ)

    @property
    def llama_cli_path(self) -> str:
        """Absolute path of the llama-cli binary this evaluator runs."""
        return self._llama_cli

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationOutput:
        if not prompt:
            return GenerationOutput(text="", token_ids=[])
        # The prompt goes through a temp file (see the class docstring):
        # it must never appear in argv, where a leading ``-`` or ``@file``
        # would be read as an option. The file holds the prompt plus one
        # transport LF (see below) and is removed after the run, even when
        # the run fails or times out.
        # ``newline=""`` keeps ``\n`` as ``\n``: without it the write
        # translates newlines to ``\r\n`` on Windows and the binary sees a
        # different prompt than the HF stages.
        prompt_file = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".txt", delete=False
        )
        try:
            # The pinned b12423 binary strips exactly one final LF from a
            # ``-f`` file (common/arg.cpp). Appending one transport LF here
            # means that strip consumes the transport LF and the model
            # receives every byte of the prompt -- including a trailing
            # newline the HF stages keep. The echo check still matches the
            # original prompt, not the file payload.
            prompt_file.write(prompt + "\n")
            prompt_file.close()
            argv = [
                self._llama_cli,
                "-m", self._gguf_path,
                "-f", prompt_file.name,
                "-n", str(max_new_tokens),
                "--temp", "0",
                "--no-display-prompt",
                "--log-disable",
                "--simple-io",
                "--chat-template", _LLAMA_CLI_CHAT_TEMPLATE_PASSTHROUGH,
            ]
            try:
                # UTF-8 with replacement: llama-cli prints UTF-8, and the
                # locale code page on Windows would otherwise change a
                # non-ASCII completion or raise on an undefined byte.
                proc = subprocess.run(  # noqa: S603 — list args, no shell
                    argv,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self._timeout_seconds,
                    env=self._env,
                    stdin=subprocess.DEVNULL,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"llama-cli timed out after {self._timeout_seconds}s on a prompt "
                    f"starting {prompt[:40]!r}; the GGUF run is stuck or far slower "
                    "than a tiny CPU model should be."
                ) from exc
            except OSError as exc:
                raise RuntimeError(f"failed to launch llama-cli: {exc}") from exc
            if proc.returncode != 0:
                tail = strip_control(proc.stderr[-_LLAMA_CLI_STDERR_TAIL_CHARS:])
                raise RuntimeError(
                    f"llama-cli exited {proc.returncode} for '{self._gguf_path}'"
                    + (f": {tail}" if tail else "")
                )
            text = _extract_completion(strip_control(proc.stdout), prompt)
            return GenerationOutput(text=text, token_ids=list(text.encode("utf-8")))
        finally:
            try:
                os.unlink(prompt_file.name)
            except OSError:
                pass

    def compute_nll(self, texts: list[str]) -> float:  # noqa: ARG002
        raise NotImplementedError(
            "llama-cli has no prompt-text NLL path; the GGUF verdict uses "
            "greedy-output agreement only (supports_nll is False)."
        )


def _refuse_gguf_overlong_prompts(
    *,
    prompts: list[str],
    exported_eval: ModelEvaluator,
    tokenizer: Optional[Any],
    max_prompt_tokens: Optional[int],
) -> None:
    """Refuse prompts the HF stages would truncate, for a GGUF run.

    The HF stages cut a prompt at the model context minus the new tokens;
    llama-cli takes the prompt whole, so an over-long prompt would count
    as a difference of the export instead of a difference of the inputs.
    Raises ValueError naming the prompt, its token count, and the limit.
    No-op unless the exported stage is a GGUF evaluator and the base stage
    supplied a tokenizer and a limit: without them there is nothing to
    check the prompt length against.
    """
    if not isinstance(exported_eval, LlamaCppGGUFBackendEvaluator):
        return
    if tokenizer is None or max_prompt_tokens is None:
        return
    for prompt in prompts:
        token_ids = tokenizer(prompt, truncation=False)["input_ids"]
        if len(token_ids) > max_prompt_tokens:
            raise ValueError(
                f"prompt of {len(token_ids)} tokens exceeds the "
                f"{max_prompt_tokens}-token prompt limit the HuggingFace "
                f"stages truncate to; refusing the GGUF run for prompt "
                f"starting {prompt[:40]!r}"
            )


def make_gguf_evaluator(
    gguf_path: str,
    *,
    llama_cli: Optional[str] = None,
    max_new_tokens: int = 128,
    timeout_seconds: int = _DEFAULT_LLAMA_CLI_TIMEOUT_SECONDS,
) -> LlamaCppGGUFBackendEvaluator:
    """Return a llama-cli evaluator for the GGUF file at *gguf_path*.

    Raises ``FileNotFoundError`` when no llama-cli binary can be resolved,
    or ``ValueError`` on an out-of-range ``max_new_tokens``.
    """
    if max_new_tokens < 1 or max_new_tokens > 4096:
        raise ValueError("max_new_tokens must be in [1, 4096]")
    return LlamaCppGGUFBackendEvaluator(
        gguf_path,
        llama_cli=llama_cli,
        timeout_seconds=timeout_seconds,
    )


def stub_generator(label: str) -> Callable[[str], str]:
    """Return a deterministic stub generator for tests and ``--allow-stub``.

    Each stub returns a distinct fixed string so tests can probe whether
    the stub is being used correctly.
    """
    def _stub(prompt: str) -> str:  # noqa: ARG001
        return f"[stub:{label}]"

    return _stub


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _verdict_color(verdict: str) -> str:
    return {
        "PASS": "[green]PASS[/]",
        "INACTIVE": "[dim]INACTIVE[/]",
        "DELTA_LOST": "[red]DELTA_LOST[/]",
        "LOW_AGREEMENT": "[red]LOW_AGREEMENT[/]",
        "NO_EVIDENCE": "[yellow]NO_EVIDENCE[/]",
    }.get(verdict, verdict)


def _first_divergence_cell(result: ExportCheckResult, row: ExportCheckPromptRow) -> str:
    """Text for the divergence column of one row.

    A GGUF run reports a character position: llama-cli prints text, not
    token IDs, so a token index would be a byte offset and would read 0
    even when the texts are equal. Any other run reports the token index,
    falling back to the character position when there is none.
    """
    if result.llama_cli is not None:
        return str(row.first_divergent_char) if row.first_divergent_char is not None else "-"
    if row.first_divergent_token is not None:
        return str(row.first_divergent_token)
    if row.first_divergent_char is not None:
        return str(row.first_divergent_char)
    return "-"


def render_table(result: ExportCheckResult) -> "Table":
    """Render an :class:`ExportCheckResult` as a Rich table."""
    from rich.table import Table

    title = "Export behavior check"
    if result.stub:
        title += " [yellow](stub — not a live measurement)[/]"
    table = Table(title=title)
    table.add_column("Prompt", style="cyan", max_width=40, no_wrap=True)
    table.add_column("Active?", justify="center")
    table.add_column("Agree ref", justify="right")
    table.add_column("Exact", justify="center")
    table.add_column("Agree base", justify="right")
    table.add_column(
        "1st div char" if result.llama_cli is not None else "1st div tok",
        justify="right",
    )
    table.add_column("Verdict")
    for row in result.rows:
        prompt = row.prompt[:38] + ".." if len(row.prompt) > 40 else row.prompt
        table.add_row(
            for_terminal(prompt),
            "yes" if row.adapter_active else "no",
            f"{row.agree_export_ref:.2f}",
            "yes" if row.exact_match_export_ref else "no",
            f"{row.agree_export_base:.2f}",
            _first_divergence_cell(result, row),
            _verdict_color(row.verdict),
        )
    return table


def render_markdown(result: ExportCheckResult) -> str:
    lines = []
    if result.stub:
        lines.append("> **Warning**: Stub generators — not a live model measurement.\n")
    div_header = "1st div char" if result.llama_cli is not None else "1st div tok"
    lines.extend([
        "| Prompt (truncated) | Active | Agree ref | Exact | Agree base | "
        f"{div_header} | Verdict |",
        "|--------------------|--------|-----------|-------|------------|-------------|---------|",
    ])
    for row in result.rows:
        prompt_trunc = (row.prompt[:38] + "..") if len(row.prompt) > 40 else row.prompt
        prompt_trunc = for_terminal(prompt_trunc, single_line=True).replace("|", r"\|")
        lines.append(
            f"| {prompt_trunc} | {'yes' if row.adapter_active else 'no'} "
            f"| {row.agree_export_ref:.2f} "
            f"| {'yes' if row.exact_match_export_ref else 'no'} "
            f"| {row.agree_export_base:.2f} "
            f"| {_first_divergence_cell(result, row)} "
            f"| {row.verdict} |"
        )
    lines.append(f"\n**Adapter-active prompts:** {result.active_prompt_count}")
    lines.append(f"**Overall agreement:** {result.overall_agreement:.2f}")
    lines.append(f"**Exact-match rate:** {result.exact_match_rate:.2f}")
    if result.base_nll is not None:
        lines.append(f"**Base NLL:** {result.base_nll:.4f}")
    if result.ref_nll is not None:
        lines.append(f"**Reference NLL:** {result.ref_nll:.4f}")
    if result.exported_nll is not None:
        lines.append(f"**Exported NLL:** {result.exported_nll:.4f}")
    if result.llama_cli is not None:
        lines.append(f"**llama-cli:** {for_terminal(result.llama_cli)}")
    lines.append(f"**Delta lost:** {'yes' if result.delta_lost else 'no'}")
    lines.append(f"**Result:** {'PASS' if result.passed else 'FAIL'} ({result.verdict})")
    return "\n".join(lines)


FORMAT_RENDERERS: dict[str, Callable[[ExportCheckResult], Union["Table", str]]] = {
    "table": render_table,
    "json": lambda r: r.to_json(),
    "markdown": render_markdown,
}


def ensure_format(fmt: str) -> None:
    """Raise ``ValueError`` for unknown format strings."""
    if fmt not in FORMAT_RENDERERS:
        raise ValueError(
            f"unknown format '{fmt}'. Use table | json | markdown"
        )


def render(
    result: ExportCheckResult,
    *,
    fmt: Literal["table", "json", "markdown"],
) -> Union["Table", str]:
    renderer = FORMAT_RENDERERS.get(fmt)
    if renderer is None:
        raise ValueError(f"unknown format '{fmt}'. Use table | json | markdown")
    return renderer(result)
