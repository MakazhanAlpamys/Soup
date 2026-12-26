"""v0.71.7 — shared live model-loading helpers for the eval-runner family.

Every heavy import (``torch`` / ``transformers`` / ``peft``) is performed
*inside* a function so importing this module stays cheap (project lazy-import
policy — keeps ``soup --help`` fast).

Consumers:

* ``utils/advise.py`` — ``synth_probe_baselines`` / ``synth_probe_lora_delta``
  (#161) + ``measure_base_model_proximity`` (#162).
* ``utils/tunability.py`` — ``live_lora_probe`` (#208).
* ``utils/behavior_battery.py`` — base + adapter generation (#212).
* ``utils/diagnose/live.py`` — generator / multi-generator closures (#165).

The shared primitives are ``make_generator`` / ``make_multi_generator``
(text generation) and ``lora_probe`` / ``compute_eval_loss`` /
``measure_logit_agreement`` (loss + agreement measurement). All accept a
``device=None`` that resolves to CUDA when available else CPU.

Tests mock at this boundary (monkeypatch ``make_generator`` etc.) so the
orchestration logic in every consumer is exercised without a GPU; the real
model load is covered by the release-step-6 smoke on SmolLM2-135M.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Dict, List, Optional, Tuple

# Public closure types (mirror the diagnose protocols).
GeneratorFn = Callable[[str], str]
MultiGen = Callable[[str, int], "list[str]"]


class GeneratedText(str):
    """An answer a live generator returned, which also says whether it hit the new-token cap.

    It is a ``str`` in every other respect (equality, hashing, formatting, JSON), so every caller
    that takes the generator's text keeps working. ``truncated`` is ``True`` when decoding used up
    ``max_new_tokens`` and did not end on a stop token, ``False`` when it stopped on its own, and
    ``None`` when the generator could not tell: it is never ``False`` for "not measured". It comes
    from the token ids the model returned, never from the length of the text. A string operation
    (``text + "x"``, a slice) gives a plain ``str`` without the flag: read it from the generator's
    own return value, with :func:`truncation_of`.
    """

    truncated: Optional[bool]

    def __new__(cls, text: str, *, truncated: Optional[bool]) -> "GeneratedText":
        instance = super().__new__(cls, text)
        instance.truncated = None if truncated is None else bool(truncated)
        return instance

    def __getnewargs_ex__(self) -> Tuple[Tuple[str], Dict[str, Optional[bool]]]:
        # copy / pickle rebuild through ``__new__``, which needs the keyword
        return (str(self),), {"truncated": self.truncated}


def truncation_of(answer: object) -> Optional[bool]:
    """Whether ``answer`` hit the new-token cap: True / False, or None when it was not measured.

    A plain ``str`` (a generator that returns no token counts, or an answer a string operation
    rebuilt) is ``None``, never ``False``.
    """
    return answer.truncated if isinstance(answer, GeneratedText) else None


def _stop_token_ids(model: Any, tokenizer: Any, pad_id: Optional[int]) -> frozenset:
    """The ids that end a generation.

    The model's ``eos_token_id`` (an int or a list), the tokenizer's, and the padding id (a batch
    fills a finished row with it).
    """
    found = {pad_id, getattr(tokenizer, "eos_token_id", None)}
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    found.update(configured if isinstance(configured, (list, tuple)) else [configured])
    return frozenset(
        item for item in found if isinstance(item, int) and not isinstance(item, bool)
    )


def _hit_new_token_cap(new_ids: Any, max_new_tokens: int, stop_ids: frozenset) -> Optional[bool]:
    """Whether ``new_ids`` (the tokens a generation added) used the whole budget without stopping.

    Fewer than ``max_new_tokens`` ids means it stopped on its own, and a last id that is a stop
    token means it finished exactly at the cap: both ``False``. Anything else was cut off
    (``True``), unless no stop token is known at all, where a last id at the cap cannot be told
    from a finished answer. ``None`` also covers ids that cannot be counted.
    """
    try:
        count = len(new_ids)
        last = int(new_ids[count - 1]) if count else None
    except (TypeError, ValueError, IndexError):
        return None
    if last is None or count < max_new_tokens or last in stop_ids:
        return False
    return True if stop_ids else None


# Bounds — keep the live paths from running away on a 4 GB box.
MAX_PROMPT_TOKENS = 1024
_MAX_PROMPT_TOKENS = MAX_PROMPT_TOKENS  # compatibility for existing private consumers
_MAX_TRAIN_ROWS = 512
_MIN_TRAIN_ROWS = 1
_DEFAULT_LORA_R = 8
_DEFAULT_LR = 2e-4
_MAX_AGREEMENT_PAIRS = 128
# v0.71.8 — activation-capture bounds (residual-stream probe surface).
_MAX_CAPTURE_PROMPTS = 256
_MAX_CAPTURE_TOKENS = 8192
_LAYER_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_]+$")


def token_f1(predicted: str, target: str) -> float:
    """Token-overlap F1 (canonical SQuAD multiset overlap) of two strings.

    Shared by the advise baseline probe (#161) and the diagnose forgetting
    probe (#165). Returns ``0.0`` when either side has no alphanumeric tokens.
    """
    from soup_cli.utils._eval_text import tokenize

    def _words(text: str) -> List[str]:
        # Joiners split, as the old [A-Za-z0-9]+ did: "GPT-4" == "GPT 4".
        return [
            part
            for token in tokenize(text, filter_stopwords=False)
            for part in token.replace("_", "-").split("-")
            if part
        ]

    pred = _words(predicted)
    gold = _words(target)
    if not pred or not gold:
        return 0.0
    counts: Dict[str, int] = {}
    for tok in pred:
        counts[tok] = counts.get(tok, 0) + 1
    overlap = 0
    for tok in gold:
        if counts.get(tok, 0) > 0:
            counts[tok] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def _check_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int")
    return value


def resolve_device(device: Optional[str] = None) -> str:
    """Return concrete device (``"cuda"`` if available, else ``"cpu"``) for ``None``/``"auto"``.

    Explicit device strings (e.g. ``"cpu"``, ``"cuda:0"``) are returned verbatim.
    Raises ``ValueError`` if ``device`` is not a non-empty string or None.
    Falls back to ``"cpu"`` if torch is unavailable.
    """
    if device is not None:
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string or None")
        if device.strip().lower() != "auto":
            return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 — torch missing → cpu
        return "cpu"


def _build_quantization_config(quantization: Optional[str], *, device: Optional[str] = None):
    """``BitsAndBytesConfig`` for the two quant-menu formats live_eval needs,
    or ``None`` to load the base at full precision (unchanged behavior).

    Only ``"4bit"``/``"8bit"``/``None`` are supported here: the other
    quant_menu formats (gptq/awq/hqq/aqlm/...) key off a full
    ``TrainingConfig``, which live_eval callers don't have.
    """
    if quantization is None or quantization == "none":
        return None
    from transformers import BitsAndBytesConfig

    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    if quantization == "4bit":
        from soup_cli.utils.gpu import bf16_fp16_flags, get_compute_dtype

        if device is None:
            compute_dtype = get_compute_dtype()
        else:
            import torch

            bf16, fp16 = bf16_fp16_flags(device)
            compute_dtype = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    raise ValueError(
        f"live_eval quantization={quantization!r} not supported; use '4bit', '8bit', or None"
    )


def validate_chat_template_kwargs(value: Optional[dict]) -> dict:
    """Snapshot template variables without overriding live-eval encoding controls."""
    if value is None:
        return {}
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("chat_template_kwargs must be a dict with string keys or None")
    reserved = {
        "conversation", "tokenize", "add_generation_prompt", "continue_final_message",
        "return_tensors", "return_dict", "padding", "truncation", "max_length",
        "chat_template", "return_assistant_tokens_mask",
    }
    overlap = reserved.intersection(value)
    if overlap:
        raise ValueError("chat_template_kwargs cannot override " + ", ".join(sorted(overlap)))
    from copy import deepcopy

    return deepcopy(value)


def _render_prompt_template(
    tokenizer: object, prompt: str, *, chat_template_kwargs: Optional[dict] = None,
    system_prompt: Optional[str] = None,
) -> Tuple[str, bool]:
    """Render a single user turn; also report whether the chat template produced it.

    Falls back to the raw prompt when the tokenizer has no chat template or the
    template fails to render. With ``system_prompt`` set (non-empty) AND a tokenizer chat
    template, the system message is prepended so the model sees the same context it was
    trained with — ``soup ship --system-prompt`` (#3730) threads it through.
    """
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template:
        messages: List[Dict[str, str]]
        if system_prompt:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
        else:
            messages = [{"role": "user", "content": prompt}]
        try:
            text = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **(chat_template_kwargs or {}),
            )
        except Exception as exc:  # noqa: BLE001 — default malformed template → raw prompt
            if chat_template_kwargs:
                raise ValueError(
                    f"cannot render chat template with chat_template_kwargs: {exc}"
                ) from exc
            return prompt, False
        return text, True
    if chat_template_kwargs:
        raise ValueError("chat_template_kwargs requires a tokenizer with a chat template")
    return prompt, False


def _apply_prompt_template(tokenizer: object, prompt: str) -> str:
    """Render a single user turn through the tokenizer's chat template.

    Falls back to the raw prompt when the tokenizer has no chat template.
    """
    return _render_prompt_template(tokenizer, prompt)[0]


def encode_prompt(
    tokenizer: object, prompt: str, *, chat_template_kwargs: Optional[dict] = None,
    return_tensors: Optional[str] = "pt",
    system_prompt: Optional[str] = None,
) -> Any:
    """Render/encode one user prompt exactly as the live generators do.

    The returned tokenizer encoding is truncated at ``MAX_PROMPT_TOKENS``.
    Template-rendered special tokens are not added again. Without options,
    missing/broken templates retain the raw-prompt fallback. Use
    ``return_tensors=None`` and ``tokenizer.pad`` to assemble a batch.
    ``system_prompt`` (#3730) prepends a ``system`` turn when the tokenizer has a chat
    template, mirroring how a model trained with ``data.system`` rows is rendered.
    """
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    options = validate_chat_template_kwargs(chat_template_kwargs)
    from soup_cli.utils.vllm import encode_rendered_prompt

    text, templated = _render_prompt_template(
        tokenizer, prompt, chat_template_kwargs=options, system_prompt=system_prompt,
    )
    return encode_rendered_prompt(
        tokenizer, text, templated=templated, return_tensors=return_tensors,
        truncation=True, max_length=MAX_PROMPT_TOKENS,
    )


def load_model_and_tokenizer(
    model_id: str,
    *,
    adapter: Optional[str] = None,
    device: Optional[str] = None,
    trust_remote_code: bool = False,
    dtype: Optional[str] = None,
    quantization: Optional[str] = None,
    quantization_config: Any = None,
):
    """Load an ``AutoModelForCausalLM`` + tokenizer, optionally with a LoRA adapter.

    Returns ``(model, tokenizer, device)``. ``model`` is ``.eval()``-ed and
    moved to the resolved device. Heavy imports are local. ``dtype`` (e.g.
    ``"auto"``) is forwarded as ``dtype`` so a caller can preserve the
    checkpoint's native precision instead of upcasting to fp32 (``soup shrink``
    needs this so the shipped smaller model is not silently re-widened).
    ``quantization`` (``"4bit"`` / ``"8bit"`` / ``None``) judges the base the
    way it was trained instead of always upcasting to full precision; see
    :func:`_build_quantization_config`.
    ``quantization_config`` can reuse a preflighted BitsAndBytesConfig; its
    load family must match ``quantization``.
    """
    from pathlib import Path

    from soup_cli.utils.mlx_embedding import refuse_embedding_artifact
    from soup_cli.utils.mlx_reward import refuse_reward_artifact

    refuse_embedding_artifact(model_id)
    refuse_embedding_artifact(adapter)
    for reward_path in (model_id, adapter):
        if isinstance(reward_path, (str, Path)):
            refuse_reward_artifact(reward_path)

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if adapter is not None and (not isinstance(adapter, str) or not adapter.strip()):
        raise ValueError("adapter must be a non-empty string or None")
    from soup_cli.utils.run_provenance import (
        base_revision_kwargs,
        recorded_adapter_base,
        recorded_base_kwargs,
    )

    tokenizer_id = model_id
    if adapter is None:
        saved_base = recorded_adapter_base(model_id)
        if saved_base is not None:
            adapter, model_id = model_id, saved_base
    refuse_reward_artifact(model_id)
    import torch  # noqa: F401 — ensures torch present
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if quantization_config is not None:
        from transformers import BitsAndBytesConfig

        if not isinstance(quantization_config, BitsAndBytesConfig) or (
            quantization_config.load_in_4bit != (quantization == "4bit")
            or quantization_config.load_in_8bit != (quantization == "8bit")
            or quantization not in ("4bit", "8bit")
        ):
            raise ValueError("quantization_config must match the requested quantization")

    dev = resolve_device(device)
    revision_kwargs = base_revision_kwargs(model_id) or recorded_base_kwargs(adapter, model_id)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_id, trust_remote_code=trust_remote_code,
        **(revision_kwargs if tokenizer_id == model_id else {}),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {"trust_remote_code": trust_remote_code, **revision_kwargs}
    if dtype is not None:
        model_kwargs["dtype"] = dtype
    quant_config = quantization_config or _build_quantization_config(quantization)
    if quant_config is not None:
        # A quantized load is pinned to a device at from_pretrained time
        # (BNB rejects a later .to() on an already-dispatched model), so
        # device_map takes the place of the .to(dev) call below. A bare
        # "cuda" has no index and later trips accelerate's device_map
        # resolution (see _device_map_value's own docstring).
        from soup_cli.utils.layer_stream_runtime import _device_map_value

        model_kwargs["quantization_config"] = quant_config
        model_kwargs["device_map"] = _device_map_value(dev)
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if adapter is not None:
        from peft import PeftModel

        from soup_cli.utils.adapter_vocab import prepare_adapter_vocab

        tokenizer = prepare_adapter_vocab(
            model, adapter, model_id,
            tokenizer=tokenizer if tokenizer_id != model_id else None,
            base_tokenizer=tokenizer if tokenizer_id == model_id else None,
            trust_remote_code=trust_remote_code, revision_kwargs=revision_kwargs,
            quantization=quantization,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = PeftModel.from_pretrained(model, adapter)
    if quant_config is None:
        model = model.to(dev)
    model.eval()
    return model, tokenizer, dev


def make_generator(
    model_id: str,
    *,
    adapter: Optional[str] = None,
    device: Optional[str] = None,
    max_new_tokens: int = 64,
    trust_remote_code: bool = False,
    dtype: Optional[str] = None,
    quantization: Optional[str] = None,
    loaded: Optional[tuple] = None,
    chat_template_kwargs: Optional[dict] = None,
    batch_size: int = 8,
    quantization_config: Any = None,
    system_prompt: Optional[str] = None,
) -> GeneratorFn:
    """Build a deterministic ``GeneratorFn`` closure (greedy decode).

    ``loaded`` lets a caller share an already-loaded ``(model, tokenizer,
    device)`` triple across several closures (base + multi off one load).
    ``dtype``/``quantization`` are ignored when ``loaded`` is given, same as
    ``device``. The closure also exposes ``batch(prompts) -> list[str]`` using
    greedy decoding, left padding and at most ``batch_size`` prompts per call.
    ``system_prompt`` (#3730) is the system turn the trained model saw; it is
    snapshot at construction (mutating the caller-side value after the fact
    cannot change what the closure sends) and applied to every ``_gen`` call.
    """
    _check_positive_int(max_new_tokens, "max_new_tokens")
    _check_positive_int(batch_size, "batch_size")
    options = validate_chat_template_kwargs(chat_template_kwargs)
    if isinstance(system_prompt, bool) or not isinstance(system_prompt, (str, type(None))) or (
        system_prompt is not None and not system_prompt.strip()
    ):
        raise ValueError("system_prompt must be a non-empty string or None")
    system_prompt_snapshot = system_prompt
    if loaded is not None and (not isinstance(loaded, tuple) or len(loaded) != 3):
        raise ValueError("loaded must be a (model, tokenizer, device) tuple")
    import torch

    model, tokenizer, dev = loaded or load_model_and_tokenizer(
        model_id,
        adapter=adapter,
        device=device,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        quantization=quantization,
        **({"quantization_config": quantization_config} if quantization_config is not None else {}),
    )
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    stop_ids = _stop_token_ids(model, tokenizer, pad_id)

    def _gen(prompt: str) -> GeneratedText:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        inputs = encode_prompt(
            tokenizer, prompt, chat_template_kwargs=options,
            system_prompt=system_prompt_snapshot,
        ).to(dev)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
        gen_ids = out[0][prompt_len:]
        return GeneratedText(
            tokenizer.decode(gen_ids, skip_special_tokens=True),
            truncated=_hit_new_token_cap(gen_ids, max_new_tokens, stop_ids),
        )

    def _batch(prompts: list[str]) -> list[GeneratedText]:
        if not isinstance(prompts, list) or any(not isinstance(p, str) for p in prompts):
            raise TypeError("prompts must be a list of strings")
        outputs = []
        for start in range(0, len(prompts), batch_size):
            encodings = [
                encode_prompt(
                    tokenizer, prompt, chat_template_kwargs=options,
                    system_prompt=system_prompt_snapshot,
                )
                for prompt in prompts[start:start + batch_size]
            ]
            width = max(row["input_ids"].shape[1] for row in encodings)
            if pad_id is None:
                raise ValueError("batch generation requires a pad or EOS token")
            # Pad tensors on the left without mutating the shared tokenizer.
            # Each prompt uses exactly the scalar rendering/truncation contract.
            inputs = {
                key: torch.cat([
                    torch.nn.functional.pad(
                        row[key], (width - row[key].shape[1], 0),
                        value=pad_id if key == "input_ids" else 0,
                    )
                    for row in encodings
                ]).to(dev)
                for key in encodings[0]
            }
            with torch.no_grad():
                generated = model.generate(
                    **inputs, max_new_tokens=max_new_tokens,
                    do_sample=False, num_return_sequences=1, pad_token_id=pad_id,
                )
            outputs.extend(
                GeneratedText(
                    tokenizer.decode(row[width:], skip_special_tokens=True),
                    truncated=_hit_new_token_cap(row[width:], max_new_tokens, stop_ids),
                )
                for row in generated
            )
        return outputs

    _gen.batch = _batch
    _gen.batch_size = batch_size
    # The loaded ``(model, tokenizer, device)``: a caller that needs the same model with another
    # token budget passes this back as ``loaded=`` instead of loading the weights a second time.
    _gen.loaded = (model, tokenizer, dev)
    return _gen


def make_multi_generator(
    model_id: str,
    *,
    adapter: Optional[str] = None,
    device: Optional[str] = None,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    trust_remote_code: bool = False,
    quantization: Optional[str] = None,
    loaded: Optional[tuple] = None,
    chat_template_kwargs: Optional[dict] = None,
    system_prompt: Optional[str] = None,
) -> MultiGen:
    """Build a sampling ``MultiGen`` closure: ``multi(prompt, k) -> [str, ...]``.

    ``quantization`` is ignored when ``loaded`` is given, same as ``device``.
    ``system_prompt`` (#3730) is the system turn the trained model saw; it is
    snapshotted at construction (mutating the caller-side value after the fact
    cannot change what the closure sends).
    """
    _check_positive_int(max_new_tokens, "max_new_tokens")
    options = validate_chat_template_kwargs(chat_template_kwargs)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not (temperature > 0)
    ):
        raise ValueError("temperature must be a positive number")
    if isinstance(system_prompt, bool) or not isinstance(system_prompt, (str, type(None))) or (
        system_prompt is not None and not system_prompt.strip()
    ):
        raise ValueError("system_prompt must be a non-empty string or None")
    system_prompt_snapshot = system_prompt
    if loaded is not None and (not isinstance(loaded, tuple) or len(loaded) != 3):
        raise ValueError("loaded must be a (model, tokenizer, device) tuple")
    import torch

    model, tokenizer, dev = loaded or load_model_and_tokenizer(
        model_id,
        adapter=adapter,
        device=device,
        trust_remote_code=trust_remote_code,
        quantization=quantization,
    )
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    def _multi(prompt: str, k: int) -> List[str]:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive int")
        inputs = encode_prompt(
            tokenizer, prompt, chat_template_kwargs=options,
            system_prompt=system_prompt_snapshot,
        ).to(dev)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                num_return_sequences=k,
                pad_token_id=pad_id,
            )
        return [tokenizer.decode(seq[prompt_len:], skip_special_tokens=True) for seq in out]

    return _multi


def _build_pairs(
    rows: Sequence[Mapping[str, object]],
    *,
    input_extractor: Callable[[Mapping[str, object]], str],
    output_extractor: Callable[[Mapping[str, object]], str],
) -> List[Tuple[str, str]]:
    """Build (prompt, target) text pairs, skipping rows missing either side."""
    pairs: List[Tuple[str, str]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        prompt = input_extractor(row)
        target = output_extractor(row)
        if prompt and target:
            pairs.append((prompt, target))
    return pairs


def _tokenize_pair(tokenizer: object, prompt: str, target: str, *, max_length: int):
    """Tokenise prompt+target, masking the prompt span in ``labels`` with -100."""
    import torch

    rendered = _apply_prompt_template(tokenizer, prompt)
    prompt_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is not None:
        target_ids = target_ids + [eos]
    input_ids = (prompt_ids + target_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + target_ids)[:max_length]
    return (
        torch.tensor([input_ids], dtype=torch.long),
        torch.tensor([labels], dtype=torch.long),
    )


def compute_pair_losses(
    model: object,
    tokenizer: object,
    pairs: Sequence[Tuple[str, str]],
    *,
    device: str,
    max_length: int = 256,
) -> List[float]:
    """Per-pair masked cross-entropy, INDEX-ALIGNED with ``pairs``.

    Unusable pairs (empty target span) and NaN losses yield ``nan`` in
    place rather than being dropped. Callers that need per-item scores —
    e.g. the v0.71.36 canary exposure probe, which ranks one canary's loss
    against a control distribution — depend on that alignment;
    :func:`compute_eval_loss` compacts the list and so cannot be used for
    it.
    """
    _check_positive_int(max_length, "max_length")
    import torch

    out: List[float] = []
    model.eval()
    with torch.no_grad():
        for prompt, target in pairs:
            input_ids, labels = _tokenize_pair(
                tokenizer, prompt, target, max_length=max_length
            )
            if (labels != -100).sum().item() == 0:
                out.append(float("nan"))
                continue
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            result = model(input_ids=input_ids, labels=labels)
            loss = float(result.loss.item())
            out.append(loss if loss == loss else float("nan"))  # nan-safe
    return out


def compute_eval_loss(
    model: object,
    tokenizer: object,
    pairs: Sequence[Tuple[str, str]],
    *,
    device: str,
    max_length: int = 256,
) -> float:
    """Mean masked cross-entropy of ``model`` over (prompt, target) pairs.

    Returns ``float('nan')`` when no usable pair has a non-empty target span.
    Thin mean over :func:`compute_pair_losses` — behaviour is unchanged.
    """
    losses = [
        value
        for value in compute_pair_losses(
            model, tokenizer, pairs, device=device, max_length=max_length
        )
        if not math.isnan(value)
    ]
    if not losses:
        return float("nan")
    return sum(losses) / len(losses)


def lora_probe(
    base: str,
    rows: Sequence[Mapping[str, object]],
    *,
    input_extractor: Callable[[Mapping[str, object]], str],
    output_extractor: Callable[[Mapping[str, object]], str],
    n_steps: int = 100,
    holdout_size: int = 64,
    device: Optional[str] = None,
    lr: float = _DEFAULT_LR,
    max_length: int = 256,
    trust_remote_code: bool = False,
    quantization: Optional[str] = None,
) -> Tuple[float, float, float]:
    """Measure held-out loss before/after a short LoRA train. Returns
    ``(base_loss, probe_loss, wall_clock_seconds)``.

    The held-out slice is the last ``holdout_size`` pairs; the train slice is
    the remainder (capped at ``_MAX_TRAIN_ROWS``). LoRA-trains for ``n_steps``
    optimiser steps with batch size 1, then re-measures the SAME held-out
    slice with the adapter attached.
    """
    _check_positive_int(n_steps, "n_steps")
    _check_positive_int(holdout_size, "holdout_size")
    _check_positive_int(max_length, "max_length")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not (lr > 0):
        raise ValueError("lr must be a positive number")
    import torch
    from peft import LoraConfig, get_peft_model

    started = time.monotonic()
    model, tokenizer, dev = load_model_and_tokenizer(
        base, device=device, trust_remote_code=trust_remote_code, quantization=quantization
    )
    pairs = _build_pairs(
        rows, input_extractor=input_extractor, output_extractor=output_extractor
    )
    if len(pairs) < _MIN_TRAIN_ROWS + 1:
        raise ValueError("dataset has too few usable (prompt, target) pairs for a probe")

    holdout = pairs[-holdout_size:]
    train = pairs[:-holdout_size][:_MAX_TRAIN_ROWS]
    if not train:
        # Not enough rows to both train and hold out — train on the holdout.
        train = pairs[:_MAX_TRAIN_ROWS]

    base_loss = compute_eval_loss(
        model, tokenizer, holdout, device=dev, max_length=max_length
    )

    lora_cfg = LoraConfig(
        r=_DEFAULT_LORA_R,
        lora_alpha=_DEFAULT_LORA_R * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()
    optimizer = torch.optim.AdamW(
        (p for p in peft_model.parameters() if p.requires_grad), lr=lr
    )

    step = 0
    while step < n_steps:
        progressed = False
        for prompt, target in train:
            if step >= n_steps:
                break
            input_ids, labels = _tokenize_pair(
                tokenizer, prompt, target, max_length=max_length
            )
            if (labels != -100).sum().item() == 0:
                continue
            input_ids = input_ids.to(dev)
            labels = labels.to(dev)
            optimizer.zero_grad(set_to_none=True)
            out = peft_model(input_ids=input_ids, labels=labels)
            out.loss.backward()
            optimizer.step()
            step += 1
            progressed = True
        if not progressed:
            # Every train row had an empty target span — avoid an infinite loop.
            break

    probe_loss = compute_eval_loss(
        peft_model, tokenizer, holdout, device=dev, max_length=max_length
    )
    wall = time.monotonic() - started
    return base_loss, probe_loss, wall


def measure_logit_agreement(
    base: str,
    rows: Sequence[Mapping[str, object]],
    *,
    input_extractor: Callable[[Mapping[str, object]], str],
    output_extractor: Callable[[Mapping[str, object]], str],
    device: Optional[str] = None,
    max_pairs: int = _MAX_AGREEMENT_PAIRS,
    max_length: int = 256,
    trust_remote_code: bool = False,
    quantization: Optional[str] = None,
) -> float:
    """Fraction of held-out target tokens the base model already predicts top-1.

    This is the #162 ``base_model_proximity`` signal: how close the base
    model's next-token distribution already is to the dataset's targets,
    normalised to ``[0, 1]`` (1.0 = the model already produces the targets).
    Returns ``float('nan')`` when no target token can be scored.
    """
    _check_positive_int(max_pairs, "max_pairs")
    _check_positive_int(max_length, "max_length")
    import torch

    model, tokenizer, dev = load_model_and_tokenizer(
        base, device=device, trust_remote_code=trust_remote_code, quantization=quantization
    )
    pairs = _build_pairs(
        rows, input_extractor=input_extractor, output_extractor=output_extractor
    )[:max_pairs]
    matched = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for prompt, target in pairs:
            input_ids, labels = _tokenize_pair(
                tokenizer, prompt, target, max_length=max_length
            )
            target_positions = (labels[0] != -100).nonzero(as_tuple=True)[0]
            if target_positions.numel() == 0:
                continue
            input_ids = input_ids.to(dev)
            logits = model(input_ids=input_ids).logits[0]
            preds = logits.argmax(dim=-1)
            for pos in target_positions.tolist():
                if pos == 0:
                    continue
                pred_tok = int(preds[pos - 1].item())
                true_tok = int(labels[0][pos].item())
                total += 1
                if pred_tok == true_tok:
                    matched += 1
    if total == 0:
        return float("nan")
    return matched / total


# ---------------------------------------------------------------------------
# v0.71.8 — residual-stream activation capture (shared by #215 / #217 / #219)
# ---------------------------------------------------------------------------


def resolve_layer_module(model: object, layer_path: str) -> object:
    """Resolve a dotted ``layer_path`` (e.g. ``model.layers.5``) to a submodule.

    Each segment is either an attribute name (``getattr``) or an integer index
    into a ``ModuleList`` (``module[int(seg)]``). Rejects empty / ``..`` /
    non-``[A-Za-z0-9_]`` segments before walking so a crafted path cannot reach
    a dunder. Raises ``ValueError`` when the path does not resolve.
    """
    if not isinstance(layer_path, str) or not layer_path.strip():
        raise ValueError("layer_path must be a non-empty string")
    segments = layer_path.split(".")
    # Validate every segment ONCE up front (security check) before any walk so
    # the PEFT fallback below cannot bypass the dunder / regex guards.
    for seg in segments:
        if not seg or not _LAYER_SEGMENT_RE.match(seg):
            raise ValueError(
                f"invalid layer path segment {seg!r} in {layer_path!r}"
            )
        # Reject dunder attributes (``__class__`` etc.) — they pass the
        # ``[A-Za-z0-9_]`` regex but must never be reachable via getattr.
        if seg.startswith("__") and seg.endswith("__"):
            raise ValueError(
                f"invalid layer path segment {seg!r} (dunder) in {layer_path!r}"
            )

    def _walk(root: object) -> object:
        current = root
        for seg in segments:
            if seg.isdigit():
                current = current[int(seg)]  # type: ignore[index]
            else:
                current = getattr(current, seg)
        return current

    try:
        return _walk(model)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        # PEFT wraps the base model (``PeftModel.base_model.model.<arch>...``),
        # so a natural path like ``model.layers.5`` won't resolve against the
        # wrapper. Retry against the unwrapped base so the user supplies the
        # same path whether or not a LoRA adapter is loaded (the hook still
        # sees the LoRA delta — it is applied inside the layer's submodules).
        get_base = getattr(model, "get_base_model", None)
        if callable(get_base):
            try:
                return _walk(get_base())
            except (AttributeError, IndexError, KeyError, TypeError):
                pass
        raise ValueError(
            f"could not resolve layer path {layer_path!r}: {type(exc).__name__}"
        ) from exc


def extract_layer_activations(
    model: object,
    tokenizer: object,
    prompts: Sequence[str],
    *,
    layer: str,
    device: str,
    pool: str = "mean",
    max_tokens: int = _MAX_CAPTURE_TOKENS,
):
    """Capture residual-stream activations at ``layer`` for ``prompts``.

    Registers a forward hook on the resolved layer module, runs each prompt
    through the model under ``torch.no_grad()``, and returns a 2D float32
    numpy array.

    ``pool='mean'`` returns one mean-pooled vector per prompt (``[N, D]`` — used
    for contrast-probe computation, one example per prompt). ``pool='none'``
    returns per-token rows (``[total_tokens, D]`` capped at ``max_tokens`` — used
    for SAE feature diff). The hook is always removed in a ``finally``.
    """
    if pool not in ("mean", "none"):
        raise ValueError("pool must be 'mean' or 'none'")
    _check_positive_int(max_tokens, "max_tokens")
    if not isinstance(prompts, Sequence) or isinstance(prompts, (str, bytes)):
        raise TypeError("prompts must be a sequence of strings")
    prompt_list = [p for p in prompts if isinstance(p, str) and p.strip()]
    if not prompt_list:
        raise ValueError("prompts must contain at least one non-empty string")
    if len(prompt_list) > _MAX_CAPTURE_PROMPTS:
        prompt_list = prompt_list[:_MAX_CAPTURE_PROMPTS]
    import numpy as np
    import torch

    module = resolve_layer_module(model, layer)
    captured: List[object] = []

    def _hook(_mod, _inp, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        captured.append(hidden.detach())

    handle = module.register_forward_hook(_hook)
    rows: List[object] = []
    total_tokens = 0
    try:
        model.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            for prompt in prompt_list:
                text = _apply_prompt_template(tokenizer, prompt)
                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=_MAX_PROMPT_TOKENS,
                ).to(device)
                captured.clear()
                model(**inputs)
                if not captured:
                    continue
                # Single forward per prompt under no_grad → the layer fires once;
                # ``captured[-1]`` is that activation. Validated for plain decoder
                # -layer paths (model.layers.N); an exotic module re-invoked within
                # one forward would only contribute its last call.
                hidden = captured[-1]
                # hidden: [batch, seq, D]; batch is 1 here.
                seq = hidden[0].to(torch.float32).cpu().numpy()
                if pool == "mean":
                    rows.append(seq.mean(axis=0))
                    total_tokens += 1
                else:
                    remaining = max_tokens - total_tokens
                    if remaining <= 0:
                        break
                    take = seq[:remaining]
                    rows.append(take)
                    total_tokens += int(take.shape[0])
    finally:
        handle.remove()

    if not rows:
        raise ValueError("no activations captured (empty model output?)")
    if pool == "mean":
        return np.stack(rows).astype(np.float32)
    return np.concatenate(rows, axis=0).astype(np.float32)
