"""v0.53.0 Part D — Train-time advanced precision (schema + live wiring).

Three TrainingConfig surfaces ship here:

* ``fp8_attention: bool`` — extend the v0.28.0 FP8 menu to apply FP8 to
  attention (axolotl-parity flag). Requires ``quantization_aware='fp8'``.
* ``nvfp4: bool`` — NVFP4 training, SM 10.0 / 10.3 only (unsloth + axolotl). Gated
  to non-mlx text-modality training.
* ``unsloth_bnb_4bit: bool`` — promote Unsloth Dynamic 4-bit to a native
  TrainingConfig flag (previously inferable only from ``backend='unsloth'``
  + ``quantization='4bit'``). When True, requires ``backend='unsloth'`` and
  ``quantization='4bit'``.

v0.71.21 #141 lifts the two ``apply_*`` stubs to live, BETA hw-gated code:

* :func:`apply_fp8_attention` converts the attention-projection linears to
  torchao ``Float8Linear`` training modules (the shared FP8 gate, SM >= 8.9; #835).
* :func:`apply_nvfp4` routes the model through torchao's
  ``NVFP4TrainingConfig`` (gate: SM 10.0 / 10.3, the datacenter Blackwell parts
  B200/GB200 and B300/GB300; the SM 12.x cards are Blackwell too, but cannot
  compile the recipe's backward pass, see ``_NVFP4_TRAINING_CAPABILITIES``).

Both raise friendly ``RuntimeError`` on missing hardware / torchao instead
of silently no-opping. ``utils/v028_features.apply_v028_speed_memory`` lets
every error from either stop the run (#835, #1152, #3249).
"""

from __future__ import annotations

# Attention-projection module names (last FQN component). Covers the
# separate-QKV Llama/Mistral/Qwen/Phi shape, GPT-2's fused ``c_attn``,
# Phi-3 / GPT-NeoX fused variants, and encoder-style ``out_proj``.
_ATTENTION_PROJ_NAMES: frozenset[str] = frozenset({
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
    "qkv_proj",
    "c_attn",
    "query_key_value",
    "Wqkv",
})

# NVIDIA Blackwell compute capability: SM 10.0 (B100 / B200 / GB200
# datacenter) and SM 12.0 (RTX 50-series consumer). Anything >= 10 is
# Blackwell-family; Hopper is SM 9.x.
_BLACKWELL_MIN_CC_MAJOR = 10

# The cards torchao's NVFP4 *training* recipe can run on, which is not every
# Blackwell card (#2867). Its backward pass quantises the gradients with
# stochastic rounding, the PTX instruction ``cvt.rs.satfinite.e2m1x4.f32``
# (torchao 0.18.0: ``hadamard_utils.py``, called with ``stochastic_rounding=True``
# from ``nvfp4_linear.py``). Measured with triton 3.6.0 and the ``ptxas-blackwell``
# it ships (CUDA 12.9, build cuda_12.9.r12.9/compiler.36037853_0): one such
# instruction assembles for sm_100a and sm_103a and is refused for sm_101a,
# sm_120a and sm_121a ("Feature '.rs' not supported on .target 'sm_120a'"). So on
# an RTX 50-series or RTX PRO Blackwell card (SM 12.0) or a DGX Spark (SM 12.1)
# the model converts, the forward runs, and the first backward fails to compile.
# SM 11.0 is refused by this list, not by a measurement: that ptxas does not know
# sm_110a ("Value 'sm_110a' is not defined for option 'gpu-name'"). A newer triton,
# ptxas or torchao may accept ``.rs`` on more targets; the ``gpu`` test in
# ``tests/test_nvfp4_training_gate.py`` checks this list against the card it runs on.
_NVFP4_TRAINING_CAPABILITIES: frozenset[tuple[int, int]] = frozenset({(10, 0), (10, 3)})

#: The clause every NVFP4 refusal ends with (#3249).
NVFP4_FIX: str = (
    "Remove training.nvfp4 to train in bf16, or run on SM 10.0 (B200/GB200) "
    "or SM 10.3 (B300/GB300)."
)


class NVFP4PartialConversionError(RuntimeError):
    """``quantize_`` left the model partly NVFP4 (#3249).

    Its own type so the stop on a partial conversion is separable from the
    card and torchao refusals.
    """


#: Shared diagnostic explanation for precision feature incompatibility with Unsloth (#1124).
UNSLOTH_PRECISION_INCOMPATIBLE_REASON: str = "unsloth uses its own fused kernels"


def is_attention_projection(fqn: object) -> bool:
    """Return True when ``fqn``'s last component names an attention projection.

    Defensive surface — returns False (never raises) on non-string / empty /
    null-byte input, matching the project model-detection policy
    (``is_gemma4_model`` / ``is_known_vlm_base``).
    """
    if not isinstance(fqn, str) or not fqn or "\x00" in fqn:
        return False
    if len(fqn) > 4096:  # defensive cap, mirrors sibling detectors
        return False
    return fqn.rsplit(".", 1)[-1] in _ATTENTION_PROJ_NAMES


def is_blackwell_gpu() -> bool:
    """Return True when a Blackwell-family GPU (SM >= 10.0) is detected."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability(0)
        return major >= _BLACKWELL_MIN_CC_MAJOR
    except (ImportError, RuntimeError, AssertionError):
        return False


def _cuda_capability() -> tuple[int, int] | None:
    """GPU 0's compute capability, or None when it cannot be read."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return int(major), int(minor)
    except (ImportError, RuntimeError, AssertionError, AttributeError, TypeError, ValueError):
        return None


def nvfp4_training_refusal() -> str | None:
    """Why this machine cannot run torchao's NVFP4 training, or None when it can.

    Not Blackwell (:func:`is_blackwell_gpu`): refused as before. A Blackwell
    capability outside ``_NVFP4_TRAINING_CAPABILITIES``: refused, naming it. This
    only narrows the family :func:`is_blackwell_gpu` answered for; a capability
    that cannot be read here, or that is not a Blackwell one, does not re-decide
    that answer, so only a Blackwell card that can be named is refused.
    """
    if not is_blackwell_gpu():
        return (
            "NVFP4 training requires a datacenter Blackwell GPU (B200/GB200 at "
            "SM 10.0 or B300/GB300 at SM 10.3); no Blackwell device detected."
        )
    capability = _cuda_capability()
    if (
        capability is None
        or capability[0] < _BLACKWELL_MIN_CC_MAJOR
        or capability in _NVFP4_TRAINING_CAPABILITIES
    ):
        return None
    major, minor = capability
    if major == 12:
        return (
            f"NVFP4 training does not run on this SM {major}.{minor} card: torchao's "
            "NVFP4 backward rounds gradients stochastically (cvt.rs), which only "
            "SM 10.0 (B200/GB200) and SM 10.3 (B300/GB300) have; on SM 12.x "
            "(RTX 50-series, RTX PRO Blackwell, DGX Spark) its first backward fails "
            "to compile."
        )
    return (
        f"NVFP4 training is not enabled on this SM {major}.{minor} card: it is "
        "enabled only on SM 10.0 (B200/GB200) and SM 10.3 (B300/GB300), where "
        "torchao's NVFP4 backward (stochastic rounding, cvt.rs) was measured to "
        f"compile; SM {major}.{minor} was not measured."
    )


def is_nvfp4_training_gpu() -> bool:
    """Return True when GPU 0 can run torchao's NVFP4 training kernels."""
    return nvfp4_training_refusal() is None


def _is_float8_linear(module: object) -> bool:
    """Class-name probe for torchao's ``Float8Linear`` (no torchao import)."""
    return type(module).__name__ == "Float8Linear"


def _torchao_available() -> bool:
    """True when torchao is importable.

    Checks ``sys.modules`` first so the ``sys.modules['torchao'] = None``
    test-stub idiom (v0.27.0 MII policy) and injected fake modules both
    resolve correctly — ``find_spec`` raises ValueError on an in-module
    fake whose ``__spec__`` is None.
    """
    import importlib.util
    import sys

    if "torchao" in sys.modules:
        return sys.modules["torchao"] is not None
    try:
        return importlib.util.find_spec("torchao") is not None
    except (ModuleNotFoundError, ValueError):
        return False


def validate_fp8_attention_compat(
    *,
    fp8_attention: bool,
    quantization_aware: object,
    backend: str,
) -> None:
    """Schema-time gate for ``fp8_attention=True``.

    Rejects:
    - non-bool ``fp8_attention`` (defence-in-depth).
    - ``fp8_attention=True`` without ``quantization_aware='fp8'`` (silent
      no-op footgun — mirrors v0.32.0 ``loss_spike_recovery`` policy).
    - non-string / empty ``backend``.
    - ``backend == 'mlx'`` (MLX path has no FP8 attention kernel).
    """
    if not isinstance(fp8_attention, bool):
        raise TypeError(
            f"fp8_attention must be bool, got {type(fp8_attention).__name__}"
        )
    if not fp8_attention:
        return
    if isinstance(backend, bool):
        raise TypeError(f"backend must not be bool, got {backend!r}")
    if not isinstance(backend, str) or not backend:
        raise ValueError("backend must be a non-empty string")
    # Check quantization_aware prerequisite BEFORE backend gate so a YAML
    # missing both gets the more actionable error (matches v0.52.0
    # validate_bitnet_compat ordering).
    if quantization_aware != "fp8":
        raise ValueError(
            "fp8_attention=true requires training.quantization_aware='fp8' "
            f"(got quantization_aware={quantization_aware!r})"
        )
    if backend == "mlx":
        raise ValueError(
            "fp8_attention=true is not supported on backend=mlx"
        )
    if backend == "unsloth":
        raise ValueError(
            "fp8_attention=true is not supported on backend=unsloth "
            f"({UNSLOTH_PRECISION_INCOMPATIBLE_REASON})"
        )


def validate_nvfp4_compat(
    *,
    nvfp4: bool,
    backend: str,
    modality: str,
) -> None:
    """Schema-time gate for ``nvfp4=True``.

    NVFP4 is SM 10.0 / 10.3 only and CUDA-only; the *runtime* SM-capability
    check fires at trainer-construction time. This schema gate is the
    cheap defence-in-depth layer.
    """
    if not isinstance(nvfp4, bool):
        raise TypeError(f"nvfp4 must be bool, got {type(nvfp4).__name__}")
    if not nvfp4:
        return
    for name, value in (("backend", backend), ("modality", modality)):
        if isinstance(value, bool):
            raise TypeError(f"{name} must not be bool, got {value!r}")
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
    if backend == "mlx":
        raise ValueError(
            "nvfp4=true is not supported on backend=mlx "
            "(NVFP4 is CUDA-only — requires Blackwell)"
        )
    if backend == "unsloth":
        raise ValueError(
            "nvfp4=true is not supported on backend=unsloth "
            f"({UNSLOTH_PRECISION_INCOMPATIBLE_REASON})"
        )
    if modality != "text":
        raise ValueError(
            f"nvfp4=true is wired for modality='text' only; "
            f"got modality={modality!r}"
        )


def validate_unsloth_bnb_4bit_compat(
    *,
    unsloth_bnb_4bit: bool,
    backend: str,
    quantization: str,
) -> None:
    """Schema-time gate for ``unsloth_bnb_4bit=True``.

    Promotes "Unsloth Dynamic 4-bit" from "inferable from backend+quant"
    to a native flag. The flag requires:
    - ``backend == 'unsloth'`` (otherwise silently no-op).
    - ``quantization == '4bit'`` (the BNB Dynamic 4-bit path; conflicts
      with the v0.38.0 Quant Menu formats which raise loudly at runtime).
    """
    if not isinstance(unsloth_bnb_4bit, bool):
        raise TypeError(
            f"unsloth_bnb_4bit must be bool, "
            f"got {type(unsloth_bnb_4bit).__name__}"
        )
    if not unsloth_bnb_4bit:
        return
    for name, value in (("backend", backend), ("quantization", quantization)):
        if isinstance(value, bool):
            raise TypeError(f"{name} must not be bool, got {value!r}")
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
    if backend != "unsloth":
        raise ValueError(
            f"unsloth_bnb_4bit=true requires backend='unsloth'; "
            f"got backend={backend!r}"
        )
    if quantization != "4bit":
        raise ValueError(
            f"unsloth_bnb_4bit=true requires quantization='4bit'; "
            f"got quantization={quantization!r}"
        )


def apply_fp8_attention(model: object, *, recipe: str = "tensorwise") -> int:
    """Convert attention-projection linears to FP8 training modules.

    Live since v0.71.21 (#141). Walks ``model.named_modules()``, collects
    every ``nn.Linear`` whose FQN ends in an attention-projection name
    (q/k/v/o + fused qkv variants), and converts the not-yet-converted ones
    via torchao's ``convert_to_float8_training`` with an attention-only
    ``module_filter_fn``. Projections that are already ``Float8Linear``
    (e.g. because the base ``quantization_aware='fp8'`` pass converted the
    whole model) are counted but not re-wrapped.

    Returns:
        The number of attention projections that are FP8 after the call.

    Raises:
        TypeError: ``model`` is None or ``recipe`` is not a string.
        ValueError: ``recipe`` is empty, or the model has no attention
            projections at all (silent-no-op footgun).
        FP8HardwareUnsupportedError: the GPU fails the FP8 gate.
        FP8DependencyMissingError: torchao's float8 recipe is not installed
            (#835 ruling: the run stops, it does not train without FP8).
        RuntimeError: the conversion failed partway.
    """
    if model is None:
        raise TypeError("model must not be None")
    if isinstance(recipe, bool) or not isinstance(recipe, str):
        raise TypeError(f"recipe must be a string, got {type(recipe).__name__}")
    if not recipe:
        raise ValueError("recipe must be a non-empty string")
    if "\x00" in recipe:
        raise ValueError("recipe must not contain null bytes")

    # The hardware gate runs FIRST, for the same reason as apply_fp8_training
    # (#1044 review): torchao is not a default dependency, so "absent" is the
    # common case, and a card that cannot run this recipe must be named as the
    # reason rather than hidden behind "install torchao" -- which would send the
    # user to fix the wrong thing and, worse, let the run continue.
    from soup_cli.utils import fp8

    ok, reason = fp8.fp8_training_supported(recipe)
    if not ok:
        raise fp8.FP8HardwareUnsupportedError(f"fp8_attention: {reason}")

    # Probe the torchao float8 path SPECIFICALLY — fp8.is_fp8_available()
    # also accepts transformer_engine, which cannot serve this converter
    # (review fix: an NGC container with TE but no torchao must hit the
    # friendly gate, not an uncaught ImportError below).
    if not _torchao_available():
        raise fp8.FP8DependencyMissingError(f"fp8_attention: {fp8.FP8_TORCHAO_MISSING}")

    import torch.nn as nn

    already_converted: list[str] = []
    pending: list[str] = []
    for fqn, module in model.named_modules():
        if not is_attention_projection(fqn):
            continue
        if _is_float8_linear(module):
            already_converted.append(fqn)
        elif isinstance(module, nn.Linear):
            pending.append(fqn)
    if not already_converted and not pending:
        raise ValueError(
            "fp8_attention found no attention projections on this model "
            "(expected q_proj/k_proj/v_proj/o_proj or a fused qkv variant) "
            "— refusing the silent no-op."
        )

    if pending:
        try:
            from torchao.float8 import convert_to_float8_training
            from torchao.float8.config import Float8LinearConfig
        except ImportError as exc:
            raise fp8.FP8DependencyMissingError(
                f"fp8_attention: {fp8.FP8_TORCHAO_MISSING}"
            ) from exc

        pending_set = frozenset(pending)
        config = Float8LinearConfig.from_recipe_name(recipe)
        try:
            convert_to_float8_training(
                model,
                config=config,
                module_filter_fn=lambda _mod, name: name in pending_set,
            )
        except Exception as exc:  # noqa: BLE001 — in-place mutation honesty
            raise RuntimeError(
                "fp8_attention conversion failed partway — the model may "
                "be PARTIALLY converted; restart training without the "
                f"flag ({type(exc).__name__}: {exc})"
            ) from exc
    return len(already_converted) + len(pending)


def is_nvfp4_software_supported() -> bool:
    """Return True when the installed torchao exposes NVFP4 training support."""
    try:
        from soup_cli.utils.torchao_compat import resolve_torchao_class

        resolve_torchao_class("NVFP4Training")
        resolve_torchao_class("quantize_")
    except Exception:  # noqa: BLE001 — diagnostic probe must not crash
        return False

    return True


def apply_nvfp4(model: object) -> int:
    """Quantise ``model`` with torchao's NVFP4 scheme (SM 10.0 / 10.3 only).

    Live since v0.71.21 (#141). Routes through torchao's
    ``NVFP4TrainingConfig``, gated on the Blackwell cards that can compile its
    backward pass, SM 10.0 and SM 10.3 (:func:`nvfp4_training_refusal`; an SM
    12.x card is refused, #2867). Deliberately NOT the config the v0.53.1
    ``soup export --format torchao`` path uses: that one is post-training
    weight quantization, while this flag promises quantised training.
    ``soup_cli/utils/torchao_compat.py`` holds both, and where each lives.

    Returns:
        The number of module paths that are ``NVFP4Linear`` after the call. A
        linear shared under two names counts twice.

    Raises:
        TypeError: ``model`` is None.
        RuntimeError: non-Blackwell GPU, an SM 12.x Blackwell card, torchao
            missing, or no candidate module in ``torchao_compat`` defines
            ``NVFP4TrainingConfig`` or ``NVFP4Linear``.
        NVFP4PartialConversionError: ``quantize_`` raised after it started, or
            returned with fewer ``NVFP4Linear`` modules than it had targets.

    Every message ends with :data:`NVFP4_FIX`.
    """
    if model is None:
        raise TypeError("model must not be None")
    refusal = nvfp4_training_refusal()
    if refusal is not None:
        raise RuntimeError(f"{refusal} {NVFP4_FIX}")
    # #826: torchao never exported NVFP4Config. The class that does what this
    # flag promises is NVFP4TrainingConfig, whose docstring says it "replaces
    # nn.Linear modules with NVFP4Linear, which quantizes all three GEMMs
    # (forward and backward) to NVFP4" -- the inference configs beside it are
    # post-training weight quantization, which is not what training.nvfp4 means.
    from soup_cli.utils.torchao_compat import resolve_torchao_class

    try:
        training_config = resolve_torchao_class("NVFP4Training")
        nvfp4_linear = resolve_torchao_class("NVFP4Linear")
        quantize_ = resolve_torchao_class("quantize_")
    except RuntimeError as exc:
        raise RuntimeError(f"{exc} {NVFP4_FIX}") from exc

    import torch.nn as nn

    # The targets are what torchao 0.18's default quantize_ filter (_is_linear)
    # hands NVFP4TrainingConfig's handler, which converts each one: every
    # nn.Linear except NonDynamicallyQuantizableLinear (nn.MultiheadAttention's
    # out_proj), which torchao leaves out on purpose. Its other exclusion, a weight
    # that is already a QAT fake-quantised tensor, is not subtracted: no config
    # Soup loads produces one (int8 QAT is refused, #1222), and if one did, the run
    # would refuse here rather than train partly converted.
    # Both counts are per path, not per module (#3456 review): named_modules()
    # lists a shared linear once, and torchao's walk replaces it under only the
    # first of one parent's names, leaving the other calling the bf16 linear.
    targets = sum(
        1 for _fqn, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, nn.Linear)
        and not isinstance(module, nn.modules.linear.NonDynamicallyQuantizableLinear)
    )
    try:
        quantize_(model, training_config())
    except Exception as exc:  # noqa: BLE001 — in-place mutation honesty
        raise NVFP4PartialConversionError(
            "NVFP4 quantisation failed partway — the model may be "
            f"PARTIALLY quantised ({type(exc).__name__}: {exc}). {NVFP4_FIX}"
        ) from exc
    converted = sum(
        1 for _fqn, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, nvfp4_linear)
    )
    if converted < targets:
        raise NVFP4PartialConversionError(
            f"NVFP4 quantisation converted {converted} of {targets} linears to "
            f"NVFP4Linear — the model is PARTIALLY quantised. {NVFP4_FIX}"
        )
    return converted
