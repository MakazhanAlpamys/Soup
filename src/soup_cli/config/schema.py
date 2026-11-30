"""Pydantic schemas for soup.yaml config — single source of truth."""

import functools
import math
import re
from types import UnionType
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Union,
    get_args,
    get_origin,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationInfo,
    field_validator,
    model_validator,
)

# The warning for the fields no code reads (#1814) and the release that refuses them,
# which their descriptions name; deprecation.py imports only the stdlib.
from soup_cli.config.deprecation import (
    UNCONSUMED_FIELD_REJECTION_VERSION,
    warn_unconsumed_field,
)

# The packed-LoRA kernels' settings and the reasons they refuse a run live with the kernels
# (pure Python: no torch, no Triton).
from soup_cli.kernels.packed_lora.config import PackedLoraConfig, packed_lora_problem

# Stream-buffer, read-ahead and noise-floor bounds come from a dependency-free
# leaf that layer_stream, async_disk_source and ship_verdict re-export, so the
# schema bound and the runtime validator's message are the same object, and the
# schema does not pull those runtimes onto the `soup version` path (#780).
from soup_cli.utils.config_bounds import (
    DEFAULT_STREAM_BUFFERS,
    DEFAULT_STREAM_READ_AHEAD,
    MAX_NOISE_FLOOR_RUNS,
    MAX_STREAM_BUFFERS,
    MAX_STREAM_LOSS_CHUNK,
    MAX_STREAM_READ_AHEAD,
    MIN_NOISE_FLOOR_RUNS,
    MIN_STREAM_BUFFERS,
    MIN_STREAM_LOSS_CHUNK,
    MIN_STREAM_READ_AHEAD,
    has_control_character,
)
from soup_cli.utils.config_bounds import (
    ROLLOUT_STREAM_TASKS as _STREAM_ROLLOUT_TASKS,
)
from soup_cli.utils.config_bounds import (
    SUPPORTED_STREAM_TASKS as _STREAM_SUPPORTED_TASKS,
)

# The longrope refusal (#1239) lives with the runtime so config load and
# apply_long_context_config say the same thing (long_context has no torch).
from soup_cli.utils.long_context import LONGROPE_REFUSAL
from soup_cli.utils.numeric import float_with_overflow_check
from soup_cli.utils.preference import SUPPORTED_PREFERENCE_LOSSES, resolve_preference_loss

# Stdlib-only structural check shared by every regex a config can carry.
from soup_cli.utils.safe_regex import check_config_regex


def _type_error_as_value_error(validator: Callable[..., Any]) -> Callable[..., Any]:
    """#2366 — let a field validator's ``TypeError`` reach Pydantic as a ``ValueError``.

    Pydantic turns a ``ValueError`` raised in a validator into a
    ``ValidationError`` that names the field; it lets a ``TypeError`` escape
    ``SoupConfig(...)`` unchanged. Several validators raise ``TypeError`` for a
    wrong-typed value, directly or through a shared helper that keeps raising
    it for its other callers, so the conversion happens here, on the schema
    callback. ``functools.wraps`` keeps the signature Pydantic inspects to
    decide whether the validator takes ``info``.
    """

    @functools.wraps(validator)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return validator(*args, **kwargs)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

    return wrapper

# v0.39.0 Part C — per-pattern LoRA rank/alpha bounds
_MAX_LORA_RANK_PATTERN_KEYS = 256
_MAX_LORA_RANK_PATTERN_VALUE = 1024
_MAX_LORA_TARGET_PARAMETERS = 256
_MAX_LORA_TARGET_PARAMETER_LEN = 512
# One rank_pattern/alpha_pattern KEY is a regex peft matches against every
# module name, so its length is bounded for the same reason the sibling regex
# fields bound theirs (training.unfrozen_parameters at 512 chars, lr_groups at
# 256): soup.yaml is shareable config, and the key-count cap above says how
# MANY patterns it may carry, not how long a single one may be.
_MAX_LORA_PATTERN_KEY_LEN = 512
# How much of an over-long key the refusal quotes back: enough to recognise
# which key it was, not enough to paste kilobytes into a terminal or a log.
_MAX_LORA_PATTERN_KEY_SHOWN = 80

# Tasks that training.l2l accepts. A task joins the tuple when its L2L window loss
# (trainer/l2l_trainer.py WindowLoss) ships; the refusal below reads the tuple.
L2L_SUPPORTED_TASKS = ("sft", "dpo")

# v0.71.23 #266 — Spectrum targeted-training unfrozen-parameter caps
_MAX_UNFROZEN_PARAMETERS = 50_000
_MAX_UNFROZEN_PATTERN_LEN = 512
# Patterns whose structure allows super-linear backtracking — e.g. ``(x+)+y`` /
# ``(.+){2,}z`` / ``(?:.|.)+z`` — would stall re.search against parameter names
# in apply_unfrozen_parameters. soup.yaml is shareable config, so the pattern
# *class* is refused at parse time by utils/safe_regex, not just compile failures.

# v0.71.34 #267 / #307 — tasks whose transformers trainer wires LisaCallback.
# LISA is full-FT of a rotating set of decoder layers, so a task only belongs
# here once its trainer skips PEFT, keeps the model trainable, and calls
# ``attach_lisa_callback``. Adding a task to this tuple without that wiring
# would accept a config the trainer silently ignores.
_LISA_SUPPORTED_TASKS = ("sft", "pretrain")
# #725 — tasks whose transformers trainer wires attach_lorafa_optimizer.
_LORAFA_SUPPORTED_TASKS = ("sft", "pretrain", "embedding")


def _is_scalar_numeric_annotation(annotation: Any) -> bool:
    """Whether an annotation represents a scalar int/float, including unions."""
    if annotation in (int, float):
        return True
    if get_origin(annotation) in (Union, UnionType):
        return any(
            _is_scalar_numeric_annotation(member)
            for member in get_args(annotation)
        )
    return False


def _scalar_numeric_types(annotation: Any) -> set[type]:
    """Return scalar numeric types accepted by an annotation."""
    if annotation in (int, float):
        return {annotation}
    if get_origin(annotation) in (Union, UnionType):
        result: set[type] = set()
        for member in get_args(annotation):
            result.update(_scalar_numeric_types(member))
        return result
    return set()


def _annotation_accepts_bool(annotation: Any) -> bool:
    """Whether an annotation explicitly permits bool, including bool literals."""
    if annotation is bool:
        return True

    origin = get_origin(annotation)
    if origin is Literal:
        return any(type(value) is bool for value in get_args(annotation))

    if origin in (Union, UnionType):
        return any(
            _annotation_accepts_bool(member)
            for member in get_args(annotation)
        )

    return False


def _reject_boolean_numeric_field(
    model: type[BaseModel],
    field_name: str,
    value: Any,
    *,
    exempt_fields: frozenset[str] = frozenset(),
) -> Any:
    """Reject bools in scalar numeric fields before Pydantic coercion."""
    if not isinstance(value, bool) or field_name in exempt_fields:
        return value

    field = model.model_fields.get(field_name)
    if field is None:
        return value

    annotation = field.annotation
    if (
        _is_scalar_numeric_annotation(annotation)
        and not _annotation_accepts_bool(annotation)
    ):
        if _scalar_numeric_types(annotation) == {int}:
            raise ValueError(f"{field_name} must be an int, not a bool")
        raise ValueError(f"{field_name} must be a number, not a bool")

    return value


# Optimizers whose moment allocation ``stream_resident_layers`` can budget up
# front (two fp32 moments per trainable parameter).
_STREAM_RESIDENCY_OPTIMIZERS = frozenset(
    {"adamw_torch", "adamw_torch_fused", "adamw_8bit", "paged_adamw_8bit"}
)

_TRAINING_NUMERIC_BOOL_VALIDATOR_EXEMPTIONS = frozenset({
    "seed",
    "data_seed",
    "expand_layers",
    "freeze_trainable_layers",
    "eval_steps",
    "grpo_beta",
    "grpo_judge_max_tokens",
    "grpo_judge_max_calls",
    "grpo_judge_max_failure_rate",
    "reward_hack_dwell_steps",
    "reward_hack_release_patience",
    "reward_hack_rollback_patience",
    "reward_hack_max_recovery_attempts",
    "reward_hack_smoothing_window",
    "reward_hack_beta_floor",
    "reward_hack_beta_ceil",
    "reward_hack_trip_band",
    "reward_hack_release_band",
    "reward_hack_kl_gain",
    "reward_hack_pid_kp",
    "reward_hack_pid_ki",
    "reward_hack_pid_kd",
    "reward_hack_signal_target",
    "reward_hack_integral_clamp",
    "reward_hack_shaping_strength",
    "minillm_rollout_length",
    "mole_top_k",
    "mole_temperature",
    "distill_chunk_size",
    "distill_temperature",
    "mod_capacity_factor",
    "ebft_temperature",
    "num_labels",
    "lisa_num_layers",
    "lisa_interval_steps",
    "stream_buffers",
    "stream_read_ahead",
    "stream_vram_override",
    "stream_loss_chunk",
    "unlearn_alpha",
    "ref_model_ema_alpha",
    "tis_threshold",
    "off_policy_mask_threshold",
    "replay_buffer_size",
    "grpo_delta",
    "yarn_factor",
    "yarn_attn_factor",
    "yarn_beta_fast",
    "yarn_beta_slow",
    "citation_recall_threshold",
    "grace_codebook_size",
    "grace_codebook_dim",
})

_DATA_NUMERIC_BOOL_VALIDATOR_EXEMPTIONS = frozenset({
    "raft_shuffle_seed",
    "replay_ratio",
    "replay_seed",
})

_SHIP_NUMERIC_BOOL_VALIDATOR_EXEMPTIONS = frozenset({"noise_floor"})

class LoraConfig(BaseModel):
    @field_validator("*", mode="before")
    @classmethod
    def _reject_boolean_numeric_inputs(cls, value: Any, info: Any) -> Any:
        return _reject_boolean_numeric_field(cls, info.field_name, value)

    # #340 — `r: 0` is the first-class full-fine-tuning switch: no
    # adapter is applied and the base weights train directly. It is the
    # spelling `trainer/classifier.py` has read as "no adapter" since
    # v0.71.12 (#146) and the one `commands/card.py::_is_adapter` already
    # resolves to "dense model". Before #340 a rank of 0 reached peft and
    # died with "`r` should be a positive integer value", so nothing that
    # worked before changes meaning. `ge=0` closes the pre-existing hole
    # where a NEGATIVE rank parsed and failed the same way, deep in peft.
    r: int = Field(
        default=64,
        ge=0,
        description=(
            "LoRA rank. 0 = full fine-tuning: no adapter, every base "
            "parameter trains (sft / embedding + transformers + text + "
            "quantization='none' only)."
        ),
    )
    alpha: int = Field(default=16, description="LoRA alpha")
    dropout: float = Field(default=0.05, description="LoRA dropout")
    target_modules: Union[str, List[str]] = Field(
        default="auto",
        description="Target modules for LoRA. 'auto' = let peft decide.",
    )
    target_parameters: Optional[Union[Literal["auto"], List[str]]] = Field(
        default=None,
        description=(
            "Raw 2-D/3-D nn.Parameter tensors to adapt with PEFT LoRA. "
            "Use 'auto' to select architecture-specific parameter targets "
            "(currently Qwen4-Exp routed experts), a list of parameter-name "
            "suffixes for explicit control, or omit to disable. Requires "
            "dropout=0 and is wired for transformers SFT/pretrain."
        ),
    )
    use_dora: bool = Field(
        default=False,
        description="Enable DoRA (Weight-Decomposed Low-Rank Adaptation)",
    )
    use_rslora: bool = Field(
        default=False,
        description="Enable rank-stabilized LoRA scaling (better for high ranks)",
    )
    use_vera: bool = Field(
        default=False,
        description=(
            "Enable VeRA (Vector-based Random Matrix Adaptation). "
            "Shared random matrices — much smaller memory than LoRA. "
            "Mutually exclusive with use_dora and use_olora."
        ),
    )
    use_olora: bool = Field(
        default=False,
        description=(
            "Enable OLoRA (Orthogonal LoRA init via QR decomposition). "
            "Passes init_lora_weights='olora' to peft. "
            "Mutually exclusive with use_dora and use_vera. "
            "Equivalent to init_strategy='olora'."
        ),
    )
    rank_pattern: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "Per-target-module-pattern LoRA rank override. Maps module name "
            "patterns (e.g. 'q_proj', 'experts.*.w1') to integer rank values. "
            "Useful for MoE configs where expert FFNs need lower rank than attn. "
            "Incompatible with use_vera (VeRA shares one rank across modules)."
        ),
    )
    alpha_pattern: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "Per-target-module-pattern LoRA alpha override. Maps module name "
            "patterns to integer alpha values. Pairs with rank_pattern. "
            "Incompatible with use_vera."
        ),
    )
    init_strategy: Literal["random", "pissa", "olora", "loftq"] = Field(
        default="random",
        description=(
            "LoRA init strategy. 'random' (default) is standard Kaiming init. "
            "'pissa' (PiSSA) initializes A/B from the SVD of the base weight — "
            "faster early convergence but adds an SVD pass on the first epoch. "
            "'olora' is equivalent to use_olora=True (orthogonal QR init). "
            "'loftq' (v0.41.0) initialises A/B + a low-bit base together, "
            "useful with QLoRA. Cannot be combined with use_dora or use_vera."
        ),
    )
    # v0.41.0 Part C — LoftQ tuning knobs (used only when init_strategy='loftq').
    loftq_iter: int = Field(
        default=1, ge=1, le=10,
        description=(
            "LoftQ iteration count (1-10). Higher = better quant-aware init "
            "at the cost of one-time setup latency. Used only when "
            "init_strategy='loftq'."
        ),
    )
    loftq_bits: Literal[2, 4, 8] = Field(
        default=4,
        description=(
            "LoftQ target bitwidth — must be one of {2, 4, 8}. Used only "
            "when init_strategy='loftq'."
        ),
    )

    @model_validator(mode="after")
    def _validate_peft_exclusivity(self) -> "LoraConfig":
        enabled = [
            name for name, value in (
                ("use_dora", self.use_dora),
                ("use_vera", self.use_vera),
                ("use_olora", self.use_olora),
            )
            if value
        ]
        if len(enabled) > 1:
            raise ValueError(
                f"PEFT methods are mutually exclusive, got multiple enabled: "
                f"{', '.join(enabled)}. Pick at most one of use_dora, "
                f"use_vera, use_olora."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _backcompat_align_olora(cls, values):
        """Back-compat: pre-validation, align init_strategy='olora' when only use_olora was set."""
        if not isinstance(values, dict):
            return values
        # Copy to avoid mutating the caller's dict (matches v0.33.0 #47
        # CrossDocCollator immutability fix).
        if values.get("use_olora") and "init_strategy" not in values:
            values = dict(values)
            values["init_strategy"] = "olora"
        return values

    @model_validator(mode="after")
    def _validate_init_strategy(self) -> "LoraConfig":
        # use_olora=True must agree with init_strategy when both are explicit
        if self.use_olora and self.init_strategy != "olora":
            raise ValueError(
                f"use_olora=True conflicts with init_strategy={self.init_strategy!r}. "
                f"Either set init_strategy='olora' (or omit it), or set use_olora=False."
            )
        # init_strategy='pissa' is incompatible with DoRA / VeRA
        if self.init_strategy == "pissa" and (self.use_dora or self.use_vera):
            other = "use_dora" if self.use_dora else "use_vera"
            raise ValueError(
                f"init_strategy='pissa' is incompatible with {other}=True. "
                f"PiSSA initializes the LoRA pair via SVD; combine with plain LoRA "
                f"(or rsLoRA) only."
            )
        # v0.41.0 Part C — init_strategy='loftq' is incompatible with DoRA / VeRA
        if self.init_strategy == "loftq" and (self.use_dora or self.use_vera):
            other = "use_dora" if self.use_dora else "use_vera"
            raise ValueError(
                f"init_strategy='loftq' is incompatible with {other}=True. "
                f"LoftQ jointly initialises A/B with quantised base weights; "
                f"combine with plain LoRA only."
            )
        return self

    @field_validator("rank_pattern", "alpha_pattern", mode="before")
    @classmethod
    def _validate_pattern_dict(cls, value, info) -> Optional[Dict[str, int]]:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("rank_pattern/alpha_pattern must be a dict[str, int]")
        if len(value) > _MAX_LORA_RANK_PATTERN_KEYS:
            raise ValueError(
                f"rank_pattern/alpha_pattern caps at {_MAX_LORA_RANK_PATTERN_KEYS} keys, "
                f"got {len(value)}"
            )
        cleaned: Dict[str, int] = {}
        field = f"lora.{info.field_name}"
        for key, val in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(
                    "rank_pattern/alpha_pattern keys must be non-empty strings"
                )
            if "\x00" in key:
                raise ValueError("rank_pattern/alpha_pattern keys cannot contain null bytes")
            if len(key) > _MAX_LORA_PATTERN_KEY_LEN:
                shown = key[:_MAX_LORA_PATTERN_KEY_SHOWN]
                raise ValueError(
                    f"{field}: pattern {shown!r}... is {len(key)} characters, "
                    f"over the {_MAX_LORA_PATTERN_KEY_LEN}-character cap"
                )
            # peft matches each key as a regex against every module name
            # (peft.utils.other.get_pattern_key), so the key is held to the
            # same complexity check as unfrozen_parameters / lr_groups.
            try:
                re.compile(key)
            except re.error as exc:
                raise ValueError(f"{field}: invalid regex {key!r}: {exc}") from None
            check_config_regex(key, field)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"rank_pattern/alpha_pattern values must be int, "
                    f"got {type(val).__name__} for {key!r}"
                )
            if val <= 0 or val > _MAX_LORA_RANK_PATTERN_VALUE:
                raise ValueError(
                    f"rank_pattern/alpha_pattern values must be in (0, "
                    f"{_MAX_LORA_RANK_PATTERN_VALUE}], got {val} for {key!r}"
                )
            cleaned[key] = val
        return cleaned

    @field_validator("target_parameters", mode="before")
    @classmethod
    def _validate_target_parameters(cls, value):
        if value is None or value == "auto":
            return value
        if not isinstance(value, list):
            raise ValueError("target_parameters must be 'auto', a list[str], or null")
        if len(value) > _MAX_LORA_TARGET_PARAMETERS:
            raise ValueError(
                f"target_parameters caps at {_MAX_LORA_TARGET_PARAMETERS} entries, "
                f"got {len(value)}"
            )
        cleaned: List[str] = []
        seen = set()
        for index, entry in enumerate(value):
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError(
                    f"target_parameters[{index}] must be a non-empty string"
                )
            target = entry.strip()
            if target == "auto":
                raise ValueError(
                    "target_parameters: use scalar 'auto', not ['auto']"
                )
            if "\x00" in target:
                raise ValueError("target_parameters entries cannot contain null bytes")
            if len(target) > _MAX_LORA_TARGET_PARAMETER_LEN:
                raise ValueError(
                    "target_parameters entries cap at "
                    f"{_MAX_LORA_TARGET_PARAMETER_LEN} characters"
                )
            if target not in seen:
                cleaned.append(target)
                seen.add(target)
        return cleaned

    @model_validator(mode="after")
    def _validate_target_parameter_compat(self) -> "LoraConfig":
        if not self.target_parameters:
            return self
        if self.dropout != 0:
            raise ValueError(
                "target_parameters requires lora.dropout=0 because PEFT cannot "
                "apply dropout correctly to raw nn.Parameter tensors"
            )
        if self.use_dora:
            raise ValueError(
                "target_parameters is incompatible with use_dora=True in PEFT"
            )
        if self.use_vera:
            raise ValueError(
                "target_parameters is a LoRA-only PEFT feature and is incompatible "
                "with use_vera=True"
            )
        if self.init_strategy != "random":
            raise ValueError(
                "target_parameters currently requires init_strategy='random'; "
                "PiSSA, OLoRA, and LoftQ are not validated for raw 3-D parameters"
            )
        return self

    @model_validator(mode="after")
    def _validate_pattern_vera_exclusivity(self) -> "LoraConfig":
        if self.use_vera and self.rank_pattern:
            raise ValueError(
                "rank_pattern is incompatible with use_vera=True (VeRA shares "
                "a single rank across all target modules). Disable use_vera or "
                "remove rank_pattern."
            )
        if self.use_vera and self.alpha_pattern:
            raise ValueError(
                "alpha_pattern is incompatible with use_vera=True. Disable "
                "use_vera or remove alpha_pattern."
            )
        return self


class DataConfig(BaseModel):
    train: Union[str, List[str]] = Field(
        ...,
        description=(
            "Path to training data or HF dataset name, or a list of >= 2 "
            "local file paths to combine via data.interleave. (#443)"
        ),
    )

    @field_validator("*", mode="before")
    @classmethod
    def _reject_boolean_numeric_inputs(cls, value: Any, info: Any) -> Any:
        return _reject_boolean_numeric_field(
            cls,
            info.field_name,
            value,
            exempt_fields=_DATA_NUMERIC_BOOL_VALIDATOR_EXEMPTIONS,
        )

    @field_validator("train", mode="before")
    @classmethod
    def _validate_train_shape(cls, v):
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            if len(v) == 0:
                raise ValueError("data.train list must not be empty")
            if len(v) == 1:
                raise ValueError(
                    "data.train list must have >= 2 entries for "
                    "data.interleave — use a single string path for one "
                    "dataset"
                )
            for i, entry in enumerate(v):
                if not isinstance(entry, str) or not entry.strip():
                    raise ValueError(
                        f"data.train[{i}] must be a non-empty string"
                    )
            return v
        raise ValueError(
            "data.train must be a string or a list of strings "
            f"(got {type(v).__name__})"
        )
    format: Literal[
        "alpaca", "sharegpt", "chatml", "dpo", "kto", "llava", "sharegpt4v",
        "plaintext", "embedding", "audio", "tool-calling", "auto",
        # v0.42.0 — Data Pipeline Pro
        "prm", "pre_tokenized", "input_output", "video", "multimodal",
        # v0.62.0 Part A — RAFT (Retrieval-Augmented Fine-Tuning)
        "raft",
        # v0.71.32 — ASR (Whisper): rows are {"audio": path, "text": transcript}
        "asr",
        # Issue #1219 — Cross-encoder paired sequence classification
        "cross_encoder",
    ] = Field(
        default="auto",
        description="Data format",
    )
    val_split: float = Field(default=0.1, ge=0.0, le=0.5, description="Validation split ratio")
    max_length: int = Field(
        default=2048, ge=64, le=1048576,
        description="Max sequence length in tokens",
    )
    image_dir: Optional[str] = Field(
        default=None,
        description="Base directory for resolving relative image paths in vision datasets",
    )
    audio_dir: Optional[str] = Field(
        default=None,
        description="Base directory for resolving relative audio paths in audio datasets",
    )
    train_on_responses_only: bool = Field(
        default=True,
        description=(
            "Mask non-assistant tokens with IGNORE_INDEX (-100). When True, "
            "only assistant content contributes to the SFT loss. Mirrors "
            "LlamaFactory + Axolotl default — replaces TRL's heuristic. (v0.36.0)"
        ),
    )
    train_on_messages_with_train_field: bool = Field(
        default=False,
        description=(
            "Per-message training mask via messages[i].train: bool. "
            "Mutually exclusive with train_on_responses_only. (v0.36.0)"
        ),
    )
    chat_template: Optional[str] = Field(
        default=None,
        description=(
            "Override the tokenizer chat template. Accepts a registered "
            "name (chatml, llama3, qwen2.5, mistral, gemma3, phi4, "
            "deepseek-r1) or a raw Jinja string. None = use the tokenizer's "
            "shipped template (errors loudly if absent). (v0.36.0)"
        ),
    )
    raft_shuffle_seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=2_147_483_647,
        description=(
            "Seed for the RAFT golden/distractor document shuffle "
            "(data.format='raft'). Documents are always shuffled for "
            "distractor robustness; this knob fixes which reproducible "
            "permutation. None = seed 0. (v0.71.10 #199)"
        ),
    )

    @field_validator("raft_shuffle_seed", mode="before")
    @classmethod
    def _validate_raft_shuffle_seed(cls, v):
        # Bool is a subclass of int — reject before Pydantic coerces True->1
        # (project bool-as-int policy).
        if isinstance(v, bool):
            raise ValueError("raft_shuffle_seed must not be a bool")
        return v

    raft_epoch_shuffle: bool = Field(
        default=False,
        description=(
            "Re-permute RAFT golden/distractor documents EACH training epoch "
            "(data.format='raft'). When False (default) the document order is "
            "baked once at tokenisation time and fixed across epochs; when "
            "True the trainer re-composes + re-tokenises rows per epoch with "
            "an epoch salt so the model cannot memorise a fixed golden-doc "
            "slot. (v0.71.17 #253)"
        ),
    )

    # --- v0.71.36 Data Moat II: continual-learning rehearsal ---------------
    replay: Optional[str] = Field(
        default=None,
        description=(
            "Path to an OLD dataset to interleave into training as "
            "continual-learning rehearsal, so fine-tuning on a new task does "
            "not erase the previous one. Rows are mixed into train ONLY "
            "(never val, which stays pure new-task). sft / pretrain only; "
            "incompatible with packing / multipack. (v0.71.36)"
        ),
    )
    replay_ratio: float = Field(
        default=0.1,
        gt=0.0,
        le=0.5,
        description=(
            "Fraction of the FINAL mixed train set that is replay rows: "
            "n_replay = round(r/(1-r) * n_new). At 0.1 over 1000 new rows "
            "that is 111 replay rows -> 1111 total -> 10.0%. (v0.71.36)"
        ),
    )
    replay_seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=2_147_483_647,
        description=(
            "Seed for the replay sample + interleave. None = seed 0. "
            "(v0.71.36)"
        ),
    )

    @field_validator("replay")
    @classmethod
    def _validate_replay_path(cls, v):
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("data.replay must be a string path")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("data.replay must be a non-empty path")
        if "\x00" in cleaned:
            raise ValueError("data.replay must not contain null bytes")
        if len(cleaned) > 4096:
            raise ValueError("data.replay path too long (max 4096 chars)")
        return cleaned

    @field_validator("replay_ratio", mode="before")
    @classmethod
    def _validate_replay_ratio(cls, v):
        # Bool is a subclass of int/float — reject before coercion.
        if isinstance(v, bool):
            raise ValueError("data.replay_ratio must not be a bool")
        return v

    @field_validator("replay_seed", mode="before")
    @classmethod
    def _validate_replay_seed(cls, v):
        if isinstance(v, bool):
            raise ValueError("data.replay_seed must not be a bool")
        return v

    # --- v0.42.0 Data Pipeline Pro -----------------------------------------
    video_dir: Optional[str] = Field(
        default=None,
        description=(
            "Base directory for resolving relative video paths in video "
            "datasets. Mirrors image_dir / audio_dir. (v0.42.0 Part A)"
        ),
    )
    tokenized_path: Optional[str] = Field(
        default=None,
        description=(
            "Path to a pre-tokenized cache produced by `soup data preprocess`. "
            "When set, the trainer skips the tokenize stage and reads tensors "
            "directly. Mirrors LF tokenized_path / Axolotl `empty` type. "
            "(v0.42.0 Part C)"
        ),
    )
    streaming: bool = Field(
        default=False,
        description=(
            "Pass-through to HF datasets `streaming=True`. Use for datasets "
            "that don't fit on disk. Pairs with `buffer_size`. (v0.42.0 Part B)"
        ),
    )
    buffer_size: Optional[int] = Field(
        default=None,
        description=(
            "Shuffle buffer size for streaming datasets. None = HF default. "
            "Bounds [1, 1_000_000]. (v0.42.0 Part B)"
        ),
    )
    shards: Optional[int] = Field(
        default=None,
        description=(
            "Number of shards for HF dataset splits (axolotl `shards`). "
            "Bounds [1, 1024]. (v0.42.0 Part B)"
        ),
    )
    interleave: Optional[Union[str, Dict]] = Field(
        default=None,
        description=(
            "Multi-dataset interleave strategy: 'concat' / 'under' / 'over' / "
            "{strategy: 'probs', probs: [...]}. (v0.42.0 Part D)"
        ),
    )
    mask_history: bool = Field(
        default=False,
        description=(
            "LF mask_history — mask all but the last assistant turn during "
            "loss computation. (v0.42.0 Part D)"
        ),
    )
    train_on_prompt: bool = Field(
        default=False,
        description=(
            "LF train_on_prompt — include the prompt tokens in the loss. "
            "Inverse of train_on_responses_only. (v0.42.0 Part D)"
        ),
    )
    eval_on_each_dataset: bool = Field(
        default=False,
        description=(
            "LF eval_on_each_dataset — when interleaving, run eval on every "
            "constituent dataset separately. (v0.42.0 Part D)"
        ),
    )
    split_thinking: bool = Field(
        default=False,
        description=(
            "Axolotl split_thinking — separate `<think>` reasoning blocks "
            "from the final answer for fine-grained masking. Qwen3-style. "
            "(v0.42.0 Part D)"
        ),
    )
    image_min_pixels: Optional[int] = Field(
        default=None,
        description="Per-image min pixel count for vision data. (v0.42.0 Part D)",
    )
    image_max_pixels: Optional[int] = Field(
        default=None,
        description="Per-image max pixel count for vision data. (v0.42.0 Part D)",
    )
    image_resize_algorithm: Optional[
        Literal["nearest", "bilinear", "bicubic", "lanczos"]
    ] = Field(
        default=None,
        description="Pillow resize algorithm for image preprocessing. (v0.42.0 Part D)",
    )
    video_fps: Optional[float] = Field(
        default=None,
        description=(
            "Target frames-per-second for video preprocessing. (v0.42.0 Part D)"
        ),
    )
    video_maxlen: Optional[int] = Field(
        default=None,
        description=(
            "Max number of frames per video clip. Bounds (0, 4096]. "
            "(v0.42.0 Part D)"
        ),
    )
    add_new_tokens: Optional[List[str]] = Field(
        default=None,
        description=(
            "Add these tokens to the tokenizer vocab + resize embeddings on "
            "transformers backend and MLX text SFT (`quantization: none`). "
            "Cap 10_000 entries; per-token <= 256 chars; no duplicates. "
            "(v0.42.0, #1994)"
        ),
    )
    new_special_tokens: Optional[List[str]] = Field(
        default=None,
        description=(
            "Like add_new_tokens but registered as additional_special_tokens "
            "so they are not split by the tokenizer. Supported on transformers "
            "backend and MLX text SFT (`quantization: none`). (v0.42.0, #1994)"
        ),
    )
    resize_vocab: bool = Field(
        default=False,
        description=(
            "Resize the model's input/output embedding matrix when "
            "add_new_tokens / new_special_tokens grew the vocab. "
            "(v0.42.0 Part E)"
        ),
    )
    extend_conversation: bool = Field(
        default=False,
        description=(
            "Unsloth-style conversation extension — extend the last assistant "
            "turn with N more tokens for 'continue' prompts. (v0.42.0 Part E)"
        ),
    )
    skip_prepare_dataset: bool = Field(
        default=False,
        description=(
            "Axolotl skip_prepare_dataset — escape hatch when the input is "
            "already in the trainer's expected schema. (v0.42.0 Part E)"
        ),
    )
    remove_unused_columns: bool = Field(
        default=False,
        description=(
            "HF Trainer remove_unused_columns. No trainer reads this field; the "
            "trainers that set it pass False so a custom collator can still see "
            "the extra columns. An explicit `true` is refused at config load "
            "(it warned for one release first); delete the line. "
            "(v0.42.0 Part E; #759)"
        ),
    )
    prompt_strategy: Optional[str] = Field(
        default=None,
        description=(
            "Axolotl-style 'module.path:function_name' Python transform, "
            "resolved lazily and applied to each row during SFT formatting."
        ),
    )
    # ---- v0.61.0 Part A — Unlearning data sources --------------------------
    forget_set: Optional[str] = Field(
        default=None,
        description=(
            "Path or HF dataset name for the forget set (rows to unlearn). "
            "Required when task='unlearn'. Null-byte rejected, capped at "
            "4096 chars. Containment is deferred to the trainer-side loader "
            "so HF dataset IDs (e.g. ``locuslab/TOFU``) still pass schema. "
            "(v0.61.0 Part A)"
        ),
    )
    retain_set: Optional[str] = Field(
        default=None,
        description=(
            "Path or HF dataset name for the retain set (rows whose "
            "performance must be preserved). Optional but recommended — "
            "NPO/SimNPO/RMU all degrade without one. Same validation as "
            "forget_set. (v0.61.0 Part A)"
        ),
    )

    @field_validator("forget_set", "retain_set")
    @classmethod
    def _validate_unlearn_dataset_path(cls, value: Optional[str]) -> Optional[str]:
        """v0.61.0 Part A — shape-only validation for forget/retain refs.

        Accepts None, an HF dataset id (e.g. ``locuslab/TOFU``), or a
        local relative path. Null-byte rejected, oversize rejected.
        Containment check is deliberately deferred to the trainer-side
        loader so legitimate HF dataset IDs (which look like file paths
        with a slash) still pass schema-load — mirrors v0.40.5
        ``reward_model`` policy.
        """
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("forget_set / retain_set must be a string")
        if not value:
            return None
        if "\x00" in value:
            raise ValueError(
                "forget_set / retain_set must not contain null bytes"
            )
        if len(value) > 4096:
            raise ValueError(
                "forget_set / retain_set must be <= 4096 chars"
            )
        return value

    @field_validator("video_dir", "tokenized_path")
    @classmethod
    def _validate_v042_optional_path(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("path must be a string")
        if not value:
            return None
        if "\x00" in value:
            raise ValueError("path must not contain null bytes")
        if len(value) > 4096:
            raise ValueError("path must be <= 4096 chars")
        # Schema-level containment via shared `is_under_cwd` (os.path.realpath
        # + commonpath). Rejects arbitrary system paths at config load so a
        # crafted soup.yaml fails fast instead of at first filesystem read.
        from soup_cli.utils.paths import is_under_cwd

        if not is_under_cwd(value):
            raise ValueError(
                "path must stay under the current working directory "
                "(absolute paths outside cwd are rejected at config load)."
            )
        return value

    @field_validator("buffer_size")
    @classmethod
    def _validate_buffer_size_v042(cls, value: Optional[int]) -> Optional[int]:
        from soup_cli.utils.data_pipeline import validate_buffer_size

        return validate_buffer_size(value)

    @field_validator("shards")
    @classmethod
    def _validate_shards_v042(cls, value: Optional[int]) -> Optional[int]:
        from soup_cli.utils.data_pipeline import validate_shards

        return validate_shards(value)

    @field_validator("image_min_pixels", "image_max_pixels")
    @classmethod
    def _validate_image_pixels_v042(cls, value, info):
        from soup_cli.utils.data_pipeline import validate_image_pixels

        return validate_image_pixels(info.field_name, value)

    @field_validator("video_fps")
    @classmethod
    def _validate_video_fps_v042(cls, value: Optional[float]) -> Optional[float]:
        from soup_cli.utils.data_pipeline import validate_video_fps

        return validate_video_fps(value)

    @field_validator("video_maxlen")
    @classmethod
    def _validate_video_maxlen_v042(cls, value: Optional[int]) -> Optional[int]:
        from soup_cli.utils.data_pipeline import validate_video_maxlen

        return validate_video_maxlen(value)

    @field_validator("add_new_tokens", "new_special_tokens")
    @classmethod
    def _validate_new_tokens_v042(
        cls, value: Optional[List[str]]
    ) -> Optional[List[str]]:
        from soup_cli.utils.data_pipeline import validate_new_tokens

        return validate_new_tokens(value)

    @field_validator("prompt_strategy")
    @classmethod
    def _validate_prompt_strategy_v042(cls, value: Optional[str]) -> Optional[str]:
        from soup_cli.utils.data_pipeline import validate_prompt_strategy

        return validate_prompt_strategy(value)

    @field_validator("interleave")
    @classmethod
    def _validate_interleave_v042(cls, value):
        # Shape validation only, independent of `train`. We accept None /
        # str / dict here and reject obvious type errors so a YAML like
        # ``data.interleave: 99`` fails loudly at config load. The full
        # parse (which needs num_datasets = len(data.train)) now happens
        # in SoupConfig._validate_interleave_compat below — num_datasets is
        # a parse-time constant since #443 widened data.train to accept a
        # list.
        if value is None:
            return None
        if isinstance(value, str):
            from soup_cli.utils.data_pipeline import INTERLEAVE_STRATEGIES

            if value not in INTERLEAVE_STRATEGIES:
                raise ValueError(
                    f"interleave must be one of {sorted(INTERLEAVE_STRATEGIES)} "
                    f"or a dict — got {value!r}"
                )
            if value == "probs":
                # Probs requires the dict form so the per-dataset weights are
                # supplied — bare "probs" is meaningless.
                raise ValueError(
                    "interleave='probs' requires a 'probs' list — use "
                    "{strategy: probs, probs: [...]} dict form."
                )
            return value
        if isinstance(value, dict):
            if "strategy" not in value:
                raise ValueError(
                    "interleave dict form must include 'strategy' key"
                )
            return value
        raise ValueError(
            f"interleave must be None, a string, or a dict (got "
            f"{type(value).__name__})"
        )

    @field_validator("chat_template")
    @classmethod
    def _validate_chat_template(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("chat_template must be a string")
        if not value:
            return None
        if "\x00" in value:
            raise ValueError("chat_template must not contain null bytes")
        if len(value) > 65536:
            raise ValueError("chat_template must be <= 64KB")
        # Block Jinja directives that touch the filesystem or load arbitrary
        # modules. Only control-flow + variable interpolation are allowed
        # for raw chat-template strings (v0.36.0 security review fix).
        lower = value.lower()
        for tag in ("{%- include", "{% include", "{%- import", "{% import",
                    "{%- from", "{% from", "{%- macro", "{% macro",
                    "{%- extends", "{% extends"):
            if tag in lower:
                directive = tag.split(None, 1)[-1]
                raise ValueError(
                    f"chat_template may not use Jinja '{directive}' directive — "
                    f"only control-flow and variable interpolation are allowed."
                )
        return value

    @model_validator(mode="after")
    def _validate_loss_mask_exclusivity(self) -> "DataConfig":
        if self.train_on_responses_only and self.train_on_messages_with_train_field:
            raise ValueError(
                "train_on_responses_only and train_on_messages_with_train_field "
                "are mutually exclusive. Disable one. The per-message 'train' "
                "field is opt-in for fine-grained per-message control."
            )
        return self

    @model_validator(mode="after")
    def _validate_mask_history_has_a_mask_to_narrow(self) -> "DataConfig":
        # #761: mask_history narrows the assistant-only loss mask to its LAST
        # span. Without that mask there is nothing to narrow, and the two
        # readings of "mask the history" (train on nothing but the last turn,
        # or train on everything as asked) contradict each other. Refuse at
        # parse naming both fields rather than picking one silently.
        if self.mask_history and not self.train_on_responses_only:
            raise ValueError(
                "data.mask_history requires data.train_on_responses_only: true "
                "— it masks all but the LAST assistant turn, and only the "
                "assistant-only path marks assistant turns. With "
                "train_on_responses_only: false every token trains, including "
                "the history mask_history asks to exclude."
            )
        # train_on_messages_with_train_field needs no clause of its own: it is
        # already mutually exclusive with train_on_responses_only
        # (_validate_loss_mask_exclusivity), so the requirement above refuses
        # that pair transitively. A second clause here would be unreachable.
        return self

    @model_validator(mode="after")
    def _validate_v042_train_on_prompt(self) -> "DataConfig":
        # train_on_prompt is the inverse semantics of train_on_responses_only —
        # both True is contradictory. Match v0.36.0 loss-mask exclusivity policy.
        if self.train_on_prompt and self.train_on_responses_only:
            raise ValueError(
                "train_on_prompt and train_on_responses_only are mutually "
                "exclusive — train_on_prompt opts INTO prompt-token loss, "
                "train_on_responses_only opts OUT. Pick one."
            )
        return self

    @model_validator(mode="after")
    def _validate_v042_image_pixel_range(self) -> "DataConfig":
        if (
            self.image_min_pixels is not None
            and self.image_max_pixels is not None
            and self.image_min_pixels > self.image_max_pixels
        ):
            raise ValueError(
                "image_min_pixels must be <= image_max_pixels"
            )
        return self

    @model_validator(mode="after")
    def _validate_v042_streaming_buffer(self) -> "DataConfig":
        # buffer_size only meaningful when streaming=True — surface the
        # mismatch loudly (mirrors v0.32.0 spike-recovery / loss-watchdog
        # cross-validator policy).
        if self.buffer_size is not None and not self.streaming:
            raise ValueError(
                "buffer_size requires streaming=True (HF datasets only "
                "supports a shuffle buffer in streaming mode)."
            )
        return self

    @model_validator(mode="after")
    def _validate_v042_video_fields(self) -> "DataConfig":
        # Video-only fields must not be set when format != 'video' to avoid
        # silent no-ops (Axolotl-mode footgun this validator prevents).
        video_fields = (
            ("video_fps", self.video_fps),
            ("video_maxlen", self.video_maxlen),
            ("video_dir", self.video_dir),
        )
        any_set = any(v is not None for _, v in video_fields)
        if any_set and self.format not in ("video", "multimodal", "auto"):
            names = [n for n, v in video_fields if v is not None]
            raise ValueError(
                f"video-related fields {names} require format in "
                "{video, multimodal, auto} (got "
                f"{self.format!r})."
            )
        return self

    @model_validator(mode="after")
    def _validate_v042_resize_vocab_requires_tokens(self) -> "DataConfig":
        if self.resize_vocab and not (
            self.add_new_tokens or self.new_special_tokens
        ):
            raise ValueError(
                "resize_vocab=True requires add_new_tokens or "
                "new_special_tokens to be non-empty — otherwise the resize is "
                "a no-op."
            )
        return self

    @model_validator(mode="after")
    def _validate_v042_pre_tokenized_path(self) -> "DataConfig":
        # tokenized_path is meaningful regardless of format (Axolotl `empty`
        # type expects the cache to be the source of truth). But the
        # pre_tokenized format implies the path must be set.
        if self.format == "pre_tokenized":
            if not self.tokenized_path:
                raise ValueError(
                    "format='pre_tokenized' requires data.tokenized_path to point "
                    "at a cache directory produced by `soup data preprocess`."
                )
            conflicts = []
            if self.add_new_tokens:
                conflicts.append("data.add_new_tokens")
            if self.new_special_tokens:
                conflicts.append("data.new_special_tokens")
            if self.prompt_strategy:
                conflicts.append("data.prompt_strategy")
            if conflicts:
                raise ValueError(
                    "format='pre_tokenized' cannot be combined with "
                    + ", ".join(conflicts)
                    + "; soup data preprocess never applies it, so the cached ids "
                    "do not contain it. Remove it, or train from the source format."
                )
        return self

    @field_validator("remove_unused_columns", mode="after")
    @classmethod
    def _ignore_remove_unused_columns_true(cls, value: bool) -> bool:
        """``true`` never took effect: refuse it (#759).

        No trainer reads this field; the trainers that set the HF argument pass
        ``False`` so a custom collator still receives the columns the model's
        ``forward()`` does not name. The declared default used to say ``True``,
        so ``soup autopilot`` wrote ``remove_unused_columns: true`` into every
        config it generated. Refusing that at once would have broken files Soup
        wrote itself, so for one release an explicit ``true`` loaded, was
        ignored, and said so. The release that refuses it is named once, in
        ``config/deprecation.py``; under ``DEPRECATED_VALUE_SEVERITY = "warn"``
        the old behaviour (warn, load ``false``) returns.
        """
        if value:
            from soup_cli.config.deprecation import warn_deprecated_value

            warn_deprecated_value(
                "data.remove_unused_columns: true has no effect and is ignored "
                "(no trainer reads it; the trainers that set it pass false). "
                "Delete the line.",
                refusal=(
                    "data.remove_unused_columns: true never had an effect "
                    "(no trainer reads it; the trainers that set it pass false). "
                    "Delete the line."
                ),
            )
        return False


class AdviseConfig(BaseModel):
    """Pre-flight decision config (v0.54.0 — schema-only).

    Surfaces the `soup advise` knobs through the central config schema so a
    `soup.yaml` can carry persistent advise settings (e.g. a frozen goal
    string + history-log path override). Live consumption is owned by
    ``soup_cli/commands/advise.py``; this field is informational on
    ``SoupConfig`` only.
    """

    goal: Optional[str] = Field(
        default=None,
        max_length=4096,
        description=(
            "Default goal string for `soup advise`. Sharpens task "
            "classification when set."
        ),
    )
    probe: bool = Field(
        default=False,
        description=(
            "Run the 10-minute ROI probe by default when `soup advise` is "
            "invoked through this config. Heuristic stubs in v0.54.0."
        ),
    )
    record: bool = Field(
        default=False,
        description=(
            "Append every verdict from this config to "
            "~/.soup/advise_history.jsonl with accepted=True."
        ),
    )

    @field_validator("goal")
    @classmethod
    def _goal_no_null_byte(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not isinstance(value, str):
            raise TypeError("advise.goal must be a string")
        if "\x00" in value:
            raise ValueError("advise.goal must not contain null bytes")
        return value


class EvalGateConfig(BaseModel):
    """Eval-Gated Training config (v0.26.0 Part B).

    Runs a declarative eval suite at epoch boundaries and halts training
    if any task regresses below ``regression_threshold`` vs the baseline.
    """

    @field_validator("*", mode="before")
    @classmethod
    def _reject_boolean_numeric_inputs(cls, value: Any, info: Any) -> Any:
        return _reject_boolean_numeric_field(cls, info.field_name, value)

    enabled: bool = Field(
        default=False,
        description="Turn the eval gate on",
    )
    suite: Optional[str] = Field(
        default=None,
        description="Path to eval-suite YAML (evals/gate.yaml)",
    )
    every_n_epochs: int = Field(
        default=1, ge=1, le=100,
        description="Run gate every N epochs (1-100)",
    )
    regression_threshold: float = Field(
        default=0.05, ge=0.0, le=1.0,
        description="Max absolute drop vs baseline before regression fires",
    )
    baseline: Optional[str] = Field(
        default=None,
        description="registry://<id> | file path - scores to compare against",
    )
    on_regression: Literal["stop", "warn", "continue"] = Field(
        default="stop",
        description="Action on regression: stop training | warn only | continue",
    )

    @field_validator("baseline")
    @classmethod
    def _refuse_previous_baseline(cls, value: Optional[str]) -> Optional[str]:
        # 'previous' was documented but never implemented: resolve_baseline read
        # it as a file named 'previous' and the gate ran with no baseline (#2523).
        if isinstance(value, str) and value.strip().lower() == "previous":
            raise ValueError(
                "training.eval_gate.baseline: 'previous' is not implemented; "
                "use a path to a baseline results file"
            )
        return value

    @model_validator(mode="after")
    def _require_suite_when_enabled(self) -> "EvalGateConfig":
        if self.enabled and not self.suite:
            raise ValueError(
                "eval_gate.suite is required when eval_gate.enabled=true"
            )
        return self


class ExpertStreamConfig(BaseModel):
    """Bounds and backend for grouped computation of frozen routed experts."""

    model_config = ConfigDict(extra="forbid")
    backend: Literal["sequential", "grouped", "triton", "fused_nf4"] = Field(
        default="grouped", description="Compute backend for the leased expert group.",
    )
    group_width: int = Field(
        default=4, ge=1, le=4, strict=True, description="Maximum experts per lease.",
    )
    weight_budget_bytes: int = Field(
        default=64 * 2**20, ge=1, strict=True, description="Expert weight arena ceiling in bytes.",
    )
    activation_budget_bytes: int = Field(
        default=256 * 2**20, ge=1, strict=True, description="Live expert activations in bytes.",
    )
    call_budget_bytes: int = Field(
        default=64 * 2**20, ge=1, strict=True, description="Projection call ceiling in bytes.",
    )
    cublas_library: Optional[str] = Field(
        default=None, description="Absolute Linux cuBLAS library for CUDA grouped compute.",
    )
    native_rows_max: Literal[16, 128] = Field(
        default=128, description="Native GEMM cutoff for small OLMoE row buckets.",
    )
    native_rows_from: Optional[int] = Field(
        default=481, ge=129, lt=2**31, strict=True,
        description="First large OLMoE row bucket using native GEMM. Null disables that fallback.",
    )

    @field_validator(
        "group_width", "weight_budget_bytes", "activation_budget_bytes", "call_budget_bytes",
        "native_rows_max", "native_rows_from", mode="before",
    )
    @classmethod
    def _validate_integer(cls, value: Any, info: ValidationInfo) -> Any:
        if type(value) is bool:
            raise ValueError(
                f"training.stream_experts.{info.field_name} must be an int, not a bool"
            )
        if type(value) is not int and not (value is None and info.field_name == "native_rows_from"):
            raise ValueError(f"training.stream_experts.{info.field_name} must be an integer")
        return value

    @model_validator(mode="after")
    def _validate_row_policy(self) -> "ExpertStreamConfig":
        if self.backend == "fused_nf4" and (
            self.native_rows_max != 128 or self.native_rows_from is not None
        ):
            raise ValueError(
                "training.stream_experts.backend='fused_nf4' uses native_rows_max=128 "
                "and requires training.stream_experts.native_rows_from=null"
            )
        return self


class StreamPartialRamConfig(BaseModel):
    """Experimental host envelope for ``training.stream_partial_ram``: explicit bytes only."""

    model_config = {"extra": "forbid"}
    limit_bytes: int = Field(
        gt=0, strict=True,
        description="Total host bytes the weights, staging and reservations may account for",
    )
    reserved_bytes: int = Field(
        ge=0, strict=True,
        description=(
            "Reserve host bytes for other consumers and safety headroom. "
            "With training.l2l enabled, Soup reserves the RAM activation window separately. "
            "Otherwise, include activation memory in reserved_bytes."
        ),
    )
    cache_bytes: int = Field(
        ge=0, strict=True,
        description="Allocation cap, in bytes, for the decoder layers kept in RAM",
    )

    @field_validator("*", mode="before")
    @classmethod
    def _reject_boolean_numeric_inputs(cls, value: Any, info: Any) -> Any:
        return _reject_boolean_numeric_field(cls, info.field_name, value)

    @model_validator(mode="after")
    def _check_budget(self) -> "StreamPartialRamConfig":
        from soup_cli.utils.partial_ram_source import PartialRamBudget

        PartialRamBudget(self.limit_bytes, self.reserved_bytes, self.cache_bytes)
        return self


class LoraLayersConfig(BaseModel):
    """Choose which LoRA adapters inside numbered decoder layers can train."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["fixed", "random", "grad", "angular", "lisa", "progressive"] = Field(
        description=(
            "How trainable decoder layers are chosen: fixed (the listed layers), random "
            "(k layers drawn once), grad or angular (top k by probe score), lisa (k layers "
            "re-drawn every interval_steps), or progressive (freeze the bottom layers on a "
            "schedule or by the norm-change rule)."
        ),
    )
    layers: Optional[List[int]] = Field(
        default=None,
        description="Zero-based decoder layer indices to train; required for method='fixed'.",
    )
    k: Optional[int] = Field(
        default=None,
        ge=1,
        description="Decoder layers to train; required for random, grad, angular and lisa.",
    )
    probe_rows: Optional[int] = Field(
        default=None,
        ge=1,
        description="Prepared training rows the grad and angular probes use; unset uses 64.",
    )
    interval_steps: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Optimizer steps between lisa re-draws or progressive rule windows; unset uses 20."
        ),
    )
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        description="Seed of the random generator that draws trainable layers; unset uses 0.",
    )
    freeze_step: Optional[int] = Field(
        default=None, ge=1, description="Scheduled optimizer step after which the bottom freezes."
    )
    freeze_below: Optional[int] = Field(
        default=None, ge=1, le=1024, description="Freeze adapted layer indices below this cutoff."
    )
    freeze_threshold: Optional[float] = Field(
        default=None, gt=0.0, lt=1.0, description="Relative norm change allowed by the rule (0.10)."
    )
    max_freeze_below: Optional[int] = Field(
        default=None, ge=1, le=1024, description="Exclusive layer cutoff cap for the rule."
    )
    freeze_deadline: Optional[int] = Field(
        default=None, ge=1, description="Optimizer step by which the minimum cutoff takes effect."
    )
    min_freeze_below: Optional[int] = Field(
        default=None, ge=1, le=1024, description="Minimum cutoff enforced at freeze_deadline."
    )
    freeze_smoothing: Optional[float] = Field(
        default=None, ge=0.0, lt=1.0, description="EMA decay for the rule (0 disables smoothing)."
    )
    feature_step: Optional[int] = Field(
        default=None, ge=1, strict=True,
        description="Optimizer step at which to record progressive LoRA diagnostics.",
    )
    feature_rows: Optional[int] = Field(
        default=None, ge=1, le=1024, strict=True,
        description="Number of initial training rows for the activation probe (16 by default).",
    )

    @field_validator(
        "k",
        "probe_rows",
        "interval_steps",
        "seed",
        "freeze_step",
        "freeze_below",
        "freeze_threshold",
        "max_freeze_below",
        "freeze_deadline",
        "min_freeze_below",
        "freeze_smoothing",
        "feature_step",
        "feature_rows",
        mode="before",
    )
    @classmethod
    def _reject_boolean_numeric_inputs(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_boolean_numeric_field(cls, info.field_name, value)

    @field_validator("layers", mode="before")
    @classmethod
    def _reject_boolean_layer_indices(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)) and any(isinstance(i, bool) for i in value):
            raise ValueError("layers entries must be ints, not bools")
        return value

    @model_validator(mode="after")
    def _validate_method_fields(self) -> "LoraLayersConfig":
        rule_fields = (
            "freeze_threshold",
            "max_freeze_below",
            "freeze_deadline",
            "min_freeze_below",
            "freeze_smoothing",
        )
        for name in ("freeze_step", "freeze_below", "feature_step", "feature_rows", *rule_fields):
            if getattr(self, name) is not None and self.method != "progressive":
                raise ValueError(
                    f"training.lora_layers: {name} only applies to method 'progressive'"
                )
        if self.method == "progressive":
            if self.k is not None or self.layers is not None:
                raise ValueError(
                    "training.lora_layers: method='progressive' takes neither k nor layers"
                )
            if (self.freeze_step is None) != (self.freeze_below is None):
                raise ValueError("training.lora_layers: freeze_step and freeze_below go together")
            if (self.freeze_deadline is None) != (self.min_freeze_below is None):
                raise ValueError(
                    "training.lora_layers: freeze_deadline and min_freeze_below go together"
                )
            if self.feature_rows is not None and self.feature_step is None:
                raise ValueError("training.lora_layers: feature_rows requires feature_step")
            if self.freeze_step is not None:
                for name in rule_fields:
                    if getattr(self, name) is not None:
                        raise ValueError(
                            f"training.lora_layers: {name} only applies to the progressive rule"
                        )
            if (
                self.min_freeze_below is not None
                and self.max_freeze_below is not None
                and self.min_freeze_below > self.max_freeze_below
            ):
                raise ValueError(
                    "training.lora_layers: min_freeze_below must be at most max_freeze_below"
                )
        elif self.method == "fixed":
            if self.k is not None:
                raise ValueError("training.lora_layers.k only applies to sampled or scored methods")
            if not self.layers or any(index < 0 for index in self.layers):
                raise ValueError("training.lora_layers.method='fixed' requires nonnegative layers")
        else:
            if self.layers is not None:
                raise ValueError("training.lora_layers.layers only applies to fixed")
            if self.k is None:
                raise ValueError(f"training.lora_layers.method={self.method!r} requires k")
        if self.probe_rows is not None and self.method not in ("grad", "angular"):
            raise ValueError("training.lora_layers.probe_rows only applies to grad and angular")
        if self.interval_steps is not None and self.method not in ("lisa", "progressive"):
            raise ValueError(
                "training.lora_layers.interval_steps only applies to lisa or progressive"
            )
        if self.seed is not None and self.method not in ("random", "lisa"):
            raise ValueError("training.lora_layers.seed only applies to random and lisa")
        return self


class TrainingConfig(BaseModel):
    @field_validator("*", mode="before")
    @classmethod
    def _reject_boolean_numeric_inputs(cls, value: Any, info: Any) -> Any:
        return _reject_boolean_numeric_field(
            cls,
            info.field_name,
            value,
            exempt_fields=_TRAINING_NUMERIC_BOOL_VALIDATOR_EXEMPTIONS,
        )

    epochs: int = Field(default=3, ge=1, description="Number of training epochs")
    lr: float = Field(default=2e-5, gt=0, description="Learning rate")
    batch_size: Union[int, Literal["auto"]] = Field(
        default="auto",
        description="Batch size. 'auto' = find max that fits in memory.",
    )

    @field_validator("batch_size")
    @classmethod
    def _validate_batch_size_positive(cls, v: Any) -> Any:
        """Reject 0 and negatives, which parsed happily before v0.73.1.

        `Union[int, Literal["auto"]]` carried no lower bound, so `batch_size: -4`
        loaded and then meant whatever each trainer's arithmetic happened to do
        with it — including the VRAM pre-flight, which multiplies by it.
        """
        if isinstance(v, int) and not isinstance(v, bool) and v < 1:
            raise ValueError(f"training.batch_size must be >= 1 or 'auto'; got {v}")
        return v
    auto_batch_size_strategy: Literal["auto", "static", "probe"] = Field(
        default="auto",
        description=(
            "How to pick the auto batch size: 'static' (fast formula), "
            "'probe' (real OOM try/halve loop), 'auto' (probe on CUDA, "
            "static on CPU). Default 'auto' (v0.36.0)."
        ),
    )
    gradient_accumulation_steps: int = Field(
        default=4,
        ge=1,
        description=(
            "Number of micro-batches whose gradients are summed before each optimizer "
            "update. Effective batch size per device is batch_size * "
            "gradient_accumulation_steps (times the number of GPUs)."
        ),
    )
    # #341 — the general training seed. Before this there was none:
    # `TrainingArguments` took HF's defaults on every run, so two runs of the
    # same config differed only by GPU nondeterminism and "run it again with a
    # different seed" was impossible. Both default to None rather than to 42
    # so the trainer can distinguish "unset" from "explicitly 42" — the
    # multipack FFD sampler's historical seed of 0 has to survive an unset
    # seed, while `TrainingArguments.seed` keeps HF's 42.
    #
    # Upper bound: `transformers.set_seed` feeds the value to
    # `numpy.random.seed`, which rejects anything outside [0, 2**32-1]. Bound
    # it here so a too-large seed is a config error, not a numpy traceback at
    # step 0.
    seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description=(
            "Training seed (weight init of new params, data order, dropout). "
            "Reaches TrainingArguments.seed and the multipack sampler. "
            "Unset = HF's default of 42."
        ),
    )
    data_seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description=(
            "Separate seed for data sampling only (TrainingArguments."
            "data_seed). Set it alongside `seed` to vary data order while "
            "holding initialisation fixed. Unset = follow `seed`."
        ),
    )

    @field_validator("seed", "data_seed", mode="before")
    @classmethod
    def _validate_seed_ints(cls, v: Any) -> Any:
        """#341 — reject bool-as-int (`bool` subclasses `int`, so `seed: true`
        would silently become seed 1). Mirrors the v0.71.34 LISA policy."""
        if isinstance(v, bool):
            raise ValueError(
                "training.seed / training.data_seed must be int, not bool"
            )
        return v

    warmup_ratio: float = Field(
        default=0.03,
        ge=0.0,
        le=0.5,
        description=(
            "Fraction of total training optimizer steps used for linear learning "
            "rate warmup. Resolved over real optimizer steps."
        ),
    )
    weight_decay: float = Field(
        default=0.01,
        ge=0.0,
        description=(
            "Weight decay factor (decoupled, AdamW-style) applied to weights "
            "during optimization; 0 disables it."
        ),
    )
    max_grad_norm: float = Field(
        default=1.0,
        gt=0,
        description="Maximum gradient norm for gradient clipping.",
    )
    lora: LoraConfig = Field(
        default_factory=LoraConfig,
        description="LoRA (Low-Rank Adaptation) adapter architecture and target modules.",
    )
    lora_layers: Optional[LoraLayersConfig] = Field(
        default=None,
        description="Select trainable decoder LoRA adapters in Transformers text SFT.",
    )
    quantization: Literal[
        "4bit",
        "8bit",
        "none",
        "gptq",
        "awq",
        "hqq:1bit",
        "hqq:2bit",
        "hqq:3bit",
        "hqq:4bit",
        "hqq:5bit",
        "hqq:6bit",
        "hqq:8bit",
        "aqlm",
        "eetq",
        "mxfp4",
        "fp8",
        # v0.52.0 Part D — BitNet 1.58-bit (axolotl + onebitllms).
        "bitnet_1.58",
    ] = Field(
        default="4bit",
        description=(
            "Quantization (v0.38.0 — Quant Menu): "
            "4bit (BNB QLoRA), 8bit (BNB), none, "
            "gptq / awq (load pre-quantized checkpoint, train LoRA on top), "
            "hqq:Nbit (HQQ 1-8 bit, N in {1..6, 8}), "
            "aqlm (extreme 2-bit), eetq (8-bit fast), "
            "mxfp4 (MXFP4 pre-quantized base, dequantized on load), "
            "fp8 (load FP8 checkpoint with dequantize-on-load), "
            "bitnet_1.58 (reserved until BitNet trainer routing is available). "
            "A task whose trainer never quantises the base (distill, classifier, "
            "reranker, cross_encoder, prm, moe_lora_routing, unlearn, asr) resolves "
            "an unset value to none, and an explicit value other than none, 4bit "
            "and 8bit included, is refused at load (#795)."
        ),
    )
    gptq_disable_exllama: bool = Field(
        default=True,
        description=(
            "v0.38.0 — disable exllama backend for GPTQ. PEFT requires triton "
            "backend; exllama silently breaks adapter training."
        ),
    )
    bnb_4bit_quant_storage: Optional[
        Literal["uint8", "float16", "bfloat16", "float32"]
    ] = Field(
        default=None,
        description=(
            "v0.38.0 Part G — BNB 4-bit storage dtype. FSDP+QLoRA resolves "
            "this automatically to the effective floating compute dtype; "
            "outside FSDP, None keeps BNB's legacy uint8 default."
        ),
    )
    quantization_aware: Union[bool, Literal["fp8", "quest"]] = Field(
        default=False,
        description=(
            "Quantization-Aware Training. False=off, "
            "True=refused at load (int8 QAT is not implemented, #1222), "
            "'fp8'=FP8 training on H100/B100 (v0.28.0), "
            "'quest'=experimental mixed W4/A4+A16 QuEST route (#674)."
        ),
    )
    fp8_recipe: Literal["tensorwise", "rowwise", "rowwise_with_gw_hp"] = Field(
        default="tensorwise",
        description=(
            "FP8 scaling recipe (only used when quantization_aware='fp8'). "
            "'tensorwise' (fastest, default), 'rowwise' (more accurate, CUTLASS rowwise), "
            "'rowwise_with_gw_hp' (most accurate, grad_weight in high precision). (v0.28.1)."
        ),
    )
    optimizer: str = Field(
        default="adamw_torch",
        description=(
            "Optimizer name (v0.41.0 expanded the allowlist: HF-native, "
            "bnb-8bit, lomo/adalomo, apollo_adamw, grokadamw, "
            "schedule_free). Note: ten names transformers 5.x rejects in "
            "TrainingArguments (e.g. badam, adam_mini, muon, dion, "
            "came_pytorch, ao_adamw_{fp8,4bit,8bit}) are refused at config "
            "load (#1269); adamw_hf and muon still work on backend: mlx. "
            "See soup_cli.utils.optimizer_zoo.SUPPORTED_OPTIMIZERS for the "
            "full list."
        ),
    )
    # v0.41.0 Part B — per-module-pattern LR override.
    lr_groups: Optional[List[Dict[str, Union[str, float]]]] = Field(
        default=None,
        description=(
            "Staged, not applied: a per-module LR override (list of {pattern, lr} "
            "entries or a {pattern: lr} dict, capped at 32) that no optimizer reads, "
            "so setting it is refused at load (#761). (v0.41.0)"
        ),
    )
    # v0.41.0 Part C — LLaMA Pro block expansion.
    expand_layers: Optional[int] = Field(
        default=None, ge=1, le=64,
        description=(
            "LLaMA Pro: append N zero-init transformer blocks and freeze "
            "the original ones, so only the new blocks train. A LoRA rank is "
            "refused with it, since get_peft_model would freeze the new blocks "
            "again (#1326): set lora.r: 0 and quantization: none on task: sft."
        ),
    )
    freeze_trainable_layers: Optional[int] = Field(
        default=None,
        description=(
            "LLaMA Pro: applies only together with expand_layers, must equal "
            "it, and is refused otherwise. It freezes every parameter of the "
            "original model so only the appended blocks train; it does not "
            "select top-N or bottom-N layers. Magnitude capped at 1000. "
            "(v0.41.0)"
        ),
    )
    # v0.41.0 Part C schema / v0.71.12 #84 live — Mixture-of-Depths routing.
    use_mod: bool = Field(
        default=False,
        description=(
            "Enable Mixture-of-Depths selective-token routing (arXiv:2404.02258). "
            "Each decoder layer gets a router that passes only the top-k tokens "
            "(k = floor(seq_len * mod_capacity_factor)) through the block. Applied "
            "on the resident transformers LoRA path for sft and tts (not vision, "
            "audio, layer streaming, LISA, Spectrum, lora.r=0, unsloth, or mlx) "
            "and on transformers pretrain including LISA; refused at config load "
            "anywhere else (#1752). Unsupported architectures warn and skip. "
            "(v0.71.12 #84)"
        ),
    )
    mod_capacity_factor: float = Field(
        default=0.125, gt=0.0, le=1.0,
        description=(
            "Fraction of tokens routed through each block when use_mod=True. "
            "Bounded (0, 1]; default 0.125 (per the MoD paper). (v0.71.12 #84)"
        ),
    )
    # v0.41.0 Part C — Friendly aliases for `quantization` (LF / Axolotl users).
    load_in_8bit: Optional[bool] = Field(
        default=None,
        description=(
            "Friendly alias for quantization='8bit' / 'none'. When True, "
            "rewrites quantization to '8bit' if currently 'none'/'4bit'. "
            "Conflicts with load_in_16bit. On a task whose trainer never "
            "quantises the base (see quantization), true is refused at load "
            "(#795). (v0.41.0)"
        ),
    )
    load_in_16bit: Optional[bool] = Field(
        default=None,
        description=(
            "Friendly alias: when True, sets quantization='none' (full bf16/"
            "fp16 LoRA). Conflicts with load_in_8bit. (v0.41.0)"
        ),
    )
    scheduler: str = Field(default="cosine", description="LR scheduler type")
    save_steps: int = Field(default=100, ge=0, description="Save checkpoint every N steps")
    # #2575 — transformers also saves at the LAST step whenever the strategy is "steps"
    # (its default, which no wrapper overrode), so every run left a checkpoint-N folder
    # and nothing turned that off. The default here keeps that exactly.
    save_strategy: Literal["steps", "epoch", "no"] = Field(
        default="steps",
        description=(
            "When to write intermediate checkpoint-N folders: 'steps' (every save_steps "
            "steps, and once more at the last step; the default), 'epoch' (at the end of "
            "each epoch) or 'no' (never; the final adapter or model is still saved). "
            "Quote it in YAML: an unquoted no is a bool. 'epoch' and 'no' are refused "
            "with a non-default save_steps, on backend: mlx and on task: unlearn. "
            "'epoch' is also refused on task: ppo because its trainer does not emit "
            "epoch-end callbacks (#2575)."
        ),
    )
    logging_steps: int = Field(default=10, ge=1, description="Log metrics every N steps")
    # #1223 — the validation split is evaluated at the end of every epoch by
    # default; this switches to a step schedule. Unset rather than defaulted so
    # "evaluate each epoch" and "evaluate every N steps" stay distinguishable,
    # and so a generation-based task can tell "asked to evaluate" from not.
    eval_steps: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Evaluate the validation split every N optimizer steps (counted "
            "after gradient accumulation, like save_steps). Unset = evaluate "
            "at the end of every epoch. grpo evaluates only when this is set, "
            "because an evaluation there generates completions. (#1223)"
        ),
    )

    @field_validator("eval_steps", mode="before")
    @classmethod
    def _validate_eval_steps(cls, v: Any) -> Any:
        """#1223 — `bool` subclasses `int`, so `eval_steps: true` would
        silently become an evaluation every step."""
        if isinstance(v, bool):
            raise ValueError("training.eval_steps must be an int, not a bool")
        return v

    @field_validator("save_strategy", mode="before")
    @classmethod
    def _validate_save_strategy_type(cls, v: Any) -> Any:
        """#2575 — only a string can name a strategy.

        YAML 1.1 reads an unquoted ``no`` (and ``off``, ``false``) as ``False``, so the
        natural spelling of the third choice arrives as a bool. It is refused, with the
        fix in the message, rather than coerced: a bool says nothing about ``epoch`` or
        ``steps``, and ``save_strategy: true`` must not mean anything.
        """
        if isinstance(v, bool):
            raise ValueError(
                "training.save_strategy must be a string, not a bool: YAML reads an "
                "unquoted no, off or false as a bool. Quote it: save_strategy: \"no\" "
                "(or 'steps' / 'epoch')."
            )
        if not isinstance(v, str):
            raise ValueError(
                "training.save_strategy must be one of 'steps', 'epoch', 'no'; "
                f"got {type(v).__name__}"
            )
        return v

    @model_validator(mode="after")
    def _validate_save_steps_needs_the_steps_strategy(self) -> "TrainingConfig":
        """#2575 — ``save_steps`` only counts under ``save_strategy: steps``.

        A tunable set while its feature is off is refused. "Set" means set to something
        other than the default, not merely present in ``model_fields_set``:
        ``model_dump()`` writes ``save_steps: 100`` for every config, and ``sweep``
        (which rebuilds the config from a dict), the unsloth probe, ``soup rewind`` and the cloud
        hand-off all validate a dump, so a guard on presence alone would refuse its own
        output (the lesson of #321, ``bnb_4bit_use_double_quant``). The one miss is an
        explicit ``save_steps: 100`` beside ``epoch`` / ``no``, which is indistinguishable
        from a dump and harmless: it is the value the default carries and nothing reads it.
        """
        if self.save_strategy == "steps" or "save_steps" not in self.model_fields_set:
            return self
        default = type(self).model_fields["save_steps"].default
        if self.save_steps != default:
            raise ValueError(
                f"training.save_steps is {self.save_steps} but training.save_strategy is "
                f"{self.save_strategy!r}: save_steps only counts under save_strategy: "
                "steps, so it would be ignored. Remove training.save_steps, or set "
                "training.save_strategy: steps."
            )
        return self

    # DPO-specific
    dpo_beta: float = Field(
        default=0.1, gt=0, description="DPO beta — KL penalty coefficient"
    )
    # KTO-specific
    kto_beta: float = Field(
        default=0.1, gt=0, description="KTO beta — KL penalty coefficient"
    )
    # ORPO-specific
    orpo_beta: float = Field(
        default=0.1, gt=0, description="ORPO beta — odds ratio weight"
    )
    # SimPO-specific
    simpo_gamma: float = Field(
        default=0.5, ge=0, description="SimPO gamma — reward margin term"
    )
    cpo_alpha: float = Field(
        default=1.0, gt=0, description="CPO/SimPO alpha — NLL loss weight"
    )
    # IPO-specific (uses DPO trainer with loss_type='ipo')
    ipo_tau: float = Field(
        default=0.1, gt=0, description="IPO tau — regularization strength"
    )
    # BCO-specific (Binary Classifier Optimization, v0.40.0 Part A)
    bco_beta: float = Field(
        default=0.1, gt=0, description="BCO beta — KL penalty coefficient"
    )
    # Unified preference loss dispatcher (v0.40.0 Part B).
    # Set when task='preference'. Legacy task strings ('dpo', 'simpo', ...)
    # remain first-class and are unaffected.
    preference_loss: Optional[Literal["dpo", "simpo", "orpo", "ipo", "bco"]] = Field(
        default=None,
        description=(
            "Preference loss for task='preference'. One of: dpo, simpo, orpo, "
            "ipo, bco. Mutually exclusive with task in {dpo, simpo, orpo, ipo, bco}."
        ),
    )
    # KL-controlled DPO variants (v0.40.0 Part C).
    dpo_beta_schedule: Optional[Literal["linear", "cosine", "exponential"]] = Field(
        default=None,
        description=(
            "Anneal DPO β over training. None = constant β (default). Requires "
            "dpo_beta_end. DPO-family tasks only (dpo, ipo, preference+dpo)."
        ),
    )
    dpo_beta_end: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Target β at the end of training when dpo_beta_schedule is set. "
            "Must be > 0. The starting β is dpo_beta."
        ),
    )
    dpo_ref_regen_epochs: Optional[int] = Field(
        default=None,
        ge=1,
        le=1000,
        description=(
            "Replace the frozen ref adapter with the current active adapter every "
            "N epochs. Copies .default. adapter weights into .ref. under torch.no_grad(). "
            "Requires LoRA (lora.r >= 1); full fine-tuning is not supported."
        ),
    )
    # Multi-objective preference loss (v0.40.0 Part D).
    preference_loss_weights: Optional[dict[str, float]] = Field(
        default=None,
        description=(
            "Weighted blend of preference losses, e.g. {'dpo': 0.7, 'simpo': 0.3}. "
            "Each weight ∈ (0, 1]; weights must sum to 1.0 (±1e-6). All keys "
            "must be members of {dpo, simpo, orpo, ipo, bco}. Requires "
            "task='preference'; mutually exclusive with preference_loss (the "
            "scalar form). Capped at 5 components (the supported set). "
            "A blend that contains bco is refused when the trainer is set up, "
            "because the bco trainer splits each row into unpaired completion "
            "and label rows."
        ),
    )
    # GRPO-specific
    grpo_beta: float = Field(
        default=0.1,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "GRPO beta - KL penalty coefficient (default 0.1). Set to 0 to "
            "disable the KL penalty entirely (KL-free recipes like DAPO and "
            "Dr. GRPO, #1247)."
        ),
    )

    @field_validator("grpo_beta", mode="before")
    @classmethod
    def _validate_grpo_beta_field(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("grpo_beta must not be a boolean")
        if isinstance(v, (int, float)):
            fval = float_with_overflow_check(v, "grpo_beta")
            if math.isnan(fval) or math.isinf(fval):
                raise ValueError("grpo_beta must be finite")
        return v
    num_generations: int = Field(
        default=4, ge=2, description="Number of generations per prompt for GRPO"
    )
    reward_fn: Optional[str] = Field(
        default="accuracy",
        description=(
            "Reward function: 'accuracy', 'format', 'verifiable', 'judge_rank' "
            "(GRPO only, an LLM judge ranks each prompt's completions; see "
            "grpo_judge, #2047), a path to a custom .py file, or a comma-separated "
            "ensemble of the above (e.g. 'accuracy,format') — the comma form is "
            "GRPO-only (v0.71.40)."
        ),
    )
    @field_validator("reward_fn", mode="before")
    @classmethod
    def _validate_reward_fn_field(cls, value: Any) -> Optional[str]:
        """v0.71.40 #311 — shape-only validation (containment enforced at load).

        Accepts a comma-separated spec ("accuracy,format"); rejects null bytes,
        oversize, and empty comma segments so a stray comma fails loud rather
        than silently dropping a reward.
        """
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, str):
            raise ValueError(
                f"reward_fn must be a string, got {type(value).__name__}"
            )
        if "\x00" in value:
            raise ValueError("reward_fn must not contain null bytes")
        if len(value) > 512:
            raise ValueError("reward_fn must be <= 512 chars")
        if not value.strip():
            raise ValueError("reward_fn must not be blank")
        if any(not seg.strip() for seg in value.split(",")):
            raise ValueError(
                "reward_fn has an empty comma segment — remove the stray comma"
            )
        return value

    # RLVR — verifiable reward domain (Part C of v0.25.0)
    verifiable_domain: Optional[Literal["math", "code", "json_schema"]] = Field(
        default=None,
        description=(
            "RLVR verifiable reward domain: math | code | json_schema. "
            "Required when reward_fn='verifiable'."
        ),
    )
    # v0.71.30 — PRM-guided GRPO: use a trained Soup PRM as the per-step
    # reward inside GRPO. ``prm_reward`` names the PRM directory (or HF id);
    # ``prm_aggregate`` folds the per-step scalars into one reward.
    prm_reward: Optional[str] = Field(
        default=None,
        description=(
            "Path (or HF id) to a Soup-trained PRM (task='prm') used as the "
            "GRPO per-step reward (v0.71.30). When set, the PRM replaces "
            "reward_fn. Requires task='grpo', backend='transformers', "
            "modality='text'."
        ),
    )
    prm_aggregate: Literal["min", "prod", "last"] = Field(
        default="min",
        description=(
            "How PRM per-step scores fold into one reward: min (weakest-link, "
            "default) | prod | last. Only meaningful when prm_reward is set. "
            "NOTE: 'prod' assumes per-step scores are bounded in ~[0,1] (a "
            "probability of step-correctness). Soup's PRM head is trained with "
            "unconstrained MSE regression, so 'prod' can blow up / flip sign on "
            "unbounded labels — prefer the default 'min' unless your PRM labels "
            "are calibrated to [0,1]."
        ),
    )

    @field_validator("prm_reward", mode="before")
    @classmethod
    def _validate_prm_reward_field(cls, value: Any) -> Optional[str]:
        """v0.71.30 — shape-only validation (containment enforced at load)."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, str):
            raise ValueError(
                f"prm_reward must be a string path/id, got {type(value).__name__}"
            )
        if not value:
            raise ValueError("prm_reward must not be an empty string")
        if "\x00" in value:
            raise ValueError("prm_reward must not contain null bytes")
        if len(value) > 512:
            raise ValueError("prm_reward must be <= 512 chars")
        return value

    # #2047 — GRPO ``reward_fn: judge_rank``: one LLM-judge call ranks each
    # prompt's completions together. Every field is None by default and refused
    # without judge_rank (SoupConfig._validate_grpo_judge_rank).
    grpo_judge: Optional[str] = Field(
        default=None,
        description=(
            "Judge URL for reward_fn judge_rank (ollama://model | "
            "https://host/model | http://localhost:port/model), the form "
            "online_dpo_judge takes. Required with judge_rank (#2047)."
        ),
    )
    grpo_judge_rubric: Optional[str] = Field(
        default=None,
        description=(
            "Rubric YAML for judge_rank, under the working directory. Only each "
            "criterion's name and description are used: a ranking scores from 0 "
            "to 1, so weights and scale are ignored. Unset = Soup's default "
            "criteria (helpfulness, accuracy, safety)."
        ),
    )
    grpo_judge_max_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=32768,
        description="Judge reply budget per judge_rank call. Unset = 1024.",
    )
    grpo_judge_max_calls: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Cost guard for judge_rank: the run is refused before the model loads "
            "when it could make more judge calls than this ((train rows x epochs + "
            "held-out rows x evaluations) x 2 for the retry). Required with "
            "judge_rank; no default."
        ),
    )
    grpo_judge_max_failure_rate: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "judge_rank stops the run when more than this share of its training "
            "groups got no scores (checked from the 20th group). Unset = 0.2."
        ),
    )

    @field_validator("grpo_judge", mode="before")
    @classmethod
    def _validate_grpo_judge_field(cls, value: Any) -> Optional[str]:
        """#2047 — the judge URL is parsed and checked at load, not after the download.

        ``_parse_judge_url`` refuses an unsupported scheme or a missing model id,
        and ``validate_judge_api_base`` the http-to-a-remote-host and private-IP
        cases, the same checks ``JudgeEvaluator`` runs when it is built.
        """
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, str):
            raise ValueError(
                f"grpo_judge must be a string URL, got {type(value).__name__}"
            )
        if not value.strip():
            raise ValueError("grpo_judge must be a non-empty string")
        if "\x00" in value:
            raise ValueError("grpo_judge must not contain null bytes")
        if len(value) > 512:
            raise ValueError("grpo_judge must be <= 512 chars")
        from soup_cli.eval.gate import _parse_judge_url
        from soup_cli.eval.judge import validate_judge_api_base

        # Their ValueError is reported as it is: Pydantic's location already
        # names training.grpo_judge, so a "grpo_judge: " prefix named it twice.
        _provider, _model, api_base = _parse_judge_url(value)
        validate_judge_api_base(api_base)
        return value

    @field_validator("grpo_judge_rubric", mode="before")
    @classmethod
    def _validate_grpo_judge_rubric_field(cls, value: Any) -> Optional[str]:
        """#2047 — a rubric path stays under the working directory (realpath + commonpath)."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, str):
            raise ValueError(
                f"grpo_judge_rubric must be a string path, got {type(value).__name__}"
            )
        if not value.strip():
            raise ValueError("grpo_judge_rubric must be a non-empty string")
        if "\x00" in value:
            raise ValueError("grpo_judge_rubric must not contain null bytes")
        if len(value) > 4096:
            raise ValueError("grpo_judge_rubric must be <= 4096 chars")
        from soup_cli.utils.paths import is_under_cwd

        if not is_under_cwd(value):
            raise ValueError(
                f"grpo_judge_rubric {value!r} is not under the working directory"
            )
        return value

    @field_validator(
        "grpo_judge_max_tokens", "grpo_judge_max_calls", "grpo_judge_max_failure_rate",
        mode="before",
    )
    @classmethod
    def _validate_grpo_judge_numbers(cls, value: Any, info: Any) -> Any:
        """#2047 — a boolean is not a count or a rate (NaN is refused by the bounds)."""
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must not be a boolean")
        return value

    # v0.71.31 — Online DPO (task='online_dpo'): on-policy generation judged by
    # a pairwise judge (online_dpo_judge URL) OR a reward_model. beta reuses
    # dpo_beta; loss_type + max_new_tokens map to OnlineDPOConfig.
    online_dpo_judge: Optional[str] = Field(
        default=None,
        description=(
            "Judge URL (ollama://model | https://... | http://localhost) for "
            "task='online_dpo'. Mutually exclusive with reward_model."
        ),
    )
    online_dpo_loss_type: Literal["sigmoid", "ipo"] = Field(
        default="sigmoid",
        description="Online DPO loss type (maps to OnlineDPOConfig.loss_type).",
    )
    online_dpo_max_new_tokens: int = Field(
        default=64,
        ge=1,
        le=4096,
        description="Max new tokens generated per online-DPO step.",
    )

    @field_validator("online_dpo_judge", mode="before")
    @classmethod
    def _validate_online_dpo_judge_field(cls, value: Any) -> Optional[str]:
        """v0.71.31 — shape validation; the full SSRF policy runs at trainer setup.

        A private / link-local / reserved IP literal in an http(s) judge URL is
        refused here as well, so a shared soup.yaml naming one fails at load
        instead of after the model download.
        """
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, str):
            raise ValueError(
                f"online_dpo_judge must be a string URL, got {type(value).__name__}"
            )
        if not value.strip():
            raise ValueError("online_dpo_judge must be a non-empty string")
        if "\x00" in value:
            raise ValueError("online_dpo_judge must not contain null bytes")
        if len(value) > 512:
            raise ValueError("online_dpo_judge must be <= 512 chars")
        from urllib.parse import urlparse

        from soup_cli.utils.net_guard import refuse_private_ip_literal

        try:
            parsed = urlparse(value)
        except ValueError as exc:
            raise ValueError("online_dpo_judge is not a valid URL") from exc
        if parsed.scheme in ("http", "https"):
            refuse_private_ip_literal(parsed.hostname, label="online_dpo_judge")
        return value

    # v0.71.32 — ASR (Whisper) fine-tuning knobs.
    asr_language: Optional[str] = Field(
        default=None,
        description=(
            "Target language for task='asr' (Whisper), e.g. 'en' or 'spanish'. "
            "Sets the forced decoder prompt; None uses the model default / "
            "language detection."
        ),
    )
    asr_task: Literal["transcribe", "translate"] = Field(
        default="transcribe",
        description=(
            "Whisper decoding objective for task='asr': 'transcribe' (same "
            "language) or 'translate' (to English)."
        ),
    )
    asr_lora: bool = Field(
        default=False,
        description=(
            "Opt-in LoRA for task='asr' (adapts q/v attention projections). "
            "Default False = full fine-tune (tiny Whisper fits a 4 GB GPU). "
            "Mirrors classifier_lora — the standard training.lora block still "
            "supplies r/alpha/dropout when enabled."
        ),
    )

    @field_validator("asr_language", mode="before")
    @classmethod
    def _validate_asr_language_field(cls, value: Any) -> Optional[str]:
        """v0.71.32 — shape-only validation of the ASR language code."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, str):
            raise ValueError(
                f"asr_language must be a string, got {type(value).__name__}"
            )
        if not value.strip():
            raise ValueError("asr_language must be a non-empty string")
        if "\x00" in value:
            raise ValueError("asr_language must not contain null bytes")
        if len(value) > 32:
            raise ValueError("asr_language must be <= 32 chars")
        return value

    # v0.50.0 Part A — GRPO objective variants (unsloth + axolotl parity).
    # The trainer applies the variant losses (trainer/grpo.py).
    grpo_variant: Optional[Literal[
        "standard", "gspo", "dapo", "dr_grpo", "bnpo", "two_sided", "rft"
    ]] = Field(
        default=None,
        description=(
            "GRPO objective variant: standard | gspo | dapo | dr_grpo | "
            "bnpo | two_sided | rft. Defaults to None (legacy GRPO). "
            "Requires task='grpo'; the selected loss is installed by the "
            "GRPO trainer."
        ),
    )
    grpo_delta: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description=(
            "Symmetric clipping radius for grpo_variant='two_sided' (required) "
            "or grpo_variant='gspo' (optional sequence clipping radius, "
            "defaults to 0.2). Rejected for all other variants."
        ),
    )
    grpo_fp16: bool = Field(
        default=False,
        description=(
            "Force FP16 mixed precision for GRPO/RL (unsloth parity). "
            "On CUDA, the GRPO trainer forwards fp16=True and bf16=False; "
            "on non-CUDA devices this flag does not enable FP16."
        ),
    )
    # v0.50.0 Part B — Long-context + memory-efficient RL
    long_context_grpo: bool = Field(
        default=False,
        description=(
            "Enable long-context GRPO (unsloth: 380K B200 / 110K H100). "
            "Compatibility validation only: no trainer consumes this flag "
            "yet. Requires task='grpo' on a non-mlx backend and "
            "use_ring_attention=False."
        ),
    )
    vllm_sleep_mode: bool = Field(
        default=False,
        description=(
            "vLLM sleep/standby between rollouts. Has no effect in this "
            "version: GRPO does not use a vLLM server for rollouts, so there "
            "is no engine to put to sleep. Refused at load as of v0.78.0 when set "
            "to true."
        ),
    )
    # v0.50.0 Part C — Multi-turn agent rollout backend (live v0.71.21 #125)
    rollout_backend: Optional[Literal[
        "art", "ruler", "nemo_gym", "openenv"
    ]] = Field(
        default=None,
        description=(
            "Multi-turn agent rollout backend (unsloth / axolotl parity): "
            "art (OpenPipe ART) / ruler / nemo_gym / openenv. "
            "Requires task='grpo'. openenv runs live (v0.71.21 #125) via "
            "training.rollout_func; art/ruler/nemo_gym are lazy-import "
            "gated."
        ),
    )
    # v0.71.21 #125 — user-supplied OpenEnv rollout callable.
    rollout_func: Optional[str] = Field(
        default=None,
        description=(
            "OpenEnv rollout function as 'module.path:function_name' "
            "(v0.71.21 #125). Requires rollout_backend='openenv'. The "
            "callable receives the seed prompts list and returns rollout "
            "rows ({'prompt': str|messages, 'answer'?: str}) that replace "
            "the GRPO prompt dataset. Trusted-input policy: names "
            "operator-controlled code (mirrors data.prompt_strategy)."
        ),
    )

    @field_validator("rollout_func", mode="before")
    @classmethod
    def _validate_rollout_func_field(cls, value):
        """v0.71.21 #125 — module:fn shape validation at config load."""
        from soup_cli.utils.agent_rollout import validate_rollout_func

        return validate_rollout_func(value)
    # v0.50.0 Part D — GRPO stability / efficiency knobs (axolotl + unsloth).
    # The trainer wires these as callbacks (trainer/grpo.py).
    ref_model_ema_alpha: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description=(
            "Exponential moving average coefficient for ref-model sync "
            "(policy → reference). Must be in (0, 1]. None = disabled. "
            "Axolotl parity."
        ),
    )
    replay_buffer_size: Optional[int] = Field(
        default=None,
        ge=1,
        le=1_000_000,
        description=(
            "Bounded replay buffer size for GRPO rollouts. None = disabled. "
            "Axolotl parity."
        ),
    )
    async_grpo_prefetch: bool = Field(
        default=False,
        description=(
            "Overlap rollout + train via async prefetch (axolotl). "
            "Requires backend in {transformers, unsloth}."
        ),
    )
    tis_threshold: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=100.0,
        description=(
            "Truncated importance sampling threshold (unsloth, axolotl). "
            "Must be in (0, 100]. None = disabled."
        ),
    )
    mask_truncated_completions: bool = Field(
        default=False,
        description=(
            "Mask out truncated completions when computing the policy "
            "gradient (paired with tis_threshold). Unsloth + axolotl parity."
        ),
    )
    defer_rerolling: bool = Field(
        default=False,
        description=(
            "Defer re-rolling identical prompts across optimisation steps "
            "(axolotl). Saves rollouts on repeat prompts."
        ),
    )
    skip_zero_advantage: bool = Field(
        default=False,
        description=(
            "Skip backward pass on samples whose advantage is exactly zero "
            "(axolotl). Avoids wasted compute on no-signal samples."
        ),
    )
    off_policy_mask_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Off-policy mask threshold for token/sequence gating (axolotl). "
            "Must be in [0, 1]. None = disabled."
        ),
    )
    # v0.50.0 Part E — Vision-RL opt-in flag
    vision_grpo: bool = Field(
        default=False,
        description=(
            "Enable Vision RL / VLM RL — extends GRPO/PPO to vision "
            "modality (Qwen2-VL / Pixtral / InternVL). Requires "
            "modality='vision', task in {grpo, ppo}, backend in "
            "{transformers, unsloth}. Compatibility validation is available, "
            "but no trainer consumes this flag yet."
        ),
    )
    # v0.51.0 Part E — alternative model hubs (ModelScope / Modelers)
    hub: Literal["hf", "modelscope", "modelers"] = Field(
        default="hf",
        description=(
            "Training-time model-download hub. 'hf' (default), 'modelscope' "
            "(China-hosted; mirrors most Llama/Qwen/etc.), 'modelers' "
            "(Openmind hub). `soup push --hub` selects its upload destination "
            "independently of this field."
        ),
    )

    # ---- v0.52.0 — Modality II (schema-only; live wiring in v0.52.1) ----
    # Part A — TTS
    tts_family: Optional[Literal[
        "orpheus", "sesame_csm", "llasa", "spark", "oute"
    ]] = Field(
        default=None,
        description=(
            "TTS model family — required when task='tts'. "
            "orpheus, llasa, spark and oute use codec-string SFT; sesame_csm uses "
            "a native multimodal trainer with raw audio and 32 parallel Mimi codebooks."
        ),
    )
    tts_emotion: Optional[str] = Field(
        default=None,
        description=(
            "Optional emotion tag for emotion-conditioned families "
            "(Orpheus / Oute). Allowlisted per-family. (v0.52.0)"
        ),
    )
    # Part B — classifier / reranker / cross_encoder
    num_labels: Optional[int] = Field(
        default=None, ge=1, le=1024,
        description=(
            "Number of output labels for task in (classifier, reranker, "
            "cross_encoder). Required when task is one of those. (v0.52.0)"
        ),
    )
    classifier_kind: Optional[Literal["single_label", "multi_label"]] = Field(
        default=None,
        description=(
            "Sequence-classification head kind: single_label (default for "
            "task='classifier') or multi_label. (v0.52.0)"
        ),
    )
    label_names: Optional[List[str]] = Field(
        default=None,
        description=(
            "Optional human-readable label names. Length must match "
            "num_labels. Capped at 1024 entries. (v0.52.0)"
        ),
    )
    # MoLE per-token adapter routing (v0.67.0 schema / v0.71.12 #222 live)
    mole_task_adapters: Optional[List[str]] = Field(
        default=None,
        description=(
            "Paths (HF ids or local dirs) to the N pre-trained task LoRA "
            "adapters routed over by the MoLE gate. Required when "
            "task='moe_lora_routing'; 2-64 entries, deduplicated. The base "
            "model + every task adapter stay frozen — only the gate trains. "
            "(v0.71.12 #222)"
        ),
    )
    mole_top_k: Optional[int] = Field(
        default=None,
        description=(
            "Number of task adapters each token is routed to (sparse top-k "
            "dispatch). Defaults to num_task_adapters (dense) when unset. "
            "1 <= top_k <= len(mole_task_adapters). (v0.71.12 #222)"
        ),
    )
    mole_temperature: Optional[float] = Field(
        default=None,
        description=(
            "Softmax temperature for the MoLE router (default 1.0). "
            "(1e-6, 100.0]. (v0.71.12 #222)"
        ),
    )
    # Part C — knowledge distillation
    teacher_model: Optional[str] = Field(
        default=None,
        description=(
            "Teacher model HF id or local path — required when task='distill'. "
            "Loaded frozen by the distillation trainer. Null-byte rejected, "
            "capped at 512 chars."
        ),
    )
    distill_divergence: Optional[Literal[
        "forward_kl", "reverse_kl", "js"
    ]] = Field(
        default=None,
        description=(
            "Divergence used for distillation loss. 'kl' is an alias for "
            "'forward_kl' (canonical form). (v0.52.0)"
        ),
    )
    distill_temperature: Optional[float] = Field(
        default=None,
        description=(
            "Softmax temperature applied to teacher and student logits "
            "before the divergence. Bounded [0.05, 100.0]. (v0.52.0)"
        ),
    )
    distill_mode: Literal["token", "sequence"] = Field(
        default="token",
        description=(
            "Distillation mode. 'token' (default, v0.53.2) = column-aligned "
            "logit KL — requires a shared tokenizer (or set uld_strategy for "
            "the cross-tokenizer logit path). 'sequence' (v0.71.12) = "
            "sequence-level KD: the teacher GENERATES a completion per prompt "
            "and the student does plain CE on the re-tokenised output, which "
            "works across ANY tokenizer pair (e.g. Llama-3 student / Qwen-2 "
            "teacher)."
        ),
    )
    distill_chunk_size: Optional[int] = Field(
        default=None,
        description=(
            "Token chunk size for evaluating the distillation divergence kernel. "
            "Chunks the active supervised tokens to reduce peak memory retention. "
            "Unset (None) processes all tokens in a single chunk. (#722)"
        ),
    )
    distill_checkpoint: bool = Field(
        default=False,
        description=(
            "Enable non-reentrant activation checkpointing per token chunk during "
            "distillation divergence computation to minimize autograd retained "
            "memory. (#722)"
        ),
    )
    # v0.71.12 #146 — opt-in LoRA / PEFT path for classifier-family tasks.
    classifier_lora: bool = Field(
        default=False,
        description=(
            "Wrap the sequence-classification head with LoRA (task_type="
            "'SEQ_CLS') instead of full fine-tuning. Opt-in (default False "
            "preserves the v0.53.2 full-finetune behaviour). Reuses the "
            "training.lora block (r / alpha / dropout / target_modules). "
            "Only honored for task in (classifier, reranker, cross_encoder). "
            "(v0.71.12 #146)"
        ),
    )
    # Part E — EBFT + GDPO. ebft_variant is refused at config load until the
    # intended EBFT objective is implemented (#1230); see _refuse_ebft_variant.
    ebft_variant: Optional[Literal["structured", "strided"]] = Field(
        default=None,
        description=(
            "Refused at config load (#1230): EBFT is not yet a distinct "
            "objective. The added term had no causal shift, so it rewarded "
            "copying the input token, and shifted it duplicates the "
            "cross-entropy."
        ),
    )
    ebft_temperature: Optional[float] = Field(
        default=None,
        description=(
            "Sampling temperature for EBFT energy proxy. Bounded "
            "[1e-4, 100.0]. Only applies with ebft_variant, which is refused "
            "at config load (#1230). (v0.52.0)"
        ),
    )
    gdpo_variant: Optional[Literal[
        "standard", "length_normalized", "margin"
    ]] = Field(
        default=None,
        description=(
            "Refused at config load (#1309): supported TRL versions lack the "
            "DPO loss hook. Remove this field; use plain task: dpo for standard, "
            "or task: simpo as the nearest (not identical) length-normalized objective."
        ),
    )
    # Part F — MoE expert quantization + router-only training
    moe_expert_quant: Optional[Literal["nf4", "int8_rowwise"]] = Field(
        default=None,
        description=(
            "Per-expert quantization for fused-MoE Linear blocks. "
            "Requires moe_lora=true. (v0.52.0)"
        ),
    )
    train_router_only: bool = Field(
        default=False,
        description=(
            "Freeze every expert + train only the gating router (unsloth "
            "MoE recipe). Requires moe_lora=true. (v0.52.0)"
        ),
    )
    # Part G — gpt-oss reasoning effort + EOT control
    reasoning_effort: Optional[Literal["low", "medium", "high"]] = Field(
        default=None,
        description=(
            "gpt-oss train-time reasoning effort level. Injected as a prompt "
            "prefix by the SFT data formatter; task sft, tts or distill only."
        ),
    )
    train_on_eot: bool = Field(
        default=False,
        description=(
            "Include explicit EOT / EOS control tokens in the SFT loss "
            "(axolotl ``train_on_eot``). Default False matches HF Trainer "
            "convention. Applied by the SFT data formatter; task sft, tts or "
            "distill only. (v0.52.0)"
        ),
    )
    # ---- v0.53.0 Quant Menu II — UD GGUFs + KV cache + NVFP4 ---------------
    # Part C — KV cache types (recorded for round-trip; serve uses its own flag).
    kv_cache_type: Optional[Literal["q8_0", "bf16", "f16", "fp8"]] = Field(
        default=None,
        description=(
            "KV-cache element type for inference (q8_0 / bf16 / f16 / fp8). "
            "Recorded in soup.yaml only: neither soup train nor soup serve reads "
            "this key (fp8 is refused with backend: mlx). To apply a type, pass "
            "soup serve --kv-cache-type <type> (transformers backend)."
        ),
    )
    # Part D — Train-time advanced precision.
    fp8_attention: bool = Field(
        default=False,
        description=(
            "Extend the v0.28.0 FP8 menu to FP8 attention "
            "(axolotl-parity flag). Requires quantization_aware='fp8'. "
            "DPO-family, GRPO/PPO, pre-training, reward-model, and embedding "
            "wrappers route it through the shared advanced-precision setup; "
            "the default SFT path does not consume it."
        ),
    )
    nvfp4: bool = Field(
        default=False,
        description=(
            "NVFP4 training, SM 10.0 / 10.3 only (unsloth + axolotl). DPO-family, "
            "GRPO/PPO, pre-training, reward-model, and embedding wrappers "
            "route it through torchao conversion; the default SFT path does "
            "not consume it."
        ),
    )
    unsloth_bnb_4bit: bool = Field(
        default=False,
        description=(
            "Promote Unsloth Dynamic 4-bit from 'inferable' to a native flag. "
            "Requires backend='unsloth' and quantization='4bit'. (v0.53.0)"
        ),
    )
    # Part E — LF / Axolotl parity.
    bnb_4bit_use_double_quant: Optional[bool] = Field(
        # #321 — tri-state so an unset flag round-trips cleanly. Every 4-bit load
        # path has always double-quantized, so `None` (unset) means "use the
        # shipped default", which each 4-bit consumer resolves to True. A literal
        # `default=True` here would make `model_dump()` emit the key on EVERY
        # config, so re-validating a dumped non-4bit config (train.py replay,
        # sweep round-trips, the 21 bundled recipes) would trip the footgun below.
        # With `None` the footgun fires only on an explicit `true`. Only
        # meaningful when quantization='4bit'.
        default=None,
        description=(
            "Apply BNB 4-bit double-quantization (LF / Axolotl parity). "
            "Unset means the shipped default (on, to match every 4-bit load "
            "path); set false to disable it. Only meaningful when "
            "quantization='4bit'. (v0.53.0)"
        ),
    )

    @property
    def double_quant_on(self) -> bool:
        """Resolve the tri-state ``bnb_4bit_use_double_quant`` for the 4-bit load
        paths: unset (``None``) uses the shipped default (double-quantize), so
        every consumer that builds a ``BitsAndBytesConfig`` reads a real bool and
        stays in agreement (#321)."""
        return self.bnb_4bit_use_double_quant is not False

    embed_on_host: bool = Field(
        default=False,
        description=(
            "Keep an untied, frozen input embedding in host memory and transfer only looked-up "
            "rows to the GPU. Supports resident text SFT with transformers and 4bit/8bit."
        ),
    )
    llm_int8: bool = Field(
        default=False,
        description=(
            "Explicit 8-bit LLM.int8 alias for quantization='8bit'. "
            "When True, requires quantization='8bit'. (v0.53.0)"
        ),
    )
    quantize_ref_model: bool = Field(
        default=False,
        description=(
            "Apply the same Quant Menu config to the reference model "
            "(DPO/IPO/SimPO/ORPO/BCO ref model) — extends v0.40.5. (v0.53.0)"
        ),
    )
    quantize_reward_model: bool = Field(
        default=False,
        description=(
            "Apply the same Quant Menu config to the reward model "
            "(PPO/reward_model task) — extends v0.40.5. (v0.53.0)"
        ),
    )

    # ---- v0.70.0 Part F — Echo-trap detector -----------------------------
    echo_trap_enabled: bool = Field(
        default=False,
        description=(
            "Enable RAGEN-style echo-trap detection during multi-turn "
            "agent RL. Requires task in {'grpo', 'ppo'} on a non-mlx "
            "backend; installs the shared RL signal callback."
        ),
    )
    echo_trap_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description=(
            "Threshold on the aggregate echo signal. Above this = TRAP. "
            "Bounded [0.0, 1.0]. (v0.70.0)"
        ),
    )
    echo_trap_halt: bool = Field(
        default=False,
        description=(
            "Auto-halt training on TRAP verdict. Requires "
            "echo_trap_enabled=True. (v0.70.0)"
        ),
    )
    echo_trap_tokenizer_aware: bool = Field(
        default=False,
        description=(
            "Use tokenizer-id n-grams for echo-trap scoring instead of "
            "whitespace tokens. More sensitive to subword repetition but "
            "bound to the active tokenizer vocabulary. Requires "
            "echo_trap_enabled=True. (v0.70.x)"
        ),
    )

    # ---- v0.70.0 Part D — Mid-epoch RL checkpoint ------------------------
    rl_checkpoint_save_every_steps: Optional[int] = Field(
        default=None,
        ge=1,
        le=10_000_000,
        description=(
            "Save an RL-aware mid-epoch checkpoint every N steps. None "
            "= use HF Trainer's per-epoch checkpoint only. Requires "
            "task in {'grpo', 'ppo'}; the callback persists the policy "
            "adapter, optional optimizer state, and a manifest."
        ),
    )
    rl_checkpoint_keep_last: int = Field(
        default=3,
        ge=1,
        le=100,
        description=(
            "Number of recent RL checkpoints to retain. Older ones are "
            "pruned at write time. (v0.70.0)"
        ),
    )
    rl_checkpoint_include_optimizer: bool = Field(
        default=True,
        description=(
            "Include AdamW / Lion optimizer state in the mid-epoch RL "
            "checkpoint. (v0.70.0)"
        ),
    )
    rl_checkpoint_include_ref_model: bool = Field(
        default=False,
        description=(
            "Not saved yet (#808): the RL checkpoint holds no reference "
            "model state whatever this says, and its manifest reports "
            "has_ref_model: false. (v0.70.0)"
        ),
    )
    rl_checkpoint_include_rollout_buffer: bool = Field(
        default=False,
        description=(
            "Not saved yet (#808): the RL checkpoint holds no rollout or "
            "replay buffer whatever this says, and its manifest reports "
            "has_rollout_buffer: false. (v0.70.0)"
        ),
    )

    # ---- v0.70.0 Part C — MiniLLM reverse-KL on-policy distillation -------
    # Bundles teacher-mixed sampling + length-norm + pretrain anchor.
    # Schema-only; live callback wired in v0.70.1.
    minillm_enabled: bool = Field(
        default=False,
        description=(
            "Enable MiniLLM-style on-policy distillation (Gu et al. 2024). "
            "Requires task='distill' on a non-mlx backend; installs the "
            "teacher-mixed sampling and reverse-KL loss path."
        ),
    )
    minillm_teacher_mix_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Teacher mixture used by MiniLLM. Offline "
            "(minillm_on_policy=false): weight of the teacher distribution "
            "in the reverse-KL target "
            "(ratio * teacher + (1 - ratio) * stopgrad(student)). 0.0 is "
            "rejected when MiniLLM is enabled because the teacher then has "
            "zero weight. On-policy: probability of sampling from the "
            "teacher at rollout time; 0.0 = student-only sampling, and the "
            "loss is still KL(student || teacher). Typical range 0.2-0.5. "
            "(v0.70.0; offline zero rejected in #692)"
        ),
    )
    minillm_length_normalize: bool = Field(
        default=True,
        description=(
            "Length-normalise the rollout log-probability before the "
            "reverse-KL term. Prevents long completions from dominating "
            "the gradient. (v0.70.0)"
        ),
    )
    minillm_pretrain_anchor_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Weight on the pretrain-loss anchor term (SFT on a small "
            "pretrain corpus). Prevents drift away from coherent "
            "language. Requires minillm_pretrain_anchor_path when > 0. "
            "(v0.70.0)"
        ),
    )
    minillm_pretrain_anchor_path: Optional[str] = Field(
        default=None,
        description=(
            "Path to the pretrain JSONL used by the anchor term. "
            "Required when minillm_pretrain_anchor_weight > 0. "
            "Null-byte rejected; capped at 4096 chars. (v0.70.0)"
        ),
    )
    minillm_on_policy: bool = Field(
        default=False,
        description=(
            "Use the TRUE on-policy MiniLLM teacher-mixed rollout (Gu et al. "
            "2024 §3.1): sample a fresh autoregressive rollout per step "
            "(per-token teacher/student mix) then compute length-normalised "
            "reverse-KL on it. Default off = the cheap offline distribution "
            "blend. Requires minillm_enabled=True. (v0.71.18 #257)"
        ),
    )
    minillm_rollout_length: Optional[int] = Field(
        default=None,
        ge=1,
        le=512,
        description=(
            "On-policy rollout length (number of generated tokens per step). "
            "When None the distill trainer auto-derives min(max_length, 32) "
            "for the consumer-GPU budget. The autoregressive loop re-forwards "
            "the full growing prefix each step (~O(L^2) graph), so keep this "
            "small. Requires minillm_on_policy=True. (v0.71.18 #257)"
        ),
    )

    # ---- v0.70.0 Part B — Cross-tokenizer ULD ----------------------------
    # Universal Logit Distillation (Boizard et al. 2024). Schema-only;
    # live projection module wired in v0.70.1.
    uld_strategy: Optional[
        Literal["wasserstein", "topk_align", "wasserstein_aligned"]
    ] = Field(
        default=None,
        description=(
            "Cross-tokenizer distillation strategy: 'wasserstein' "
            "(no alignment needed), 'topk_align' (requires uld_top_k), or "
            "'wasserstein_aligned' (token-sequence alignment for fully "
            "disjoint tokenizers, v0.71.18 #258). Requires task='distill' on "
            "a non-mlx backend."
        ),
    )
    uld_top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=262144,
        description=(
            "Top-K teacher logits to align (uld_strategy='topk_align' "
            "only). Bounded [1, 262144] to cap pathological vocabs. "
            "(v0.70.0)"
        ),
    )
    # ---- v0.70.0 Part A — Reward-hacking detector ------------------------
    # Schema-only release; live HF Trainer callback wired in v0.70.1.
    reward_hack_detector: Optional[Literal["info_rm", "rm_ensemble"]] = Field(
        default=None,
        description=(
            "Reward-hacking detector for GRPO/PPO. 'info_rm' tracks "
            "InfoRM cluster-separation across training; 'rm_ensemble' "
            "tracks pairwise variance across an RM ensemble. Requires "
            "task in {'grpo', 'ppo'} on a non-mlx backend; installs the "
            "shared reward-signal callback."
        ),
    )
    reward_hack_halt: bool = Field(
        default=False,
        description=(
            "Auto-halt training on HACK verdict (drop_pct >= 30% in "
            "cluster separation). Requires reward_hack_detector to be "
            "set. (v0.70.0)"
        ),
    )

    # ---- v0.71.26 — Closed-loop reward-hacking auto-mitigation -----------
    reward_hack_mitigation: Literal[
        "off", "log_only", "kl_control", "pid_lagrangian"
    ] = Field(
        default="off",
        description=(
            "Closed-loop reward-hacking mitigation mode (v0.71.26). 'off' = "
            "no mitigation; 'log_only' = instrument + append a mitigation "
            "log without touching training; 'kl_control' = reversible "
            "bang-bang KL/β controller; 'pid_lagrangian' = PID-Lagrangian "
            "controller + rollback escalation ladder. Any non-'off' mode "
            "requires reward_hack_detector (the signal source) and task in "
            "{'grpo', 'ppo'} on a non-mlx backend."
        ),
    )
    reward_hack_beta_floor: float = Field(
        default=0.02,
        gt=0.0,
        description=(
            "v0.71.26 — lower β/kl_coef bound for the mitigation controller. "
            "Must be > 0 (β=0 gates off the ref-log-prob path at generation)."
        ),
    )
    reward_hack_beta_ceil: float = Field(
        default=1.0,
        gt=0.0,
        le=1000.0,
        description=(
            "v0.71.26 — upper β/kl_coef bound for the mitigation controller. "
            "Must be > reward_hack_beta_floor."
        ),
    )
    reward_hack_trip_band: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description=(
            "v0.71.26 — hacking drop_pct at/above which the controller wants "
            "to RAISE β. Must be > reward_hack_release_band."
        ),
    )
    reward_hack_release_band: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description=(
            "v0.71.26 — hacking drop_pct at/below which the controller wants "
            "to RELAX β. Must be < reward_hack_trip_band."
        ),
    )
    reward_hack_dwell_steps: int = Field(
        default=2,
        ge=1,
        le=100_000,
        description=(
            "v0.71.26 — consecutive trip-band steps required before the "
            "controller raises β (hysteresis)."
        ),
    )
    reward_hack_release_patience: int = Field(
        default=3,
        ge=1,
        le=100_000,
        description=(
            "v0.71.26 — consecutive release-band steps required before the "
            "controller relaxes β."
        ),
    )
    reward_hack_kl_gain: float = Field(
        default=1.5,
        gt=1.0,
        le=100.0,
        description=(
            "v0.71.26 — multiplicative β step per trip (>1). β is multiplied "
            "on trip / divided on release, clamped to [floor, ceil]."
        ),
    )
    reward_hack_signals: List[str] = Field(
        default_factory=lambda: ["info_rm"],
        max_length=4,
        description=(
            "v0.71.26 — signals combined into the controller's multi-signal "
            "vote. Allowlist (max 4): info_rm, rm_ensemble, length_trend, "
            "repetition."
        ),
    )
    # ---- v0.71.26 Stage 2 — PID-Lagrangian controller + rollback ---------
    reward_hack_pid_kp: float = Field(
        default=0.5,
        ge=0.0,
        le=1000.0,
        description="v0.71.26 — PID proportional gain (pid_lagrangian mode).",
    )
    reward_hack_pid_ki: float = Field(
        default=0.1,
        ge=0.0,
        le=1000.0,
        description="v0.71.26 — PID integral gain (pid_lagrangian mode).",
    )
    reward_hack_pid_kd: float = Field(
        default=0.05,
        ge=0.0,
        le=1000.0,
        description="v0.71.26 — PID derivative gain (pid_lagrangian mode).",
    )
    reward_hack_signal_target: float = Field(
        default=0.15,
        ge=0.0,
        lt=1.0,
        description=(
            "v0.71.26 — target hacking drop_pct the PID controller holds "
            "(pid_lagrangian mode)."
        ),
    )
    reward_hack_integral_clamp: float = Field(
        default=1.0,
        gt=0.0,
        le=1000.0,
        description=(
            "v0.71.26 — PID anti-windup bound on the integral accumulator "
            "(pid_lagrangian mode). Independent of beta_ceil."
        ),
    )
    reward_hack_rollback: bool = Field(
        default=False,
        description=(
            "v0.71.26 — enable rollback to the last-good RL checkpoint in the "
            "escalation ladder. Requires rl_checkpoint_save_every_steps set."
        ),
    )
    reward_hack_rollback_patience: int = Field(
        default=3,
        ge=1,
        le=100_000,
        description=(
            "v0.71.26 — consecutive HACK steps before a rollback is triggered."
        ),
    )
    reward_hack_max_recovery_attempts: int = Field(
        default=2,
        ge=0,
        le=1000,
        description=(
            "v0.71.26 — max rollbacks before the controller early-stops "
            "training (terminal rung of the escalation ladder)."
        ),
    )
    # ---- v0.71.26 Stage 3 — anti-gaming hardening ------------------------
    reward_hack_signal_smoothing: Literal["none", "ema", "median"] = Field(
        default="none",
        description=(
            "v0.71.26 — per-signal smoothing before the controller vote: "
            "'none', 'ema' (0.5·prev+0.5·new), or 'median' over a window."
        ),
    )
    reward_hack_smoothing_window: int = Field(
        default=8,
        ge=2,
        le=256,
        description="v0.71.26 — window length for signal smoothing.",
    )
    reward_hack_conservative_on_disagreement: bool = Field(
        default=False,
        description=(
            "v0.71.26 — when detectors disagree, keep KL high (use the MAX "
            "signal) instead of relaxing."
        ),
    )
    reward_hack_reward_shaping: bool = Field(
        default=False,
        description=(
            "v0.71.26 — apply a bounded penalty on the gamed proxy "
            "(length/repetition/sentinel) via a shaping shim over the reward "
            "fn. Requires reward_hack_shaping_strength > 0 and a control mode."
        ),
    )
    reward_hack_shaping_kind: Literal["length", "repetition", "sentinel"] = Field(
        default="length",
        description=(
            "v0.71.26 — which gamed proxy the reward-shaping shim penalises."
        ),
    )
    reward_hack_shaping_strength: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "v0.71.26 — magnitude of the bounded reward-shaping penalty [0, 1]."
        ),
    )

    @field_validator(
        "reward_hack_rollback",
        "reward_hack_conservative_on_disagreement",
        "reward_hack_reward_shaping",
        mode="before",
    )
    @classmethod
    @_type_error_as_value_error
    def _validate_reward_hack_bool_fields(cls, v, info: ValidationInfo):
        """v0.71.26 — bool guard so YAML ``yes`` / ``1`` cannot silently coerce."""
        if v is None or isinstance(v, bool):
            return v
        raise TypeError(
            f"{info.field_name} must be bool, got {type(v).__name__}"
        )

    @field_validator(
        "reward_hack_dwell_steps",
        "reward_hack_release_patience",
        "reward_hack_rollback_patience",
        "reward_hack_max_recovery_attempts",
        "reward_hack_smoothing_window",
        "reward_hack_beta_floor",
        "reward_hack_beta_ceil",
        "reward_hack_trip_band",
        "reward_hack_release_band",
        "reward_hack_kl_gain",
        "reward_hack_pid_kp",
        "reward_hack_pid_ki",
        "reward_hack_pid_kd",
        "reward_hack_signal_target",
        "reward_hack_integral_clamp",
        "reward_hack_shaping_strength",
        mode="before",
    )
    @classmethod
    def _reject_bool_on_reward_hack_numerics(cls, v):
        """v0.71.26 — bool-before-int/float policy (security-review MEDIUM): a
        YAML ``yes`` must not silently coerce to 1 on a numeric tunable."""
        if isinstance(v, bool):
            raise ValueError(
                "reward-hack numeric tunable must not be bool "
                "(YAML on/off/yes/no coerces to a number)"
            )
        return v

    @field_validator("reward_hack_mitigation", mode="before")
    @classmethod
    def _coerce_reward_hack_mitigation(cls, v):
        """v0.71.26 — DWIM for the YAML-1.1 boolean coercion footgun.

        Unquoted ``off`` / ``no`` parse as bool ``False`` under YAML 1.1;
        map that back to the ``"off"`` mode so ``reward_hack_mitigation: off``
        works without quotes. ``on`` / ``yes`` / ``true`` parse as ``True``,
        which is ambiguous (no ``"on"`` mode) — reject with a hint to quote.
        """
        if v is False:
            return "off"
        if v is True:
            raise ValueError(
                "reward_hack_mitigation got boolean True (YAML coerced "
                "on/yes/true) — quote the mode explicitly, e.g. "
                "reward_hack_mitigation: 'log_only'"
            )
        return v

    @field_validator("reward_hack_halt", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_reward_hack_halt(cls, v):
        """v0.70.0 — explicit bool guard so YAML ``yes`` / ``1`` integers
        cannot silently coerce. Matches project bool-before-int policy.
        """
        if v is None:
            return v
        if isinstance(v, bool):
            return v
        raise TypeError(
            f"reward_hack_halt must be bool, got {type(v).__name__}"
        )

    @field_validator(
        "echo_trap_enabled",
        "echo_trap_halt",
        "echo_trap_tokenizer_aware",
        mode="before",
    )
    @classmethod
    @_type_error_as_value_error
    def _validate_echo_trap_bool_fields(cls, v, info: ValidationInfo):
        """v0.70.0 Part F — bool guards for echo-trap toggles."""
        if v is None:
            return v
        if isinstance(v, bool):
            return v
        raise TypeError(
            f"{info.field_name} must be bool, got {type(v).__name__}"
        )

    @field_validator(
        "rl_checkpoint_include_optimizer",
        "rl_checkpoint_include_ref_model",
        "rl_checkpoint_include_rollout_buffer",
        mode="before",
    )
    @classmethod
    @_type_error_as_value_error
    def _validate_rl_checkpoint_bool_fields(cls, v, info: ValidationInfo):
        """v0.70.0 Part D — bool guards for RL-checkpoint toggles."""
        if v is None:
            return v
        if isinstance(v, bool):
            return v
        raise TypeError(
            f"{info.field_name} must be bool, got {type(v).__name__}"
        )

    @field_validator(
        "minillm_enabled",
        "minillm_length_normalize",
        "minillm_on_policy",
        mode="before",
    )
    @classmethod
    @_type_error_as_value_error
    def _validate_minillm_bool_fields(cls, v, info: ValidationInfo):
        """v0.70.0 Part C — bool guards for MiniLLM toggles."""
        if v is None:
            return v
        if isinstance(v, bool):
            return v
        raise TypeError(
            f"{info.field_name} must be bool, got {type(v).__name__}"
        )

    @field_validator("minillm_pretrain_anchor_path")
    @classmethod
    def _validate_minillm_anchor_path(cls, v):
        """v0.70.0 Part C — shape-only path validation. Cwd containment is
        checked when the trainer loads the anchor (``utils/minillm.py``,
        matching the build_dag / magpie base_model policy).
        """
        if v is None:
            return None
        from soup_cli.utils.minillm import _check_path_shape

        return _check_path_shape(v)

    @field_validator("minillm_rollout_length", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_minillm_rollout_length(cls, v):
        """v0.71.18 #257 — reject bool before Pydantic coerces True->1."""
        if v is None:
            return v
        if isinstance(v, bool):
            raise TypeError("minillm_rollout_length must not be bool")
        return v

    @field_validator(
        "fp8_attention",
        "nvfp4",
        "unsloth_bnb_4bit",
        "bnb_4bit_use_double_quant",
        "llm_int8",
        "quantize_ref_model",
        "quantize_reward_model",
        mode="before",
    )
    @classmethod
    @_type_error_as_value_error
    def _validate_v053_bool_fields(cls, v, info: ValidationInfo):
        """v0.53.0 — explicit bool guard so YAML ``yes`` / ``1`` integers
        cannot silently coerce. Matches project bool-before-int policy.

        ``None`` falls through to Pydantic so the field's ``default=False``
        applies (review-fix — avoids silent ``None → False`` coercion that
        would mask YAML typos like ``fp8_attention: ~``).
        """
        if v is None:
            return v
        if isinstance(v, bool):
            return v
        raise TypeError(
            f"{info.field_name} must be bool, got {type(v).__name__}"
        )

    @field_validator("kv_cache_type", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_kv_cache_type(cls, v):
        """v0.53.0 Part C — bool / null-byte / oversize / case-insensitive
        normalisation via the shared helper.
        """
        if v is None:
            return None
        from soup_cli.utils.kv_cache import validate_kv_cache_type

        return validate_kv_cache_type(v)

    @field_validator("teacher_model")
    @classmethod
    def _validate_teacher_model(cls, v: Optional[str]) -> Optional[str]:
        """v0.52.0 Part C — null-byte rejection + 512-char cap.

        Mirrors v0.40.5 ``reward_model`` field-validator policy. The bool
        rejection happens inside ``validate_teacher_model`` which lives in
        ``utils/distill.py`` so the runtime validator and schema agree on
        what's accepted.
        """
        if v is None:
            return v
        from soup_cli.utils.distill import validate_teacher_model

        return validate_teacher_model(v)

    @field_validator("distill_divergence", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _normalize_distill_divergence(cls, v):
        """v0.52.0 Part C — canonicalise ``kl`` → ``forward_kl``.

        Mirrors v0.51.0 ``_normalize_hub`` policy: the field validator runs
        the shared ``validate_*`` helper at ``mode='before'`` so the public
        schema and runtime validator agree on what's accepted.
        """
        if v is None:
            return None
        from soup_cli.utils.distill import validate_divergence

        return validate_divergence(v)

    @field_validator("distill_temperature", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_distill_temperature(cls, v):
        """v0.52.0 Part C — bool/NaN-rejected float in [0.05, 100]."""
        if v is None:
            return None
        from soup_cli.utils.distill import validate_distill_temperature

        return validate_distill_temperature(v)

    @field_validator("distill_mode", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_distill_mode(cls, v):
        """v0.71.12 #145 — canonicalise + reject unknown distill modes."""
        if v is None:
            return "token"
        from soup_cli.utils.distill import validate_distill_mode

        return validate_distill_mode(v)

    @field_validator("distill_chunk_size", mode="before")
    @classmethod
    def _validate_distill_chunk_size(cls, v):
        """v0.74.0 #722 — positive integer token chunk size, rejecting bool."""
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("training.distill_chunk_size must not be bool")
        if not isinstance(v, int):
            raise ValueError(
                f"training.distill_chunk_size must be int, got {type(v).__name__}"
            )
        if v < 1:
            raise ValueError(
                f"training.distill_chunk_size must be >= 1, got {v}"
            )
        return v

    @field_validator("frozen_prefix_cache", mode="before")
    @classmethod
    def _validate_frozen_prefix_cache_is_bool(cls, v):
        """A boolean switch: an int or a string is a typo, not a setting."""
        if not isinstance(v, bool):
            raise ValueError(
                f"training.frozen_prefix_cache must be bool, got {type(v).__name__}"
            )
        return v

    @field_validator("distill_checkpoint", mode="before")
    @classmethod
    def _validate_distill_checkpoint(cls, v):
        """v0.74.0 #722 — boolean activation checkpointing flag."""
        if v is None:
            return False
        if not isinstance(v, bool):
            raise ValueError(
                f"training.distill_checkpoint must be bool, got {type(v).__name__}"
            )
        return v

    @field_validator("mod_capacity_factor", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_mod_capacity_factor(cls, v):
        """v0.71.12 #84 — bool-before-float guard (bool subclasses int)."""
        if v is None:
            return 0.125
        from soup_cli.utils.mod import validate_capacity_factor

        return validate_capacity_factor(v)

    @field_validator("ebft_temperature", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_ebft_temperature(cls, v):
        """v0.52.0 Part E — bool/NaN-rejected float in [1e-4, 100]."""
        if v is None:
            return None
        from soup_cli.utils.ebft_gdpo import validate_ebft_temperature

        return validate_ebft_temperature(v)

    @field_validator("ebft_variant", mode="before")
    @classmethod
    def _refuse_ebft_variant(cls, v):
        """#1230 — refuse every non-null ``ebft_variant`` until the intended EBFT
        objective is implemented from its reference.

        The hook added ``apply_ebft_loss(outputs.logits, inputs["labels"])`` to
        TRL's cross-entropy, and the kernel scores ``logits[:, t]`` against
        ``labels[:, t]`` with no causal shift: it rewarded copying the input
        token. Shifted, the term at temperature 1 is the model's own
        cross-entropy, so the loss would count it twice. ``mode="before"`` so
        that every non-null value -- not only the two the ``Literal`` accepts --
        gets this message instead of one pointing at a refused value. The
        kernel and the hook in ``utils/ebft_gdpo.py`` stay in place,
        unreachable; GDPO is separately refused by #1309.
        """
        if v is not None:
            raise ValueError(
                "training.ebft_variant is refused (#1230): EBFT is not yet a "
                "distinct objective. The term it adds scores each position's "
                "logits against that position's own input token, with no "
                "causal shift, so it rewards copying the input over predicting "
                "the next token; shifted onto the next token it is the model's "
                "own cross-entropy again (exactly, at ebft_temperature 1), so "
                "the loss would count cross-entropy twice. It stays refused "
                "until the intended EBFT objective is implemented from its "
                "reference. Remove ebft_variant and ebft_temperature to train "
                "plain SFT."
            )
        return v

    @field_validator("gdpo_variant", mode="before")
    @classmethod
    def _refuse_gdpo_variant(cls, value: Any) -> Any:
        """#1309 — refuse every non-null value before the Literal/task/backend gates."""
        if value is not None:
            raise ValueError(
                "training.gdpo_variant is refused (#1309): supported TRL versions "
                "do not expose the dpo_loss hook, so this setting was accepted but "
                "ignored. Remove gdpo_variant to use plain task: dpo for standard; "
                "task: simpo is the nearest (not identical) length-normalized "
                "objective; margin has no equivalent."
            )
        return value

    @field_validator("label_names")
    @classmethod
    def _validate_label_names(cls, v):
        """v0.52.0 Part B — dedup + per-entry validation."""
        if v is None:
            return None
        from soup_cli.utils.classifier import validate_label_names

        return validate_label_names(v)

    @field_validator("mole_task_adapters")
    @classmethod
    def _validate_mole_task_adapters(cls, v):
        """v0.71.12 #222 — 2-64 deduplicated non-empty path strings."""
        if v is None:
            return None
        from soup_cli.utils.mole_routing import validate_mole_task_adapters

        return validate_mole_task_adapters(v)

    @field_validator("mole_top_k", mode="before")
    @classmethod
    def _validate_mole_top_k(cls, v):
        """v0.71.12 #222 — bool-before-int guard (bool subclasses int)."""
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("mole_top_k must be int, not bool")
        if not isinstance(v, int):
            raise ValueError("mole_top_k must be int")
        if v < 1:
            raise ValueError(f"mole_top_k must be >= 1, got {v}")
        return v

    @field_validator("mole_temperature", mode="before")
    @classmethod
    def _validate_mole_temperature(cls, v):
        """v0.71.12 #222 — finite float in (1e-6, 100.0]."""
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("mole_temperature must not be bool")
        if not isinstance(v, (int, float)):
            raise ValueError("mole_temperature must be numeric")
        import math as _math

        fv = float_with_overflow_check(v, "mole_temperature")
        if not _math.isfinite(fv):
            raise ValueError("mole_temperature must be finite")
        # Boundary matches MoleGatingConfig._check_finite_positive
        # (MIN_TEMPERATURE=1e-6 inclusive): reject < 1e-6, accept == 1e-6.
        if fv < 1e-6 or fv > 100.0:
            raise ValueError(
                f"mole_temperature must be in [1e-6, 100.0], got {fv}"
            )
        return fv

    @field_validator("num_labels", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_num_labels(cls, v):
        """v0.52.0 Part B (security review fix) — bool-before-int guard.

        Pydantic v2's ``Field(ge=1, le=1024)`` accepts ``True`` because bool
        subclasses int; explicit guard matches the project policy
        established in v0.30.0 ``Candidate`` / v0.36.0 ``make_cache_key`` /
        v0.41.0 ``expand_layers`` / v0.50.0 GRPO numeric fields.
        """
        if v is None:
            return None
        from soup_cli.utils.classifier import validate_num_labels

        return validate_num_labels(v)

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_reasoning_effort(cls, v):
        """v0.52.0 Part G (security review fix) — canonicalise case +
        bool/null-byte/oversize rejection via the shared helper.

        Mirrors v0.51.0 ``_normalize_hub`` and v0.41.0 ``optimizer``
        policy of routing through the public ``validate_*`` helper at
        ``mode='before'`` so the schema and runtime helper agree on what's
        accepted.
        """
        if v is None:
            return None
        from soup_cli.utils.reasoning_effort import validate_reasoning_effort

        return validate_reasoning_effort(v)

    @field_validator("tts_emotion")
    @classmethod
    def _validate_tts_emotion_field(cls, v: Optional[str]) -> Optional[str]:
        """v0.52.0 Part A — bool / null-byte / oversize rejection (without
        family-specific allowlist; that fires in the cross-validator).
        """
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("tts_emotion must not be bool")
        if not isinstance(v, str):
            raise ValueError("tts_emotion must be str")
        if not v:
            raise ValueError("tts_emotion must be non-empty")
        if "\x00" in v:
            raise ValueError("tts_emotion must not contain null bytes")
        if len(v) > 32:
            raise ValueError("tts_emotion too long (max 32 chars)")
        return v

    @field_validator("hub", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _normalize_hub(cls, v):
        """v0.51.0 Part E review fix — accept any case (HF / Modelscope /
        MODELERS) and normalise to lowercase before the Literal check.
        Mirrors the v0.41.0 ``optimizer`` / v0.50.0 ``grpo_variant`` /
        ``rollout_backend`` policy of running the shared ``validate_*``
        helper at ``mode='before'`` so the public schema and the runtime
        validator agree on what's accepted.
        """
        # Lazy-import to avoid a hard dep cycle at module load.
        from soup_cli.utils.hubs import validate_hub_name
        if v is None:
            return v
        return validate_hub_name(v)
    # PPO-specific
    ppo_epochs: int = Field(
        default=4, ge=1, description="Number of PPO optimization epochs per batch"
    )
    ppo_clip_ratio: float = Field(
        default=0.2, gt=0, le=1.0, description="PPO clipping range for policy ratio"
    )
    ppo_kl_penalty: float = Field(
        default=0.05, ge=0, description="KL divergence penalty coefficient for PPO"
    )
    reward_model: Optional[str] = Field(
        default=None,
        description="Path or HF ID of a trained reward model for PPO",
    )

    @field_validator("reward_model")
    @classmethod
    def _validate_reward_model(cls, v: Optional[str]) -> Optional[str]:
        """v0.40.5 (#66 review fix) — reject null bytes and cap length on
        the reward_model string, matching the validation policy applied to
        cfg.base elsewhere. The Quant Menu loader (build_quantization_config_for_loader)
        already null-byte-rejects ref strings at training time; this is a
        defence-in-depth check at config-load so a crafted soup.yaml fails
        fast before any trainer is constructed.
        """
        if v is None:
            return v
        if "\x00" in v:
            raise ValueError("reward_model must not contain null bytes")
        if len(v) > 512:
            raise ValueError("reward_model must be <= 512 chars")
        return v
    # LoRA+ — different learning rates for A and B matrices
    loraplus_lr_ratio: Optional[float] = Field(
        default=None,
        gt=0,
        description="LoRA+ lr ratio: lr_B = lr × ratio. None = disabled (standard LoRA).",
    )
    # LoRA-FA — freeze LoRA A matrices and train B matrices to reduce activation memory
    use_lorafa: bool = Field(
        default=False,
        description=(
            "Enable LoRA-FA (Frozen-A LoRA) optimizer: freezes LoRA A matrices "
            "to reduce activation memory"
        ),
    )
    # GaLore — memory-efficient full-parameter training
    use_galore: bool = Field(
        default=False,
        description="Enable GaLore (Gradient Low-Rank Projection) for memory-efficient training",
    )
    galore_rank: int = Field(
        default=128, ge=1, description="GaLore projection rank"
    )
    galore_update_proj_gap: int = Field(
        default=200, ge=1, description="GaLore projection update interval (steps)"
    )
    galore_scale: float = Field(
        default=0.25, gt=0, description="GaLore gradient scaling factor"
    )
    # MoE-specific
    moe_lora: bool = Field(
        default=False,
        description="Enable MoE-aware LoRA (ScatterMoE) — applies LoRA to expert FFN layers",
    )
    moe_aux_loss_coeff: float = Field(
        default=0.01,
        ge=0,
        description="Auxiliary load-balancing loss coefficient for MoE models",
    )
    # Performance — Liger Kernel (fused operations)
    use_liger: bool = Field(
        default=False,
        description=(
            "Enable Liger Kernel fused operations (20-60% memory savings, 20-40% speedup). "
            "With stream_layers: experimental Llama text SFT RMSNorm by default, optional "
            "SwiGLU via liger_components; no performance guarantee."
        ),
    )
    liger_components: Optional[list[Literal["rms_norm", "swiglu"]]] = Field(
        default=None,
        min_length=1,
        description=(
            "Streaming Liger components; requires use_liger=true and stream_layers=true. "
            "Unset selects rms_norm only. RoPE and fused losses are not supported here."
        ),
    )
    # #792 — the Fast-LoRA kernels (utils/fast_lora*.py) behind one switch
    fast_lora: bool = Field(
        default=False,
        description=(
            "Run LoRA's q/k/v, MLP and other projections through Soup's "
            "hand-written Fast-LoRA autograd functions instead of peft's "
            "modules. Same math; no speedup is claimed. task='sft' on the "
            "transformers backend with text, quantization none or 4bit, and "
            "lora.dropout 0; refused beside use_liger, DoRA, VeRA, "
            "target_parameters, Spectrum, LISA and FP8 training."
        ),
    )
    packed_lora: Optional[PackedLoraConfig] = Field(
        default=None,
        description=(
            "Triton kernels for the Qwen2 QLoRA SFT step (NF4 decode, RMSNorm, RoPE, "
            "SwiGLU, a logit-free head and loss, an int8 MLP input gradient with a "
            "start-up check, saved activations in GPU or pinned host memory instead of "
            "gradient checkpointing). Off by default; yaml only. task='sft' on the "
            "transformers backend with text, quantization 4bit and lora.dropout 0; "
            "refused with the reason beside the other kernel switches."
        ),
    )
    # Performance — FlashAttention
    use_flash_attn: bool = Field(
        default=False,
        description="Enable FlashAttention (auto-detects v2/v3/v4 for faster attention)",
    )
    # Performance — Ring FlashAttention (sequence parallelism). Refused at
    # config load until a trainer applies it (#2044); see _refuse_ring_attention.
    use_ring_attention: bool = Field(
        default=False,
        description=(
            "Refused at config load (#2044): no trainer sets up Ring "
            "FlashAttention or sequence parallelism, so a run that asked for it "
            "would train with ordinary attention. Use rope_scaling_type with "
            "plain LoRA to extend the context."
        ),
    )

    @field_validator("use_ring_attention")
    @classmethod
    def _refuse_ring_attention(cls, value: bool) -> bool:
        """#2044 — refuse ``use_ring_attention: true`` until a trainer applies it.

        The field is validated in ``commands/train.py`` (CUDA, the extra, two
        GPUs, max_length >= 8192) and then read by no trainer, so a run that
        passes those checks trains each rank on the full sequence under
        ordinary attention without saying the flag was ignored. Runs after
        pydantic's bool coercion, so every true spelling is refused. The
        validator and the mutual-exclusion checks stay in place for a real
        implementation.
        """
        if value:
            raise ValueError(
                "training.use_ring_attention: true is refused (#2044): no "
                "trainer sets up Ring FlashAttention or sequence parallelism, "
                "so the run would train with ordinary attention while each rank "
                "holds the full sequence. To extend the context, set "
                "training.rope_scaling_type (linear, dynamic, yarn or llama3) "
                "and train plain LoRA; remove use_ring_attention or set it to "
                "false."
            )
        return value
    # Long-context — RoPE scaling
    rope_scaling_type: Optional[
        Literal["linear", "dynamic", "yarn", "llama3"]
    ] = Field(
        default=None,
        description=(
            "RoPE scaling method for long-context: linear, dynamic, yarn or llama3 "
            "(v0.49.0). 'longrope' is refused at config load (#1239). Applied by "
            "task sft, tts and pretrain on backend: transformers (sft: the text "
            "path without layer streaming); on backend: mlx, task sft text supports "
            "rope_scaling_type: linear with quantization: none (#1995); refused at "
            "config load anywhere else (#1697)."
        ),
    )
    # v0.49.0 Part A — YaRN-specific tunables (only meaningful when
    # rope_scaling_type=='yarn'; cross-validator below enforces).
    yarn_factor: Optional[float] = Field(
        default=None,
        gt=1.0,
        le=1024.0,
        description=(
            "YaRN scaling factor (s). Optional — when omitted, the runtime falls "
            "back to ``target_length / original_length`` (HF default behaviour)."
        ),
    )
    yarn_attn_factor: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="YaRN attention temperature multiplier (default 1.0 in HF).",
    )
    yarn_beta_fast: Optional[int] = Field(
        default=None,
        ge=1,
        le=1024,
        description="YaRN beta_fast cutoff (HF default 32).",
    )
    yarn_beta_slow: Optional[int] = Field(
        default=None,
        ge=1,
        le=1024,
        description="YaRN beta_slow cutoff (HF default 1).",
    )
    # v0.49.0 Part C — LongLoRA S² shifted-sparse attention. Refused at config
    # load until real S² attention exists (#1240); see _refuse_longlora.
    use_longlora: bool = Field(
        default=False,
        description=(
            "Refused at config load (#1240): the LongLoRA override rolled the "
            "Q/K projections of half the heads with wrap-around under full "
            "causal attention, leaking future tokens, and applied no S² "
            "grouped attention. Use rope_scaling_type with plain LoRA to "
            "extend the context."
        ),
    )

    @field_validator("use_longlora")
    @classmethod
    def _refuse_longlora(cls, value: bool) -> bool:
        """#1240 — refuse ``use_longlora: true`` until real S² attention exists.

        The override it installed (``utils/longlora.py``) rolls the q/k
        projection outputs of half the heads along the sequence with
        ``torch.roll``, which wraps the last ``group_size // 2`` positions to
        the front, before RoPE and with ``v`` unshifted, while attention stays
        full causal: earlier positions see keys computed from the last tokens,
        and no grouped attention runs at all. Runs after pydantic's bool
        coercion, so the one check refuses every spelling read as true
        (``yes``, ``on``, ``1``, ``"t"`` ...). The override and
        ``validate_longlora_compat`` stay in place, unreachable, for the real
        implementation.
        """
        if value:
            raise ValueError(
                "training.use_longlora: true is refused (#1240): the current "
                "LongLoRA implementation leaks future tokens and is not S^2 "
                "shifted sparse attention. It rolls the query/key projections "
                "of half the heads along the sequence with wrap-around under "
                "full causal attention, so earlier positions see keys computed "
                "from the last tokens of the sequence, and no grouped attention "
                "is applied. It stays refused until real S^2 attention exists. "
                "To extend the context, set training.rope_scaling_type (linear, "
                "dynamic, yarn or llama3) and train plain LoRA; "
                "remove use_longlora or set it to false."
            )
        return value
    gradient_checkpointing: Union[
        bool, Literal["selective", "medium", "full", "auto"]
    ] = Field(
        default=False,
        description=(
            "Gradient checkpointing for memory savings on long sequences. "
            "False/True (legacy bool) or tier: 'selective' (attention only), "
            "'medium' (every other block), 'full' (all blocks), "
            "'auto' (picks based on available VRAM). (v0.28.0)."
        ),
    )
    # v0.28.0 — Cut Cross-Entropy (CCE): saves 8-24GB on large-vocab models
    use_cut_ce: bool = Field(
        default=False,
        description=(
            "Enable Cut Cross-Entropy (CCE) for large-vocab models. "
            "Saves 8-24GB VRAM on Llama 3.1 128k vocab. Requires cut_cross_entropy. "
            "Mutually exclusive with Unsloth/MLX backends. Under stream_layers "
            "(task='sft' only, not with l2l, raft or stream_loss_chunk) the kernel "
            "computes the loss from the hidden states and the streamed output head; "
            "no logits are returned, so the rewind log is off for the run."
        ),
    )
    # v0.28.0 — reserved compatibility field; the implementation never applied
    # the selected kernel combination (#801).
    kernel_auto_compose: bool = Field(
        default=False,
        description=(
            "Unsupported compatibility field. Set use_liger and/or "
            "use_flash_attn explicitly instead."
        ),
    )
    # v0.28.0 — Cross-document attention masking for sample packing
    packing_cross_doc_attn_mask: bool = Field(
        default=False,
        description=(
            "Never worked: Soup mapped this to packing_strategy="
            "'attention_free', which is not in TRL's allowlist "
            "(bfd / bfd-requeue / wrapped) on any released trl. "
            "Use packing: true with FlashAttention instead. "
            "(v0.28.0 / #691 / #709)."
        ),
    )
    # v0.28.0 — Activation offloading (CPU/disk) for small-VRAM large-batch
    activation_offloading: Optional[Literal["cpu", "disk"]] = Field(
        default=None,
        description=(
            "Offload activations to CPU or disk during backward pass. "
            "None=off, 'cpu'=offload to RAM, 'disk'=offload to tmp file. (v0.28.0)."
        ),
    )
    # Embedding-specific
    embedding_loss: Literal["contrastive", "triplet", "cosine"] = Field(
        default="contrastive",
        description="Loss function for embedding training: contrastive, triplet, or cosine",
    )
    embedding_margin: float = Field(
        default=0.5, gt=0,
        description="Margin for contrastive/triplet loss (higher = stricter separation)",
    )
    embedding_pooling: Literal["mean", "cls", "last"] = Field(
        default="mean",
        description="Pooling strategy for sentence embeddings: mean, cls, or last token",
    )
    embedding_temperature: float = Field(
        default=0.05, gt=0,
        description="Temperature for contrastive (InfoNCE) loss — lower = stricter similarity",
    )
    # Curriculum learning — sort dataset by difficulty
    curriculum: bool = Field(
        default=False,
        description="Enable curriculum learning (sort dataset by difficulty, easy → hard)",
    )
    curriculum_metric: Literal["length", "perplexity", "loss"] = Field(
        default="length",
        description="Metric for curriculum difficulty: length, perplexity, or loss",
    )
    curriculum_buckets: int = Field(
        default=4, ge=1, le=20,
        description="Number of difficulty stages for curriculum learning",
    )
    # Curriculum-Aware dynamic telemetry (v0.48.0 Part A — BETA, #808)
    curriculum_dynamic: bool = Field(
        default=False,
        description=(
            "BETA: track dynamic curriculum bucket weights every N steps via "
            "online uncertainty estimation (per-sample loss + grad norm) for "
            "telemetry and curve inspection (`soup runs curriculum-curve`). "
            "The weights are only written to curriculum_history.jsonl; they do "
            "not change which samples a batch contains (#808). "
            "Requires curriculum=true. Multi-rank launches must wire an "
            "all_reduce hook on per-bucket stats (see "
            "utils.curriculum_dynamic.validate_distributed_curriculum)."
        ),
    )
    curriculum_dynamic_recompute_steps: int = Field(
        default=50, ge=1, le=100_000,
        description=(
            "Recompute curriculum bucket weights for telemetry tracking "
            "every N global training steps (#808)."
        ),
    )
    curriculum_dynamic_floor: float = Field(
        default=0.05, gt=0.0, le=0.5,
        description=(
            "Minimum value a bucket's weight can take in the logged telemetry "
            "weights after softmax. Must be in (0.0, 1/curriculum_buckets]; the "
            "cross-validator tightens this to the per-config ceiling."
        ),
    )
    curriculum_dynamic_temperature: float = Field(
        default=1.0, gt=0.0, le=100.0,
        description=(
            "Softmax temperature on the uncertainty signal when computing "
            "logged bucket weights. Higher = flattens the logged distribution; "
            "lower = sharpens the logged distribution."
        ),
    )
    # Loss watchdog — auto-stop on loss spikes
    loss_watchdog: bool = Field(
        default=False,
        description="Enable loss spike detection (auto-stop if loss exceeds threshold)",
    )
    loss_watchdog_threshold: float = Field(
        default=3.0,
        gt=0,
        le=100.0,
        description="Stop training if loss exceeds this threshold",
    )
    loss_watchdog_patience: int = Field(
        default=5,
        ge=1,
        le=1000,
        description="Consecutive high-loss steps before stopping",
    )
    # Flight recorder read by `soup rewind`
    rewind_log: bool = Field(
        default=True,
        description=(
            "Write <output>/rewind.jsonl: the dataset rows in every training "
            "micro-batch with each row's loss, read by `soup rewind` to name the "
            "rows behind a loss spike. SFT only (transformers and MLX, single "
            "process); resumed runs and packing turn it off with one warning."
        ),
    )
    # Loss spike auto-recovery (v0.32.0 Part E) — extends watchdog
    loss_spike_recovery: bool = Field(
        default=False,
        description=(
            "On watchdog trigger: write <output>/spike_recovery.json with "
            "decayed LR and attempt count for re-launch (tracks attempts and caps recovery). "
            "Requires loss_watchdog=true."
        ),
    )
    loss_spike_recovery_max_attempts: int = Field(
        default=3, ge=1, le=10,
        description="Max number of spike-recovery attempts before giving up",
    )
    loss_spike_recovery_lr_decay: float = Field(
        default=0.5, gt=0.0, lt=1.0,
        description="Multiply LR by this factor on each spike recovery (0.5 = halve)",
    )
    # ReLoRA (v0.39.0 Part B / #693 paper-faithful restart)
    relora_steps: Optional[int] = Field(
        default=None, ge=1, le=10**7,
        description=(
            "Fire a paper-faithful ReLoRA restart every N global steps: merge the "
            "LoRA update into the base weight, reinitialize lora_A/lora_B, and "
            "optionally clear optimizer state. None disables. Requires float LoRA "
            "(training.quantization defaults to '4bit' and must be set to 'none'; "
            "incompatible with VeRA, DoRA, layer streaming, and FSDP2 compile)."
        ),
    )
    relora_warmup_ratio: float = Field(
        default=0.1, ge=0.0, le=1.0,
        description="Skip ReLoRA firings during the first warmup_ratio fraction of training",
    )
    relora_reset_optimizer: bool = Field(
        default=True,
        description=(
            "Clear optimizer state for lora_A/lora_B parameters after each "
            "ReLoRA merge+reinit restart"
        ),
    )
    relora_prune_ratio: float = Field(
        default=0.9, gt=0.0, lt=1.0,
        description=(
            "Deprecated: kept so older YAML still loads. Restarts no longer "
            "magnitude-prune adapter weights; relora_reset_optimizer controls "
            "optimizer clearing instead."
        ),
    )
    # Convergence detection (v0.32.0 Part F)
    convergence_detection: bool = Field(
        default=False,
        description=(
            "Watch for loss plateau / oscillation and surface advice "
            "(continue / early_stop / lower_lr) at the end of training."
        ),
    )
    convergence_window: int = Field(
        default=50, ge=5, le=10_000,
        description=(
            "Staged, not enforced during training: "
            "number of recent losses to inspect for plateau / oscillation"
        ),
    )
    convergence_rel_tol: float = Field(
        default=0.005, gt=0.0, le=1.0,
        description=(
            "Staged, not enforced during training: "
            "relative range threshold below which the window is a plateau"
        ),
    )
    # Warmup auto-schedule (v0.32.0 Part D): no trainer ever read it (#1814).
    warmup_auto: bool = Field(
        default=False,
        description=(
            "Deprecated, no effect: no trainer reads it, and warmup_ratio already sets "
            "the warmup over the real optimizer steps. Setting it to true warns at load; "
            f"refused as of v{UNCONSUMED_FIELD_REJECTION_VERSION}."
        ),
    )

    @field_validator("warmup_auto", mode="after")
    @classmethod
    def _warn_warmup_auto_has_no_effect(cls, value: bool) -> bool:
        """#1814: ``true`` never reached a trainer; load it, unchanged, with a warning.

        ``false`` is the default and what Soup's own config dumps write, so it stays
        silent. The release that refuses ``true`` is named in ``config/deprecation.py``.
        """
        if value:
            warn_unconsumed_field(
                "training.warmup_auto: true",
                "no trainer reads it, and training.warmup_ratio already sets the "
                "warmup over the real optimizer steps",
                "Remove the line.",
            )
        return value

    # Auto mixed-precision (v0.32.0 Part C); refused on every task outside
    # AMP_APPLYING_TASKS since #1618 — only the SFT trainer reads it.
    auto_mixed_precision: bool = Field(
        default=False,
        description=(
            "Pick bf16/fp16 based on model + GPU compute capability. Applied by "
            "task='sft' (and 'tts', which trains through the SFT trainer); refused "
            "on every other task, whose trainers pick their own precision."
        ),
    )
    # fp16 GradScaler starting scale. Refused outside
    # task='sft' + backend='transformers' by SoupConfig._validate_fp16_init_scale_task.
    fp16_init_scale: Optional[int] = Field(
        default=None,
        description=(
            "Starting loss scale of the fp16 GradScaler: a power of two from 1 to 65536 "
            "(unset keeps torch's 65536). The scaler halves on every step whose gradients "
            "overflow and skips that step, so a model that overflows well below the default "
            "skips its first optimizer steps; a lower start trains from the first step. "
            "task='sft' with the transformers backend only; ignored (with a note) when the "
            "run has no plain fp16 GradScaler (a bf16 run, or fp16 under DeepSpeed or FSDP)."
        ),
    )

    @field_validator("fp16_init_scale")
    @classmethod
    def _validate_fp16_init_scale(cls, value: Optional[int]) -> Optional[int]:
        """Power of two in [1, 65536]; bool is refused earlier by the wildcard guard."""
        if value is None:
            return value
        if value < 1 or value > 65536 or value & (value - 1):
            raise ValueError(
                f"training.fp16_init_scale must be a power of two from 1 to 65536, got {value}"
            )
        return value

    # Live grad-accum monitoring (v0.32.0 Part B)
    grad_accum_auto_tune: bool = Field(
        default=False,
        description=(
            "Monitor VRAM each step; warn (and recommend new batch/accum) "
            "when memory pressure is high. Advisory only: it does not rebuild "
            "the DataLoader or change accumulation during a run."
        ),
    )
    grad_accum_pressure_threshold: float = Field(
        default=0.92, gt=0.05, lt=0.99,
        description="VRAM utilisation fraction that triggers a recommendation",
    )
    # Freeze training — freeze bottom layers for parameter-efficient training
    freeze_layers: Optional[int] = Field(
        default=None,
        ge=1,
        le=1000,
        description=(
            "Freeze first N layers (from bottom). Train only remaining layers. "
            "Applied by tasks sft and tts on the text path with backend "
            "transformers and no layer streaming, or native MLX text SFT with lora.r=0."
        ),
    )
    freeze_ratio: Optional[float] = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "Freeze this fraction of layers (0.75 = freeze 75% from bottom). "
            "Applied by tasks sft and tts on the text path with backend "
            "transformers and no layer streaming, or native MLX text SFT with lora.r=0."
        ),
    )
    frozen_prefix_cache: bool = Field(
        default=False,
        description=(
            "Reuse the output of frozen bottom layers during Transformers text SFT. "
            "Resident Mistral and OLMoE use disk and need freeze_layers or freeze_ratio. "
            "Layer streaming and L2L use host RAM and need training.lora_layers with a "
            "fixed or progressively growing frozen prefix and no LoRA dropout."
        ),
    )
    frozen_prefix_cache_gib: Optional[float] = Field(
        default=None,
        gt=0,
        le=4096,
        description=(
            "Host RAM ceiling in GiB for the streamed frozen-prefix cache. "
            "Defaults to 8 GiB and is also capped at one quarter of available RAM."
        ),
    )
    # v0.71.23 #266 — Spectrum targeted training: full FT of selected params
    unfrozen_parameters: Optional[List[str]] = Field(
        default=None,
        description=(
            "Spectrum (#266) targeted training: regex patterns of parameter "
            "names to keep trainable — every other parameter is frozen. Full "
            "fine-tuning, LoRA off. Generate with `soup spectrum scan`. "
            "Mutually exclusive with LoRA features / freeze_layers / "
            "freeze_ratio / train_router_only; sft + transformers backend only."
        ),
    )

    @field_validator("unfrozen_parameters")
    @classmethod
    def _validate_unfrozen_parameters(
        cls, value: Optional[List[str]]
    ) -> Optional[List[str]]:
        """v0.71.23 #266 — caps + NUL + non-empty + regex-compilability."""
        if value is None:
            return None
        if len(value) > _MAX_UNFROZEN_PARAMETERS:
            raise ValueError(
                f"training.unfrozen_parameters: too many patterns "
                f"({len(value)} > {_MAX_UNFROZEN_PARAMETERS})"
            )
        for pat in value:
            # pydantic's List[str] already guarantees each entry is a str.
            if not pat:
                raise ValueError(
                    "training.unfrozen_parameters entries must be non-empty"
                )
            if "\x00" in pat:
                raise ValueError(
                    "training.unfrozen_parameters entries must not contain "
                    "null bytes"
                )
            if len(pat) > _MAX_UNFROZEN_PATTERN_LEN:
                raise ValueError(
                    f"training.unfrozen_parameters entries must be "
                    f"<= {_MAX_UNFROZEN_PATTERN_LEN} chars"
                )
            try:
                re.compile(pat)
            except re.error as exc:
                raise ValueError(
                    f"training.unfrozen_parameters: invalid regex {pat!r}: {exc}"
                ) from exc
            try:
                check_config_regex(pat, "training.unfrozen_parameters")
            except ValueError as exc:
                raise ValueError(
                    f"{exc}, such as 'model.layers.0.mlp.down_proj' "
                    f"(run `soup spectrum scan`). ReDoS risk otherwise."
                ) from None
        return value

    # v0.71.34 #267 — LISA (Layerwise Importance Sampled AdamW,
    # arXiv:2403.17919). Full-FT quality at LoRA-like memory: randomly
    # re-activate a small set of decoder layers every N steps (embeddings +
    # head always trainable). The dynamic cousin of Spectrum's static
    # unfrozen_parameters selection.
    lisa_enabled: bool = Field(
        default=False,
        description=(
            "Enable LISA layerwise importance sampling (#267): every "
            "lisa_interval_steps, freeze all decoder layers except a random "
            "lisa_num_layers set (embeddings + head always trainable). Full "
            "fine-tuning, LoRA off. sft or pretrain + transformers + text + "
            "quantization=none only; mutually exclusive with LoRA features / "
            "freeze_layers / freeze_ratio / unfrozen_parameters."
        ),
    )
    lisa_num_layers: int = Field(
        default=2, ge=1, le=64,
        description=(
            "LISA: number of decoder layers kept trainable per interval "
            "(clamped to the model's layer count). Small = LoRA-like memory."
        ),
    )
    lisa_interval_steps: int = Field(
        default=20, ge=1, le=1_000_000,
        description="LISA: re-sample the active decoder layers every N global steps.",
    )
    lisa_reset_optimizer: bool = Field(
        default=True,
        description=(
            "Clear optimizer state for decoder layers that LISA re-freezes on "
            "each interval (avoids stale Adam moments). Mirrors "
            "relora_reset_optimizer."
        ),
    )
    lisa_train_embeddings: bool = Field(
        default=True,
        description=(
            "Keep the always-on group (input embeddings + LM head + final "
            "norm) trainable every LISA interval. Default true is LISA as "
            "published (#267). Set false to freeze that group so only the "
            "sampled lisa_num_layers decoder layers train — the always-on set "
            "is the majority of LISA's memory, so this is the knob that buys "
            "the memory saving (#377). It is a real trade: the always-on set "
            "may be load-bearing for quality, so measure both ways."
        ),
    )

    @field_validator("lisa_num_layers", "lisa_interval_steps", mode="before")
    @classmethod
    def _validate_lisa_ints(cls, v: Any) -> Any:
        """v0.71.34 #267 — reject bool-as-int (bool subclasses int). Mirrors the
        v0.41.0 ``expand_layers`` / v0.50.0 GRPO numeric-field policy."""
        if isinstance(v, bool):
            raise ValueError("LISA integer fields must be int, not bool")
        return v

    # v0.72.0 BETA — Layer streaming. The frozen base lives in CPU RAM and is
    # streamed into a small pool of pre-allocated VRAM buffers one decoder
    # layer at a time, so peak VRAM is bounded by ONE layer instead of the
    # whole model. Only the LoRA adapters, their grads and optimizer state stay
    # resident. See soup_cli.utils.layer_stream.
    stream_layers: bool = Field(
        default=False,
        description=(
            "BETA — stream the frozen base layer-by-layer from CPU RAM so a "
            "model larger than VRAM can be fine-tuned. Supports sft, dpo, orpo, "
            "simpo, kto, bco and ipo, including task='preference' with a single "
            "preference_loss of dpo, orpo, simpo, bco or ipo. Requires transformers + "
            "text + quantization='none' or '4bit', LoRA and a concrete batch_size. "
            "Weighted preference_loss_weights do not stream yet."
        ),
    )
    l2l: bool = Field(
        default=False,
        description=(
            "BETA. Layer-to-layer (L2L) execution for sft and dpo with stream_layers: each "
            "streamed decoder layer is loaded once per optimizer step and runs all "
            "k micro-batches, then the optimizer takes one step on the adapters. k is "
            "gradient_accumulation_steps by default. Needs stream_layers=true and a Llama, "
            "Mistral or (with stream_expert_layout='per_expert') DeepSeek-V3-family "
            "model. Runs on one GPU unless l2l_split_gpus is set; a MoE model with the "
            "fused expert layout is refused. k=1 behaves like plain streaming. A bool only: "
            "1 or 'yes' is refused."
        ),
    )
    l2l_spill_dir: Optional[str] = Field(
        default=None,
        description=(
            "BETA — where training.l2l spills activations that do not fit the host-RAM "
            "budget. Default: a '_l2l_spill' folder in the run's output directory. It "
            "must resolve under $HOME, the working directory or the temp directory "
            "(realpath, so symlinks and Windows short names cannot step outside), and "
            "is refused at launch on RAM-backed, overlay and network filesystems and on "
            "a drive without room. Only valid with training.l2l=true."
        ),
    )
    l2l_split_gpus: int = Field(
        default=1,
        ge=1,
        le=8,
        description=(
            "BETA. Split a dense SFT L2L window across this many visible CUDA devices in "
            "one process. Values above 1 require training.l2l=true and zero dropout, and "
            "at most gradient_accumulation_steps (one device per micro-batch; a short last "
            "window uses fewer). Launch without --gpus. The VRAM pre-flight measures the "
            "primary GPU only."
        ),
    )
    l2l_split_overlap: bool = Field(
        default=False,
        description=(
            "BETA. Copy split L2L weights and activations on separate CUDA streams. "
            "Can increase GPU memory use. Requires multiple GPUs in a split SFT window."
        ),
    )
    l2l_split_defer_read: bool = Field(
        default=False,
        description=(
            "BETA. Queue a split L2L layer's compute before asking for the next layer. "
            "Requires multiple GPUs in a split SFT window."
        ),
    )
    l2l_activation_codec: Literal["none", "fp8_e4m3", "fp8_e4m3_block64"] = Field(
        default="none",
        description=(
            "BETA — how training.l2l stores the activations between layers. 'none' keeps "
            "them in the compute dtype. The CLI launch currently requires 'none'. "
            "'fp8_e4m3' uses per-row scales. 'fp8_e4m3_block64' uses 64-channel blocks "
            "and requires training.l2l_routing_oracle=true. Both FP8 codecs are lossy. "
            "The value is recorded in the run's l2l_recipe.json, and a resume with "
            "another codec is refused. Only valid with training.l2l=true."
        ),
    )
    l2l_auto_k: bool = Field(
        default=False,
        description=(
            "BETA — let the memory planner pick the largest k that fits host RAM, up to "
            "gradient_accumulation_steps. Requires DeepSeek-V3 per_expert streaming, "
            "a fixed batch_size and RAM-only activations on CPU FP32 or CUDA BF16. "
            "Off: k = gradient_accumulation_steps. Only valid with training.l2l=true. "
            "A bool only: 1 or 'yes' is refused."
        ),
    )
    l2l_two_read_experts: bool = Field(
        default=False,
        description=(
            "EXPERIMENTAL — under training.l2l with a per_expert MoE cache, replay each "
            "layer's routing decisions in the checkpoint recompute so a routed expert is "
            "read in the forward and in its own backward, not a third time in the "
            "recompute. Needs training.l2l=true and stream_expert_layout='per_expert'. "
            "Off by default. A bool only: 1 or 'yes' is refused."
        ),
    )
    l2l_grouped_expert_routes: bool = Field(
        default=False,
        description=(
            "EXPERIMENTAL — under training.l2l with a per_expert MoE cache, find each "
            "streamed MoE layer's hit experts and their token rows with one nonzero "
            "instead of one per expert. Needs training.l2l=true and "
            "stream_expert_layout='per_expert'. Off by default. A bool only: 1 or 'yes' "
            "is refused."
        ),
    )
    l2l_route_preserving_mbr: bool = Field(
        default=False,
        description=(
            "EXPERIMENTAL — group streamed DeepSeek-V3 routed experts across L2L micro-batches. "
            "Attention and routing still run per micro-batch. Requires training.l2l=true, "
            "stream_expert_layout='per_expert', l2l_two_read_experts=true and "
            "l2l_grouped_expert_routes=true. Off by default."
        ),
    )
    l2l_mbr_group_size: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Number of micro-batches per routed-expert group. Requires "
            "l2l_route_preserving_mbr=true and cannot exceed gradient_accumulation_steps. "
            "Null uses the full L2L window."
        ),
    )
    l2l_mbr_split_backward: bool = Field(
        default=False,
        description=(
            "EXPERIMENTAL — under l2l_route_preserving_mbr, differentiate grouped experts "
            "first, then backpropagate through the rest of the layer per micro-batch in L2L "
            "order. Excludes l2l_mbr_ordered_backward and deferred decoder forward hooks."
        ),
    )
    l2l_mbr_ordered_backward: bool = Field(
        default=False,
        description=(
            "EXPERIMENTAL — under l2l_route_preserving_mbr, build the recompute graph in "
            "reverse micro-batch order so a single backward per MoE layer visits the "
            "micro-batches in L2L order. Excludes l2l_mbr_split_backward."
        ),
    )
    stream_experts: Optional[ExpertStreamConfig] = Field(
        default=None,
        description=(
            "Opt-in bounded grouped compute for frozen routed experts. "
            "Requires training.l2l=true and stream_expert_layout='per_expert'."
        ),
    )
    stream_expert_gemm: Literal["native", "batch_invariant", "segmented", "lt_fused"] = Field(
        default="native",
        description=(
            "EXPERIMENTAL — 'batch_invariant' uses fixed-order CUDA Triton GEMM and "
            "'segmented' uses native GEMM per micro-batch with a direct expert backward. "
            "'lt_fused' opts into exact segmented cuBLASLt on CUDA sm_80+ with PyTorch 2.14.x. "
            "All three require training.l2l=true, stream_expert_layout='per_expert' and "
            "l2l_route_preserving_mbr=true."
        ),
    )
    stream_expert_gemm_strict: Optional[StrictBool] = Field(
        default=None,
        description=(
            "Only for stream_expert_gemm='lt_fused'. Null or true makes extension build errors "
            "fatal. False warns once and allows an ATen CUDA or native segmented fallback."
        ),
    )
    l2l_routing_oracle: bool = Field(
        default=False,
        description=(
            "EXPERIMENTAL — replay the native DeepSeek-V3 router's forward routes and scores "
            "during MBR backward. Requires l2l_route_preserving_mbr=true, frozen routers "
            "and l2l_activation_codec='none' at CLI launch."
        ),
    )
    stream_source: Literal["auto", "ram", "disk"] = Field(
        default="auto",
        description=(
            "Where the streamed base lives. 'ram' (the only tier implemented in "
            "v0.72.0) pins the base in CPU RAM; 'disk' is the v0.72.3 overflow "
            "tier; 'auto' picks RAM only when the store fits free-RAM headroom "
            "and the store plus resident extras fits the physical RAM ceiling."
        ),
    )
    stream_ngram_source: Literal["auto", "ram", "disk"] = Field(
        default="auto",
        description=(
            "Where Qwen4-Exp's frozen PLE N-gram embedding lives while layer "
            "streaming. 'disk' gathers only requested rows from the original "
            "safetensors through a read-only mmap; 'ram' keeps the table in "
            "CPU RAM; 'auto' uses RAM only when the table and selected base "
            "tier plus resident extras fit within free-RAM headroom and the "
            "physical RAM ceiling. oMLX/oQ affine PLE tables require 'disk' "
            "(or 'auto') so only selected rows are dequantized. A non-default "
            "value warns when the checkpoint has no external PLE table."
        ),
    )
    stream_buffers: int = Field(
        default=DEFAULT_STREAM_BUFFERS,
        ge=MIN_STREAM_BUFFERS,
        le=MAX_STREAM_BUFFERS,
        description=(
            "Pre-allocated VRAM layer buffers. 2 = double buffering, which is "
            "what lets the next layer load while the current one computes. A "
            "single buffer cannot overlap load with compute."
        ),
    )

    @field_validator("stream_buffers", mode="before")
    @classmethod
    def _validate_stream_buffers_int(cls, v: Any) -> Any:
        """v0.72.0 — reject bool-as-int (bool subclasses int)."""
        if isinstance(v, bool):
            raise ValueError("training.stream_buffers must be an int, not bool")
        return v

    # #971 — depth of the async disk-tier reader's background lookahead. NOT
    # the same quantity as stream_buffers (VRAM buffers): this is HOST-side
    # pinned-memory staging ahead of the disk read. One staging slot is always
    # held by the layer currently being consumed, so a setting of N stages
    # N-1 layers ahead of it, not N — measured across settings 1/2/4/8 giving
    # 0/1/3/7 layers staged ahead, on both forward and backward passes. A
    # description that promised N layers of lookahead from a setting of N
    # would repeat the exact defect #748 exists to catch: a documented number
    # that does not do what it says.
    stream_read_ahead: int = Field(
        default=DEFAULT_STREAM_READ_AHEAD,
        ge=MIN_STREAM_READ_AHEAD,
        le=MAX_STREAM_READ_AHEAD,
        description=(
            "Layers the async disk tier stages ahead on its background "
            "thread. One staging slot is always held by the layer currently "
            "being consumed, so a setting of N stages N-1 layers ahead, not "
            "N: 1 = the read merely leaves the compute thread (nothing "
            "staged ahead of the one in use), 2 = one layer in flight while "
            "one is consumed, up to "
            f"{MAX_STREAM_READ_AHEAD - 1} staged ahead at the maximum "
            f"setting of {MAX_STREAM_READ_AHEAD}. Each level costs one layer "
            "of pinned host memory, which is 441 MB on a 70B."
        ),
    )

    @field_validator("stream_read_ahead", mode="before")
    @classmethod
    def _validate_stream_read_ahead_int(cls, v: Any) -> Any:
        """Reject bool-as-int (bool subclasses int), mirrors stream_buffers."""
        if isinstance(v, bool):
            raise ValueError("training.stream_read_ahead must be an int, not bool")
        return v

    stream_pin: Optional[bool] = Field(
        default=None,
        description=(
            "Force the page-locked (pinned) host memory on or off — the RAM "
            "tier's base store, or the disk tier's async-reader host staging "
            "(#971). None (the default) lets the box decide: it attempts to "
            "page-lock that memory and falls back to pageable — announcing "
            "the cost — when the host cannot page-lock it. 'false' forces "
            "the pageable store, the only known escape hatch when a pinning "
            "path is suspect (it was the sole mitigation while #331 was "
            "live). 'true' forces pinning and REFUSES the run rather than "
            "silently degrading if the box cannot page-lock it: on the RAM "
            "tier naming the store size, on the disk tier naming "
            "training.stream_read_ahead as the depth that decides how much "
            "staging gets locked — page-locking is worth up to 6.56x "
            "measured throughput, so a silent fallback spends the whole "
            "margin the feature exists to provide. Non-CUDA targets (CPU or "
            "MPS) are the one case pinning stays INAPPLICABLE: 'true' is "
            "announced there and the run proceeds with a pageable CPU "
            "source, so the key stays committable to a config shared "
            "between CUDA and non-CUDA boxes."
        ),
    )

    stream_vram_override: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Bytes to assume free instead of measuring "
            "torch.cuda.mem_get_info(). mem_get_info() is a device-level "
            "driver query, so it cannot see a per-process cap "
            "(set_per_process_memory_fraction, a MIG slice, a card another "
            "process is also using), so on that hardware the pre-flight sees the "
            "whole device's free VRAM regardless of what this process can "
            "actually use. Set this to replace the measured figure in either "
            "direction: raise it to let a known-safe over-prediction through, "
            "or lower it to make the pre-flight enforce a cap the driver "
            "itself cannot report."
        ),
    )

    @field_validator("stream_vram_override", mode="before")
    @classmethod
    def _validate_stream_vram_override_int(cls, v: Any) -> Any:
        """Reject bool-as-int (bool subclasses int), mirrors stream_buffers."""
        if isinstance(v, bool):
            raise ValueError("training.stream_vram_override must be an int (bytes), not bool")
        return v

    stream_vram_probe: bool = Field(
        default=False,
        description=(
            "Decide the layer-streaming VRAM pre-flight on a MEASUREMENT "
            "instead of the fitted formula. One real forward+backward runs at "
            "the configured shape after the streamed model is built, and its "
            "peak decides whether the run proceeds; the prediction is printed "
            "beside it so a divergence is visible. The formula under-predicts "
            "past seq 4352 (measured 0.934x the real peak at seq 5120 and "
            "0.787x at 6144), which is the direction that does not announce "
            "itself — an OOM on Linux, a silent spill to host memory on "
            "Windows. Against the probe the same formula reads 0.992x at seq "
            "4096 and 0.830x at 5120, because the probe itself runs "
            "12.5-14.3% above the real training step — the direction that "
            "makes it safe as a gate. Off by default: it costs one step "
            "(1-5 s measured) and it can refuse a run the formula accepts. "
            "task='sft' only: the "
            "probe runs a plain causal-LM forward+backward, which IS the SFT "
            "step but not a preference loss. At the one preference shape "
            "measured it reads +13.5% high (probe 6.021 GB against a real "
            "DPO step's 5.304 GB) — the same safe direction it shows for SFT "
            "— but one shape is not a validation, so the restriction stands "
            "until it is measured across shapes."
        ),
    )
    stream_nf4_scale_cache: bool = Field(
        default=False,
        description=(
            "Keep each streamed NF4 weight's expanded fp32 block scales on the "
            "compute device after its first use. A double-quantised weight stores "
            "its scales as 8-bit codes plus a nested scale and offset, and "
            "bitsandbytes' dequantise + linear path expands them on every visit "
            "(forward and checkpoint recompute): two extra kernels and a "
            "temporary per projection. The base is frozen, so the expansion is "
            "done once per (layer, weight) and reused; results are bit-identical. "
            "Costs 4 bytes per 64-element block of VRAM for the whole run (416 "
            "MiB on Mistral-7B), which the pre-flight charges up front. "
            "bitsandbytes' fused 4-bit GEMM path expands the scales inside its "
            "kernel and is left unchanged. Needs quantization='4bit' with "
            "double quantization (the default). Off by default."
        ),
    )
    stream_recompute: Literal["on", "off", "auto"] = Field(
        default="on",
        description=(
            "Whether a streamed decoder layer runs its forward a second time in "
            "the backward. 'on' (the default) is the shipped checkpoint recompute: "
            "activations are dropped after the forward and recomputed. 'off': "
            "every streamed layer keeps its activations instead (the backward "
            "still re-reads each layer's weights): a faster step where the step "
            "is compute-bound (the RAM tier), at the cost of every layer's "
            "activations in VRAM, which the formula pre-flight does not count "
            "(stream_vram_probe measures it). 'auto': before training, one "
            "synthetic forward+backward at the configured batch_size x "
            "data.max_length measures one layer's retained bytes and the step's "
            "reserved peak; the LAST K layers keep their activations and the rest "
            "recompute, K = (the smallest of 85% of the card, free + reserved "
            "VRAM and stream_vram_override) minus that peak, divided by the "
            "layer's bytes times the step's reserved/allocated ratio. Costs one "
            "step at setup; RAM tier and CUDA only, otherwise the recompute is "
            "kept. Gradients are the recompute's: measured bit-identical under "
            "deterministic algorithms. task='sft' only for 'off' and 'auto', and "
            "refused beside activation_offloading. With stream_cache_profile on the "
            "disk tier, 'auto' takes the retained suffix from the measured profile "
            "instead of keeping the recompute. YAML reads an unquoted on/off "
            "(and true/false, yes/no) as a boolean; true is taken as 'on' and "
            "false as 'off'."
        ),
    )

    @field_validator("stream_recompute", mode="before")
    @classmethod
    def _validate_stream_recompute_mode(cls, v: Any) -> Any:
        """YAML 1.1 reads an unquoted ``on``/``off`` (and yes/no/true/false) as a
        bool. Here the bool agrees with the mode (``stream_recompute: off`` = no
        recompute), so it is mapped back; an int, including 0/1, is refused."""
        if v is True:
            return "on"
        if v is False:
            return "off"
        if not isinstance(v, str):
            raise ValueError(
                "training.stream_recompute must be one of 'on', 'off', 'auto'; "
                f"got {type(v).__name__} {v!r}"
            )
        return v

    stream_resident_layers: Union[int, Literal["auto"]] = Field(
        default=0,
        description=(
            "Opt-in persistent decoder weights for streamed text SFT. 0 (the "
            "default) keeps ordinary streaming; a positive integer keeps a centred "
            "block of that many decoder layers resident on the GPU, so they are "
            "never re-read; 'auto' measures the configured forward+backward peak "
            "and selects the layers that fit a conservative VRAM budget (the "
            "smaller of 85% of the card and free + reserved VRAM, or "
            "stream_vram_override, minus the measured peak, a setup reserve and an "
            "estimated optimizer state). CUDA with the RAM tier or the async SSD "
            "source, dense decoders only. A GPU-resident layer skips its SSD reads "
            "and is excluded from the stream_ram_cache_mb hotset. 'auto' falls back "
            "to ordinary streaming where it cannot measure, a positive count refuses "
            "instead. The RAM-tier host store is retained. Setup probes preserve RNG "
            "and do not update adapters. No speed guarantee. task='sft' with an AdamW "
            "optimizer only, and refused beside activation_offloading and a "
            "non-default stream_recompute (stream_recompute='auto' is allowed with "
            "stream_cache_profile, which probes the retained suffix after the "
            "resident layers are installed)."
        ),
    )

    @field_validator("stream_resident_layers", mode="before")
    @classmethod
    def _validate_stream_resident_layers(cls, v: Any) -> Any:
        """A count is an int, never a bool (``True`` would read as one layer)."""
        v = _reject_boolean_numeric_field(cls, "stream_resident_layers", v)
        if v == "auto" and isinstance(v, str):
            return v
        if type(v) is not int or v < 0:
            raise ValueError(
                "training.stream_resident_layers must be 0, a positive int or 'auto'; "
                f"got {type(v).__name__} {v!r}"
            )
        return v

    stream_partial_ram: Optional[StreamPartialRamConfig] = Field(
        default=None,
        description=(
            "Experimental: keep a bounded prefix of the decoder layers in host RAM beside "
            "the async SSD reader, under an explicit host envelope. limit_bytes is the "
            "total allocation envelope. With training.l2l, Soup reserves the maximum "
            "RAM activation window in addition to reserved_bytes for other host consumers. "
            "Otherwise reserved_bytes also covers activations. cache_bytes caps the "
            "allocation for the cached layers. Dense Llama, unquantized, task='sft', "
            "stream_source='disk' only; an allocation envelope, not a process-RSS limit. "
            "Refused beside stream_ram_cache_mb and stream_resident_layers."
        ),
    )

    stream_ram_cache_mb: int = Field(
        default=0,
        ge=0,
        strict=True,
        description=(
            "Optional allocation ceiling in MiB for a persistent RAM hotset on the "
            "SSD streaming tier: the layers most re-read are loaded once and served "
            "from host RAM instead of the disk. 0 (the default) disables it. The "
            "layer count is selected automatically from the real allocation "
            "(arena rounding included), the current cgroup limits, 30% available-RAM "
            "slack and a 512 MiB runtime reserve, never above this ceiling. Does not "
            "change weights or GPU buffers. Refused with stream_source='ram', which "
            "already holds the complete store; on the 'auto' tier it applies only "
            "when the store spills to the disk tier."
        ),
    )

    stream_cache_profile: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=4096,
        description=(
            "Optional local JSON history of measured cache costs for dense CUDA "
            "disk-streamed SFT. It is an input to the placement the other stream "
            "fields already request, never a second switch: reuse picks the measured "
            "RAM/GPU placement that is cheapest for the Trainer's real update count "
            "(cold startup included) inside the stream_ram_cache_mb and "
            "stream_resident_layers ceilings, and with stream_recompute='auto' it may "
            "also keep a measured suffix of decoder layers' activations. Reuse "
            "keeps ordinary streaming when history is missing, stale or unmatched, "
            "or when driver identity is unavailable. Existing invalid files are "
            "refused by name during setup. Current memory admission stays mandatory. "
            "The path must stay under the home, working or temp directory. "
            "stream_recompute='off' is refused with it."
        ),
    )
    stream_cache_profile_mode: Literal["reuse", "record"] = Field(
        default="reuse",
        description=(
            "With stream_cache_profile: 'record' measures two warmup and six ordinary "
            "training updates under the requested placement and saves their costs "
            "(every update still trains); 'reuse' (the default) reads matching "
            "history without per-step timing. Only 'record' requires stream_cache_profile."
        ),
    )

    @field_validator("stream_cache_profile", mode="before")
    @classmethod
    def _validate_stream_cache_profile_path(cls, v: Any) -> Any:
        if v is None:
            return v
        if not isinstance(v, str) or not v.strip() or "\x00" in v or "://" in v:
            raise ValueError("training.stream_cache_profile must be a nonempty local path")
        from soup_cli.utils.paths import quote_path
        from soup_cli.utils.stream_cache_profile import profile_path_allowed

        if not profile_path_allowed(v):
            raise ValueError(
                f"training.stream_cache_profile {quote_path(v)} must stay under the home, "
                "working or temp directory"
            )
        return v

    stream_expert_layout: Literal["fused", "per_expert"] = Field(
        default="fused",
        description=(
            "How a MoE base's routed experts are streamed. 'fused' (the default) "
            "keeps each MoE layer's experts inside its layer file, so the largest "
            "layer bounds the card. 'per_expert' writes them to their own file, one "
            "pair of matrices per expert (NF4 per matrix under quantization='4bit'), "
            "and reads an expert only when the router picks it, again in the "
            "backward: the decoder-layer buffers hold the dense part alone, so the "
            "VRAM bound no longer grows with the expert count. Each routed expert "
            "is read about three times per step from the cache volume, so expect "
            "slower steps (an NVMe volume is recommended). Under quantization='4bit' "
            "the routed experts are NF4 here but stay at the stream dtype with "
            "'fused', so the two layouts train against numerically different "
            "bases. Admitted for DeepSeek-V3-family bases (model_type "
            "deepseek_v3); adapters on the routed experts (moe_lora) are refused "
            "with it."
        ),
    )

    stream_loss_chunk: Optional[int] = Field(
        default=None,
        ge=MIN_STREAM_LOSS_CHUNK,
        le=MAX_STREAM_LOSS_CHUNK,
        description=(
            "Tokens per chunk for the output head and the loss under layer "
            "streaming (#1693). Unset, the head builds the full [batch, seq, "
            "vocab] logits and the loss works on all of them, which is what "
            "caps the context length on a small card. Set, each chunk runs the "
            "head, takes its cross-entropy and the gradient on its hidden "
            "states, and drops its logits, so the logits term is vocab x chunk "
            "x batch whatever data.max_length is. It costs one more [batch, "
            "seq, hidden] tensor and a loop over the head. It gives up "
            "outputs.logits on a labelled forward, and equality to the last "
            "bit with an unchunked step: the per-token terms are the same, the "
            "order of the final sum is not. task='sft' only; refused beside "
            "use_cut_ce. With training.l2l the L2L window's head runs the same "
            "chunked loss."
        ),
    )

    @field_validator("stream_loss_chunk", mode="before")
    @classmethod
    def _validate_stream_loss_chunk_int(cls, v: Any) -> Any:
        """Reject bool-as-int (bool subclasses int), mirrors stream_buffers."""
        if isinstance(v, bool):
            raise ValueError("training.stream_loss_chunk must be an int (tokens), not bool")
        return v

    stream_disk_kind: Optional[Literal["nvme", "ssd", "hdd"]] = Field(
        default=None,
        description=(
            "Override the auto-detected disk media type for the streaming disk "
            "overflow tier. Detection classifies a device by a measured "
            "sequential read when the kernel's rotational flag is unreliable — "
            "virtio and other paravirtual disks report spinning with no media "
            "hint, so a fast cloud disk is otherwise refused (#365). Set this "
            "for the case where even that is wrong: 'nvme' forces the disk tier "
            "on, 'ssd'/'hdd' force it off. The resolved value is printed beside "
            "what was detected."
        ),
    )

    # Sample packing — pack multiple short samples into one sequence
    packing: bool = Field(
        default=False,
        description="Pack multiple short samples into one sequence for faster training",
    )
    # v0.37.0 — Multipack First-Fit-Decreasing bin-packing sampler
    multipack: bool = Field(
        default=False,
        description=(
            "Use FFD bin-packing sampler to maximise tokens-per-batch on "
            "uneven-length data. Mutually exclusive with packing. Only "
            "supported for sft / pretrain tasks (transformers backend). "
            "(v0.37.0)."
        ),
    )
    # Prefix-tree batches — tokens several examples share are computed once
    prefix_tree: bool = Field(
        default=False,
        description=(
            "Lay each training batch out as prefix trees: tokens that several "
            "examples begin with (one system prompt, one tool schema, one "
            "document) and that are not trained on are held once, with a 4D "
            "ancestor attention mask and tree-depth position ids. The loss and "
            "its gradient are those of the ordinary batch holding the same "
            "examples, to rounding; the step runs the trees' tokens instead of the sum of "
            "the examples' lengths. A step is still at most batch_size rows of "
            "data.max_length tokens. Needs untrained prompt tokens (e.g. "
            "data.train_on_responses_only) to have anything to share. "
            "task='sft' on the transformers backend only (refused on mlx "
            "and unsloth); works with "
            "stream_layers. Mutually exclusive with packing, multipack, "
            "stream_loss_chunk, neftune_alpha, curriculum and a non-zero "
            "lora.dropout (0.05 by default; set it to 0); a model that applies "
            "dropout in training is refused at setup. A bool only: 1 or 'yes' "
            "is refused."
        ),
    )
    # NEFTune — noisy embeddings for better fine-tuning
    neftune_alpha: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=50.0,
        description="NEFTune noise alpha (0-50). Adds noise to embeddings for better chat quality.",
    )
    # Training Intelligence — Part G of v0.25.0
    # Forgetting detection
    forgetting_detection: bool = Field(
        default=False,
        description=(
            "Staged, not enforced during training: enable periodic general-knowledge "
            "eval to detect catastrophic forgetting"
        ),
    )
    forgetting_eval_steps: int = Field(
        default=100, ge=10, le=10000,
        description="Staged, not enforced during training: run forgetting eval every N steps",
    )
    forgetting_threshold: float = Field(
        default=0.10, ge=0.01, le=0.50,
        description=(
            "Deprecated, no effect: nothing reads it (soup ship reads "
            "eval.ship.forgetting_threshold). Setting it away from the default warns "
            f"at load; refused as of v{UNCONSUMED_FIELD_REJECTION_VERSION}."
        ),
    )

    @field_validator("forgetting_threshold", mode="after")
    @classmethod
    def _warn_forgetting_threshold_has_no_effect(cls, value: float) -> float:
        """#1814: no check during training reads it; load it, unchanged, with a warning.

        The default is silent, as for the staged fields: a config Soup dumped carries
        it. ``eval.ship.forgetting_threshold`` is another field, read by ``soup ship``.
        """
        if value != cls.model_fields["forgetting_threshold"].default:
            warn_unconsumed_field(
                f"training.forgetting_threshold: {value!r}",
                "nothing reads it, and no check during training uses it",
                "Remove the line. For regression checks use `soup train --gate "
                "<suite.yaml>`; `soup ship` reads eval.ship.forgetting_threshold.",
            )
        return value

    forgetting_benchmark: Literal["mini_mmlu", "mini_common_sense", "mini_instruction"] = Field(
        default="mini_mmlu",
        description=(
            "Staged, not enforced during training: built-in mini benchmark for "
            "forgetting detection"
        ),
    )
    forgetting_stop: bool = Field(
        default=False,
        description="Staged, not enforced during training: stop on severe forgetting",
    )
    # Checkpoint intelligence
    checkpoint_intelligence: bool = Field(
        default=False,
        description=(
            "Staged, not enforced during training: track best checkpoints by quality"
        ),
    )
    checkpoint_eval_steps: int = Field(
        default=200, ge=50, le=10000,
        description="Staged, not enforced during training: evaluate checkpoint quality",
    )
    checkpoint_eval_metric: Literal["judge", "mmlu", "custom", "composite"] = Field(
        default="composite",
        description="Staged, not enforced during training: checkpoint quality metric",
    )
    checkpoint_eval_tasks: Optional[str] = Field(
        default=None,
        description=(
            "Staged, not enforced during training: JSONL tasks for checkpoint scoring"
        ),
    )
    checkpoint_keep_top: int = Field(
        default=3, ge=1, le=20,
        description="Staged, not enforced during training: keep top-N quality checkpoints",
    )
    early_stop_on_regression: bool = Field(
        default=False,
        description=(
            "Staged, not enforced during training: stop after consecutive regressions"
        ),
    )
    early_stop_patience: int = Field(
        default=2, ge=1, le=10,
        description=(
            "Staged, not enforced during training: regressions before stopping (1-10)"
        ),
    )
    # Eval-Gated Training — Part B of v0.26.0
    eval_gate: Optional["EvalGateConfig"] = Field(
        default=None,
        description="Optional EvalGateConfig — block training on regressions",
    )
    # Multi-GPU Mastery — v0.27.0
    use_fsdp2_compile: bool = Field(
        default=False,
        description=(
            "Enable torch.compile on top of FSDP2 for +20-30% training speed. "
            "Requires --fsdp, CUDA, and backend=transformers."
        ),
    )
    parallelism: Literal["data", "pipeline"] = Field(
        default="data",
        description=(
            "Distributed strategy: 'data' (DDP/FSDP/DeepSpeed) or 'pipeline' "
            "(pipeline parallel, v0.27.0 wiring only)."
        ),
    )
    pipeline_stages: int = Field(
        default=1, ge=1, le=16,
        description=(
            "Number of pipeline parallel stages. Ignored when "
            "parallelism='data'."
        ),
    )

    @model_validator(mode="after")
    def _validate_verifiable_reward(self) -> "TrainingConfig":
        """RLVR: reward_fn='verifiable' requires verifiable_domain.

        Comma-aware (v0.71.40 #311): ``"accuracy,verifiable"`` must fail at
        config-parse time exactly like the bare ``"verifiable"`` form, not only
        at trainer construction.
        """
        segments = (
            [s.strip() for s in self.reward_fn.split(",")]
            if isinstance(self.reward_fn, str)
            else []
        )
        if "verifiable" in segments and self.verifiable_domain is None:
            raise ValueError(
                "reward_fn='verifiable' requires verifiable_domain "
                "(one of: math, code, json_schema)"
            )
        return self

    @model_validator(mode="after")
    def _validate_grpo_stability_pairings(self) -> "TrainingConfig":
        """v0.50.0 Part D — surfaces probable footguns in stability knobs.

        ``mask_truncated_completions=True`` without ``tis_threshold`` is a
        no-op (the mask is built from the threshold). Reject loudly rather
        than silently no-op (mirrors v0.32.0 spike-recovery + watchdog
        cross-validator policy).
        """
        if self.mask_truncated_completions and self.tis_threshold is None:
            raise ValueError(
                "mask_truncated_completions requires tis_threshold to be set "
                "(the truncation mask is derived from the importance-sampling "
                "threshold)"
            )
        return self

    @field_validator(
        "ref_model_ema_alpha",
        "tis_threshold",
        "off_policy_mask_threshold",
        "replay_buffer_size",
        "grpo_delta",
        mode="before",
    )
    @classmethod
    def _reject_bool_on_grpo_numerics(cls, v: object, info: object) -> object:
        """v0.50.0 (tdd-guide HIGH fix) — explicit bool rejection on every
        numeric stability/RL knob. Matches v0.30.0 ``Candidate`` /
        v0.41.0 Part B ``lr_groups`` / v0.43.0 Part B ``Tournament`` policy.

        Pydantic v2 coerces ``True`` → ``1`` and ``False`` → ``0`` on int /
        float fields by default; that would silently accept a misconfigured
        YAML where a user typed ``true`` instead of a numeric literal.
        """
        if isinstance(v, bool):
            raise ValueError(
                f"{getattr(info, 'field_name', 'field')} must not be bool"
            )
        return v

    @field_validator("grpo_delta", mode="after")
    @classmethod
    def _validate_grpo_delta_finite(cls, v: Optional[float]) -> Optional[float]:
        """v0.50.0 Part A (security review fix) — explicit NaN/Inf rejection.

        Pydantic's ``gt=0.0, le=1.0`` incidentally rejects NaN (since
        ``NaN > 0.0`` is False), but the rejection is implicit. Make it
        explicit so a future Pydantic change cannot regress the guard.
        Mirrors v0.32.0 ``save_lr_finder_report`` / v0.47.0 Part A
        ``build_forge_plan`` policy.
        """
        if v is None:
            return v
        import math as _math

        if not _math.isfinite(v):
            raise ValueError("grpo_delta must be finite (no NaN/Inf)")
        return v

    @model_validator(mode="after")
    def _validate_grpo_variant_delta(self) -> "TrainingConfig":
        """v0.50.0 Part A / #744 — grpo_variant='two_sided' requires grpo_delta.

        grpo_variant='gspo' optionally accepts grpo_delta as sequence clipping radius.
        Setting grpo_delta on any other variant (or with no variant) is rejected.
        """
        if self.grpo_variant == "two_sided" and self.grpo_delta is None:
            raise ValueError(
                "grpo_variant='two_sided' requires grpo_delta "
                "(symmetric clipping radius, (0, 1])"
            )
        if self.grpo_delta is not None and self.grpo_variant not in ("two_sided", "gspo"):
            raise ValueError(
                "grpo_delta is only valid when grpo_variant is 'two_sided' or 'gspo'; "
                f"got grpo_variant={self.grpo_variant!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_cross_doc_attn_mask(self) -> "TrainingConfig":
        """packing_cross_doc_attn_mask never mapped to a valid TRL strategy."""
        if self.packing_cross_doc_attn_mask:
            raise ValueError(
                "packing_cross_doc_attn_mask is not supported: it never mapped "
                "to a valid TRL packing_strategy (allowlist is 'bfd', "
                "'bfd-requeue', or 'wrapped'). Use packing: true with a "
                "FlashAttention attn_implementation; TRL's default bfd "
                "strategy already isolates packed documents when FA is present"
            )
        return self

    @model_validator(mode="after")
    def _reject_kernel_auto_compose(self) -> "TrainingConfig":
        """Reject a selector that never applied the combination it reported."""
        if self.kernel_auto_compose:
            raise ValueError(
                "kernel_auto_compose is not supported: it benchmarks the same "
                "already-loaded model for every candidate and does not apply "
                "the selected flags. Set kernel_auto_compose: false and enable "
                "supported kernels explicitly with use_liger and/or use_flash_attn"
            )
        return self

    @model_validator(mode="after")
    def _validate_multipack_packing_exclusive(self) -> "TrainingConfig":
        """Multipack and packing are mutually exclusive — pick one (v0.37.0).

        Both rewrite the batch composition; running them together produces
        ill-defined sample boundaries. Plan: long term, multipack subsumes
        packing — but for v0.37.0 we keep them as separate opt-ins.
        """
        if self.multipack and self.packing:
            raise ValueError(
                "multipack and packing are mutually exclusive — "
                "pick one (multipack uses FFD bin-packing; packing "
                "uses TRL's basic packer). For most uses, multipack=true "
                "is the better choice."
            )
        return self

    @field_validator("prefix_tree", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_prefix_tree_is_bool(cls, v, info: ValidationInfo):
        """``prefix_tree: 1`` or ``yes`` (a quoted one) is refused instead of
        being coerced to ``true``: the switch changes how every step is laid
        out, so it is turned on by a bool only."""
        if isinstance(v, bool):
            return v
        raise TypeError(
            f"training.{info.field_name} must be true or false, got "
            f"{type(v).__name__} {v!r}"
        )

    @field_validator(
        "l2l", "l2l_auto_k", "l2l_two_read_experts", "l2l_grouped_expert_routes",
        "l2l_route_preserving_mbr", "l2l_mbr_split_backward", "l2l_mbr_ordered_backward",
        "l2l_split_overlap", "l2l_split_defer_read",
        "l2l_routing_oracle",
        mode="before",
    )
    @classmethod
    @_type_error_as_value_error
    def _validate_l2l_switch_is_bool(cls, v, info: ValidationInfo):
        """``l2l: 1`` or ``yes`` is refused instead of being coerced to ``true``: the
        switch replaces the training step, so it is turned on by a bool only."""
        if isinstance(v, bool):
            return v
        raise TypeError(
            f"training.{info.field_name} must be true or false, got "
            f"{type(v).__name__} {v!r}"
        )

    @field_validator("l2l_mbr_group_size", mode="before")
    @classmethod
    def _validate_l2l_mbr_group_size(cls, value: Any) -> Any:
        if value is None or type(value) is int:
            return value
        if isinstance(value, bool):
            # The wording every numeric training field uses for a bool.
            raise ValueError("training.l2l_mbr_group_size must be an int, not a bool")
        raise ValueError(
            "training.l2l_mbr_group_size must be an integer or null, got "
            f"{type(value).__name__} {value!r}"
        )

    @field_validator("l2l_spill_dir")
    @classmethod
    def _validate_l2l_spill_dir(cls, value: Optional[str]) -> Optional[str]:
        # Shape only. Where the directory may live (realpath + commonpath against
        # $HOME, $CWD and $TMPDIR) is checked at launch by utils/l2l_spill.py, which
        # also needs the filesystem.
        if value is None:
            return None
        if not value.strip():
            raise ValueError("training.l2l_spill_dir must be a non-empty path")
        if "\x00" in value:
            raise ValueError("training.l2l_spill_dir must not contain null bytes")
        if len(value) > 4096:
            raise ValueError("training.l2l_spill_dir must be <= 4096 chars")
        return value

    @model_validator(mode="after")
    def _validate_prefix_tree_exclusive(self) -> "TrainingConfig":
        """``prefix_tree`` decides which examples share a row, as packing and
        multipack do; two of them at once have no defined result.

        ``stream_loss_chunk`` is refused beside it until the chunked loss has
        been checked on prefix-tree rows: it is correct by construction (a row
        is still scored by the row shift), but not measured.

        ``neftune_alpha`` changes the loss on a prefix-tree row (its noise
        depends on the row length), and ``curriculum`` sets an order the
        sampler would replace: both are refused rather than quietly altered.
        """
        if not self.prefix_tree:
            return self
        others = [name for name in ("packing", "multipack") if getattr(self, name)]
        if others:
            raise ValueError(
                f"training.prefix_tree cannot be combined with {' and '.join(others)}: "
                "each of them decides which examples share a row. Keep one."
            )
        if self.stream_loss_chunk is not None:
            raise ValueError(
                "training.prefix_tree cannot be combined with training.stream_loss_chunk "
                "yet: the chunked loss has not been checked on prefix-tree rows. "
                "Remove one of the two."
            )
        if self.stream_layers and self.use_cut_ce:
            raise ValueError(
                "training.prefix_tree cannot be combined with training.use_cut_ce under "
                "training.stream_layers yet: the streamed Cut Cross-Entropy loss has not "
                "been checked on prefix-tree rows. Remove one of the two."
            )
        if self.neftune_alpha is not None:
            raise ValueError(
                "training.prefix_tree cannot be combined with training.neftune_alpha: "
                "NEFTune scales its noise by the row length and draws it once per row "
                "token, so on a prefix-tree row (longer, with shared tokens) the noise "
                "is not the ordinary batch's. Remove one of the two."
            )
        if self.curriculum:
            raise ValueError(
                "training.prefix_tree cannot be combined with training.curriculum: the "
                "prefix-tree sampler orders the examples by their shared beginnings and "
                "shuffles its rows every epoch, which would drop the curriculum order "
                "without a word. Remove one of the two."
            )
        # The same test as trainer/sft.py's is_full_finetune (not imported: the
        # trainer module imports this one). Without an adapter, lora.dropout is
        # never applied.
        full_finetune = bool(self.unfrozen_parameters or self.lisa_enabled or self.lora.r == 0)
        if not full_finetune and self.lora.dropout:
            raise ValueError(
                f"training.prefix_tree cannot be combined with a LoRA dropout "
                f"(training.lora.dropout={self.lora.dropout!r}, 0.05 by default): an "
                "ordinary batch draws a dropout mask per example over a shared "
                "beginning, a prefix-tree row draws one for every example that shares "
                "it, so the loss would no longer be the ordinary batch's. Set "
                "training.lora.dropout: 0 or training.prefix_tree: false."
            )
        return self

    @model_validator(mode="after")
    def _validate_curriculum_dynamic_requires_curriculum(self) -> "TrainingConfig":
        """v0.48.0 Part A — dynamic curriculum telemetry uses the static
        curriculum bucketer; it cannot run alone."""
        if self.curriculum_dynamic and not self.curriculum:
            raise ValueError(
                "curriculum_dynamic requires curriculum=true "
                "(dynamic curriculum telemetry needs the static bucketer)."
            )
        # Cross-check: floor must leave room above uniform/N.
        if self.curriculum_dynamic:
            ceiling = 1.0 / max(self.curriculum_buckets, 1)
            if self.curriculum_dynamic_floor > ceiling:
                raise ValueError(
                    f"curriculum_dynamic_floor={self.curriculum_dynamic_floor} "
                    f"must be <= 1/curriculum_buckets ({ceiling:.4f})."
                )
        return self

    @field_validator(
        "yarn_factor",
        "yarn_attn_factor",
        "yarn_beta_fast",
        "yarn_beta_slow",
        mode="before",
    )
    @classmethod
    def _reject_bool_yarn(cls, value: Any) -> Any:
        """v0.49.0 Part A — bool is a subclass of int/float in Python; Pydantic
        would silently accept ``True``. Reject explicitly (project bool-as-int
        policy, mirrors v0.30.0 Candidate / v0.34.0 estimate_run_cost_usd)."""
        if isinstance(value, bool):
            raise ValueError(
                "bool is not a valid value for a YaRN tunable (use a real number)"
            )
        return value

    @field_validator("rope_scaling_type", mode="before")
    @classmethod
    def _refuse_longrope(cls, value: Any) -> Any:
        """#1239 — ``longrope`` can extend no checkpoint, so it is refused in any
        spelling ahead of the Literal check, with the reason instead of a list of
        the other types."""
        if isinstance(value, str):
            squashed = "".join(value.split()).lower().replace("_", "").replace("-", "")
            if squashed == "longrope":
                raise ValueError(LONGROPE_REFUSAL)
        return value

    @model_validator(mode="after")
    def _validate_yarn_fields_require_yarn_type(self) -> "TrainingConfig":
        """v0.49.0 Part A — yarn_* fields are no-ops unless
        ``rope_scaling_type='yarn'``. Surface the misconfig loudly at config
        load rather than silently dropping the values.
        """
        yarn_fields = {
            "yarn_factor": self.yarn_factor,
            "yarn_attn_factor": self.yarn_attn_factor,
            "yarn_beta_fast": self.yarn_beta_fast,
            "yarn_beta_slow": self.yarn_beta_slow,
        }
        set_fields = [name for name, value in yarn_fields.items() if value is not None]
        if set_fields and self.rope_scaling_type != "yarn":
            raise ValueError(
                f"{', '.join(set_fields)} only apply when rope_scaling_type='yarn' "
                f"(got rope_scaling_type={self.rope_scaling_type!r})."
            )
        return self

    @model_validator(mode="after")
    def _validate_longlora_ring_attn_exclusive(self) -> "TrainingConfig":
        """v0.49.0 Part C — LongLoRA's S² shifted-sparse attention is a custom
        forward override that conflicts with ring/FA-v3 custom-mask attention
        paths. Unreachable while ``_refuse_longlora`` refuses the field (#1240)."""
        if self.use_longlora and self.use_ring_attention:
            raise ValueError(
                "use_longlora is incompatible with use_ring_attention "
                "(both rewrite the attention kernel — pick one)."
            )
        return self

    @model_validator(mode="after")
    def _validate_spike_recovery_requires_watchdog(self) -> "TrainingConfig":
        """Spike recovery is a watchdog hook — it needs the watchdog enabled."""
        if self.loss_spike_recovery and not self.loss_watchdog:
            raise ValueError(
                "loss_spike_recovery requires loss_watchdog=true "
                "(spike recovery is triggered by the watchdog)"
            )
        return self

    @field_validator("quantization_aware")
    @classmethod
    def _refuse_int8_qat(
        cls, value: Union[bool, Literal["fp8", "quest"]]
    ) -> Union[bool, Literal["fp8", "quest"]]:
        """#1222 — ``true`` is refused: it never ran quantization-aware training.

        Where it was applied (the transformers model setup of the sft, dpo,
        kto, orpo, ipo, bco, simpo, grpo, ppo and pretrain trainers, which
        ``task: tts`` and ``task: preference`` also run), it handed
        torchao's ``Int8WeightOnlyConfig``, a post-training weight-only
        quantizer, to ``quantize_`` after LoRA, over every ``nn.Linear``
        including ``lora_A``/``lora_B``, and froze them all: a LoRA run had
        nothing left to train, and every run tested through ``soup train``
        exited 1. Elsewhere it was not applied at all: ``backend: mlx`` warned
        and trained without it, no ``_setup_unsloth`` calls it (#1248), the
        other tasks' trainers never read it, and neither do SFT's audio and
        layer-streaming paths.

        This runs after pydantic's own coercion, so every spelling the field
        reads as ``True`` (``yes``, ``on``, ``1``, ``"true"`` ...) is caught by
        one comparison. ``fp8`` and ``quest`` never reach that path: FP8 goes
        through ``utils/fp8.py`` and QuEST through ``utils/quest.py``.
        """
        if value is True:
            raise ValueError(
                "training.quantization_aware: true is refused (#1222): int8 "
                "quantization-aware training is not implemented. Where it was "
                "applied, it ran torchao's post-training int8 weight-only "
                "quantization over every Linear layer after LoRA, adapter "
                "included, and froze them all: a LoRA run had zero trainable "
                "parameters, and every run tested failed. Elsewhere, including "
                "backend: mlx and backend: unsloth, it was not applied at all. "
                "Remove the key or set it to false. quantization_aware: fp8 and "
                "quantization_aware: quest are unaffected; they use their own "
                "code paths."
            )
        return value

    @model_validator(mode="after")
    def _validate_prequantized_no_qat(self) -> "TrainingConfig":
        """v0.38.0 — Pre-quantized formats + QAT is incompatible.

        GPTQ / AWQ / HQQ / AQLM / EETQ / MXFP4 / FP8 checkpoints all carry
        their own scale; routing them through torchao QAT or float8 prepare
        would corrupt the dequantized weights. Mirrors LlamaFactory's similar
        guard at quantization.py:117 / :199 / :211.
        """
        from soup_cli.utils.quant_menu import is_quant_menu_format

        if is_quant_menu_format(self.quantization) and self.quantization_aware:
            raise ValueError(
                f"quantization={self.quantization!r} is incompatible with "
                f"quantization_aware ({self.quantization_aware!r}). "
                "Pre-quantized checkpoints carry their own scale; "
                "QAT/FP8 prepare cannot compose. Set quantization_aware: false."
            )
        return self

    @model_validator(mode="after")
    def _validate_bnb_quant_storage_only_with_4bit(self) -> "TrainingConfig":
        """v0.38.0 Part G — bnb_4bit_quant_storage applies only to BNB 4-bit.
        Setting it on any other format is a silent no-op — fail fast. MXFP4
        is transformers' own format, not a BNB 4-bit variant (#1466).
        """
        if self.bnb_4bit_quant_storage is None:
            return self
        if self.quantization != "4bit":
            raise ValueError(
                f"bnb_4bit_quant_storage={self.bnb_4bit_quant_storage!r} "
                f"requires quantization '4bit', got {self.quantization!r}."
            )
        return self

    @model_validator(mode="after")
    def _validate_fp8_recipe_requires_fp8(self) -> "TrainingConfig":
        """fp8_recipe is only meaningful when quantization_aware='fp8'."""
        if self.fp8_recipe != "tensorwise" and self.quantization_aware != "fp8":
            raise ValueError(
                f"fp8_recipe='{self.fp8_recipe}' requires quantization_aware='fp8'. "
                "Either set quantization_aware: 'fp8' or remove the fp8_recipe field."
            )
        return self

    @field_validator("optimizer")
    @classmethod
    def _validate_optimizer(cls, value: str) -> str:
        """v0.41.0 Part A — optimizer allowlist."""
        from soup_cli.utils.optimizer_zoo import validate_optimizer_name

        return validate_optimizer_name(value)

    @field_validator("lr_groups", mode="before")
    @classmethod
    def _validate_lr_groups(cls, value):
        """v0.41.0 Part B — parse + validate lr_groups."""
        if value is None:
            return None
        from soup_cli.utils.lr_groups import parse_lr_groups

        parsed = parse_lr_groups(value)
        if parsed is None:
            return None
        # Re-emit as the raw schema shape (list of {pattern, lr} dicts) so
        # round-tripping through model_dump preserves user-visible structure.
        return [{"pattern": g.pattern, "lr": g.lr} for g in parsed]

    @field_validator("freeze_trainable_layers", mode="before")
    @classmethod
    def _validate_freeze_trainable_layers(cls, value):
        """v0.41.0 Part C — magnitude capped at 1000."""
        if value is None:
            return None
        from soup_cli.utils.block_expansion import (
            validate_freeze_trainable_layers,
        )

        return validate_freeze_trainable_layers(value)

    @field_validator("expand_layers", mode="before")
    @classmethod
    def _validate_expand_layers_field(cls, value):
        """v0.41.0 Part C — block expansion bounds + bool rejection.

        Pydantic's `Field(ge=1, le=64)` accepts ``True`` (subclass of int);
        the explicit validator rejects bool and routes through the shared
        helper so the int bounds stay single-source-of-truth.
        """
        if value is None:
            return None
        from soup_cli.utils.block_expansion import validate_expand_layers

        return validate_expand_layers(value)

    @model_validator(mode="after")
    def _validate_load_in_aliases(self) -> "TrainingConfig":
        """v0.41.0 Part C — load_in_8bit / load_in_16bit aliases.

        Mutually exclusive. When set to True, they override ``quantization``
        only if the user did not explicitly pick a Quant Menu format
        (gptq / awq / hqq:* / aqlm / eetq / mxfp4 / fp8). Mixing alias=True
        with Quant Menu raises rather than silently overriding the explicit
        pick. Uses ``is True`` (project policy) so an explicit ``False``
        from the user is treated as "no preference", never silently
        rewriting the field.
        """
        l8 = self.load_in_8bit
        l16 = self.load_in_16bit
        if l8 is True and l16 is True:
            raise ValueError(
                "load_in_8bit and load_in_16bit are mutually exclusive — "
                "pick one."
            )
        if l8 is not True and l16 is not True:
            return self
        # Defer the import: utils.quant_menu is loaded lazily elsewhere.
        from soup_cli.utils.quant_menu import is_quant_menu_format

        if is_quant_menu_format(self.quantization):
            raise ValueError(
                f"load_in_8bit / load_in_16bit cannot be combined with "
                f"quantization={self.quantization!r} (Quant Menu format). "
                "Either remove the alias or set quantization to '4bit', "
                "'8bit', or 'none'."
            )
        # Direct assignment routes through Pydantic v2 BaseModel.__setattr__
        # so any future field_validator on ``quantization`` still fires.
        # ``object.__setattr__`` would silently bypass that path.
        if l8 is True and self.quantization != "8bit":
            self.quantization = "8bit"
        elif l16 is True and self.quantization != "none":
            self.quantization = "none"
        return self

    @model_validator(mode="after")
    def _validate_block_expansion_pair(self) -> "TrainingConfig":
        """v0.41.0 Part C — expand_layers + freeze_trainable_layers pair."""
        if self.expand_layers is not None and self.freeze_trainable_layers is None:
            raise ValueError(
                "expand_layers requires freeze_trainable_layers (LLaMA Pro "
                "freezes the original layers and trains only the new blocks). "
                f"Set freeze_trainable_layers: {self.expand_layers}."
            )
        if self.expand_layers is None and self.freeze_trainable_layers is not None:
            raise ValueError(
                "freeze_trainable_layers only applies together with "
                "expand_layers (LLaMA Pro block expansion), where it must equal "
                "expand_layers and trains only the appended blocks. Without "
                "expand_layers nothing reads it, so the run trains as if it were "
                "unset. Remove it, or set expand_layers: <int> to append new blocks."
            )
        if (
            self.expand_layers is not None
            and self.freeze_trainable_layers is not None
            and self.freeze_trainable_layers != self.expand_layers
        ):
            # #1409: the value was only ever read for its sign, so 1, 2 and 4
            # trained the same appended blocks and 0 or a negative value
            # silently trained the whole expanded model.
            raise ValueError(
                f"freeze_trainable_layers: {self.freeze_trainable_layers} does not "
                f"match expand_layers: {self.expand_layers}. With expand_layers "
                "set, freeze_trainable_layers freezes every parameter of the "
                "original model and trains only the appended blocks. It does not "
                "select the top-N or bottom-N layers, and 0 or a negative value "
                "does not switch the freeze off. "
                f"Set freeze_trainable_layers: {self.expand_layers}."
            )
        # The expand_layers + quantization rule is enforced by
        # SoupConfig._validate_expand_layers_quantization, which runs after
        # _resolve_quantization_for_unhonouring_tasks so it reads the resolved
        # value (an unset quantization on a #795 task has resolved to none by
        # then and must not be refused here on its unresolved 4bit default).
        return self

    @model_validator(mode="after")
    def _validate_lorafa_compat(self) -> "TrainingConfig":
        """#725 — LoRA-FA mutual exclusion with LoRA+, GaLore, and VeRA."""
        if self.use_lorafa and self.loraplus_lr_ratio is not None:
            raise ValueError(
                "training.use_lorafa and training.loraplus_lr_ratio are mutually exclusive: "
                "LoRA-FA freezes LoRA A matrices while LoRA+ tunes them with separate learning "
                "rates. Enable one, not both."
            )
        if self.use_lorafa and self.use_galore:
            raise ValueError(
                "training.use_lorafa and training.use_galore are mutually exclusive: "
                "LoRA-FA tunes LoRA B matrices while GaLore projects full-parameter gradients. "
                "Enable one, not both."
            )
        if self.use_lorafa and getattr(self.lora, "use_vera", False):
            raise ValueError(
                "training.use_lorafa and training.lora.use_vera are mutually exclusive: "
                "VeRA freezes random projection matrices and trains scaling vectors, "
                "so peft's create_lorafa_optimizer finds no trainable lora_* matrices "
                "and silently degrades to plain AdamW."
            )
        if self.use_lorafa and self.optimizer is not None and self.optimizer not in (
            "adamw_torch",
            "adamw",
            "adamw_torch_fused",
        ):
            raise ValueError(
                f"training.use_lorafa uses an AdamW-based gradient projection and is "
                f"incompatible with training.optimizer={self.optimizer!r}. Leave optimizer "
                f"unset (defaulting to adamw) or use 'adamw_torch'."
            )
        return self

    @model_validator(mode="after")
    def _validate_loraplus_compat(self) -> "TrainingConfig":
        """#1210 — refuse LoRA+ combinations that could only fail after the model loads.

        build_loraplus_optimizer (called by attach_loraplus_optimizer and by PPO's
        constructor injection) asks Trainer.get_optimizer_cls_and_kwargs(args) for the
        optimizer without a model, and transformers builds these three only from one.
        """
        if self.loraplus_lr_ratio is None:
            return self
        if self.optimizer in ("apollo_adamw", "lomo", "adalomo"):
            raise ValueError(
                f"training.loraplus_lr_ratio cannot be combined with "
                f"training.optimizer={self.optimizer!r}: LoRA+ builds its optimizer "
                f"without the model, and transformers can only build {self.optimizer} "
                f"from the model. Use an optimizer transformers can build without the "
                f"model (for example adamw_torch) or remove loraplus_lr_ratio."
            )
        # build_loraplus_optimizer also refuses this at runtime; here it fails
        # before the model is downloaded.
        if self.use_galore:
            raise ValueError(
                "training.loraplus_lr_ratio and training.use_galore are mutually exclusive: "
                "LoRA+ tunes LoRA A/B matrices while GaLore projects full-parameter "
                "gradients. Enable one, not both."
            )
        return self

    # ---- v0.61.0 Part A — Unlearning ---------------------------------------
    # Schema-only release: validators here are reused by the SoupConfig
    # cross-validator + UnlearnTrainerWrapper. Live trainer in v0.61.1.
    unlearn_method: Optional[Literal["npo", "simnpo", "rmu"]] = Field(
        default=None,
        description=(
            "Unlearning method backend — required when task='unlearn'. "
            "npo (Negative Preference Optimization, DPO-shaped negative-only "
            "loss); simnpo (length-normalised NPO without ref model); rmu "
            "(Representation Misdirection Unlearning, residual-stream noise)."
        ),
    )
    unlearn_alpha: Optional[float] = Field(
        default=None,
        description=(
            "Retain-set weighting in the unlearn loss (forget vs retain "
            "mixing coefficient). 0.0 = pure forget loss; higher values "
            "increasingly favour the retain set. Bounded [0.0, 10.0]. "
            "(v0.61.0)"
        ),
    )

    @field_validator("unlearn_method", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_unlearn_method(cls, v):
        """v0.61.0 Part A — bool / null-byte / oversize / case-insensitive
        normalisation via the shared helper.

        Mirrors v0.51.0 ``_normalize_hub`` / v0.52.0 ``_validate_reasoning_effort``
        policy of routing through the public ``validate_*`` helper at
        ``mode='before'`` so the schema and runtime helper agree on what's
        accepted.
        """
        if v is None:
            return None
        from soup_cli.utils.unlearning import validate_unlearn_method

        return validate_unlearn_method(v)

    @field_validator("unlearn_alpha", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_unlearn_alpha(cls, v):
        """v0.61.0 Part A — bool/NaN/Inf-rejected float bounded [0.0, 10.0]."""
        if v is None:
            return None
        from soup_cli.utils.unlearning import validate_unlearn_alpha

        return validate_unlearn_alpha(v)

    # ---- v0.62.0 Part B — RA-DIT (Retrieval-Augmented Dual Instruction
    # Tuning, Meta 2023). A YAML declares ``ra_dit_stage`` so a recipe locks
    # the right pairing; ``soup ra-dit`` runs the two stages.
    ra_dit_stage: Optional[Literal["retriever", "generator"]] = Field(
        default=None,
        description=(
            "RA-DIT pipeline stage. 'retriever' trains the sentence-"
            "transformer via the v0.16 embedding trainer; 'generator' "
            "runs RAFT-style SFT on `data.format='raft'`. Composes with "
            "the v0.62.0 Part A RAFT recipe. (v0.62.0 Part B)"
        ),
    )
    ra_dit_retriever_model: Optional[str] = Field(
        default=None,
        description=(
            "Optional retriever model id (e.g. "
            "`sentence-transformers/all-mpnet-base-v2`) used by the "
            "generator stage to pre-encode distractor docs. (v0.62.0 "
            "Part B)"
        ),
    )

    @field_validator("ra_dit_stage", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_ra_dit_stage(cls, v):
        """v0.62.0 Part B — case-insensitive normalisation via shared helper."""
        if v is None:
            return None
        from soup_cli.utils.ra_dit import validate_ra_dit_stage

        return validate_ra_dit_stage(v)

    @field_validator("ra_dit_retriever_model", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_ra_dit_retriever_model(cls, v):
        """v0.62.0 Part B — bool/null-byte/oversize rejection on retriever id."""
        if v is None:
            return None
        from soup_cli.utils.ra_dit import validate_ra_dit_retriever_model

        return validate_ra_dit_retriever_model(v)

    # ---- v0.62.0 Part D — Citation-faithful FT ----------------------------
    citation_faithful: bool = Field(
        default=False,
        description=(
            "Opt INTO citation-precision / recall scoring + a loss-mask "
            "rule that emphasises citation spans. Requires "
            "`data.format='raft'`; SFT and RAFT trainers apply the weighted "
            "citation-span mask."
        ),
    )
    citation_style: Optional[Literal["bracket", "inline", "footnote"]] = Field(
        default=None,
        description=(
            "Citation rendering style. 'bracket' = `[doc-1]` inline tag "
            "(canonical RAFT default), 'inline' = `(doc-1)`, and 'footnote' "
            "= `[^doc-1]`. Used by citation scoring and span masking."
        ),
    )
    citation_recall_threshold: Optional[float] = Field(
        default=None,
        description=(
            "Staged, not applied: a citation-recall threshold in [0.0, 1.0] that "
            "nothing gates a save or a run on, so setting it is refused at load "
            "(#761). (v0.62.0 Part D)"
        ),
    )

    @field_validator("citation_style", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_citation_style(cls, v):
        """v0.62.0 Part D — case-insensitive normalisation via shared helper."""
        if v is None:
            return None
        from soup_cli.utils.citation_faithful import validate_citation_style

        return validate_citation_style(v)

    @field_validator("citation_recall_threshold", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_citation_recall_threshold(cls, v):
        """v0.62.0 Part D — bool/NaN/Inf-rejected float bounded [0.0, 1.0]."""
        if v is None:
            return None
        from soup_cli.utils.citation_faithful import validate_citation_threshold

        return validate_citation_threshold(v)

    # ---- v0.62.0 Part E — GRACE codebook ----------------------------------
    grace_codebook: bool = Field(
        default=False,
        description=(
            "Reserve GRACE codebook configuration for training. Compatibility "
            "validation only: no trainer or knowledge-edit command consumes "
            "this field yet."
        ),
    )
    grace_codebook_size: Optional[int] = Field(
        default=None,
        description=(
            "Reserved GRACE codebook entry count. Required when "
            "grace_codebook=True and bounded [1, 100_000], but not consumed "
            "at runtime yet."
        ),
    )
    grace_codebook_dim: Optional[int] = Field(
        default=None,
        description=(
            "Reserved GRACE codebook entry dimension. Required when "
            "grace_codebook=True and bounded [1, 16_384], but not consumed "
            "at runtime yet."
        ),
    )

    @field_validator("grace_codebook_size", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_grace_codebook_size(cls, v):
        """v0.62.0 Part E — bool-rejected positive int <= MAX_CODEBOOK_SIZE."""
        if v is None:
            return None
        from soup_cli.utils.grace_codebook import validate_grace_codebook_size

        return validate_grace_codebook_size(v)

    @field_validator("grace_codebook_dim", mode="before")
    @classmethod
    @_type_error_as_value_error
    def _validate_grace_codebook_dim(cls, v):
        """v0.62.0 Part E — bool-rejected positive int <= MAX_CODEBOOK_DIM."""
        if v is None:
            return None
        from soup_cli.utils.grace_codebook import validate_grace_codebook_dim

        return validate_grace_codebook_dim(v)



class ShipConfig(BaseModel):
    """`soup ship` verdict config (v0.71.39) — mirrors ``EvalGateConfig``.

    Committing the gate config to ``soup.yaml`` (under ``eval.ship``) makes the
    SHIP / DON'T-SHIP decision reviewable in a PR diff and reproducible across
    runs. ``soup ship --config soup.yaml`` reads these as defaults; an explicit
    CLI flag always wins (CLI > config > hard default).
    """

    @field_validator("*", mode="before")
    @classmethod
    def _reject_boolean_numeric_inputs(cls, value: Any, info: Any) -> Any:
        return _reject_boolean_numeric_field(
            cls,
            info.field_name,
            value,
            exempt_fields=_SHIP_NUMERIC_BOOL_VALIDATOR_EXEMPTIONS,
        )

    task_eval: Optional[str] = Field(
        default=None,
        description="JSONL of leg-1 task-win eval tasks",
    )
    # Keep these values in sync with soup_cli.utils.ship_verdict.TASK_MODES.
    task_mode: Literal["metric", "judge_score", "pairwise", "reward"] = Field(
        default="metric",
        description=(
            "Leg-1 mode: metric | judge_score | pairwise (judge win-rate) | reward (a reward "
            "function scores each answer; needs reward_fn or --reward-fn)"
        ),
    )
    reward_fn: Optional[str] = Field(
        default=None,
        description=(
            "Reward function for task_mode reward: accuracy | format | verifiable:math | "
            "verifiable:json_schema | the path of a .py file, which soup ship EXECUTES as Python "
            "code (under the working directory, never a symlink): only name a file you trust. "
            "Only meaningful with task_mode reward; it is read by soup ship, never by soup train."
        ),
    )
    general_suite: Optional[str] = Field(
        default=None,
        description="Comma list of leg-2 benchmarks (default: bundled offline suite)",
    )
    forgetting_threshold: float = Field(
        default=0.05, ge=0.0, le=1.0,
        description="Max allowed leg-2 drop in absolute points before DON'T SHIP",
    )
    judge_model: Optional[str] = Field(
        default=None,
        description="Judge model URL for task_mode judge_score / pairwise",
    )
    baseline: Optional[str] = Field(
        default=None,
        description=(
            "registry://<id> | stamped baseline JSON "
            "({scores, provenance.scorer_revision}) of base leg-2 scores"
        ),
    )
    # v0.73.2 shipped `--noise-floor` (#376) without its config surface, so it
    # was the one gate-policy flag that could not be committed to soup.yaml
    # (#406). Bounds import from utils/config_bounds, which ship_verdict
    # re-exports to the CLI validator (_validate_noise_floor_flag), so the two
    # share one object.
    noise_floor: Optional[int] = Field(
        default=None,
        ge=MIN_NOISE_FLOOR_RUNS,
        le=MAX_NOISE_FLOOR_RUNS,
        description=(
            "Repeats of the BASE run used to measure a leg-2 noise floor; a "
            "leg-2 drop within the floor is treated as noise, not regression. "
            f"Bounded [{MIN_NOISE_FLOOR_RUNS}, {MAX_NOISE_FLOOR_RUNS}]. A live "
            "input: measured when producing evidence, refused under --evidence."
        ),
    )

    @field_validator("noise_floor", mode="before")
    @classmethod
    def _validate_noise_floor_int(cls, v: Any) -> Any:
        """Reject bool-as-int (bool subclasses int), mirrors stream_buffers and
        the ``--noise-floor`` CLI validator."""
        if isinstance(v, bool):
            raise ValueError("eval.ship.noise_floor must be an int, not bool")
        return v

    @field_validator("reward_fn", mode="before")
    @classmethod
    def _validate_ship_reward_fn(cls, v: Any) -> Any:
        """Shape only (containment and the hash are checked when ``soup ship`` runs): one plain
        non-blank string, no control character, at most 512 characters."""
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, str):
            raise ValueError(f"eval.ship.reward_fn must be a string, got {type(v).__name__}")
        if not v.strip():
            raise ValueError("eval.ship.reward_fn must not be blank")
        if len(v) > 512:
            raise ValueError("eval.ship.reward_fn must be <= 512 chars")
        if has_control_character(v):
            raise ValueError("eval.ship.reward_fn must not contain a control character")
        return v

    @model_validator(mode="after")
    def _validate_ship_reward_fn_needs_reward_mode(self) -> "ShipConfig":
        """A reward function beside another mode would never run: a footgun, refused."""
        if self.reward_fn is not None and self.task_mode != "reward":
            raise ValueError(
                f"eval.ship.reward_fn is set but eval.ship.task_mode is {self.task_mode!r}; "
                "reward_fn applies only to task_mode: reward (set the mode or remove the key)"
            )
        return self


class EvalConfig(BaseModel):
    """Evaluation configuration for auto-eval after training."""

    auto_eval: bool = Field(
        default=False,
        description="Run evaluation automatically after training completes",
    )
    benchmarks: Optional[List[str]] = Field(
        default=None,
        description="lm-evaluation-harness benchmark names to run",
    )
    custom_tasks: Optional[str] = Field(
        default=None,
        description="Path to custom eval JSONL file",
    )
    judge: Optional[dict] = Field(
        default=None,
        description="LLM-as-a-judge config: model, rubric, provider",
    )
    ship: Optional[ShipConfig] = Field(
        default=None,
        description="soup ship verdict defaults (task_eval / task_mode / reward_fn / "
        "general_suite / forgetting_threshold / judge_model / baseline / "
        "noise_floor)",
    )


# --- v0.71.26 reward-hack mitigation validation helpers ---

# Control tunables that are meaningless unless a mitigation mode is set. Setting
# any to a non-default value while reward_hack_mitigation='off' is a silent
# no-op footgun (mirrors the v0.70.0 minillm offenders-list policy). Extended
# per stage (Stage 2/3 tunables added with their fields).
# Stage-2 (PID-Lagrangian + rollback) tunables — meaningful only in
# pid_lagrangian mode. Setting one under any other mode is a no-op footgun.
_REWARD_HACK_STAGE2_DEFAULTS: dict[str, Any] = {
    "reward_hack_pid_kp": 0.5,
    "reward_hack_pid_ki": 0.1,
    "reward_hack_pid_kd": 0.05,
    "reward_hack_signal_target": 0.15,
    "reward_hack_integral_clamp": 1.0,
    "reward_hack_rollback": False,
    "reward_hack_rollback_patience": 3,
    "reward_hack_max_recovery_attempts": 2,
}

# Stage-3 (anti-gaming) tunables — meaningful for any non-off mode.
_REWARD_HACK_STAGE3_DEFAULTS: dict[str, Any] = {
    "reward_hack_signal_smoothing": "none",
    "reward_hack_smoothing_window": 8,
    "reward_hack_conservative_on_disagreement": False,
    "reward_hack_reward_shaping": False,
    "reward_hack_shaping_kind": "length",
    "reward_hack_shaping_strength": 0.0,
}

_REWARD_HACK_TUNABLE_DEFAULTS: dict[str, Any] = {
    "reward_hack_beta_floor": 0.02,
    "reward_hack_beta_ceil": 1.0,
    "reward_hack_trip_band": 0.30,
    "reward_hack_release_band": 0.10,
    "reward_hack_dwell_steps": 2,
    "reward_hack_release_patience": 3,
    "reward_hack_kl_gain": 1.5,
    # tuple (not list) so a caller cannot mutate this module-level default.
    "reward_hack_signals": ("info_rm",),
    **_REWARD_HACK_STAGE2_DEFAULTS,
    **_REWARD_HACK_STAGE3_DEFAULTS,
}


def _customized_reward_hack_tunables(tcfg: Any) -> list[str]:
    """Return the reward-hack control tunables set to a non-default value."""
    offenders: list[str] = []
    for field_name, default in _REWARD_HACK_TUNABLE_DEFAULTS.items():
        current = getattr(tcfg, field_name, default)
        # Normalise list/tuple so a list value compares equal to a tuple default.
        if isinstance(default, tuple) and isinstance(current, (list, tuple)):
            if tuple(current) != default:
                offenders.append(field_name)
        elif current != default:
            offenders.append(field_name)
    return offenders


def _validate_reward_hack_controller(tcfg: Any, task: str = "grpo") -> None:
    """Validate the mitigation-controller config (only when a mode is active).

    Numeric consistency (β floor < ceil, release < trip band), the signal
    allowlist, and the β-schedule mutual exclusion.
    """
    floor = tcfg.reward_hack_beta_floor
    ceil = tcfg.reward_hack_beta_ceil
    if floor >= ceil:
        raise ValueError(
            f"reward_hack_beta_floor ({floor}) must be < "
            f"reward_hack_beta_ceil ({ceil})"
        )
    release = tcfg.reward_hack_release_band
    trip = tcfg.reward_hack_trip_band
    if release >= trip:
        raise ValueError(
            f"reward_hack_release_band ({release}) must be < "
            f"reward_hack_trip_band ({trip})"
        )
    from soup_cli.utils.reward_hack_control import SIGNAL_NAMES

    # The controller votes on the ACTIVE detector's signal plus the auxiliary
    # signals. Listing the other detector's name (never produced) or omitting
    # the active detector silently drops the primary signal from the vote —
    # reject both so the config is coherent (python-review CRITICAL #1).
    signals = list(tcfg.reward_hack_signals or [])
    allowed = {tcfg.reward_hack_detector, "length_trend", "repetition"}
    for name in signals:
        if name not in SIGNAL_NAMES:
            raise ValueError(
                f"reward_hack_signals contains unknown signal {name!r}; "
                f"valid: {sorted(SIGNAL_NAMES)}"
            )
        if name not in allowed:
            raise ValueError(
                f"reward_hack_signals contains {name!r}, but the active "
                f"detector is {tcfg.reward_hack_detector!r}; valid signals "
                f"are {sorted(allowed)}"
            )
    if tcfg.reward_hack_detector is not None and tcfg.reward_hack_detector not in signals:
        raise ValueError(
            "reward_hack_signals must include the active detector "
            f"{tcfg.reward_hack_detector!r} (its signal is the primary vote)"
        )
    # A control mode drives the KL/ref dynamics; a competing β schedule
    # (ref_model_ema_alpha regenerates the reference) fights it — reject.
    if tcfg.reward_hack_mitigation in ("kl_control", "pid_lagrangian"):
        if getattr(tcfg, "ref_model_ema_alpha", None) is not None:
            raise ValueError(
                "reward_hack_mitigation kl_control/pid_lagrangian is mutually "
                "exclusive with ref_model_ema_alpha (both drive the KL/ref "
                "dynamics); pick one"
            )
        if task == "grpo":
            beta_val = getattr(tcfg, "grpo_beta", None)
            if beta_val is not None and not isinstance(beta_val, bool) and float(beta_val) == 0.0:
                raise ValueError(
                    "grpo_beta: 0 is mutually exclusive with "
                    f"reward_hack_mitigation={tcfg.reward_hack_mitigation!r} "
                    "(the mitigation controller requires a positive beta to steer); "
                    "use grpo_beta > 0 or disable mitigation"
                )
    # v0.71.26 Stage 2 — PID / rollback tunables require pid_lagrangian mode.
    if tcfg.reward_hack_mitigation != "pid_lagrangian":
        stage2_offenders = [
            name
            for name, default in _REWARD_HACK_STAGE2_DEFAULTS.items()
            if getattr(tcfg, name, default) != default
        ]
        if stage2_offenders:
            raise ValueError(
                f"PID/rollback tunables {stage2_offenders} require "
                "reward_hack_mitigation='pid_lagrangian'"
            )
    # Rollback needs an RL-checkpoint cadence to roll back to.
    if tcfg.reward_hack_rollback and tcfg.rl_checkpoint_save_every_steps is None:
        raise ValueError(
            "reward_hack_rollback=True requires rl_checkpoint_save_every_steps "
            "to be set (a cadence to roll back to)"
        )
    # max_recovery_attempts=0 with rollback would early-stop on the first HACK
    # streak WITHOUT a single rollback — a footgun (code-review MEDIUM).
    if tcfg.reward_hack_rollback and tcfg.reward_hack_max_recovery_attempts < 1:
        raise ValueError(
            "reward_hack_rollback=True requires "
            "reward_hack_max_recovery_attempts >= 1 (0 would early-stop "
            "before any rollback)"
        )
    # v0.71.26 Stage 3 — reward shaping MUTATES rewards, so it is only valid
    # for a control mode (log_only must stay observe-only).
    if tcfg.reward_hack_reward_shaping:
        if tcfg.reward_hack_mitigation not in ("kl_control", "pid_lagrangian"):
            raise ValueError(
                "reward_hack_reward_shaping requires a control mode "
                "(kl_control / pid_lagrangian); log_only is observe-only"
            )
        if tcfg.reward_hack_shaping_strength <= 0.0:
            raise ValueError(
                "reward_hack_reward_shaping=True requires "
                "reward_hack_shaping_strength > 0"
            )


#: Root-level keys that :class:`SoupConfig` accepts and moves under ``training``
#: before validation (v0.40.1 Part B). The unknown-key detector reads this
#: tuple too, so the two can never disagree about which spellings are legal.
ROOT_LEVEL_MISPLACED_KEYS: tuple[str, ...] = ("lora",)


def remap_root_level_misplaced_keys(values):
    """Move a root-level ``lora`` block under ``training`` (v0.40.1 Part B).

    Users naturally write top-level ``lora:`` (LlamaFactory / Axolotl
    convention) while Soup nests it under ``training``. Without the remap,
    Pydantic silently dropped the misplaced key — including its
    ``init_strategy`` validation.

    The caller's dict is never mutated — the work happens on shallow copies,
    matching the v0.33.0 #47 / v0.40.0 Part B immutability policy. A key
    present at BOTH levels is a ``ValueError``: there is no right answer to
    pick silently.
    """
    if not isinstance(values, dict):
        return values
    # Detect any misplaced key first so we avoid copying when not needed.
    misplaced_keys = [k for k in ROOT_LEVEL_MISPLACED_KEYS if k in values]
    if not misplaced_keys:
        return values
    new_values = dict(values)
    new_training = dict(new_values.get("training") or {})
    for misplaced in misplaced_keys:
        if misplaced in new_training:
            raise ValueError(
                f"{misplaced!r} found at both root and training level — "
                f"keep only one (training.{misplaced} preferred)."
            )
        new_training[misplaced] = new_values.pop(misplaced)
    new_values["training"] = new_training
    return new_values


#: #1358 — the tasks whose transformers setup adds ``data.add_new_tokens`` /
#: ``data.new_special_tokens`` to the tokenizer (``apply_vocab_expansion``):
#: SFT's text / vision / audio paths and the DPO/GRPO family, ``preference``
#: through the trainers it delegates to and ``tts`` through SFT's text path.
VOCAB_EXPANSION_TASKS: frozenset[str] = frozenset({
    "sft", "dpo", "kto", "orpo", "ipo", "simpo", "bco", "grpo", "online_dpo",
    "preference", "tts",
})


# task values whose trainer wrapper subclasses SFTTrainerWrapper and so reads
# training.use_flash_attn / training.use_liger (sft.py:_setup_transformers,
# inherited by tts.py via super()). Every other task ignores both fields.
SFT_KERNEL_AWARE_TASKS: frozenset[str] = frozenset({"sft", "tts"})

# #1618: task values whose trainer reads training.auto_mixed_precision
# (sft.py:_resolve_mixed_precision, inherited by tts.py through super()).
# Every other task's trainer picks bf16/fp16 on its own and never looks at
# the field. Its own name, not SFT_KERNEL_AWARE_TASKS, so that the two sets
# cannot become coupled by accident (the #1532 FREEZE_APPLYING_TASKS
# precedent).
AMP_APPLYING_TASKS: frozenset[str] = frozenset({"sft", "tts"})


# #806: tasks whose trainers build rows with ``data.sft_format.build_format_row``
# (sft's text path, inherited by tts, and distill), the only reader of
# ``training.reasoning_effort``.
REASONING_EFFORT_AWARE_TASKS: frozenset[str] = frozenset({"sft", "tts", "distill"})
# #806: ``training.train_on_eot`` has the same reader. pretrain passes it to the
# pre-tokenized cache too, but a pretrain row is ``labels = input_ids`` whatever
# the mask mode, so there it changed only the cache key.
TRAIN_ON_EOT_AWARE_TASKS: frozenset[str] = REASONING_EFFORT_AWARE_TASKS


# #1698: ``task: sft`` is several code paths, and four settings that load on the
# task are read by only some of them (the within-``sft`` half of #806).
# ``SFTTrainerWrapper.setup`` loads the model through one of five methods
# (``trainer/sft.py:758-767``) and builds the dataset through one of six
# branches (``:877-899``); ``backend: mlx`` never reaches either, its trainer is
# ``trainer/mlx_sft.py``. This is the one table of which path reads which field:
# :meth:`SoupConfig._validate_sft_path_is_read` and
# :meth:`SoupConfig._validate_freeze_is_applied` both read it, so the dispatch is
# written down once. The text path with ``backend: transformers`` is the default
# (no row) and reads every field.
class SftPath(NamedTuple):
    """One branch of the sft dispatch: what selects it, and what it reads."""

    key: str
    #: named in a refusal, as the dispatch names it
    setting: str
    #: what takes the run off this path
    change: str
    #: why this path does not read the fields it drops
    reason: str
    #: the fields this path applies
    reads: frozenset[str]
    #: whether a config takes this path
    taken: Callable[["SoupConfig"], bool]
    #: fields it ignores but already warns about, so they are not refused here
    warned: frozenset[str] = frozenset()
    #: fields another validator refuses on this path (#1692 for streaming)
    refused_elsewhere: frozenset[str] = frozenset()


#: The four fields this table refuses; ``freeze_layers`` / ``freeze_ratio`` are
#: in the same ``reads`` sets for :meth:`SoupConfig._validate_freeze_is_applied`.
SFT_PATH_FIELDS: tuple[str, ...] = (
    "reasoning_effort",
    "train_on_eot",
    "use_flash_attn",
    "use_liger",
)

_KERNEL_FIELDS = frozenset({"use_flash_attn", "use_liger"})
_FORMATTER_FIELDS = frozenset({"reasoning_effort", "train_on_eot"})
_FREEZE_FIELDS = frozenset({"freeze_layers", "freeze_ratio"})

#: In the order ``resolve_trainer`` and ``SFTTrainerWrapper.setup`` check them,
#: the dataset branches last because the model is loaded first.
SFT_PATHS: tuple[SftPath, ...] = (
    SftPath(
        "mlx",
        "backend='mlx'",
        "backend: transformers",
        "the MLX trainer has its own loop, with no SFT formatter",
        frozenset(),
        lambda cfg: cfg.backend == "mlx",
        warned=_KERNEL_FIELDS,
    ),
    SftPath(
        "vision",
        "modality='vision'",
        "modality: text",
        "the vision setup builds its own dataset and model, running neither the "
        "SFT formatter nor the resident kernel setup",
        frozenset(),
        lambda cfg: cfg.modality == "vision",
    ),
    SftPath(
        "audio",
        "modality='audio'",
        "modality: text",
        "the audio setup builds its own dataset and model, running neither the "
        "SFT formatter nor the resident kernel setup",
        frozenset(),
        lambda cfg: cfg.modality == "audio",
    ),
    SftPath(
        "stream",
        "training.stream_layers=true",
        "stream_layers: false",
        "a streamed model is built by from_config with no attention argument and "
        "no Liger patch",
        _FORMATTER_FIELDS,
        lambda cfg: bool(cfg.training.stream_layers),
        refused_elsewhere=_KERNEL_FIELDS,
    ),
    SftPath(
        "unsloth",
        "backend='unsloth'",
        "backend: transformers",
        "the unsloth setup loads its own model, with no Liger patch and no "
        "attn_implementation",
        _FORMATTER_FIELDS,
        lambda cfg: cfg.backend == "unsloth",
    ),
    SftPath(
        "pre_tokenized",
        "data.format='pre_tokenized'",
        "data.format: chatml",
        "rows are read from the pre-tokenised cache, which the SFT formatter does "
        "not build",
        frozenset({"train_on_eot"}) | _KERNEL_FIELDS | _FREEZE_FIELDS,
        lambda cfg: cfg.data.format == "pre_tokenized",
    ),
    SftPath(
        "raft",
        "data.format='raft'",
        "data.format: chatml",
        "RAFT rows are tokenised by the RAFT builder, not by the SFT formatter",
        _KERNEL_FIELDS | _FREEZE_FIELDS,
        lambda cfg: cfg.data.format == "raft",
    ),
)


# #795: trainers that load the base unquantised and never read
# ``training.quantization``.
_QUANTIZATION_UNHONOURED_TASKS = frozenset({
    "distill", "classifier", "reranker", "cross_encoder", "prm",
    "moe_lora_routing", "unlearn", "asr",
})

#: #798 — the tasks whose trainers actually read each MoE flag, mapped from the
#: readers rather than from the docs: ``moe_expert_quant`` and
#: ``train_router_only`` are applied only by ``trainer/sft.py`` (``tts`` inherits
#: its setup through ``super()``), and ``moe_aux_loss_coeff`` is read by
#: ``sft.py`` and ``pretrain.py``. Everywhere else the field was accepted and
#: never applied.
_MOE_EXPERT_KNOB_TASKS = frozenset({"sft", "tts"})
_MOE_AUX_LOSS_TASKS = frozenset({"sft", "tts", "pretrain"})

#: #1264 — the tasks whose trainer has an unsloth setup: a ``_setup_unsloth`` on
#: the wrapper (``tts`` inherits SFT's), or on every wrapper ``preference``
#: delegates to. The other tasks have none, so ``backend: unsloth`` is not
#: applied there at all.
UNSLOTH_SETUP_TASKS: frozenset[str] = frozenset({
    "sft", "dpo", "grpo", "ppo", "kto", "orpo", "simpo", "ipo", "bco", "preference",
    "pretrain", "embedding", "tts",
})


def _unsloth_flag_clause(training: "TrainingConfig") -> str:
    """The part of "Use backend: transformers" that a refused backend adds when
    ``unsloth_bnb_4bit`` is set: without it, the switched config meets a second
    refusal (that flag requires unsloth). Shared by #1357's refusal and by
    :func:`_refused_backend_clause`, which #795's names when it fires first."""
    if training.unsloth_bnb_4bit:
        return " and remove training.unsloth_bnb_4bit, which only unsloth reads"
    return ""


#: The tasks with a trainer on ``backend: mlx``: SFT through mlx-lm's tuner;
#: DPO, ORPO, SimPO, KTO and GRPO through Soup's own loops (``trainer/mlx_dpo.py``,
#: ``trainer/mlx_orpo.py``, ``trainer/mlx_grpo.py``). Validators that defer
#: to :meth:`SoupConfig._validate_mlx_task_support` read this, not ``"sft"``.
MLX_TASKS: frozenset[str] = frozenset({"sft", "dpo", "orpo", "simpo", "kto", "grpo"})


def resolve_mlx_task(task: str, preference_loss: str | None = None) -> str:
    """Resolve a scalar preference alias without changing the user's config."""
    if task == "preference" and preference_loss in {"dpo", "orpo", "simpo"}:
        return preference_loss
    return task


#: #1976 — the built-in rewards the native MLX GRPO loop scores with.
MLX_GRPO_REWARDS: frozenset[str] = frozenset({"accuracy", "format"})

_MLX_GRPO_NOT_GENERATED_HERE = "MLX GRPO generates with its own mlx-lm loop"

#: #1976 — GRPO settings the transformers path applies and the native MLX loop
#: does not, with the reason the refusal gives. Each is refused at load when it
#: differs from its default; a default never fails. Settings another validator
#: already refuses for every non-default value on MLX GRPO (``prm_reward`` and
#: ``prm_aggregate``, ``rollout_func``, ``vllm_sleep_mode``, ``grpo_delta``,
#: ``relora_steps``, ``quantize_reward_model``) are not listed: an entry here
#: could never fire for them.
_MLX_GRPO_UNAPPLIED: dict[str, str] = {
    "rollout_backend": "multi-turn agent rollouts run on the transformers path only",
    "async_grpo_prefetch": f"{_MLX_GRPO_NOT_GENERATED_HERE}, one rollout per update",
    "replay_buffer_size": "MLX GRPO trains each rollout once and keeps no replay buffer",
    "defer_rerolling": f"{_MLX_GRPO_NOT_GENERATED_HERE}, one rollout per update",
    "grpo_fp16": "the MLX loop has no fp16 GRPO mode",
    "ref_model_ema_alpha": "the MLX reference is the frozen base model",
    # These four never reach TRL's GRPOConfig on the transformers path either:
    # Soup's GRPOStabilityCallback only records them (tis_threshold also logs a
    # warning past the threshold; monitoring/grpo_stability_callback.py). MLX
    # has no such callback, so they are refused rather than silently dropped.
    "tis_threshold": "the transformers path only logs it (its stability callback warns "
    "past the threshold); MLX GRPO generates on-policy and applies no importance "
    "correction",
    "off_policy_mask_threshold": "the transformers path only records it (its stability "
    "callback); MLX GRPO applies no off-policy mask",
    "mask_truncated_completions": "the transformers path only records it (its stability "
    "callback); truncated completions train, as TRL's default does",
    "skip_zero_advantage": "the transformers path only records it (its stability "
    "callback); zero-advantage groups train, as TRL's default does",
    "eval_steps": "MLX GRPO scores the validation split once, after training "
    "(val_reward), with no mid-run evaluation",
    "curriculum": "curriculum ordering runs on the transformers path only",
}

#: Field-name prefixes refused the same way: every reward-hack / echo-trap
#: controller, mid-run RL checkpoint and curriculum setting.
_MLX_GRPO_UNAPPLIED_PREFIXES: dict[str, str] = {
    "reward_hack_": "the reward-hack controllers observe the transformers GRPO trainer only",
    "echo_trap_": "the echo-trap detector observes the transformers GRPO trainer only",
    "rl_checkpoint_": "mid-run RL checkpoints are written by the transformers GRPO trainer "
    "only (MLX GRPO saves adapters every training.save_steps updates)",
    "curriculum_": "curriculum ordering runs on the transformers path only",
}


def _refuse_mlx_grpo_scope(cfg: Any) -> None:
    """#1976 — what ``task: grpo`` on ``backend: mlx`` trains, refused at load.

    The native loop (``trainer/mlx_grpo.py``) trains a LoRA adapter on a dense
    text base, or one pre-quantized by mlx-lm at 4 bits (affine), with one of the
    built-in rewards. Everything else is refused here, before the model loads,
    with the setting's name and a remedy.
    """
    tcfg = cfg.training
    if cfg.modality != "text":
        raise ValueError(
            f"modality='{cfg.modality}' is not supported by task='grpo' on "
            "backend='mlx': MLX GRPO trains on text prompts only. Use "
            "backend=transformers, or modality: text."
        )
    if int(tcfg.lora.r) < 1:
        raise ValueError(
            "training.lora.r must be at least 1 for task='grpo' on backend='mlx': "
            "MLX GRPO trains a LoRA adapter and its KL reference is the base with "
            "the adapter switched off; full fine-tuning is not implemented on "
            "backend='mlx'."
        )
    # '4bit' is the schema default and, on MLX, only names a pre-quantized base
    # (load_mlx_model does not quantize). What the base really is gets checked by
    # the trainer right after the load (qualify_base in trainer/mlx_grpo.py:
    # dense, or 4-bit affine only). '8bit' is refused outright.
    if tcfg.quantization == "8bit":
        raise ValueError(
            "training.quantization='8bit' is not supported by task='grpo' on "
            "backend='mlx': MLX GRPO trains a dense base or one pre-quantized at 4 "
            "bits (affine), not an 8-bit one. Set training.quantization: none with an "
            "unquantized base or 4bit with a 4-bit MLX base, or use backend: "
            "transformers."
        )
    spec = str(tcfg.reward_fn or "")
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) > 1:
        raise ValueError(
            f"training.reward_fn={spec!r} is a reward ensemble, which MLX GRPO does "
            "not score: set one built-in reward "
            f"({' or '.join(repr(n) for n in sorted(MLX_GRPO_REWARDS))}), or use "
            "backend: transformers."
        )
    if parts[0] == "verifiable":
        raise ValueError(
            "training.reward_fn='verifiable' is not supported by task='grpo' on "
            "backend='mlx': MLX GRPO scores with the built-in "
            f"{' or '.join(repr(n) for n in sorted(MLX_GRPO_REWARDS))} reward only. "
            "Use one of them, or backend: transformers."
        )
    if parts[0] not in MLX_GRPO_REWARDS:
        raise ValueError(
            f"training.reward_fn={spec!r} is not supported by task='grpo' on "
            "backend='mlx': MLX GRPO does not load custom reward files; it scores "
            f"with the built-in {' or '.join(repr(n) for n in sorted(MLX_GRPO_REWARDS))} "
            "reward only. Use one of them, or backend: transformers."
        )
    fields = type(tcfg).model_fields
    for name, info in fields.items():
        why = _MLX_GRPO_UNAPPLIED.get(name)
        if why is None:
            why = next(
                (reason for prefix, reason in _MLX_GRPO_UNAPPLIED_PREFIXES.items()
                 if name.startswith(prefix)),
                None,
            )
        if why is None:
            continue
        value = getattr(tcfg, name)
        if value == info.get_default(call_default_factory=True):
            continue
        raise ValueError(
            f"training.{name} is not applied by task='grpo' on backend='mlx': {why}. "
            f"Remove training.{name}, or use backend: transformers."
        )


def _refused_backend_clause(backend: str, task: str, training: "TrainingConfig") -> str:
    """The backend's fix, for a refusal that fires before the backend's own.

    ``backend: unsloth`` on a task with no unsloth setup is refused by
    ``_validate_unsloth_has_a_setup`` (#1357), and ``backend: mlx`` on a task with
    no MLX trainer by ``_validate_mlx_task_support``; both run after #795's
    quantization refusal. That refusal names this sentence too, so the config
    edited the way it says loads, instead of meeting the second refusal. Empty
    when the backend has a trainer for the task."""
    if backend == "unsloth" and task not in UNSLOTH_SETUP_TASKS:
        reason = (
            f"backend='unsloth' is not applied by task={task!r}: that trainer has "
            "no unsloth setup."
        )
    elif backend == "mlx" and resolve_mlx_task(task, training.preference_loss) not in MLX_TASKS:
        reason = f"task={task!r} has no trainer on backend='mlx'."
    else:
        return ""
    return f"Also, {reason} Use backend: transformers{_unsloth_flag_clause(training)}."

#: #1497 — the tasks whose trainer reads ``training.freeze_layers`` /
#: ``training.freeze_ratio``: ``SFTTrainerWrapper._setup_transformers``, which
#: ``tts`` inherits. Every other trainer ignores both, so they are refused there.
#: Within these tasks only the text path on ``backend: transformers`` without
#: layer streaming reaches that method; the other paths are refused too (#1581).
FREEZE_APPLYING_TASKS: frozenset[str] = frozenset({"sft", "tts"})

#: #1697 — the tasks whose trainer reads ``training.rope_scaling_type``:
#: ``SFTTrainerWrapper._setup_transformers`` (inherited by ``tts``) and
#: ``PretrainTrainerWrapper._setup_transformers``. Every other trainer builds
#: the model with the checkpoint's own RoPE, so the field is refused there, and
#: within these tasks on every path that does not reach those two methods.
ROPE_SCALING_APPLYING_TASKS: frozenset[str] = frozenset({"sft", "tts", "pretrain"})

#: #1752 — the tasks whose trainer installs a Mixture-of-Depths router. The
#: call sits in the LoRA arm of ``SFTTrainerWrapper._setup_transformers``
#: (``tts`` reaches it through ``super()``) and in
#: ``PretrainTrainerWrapper._setup_transformers`` after the LISA/LoRA split,
#: so pretrain LISA is included. Every other task is refused. Within sft and
#: tts, vision, audio, layer streaming, unsloth, MLX, LISA, Spectrum and
#: ``lora.r == 0`` never reach that arm and are refused too. Pretrain branches
#: on the backend only, so those SFT gates are not applied to it.
MOD_APPLYING_TASKS: frozenset[str] = frozenset({"sft", "tts", "pretrain"})

#: #1820 — the tasks whose trainer reads ``training.neftune_alpha`` and passes
#: it as ``neftune_noise_alpha`` to ``TrainingArguments``.  Every other task
#: ignores the field, so it is refused there at config load.
NEFTUNE_APPLYING_TASKS: frozenset[str] = frozenset({
    "sft", "tts", "dpo", "ipo", "kto", "orpo", "simpo", "bco", "preference",
})

#: The bitsandbytes values: ``4bit`` was the default, so every config Soup dumped
#: for these tasks carries one of them literally (#795 review).
_BNB_QUANTIZATION_VALUES = frozenset({"4bit", "8bit"})

#: A ``data.train`` entry with one of these suffixes is a local file. Duplicates
#: ``loader.SUPPORTED_EXTENSIONS`` literally (not imported: loader.py imports
#: DataConfig from this module, an import cycle, and carries the torch-adjacent
#: deps this module stays light of). A suffix must be one of these to count as
#: 'local' (#468 review fix) -- "any non-empty Path.suffix" misclassified every
#: hub name with a version number (``teknium/OpenHermes-2.5``,
#: ``mlfoundations/dclm-baseline-1.0``) as a local file.
_LOCAL_FILE_EXTENSIONS = frozenset({".jsonl", ".json", ".csv", ".parquet", ".txt"})


def _classify_data_train_entry(entry: str) -> str:
    """``'remote'`` / ``'local'`` / ``'hub'`` for one ``data.train`` entry (#459).

    loader.py keeps its own copy of this rule for the load-time dispatch
    (``loader._classify_train_entry``); the two must agree, so the RULE
    (suffix-in-allowlist / "://"-in-entry) is the only thing either site
    encodes.

    The "://" sniff is scheme-agnostic (#468 review fix), not an
    is_remote_uri allowlist check -- it mirrors loader.py's
    _looks_like_remote_uri. The scheme allowlist is enforced downstream, at
    load time, by validate_remote_uri (refuses a non-allowlisted scheme BY
    NAME); classifying only allowlisted schemes as 'remote' here let e.g. an
    https://... entry with a familiar suffix fall through to 'local' and reach
    hf_load unvalidated instead.
    """
    from pathlib import Path

    if "://" in entry:
        return "remote"
    if Path(entry).suffix.lower() in _LOCAL_FILE_EXTENSIONS:
        return "local"
    return "hub"


def _data_may_carry_its_own_validation_split(data: "DataConfig") -> bool:
    """#1223 — can this data source supply a validation split without
    ``data.val_split``?

    Two can: an HF-hub dataset's own ``validation`` split, which the loader
    passes through whatever ``val_split`` says, and a pre-tokenized cache's
    ``val`` / ``validation`` split. Whether either exists is only known at load
    time, so a config naming one is let through here and the trainer refuses
    at setup if no rows arrived. Local files and remote URIs carry none.
    """
    if data.format == "pre_tokenized" and data.tokenized_path:
        return True
    entries = data.train if isinstance(data.train, list) else [data.train]
    return any(_classify_data_train_entry(entry) == "hub" for entry in entries)


def _unapplied_lora_patterns_message(
    lora: "LoraConfig", backend: str, how: str
) -> Optional[str]:
    """#1996, #2153 - the refusal text for ``lora.rank_pattern`` /
    ``lora.alpha_pattern`` on a backend that builds every adapter from one scalar
    ``lora.r`` and ``lora.alpha``, or ``None`` when neither field is set.

    ``how`` is the clause that says why the backend drops them ("the MLX trainer
    builds every adapter from"). The text names only the fields the config set; an
    empty ``{}`` sets nothing (``peft_wiring`` reads ``if rank_pattern:``), so it
    is not named and does not refuse. One builder serves the MLX and unsloth
    validators so the two messages cannot drift; each validator stays separate so
    the day one backend honours the patterns only that validator is deleted.
    """
    set_fields = [
        f"training.lora.{name}"
        for name in ("rank_pattern", "alpha_pattern")
        if getattr(lora, name)
    ]
    if not set_fields:
        return None
    names = " and ".join(set_fields)
    verb = "are" if len(set_fields) > 1 else "is"
    return (
        f"{names} {verb} not applied by backend: {backend} — {how} one scalar "
        "training.lora.r and training.lora.alpha, so per-module ranks and alphas "
        f"would be dropped. Remove {names}, or use backend: transformers."
    )


class SoupConfig(BaseModel):
    """Root config for soup.yaml."""

    base: str = Field(..., description="Base model name or path (HF model ID)")
    task: Literal[
        "sft", "dpo", "grpo", "ppo", "reward_model", "kto", "orpo", "simpo", "ipo",
        "bco", "preference", "pretrain", "embedding", "prm",
        # v0.52.0 Modality II — TTS / classifier-family / distillation.
        "tts", "classifier", "reranker", "cross_encoder", "distill",
        # v0.61.0 Part A — Unlearning (NPO / SimNPO / RMU).
        "unlearn",
        # v0.67.0 Part C — MoLE per-token adapter routing (Mixture of LoRA Experts).
        "moe_lora_routing",
        # v0.71.31 — Online DPO (on-policy generation judged by a pairwise
        # judge OR a reward_model in the loop).
        "online_dpo",
        # v0.71.32 — ASR (Whisper) fine-tuning.
        "asr",
    ] = Field(
        default="sft",
        description=(
            "Training task type. v0.50.0 Part E added 'prm'; v0.52.0 adds "
            "'tts' (TTS fine-tuning), 'classifier' / 'reranker' / "
            "'cross_encoder' (classification heads), and 'distill' "
            "(knowledge distillation). v0.61.0 adds 'unlearn' (NPO / "
            "SimNPO / RMU). v0.67.0 adds 'moe_lora_routing' (per-token "
            "gating over N task LoRAs)."
        ),
    )
    modality: Literal["text", "vision", "audio", "audio_out"] = Field(
        default="text",
        description=(
            "Training modality: text (default), vision (multimodal), audio "
            "(audio-input), or audio_out (audio-output — paired with task='tts', "
            "v0.52.0)."
        ),
    )
    backend: Literal["transformers", "unsloth", "mlx"] = Field(
        default="transformers",
        description=(
            "Training backend: transformers (default), unsloth (2-5x faster on "
            "CUDA), or mlx (Apple Silicon M1-M4)"
        ),
    )
    data: DataConfig = Field(
        description="Dataset source, format, tokenization, and preprocessing settings."
    )
    training: TrainingConfig = Field(
        default_factory=TrainingConfig,
        description="Training hyperparameters, optimizer, scheduler, and hardware settings.",
    )
    output: str = Field(default="./output", description="Output directory for trained model")
    experiment_name: Optional[str] = Field(default=None, description="Experiment name for tracking")
    eval: Optional[EvalConfig] = Field(
        default=None,
        description="Evaluation configuration for auto-eval after training",
    )
    advise: Optional[AdviseConfig] = Field(
        default=None,
        description="Pre-flight decision settings consumed by `soup advise`.",
    )

    @field_validator("experiment_name")
    @classmethod
    def experiment_name_safe(cls, value: Optional[str]) -> Optional[str]:
        """Disallow path separators and null bytes in experiment_name."""
        if value is None:
            return value
        if re.search(r'[/\\:\x00]', value):
            raise ValueError(
                "experiment_name must not contain path separators (/ \\ :) or null bytes"
            )
        return value

    @model_validator(mode="after")
    def _resolve_quantization_for_unhonouring_tasks(self) -> "SoupConfig":
        """#795 — these trainers load the base unquantised and never
        read ``training.quantization``.

        The field defaults to ``4bit``, so an UNSET value resolves to ``none`` here
        -- a minimal config still parses, and the stored config, config hash and
        registry entry say what actually trained. A dumped config carries the
        resolved ``none`` and reloads.

        An explicit bitsandbytes value (``4bit``, ``8bit``, or ``load_in_8bit:
        true``, which rewrites the field to ``8bit``) is refused, naming the task
        and the line to delete. Every config Soup dumped while ``4bit`` was the
        default carries it literally -- stored run configs, ``train --replay`` --
        so for one release it loaded with a warning and resolved to ``none``
        instead; the release that refuses it is named in ``config/deprecation.py``,
        and under ``DEPRECATED_VALUE_SEVERITY = "warn"`` that behaviour returns.
        On ``backend: unsloth`` or ``backend: mlx`` without a trainer for the task,
        the refusal also names the backend's fix, after its deadline clause, which
        ``_validate_unsloth_has_a_setup`` (#1357) or ``_validate_mlx_task_support``
        would otherwise give only after this one, so a config fixed once loads.
        A quant-menu value (``gptq``, ``awq``, ...) was never a default Soup wrote,
        so it was refused from the start.

        Runs before every other ``SoupConfig`` validator so the ones that read
        ``quantization`` see the resolved value. In particular it must stay before
        ``_validate_peft_variant_backend_and_quantization`` if that lands (#1037).
        """
        if self.task not in _QUANTIZATION_UNHONOURED_TASKS:
            return self
        tcfg = self.training
        if tcfg.quantization == "none":
            return self
        # ``bnb_4bit_quant_storage`` is checked against ``quantization`` by a
        # TrainingConfig validator that has already run on the unresolved default,
        # so it passed; setting it is a request for 4-bit and is refused here
        # rather than left meaning nothing. (``bnb_4bit_use_double_quant`` and
        # ``llm_int8`` are checked by SoupConfig validators that run after this one.)
        if tcfg.bnb_4bit_quant_storage is None:
            if "quantization" not in tcfg.model_fields_set:
                tcfg.quantization = "none"
                return self
            if tcfg.quantization in _BNB_QUANTIZATION_VALUES:
                from soup_cli.config.deprecation import warn_deprecated_value

                if tcfg.load_in_8bit is True:
                    # The alias rewrites ``quantization`` to ``8bit`` whatever the
                    # line says, so "set quantization: none" would be refused again.
                    fix = (
                        "Delete training.load_in_8bit: true, which sets quantization "
                        "to 8bit, and any training.quantization line."
                    )
                else:
                    fix = "Delete the line or set quantization: none."
                warn_deprecated_value(
                    f"training.quantization: {tcfg.quantization} has no effect on "
                    f"task={self.task!r} and is ignored: its trainer never quantises "
                    "the base, so the run trains unquantised. Set "
                    "quantization: none.",
                    refusal=(
                        f"training.quantization: {tcfg.quantization} has no effect on "
                        f"task={self.task!r}: its trainer never quantises the base, so "
                        f"no run can honour it. {fix}"
                    ),
                    # A backend that has no trainer for this task is refused later
                    # (#1357, the MLX task check), and that refusal has no deadline:
                    # name its fix after this one's deadline clause, so this one
                    # refusal is the whole way out rather than the first of two.
                    after_deadline=_refused_backend_clause(self.backend, self.task, tcfg),
                )
                tcfg.quantization = "none"
                return self
        raise ValueError(
            f"task={self.task!r} does not apply training.quantization: its trainer "
            "never quantises the base, so "
            f"quantization={tcfg.quantization!r} would record a quantised run that "
            "never happens. Remove it or set quantization: none."
        )

    @model_validator(mode="after")
    def _validate_lora_layers_scope(self) -> "SoupConfig":
        tcfg = self.training
        if tcfg.lora_layers is None:
            return self
        if (self.task, self.backend, self.modality) != ("sft", "transformers", "text"):
            raise ValueError(
                "training.lora_layers requires task='sft', backend='transformers' "
                f"and modality='text'; got {self.task=}, {self.backend=}, {self.modality=}."
            )
        if tcfg.lora.r == 0:
            raise ValueError("training.lora_layers requires training.lora.r > 0")
        lisa_tuned = any(
            getattr(tcfg, name) != TrainingConfig.model_fields[name].default
            for name in (
                "lisa_num_layers", "lisa_interval_steps", "lisa_reset_optimizer",
                "lisa_train_embeddings",
            )
        )
        conflicts = [
            f"training.{name}"
            for name, enabled in (
                ("freeze_layers", tcfg.freeze_layers is not None),
                ("freeze_ratio", tcfg.freeze_ratio is not None),
                ("unfrozen_parameters", bool(tcfg.unfrozen_parameters)),
                ("lisa_enabled", tcfg.lisa_enabled),
                ("lisa_*", lisa_tuned and not tcfg.lisa_enabled),
                ("lora.use_vera", tcfg.lora.use_vera),
                ("use_lorafa", tcfg.use_lorafa),
                ("relora_steps", tcfg.relora_steps is not None),
            )
            if enabled
        ]
        if conflicts:
            raise ValueError(
                "training.lora_layers is mutually exclusive with " + ", ".join(conflicts)
            )
        return self

    @model_validator(mode="after")
    def _validate_expand_layers_scope(self) -> "SoupConfig":
        """#1325 - ``training.expand_layers`` (LLaMA Pro) trains the appended
        blocks only in the transformers text SFT ``_setup_transformers`` path
        (with ``lora.r: 0``, #1326). Every other task/backend/modality accepts
        the fields and then silently trains the unexpanded model, so refuse at
        load with the actual task/backend/modality in the message.

        #1813 - ``task: pretrain`` on transformers text runs the expansion too,
        but has no route that trains the new blocks: a LoRA rank freezes them
        again (#1326) and its trainer has no ``lora.r: 0`` branch. It is refused
        here, whatever the rank, and only there does the message name the sft
        recipe: the unsloth pretrain path never expands, and mlx or another
        modality has no such recipe."""
        tcfg = self.training
        if tcfg.expand_layers is None:
            return self
        if not (
            self.task == "sft"
            and self.backend == "transformers"
            and self.modality == "text"
        ):
            fix = "Remove expand_layers and freeze_trainable_layers."
            if (
                self.task == "pretrain"
                and self.backend == "transformers"
                and self.modality == "text"
            ):
                fix = (
                    "The pretrain trainer runs the expansion, but a LoRA rank "
                    "freezes the appended blocks again and it has no lora.r: 0 "
                    "branch to train them. Use task: sft with lora.r: 0 and "
                    "quantization: none, or remove expand_layers and "
                    "freeze_trainable_layers."
                )
            raise ValueError(
                "training.expand_layers (LLaMA Pro) only trains the appended "
                "blocks on task sft with backend transformers and modality "
                f"text; got task={self.task!r}, backend={self.backend!r}, "
                f"modality={self.modality!r}. {fix}"
            )
        return self

    @model_validator(mode="after")
    def _validate_expand_layers_quantization(self) -> "SoupConfig":
        """v0.41.0 Part C — expand_layers requires an unquantized base.

        Runs after ``_resolve_quantization_for_unhonouring_tasks`` so it reads the
        RESOLVED quantization. For the #795 unhonoured tasks an unset
        ``quantization`` has resolved to ``none`` by now, so a minimal config for
        those tasks (which defaults the field to ``4bit``) is not wrongly refused;
        the check fires only when the base actually trains quantised.
        """
        tcfg = self.training
        if tcfg.expand_layers is not None and tcfg.quantization != "none":
            raise ValueError(
                "training.expand_layers (LLaMA Pro block expansion) requires "
                f"training.quantization: none, but it is {tcfg.quantization!r}. "
                "The appended blocks are zero-initialised and trained, which the "
                "block-expansion path only supports on an unquantized base. "
                "Set quantization: none."
            )
        return self

    @model_validator(mode="after")
    def _validate_expand_layers_lora(self) -> "SoupConfig":
        """#1326 - LLaMA Pro under LoRA does not train the appended blocks.

        The block expansion freezes everything but the new blocks, then
        ``get_peft_model`` runs and freezes every non-adapter parameter again,
        new blocks included, while adapters land on every targeted layer. With
        the default ``q_proj``/``v_proj`` targets the new blocks also stay the
        identity (their zero-initialised ``o_proj``/``down_proj`` are frozen), so
        only the original layers learn. Route 1 of the ruling: refuse the
        combination; ``lora.r: 0`` trains the new blocks directly, and is
        available on ``task: sft`` only. Only ``task: sft`` reaches this check:
        ``_validate_expand_layers_scope`` refuses every other task first (#1813).
        """
        tcfg = self.training
        if tcfg.expand_layers is None or tcfg.lora.r == 0:
            return self
        if (
            tcfg.stream_layers
            or tcfg.unfrozen_parameters
            or tcfg.lisa_enabled
            or tcfg.quantization_aware == "quest"
        ):
            # Streaming, Spectrum, LISA and QuEST refuse expand_layers outright in
            # their own validators. Let that message speak: lora.r: 0 would not
            # make such a config load.
            return self
        raise ValueError(
            f"training.expand_layers: {tcfg.expand_layers} with "
            f"training.freeze_trainable_layers: {tcfg.freeze_trainable_layers} "
            f"(LLaMA Pro) cannot be combined with LoRA (training.lora.r: "
            f"{tcfg.lora.r}). get_peft_model runs after the block expansion and "
            "freezes the appended blocks again, so only adapters on the original "
            "layers would train. To train only the new blocks, set lora.r: 0 "
            "with quantization: none."
        )

    @model_validator(mode="after")
    def _validate_v042_pre_tokenized_modality(self) -> "SoupConfig":
        if self.data.format == "pre_tokenized" and self.modality != "text":
            raise ValueError(
                "data.format='pre_tokenized' cannot be combined with "
                f"modality={self.modality!r}; soup data preprocessing does not "
                "apply modality transforms to cached ids"
            )
        return self

    @model_validator(mode="after")
    def _validate_quest_first_slice(self) -> "SoupConfig":
        """Keep #674 on the one route supported by the measured prototype."""
        tcfg = self.training
        if tcfg.quantization_aware != "quest":
            return self
        if self.task != "sft":
            raise ValueError("quantization_aware='quest' requires task='sft'")
        if self.backend != "transformers":
            raise ValueError(
                "quantization_aware='quest' requires backend='transformers'"
            )
        if self.modality != "text":
            raise ValueError("quantization_aware='quest' requires modality='text'")
        if tcfg.auto_mixed_precision:
            raise ValueError(
                "training.quantization_aware='quest' requires "
                "training.auto_mixed_precision=false; the QuEST route has only "
                "been measured under BF16"
            )
        if tcfg.quantization != "none":
            raise ValueError(
                "quantization_aware='quest' requires training.quantization='none'"
            )
        if tcfg.lora.r != 0:
            raise ValueError("quantization_aware='quest' requires training.lora.r=0")
        if not isinstance(tcfg.batch_size, int):
            raise ValueError(
                "quantization_aware='quest' requires an explicit training.batch_size"
            )
        if tcfg.stream_layers:
            raise ValueError(
                "quantization_aware='quest' requires training.stream_layers=false"
            )
        if tcfg.nvfp4:
            raise ValueError(
                "quantization_aware='quest' requires training.nvfp4=false"
            )
        if tcfg.activation_offloading is not None:
            raise ValueError(
                "quantization_aware='quest' requires "
                "training.activation_offloading to be unset"
            )

        partial_routes = []
        if tcfg.freeze_layers is not None:
            partial_routes.append("freeze_layers")
        if tcfg.freeze_ratio is not None:
            partial_routes.append("freeze_ratio")
        if tcfg.unfrozen_parameters:
            partial_routes.append("unfrozen_parameters")
        if tcfg.lisa_enabled:
            partial_routes.append("lisa_enabled")
        if tcfg.expand_layers is not None:
            partial_routes.append("expand_layers")
        if tcfg.freeze_trainable_layers is not None:
            partial_routes.append("freeze_trainable_layers")
        if partial_routes:
            joined = ", ".join(partial_routes)
            raise ValueError(
                "quantization_aware='quest' first slice requires unmodified full "
                f"fine-tuning; remove: {joined}"
            )
        return self

    @model_validator(mode="after")
    def _validate_prm_lora_block(self) -> "SoupConfig":
        """#795 — ``trainer/prm.py`` never reads ``training.lora``: every base
        parameter trains. A LoRA block that differs from the schema default is
        decorative and refused; ``r: 0`` states full fine-tuning, which is what
        PRM does, so it is allowed. The default block is not intent -- a dumped
        config writes it out -- so it is compared by value, not by fields-set."""
        if self.task != "prm":
            return self
        lora = self.training.lora
        if lora == LoraConfig() or lora.r == 0:
            return self
        raise ValueError(
            "task='prm' does not apply training.lora: the PRM trainer fine-tunes "
            "every base parameter. Remove the lora block (or set lora.r: 0)."
        )

    @model_validator(mode="after")
    def _validate_vocab_expansion_is_applied(self) -> "SoupConfig":
        """#1358 — ``data.add_new_tokens`` / ``data.new_special_tokens`` are added
        only by ``apply_vocab_expansion``, which only transformers setups call.
        Anywhere else they loaded and were dropped. The task check comes first:
        it holds on every backend, so switching backend never meets a second
        refusal from this check."""
        data = self.data
        fields = [f"data.{name}" for name in ("add_new_tokens", "new_special_tokens")
                  if getattr(data, name)]
        if not fields:
            return self
        field = fields[0]
        if self.task not in VOCAB_EXPANSION_TASKS:
            raise ValueError(
                f"{field} is not applied by task={self.task!r}: that trainer never adds "
                "tokens to its tokenizer or resizes its embeddings. Remove it."
            )
        if self.training.stream_layers:
            raise ValueError(
                f"{field} is not applied with training.stream_layers: the streamed "
                "model is built without the step that adds tokens and resizes the "
                "embeddings. Remove it, or turn off stream_layers."
            )
        if (self.backend == "unsloth" and self.task == "sft"
                and self.modality in ("vision", "audio")):
            # SFT's setup() sends vision / audio to their transformers setups before
            # it reads the backend, and both of those call apply_vocab_expansion
            # (review of #1622); the unsloth reason below would be the wrong one.
            return self
        if self.backend == "unsloth" and self.task not in UNSLOTH_SETUP_TASKS:
            return self  # that task's own backend refusal names the real problem
        if (self.backend == "mlx"
                and resolve_mlx_task(self.task, self.training.preference_loss) not in MLX_TASKS):
            return self  # _validate_mlx_task_support refuses the task itself
        if self.backend == "mlx" and self.task == "sft" and self.modality == "text":
            if self.training.quantization != "none":
                raise ValueError(
                    f"{field} is not applied on backend='mlx' with "
                    f"training.quantization={self.training.quantization!r}: native MLX "
                    "vocabulary expansion requires unquantized embeddings (quantization='none'). "
                    "Use quantization: none, or remove it."
                )
            return self
        why = {
            "unsloth": "its setup loads the model and attaches LoRA in one call, with "
            "no step that adds tokens",
            "mlx": "the MLX trainer never adds tokens to its tokenizer",
        }.get(self.backend)
        if why is not None:
            raise ValueError(
                f"{field} is not applied on backend={self.backend!r}: {why}. Use "
                "backend: transformers, or remove it."
            )
        return self

    @model_validator(mode="after")
    def _validate_moe_lora_task(self) -> "SoupConfig":
        """#1151 — ``moe_lora`` selects expert-FFN LoRA targets, so it is refused
        where no trainer can act on it: ``asr`` only ever loads Whisper, which has
        no experts, and ``moe_lora_routing`` builds no LoRA adapter at all. The
        classifier family reads it only on its opt-in adapter path
        (``classifier_lora: true`` with ``lora.r > 0``, as ``trainer/classifier.py``
        decides); without it that trainer full-fine-tunes, and there is no adapter
        for the flag to select targets for. Across tasks: every ``_setup_unsloth``
        attaches ``utils/unsloth.py``'s fixed attention list, and SFT's vision and
        audio setups build their adapter without the MoE step, so neither reads it
        (found by a local CodeRabbit review of #1179). MLX stays declared-ignored in
        ``backend_support`` instead, which ``soup doctor`` reports.

        #1264: the refusals in this check that hold on every backend run before
        the unsloth one, so switching backend never meets a second refusal from
        this check, and the unsloth reason is split by
        :data:`UNSLOTH_SETUP_TASKS`: a task with no unsloth setup does read the
        flag; there it is the backend that goes unapplied."""
        if not self.training.moe_lora:
            return self
        tcfg = self.training
        if self.task in ("classifier", "reranker", "cross_encoder") and not (
            tcfg.classifier_lora and tcfg.lora.r > 0
        ):
            raise ValueError(
                f"training.moe_lora is not applied by task={self.task!r} unless "
                "training.classifier_lora is true and training.lora.r > 0: without them that "
                "trainer full-fine-tunes and builds no adapter for the flag to select. Set "
                "classifier_lora: true and lora.r >= 1, or remove moe_lora."
            )
        if self.task == "sft" and self.modality in ("vision", "audio"):
            raise ValueError(
                f"training.moe_lora is not applied by task='sft' with "
                f"modality={self.modality!r}: that setup builds its adapter without the "
                "MoE target step. Remove moe_lora, or train with modality: text."
            )
        why = {
            "asr": "that trainer loads Whisper, which has no expert layers",
            "moe_lora_routing": "that trainer routes between existing adapters "
            "and builds no LoRA adapter of its own",
            "prm": "that trainer fine-tunes every base parameter and builds no LoRA adapter",
        }.get(self.task)
        if why is not None:
            raise ValueError(
                f"training.moe_lora is not applied by task={self.task!r}: {why}. "
                "Remove moe_lora (or set it to false)."
            )
        if self.backend != "unsloth":
            return self
        if self.task in UNSLOTH_SETUP_TASKS:
            raise ValueError(
                "training.moe_lora is not applied on backend='unsloth': unsloth attaches "
                "its own fixed attention targets and never reads the flag. Use backend: "
                "transformers, or remove moe_lora."
            )
        raise ValueError(
            f"training.moe_lora is refused with backend='unsloth': task={self.task!r} has "
            "no unsloth setup, so backend='unsloth' is not applied to it at all. Use "
            "backend: transformers, which applies moe_lora for this task."
        )

    @model_validator(mode="after")
    def _validate_peft_variant_backend_and_quantization(self) -> "SoupConfig":
        """Keep advertised PEFT variants on paths that actually implement them."""
        lcfg = self.training.lora
        variant = "vera" if lcfg.use_vera else ("dora" if lcfg.use_dora else lcfg.init_strategy)
        if variant == "random":
            return self
        if self.task == "moe_lora_routing":
            raise ValueError(
                f"training.lora variant {variant!r} is not applied by "
                "task='moe_lora_routing': that trainer loads existing adapters "
                "with PeftModel.from_pretrained instead of constructing a new "
                "adapter. Choose plain defaults here and configure the adapters "
                "through training.mole_task_adapters."
            )
        if self.backend != "transformers":
            from soup_cli.utils.quant_menu import is_quant_menu_format

            # mlx refuses Quant Menu formats in the quant-menu task validator below.
            if self.backend == "mlx" and is_quant_menu_format(self.training.quantization):
                return self
            if self.backend == "mlx" and variant == "dora":
                if lcfg.use_rslora or lcfg.rank_pattern or lcfg.alpha_pattern:
                    raise ValueError(
                        "MLX DoRA does not support lora.use_rslora, rank_pattern "
                        "or alpha_pattern; use scalar lora.r and lora.alpha."
                    )
                if (
                    self.task == "sft"
                    and self.modality == "text"
                    and self.training.quantization in ("none", "4bit")
                ):
                    return self
                raise ValueError(
                    "MLX DoRA requires task='sft', modality='text' and "
                    "quantization='none' or '4bit'. Use backend='transformers' "
                    "for other supported DoRA training paths."
                )
            raise ValueError(
                f"training.lora variant {variant!r} requires backend='transformers'; "
                f"backend={self.backend!r} has its own adapter constructor and cannot "
                "apply this PEFT method. Use backend='transformers' or choose plain LoRA."
            )
        if variant == "pissa" and self.training.quantization != "none":
            raise ValueError(
                "training.lora.init_strategy='pissa' requires "
                "training.quantization='none': PEFT PiSSA computes an SVD of the "
                "floating-point base weights during adapter initialization, so an "
                f"already quantized base ({self.training.quantization!r}) is invalid."
            )
        if variant == "loftq" and self.training.quantization != "none":
            raise ValueError(
                "training.lora.init_strategy='loftq' requires "
                "training.quantization='none': PEFT LoftQ quantizes the base model "
                "during adapter initialization, so passing an already quantized model "
                f"({self.training.quantization!r}) is invalid."
            )
        return self

    @model_validator(mode="after")
    def _validate_dora_quantization(self) -> "SoupConfig":
        """#1466 - refuse DoRA on a base whose peft LoRA layer has no DoRA variant.

        Without this the config loads and peft raises only when the adapter is
        attached, after the checkpoint download and the model load.
        """
        from soup_cli.utils.quant_menu import DORA_UNSUPPORTED_FORMATS

        if self.backend == "mlx":
            return self  # mlx refuses these formats itself, DoRA or not
        quant = self.training.quantization
        if self.training.lora.use_dora and quant in DORA_UNSUPPORTED_FORMATS:
            raise ValueError(
                f"training.lora.use_dora=True is not supported with "
                f"training.quantization={quant!r}: peft cannot apply DoRA to "
                f"{', '.join(sorted(DORA_UNSUPPORTED_FORMATS))} layers and raises "
                "when the adapter is attached, after the model has loaded. Set "
                "use_dora: false to train plain LoRA on this base, or use a "
                "4bit / 8bit / hqq:Nbit / unquantised base to keep DoRA."
            )
        return self

    @model_validator(mode="after")
    def _validate_chat_template_supported_tasks(self) -> "SoupConfig":
        """Reject overrides on tasks or backends that never apply them."""
        unsupported = {
            "pretrain",
            "embedding",
            "classifier",
            "reranker",
            "cross_encoder",
            "prm",
            "asr",
            "moe_lora_routing",
            "unlearn",
        }
        if (
            self.data.chat_template is not None
            and self.task in unsupported
            # Streaming supports only SFT/pretrain and has its own task-specific
            # rejection below; keep that more actionable error when enabled.
            and not self.training.stream_layers
        ):
            raise ValueError(
                "data.chat_template is not used by "
                f"task={self.task!r}; remove it or choose a conversational training task"
            )
        # MLX SFT and preference trainers render the model's shipped template only.
        # MLX GRPO applies the override, as the transformers path does (#1976).
        if (self.data.chat_template is not None and self.backend == "mlx"
                and self.task != "grpo"):
            raise ValueError(
                "data.chat_template is not applied by backend: mlx — the MLX "
                "trainer renders the model's shipped template only. Remove "
                "data.chat_template, or use backend: transformers."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _remap_root_level_misplaced_keys(cls, values):
        """v0.40.1 Part B — QA finding C2: users naturally write top-level
        ``lora:`` (LlamaFactory / Axolotl convention) but Soup nests it
        under ``training``. Without remap, Pydantic silently drops the
        misplaced key — including ``lora.init_strategy`` validation.

        Delegates to :func:`remap_root_level_misplaced_keys` so the unknown-key
        detector (``config/unknown_keys.py``) applies the *same* normalisation
        before it walks a raw config: a spelling this validator accepts must
        not be one the detector refuses (#879).
        """
        return remap_root_level_misplaced_keys(values)

    @model_validator(mode="after")
    def _validate_mlx_only_optimizers(self) -> "SoupConfig":
        """#1283 — `adamw_hf` and `muon` only build on ``backend: mlx``.

        transformers 5.x rejects both names in TrainingArguments
        (OptimizerNames), so a transformers/unsloth run would pass config
        load and crash inside the trainer after the model had loaded
        (#1269). The MLX backend never builds TrainingArguments — it has
        its own optimizer map (trainer/mlx_optim.py) with entries for both
        — so MLX keeps them and every other backend refuses them here.
        """
        from soup_cli.utils.optimizer_zoo import MLX_ONLY_OPTIMIZERS

        if self.backend == "mlx":
            return self
        opt = getattr(self.training, "optimizer", None)
        if opt is not None and opt in MLX_ONLY_OPTIMIZERS:
            raise ValueError(
                f"training.optimizer={opt!r} only works on backend: mlx "
                "(the MLX backend builds it itself); transformers 5.x "
                "rejects it in TrainingArguments on every other backend "
                "(#1269). Switch backend to 'mlx' or use one of "
                "adamw_torch, adamw_torch_fused, adamw_bnb_8bit, adafactor."
            )
        return self

    @model_validator(mode="after")
    def _validate_v028_speed_memory_supported_tasks(self) -> "SoupConfig":
        """v0.28.0 speed/memory features: every transformer-backend trainer
        is wired in v0.35.0 (#60). MLX backend trainers are still
        unsupported. Emit a precise ValueError that names the actual reason
        (MLX backend vs unknown task) so users get the right fix.
        """
        from soup_cli.utils.v028_features import supports_v028_features

        if supports_v028_features(self.task) and self.backend != "mlx":
            if self.backend == "unsloth" and self.training.quantization_aware == "fp8":
                from soup_cli.utils.advanced_precision import (
                    UNSLOTH_PRECISION_INCOMPATIBLE_REASON,
                )

                raise ValueError(
                    'v0.28.0 features [\'quantization_aware="fp8"\'] are not supported on the '
                    f"unsloth backend ({UNSLOTH_PRECISION_INCOMPATIBLE_REASON}). "
                    "Switch to backend='transformers' or remove these flags."
                )
            return self
        tcfg = self.training
        offenders: list[str] = []
        if tcfg.use_cut_ce:
            offenders.append("use_cut_ce")
        if tcfg.quantization_aware == "fp8":
            offenders.append('quantization_aware="fp8"')
        if tcfg.activation_offloading is not None:
            offenders.append("activation_offloading")
        if tcfg.fp8_attention and self.backend != "mlx":
            offenders.append("fp8_attention")
        if tcfg.nvfp4 and self.backend != "mlx":
            offenders.append("nvfp4")
        if not offenders:
            return self
        # Distinct reasons get distinct messages so users don't waste time
        # blaming MLX when their task is the actual offender.
        if self.backend == "mlx":
            raise ValueError(
                f"v0.28.0 features {offenders} are not supported on the "
                f"Apple Silicon mlx backend (no equivalent kernels). "
                "Switch to backend='transformers' or remove these flags."
            )
        raise ValueError(
            f"v0.28.0 features {offenders} are not wired for "
            f"task={self.task!r}. Supported tasks: see "
            "soup_cli.utils.v028_features.supports_v028_features."
        )

    @model_validator(mode="after")
    def _validate_multipack_supported_tasks(self) -> "SoupConfig":
        """v0.37.0 — multipack only ships for sft / pretrain on transformers.

        Multipack rewrites the DataLoader sampler; preference / RLHF tasks
        in v0.37.0 still use the per-pair sampler shape from TRL. MLX
        backend has its own DataLoader path and is not wired.
        """
        if not self.training.multipack:
            return self
        from soup_cli.utils.multipack import supports_multipack

        if self.backend == "mlx":
            raise ValueError(
                "multipack=true is not supported on the mlx backend "
                "in v0.37.0 (sampler injection is HF Trainer-specific). "
                "Use backend='transformers' or set multipack: false."
            )
        if not supports_multipack(self.task):
            raise ValueError(
                f"multipack=true is not supported for task={self.task!r} "
                "in v0.37.0 (only sft and pretrain are wired). "
                "Set multipack: false or switch task."
            )
        return self

    @model_validator(mode="after")
    def _validate_prefix_tree_supported(self) -> "SoupConfig":
        """``training.prefix_tree`` is wired where its equality was checked:
        text SFT through the HF trainer (resident or layer-streamed).

        Every refusal names what to change: a switch that silently did nothing
        would leave a run at its ordinary speed with no sign of why.
        """
        if not self.training.prefix_tree:
            return self
        from soup_cli.utils.prefix_tree_trainer import supports_prefix_tree

        if self.backend != "transformers":
            raise ValueError(
                f"training.prefix_tree is supported on backend='transformers' only; got "
                f"backend={self.backend!r} (it replaces the HF Trainer's dataloader and "
                "is checked on that path only). Use backend='transformers' or set "
                "prefix_tree: false."
            )
        if not supports_prefix_tree(self.task):
            raise ValueError(
                f"training.prefix_tree supports task='sft' only; got task={self.task!r}. "
                "It shares tokens that are not trained on, and only the SFT path is "
                "wired. Set prefix_tree: false or switch task."
            )
        if self.modality != "text":
            raise ValueError(
                f"training.prefix_tree supports modality='text' only; got "
                f"{self.modality!r} (its collator carries input_ids, labels and an "
                "attention mask, nothing else). Set prefix_tree: false."
            )
        if self.data.format == "raft":
            raise ValueError(
                "training.prefix_tree cannot be combined with data.format='raft': RAFT "
                "builds its own trainer and collator. Set prefix_tree: false."
            )
        if self.data.replay is not None:
            raise ValueError(
                "training.prefix_tree is incompatible with data.replay (grouping "
                "examples by their shared beginning breaks the replay ratio). "
                "Remove one of the two."
            )
        if self.data.interleave is not None:
            raise ValueError(
                "training.prefix_tree is incompatible with data.interleave (grouping "
                "examples by their shared beginning breaks the per-source mixture ratio). "
                "Remove one of the two."
            )
        return self

    @model_validator(mode="after")
    def _validate_curriculum_dynamic_supported(self) -> "SoupConfig":
        """v0.48.0 Part A — Curriculum-Aware dynamic telemetry.

        BETA: v0.53.5 #115 widens the allowlist to every transformer-backend
        trainer (sft / pretrain / dpo / grpo / kto / orpo / simpo / ipo / bco /
        reward_model / embedding / ppo / preference) — the v0.53.5
        DynamicCurriculumCallback is shared via ``utils.peft_wiring``.
        MLX backend remains rejected (callback is HF Trainer-specific).
        """
        if not self.training.curriculum_dynamic:
            return self
        if self.backend == "mlx":
            raise ValueError(
                "curriculum_dynamic is not supported on the mlx backend "
                "(callback is HF Trainer-specific). "
                "Use backend='transformers' or set curriculum_dynamic: false."
            )
        supported = {
            "sft", "pretrain", "dpo", "grpo", "kto", "orpo", "simpo", "ipo",
            "bco", "reward_model", "embedding", "ppo", "preference",
        }
        if self.task not in supported:
            raise ValueError(
                f"curriculum_dynamic is not supported for task={self.task!r} "
                "(only transformer-backend trainers in v0.53.5). "
                "Set curriculum_dynamic: false or switch task."
            )
        return self

    @model_validator(mode="after")
    def _validate_longlora_compat(self) -> "SoupConfig":
        """v0.49.0 Part C — LongLoRA S² shifted-sparse attention requires
        ``task=sft``, ``backend=transformers``, and a Llama-family base.

        Unreachable while ``TrainingConfig._refuse_longlora`` refuses
        ``use_longlora: true`` (#1240); kept for the real S² implementation.
        """
        if not self.training.use_longlora:
            return self
        from soup_cli.utils.longlora import validate_longlora_compat

        try:
            validate_longlora_compat(
                model_name=self.base,
                task=self.task,
                backend=self.backend,
                use_ring_attention=self.training.use_ring_attention,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_grpo_variant_supported(self) -> "SoupConfig":
        """v0.50.0 Part A — ``grpo_variant`` only valid on task='grpo' and
        transformers/unsloth backends. MLX rejected with distinct message
        (matches v0.34.0 review-fix policy of distinct error reasons).

        The trainer applies the non-standard variant losses
        (``trainer/grpo.py``).
        """
        if self.training.grpo_variant is None:
            return self
        if self.task != "grpo":
            raise ValueError(
                f"grpo_variant is only valid when task='grpo'; "
                f"got task={self.task!r}"
            )
        if self.backend == "mlx":
            raise ValueError(
                "grpo_variant is not supported on backend=mlx: MLX GRPO trains "
                "TRL's default objective (loss_type='dapo') only. Remove "
                "training.grpo_variant, or use backend: transformers."
            )
        return self

    @model_validator(mode="after")
    def _validate_long_context_grpo(self) -> "SoupConfig":
        """v0.50.0 Part B — ``long_context_grpo`` compatibility gate.

        Delegates to :func:`grpo_long_context.validate_long_context_grpo_compat`
        so the rules are single-source-of-truth (mirrors v0.49.0 LongLoRA).
        Staged field is accepted but unconsumed; the release that refuses it is
        named once, in ``config/staged_fields.py`` (#808).
        """
        if not self.training.long_context_grpo:
            return self
        from soup_cli.utils.grpo_long_context import (
            validate_long_context_grpo_compat,
        )

        try:
            validate_long_context_grpo_compat(
                task=self.task,
                backend=self.backend,
                use_ring_attention=self.training.use_ring_attention,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_prm_compat(self) -> "SoupConfig":
        """v0.50.0 Part E — ``task='prm'`` schema gate.

        Delegates to :func:`prm.validate_prm_compat` so the rules are
        single-source-of-truth. Training runs through
        ``trainer/prm.py``'s ``PRMTrainerWrapper``.
        """
        if self.task != "prm":
            return self
        from soup_cli.utils.prm import validate_prm_compat

        try:
            validate_prm_compat(
                task=self.task,
                data_format=self.data.format,
                backend=self.backend,
                modality=self.modality,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_vision_grpo(self) -> "SoupConfig":
        """v0.50.0 Part E — ``vision_grpo=True`` compat gate."""
        if not self.training.vision_grpo:
            return self
        from soup_cli.utils.prm import validate_vision_grpo_compat

        try:
            validate_vision_grpo_compat(
                task=self.task,
                modality=self.modality,
                backend=self.backend,
                base=self.base,  # v0.53.3 #129 — name-regex VLM probe
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_grpo_stability_task_gate(self) -> "SoupConfig":
        """v0.50.0 Part D — GRPO-specific stability knobs require task='grpo'.

        Surfaces a probable footgun where a user sets one of the seven new
        GRPO stability fields on a non-GRPO task (where they are a silent
        no-op). Mirrors v0.49.0 LongLoRA / v0.48.0 curriculum_dynamic
        task-gate policy.
        """
        tcfg = self.training
        grpo_only_fields = {
            "ref_model_ema_alpha": tcfg.ref_model_ema_alpha,
            "replay_buffer_size": tcfg.replay_buffer_size,
            "async_grpo_prefetch": tcfg.async_grpo_prefetch,
            "tis_threshold": tcfg.tis_threshold,
            "mask_truncated_completions": tcfg.mask_truncated_completions,
            "defer_rerolling": tcfg.defer_rerolling,
            "skip_zero_advantage": tcfg.skip_zero_advantage,
            "off_policy_mask_threshold": tcfg.off_policy_mask_threshold,
            "grpo_fp16": tcfg.grpo_fp16,
        }
        # Bool defaults are False; Optional defaults are None.
        active = [
            name for name, value in grpo_only_fields.items()
            if value not in (None, False)
        ]
        if not active:
            return self
        if self.task != "grpo":
            raise ValueError(
                f"GRPO stability fields {active} require task='grpo'; "
                f"got task={self.task!r}"
            )
        if self.backend == "mlx":
            # #1976: task='grpo' here, and _refuse_mlx_grpo_scope names each
            # field with the reason and a remedy.
            return self
        return self

    @model_validator(mode="after")
    def _validate_grpo_fp16_amp_exclusive(self) -> "SoupConfig":
        """v0.53.3 #128 — ``grpo_fp16`` and ``auto_mixed_precision`` do not
        combine; #1618 sharpens why: the GRPO trainer never reads
        ``auto_mixed_precision`` at all (``_validate_auto_mixed_precision_task_gate``
        refuses the field on ``task='grpo'`` outright), so ``grpo_fp16`` is
        the only way to pick the dtype there. The combo is refused here first
        so a config carrying both flags is told to drop
        ``auto_mixed_precision`` rather than just handed the task-gate error.
        """
        # Short-circuit when task is not 'grpo' so the v0.50.0 stability
        # task-gate error fires first (code-review HIGH fix — keeps a
        # consistent "wrong-task" diagnosis ahead of the mutual-exclusion
        # one, regardless of validator execution order).
        if self.task != "grpo":
            return self
        if self.training.grpo_fp16 and self.training.auto_mixed_precision:
            raise ValueError(
                "grpo_fp16=True and auto_mixed_precision=true cannot be "
                "combined on task='grpo': the GRPO trainer never reads "
                "auto_mixed_precision, so grpo_fp16 is the only way to pick "
                "the dtype there. Remove auto_mixed_precision."
            )
        return self

    @model_validator(mode="after")
    def _validate_fp16_init_scale_task(self) -> "SoupConfig":
        """``training.fp16_init_scale`` is applied by the transformers
        SFT wrapper's ``_finish_setup`` only; elsewhere it would be accepted and never reach
        the scaler. Refused on every other task and backend, naming both gates.
        """
        if self.training.fp16_init_scale is None:
            return self
        if self.task != "sft" or self.backend != "transformers":
            raise ValueError(
                "training.fp16_init_scale is applied only with task='sft' and "
                f"backend='transformers' (got task={self.task!r}, "
                f"backend={self.backend!r}); remove it here."
            )
        return self

    @model_validator(mode="after")
    def _validate_hub_supported(self) -> "SoupConfig":
        """v0.51.0 Part E — ``hub`` other than ``hf`` requires a non-mlx
        backend.

        ``mlx-lm`` has no ModelScope/Modelers download integration, so a
        config that pairs ``backend: mlx`` + ``hub: modelscope`` would fail
        at runtime with a confusing ``mlx-lm`` error. Reject loudly at
        config-load with a distinct message (matches v0.34.0 review-fix
        policy).
        """
        if self.training.hub == "hf":
            return self
        if self.backend == "mlx":
            raise ValueError(
                f"hub={self.training.hub!r} is not supported on "
                "backend=mlx (mlx-lm only downloads from HF Hub). "
                "Use hub='hf' on the mlx backend."
            )
        return self

    @model_validator(mode="after")
    def _validate_tts_compat(self) -> "SoupConfig":
        """v0.52.0 Part A — ``task='tts'`` gate."""
        tcfg = self.training
        if self.task != "tts" and tcfg.tts_family is None and tcfg.tts_emotion is None:
            return self
        if self.task == "tts":
            from soup_cli.utils.tts import (
                validate_emotion_tag,
                validate_tts_compat,
            )

            try:
                validate_tts_compat(
                    task=self.task,
                    modality=self.modality,
                    backend=self.backend,
                )
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
            if tcfg.tts_family is None:
                raise ValueError(
                    "task='tts' requires a runnable training.tts_family in "
                    "(orpheus, llasa, sesame_csm, spark, oute)"
                )
            if tcfg.tts_family == "sesame_csm":
                from soup_cli.utils.csm import validate_csm_config

                validate_csm_config(self)
            if self.data.format == "audio" and tcfg.tts_family in {"spark", "oute"}:
                from soup_cli.utils.tts_codec import incompatible_live_codec_error

                raise ValueError(str(incompatible_live_codec_error(tcfg.tts_family)))
            if tcfg.tts_emotion is not None:
                try:
                    validate_emotion_tag(tcfg.tts_emotion, family=tcfg.tts_family)
                except ValueError as exc:
                    raise ValueError(str(exc)) from exc
            return self
        # tts_family / tts_emotion outside task='tts' is a silent-no-op
        # footgun; reject loudly (mirrors v0.50.0 GRPO stability policy).
        if tcfg.tts_family is not None:
            raise ValueError(
                f"training.tts_family={tcfg.tts_family!r} requires task='tts'; "
                f"got task={self.task!r}"
            )
        if tcfg.tts_emotion is not None:
            raise ValueError(
                f"training.tts_emotion={tcfg.tts_emotion!r} requires task='tts'; "
                f"got task={self.task!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_classifier_compat(self) -> "SoupConfig":
        """v0.52.0 Part B — classifier / reranker / cross_encoder gate.

        Lazy-import policy (code-review fix): guard the import behind the
        cheap str-only ``self.task`` check so the common ``task='sft'`` hot
        path does not pay an import cost on every config load.
        """
        tcfg = self.training
        classifier_tasks = {"classifier", "reranker", "cross_encoder"}
        classifier_fields_set = (
            tcfg.num_labels is not None
            or tcfg.classifier_kind is not None
            or tcfg.label_names is not None
            # v0.71.12 #146 — classifier_lora is an opt-in (default False); a
            # True value outside the classifier family is a silent-no-op
            # footgun, so it counts as a classifier-only field.
            or bool(getattr(tcfg, "classifier_lora", False))
        )
        if self.task not in classifier_tasks and not classifier_fields_set:
            return self
        from soup_cli.utils.classifier import (
            is_classifier_task,
            validate_classifier_compat,
        )

        if is_classifier_task(self.task):
            try:
                validate_classifier_compat(
                    task=self.task,
                    backend=self.backend,
                    modality=self.modality,
                )
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
            if tcfg.num_labels is None:
                raise ValueError(
                    f"task={self.task!r} requires training.num_labels "
                    "(positive int <= 1024)"
                )
            if (
                tcfg.label_names is not None
                and len(tcfg.label_names) != tcfg.num_labels
            ):
                raise ValueError(
                    f"len(label_names)={len(tcfg.label_names)} does not "
                    f"match num_labels={tcfg.num_labels}"
                )
            return self
        # Reject classifier-only fields when task is not a classifier task.
        for field in ("num_labels", "classifier_kind", "label_names"):
            value = getattr(tcfg, field)
            if value is not None:
                raise ValueError(
                    f"training.{field} requires task in "
                    "(classifier, reranker, cross_encoder); "
                    f"got task={self.task!r}"
                )
        if getattr(tcfg, "classifier_lora", False):
            raise ValueError(
                "training.classifier_lora requires task in "
                "(classifier, reranker, cross_encoder); "
                f"got task={self.task!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_cross_encoder_format(self) -> "SoupConfig":
        """#1219 - only the cross_encoder trainer reads pair rows."""
        if self.data.format == "cross_encoder" and self.task != "cross_encoder":
            raise ValueError(
                "data.format='cross_encoder' requires task='cross_encoder'; "
                f"got task={self.task!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_distill_compat(self) -> "SoupConfig":
        """v0.52.0 Part C — ``task='distill'`` gate."""
        tcfg = self.training
        # v0.71.12 #145 — distill_mode defaults to "token"; a non-default
        # "sequence" counts as a distill-only field (silent-no-op footgun
        # rejection outside task='distill').
        distill_mode_set = tcfg.distill_mode != "token"
        distill_fields_set = (
            tcfg.teacher_model is not None
            or tcfg.distill_divergence is not None
            or tcfg.distill_temperature is not None
            or distill_mode_set
            or tcfg.distill_chunk_size is not None
            or bool(tcfg.distill_checkpoint)
        )
        if self.task == "distill":
            from soup_cli.utils.distill import validate_distill_compat

            try:
                validate_distill_compat(
                    task=self.task,
                    backend=self.backend,
                    teacher_model=tcfg.teacher_model,
                )
            except ValueError as exc:
                raise ValueError(str(exc)) from exc

            if self.modality != "text":
                raise ValueError(
                    "task='distill' requires modality='text': the distill trainer "
                    "loads a text-only student and teacher and does not process "
                    f"vision or audio inputs; got modality={self.modality!r}."
                )

            chunk_offenders = [
                name
                for name, val in (
                    ("distill_chunk_size", tcfg.distill_chunk_size),
                    (
                        "distill_checkpoint",
                        tcfg.distill_checkpoint if tcfg.distill_checkpoint else None,
                    ),
                )
                if val is not None
            ]
            if chunk_offenders:
                if tcfg.uld_strategy is not None:
                    raise ValueError(
                        f"Distillation fields {chunk_offenders} are incompatible with "
                        f"training.uld_strategy={tcfg.uld_strategy!r}; "
                        "chunked evaluation applies only to standard token-level distillation"
                    )
                if tcfg.minillm_enabled:
                    raise ValueError(
                        f"Distillation fields {chunk_offenders} are incompatible with "
                        "training.minillm_enabled=True; "
                        "chunked evaluation applies only to standard token-level distillation"
                    )
                if tcfg.distill_mode == "sequence":
                    raise ValueError(
                        f"Distillation fields {chunk_offenders} are incompatible with "
                        "training.distill_mode='sequence'; "
                        "chunked evaluation applies only to token-level distillation"
                    )
            return self
        if distill_fields_set:
            offenders = [
                name for name, value in (
                    ("teacher_model", tcfg.teacher_model),
                    ("distill_divergence", tcfg.distill_divergence),
                    ("distill_temperature", tcfg.distill_temperature),
                    ("distill_mode", tcfg.distill_mode if distill_mode_set else None),
                    ("distill_chunk_size", tcfg.distill_chunk_size),
                    (
                        "distill_checkpoint",
                        tcfg.distill_checkpoint if tcfg.distill_checkpoint else None,
                    ),
                ) if value is not None
            ]
            raise ValueError(
                f"Distillation fields {offenders} require task='distill'; "
                f"got task={self.task!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_bitnet_compat(self) -> "SoupConfig":
        """v0.52.0 Part D — ``quantization='bitnet_1.58'`` gate."""
        if self.training.quantization != "bitnet_1.58":
            return self
        raise ValueError(
            "BitNet 1.58 training is not implemented yet; "
            "the export path `soup export --format tq1_0` works on an "
            "existing BitNet checkpoint."
        )

    @model_validator(mode="after")
    def _validate_ebft_compat(self) -> "SoupConfig":
        """v0.52.0 Part E — ``ebft_variant`` requires SFT, non-MLX.

        While ``TrainingConfig._refuse_ebft_variant`` refuses every non-null
        ``ebft_variant`` (#1230), only the temperature-alone branch is
        reachable; the task/backend gate is kept for the real objective.
        """
        tcfg = self.training
        if tcfg.ebft_variant is None and tcfg.ebft_temperature is None:
            return self
        if tcfg.ebft_variant is None and tcfg.ebft_temperature is not None:
            raise ValueError(
                "training.ebft_temperature only applies to "
                "training.ebft_variant, which is refused at config load "
                "(#1230): EBFT is not yet a distinct objective. Remove "
                "ebft_temperature."
            )
        from soup_cli.utils.ebft_gdpo import validate_ebft_compat

        try:
            validate_ebft_compat(task=self.task, backend=self.backend)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_gdpo_compat(self) -> "SoupConfig":
        """Legacy task/backend gate; #1309 refuses non-null values at the field first."""
        if self.training.gdpo_variant is None:
            return self
        from soup_cli.utils.ebft_gdpo import validate_gdpo_compat

        try:
            validate_gdpo_compat(task=self.task, backend=self.backend)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_reasoning_effort_task_gate(self) -> "SoupConfig":
        """Refuse ``reasoning_effort`` / ``train_on_eot`` on a task that never reads them.

        Both are applied by ``data.sft_format.build_format_row``, whose trainer
        callers are sft (its text path, inherited by tts's
        ``TTSTrainerWrapper.setup``) and distill (#806). pretrain, classifier,
        reranker and cross_encoder never call it, so the flags loaded there and
        changed nothing. pretrain also passes ``train_on_eot`` to the
        ``soup data preprocess`` cache key (#1054), but its rows are
        ``labels = input_ids`` either way, so the flag is refused there too.
        """
        tcfg = self.training
        if (
            tcfg.reasoning_effort is not None
            and self.task not in REASONING_EFFORT_AWARE_TASKS
        ):
            raise ValueError(
                f"training.reasoning_effort={tcfg.reasoning_effort!r} requires "
                f"task in {sorted(REASONING_EFFORT_AWARE_TASKS)}; got task={self.task!r}. "
                "Only those tasks build their rows with the SFT formatter that "
                "injects it, so elsewhere it would be ignored. Use task: sft, "
                "tts or distill, or remove training.reasoning_effort."
            )
        if tcfg.train_on_eot and self.task not in TRAIN_ON_EOT_AWARE_TASKS:
            raise ValueError(
                f"training.train_on_eot=true requires task in "
                f"{sorted(TRAIN_ON_EOT_AWARE_TASKS)}; got task={self.task!r}. "
                "Only those tasks build their rows with the SFT formatter that "
                "applies the loss mask, so elsewhere it would be ignored. Use "
                "task: sft, tts or distill, or remove training.train_on_eot."
            )
        return self

    @model_validator(mode="after")
    def _validate_fast_lora_supported(self) -> "SoupConfig":
        """#792 — the first slice of ``training.fast_lora``. The kernels patch
        peft's LoRA modules on a text model trained by the SFT wrapper; every
        other setting is refused with its reason rather than left unpatched."""
        tcfg = self.training
        if not tcfg.fast_lora:
            return self
        lora = tcfg.lora
        reason = None
        if self.backend != "transformers":
            reason = (
                f"needs backend='transformers'; got backend={self.backend!r}. The "
                f"kernels replace peft's LoRA modules, which that backend does not use."
            )
        elif self.modality != "text":
            reason = f"supports modality='text' only; got modality={self.modality!r}."
        elif self.task != "sft":
            reason = (
                f"supports task='sft' only; got task={self.task!r}. Other trainers "
                f"are not tested with the kernels yet."
            )
        elif lora.r == 0:
            reason = "needs a LoRA; lora.r=0 trains the full model, with no LoRA to patch."
        elif tcfg.unfrozen_parameters or tcfg.lisa_enabled:
            name = "unfrozen_parameters" if tcfg.unfrozen_parameters else "lisa_enabled"
            reason = (
                f"cannot be combined with training.{name}: that mode trains the "
                f"model's own weights and skips the LoRA setup the kernels hook into."
            )
        elif tcfg.quantization_aware == "fp8":
            # (QuEST needs lora.r=0, refused above.)
            reason = (
                "cannot be combined with training.quantization_aware='fp8': FP8 "
                "training converts the projections, and the kernels read their "
                "weights directly, around the conversion."
            )
        elif lora.use_dora or lora.use_vera:
            name = "use_dora" if lora.use_dora else "use_vera"
            reason = (
                f"cannot be combined with lora.{name}: the kernels compute plain "
                f"LoRA, not that adapter's update."
            )
        elif lora.target_parameters:
            reason = (
                "cannot be combined with lora.target_parameters: those adapters "
                "wrap parameters, not the Linear modules the kernels patch."
            )
        elif tcfg.quantization not in ("none", "4bit"):
            reason = (
                f"supports quantization 'none' or '4bit'; got "
                f"quantization={tcfg.quantization!r}."
            )
        elif lora.dropout != 0:
            reason = (
                f"needs lora.dropout: 0; got {lora.dropout} (Soup's default is 0.05). "
                f"peft gives every projection its own dropout, so q/k/v and gate/up "
                f"would no longer share the one input the kernels read."
            )
        elif tcfg.use_liger:
            reason = (
                "cannot be combined with training.use_liger: Liger already replaces "
                "the MLP's forward, and fast_lora would replace it again. Keep one "
                "of them."
            )
        if reason is not None:
            raise ValueError(f"training.fast_lora {reason}")
        return self

    @model_validator(mode="after")
    def _validate_embed_on_host(self) -> "SoupConfig":
        tcfg = self.training
        if not tcfg.embed_on_host:
            return self
        if self.task != "sft" or self.backend != "transformers":
            raise ValueError(
                "training.embed_on_host requires task='sft' and backend='transformers'"
            )
        if self.modality != "text":
            raise ValueError("training.embed_on_host requires modality='text'")
        if tcfg.quantization not in ("4bit", "8bit"):
            raise ValueError("training.embed_on_host requires quantization='4bit' or '8bit'")
        if tcfg.stream_layers:
            raise ValueError(
                "training.embed_on_host requires resident SFT with training.stream_layers=false"
            )
        if tcfg.unfrozen_parameters:
            raise ValueError(
                "training.embed_on_host requires a frozen input embedding. "
                "Remove training.unfrozen_parameters"
            )
        if tcfg.packed_lora is not None and tcfg.packed_lora.enabled:
            raise ValueError("training.embed_on_host cannot be combined with training.packed_lora")
        return self

    @model_validator(mode="after")
    def _validate_packed_lora_supported(self) -> "SoupConfig":
        """``training.packed_lora``: the kernels run one Qwen2 QLoRA SFT step; every other
        setting is refused with its reason (``kernels/packed_lora/config.py``) rather than
        left unpatched."""
        problem = packed_lora_problem(self, self.training.packed_lora)
        if problem is not None:
            raise ValueError(problem)
        return self

    @model_validator(mode="after")
    def _validate_kernel_flags_task_gate(self) -> "SoupConfig":
        """#806: use_flash_attn / use_liger are read only by the SFT-family
        trainer (sft.py, inherited by tts.py's ``TTSTrainerWrapper``); every
        other task ignores both, so reject rather than silently no-op.
        """
        tcfg = self.training
        if tcfg.use_liger and self.task not in SFT_KERNEL_AWARE_TASKS:
            # #1425: a blend reads the logits of the trainer's forward pass.
            blend = (
                ". A preference_loss_weights blend could not use it either: trl's "
                "Liger loss returns no logits for the blend to read."
                if self.task == "preference" and tcfg.preference_loss_weights
                else ""
            )
            raise ValueError(
                f"training.use_liger=true requires task in "
                f"{sorted(SFT_KERNEL_AWARE_TASKS)}; got task={self.task!r}{blend}"
            )
        if tcfg.use_flash_attn and self.task not in SFT_KERNEL_AWARE_TASKS:
            raise ValueError(
                f"training.use_flash_attn=true requires task in "
                f"{sorted(SFT_KERNEL_AWARE_TASKS)}; got task={self.task!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_auto_mixed_precision_task_gate(self) -> "SoupConfig":
        """#1618: auto_mixed_precision is read only by the SFT trainer
        (sft.py:_resolve_mixed_precision, inherited by tts.py through
        super()); every other trainer picks bf16/fp16 on its own and never
        looks at the field, so refuse rather than silently run at the
        trainer's default precision. Only ``true`` is refused: dumped configs
        and recipe snapshots write the ``false`` default, and those must keep
        loading.
        """
        if self.training.auto_mixed_precision and self.task not in AMP_APPLYING_TASKS:
            raise ValueError(
                f"training.auto_mixed_precision=true is not applied by "
                f"task={self.task!r}: only task in {sorted(AMP_APPLYING_TASKS)} "
                f"picks bf16/fp16 from the model and GPU ('tts' trains through "
                f"the SFT trainer), so this run would train at the trainer's "
                f"default precision. Use task='sft', or remove the key."
            )
        return self

    @model_validator(mode="after")
    def _validate_neftune_alpha_task_gate(self) -> "SoupConfig":
        """#1820: refuse ``neftune_alpha`` on tasks whose trainer never reads it.

        ``training.neftune_alpha`` is forwarded to
        ``TrainingArguments.neftune_noise_alpha`` by the SFT-family wrappers
        (``sft.py``, inherited by ``tts.py``) and by the preference-style
        wrappers (``dpo.py``, ``ipo.py``, ``kto.py``, ``orpo.py``,
        ``simpo.py``, ``bco.py``).  The ``preference`` dispatcher delegates to
        one of those, so it also applies.  Every other task silently drops the
        field — refuse it at load time so the user sees the mismatch instead of
        training without NEFTune noise and wondering why.
        """
        tcfg = self.training
        if tcfg.neftune_alpha is not None and self.task not in NEFTUNE_APPLYING_TASKS:
            raise ValueError(
                f"training.neftune_alpha={tcfg.neftune_alpha!r} is set, but "
                f"task={self.task!r} never applies it (any value, including 0.0, "
                f"is refused). Only tasks in {sorted(NEFTUNE_APPLYING_TASKS)} forward "
                f"it to TrainingArguments.neftune_noise_alpha. Remove "
                f"training.neftune_alpha, or use one of those tasks."
            )
        return self

    @model_validator(mode="after")
    def _validate_moe_flags_reach_a_trainer(self) -> "SoupConfig":
        """#798 — refuse MoE flags on tasks whose trainer never reads them.

        ``moe_expert_quant`` and ``train_router_only`` are applied in
        ``trainer/sft.py`` only; ``moe_aux_loss_coeff`` in ``sft.py`` and
        ``pretrain.py``. On every other task they were accepted, stored in the
        run's config, and silently not applied -- the defect class this release
        cycle spent its time removing. (The version is deliberately not spelled
        out here: ``config/unknown_keys.py`` is the one file allowed to hold it,
        and ``test_issue627...::test_the_version_is_written_out_in_exactly_one_source_file``
        fails on a second copy.)

        ``moe_aux_loss_coeff``'s default is ``0.01``, and a dumped config writes
        it out, so only a NON-DEFAULT value is refused: refusing the default
        would break every stored config and the shipped MoE recipes that
        write it explicitly.
        """
        tcfg = self.training
        if self.task not in _MOE_EXPERT_KNOB_TASKS:
            for field in ("moe_expert_quant", "train_router_only"):
                value = getattr(tcfg, field, None)
                if value:
                    raise ValueError(
                        f"training.{field} is not applied by task={self.task!r}: "
                        f"only {sorted(_MOE_EXPERT_KNOB_TASKS)} read it "
                        f"(trainer/sft.py), so it would be stored and never take "
                        f"effect. Remove it, or use one of those tasks."
                    )
        default_aux = type(tcfg).model_fields["moe_aux_loss_coeff"].default
        if self.task not in _MOE_AUX_LOSS_TASKS:
            if tcfg.moe_aux_loss_coeff != default_aux:
                raise ValueError(
                    f"training.moe_aux_loss_coeff={tcfg.moe_aux_loss_coeff!r} is "
                    f"not applied by task={self.task!r}: only "
                    f"{sorted(_MOE_AUX_LOSS_TASKS)} read it (sft.py, "
                    f"pretrain.py). Remove it, or use one of those tasks."
                )
            return self
        if self.task == "sft" and self.modality in ("vision", "audio"):
            # #1394: only SFT's text setup reads it. The vision and audio setups
            # build their model without the MoE step, the same gap #1179 closed
            # for moe_lora on these paths.
            if tcfg.moe_aux_loss_coeff != default_aux:
                raise ValueError(
                    f"training.moe_aux_loss_coeff={tcfg.moe_aux_loss_coeff!r} is "
                    f"not applied by task='sft' with modality={self.modality!r}: "
                    "that setup never applies the MoE auxiliary loss. Remove it, "
                    "or train with modality: text."
                )
        if self.backend == "unsloth":
            # #1412: unsloth loader never applies the MoE auxiliary loss coefficient.
            if tcfg.moe_aux_loss_coeff != default_aux:
                raise ValueError(
                    f"training.moe_aux_loss_coeff={tcfg.moe_aux_loss_coeff!r} is "
                    "not applied on backend='unsloth': that setup never applies "
                    "the MoE auxiliary loss. Remove it, or train with backend: transformers."
                )
        if tcfg.stream_layers:
            # #1412: layer streaming setup never sets the router coefficient.
            if tcfg.moe_aux_loss_coeff != default_aux:
                raise ValueError(
                    f"training.moe_aux_loss_coeff={tcfg.moe_aux_loss_coeff!r} is "
                    "not applied with training.stream_layers: that setup never "
                    "applies the MoE auxiliary loss. Remove it, or train without stream_layers."
                )
        return self

    @model_validator(mode="after")
    def _validate_moe_expert_quant_compat(self) -> "SoupConfig":
        """v0.52.0 Part F — ``moe_expert_quant`` + ``train_router_only`` gates."""
        tcfg = self.training
        from soup_cli.utils.moe_quant import (
            validate_moe_expert_quant_compat,
            validate_train_router_only_compat,
        )

        if tcfg.moe_expert_quant is not None:
            try:
                validate_moe_expert_quant_compat(
                    backend=self.backend, moe_lora=tcfg.moe_lora,
                )
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        if tcfg.train_router_only:
            try:
                validate_train_router_only_compat(
                    backend=self.backend, moe_lora=tcfg.moe_lora,
                )
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_unfrozen_parameters(self) -> "SoupConfig":
        """v0.71.23 #266 — Spectrum targeted-training compatibility gates.

        ``unfrozen_parameters`` is full fine-tuning of a hand-picked parameter
        set (LoRA off), so it is mutually exclusive with the LoRA feature
        flags and with the other parameter-freezing mechanisms. Wired only in
        the transformers SFT trainer.
        """
        tcfg = self.training
        if not tcfg.unfrozen_parameters:
            return self
        if self.task != "sft":
            raise ValueError(
                f"training.unfrozen_parameters (Spectrum targeted training) "
                f"requires task='sft'; got task={self.task!r}"
            )
        if self.backend != "transformers":
            raise ValueError(
                f"training.unfrozen_parameters requires backend='transformers'; "
                f"got backend={self.backend!r}"
            )
        if self.modality != "text":
            raise ValueError(
                f"training.unfrozen_parameters requires modality='text' "
                f"(the Spectrum branch is wired in the text SFT trainer); "
                f"got modality={self.modality!r}"
            )
        if tcfg.quantization != "none":
            raise ValueError(
                f"training.unfrozen_parameters (Spectrum full fine-tuning) "
                f"requires quantization='none' (got {tcfg.quantization!r}); "
                f"quantized weights cannot be trained directly. For a quantized "
                f"run, drop unfrozen_parameters and use LoRA (QLoRA)."
            )
        freeze_conflicts = []
        if tcfg.freeze_layers is not None:
            freeze_conflicts.append("freeze_layers")
        if tcfg.freeze_ratio is not None:
            freeze_conflicts.append("freeze_ratio")
        if tcfg.train_router_only:
            freeze_conflicts.append("train_router_only")
        if tcfg.expand_layers is not None:
            freeze_conflicts.append("expand_layers")
        if tcfg.freeze_trainable_layers is not None:
            freeze_conflicts.append("freeze_trainable_layers")
        if freeze_conflicts:
            raise ValueError(
                f"training.unfrozen_parameters is mutually exclusive with "
                f"{', '.join(freeze_conflicts)} (each independently selects "
                f"which parameters train)"
            )
        lcfg = tcfg.lora
        lora_conflicts = []
        if lcfg.use_dora:
            lora_conflicts.append("lora.use_dora")
        if lcfg.use_vera:
            lora_conflicts.append("lora.use_vera")
        if lcfg.use_olora:
            lora_conflicts.append("lora.use_olora")
        if lcfg.use_rslora:
            lora_conflicts.append("lora.use_rslora")
        if lcfg.target_parameters:
            lora_conflicts.append("lora.target_parameters")
        if tcfg.moe_lora:
            lora_conflicts.append("moe_lora")
        if tcfg.use_longlora:
            lora_conflicts.append("use_longlora")
        if tcfg.relora_steps is not None:
            lora_conflicts.append("relora_steps")
        if tcfg.loraplus_lr_ratio is not None:
            lora_conflicts.append("loraplus_lr_ratio")
        if tcfg.use_lorafa:
            lora_conflicts.append("use_lorafa")
        if lora_conflicts:
            raise ValueError(
                f"training.unfrozen_parameters (Spectrum full fine-tuning, "
                f"LoRA off) is mutually exclusive with LoRA features: "
                f"{', '.join(lora_conflicts)}"
            )
        return self

    @model_validator(mode="after")
    def _validate_lisa_compat(self) -> "SoupConfig":
        """v0.71.34 #267 — LISA compatibility gates.

        LISA is full-FT of a rotating set of decoder layers (LoRA off), so it
        shares Spectrum's ``unfrozen_parameters`` gate: transformers + text +
        quantization=none, mutually exclusive with the LoRA feature flags, the
        other freeze mechanisms, and ``unfrozen_parameters`` itself.

        #307 — the task gate is ``_LISA_SUPPORTED_TASKS`` rather than ``sft``
        alone: continued pre-training is the same full-FT-of-active-layers
        mechanism, and ``trainer/pretrain.py`` wires the callback the same way.
        """
        tcfg = self.training
        if not tcfg.lisa_enabled:
            # Footgun: a non-default lisa_* while LISA is off almost certainly
            # means the user forgot lisa_enabled=true.
            if (
                tcfg.lisa_num_layers != 2
                or tcfg.lisa_interval_steps != 20
                or tcfg.lisa_reset_optimizer is not True
                or tcfg.lisa_train_embeddings is not True
            ):
                raise ValueError(
                    "training.lisa_* set but lisa_enabled is false — set "
                    "lisa_enabled=true to use LISA layer sampling."
                )
            return self
        if self.task not in _LISA_SUPPORTED_TASKS:
            raise ValueError(
                f"training.lisa_enabled (LISA layerwise sampling) requires "
                f"task in "
                f"{', '.join(repr(t) for t in _LISA_SUPPORTED_TASKS)}; "
                f"got task={self.task!r}"
            )
        if self.backend != "transformers":
            raise ValueError(
                f"training.lisa_enabled requires backend='transformers'; "
                f"got backend={self.backend!r}"
            )
        if self.modality != "text":
            raise ValueError(
                f"training.lisa_enabled requires modality='text' (the LISA "
                f"callback is wired in the text SFT and pretrain trainers); "
                f"got modality={self.modality!r}"
            )
        if tcfg.quantization != "none":
            raise ValueError(
                f"training.lisa_enabled (LISA full fine-tuning) requires "
                f"quantization='none' (got {tcfg.quantization!r}); quantized "
                f"weights cannot be trained directly."
            )
        freeze_conflicts = []
        if tcfg.freeze_layers is not None:
            freeze_conflicts.append("freeze_layers")
        if tcfg.freeze_ratio is not None:
            freeze_conflicts.append("freeze_ratio")
        if tcfg.train_router_only:
            freeze_conflicts.append("train_router_only")
        if tcfg.expand_layers is not None:
            freeze_conflicts.append("expand_layers")
        if tcfg.freeze_trainable_layers is not None:
            freeze_conflicts.append("freeze_trainable_layers")
        if tcfg.unfrozen_parameters:
            freeze_conflicts.append("unfrozen_parameters")
        if freeze_conflicts:
            raise ValueError(
                f"training.lisa_enabled is mutually exclusive with "
                f"{', '.join(freeze_conflicts)} (each independently selects "
                f"which parameters train)"
            )
        lcfg = tcfg.lora
        lora_conflicts = []
        if lcfg.use_dora:
            lora_conflicts.append("lora.use_dora")
        if lcfg.use_vera:
            lora_conflicts.append("lora.use_vera")
        if lcfg.use_olora:
            lora_conflicts.append("lora.use_olora")
        if lcfg.use_rslora:
            lora_conflicts.append("lora.use_rslora")
        if lcfg.target_parameters:
            lora_conflicts.append("lora.target_parameters")
        if tcfg.moe_lora:
            lora_conflicts.append("moe_lora")
        if tcfg.use_longlora:
            lora_conflicts.append("use_longlora")
        if tcfg.relora_steps is not None:
            lora_conflicts.append("relora_steps")
        if tcfg.loraplus_lr_ratio is not None:
            lora_conflicts.append("loraplus_lr_ratio")
        if tcfg.use_lorafa:
            lora_conflicts.append("use_lorafa")
        if lora_conflicts:
            raise ValueError(
                f"training.lisa_enabled (LISA full fine-tuning, LoRA off) is "
                f"mutually exclusive with LoRA features: "
                f"{', '.join(lora_conflicts)}"
            )
        return self

    @model_validator(mode="after")
    def _validate_lorafa_task_and_backend(self) -> "SoupConfig":
        """#725 — LoRA-FA task and backend gating."""
        if not self.training.use_lorafa:
            return self
        if self.backend != "transformers":
            raise ValueError(
                f"training.use_lorafa requires backend='transformers'; "
                f"got backend={self.backend!r}"
            )
        if self.task not in _LORAFA_SUPPORTED_TASKS:
            raise ValueError(
                f"training.use_lorafa (LoRA-FA optimizer) is currently only supported for tasks "
                f"{', '.join(sorted(_LORAFA_SUPPORTED_TASKS))}; got task={self.task!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_full_finetune(self) -> "SoupConfig":
        """#340 — ``lora.r: 0`` = full fine-tuning (no adapter).

        The third member of the "LoRA off" family, sharing Spectrum's and
        LISA's gate: sft + transformers + text + ``quantization='none'``.
        Native MLX text SFT also qualifies dense Llama models (#1992). Both are
        mutually exclusive with the LoRA feature flags and with the other two
        (each independently decides what trains).

        Scoped to ``task in ('sft', 'embedding')`` (#340, #700). ``classifier`` /
        ``reranker`` / ``cross_encoder`` (``classifier_lora``, v0.71.12 #146) and
        ``asr`` (``asr_lora``, v0.71.32) have gated LoRA behind their own opt-in flag
        for releases, so ``lora.r: 0`` already parses and is already harmless
        there; a blanket gate would break configs that work today. Tasks that
        do pass the rank straight to peft keep their existing behaviour
        (peft's "`r` should be a positive integer value") rather than gaining
        a new refusal this issue never measured.

        #1813 measured ``task: pretrain``: its trainer has no ``r == 0`` branch,
        so the rank reaches ``get_peft_model`` (transformers) or unsloth's
        ``get_peft_model`` and setup fails. It is refused here. LISA is exempt:
        its pretrain path attaches no adapter and never reads the rank, so
        ``lisa_enabled`` with ``lora.r: 0`` trains today. Streaming and MLX
        refuse pretrain in their own validators, so their message wins.
        """
        tcfg = self.training
        if tcfg.lora.r != 0:
            return self
        if (
            self.task == "pretrain"
            and not tcfg.lisa_enabled
            and not tcfg.stream_layers
            and self.backend != "mlx"
        ):
            raise ValueError(
                "training.lora.r=0 (full fine-tuning) is not supported with "
                "task='pretrain': its trainer always attaches a LoRA adapter, so "
                "a rank of 0 fails inside peft (or unsloth) when training starts. "
                "Use lora.r >= 1, lisa_enabled: true (LISA trains whole layers "
                "without an adapter), or task: sft with lora.r: 0 for full "
                "fine-tuning."
            )
        if self.task not in ("sft", "embedding"):
            return self
        if tcfg.stream_layers:
            # Streaming has its own, more specific refusal (the decoder lives
            # on the meta device, so there is nothing to full fine-tune).
            # Let it speak rather than reporting a quantization mismatch.
            return self
        mlx_full = self.backend == "mlx" and self.task == "sft"
        if self.backend != "transformers" and not mlx_full:
            raise ValueError(
                f"training.lora.r=0 (full fine-tuning) requires "
                f"backend='transformers'; got backend={self.backend!r}. The "
                f"full-FT branch is wired in the transformers SFT and embedding trainers."
            )
        if self.modality != "text":
            raise ValueError(
                f"training.lora.r=0 (full fine-tuning) requires "
                f"modality='text'; got modality={self.modality!r}. The "
                f"vision / audio setups always attach an adapter."
            )
        if tcfg.quantization != "none":
            raise ValueError(
                f"training.lora.r=0 (full fine-tuning) requires "
                f"quantization='none' (got {tcfg.quantization!r}); quantized "
                f"weights cannot be trained directly. For a quantized run use "
                f"LoRA (QLoRA) with lora.r >= 1."
            )
        mode_conflicts = []
        if tcfg.unfrozen_parameters:
            mode_conflicts.append("unfrozen_parameters")
        if tcfg.lisa_enabled:
            mode_conflicts.append("lisa_enabled")
        if tcfg.train_router_only:
            mode_conflicts.append("train_router_only")
        if mode_conflicts:
            raise ValueError(
                f"training.lora.r=0 (full fine-tuning) is mutually exclusive "
                f"with {', '.join(mode_conflicts)} (each independently selects "
                f"which parameters train)"
            )
        lcfg = tcfg.lora
        lora_conflicts = []
        if mlx_full:
            defaults = LoraConfig()
            for field in ("alpha", "dropout", "target_modules"):
                if getattr(lcfg, field) != getattr(defaults, field):
                    lora_conflicts.append(f"lora.{field}")
            for field in ("add_new_tokens", "new_special_tokens"):
                if getattr(self.data, field):
                    raise ValueError(
                        f"MLX full fine-tuning does not support data.{field}; "
                        "vocabulary expansion currently requires LoRA."
                    )
        if lcfg.use_dora:
            lora_conflicts.append("lora.use_dora")
        if lcfg.use_vera:
            lora_conflicts.append("lora.use_vera")
        if lcfg.use_olora:
            lora_conflicts.append("lora.use_olora")
        if lcfg.use_rslora:
            lora_conflicts.append("lora.use_rslora")
        if lcfg.rank_pattern is not None:
            lora_conflicts.append("lora.rank_pattern")
        if lcfg.alpha_pattern is not None:
            lora_conflicts.append("lora.alpha_pattern")
        if lcfg.target_parameters:
            lora_conflicts.append("lora.target_parameters")
        if getattr(lcfg, "init_strategy", "random") != "random":
            lora_conflicts.append("lora.init_strategy")
        if tcfg.moe_lora:
            lora_conflicts.append("moe_lora")
        if tcfg.use_longlora:
            lora_conflicts.append("use_longlora")
        if tcfg.relora_steps is not None:
            lora_conflicts.append("relora_steps")
        if tcfg.loraplus_lr_ratio is not None:
            lora_conflicts.append("loraplus_lr_ratio")
        if tcfg.use_lorafa:
            lora_conflicts.append("use_lorafa")
        if lora_conflicts:
            raise ValueError(
                f"training.lora.r=0 means full fine-tuning (no adapter), so it "
                f"is mutually exclusive with LoRA features: "
                f"{', '.join(lora_conflicts)}. Set lora.r >= 1 to use them."
            )
        return self

    @model_validator(mode="after")
    def _validate_embedding_contrastive_batch_size(self) -> "SoupConfig":
        """#1234 - contrastive in-batch negatives need batch_size >= 2."""
        if self.task == "embedding" and not self.training.stream_layers:
            tcfg = self.training
            loss = getattr(tcfg, "embedding_loss", "contrastive")
            bs = getattr(tcfg, "batch_size", "auto")
            if loss == "contrastive" and bs == 1:
                raise ValueError(
                    "contrastive in-batch negatives need batch_size >= 2; "
                    "use triplet (with negatives) or cosine for batch 1"
                )
        return self

    @model_validator(mode="after")
    def _validate_lora_target_parameters_scope(self) -> "SoupConfig":
        """#573 — raw-parameter LoRA is live in resident SFT/pretrain only."""
        targets = self.training.lora.target_parameters
        if not targets:
            return self
        if self.task not in ("sft", "pretrain"):
            raise ValueError(
                "training.lora.target_parameters requires task='sft' or "
                f"task='pretrain'; got task={self.task!r}"
            )
        if self.backend != "transformers":
            raise ValueError(
                "training.lora.target_parameters requires backend='transformers'; "
                f"got backend={self.backend!r}"
            )
        if self.modality != "text":
            raise ValueError(
                "training.lora.target_parameters requires modality='text'; "
                f"got modality={self.modality!r}"
            )
        if self.training.stream_layers:
            raise ValueError(
                "training.lora.target_parameters is not yet supported with "
                "training.stream_layers=true; use resident SFT/pretrain"
            )
        return self

    @model_validator(mode="after")
    def _validate_kto_batch_compat(self) -> "SoupConfig":
        """#1420 — a per-device KTO batch of 1 is invalid, streaming or not.

        TRL's ``KTOTrainer`` refuses ``per_device_train_batch_size=1``
        ("Actual (not effective) batch size must be > 1") because the KL
        term degenerates. Soup used to catch this at parse time only for
        ``stream_layers`` runs (see the note kept in
        ``_validate_stream_layers_compat``), so a resident KTO config loaded,
        loaded its model, and only then died inside TRL — after minutes of
        I/O on a real base. The same refusal now applies to every
        ``task='kto'`` config, resident or streamed, before anything loads.
        """
        if (self.backend == "mlx"
                and resolve_mlx_task(self.task, self.training.preference_loss) not in MLX_TASKS):
            return self  # _validate_mlx_task_support gives the more basic answer
        # MLX KTO (#2000) builds TRL's KL rows and keeps the same floor.
        tcfg = self.training
        if (
            self.task == "kto"
            and isinstance(tcfg.batch_size, int)
            and tcfg.batch_size < 2
        ):
            raise ValueError(
                "task='kto' requires training.batch_size >= 2: TRL's KL term is "
                "degenerate at a per-device batch of 1. Set batch_size to 2 or "
                "more and raise gradient_accumulation_steps to keep the "
                "effective batch size."
            )
        return self

    @model_validator(mode="after")
    def _validate_stream_layers_compat(self) -> "SoupConfig":
        """v0.72.0 BETA — layer-streaming compatibility gates.

        Scope is deliberately narrow for the first cut: RAM tier, bf16, sft,
        Llama/Qwen, batch 1, no gradient accumulation. Every refusal names the
        release that lifts it, so a rejected config tells the user what to wait
        for rather than just saying no.
        """
        tcfg = self.training
        if not tcfg.stream_layers:
            if tcfg.stream_experts is not None:
                raise ValueError("training.stream_experts requires training.stream_layers=true")
            # Footgun: a non-default stream_* while streaming is off almost
            # certainly means the user forgot stream_layers=true. Only the
            # fields the config sets are named, not all twelve.
            set_fields = [
                name
                for name, is_set in (
                    ("stream_source", tcfg.stream_source != "auto"),
                    ("stream_ngram_source", tcfg.stream_ngram_source != "auto"),
                    ("stream_buffers", tcfg.stream_buffers != 2),
                    ("stream_read_ahead", tcfg.stream_read_ahead != DEFAULT_STREAM_READ_AHEAD),
                    ("stream_vram_override", tcfg.stream_vram_override is not None),
                    ("stream_vram_probe", bool(tcfg.stream_vram_probe)),
                    ("stream_nf4_scale_cache", bool(tcfg.stream_nf4_scale_cache)),
                    ("stream_recompute", tcfg.stream_recompute != "on"),
                    ("stream_resident_layers", tcfg.stream_resident_layers != 0),
                    ("stream_ram_cache_mb", tcfg.stream_ram_cache_mb != 0),
                    ("stream_cache_profile", tcfg.stream_cache_profile is not None),
                    ("stream_cache_profile_mode", tcfg.stream_cache_profile_mode != "reuse"),
                    ("stream_partial_ram", tcfg.stream_partial_ram is not None),
                    ("stream_expert_layout", tcfg.stream_expert_layout != "fused"),
                    ("stream_expert_gemm", tcfg.stream_expert_gemm != "native"),
                    ("stream_disk_kind", tcfg.stream_disk_kind is not None),
                    ("stream_pin", tcfg.stream_pin is not None),
                    ("stream_loss_chunk", tcfg.stream_loss_chunk is not None),
                )
                if is_set
            ]
            if set_fields:
                named = " / ".join(f"training.{name}" for name in set_fields)
                raise ValueError(
                    f"{named} set but stream_layers is false; set "
                    "stream_layers=true to stream the base layer-by-layer."
                )
            return self
        if tcfg.stream_nf4_scale_cache and (
            tcfg.quantization != "4bit" or not tcfg.double_quant_on
        ):
            # The cache holds the EXPANDED nested scales. Without 4-bit there is
            # no NF4 weight, and without double quantisation the stored scales
            # are already fp32, so the setting would reach nothing.
            raise ValueError(
                "training.stream_nf4_scale_cache needs quantization='4bit' with "
                "double quantization (training.bnb_4bit_use_double_quant unset or "
                f"true); got quantization={tcfg.quantization!r}, "
                f"bnb_4bit_use_double_quant={tcfg.bnb_4bit_use_double_quant!r}. "
                "Without them there are no nested NF4 scales to cache."
            )
        if tcfg.stream_expert_layout == "per_expert" and tcfg.moe_lora:
            # Each routed expert is fetched, used and dropped one at a time; an
            # adapter on it would have nowhere to live between the visits.
            raise ValueError(
                "training.stream_expert_layout='per_expert' streams the routed "
                "experts one at a time and cannot train adapters on them; unset "
                "training.moe_lora (adapt attention or the shared expert instead) "
                "or use stream_expert_layout='fused'."
            )
        # #971 — `stream_source: 'ram'` INSISTS on the RAM tier: 'ram' insists,
        # 'disk' forces, 'auto' falls back (trainer/stream_setup.py). The
        # read-ahead reader belongs to the NVMe disk tier, so a non-default
        # depth beside 'ram' is a setting that validates, is documented, and
        # reaches nothing — the class of defect #748 exists to catch, and the
        # one this very field was caught by. The DEFAULT is accepted, because a
        # default is not a decision: refusing it would make `stream_source: ram`
        # unusable with every config that never mentions the depth.
        if (
            tcfg.stream_source == "ram"
            and tcfg.stream_read_ahead != DEFAULT_STREAM_READ_AHEAD
        ):
            raise ValueError(
                f"training.stream_read_ahead={tcfg.stream_read_ahead} has no "
                "effect with training.stream_source='ram': the read-ahead reader "
                "belongs to the NVMe disk tier, and 'ram' never falls back to "
                "it. Set stream_source='auto' or 'disk', or drop "
                "stream_read_ahead."
            )
        if tcfg.stream_partial_ram is not None:
            if (
                tcfg.stream_source != "disk"
                or self.task != "sft"
                or self.backend != "transformers"
                or tcfg.quantization != "none"
            ):
                raise ValueError(
                    "training.stream_partial_ram requires unquantized transformers SFT, "
                    "stream_layers=true and stream_source='disk'; other modes are not "
                    "supported yet"
                )
            for other, is_set in (
                ("stream_ram_cache_mb", tcfg.stream_ram_cache_mb != 0),
                ("stream_resident_layers", tcfg.stream_resident_layers != 0),
            ):
                if is_set:
                    raise ValueError(
                        f"training.stream_partial_ram cannot be combined with "
                        f"training.{other}: each decides which layers sit in host RAM "
                        f"or VRAM and their combined budget is not measured. Set one "
                        f"of them."
                    )
            if tcfg.l2l:
                if type(tcfg.batch_size) is not int:
                    raise ValueError(
                        "training.stream_partial_ram with training.l2l requires a fixed "
                        "positive integer training.batch_size"
                    )
                if tcfg.l2l_spill_dir is not None:
                    raise ValueError(
                        "training.l2l_spill_dir cannot be set with training.stream_partial_ram: "
                        "the shared budget uses RAM-only activations"
                    )
        if tcfg.stream_source == "ram" and tcfg.stream_ram_cache_mb != 0:
            raise ValueError(
                f"training.stream_ram_cache_mb={tcfg.stream_ram_cache_mb} has no effect "
                "with training.stream_source='ram': the RAM tier already holds the "
                "complete store. Set stream_source='auto' or 'disk', or drop "
                "stream_ram_cache_mb."
            )
        # DPO/IPO use a frozen reference adapter on the streamed base.
        # KTO/BCO use the same base with adapters disabled for the reference pass.
        if self.task in _STREAM_ROLLOUT_TASKS:
            raise ValueError(
                f"training.stream_layers cannot be used with task={self.task!r}: "
                f"it needs generation rollouts, which re-read every layer once "
                f"per generated token. That destroys the amortisation streaming "
                f"depends on (one weight read per step, not per token), so this "
                f"is a permanent exclusion rather than an unimplemented one."
            )
        if self.task == "preference" and tcfg.preference_loss_weights is not None:
            raise ValueError(
                "training.stream_layers cannot be combined with "
                "training.preference_loss_weights: weighted preference losses do not "
                "stream yet. Use a single training.preference_loss of dpo, orpo, "
                "simpo, bco or ipo, or set stream_layers=false."
            )
        stream_task = resolve_preference_loss(self) or self.task
        if self.task == "preference" and tcfg.preference_loss is None:
            losses = sorted(SUPPORTED_PREFERENCE_LOSSES.intersection(_STREAM_SUPPORTED_TASKS))
            raise ValueError(
                "training.stream_layers with task='preference' requires a single "
                f"training.preference_loss. Choose one of {', '.join(losses)}."
            )
        if stream_task not in _STREAM_SUPPORTED_TASKS:
            raise ValueError(
                f"training.stream_layers supports task in "
                f"{sorted(_STREAM_SUPPORTED_TASKS)}; got task={self.task!r}."
            )
        if tcfg.stream_vram_probe and stream_task != "sft":
            # v0.73.1 #349 — the probe runs a plain causal-LM forward+backward,
            # which IS the SFT step. A preference loss concatenates chosen and
            # rejected and reduces logits to per-token log-probs, so the probe is
            # measuring a different computation and its agreement with the real
            # step is not established. ONE shape was measured (SmolLM2-135M,
            # batch 2 x seq 2048: probe 6.02 GB against a real DPO step's
            # 5.30 GB, i.e. +13.5%, the same safe direction it shows for SFT) —
            # one point is not a validation, and the failure mode if the sign
            # ever flips is a gate that waves through over-budget runs, which is
            # worse than no probe. Restricted until it is measured across shapes.
            raise ValueError(
                f"training.stream_vram_probe supports task='sft' only; got "
                f"task={stream_task!r}. The probe measures a causal-LM step, which "
                f"is the SFT step but not a preference loss — its agreement with "
                f"DPO/ORPO/SimPO/KTO is measured at one shape only, so it is not "
                f"offered for them yet. Use the predicted budget, or "
                f"training.stream_vram_override if you have measured this "
                f"configuration yourself."
            )
        if tcfg.stream_loss_chunk is not None and stream_task != "sft":
            # #1693 — the chunked step rebuilds `ForCausalLMLoss`, the sft loss.
            raise ValueError(
                f"training.stream_loss_chunk supports task='sft' only; got "
                f"task={stream_task!r}. It computes the causal-LM cross-entropy "
                f"chunk by chunk; a preference loss reduces the logits to "
                f"per-token log-probs of chosen and rejected instead, and that "
                f"reduction is not chunked. Remove training.stream_loss_chunk."
            )
        if tcfg.stream_recompute != "on" and stream_task != "sft":
            # Only the SFT step is measured. A loss with two grad-enabled
            # forwards before one backward would unpack a layer's saved pool
            # tensors after its slot was refilled, which the owner check
            # refuses mid-step rather than training on stale weights.
            raise ValueError(
                f"training.stream_recompute={tcfg.stream_recompute!r} supports "
                f"task='sft' only; got task={stream_task!r}. Keeping activations "
                f"instead of the checkpoint recompute is measured on the SFT step "
                f"only; a loss that runs more than one grad-enabled forward per "
                f"backward is not supported yet. Remove training.stream_recompute "
                f"or set it to 'on'."
            )
        if tcfg.stream_resident_layers != 0:
            if stream_task != "sft":
                raise ValueError(
                    f"training.stream_resident_layers supports task='sft' only; got "
                    f"task={stream_task!r}. The layers it keeps are chosen from a "
                    f"measured causal-LM step, which is the SFT step; a preference "
                    f"loss runs a different computation. Remove "
                    f"training.stream_resident_layers."
                )
            if tcfg.activation_offloading is not None:
                raise ValueError(
                    f"training.stream_resident_layers cannot be combined with "
                    f"training.activation_offloading={tcfg.activation_offloading!r}: "
                    f"both claim the spare VRAM. Unset one of them."
                )
            if tcfg.stream_recompute != "on" and not (
                tcfg.stream_cache_profile is not None and tcfg.stream_recompute == "auto"
            ):
                # With a cache profile the retained suffix is probed after the
                # resident layers and the RAM hotset are installed, against the
                # shared cap, so that combination is measured.
                raise ValueError(
                    f"training.stream_resident_layers cannot be combined with "
                    f"training.stream_recompute={tcfg.stream_recompute!r}: both "
                    f"decide what stays in spare VRAM and their combined budget is "
                    f"not measured. Set stream_recompute to 'on' or remove "
                    f"training.stream_resident_layers."
                )
            if tcfg.optimizer not in _STREAM_RESIDENCY_OPTIMIZERS:
                raise ValueError(
                    f"training.stream_resident_layers requires an AdamW optimizer "
                    f"({', '.join(sorted(_STREAM_RESIDENCY_OPTIMIZERS))}) whose future "
                    f"moment allocation can be budgeted; got optimizer="
                    f"{tcfg.optimizer!r}."
                )
        if tcfg.stream_cache_profile is None:
            if tcfg.stream_cache_profile_mode != "reuse":
                raise ValueError(
                    f"training.stream_cache_profile_mode={tcfg.stream_cache_profile_mode!r} "
                    "requires training.stream_cache_profile"
                )
        else:
            if (
                stream_task != "sft" or self.backend != "transformers"
                or self.modality != "text" or tcfg.stream_source != "disk"
                or tcfg.batch_size == "auto" or tcfg.activation_offloading is not None
                or tcfg.stream_vram_probe
                or tcfg.stream_partial_ram is not None
                or tcfg.stream_expert_layout != "fused"
            ):
                raise ValueError(
                    "training.stream_cache_profile requires text Transformers SFT with "
                    "stream_source='disk', an explicit batch_size, and no partial "
                    "RAM, per-expert layout, activation offloading or stream_vram_probe"
                )
            if tcfg.stream_recompute == "off":
                raise ValueError(
                    "training.stream_cache_profile cannot be combined with "
                    "training.stream_recompute='off': the profile measures the recompute "
                    "('on') and the measured retention of 'auto' only. Set stream_recompute "
                    "to 'on' or 'auto'."
                )
            if tcfg.stream_recompute == "auto" and (
                tcfg.fast_lora or tcfg.optimizer not in _STREAM_RESIDENCY_OPTIMIZERS
            ):
                raise ValueError(
                    "training.stream_cache_profile with stream_recompute='auto' requires an "
                    "AdamW optimizer and fast_lora=false"
                )
        if tcfg.stream_recompute != "on" and tcfg.activation_offloading is not None:
            # A retained layer saves its activations through its own
            # saved_tensors_hooks, the innermost ones, so the offloading hooks
            # never see them: they would stay on the card, silently.
            raise ValueError(
                f"training.stream_recompute={tcfg.stream_recompute!r} cannot be "
                f"combined with training.activation_offloading="
                f"{tcfg.activation_offloading!r}: a streamed layer that keeps its "
                f"activations saves them through its own hooks, so they would stay "
                f"in VRAM and never be offloaded. Set stream_recompute to 'on' or "
                f"unset activation_offloading."
            )
        if tcfg.stream_loss_chunk is not None and self.data.format == "raft":
            raise ValueError(
                "training.stream_loss_chunk cannot be combined with data.format="
                "'raft': the RAFT loss weights every token and is computed from "
                "the full logits, which a chunked step does not return. Remove "
                "training.stream_loss_chunk."
            )
        if tcfg.stream_loss_chunk is not None and tcfg.use_cut_ce:
            # #1693 — two mechanisms over the same loss; the message names both
            # fields.
            raise ValueError(
                "training.stream_loss_chunk and training.use_cut_ce cannot be "
                "combined: each replaces how the loss over the logits is "
                "computed. Keep stream_loss_chunk and set use_cut_ce=false."
            )
        if self.backend != "transformers":
            raise ValueError(
                f"training.stream_layers requires backend='transformers'; got "
                f"backend={self.backend!r}. Streaming replaces the model load "
                f"path, which unsloth and mlx own themselves."
            )
        if self.modality != "text":
            raise ValueError(
                f"training.stream_layers requires modality='text'; got "
                f"modality={self.modality!r}."
            )
        if tcfg.quantization not in ("none", "4bit"):
            raise ValueError(
                f"training.stream_layers supports quantization='none' or "
                f"'4bit' (NF4); got {tcfg.quantization!r}. Other quantisations "
                f"store weights in formats that cannot be streamed into a "
                f"pooled buffer."
            )
        # v0.72.3: the disk overflow tier is live. It is still NVMe-only —
        # `choose_tier` refuses spinning disks, where each step costs two seeks
        # per layer (plan P11) and the run thrashes rather than merely running
        # slower. `soup doctor` reports the detected media type.
        # v0.72.3: any concrete batch size is supported — bigger batches are
        # where streaming PAYS OFF, since one weight read is amortised over more
        # tokens. "auto" is still refused: it resolves by OOM-probing a resident
        # model, and under streaming that model never loads, so the probe would
        # measure something that does not exist.
        if tcfg.batch_size == "auto":
            raise ValueError(
                "training.stream_layers cannot use batch_size='auto': the probe "
                "sizes a RESIDENT model, which a streaming run never loads. Set "
                "a concrete batch_size — the pre-flight predicts peak VRAM for "
                "it and refuses the run if it will not fit."
            )
        # v0.72.3: accumulation is supported. Measured on this box, it is
        # per-TOKEN I/O-neutral — layer reads per 1k tokens held constant across
        # accum 1/2/4 — because N micro-batches read the base N times but also
        # process N times the tokens. Its cost is opportunity cost: reaching the
        # same effective batch by raising batch_size was 2.52x faster. The
        # pre-flight says so rather than the schema refusing it, because
        # accumulation is the ONLY way to raise effective batch once the VRAM
        # budget is exhausted (peak moved 0.842 -> 0.846 GB across accum 1->4).
        # v0.72.4 — KTO's KL term is degenerate at a per-device batch of 1, so
        # TRL refuses it outright ("Actual (not effective) batch size must be
        # > 1"). Refused at parse time for EVERY task='kto'
        # config — streaming or resident — by ``_validate_kto_batch_compat``
        # (#1420); a streaming run therefore still fails before sharding the
        # checkpoint, not minutes into it.
        if tcfg.lora.r < 1:
            raise ValueError(
                "training.stream_layers requires LoRA (training.lora.r >= 1) — "
                "the streamed base is frozen and its decoder weights live on "
                "the meta device, so full fine-tuning (lora.r=0) is not merely "
                "unwise here, it is impossible: there would be nothing "
                "trainable and the run would be a no-op."
            )
        # LoRA variants that READ the real base weight during
        # get_peft_model() cannot work against a meta skeleton: DoRA computes a
        # weight norm, PiSSA/OLoRA take an SVD of it, VeRA shares projections
        # sized from it. Refuse by name rather than let torch raise an opaque
        # "Fan in and fan out can not be computed" from the meta tensor.
        if tcfg.lora.use_dora:
            raise ValueError(
                "training.stream_layers is incompatible with lora.use_dora: "
                "DoRA initialises from the base weight's norm, but the "
                "streamed base is on the meta device at adapter-build time. "
                "Use plain LoRA (lora.use_rslora is fine)."
            )
        if tcfg.lora.use_vera:
            raise ValueError(
                "training.stream_layers is incompatible with lora.use_vera: "
                "VeRA's shared projections are built from the materialised "
                "base weights, which streaming keeps on the meta device."
            )
        # A LoRA target on the streamed embedding or head (#1012) is not refused:
        # build_streamed_model() builds and saves it on tied and untied
        # checkpoints (#1048). It refuses only a PEFT modules_to_save on a
        # streamed boundary, before get_peft_model() (#2548).
        if tcfg.moe_expert_quant is not None:
            raise ValueError(
                "training.stream_layers is incompatible with "
                f"training.moe_expert_quant={tcfg.moe_expert_quant!r}: expert "
                "quantization is applied only by the resident model-construction "
                "path and would otherwise be silently ignored. Leave "
                "moe_expert_quant unset when streaming."
            )
        if getattr(tcfg.lora, "init_strategy", "random") != "random":
            raise ValueError(
                f"training.stream_layers requires lora.init_strategy='random' "
                f"(got {tcfg.lora.init_strategy!r}): PiSSA/OLoRA/LoftQ "
                f"initialise the adapter from an SVD of the base weight, which "
                f"is on the meta device under streaming."
            )
        if tcfg.use_cut_ce:
            # Cut Cross-Entropy under streaming runs through the same hook as
            # stream_loss_chunk (utils/stream_loss_chunk.py), not the resident patch.
            if stream_task != "sft":
                raise ValueError(
                    f"training.use_cut_ce with training.stream_layers supports task='sft' "
                    f"only; got task={stream_task!r}. A preference loss reduces the logits "
                    f"to per-token log-probs instead of a cross-entropy, which the kernel "
                    f"does not compute. Set use_cut_ce=false or use task='sft'."
                )
            if self.data.format == "raft":
                raise ValueError(
                    "training.use_cut_ce with training.stream_layers cannot be combined with "
                    "data.format='raft': the RAFT loss weights every token and is computed "
                    "from the full logits, which the kernel does not return. Set "
                    "use_cut_ce=false."
                )
            if tcfg.l2l:
                raise ValueError(
                    "training.use_cut_ce with training.stream_layers cannot be combined with "
                    "training.l2l: the L2L window computes its own head and loss, and the "
                    "kernel is not wired into it. Set use_cut_ce=false (training."
                    "stream_loss_chunk bounds the logits under l2l)."
                )
        conflicts = []
        if tcfg.unfrozen_parameters:
            conflicts.append("unfrozen_parameters")
        if tcfg.lisa_enabled:
            conflicts.append("lisa_enabled")
        if tcfg.packing:
            conflicts.append("packing")
        if tcfg.multipack:
            conflicts.append("multipack")
        if tcfg.use_fsdp2_compile:
            conflicts.append("use_fsdp2_compile")
        if tcfg.train_router_only:
            conflicts.append("train_router_only")
        if tcfg.expand_layers is not None:
            conflicts.append("expand_layers")
        if tcfg.quantization_aware:
            conflicts.append("quantization_aware")
        if tcfg.fp8_attention:
            conflicts.append("fp8_attention")
        if tcfg.nvfp4:
            conflicts.append("nvfp4")
        # `use_liger` is no longer refused here: streamed Liger installs instance-local
        # forwards on the streamed layers (utils/liger_streaming.py), gated by
        # `_validate_streaming_liger`. The rest of this note still holds for flash-attn.
        # #1692 — `use_liger` / `use_flash_attn` are read only by the RESIDENT
        # setup (`sft.py::_setup_transformers`): Liger patches the MLP forward
        # there, and flash-attn is handed to `from_pretrained` as
        # `attn_implementation`. A streamed run goes to
        # `_setup_streaming_transformers` (the streamed branch of
        # `SFTTrainerWrapper.setup`), and its model is built by
        # `AutoModelForCausalLM.from_config(...)` in `_skeleton_from_config`, called by
        # `build_meta_skeleton` (`utils/layer_stream_runtime.py`), with NO attention
        # argument and no Liger patch, so neither switch reaches the backend.
        # `_liger_applied` is never set there either, so `use_liger_kernel` misses
        # `TrainingArguments` as well. These are the switches a user reaches for when
        # a streamed run will not fit, so silently dropping them is the worst outcome:
        # refuse until each is wired and shown to engage on a streamed model.
        # CCE is refused separately above (#1206).
        if tcfg.use_flash_attn:
            conflicts.append("use_flash_attn")
        if conflicts:
            message = (
                f"training.stream_layers is mutually exclusive with "
                f"{', '.join(conflicts)}: streaming owns the model-construction "
                f"path (meta skeleton + per-layer weight substitution) and "
                f"cannot share it with a feature that rewrites or re-freezes "
                f"the same layers."
            )
            # Only when a kernel switch is actually named: without one, the message has
            # to stay byte-identical to what the other nine conflicts have always said.
            # An earlier cut appended the clause unconditionally, which left all nine
            # ending in "layers. " with a trailing space, and a control written against
            # `str(exc.value)` could not see it -- pydantic's multi-line rendering never
            # ends the way these messages do. Build first, append second, and pin
            # `errors()[0]["msg"]`.
            dropped = [name for name in ("use_liger", "use_flash_attn") if name in conflicts]
            if dropped:
                message += (
                    f" {' and '.join(dropped)} "
                    f"{'is' if len(dropped) == 1 else 'are'} never reached at all: "
                    f"the streamed model is built by from_config with no attention "
                    f"argument and no Liger patch, so the resident setup is the only "
                    f"thing that reads "
                    f"{'it' if len(dropped) == 1 else 'them'}."
                )
            raise ValueError(message)
        return self

    @staticmethod
    def _refuse_dpo_l2l_unsupported(tcfg: Any) -> None:
        """training.l2l with task='dpo' reproduces TRL's sigmoid DPO against a frozen ``ref``
        adapter at a fixed beta. Refuse what changes that between steps or draws random numbers
        in the reference forward, which the layer-major walk cannot replay. A regenerated
        reference (dpo_ref_regen_epochs) would overwrite the ``ref`` adapter mid-run, so it is
        refused here too.
        lora.dropout is not refused: TRL's DPOTrainer zeroes every nn.Dropout when it is built
        (``disable_dropout=True``), so no LoRA dropout mask is drawn in either forward."""
        if tcfg.dpo_beta_schedule is not None or tcfg.dpo_beta_end is not None:
            raise ValueError(
                "training.l2l with task='dpo' keeps beta fixed: remove "
                "training.dpo_beta_schedule and training.dpo_beta_end."
            )
        if tcfg.dpo_ref_regen_epochs is not None:
            raise ValueError(
                "training.l2l with task='dpo' keeps the reference fixed: remove "
                "training.dpo_ref_regen_epochs, which would overwrite the 'ref' adapter "
                "between steps."
            )
        if tcfg.neftune_alpha is not None:
            raise ValueError(
                "training.l2l with task='dpo' does not support training.neftune_alpha: the "
                "reference forward draws NEFTune noise between the policy forwards, an "
                "order the layer-major walk does not reproduce."
            )
        if tcfg.stream_expert_layout == "per_expert":
            raise ValueError(
                "training.l2l with task='dpo' does not support "
                "training.stream_expert_layout='per_expert': the routed-expert window is "
                "checked for task='sft' only. Set stream_expert_layout to 'fused' or "
                "training.l2l to false."
            )

    @model_validator(mode="after")
    def _validate_streaming_liger(self) -> "SoupConfig":
        """``training.liger_components`` and streamed ``use_liger``: each refusal names
        the field. Resident ``use_liger`` is untouched."""
        tcfg = self.training
        if tcfg.liger_components is not None:
            if not (tcfg.use_liger and tcfg.stream_layers):
                raise ValueError(
                    "training.liger_components requires training.use_liger=true and "
                    "training.stream_layers=true"
                )
            if len(set(tcfg.liger_components)) != len(tcfg.liger_components):
                raise ValueError("training.liger_components must not contain duplicate entries")
        if not (tcfg.use_liger and tcfg.stream_layers):
            return self
        # task / backend / modality are refused earlier by main's guards
        # (use_liger's task gate #806, stream_layers' backend and modality gates, #1206).
        if tcfg.l2l:
            raise ValueError(
                "training.l2l cannot be combined with training.use_liger: streamed Liger "
                "is not wired into the L2L window step. Set use_liger=false or l2l=false."
            )
        if tcfg.use_cut_ce:
            raise ValueError(
                "training.use_cut_ce cannot be combined with training.use_liger under "
                "training.stream_layers: streamed Liger has not been checked with the streamed "
                "Cut Cross-Entropy loss. Set one of the two to false."
            )
        if tcfg.stream_recompute != "on":
            raise ValueError(
                f"training.stream_recompute={tcfg.stream_recompute!r} cannot be combined "
                "with training.use_liger: streamed Liger saves the RMSNorm weight for "
                "autograd and relies on the decoder's checkpoint recompute to restore it. "
                "Set stream_recompute='on' or use_liger=false."
            )
        if not isinstance(tcfg.gradient_checkpointing, bool):
            raise ValueError(
                "training.use_liger with training.stream_layers supports boolean "
                "training.gradient_checkpointing only"
            )
        return self

    @model_validator(mode="after")
    def _validate_l2l_compat(self) -> "SoupConfig":
        """``training.l2l`` and its options: each refusal names the field and the gate.

        ``l2l`` reuses the streamed layer loads, so it needs ``stream_layers`` and a task
        whose L2L window loss ships. The options only change how L2L runs, so each is
        refused while ``l2l`` is off. The codec gate itself (``fp8_e4m3``) is closed at
        launch by ``utils/l2l_recipe.AVAILABLE_CODECS``, not here.
        """
        tcfg = self.training
        if tcfg.stream_expert_gemm_strict is not None and tcfg.stream_expert_gemm != "lt_fused":
            raise ValueError(
                "training.stream_expert_gemm_strict requires training.stream_expert_gemm='lt_fused'"
            )
        if tcfg.stream_experts is not None:
            if tcfg.stream_expert_gemm == "lt_fused":
                raise ValueError(
                    "training.stream_expert_gemm='lt_fused' requires "
                    "training.stream_experts to be unset"
                )
            if not tcfg.l2l:
                raise ValueError("training.stream_experts requires training.l2l=true")
            if tcfg.stream_expert_layout != "per_expert":
                raise ValueError(
                    "training.stream_experts requires training.stream_expert_layout='per_expert'"
                )
            if self.task != "sft":
                raise ValueError("training.stream_experts requires task='sft'")
            if tcfg.stream_experts.backend == "fused_nf4" and tcfg.quantization != "4bit":
                raise ValueError(
                    "training.stream_experts.backend='fused_nf4' requires "
                    "training.quantization=4bit"
                )
            if tcfg.stream_expert_gemm == "batch_invariant":
                raise ValueError(
                    "training.stream_experts requires training.stream_expert_gemm='native'"
                )
            if tcfg.stream_expert_gemm == "segmented":
                from soup_cli.utils.expert_training import validate_segmented_group_backend

                validate_segmented_group_backend(tcfg.stream_experts.backend)
        if tcfg.stream_expert_gemm != "native" and not (
            tcfg.l2l and tcfg.stream_expert_layout == "per_expert" and tcfg.l2l_route_preserving_mbr
        ):
            raise ValueError(
                f"training.stream_expert_gemm={tcfg.stream_expert_gemm!r} requires "
                "training.l2l=true, "
                "training.stream_expert_layout='per_expert' and "
                "training.l2l_route_preserving_mbr=true"
            )
        mbr_options = {
            "l2l_route_preserving_mbr": tcfg.l2l_route_preserving_mbr,
            "l2l_mbr_group_size": tcfg.l2l_mbr_group_size is not None,
            "l2l_mbr_split_backward": tcfg.l2l_mbr_split_backward,
            "l2l_mbr_ordered_backward": tcfg.l2l_mbr_ordered_backward,
            "l2l_routing_oracle": tcfg.l2l_routing_oracle,
        }
        for name in ("l2l_split_overlap", "l2l_split_defer_read"):
            if getattr(tcfg, name) and (
                not tcfg.l2l
                or tcfg.l2l_split_gpus == 1
                or (self.task, self.backend, self.modality) != ("sft", "transformers", "text")
            ):
                raise ValueError(
                    f"training.{name} requires training.l2l=true and "
                    "training.l2l_split_gpus>1 for text SFT with backend='transformers'."
                )
        options = {
            "l2l_spill_dir": tcfg.l2l_spill_dir is not None,
            "l2l_activation_codec": tcfg.l2l_activation_codec != "none",
            "l2l_auto_k": tcfg.l2l_auto_k,
            "l2l_two_read_experts": tcfg.l2l_two_read_experts,
            "l2l_grouped_expert_routes": tcfg.l2l_grouped_expert_routes,
            **mbr_options,
            "l2l_split_gpus": tcfg.l2l_split_gpus != 1,
        }
        if not tcfg.l2l:
            for name, is_set in options.items():
                if is_set:
                    raise ValueError(
                        f"training.{name} is set but training.l2l is false: it changes how "
                        f"L2L runs and nothing else reads it. Set l2l=true or drop {name}."
                    )
            return self
        if not tcfg.stream_layers:
            raise ValueError(
                "training.l2l requires training.stream_layers=true: L2L reuses the "
                "streamed layer loads, and a resident model has none to reuse."
            )
        for name in (*mbr_options, "l2l_two_read_experts", "l2l_grouped_expert_routes"):
            if options[name] and tcfg.stream_expert_layout != "per_expert":
                raise ValueError(
                    f"training.{name} acts on the routed experts of a per_expert cache and "
                    "a fused layout has none to read: set "
                    f"training.stream_expert_layout='per_expert' or drop {name}."
                )
        if tcfg.l2l_route_preserving_mbr:
            if not (tcfg.l2l_two_read_experts and tcfg.l2l_grouped_expert_routes):
                raise ValueError(
                    "training.l2l_route_preserving_mbr requires both "
                    "l2l_two_read_experts=true and l2l_grouped_expert_routes=true"
                )
            if (
                tcfg.l2l_mbr_group_size is not None
                and tcfg.l2l_mbr_group_size > tcfg.gradient_accumulation_steps
            ):
                raise ValueError(
                    "training.l2l_mbr_group_size cannot exceed training.gradient_accumulation_steps"
                )
            if tcfg.l2l_mbr_ordered_backward and tcfg.l2l_mbr_split_backward:
                raise ValueError(
                    "training.l2l_mbr_ordered_backward and training.l2l_mbr_split_backward "
                    "exclude each other"
                )
        else:
            for name, enabled in mbr_options.items():
                if enabled:
                    raise ValueError(
                        f"training.{name} requires training.l2l_route_preserving_mbr=true"
                    )
        if tcfg.l2l_split_gpus > 1 and self.task != "sft":
            raise ValueError(
                f"training.l2l_split_gpus requires task='sft'; got task={self.task!r}."
            )
        if tcfg.l2l_split_gpus > 1 and tcfg.stream_loss_chunk is not None:
            raise ValueError(
                "training.l2l_split_gpus cannot be combined with training.stream_loss_chunk: "
                "the chunked loss has not been checked on a split window. Remove one of the two."
            )
        if tcfg.l2l_routing_oracle and tcfg.l2l_activation_codec == "fp8_e4m3":
            raise ValueError(
                "training.l2l_routing_oracle requires training.l2l_activation_codec='none'"
            )
        if tcfg.l2l_activation_codec == "fp8_e4m3_block64":
            if not tcfg.l2l_routing_oracle:
                raise ValueError(
                    "training.l2l_activation_codec='fp8_e4m3_block64' requires "
                    "training.l2l_routing_oracle=true"
                )
            for option in ("l2l_mbr_split_backward", "l2l_mbr_ordered_backward"):
                if getattr(tcfg, option):
                    raise ValueError(
                        "training.l2l_activation_codec='fp8_e4m3_block64' does not support "
                        f"training.{option}=true"
                    )
        if self.task not in L2L_SUPPORTED_TASKS:
            raise ValueError(
                f"training.l2l supports task in {list(L2L_SUPPORTED_TASKS)}; "
                f"got task={self.task!r}."
            )
        if self.task == "dpo":
            self._refuse_dpo_l2l_unsupported(tcfg)
        if self.backend != "transformers" or self.modality != "text":
            raise ValueError(
                "training.l2l requires backend='transformers' and modality='text'; "
                f"got backend={self.backend!r}, modality={self.modality!r}."
            )
        if tcfg.l2l_split_gpus > 1 and tcfg.lora.dropout:
            raise ValueError("training.l2l_split_gpus requires training.lora.dropout=0 for SFT.")
        if tcfg.l2l_split_gpus > tcfg.gradient_accumulation_steps:
            # Devices take whole micro-batches, so a window of k uses at most k of them.
            raise ValueError(
                f"training.l2l_split_gpus={tcfg.l2l_split_gpus} needs at least that many "
                "micro-batches per window: an L2L window runs "
                f"training.gradient_accumulation_steps={tcfg.gradient_accumulation_steps}, "
                "one device per micro-batch. Raise gradient_accumulation_steps or lower "
                "l2l_split_gpus."
            )
        own_trainer = [
            name
            for name, is_set in (
                ("data.format='raft'", self.data.format == "raft"),
                ("training.prefix_tree", bool(tcfg.prefix_tree)),
            )
            if is_set
        ]
        if own_trainer:
            raise ValueError(
                f"training.l2l cannot be combined with {' / '.join(own_trainer)}: each "
                "builds its own trainer, so L2L would skip it. "
                "Remove one of the two."
            )
        return self

    @model_validator(mode="after")
    def _validate_rollout_backend(self) -> "SoupConfig":
        """v0.50.0 Part C — ``rollout_backend`` requires task='grpo' and a
        non-mlx backend. Live launcher wired in v0.71.21 (#125):
        openenv requires ``rollout_func`` and ``rollout_func`` is
        openenv-only (silent-no-op footgun rejection)."""
        if (
            self.training.rollout_func is not None
            and self.training.rollout_backend != "openenv"
        ):
            raise ValueError(
                "rollout_func requires rollout_backend='openenv'; got "
                f"rollout_backend={self.training.rollout_backend!r}"
            )
        if self.training.rollout_backend is None:
            return self
        if self.task != "grpo":
            raise ValueError(
                f"rollout_backend requires task='grpo'; got task={self.task!r}"
            )
        if self.backend == "mlx":
            return self  # #1976: _refuse_mlx_grpo_scope gives the MLX GRPO refusal
        if (
            self.training.rollout_backend == "openenv"
            and self.training.rollout_func is None
        ):
            raise ValueError(
                "rollout_backend='openenv' requires training.rollout_func "
                "('module.path:function_name')"
            )
        return self

    @model_validator(mode="after")
    def _validate_prm_reward(self) -> "SoupConfig":
        """v0.71.30 — PRM-guided GRPO gate.

        ``prm_reward`` runs a PRM (base CausalLM + reward head) forward as the
        GRPO reward, so it requires ``task='grpo'`` on ``backend='transformers'``
        with ``modality='text'``. A non-default ``prm_aggregate`` while
        ``prm_reward`` is unset silently no-ops → reject as a footgun.
        """
        if self.training.prm_reward is None:
            if self.training.prm_aggregate != "min":
                raise ValueError(
                    "prm_aggregate is only meaningful with prm_reward set; "
                    f"got prm_aggregate={self.training.prm_aggregate!r} and "
                    "prm_reward=None"
                )
            return self
        if self.task != "grpo":
            raise ValueError(
                f"prm_reward requires task='grpo'; got task={self.task!r}"
            )
        if self.backend != "transformers":
            raise ValueError(
                "prm_reward requires backend='transformers' (the PRM reward "
                f"runs a transformers forward); got backend={self.backend!r}"
            )
        if self.modality != "text":
            raise ValueError(
                f"prm_reward requires modality='text'; got modality={self.modality!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_dpo_vision_backend(self) -> "SoupConfig":
        """#1393 — DPO reads ``modality`` only on the transformers backend: its
        unsloth setup loads ``FastLanguageModel`` and never looks at it, so a
        vision-language checkpoint there would load as a plain causal LM or not
        at all. Refuse at config load with the backend that does read it. (MLX
        refuses ``task: dpo`` itself.)"""
        loss = self.training.preference_loss
        weights = self.training.preference_loss_weights
        if loss is None and weights:
            loss = max(weights, key=weights.get)  # a blend runs its largest weight's wrapper
        runs_dpo = self.task == "dpo" or (self.task == "preference" and loss == "dpo")
        if runs_dpo and self.modality == "vision" and self.backend == "unsloth":
            raise ValueError(
                f"task={self.task!r} with modality='vision' requires backend='transformers': "
                "the unsloth DPO setup loads FastLanguageModel and does not read modality, so "
                "a vision-language checkpoint cannot be trained there; got backend='unsloth'"
            )
        return self

    @model_validator(mode="after")
    def _validate_vision_preference_format(self) -> "SoupConfig":
        """Refuse vision row formats for preference tasks until they have a row path."""
        preference_tasks = {
            "dpo", "ipo", "simpo", "orpo", "bco", "preference", "kto", "reward_model",
        }
        vision_preference_formats = {"llava", "sharegpt4v", "video", "multimodal"}
        if self.task in preference_tasks and self.data.format in vision_preference_formats:
            raise ValueError(
                f"task={self.task!r} with data.format={self.data.format!r} has no "
                "vision-preference row path; use a text preference format instead."
            )
        return self

    @model_validator(mode="after")
    def _validate_online_dpo_compat(self) -> "SoupConfig":
        """v0.71.31 — Online DPO gate.

        ``task='online_dpo'`` generates on-policy and needs exactly one reward
        signal — a pairwise judge (``online_dpo_judge``) OR a ``reward_model``.
        It runs a transformers generation + LoRA loop, so it requires
        ``backend='transformers'`` with ``modality='text'``. Any
        ``online_dpo_*`` field set on another task silently no-ops → reject as a
        footgun.
        """
        t = self.training
        online_set = (
            t.online_dpo_judge is not None
            or t.online_dpo_loss_type != "sigmoid"
            or t.online_dpo_max_new_tokens != 64
        )
        if self.task == "online_dpo":
            if self.backend != "transformers":
                raise ValueError(
                    "task='online_dpo' requires backend='transformers'; "
                    f"got backend={self.backend!r}"
                )
            if self.modality != "text":
                raise ValueError(
                    "task='online_dpo' requires modality='text'; "
                    f"got modality={self.modality!r}"
                )
            has_judge = t.online_dpo_judge is not None
            has_rm = t.reward_model is not None
            if has_judge and has_rm:
                raise ValueError(
                    "task='online_dpo': set exactly one of "
                    "training.online_dpo_judge or training.reward_model, not both"
                )
            if not has_judge and not has_rm:
                raise ValueError(
                    "task='online_dpo' needs a judge (training.online_dpo_judge) "
                    "or a training.reward_model"
                )
        elif online_set:
            raise ValueError(
                "training.online_dpo_* fields require task='online_dpo'"
            )
        return self

    @model_validator(mode="after")
    def _validate_reward_fn_multi_compat(self) -> "SoupConfig":
        """v0.71.40 #311 — a comma-separated reward_fn is GRPO-only.

        Only ``trainer/grpo.py::_select_reward_fn`` resolves a multi-reward spec
        into a ``reward_funcs=[...]`` list; ``trainer/ppo.py`` (and every other
        consumer) calls the single-name loader, so a comma there would silently
        pass config validation and then crash at training start with
        ``Unknown reward function``. Footgun-reject it up front (mirrors the
        online_dpo / asr / lisa task gates).
        """
        rf = self.training.reward_fn
        if isinstance(rf, str) and "," in rf and self.task != "grpo":
            raise ValueError(
                f"a comma-separated training.reward_fn (an ensemble, {rf!r}) is "
                f"only supported for task='grpo'; got task={self.task!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_grpo_judge_rank(self) -> "SoupConfig":
        """#2047 — ``reward_fn: judge_rank`` and its ``grpo_judge*`` fields.

        ``judge_rank`` is built from this config in ``trainer/grpo.py`` (the PPO
        and ``soup reward`` loaders refuse it), so it needs ``task='grpo'`` off
        MLX, a text modality (the judge never sees an image), a judge URL and a
        call budget. ``prm_reward`` replaces
        ``reward_fn``, so the judge would never run; a ``rollout_backend``
        replaces the prompts after the cost guard has counted them. Any
        ``grpo_judge*`` field without ``judge_rank`` would be read by nothing.
        """
        from soup_cli.trainer.grpo_judge import GRPO_JUDGE_FIELDS, uses_judge_rank

        t = self.training
        if not uses_judge_rank(t.reward_fn):
            set_fields = [name for name in GRPO_JUDGE_FIELDS if getattr(t, name) is not None]
            if set_fields:
                named = ", ".join(f"training.{name}" for name in set_fields)
                verb, pronoun = ("applies", "it") if len(set_fields) == 1 else ("apply", "them")
                raise ValueError(
                    f"{named} only {verb} to training.reward_fn judge_rank; got "
                    f"reward_fn={t.reward_fn!r}. Add judge_rank to reward_fn or remove {pronoun}."
                )
            return self
        if self.task != "grpo":
            raise ValueError(
                "training.reward_fn judge_rank needs task='grpo' (it ranks each "
                f"prompt's group of completions); got task={self.task!r}"
            )
        if self.backend == "mlx":
            raise ValueError(
                "training.reward_fn judge_rank is not supported on backend='mlx'; "
                "use backend='transformers'"
            )
        if self.modality == "vision":
            raise ValueError(
                "training.reward_fn judge_rank is not supported with modality='vision' "
                "(including training.vision_grpo): the judge is sent only the text of the "
                "conversation and the completions, never the images, so it would rank them "
                "on the text alone. Use a rule-based reward, or modality: text."
            )
        if t.prm_reward is not None:
            raise ValueError(
                "training.prm_reward replaces training.reward_fn, so judge_rank would "
                "never run; remove training.prm_reward or judge_rank"
            )
        if t.rollout_backend is not None:
            raise ValueError(
                "training.rollout_backend replaces the dataset prompts after the "
                "judge_rank cost guard has counted them; remove training.rollout_backend "
                "or judge_rank"
            )
        if t.grpo_judge is None:
            raise ValueError(
                "training.reward_fn judge_rank needs training.grpo_judge, the judge URL "
                "(ollama://model, https://host/model or http://localhost:port/model)"
            )
        if t.grpo_judge_max_calls is None:
            raise ValueError(
                "training.reward_fn judge_rank needs training.grpo_judge_max_calls, the "
                "most judge calls the run may make: (train rows x epochs + held-out rows "
                "x evaluations) x 2 for the retry. It has no default."
            )
        return self

    @model_validator(mode="after")
    def _validate_asr_compat(self) -> "SoupConfig":
        """v0.71.32 — ASR (Whisper) gate.

        ``task='asr'`` runs a transformers ``Seq2SeqTrainer`` on
        ``WhisperForConditionalGeneration``; it requires
        ``backend='transformers'`` (mlx / unsloth have no Whisper path). The
        ``asr_language`` / ``asr_task`` knobs only affect the ASR decoder, so
        setting them on another task silently no-ops → reject as a footgun.
        """
        t = self.training
        asr_set = (
            t.asr_language is not None
            or t.asr_task != "transcribe"
            or bool(t.asr_lora)
        )
        if self.task == "asr":
            if self.backend != "transformers":
                raise ValueError(
                    "task='asr' requires backend='transformers'; "
                    f"got backend={self.backend!r}"
                )
            if self.data.format not in ("asr", "auto"):
                raise ValueError(
                    "task='asr' requires data.format='asr' (or 'auto'); "
                    f"got data.format={self.data.format!r}"
                )
        elif asr_set:
            raise ValueError(
                "training.asr_language / asr_task / asr_lora require task='asr'"
            )
        return self

    @model_validator(mode="after")
    def _validate_replay_compat(self) -> "SoupConfig":
        """v0.71.36 — continual-learning rehearsal gate.

        Replay interleaves rows from an OLD dataset into train so the model
        does not forget the previous task. v1 covers the plain
        instruction / continued-pretraining paths only.

        packing / multipack concatenate rows into fixed-length blocks, so
        the replay ratio stops being meaningful at block boundaries —
        reject rather than silently mis-mix. Setting replay_ratio /
        replay_seed without data.replay silently no-ops, so reject that as
        a footgun.
        """
        data = self.data
        replay_knobs_set = (
            data.replay_ratio != 0.1 or data.replay_seed is not None
        )
        if data.replay is not None:
            if self.task not in ("sft", "pretrain"):
                raise ValueError(
                    "data.replay requires task='sft' or task='pretrain'; "
                    f"got task={self.task!r}"
                )
            if self.training.packing:
                raise ValueError(
                    "data.replay is incompatible with training.packing "
                    "(packing concatenates rows into fixed blocks, so the "
                    "replay ratio stops being meaningful)"
                )
            if self.training.multipack:
                raise ValueError(
                    "data.replay is incompatible with training.multipack "
                    "(bin-packing breaks the replay ratio)"
                )
        elif replay_knobs_set:
            raise ValueError(
                "data.replay_ratio / data.replay_seed require data.replay"
            )
        return self

    @model_validator(mode="after")
    def _validate_interleave_compat(self) -> "SoupConfig":
        """#443 — data.interleave requires data.train to be a list, and is
        fully parsed here rather than in the field validator:
        num_datasets = len(data.train) is a parse-time constant now that
        train can be list-shaped.

        packing / multipack concatenate rows into fixed-length blocks, so a
        per-source mixture ratio stops being meaningful at block
        boundaries — reject rather than silently mis-mix. Mirrors
        _validate_replay_compat's identical reasoning for the same
        packing/multipack conflict, one validator up.

        #459 extends #443's local-files-only v1 to two more shapes, each a
        DECIDED dispatch rather than an emergent one — every entry is
        classified once (local file / remote URI / HF-hub name) and the
        classes may not mix within one data.train list:

        - All entries local files or remote URIs, data.streaming=true: the
          streaming interleave path (loader._load_interleaved_streaming_datasets)
          delegates to datasets.interleave_datasets / concatenate_datasets —
          see that function's docstring for the strategy-name mapping. A
          remote URI entry without streaming=true still refuses (no
          non-streaming multi-remote-file loader exists).
        - All entries HF-hub dataset names: the hub interleave path
          (loader._load_interleaved_hub_datasets), always eager (never
          streamed) in this cut — streaming N separately-shaped hub
          datasets through their own split negotiation is a distinct,
          larger effort this issue does not implement, so that combination
          keeps refusing, by name.
        - Anything else (a list mixing hub names with local/remote entries)
          keeps refusing — there is no decided answer for how a hub split
          and a local file's row count should reconcile.
        """
        from soup_cli.utils.data_pipeline import parse_interleave

        data = self.data
        train_is_list = isinstance(data.train, list)

        if data.interleave is not None:
            if not train_is_list:
                raise ValueError(
                    "data.interleave requires data.train to be a list of "
                    ">= 2 local file paths, remote URIs, or HF-hub dataset "
                    "names"
                )
            # Full parse now that num_datasets is a parse-time constant —
            # validates strategy/probs shape against the actual dataset
            # count (parse_interleave is otherwise unmodified by #443).
            parse_interleave(data.interleave, num_datasets=len(data.train))

            if self.training.packing:
                raise ValueError(
                    "data.interleave is incompatible with training.packing "
                    "(packing concatenates rows into fixed blocks, so a "
                    "per-source mixture ratio stops being meaningful)"
                )
            if self.training.multipack:
                raise ValueError(
                    "data.interleave is incompatible with "
                    "training.multipack (bin-packing breaks the "
                    "per-source mixture ratio)"
                )

            # #459 — classify every entry, then dispatch. The rule lives in
            # _classify_data_train_entry (module level since #1223, which
            # reuses it); loader.py keeps its own copy for the load-time
            # dispatch, and the two must agree.
            kinds = {_classify_data_train_entry(entry) for entry in data.train}

            if kinds == {"hub"}:
                if data.streaming:
                    raise ValueError(
                        "data.interleave with an all-HF-hub-dataset-name "
                        "data.train does not support data.streaming=true — "
                        "streaming N separately-shaped hub datasets and "
                        "reconciling their splits is unimplemented; drop "
                        "streaming or use local files"
                    )
            elif kinds <= {"local", "remote"}:
                if not data.streaming and "remote" in kinds:
                    raise ValueError(
                        "data.interleave list entries that are remote URIs "
                        "require data.streaming=true (no non-streaming "
                        "multi-remote-file loader exists) — set "
                        "data.streaming: true or use only local file paths"
                    )
            else:
                raise ValueError(
                    "data.interleave list entries must be all local file "
                    "paths / remote URIs, or all HF-hub dataset names — "
                    f"not a mix (got kinds={sorted(kinds)})"
                )
        elif train_is_list:
            raise ValueError(
                "data.train as a list requires data.interleave to be set "
                "— otherwise the mixture strategy is undefined"
            )
        return self

    @model_validator(mode="after")
    def _validate_vllm_sleep_mode(self) -> "SoupConfig":
        """``vllm_sleep_mode`` is refused: it never reached a vLLM engine.

        v0.50.0 Part B made it require task='grpo' and a vLLM-compatible
        backend (transformers/unsloth); those two gates still run first and
        keep their wording. A config that passes both used to load and do
        nothing: the GRPO wrapper copies the flag into TRL's
        ``vllm_enable_sleep_mode``, which TRL reads only under ``use_vllm``,
        and Soup never sets ``use_vllm`` (GRPO generates with the model's own
        ``generate``). The field is kept so this message can name it.
        """
        if not self.training.vllm_sleep_mode:
            return self
        if self.task != "grpo":
            raise ValueError(
                f"vllm_sleep_mode requires task='grpo'; got task={self.task!r}"
            )
        from soup_cli.utils.grpo_long_context import (
            validate_vllm_sleep_mode_compat,
        )

        try:
            validate_vllm_sleep_mode_compat(backend=self.backend)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        raise ValueError(
            "training.vllm_sleep_mode has no effect: GRPO does not use a vLLM server "
            "for rollouts in this version, so there is no vLLM engine to put to sleep "
            "between rollouts. Refused as of v0.78.0. Delete the line."
        )

    # ---- v0.53.0 Quant Menu II cross-validators ----------------------------

    @model_validator(mode="after")
    def _validate_fp8_attention_compat(self) -> "SoupConfig":
        """v0.53.0 Part D — ``fp8_attention=True`` requires
        ``quantization_aware='fp8'`` and a non-mlx backend. Silent-no-op
        footgun rejection (mirrors v0.32.0 spike-recovery policy).
        """
        tcfg = self.training
        if not tcfg.fp8_attention:
            return self
        from soup_cli.utils.advanced_precision import (
            validate_fp8_attention_compat,
        )

        try:
            validate_fp8_attention_compat(
                fp8_attention=tcfg.fp8_attention,
                quantization_aware=tcfg.quantization_aware,
                backend=self.backend,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_nvfp4_compat(self) -> "SoupConfig":
        """v0.53.0 Part D — ``nvfp4=True`` requires non-mlx + text-modality.
        Blackwell SM-capability check is runtime-only (live wiring v0.53.1).
        """
        tcfg = self.training
        if not tcfg.nvfp4:
            return self
        from soup_cli.utils.advanced_precision import validate_nvfp4_compat

        try:
            validate_nvfp4_compat(
                nvfp4=tcfg.nvfp4, backend=self.backend, modality=self.modality,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_unsloth_bnb_4bit_compat(self) -> "SoupConfig":
        """v0.53.0 Part D — ``unsloth_bnb_4bit=True`` requires
        ``backend='unsloth'`` and ``quantization='4bit'``.
        """
        tcfg = self.training
        if not tcfg.unsloth_bnb_4bit:
            return self
        if self.backend == "unsloth" and self.task not in UNSLOTH_SETUP_TASKS:
            # #1357 refuses the backend itself, last, and names this flag. The
            # #795 resolver has already turned an explicit 4bit into none on most
            # of these tasks, so the check below would blame a value never written.
            return self
        from soup_cli.utils.advanced_precision import (
            validate_unsloth_bnb_4bit_compat,
        )

        try:
            validate_unsloth_bnb_4bit_compat(
                unsloth_bnb_4bit=tcfg.unsloth_bnb_4bit,
                backend=self.backend,
                quantization=tcfg.quantization,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_bnb_4bit_double_quant(self) -> "SoupConfig":
        """v0.53.0 Part E — ``bnb_4bit_use_double_quant=True`` requires
        ``quantization='4bit'`` (silent-no-op footgun otherwise).

        #321 — the field is tri-state (`None` = unset = shipped default). The
        footgun fires only on an explicit ``True``: ``None`` and ``False`` carry
        no intent to double-quantize, so a non-4bit config is not rejected — and
        because unset serializes as ``None`` (not ``True``), a dumped-and-reloaded
        config no longer trips this, unlike the old ``model_fields_set`` gate.
        """
        tcfg = self.training
        if tcfg.bnb_4bit_use_double_quant is not True:
            return self
        if tcfg.quantization != "4bit":
            raise ValueError(
                "training.bnb_4bit_use_double_quant=true requires "
                f"training.quantization='4bit'; got "
                f"quantization={tcfg.quantization!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_llm_int8_alias(self) -> "SoupConfig":
        """v0.53.0 Part E — ``llm_int8=True`` requires ``quantization='8bit'``.

        Unlike v0.41.0 ``load_in_8bit`` (which rewrites quantization), the
        ``llm_int8`` flag is a pure assertion: the user explicitly says
        "this is an LLM.int8 run" and we enforce the matching quantization
        rather than silently rewriting it.
        """
        tcfg = self.training
        if not tcfg.llm_int8:
            return self
        if tcfg.quantization != "8bit":
            raise ValueError(
                "training.llm_int8=true requires training.quantization='8bit'; "
                f"got quantization={tcfg.quantization!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_quantize_ref_reward(self) -> "SoupConfig":
        """v0.53.0 Part E — ``quantize_ref_model`` requires a ref-model task
        and ``quantize_reward_model`` requires a reward-model task.
        Silent-no-op footgun rejection.

        Ref-model tasks (review fix): all preference-family trainers PLUS
        ``grpo`` (KL to ref policy) and ``kto`` (unpaired preference, also
        keeps a frozen ref). ``ppo`` also has a ref but uses a separately
        named ``policy_ref`` checkpoint; covered by the reward path too.
        """
        tcfg = self.training
        ref_tasks = {
            "dpo", "ipo", "simpo", "orpo", "bco", "kto",
            "preference", "grpo", "ppo",
        }
        reward_tasks = {"ppo", "reward_model"}
        if tcfg.quantize_ref_model and self.task not in ref_tasks:
            raise ValueError(
                "training.quantize_ref_model=true requires a task with a "
                "reference model "
                f"(one of {sorted(ref_tasks)}); got task={self.task!r}"
            )
        if tcfg.quantize_reward_model and self.task not in reward_tasks:
            raise ValueError(
                "training.quantize_reward_model=true requires task in "
                f"{sorted(reward_tasks)}; got task={self.task!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_kv_cache_type_supported(self) -> "SoupConfig":
        """v0.53.0 Part C — ``kv_cache_type`` schema gate.

        Currently only ``fp8`` is gated (Hopper-only — MLX rejected). The
        three remaining types (``q8_0`` / ``bf16`` / ``f16``) pass through
        for every backend; v0.53.1 live wiring MAY need to narrow this
        further (e.g. MLX serve may not support ``q8_0``). The schema-only
        permissive policy is deliberate this release — kept here so the
        v0.53.1 contributor sees the gate site immediately.

        Hopper SM-capability check (compute_cap >= 9.0) is runtime-only.
        """
        kv = self.training.kv_cache_type
        if kv is None:
            return self
        if self.backend == "mlx" and kv == "fp8":
            raise ValueError(
                "training.kv_cache_type='fp8' is not supported on the mlx "
                "backend (Hopper-only). Use kv_cache_type in {q8_0,bf16,f16} "
                "or switch backend."
            )
        return self

    @model_validator(mode="after")
    def _validate_relora_supported_tasks(self) -> "SoupConfig":
        """v0.40.6 (#67) — ReLoRA callback wired in every transformer-backend
        trainer (sft / dpo / grpo / kto / orpo / simpo / ipo / ppo /
        reward_model / pretrain / embedding / bco / distill).

        #693 — paper-faithful restart merges into the base weight, so reject
        combos where the base is not a writable float tensor or where the
        adapter is not standard LoRA A/B.
        """
        if self.training.relora_steps is None:
            return self
        if self.backend == "mlx":
            raise ValueError(
                "relora_steps is not supported on the mlx backend "
                "(callback is HF Trainer-specific). "
                "Use backend='transformers' or remove relora_steps."
            )
        tcfg = self.training
        lcfg = tcfg.lora
        if tcfg.quantization != "none":
            raise ValueError(
                f"relora_steps requires quantization='none' "
                f"(got {tcfg.quantization!r}); ReLoRA restart merges into the "
                f"base weight, which requires a writable float base."
            )
        if tcfg.stream_layers:
            raise ValueError(
                "relora_steps is incompatible with training.stream_layers=True: "
                "layer streaming loads weights ephemerally and cannot accept "
                "in-place base merges."
            )
        if lcfg.use_vera:
            raise ValueError(
                "relora_steps is incompatible with lora.use_vera=True: ReLoRA "
                "restart merges B@A into the base; VeRA uses shared vectors, "
                "not standard LoRA A/B matrices."
            )
        if lcfg.use_dora:
            raise ValueError(
                "relora_steps is incompatible with lora.use_dora=True: ReLoRA "
                "restart merges B@A; DoRA decomposes magnitude separately."
            )
        if tcfg.use_fsdp2_compile:
            raise ValueError(
                "relora_steps is incompatible with training.use_fsdp2_compile=True: "
                "compiled FSDP2 wraps parameters and prevents in-place base merges."
            )
        reference = self._task_with_a_frozen_reference()
        if reference is not None:
            setting, terms = reference
            # #1835 -- measured: trl's reference on a fixed batch is unchanged
            # until the first restart and moves by 0.83 (dpo) at it.
            way_out = "Remove training.relora_steps."
            if terms:
                way_out = (
                    f"Remove training.relora_steps, or remove {terms} from "
                    "training.preference_loss_weights."
                )
            raise ValueError(
                f"training.relora_steps cannot be used here ({setting}): the loss "
                "compares the policy with a frozen reference, which trl builds on "
                "the policy's own base weights (a `ref` adapter, or the model with "
                "its adapter disabled). Every ReLoRA restart merges the trained "
                "adapter into those weights, so from the first restart on the "
                f"reference would be the policy as of that step. {way_out}"
            )
        return self

    def _task_with_a_frozen_reference(self) -> Optional[tuple[str, str]]:
        """``(the setting as a message names it, the blend's terms to drop or
        "")`` when this config's loss has a frozen reference on the policy's
        base weights; else ``None`` (#1835)."""
        tcfg = self.training
        if self.task in ("dpo", "ipo", "kto", "bco"):
            return f"task={self.task!r}", ""
        if self.task == "grpo" and tcfg.grpo_beta > 0:
            # With `grpo_beta: 0` trl adds no `ref` adapter and reads none.
            return f"task='grpo', grpo_beta={tcfg.grpo_beta}", ""
        if self.task == "preference":
            if tcfg.preference_loss_weights:
                terms = ", ".join(sorted(set(tcfg.preference_loss_weights) & {"dpo", "ipo", "bco"}))
                if terms:
                    return f"task='preference', preference_loss_weights with {terms}", terms
            elif tcfg.preference_loss in ("dpo", "ipo", "bco"):
                return f"task='preference', preference_loss={tcfg.preference_loss!r}", ""
        return None

    @model_validator(mode="after")
    def _validate_quant_menu_supported_tasks(self) -> "SoupConfig":
        """v0.40.5 (#66) — Quant Menu (gptq/awq/hqq:Nbit/aqlm/eetq/mxfp4/fp8)
        is wired across every transformer-backend trainer (sft / dpo / grpo /
        kto / orpo / simpo / ipo / ppo / reward_model / pretrain / embedding /
        bco). MLX backend still rejected (no equivalent kernels).

        v0.71.19 (#81) — vision / audio modality wiring landed: the SFT
        ``_setup_vision_transformers`` / ``_setup_audio_transformers`` paths now
        thread the unified ``build_quantization_config_for_loader``, so the
        modality gate is dropped (only the mlx-backend gate remains).
        """
        from soup_cli.utils.quant_menu import is_quant_menu_format

        quant = self.training.quantization
        # bnb 4bit / 8bit / none always apply universally — pre-existing.
        if not is_quant_menu_format(quant):
            return self
        if self.backend == "mlx":
            raise ValueError(
                f"quantization={quant!r} is not supported on the mlx backend "
                "(no equivalent kernels). Use backend='transformers' or "
                "switch to quantization in {'4bit', '8bit', 'none'}."
            )
        return self

    @model_validator(mode="after")
    def _validate_unsloth_8bit(self) -> "SoupConfig":
        """#1811 — ``quantization: 8bit`` on ``backend: unsloth`` loaded in 16-bit.

        ``utils/unsloth.py`` passes ``load_in_4bit`` and nothing else, and the
        declared floor (``unsloth>=2024.8``) has no ``load_in_8bit`` to pass, so
        ``8bit`` loaded exactly like ``none`` with no word. Refuse it, naming the
        two values the Unsloth path applies.
        """
        if self.backend == "unsloth" and self.training.quantization == "8bit":
            raise ValueError(
                "training.quantization: 8bit is not applied on backend: unsloth "
                "(Soup's Unsloth loader passes load_in_4bit only, so 8bit loaded the model "
                "in 16-bit). Use quantization: 4bit or none with backend: unsloth, or "
                "backend: transformers for 8-bit."
            )
        return self

    @model_validator(mode="after")
    def _validate_preference_dispatcher(self) -> "SoupConfig":
        """v0.40.0 Part B — task='preference' requires preference_loss OR
        preference_loss_weights (Part D). Setting either field outside
        task='preference' is rejected to keep the two config surfaces disjoint.
        """
        loss = self.training.preference_loss
        weights = self.training.preference_loss_weights
        if self.task == "preference":
            if loss is None and weights is None:
                raise ValueError(
                    "task='preference' requires either training.preference_loss "
                    "(in {dpo, simpo, orpo, ipo, bco}) or "
                    "training.preference_loss_weights (multi-objective dict)."
                )
            return self
        if loss is not None:
            raise ValueError(
                f"training.preference_loss={loss!r} is only meaningful for "
                f"task='preference'; got task={self.task!r}. Either set "
                "task='preference' or remove preference_loss."
            )
        if weights is not None:
            raise ValueError(
                "training.preference_loss_weights is only meaningful for "
                f"task='preference'; got task={self.task!r}. Either set "
                "task='preference' or remove preference_loss_weights."
            )
        return self

    @model_validator(mode="after")
    def _validate_dpo_variants_supported_tasks(self) -> "SoupConfig":
        """v0.40.0 Part C — β-schedule + ref-model regen are DPO-family only.

        Allowed: task in {dpo, ipo} OR (task='preference' AND
        preference_loss in {dpo, ipo}). Rejected on mlx backend.
        """
        tcfg = self.training
        sched = tcfg.dpo_beta_schedule
        end = tcfg.dpo_beta_end
        regen = tcfg.dpo_ref_regen_epochs
        if sched is None and end is None and regen is None:
            return self
        # End/schedule mutual requirement.
        if sched is not None and end is None:
            raise ValueError(
                "dpo_beta_schedule requires dpo_beta_end (the target β at "
                "end of training). Set dpo_beta_end or remove dpo_beta_schedule."
            )
        if end is not None and sched is None:
            raise ValueError(
                "dpo_beta_end requires dpo_beta_schedule. Set "
                "dpo_beta_schedule in {linear, cosine, exponential} or "
                "remove dpo_beta_end."
            )
        # Backend gate.
        if self.backend == "mlx":
            raise ValueError(
                "DPO variants (dpo_beta_schedule / dpo_ref_regen_epochs) are "
                "not supported on the mlx backend in v0.40.0 (TRL trainer "
                "internals required). Use backend='transformers'."
            )
        # Task gate — DPO family only.
        family_ok = self.task in ("dpo", "ipo") or (
            self.task == "preference"
            and tcfg.preference_loss in ("dpo", "ipo")
        )
        if not family_ok:
            raise ValueError(
                f"DPO variants (dpo_beta_schedule / dpo_ref_regen_epochs) "
                f"require task in {{dpo, ipo}} or task='preference' with "
                f"preference_loss in {{dpo, ipo}}; got task={self.task!r}, "
                f"preference_loss={tcfg.preference_loss!r}."
            )
        # dpo_ref_regen_epochs requires LoRA (full fine-tuning unsupported, #1345).
        if regen is not None and tcfg.lora.r == 0:
            raise ValueError(
                "dpo_ref_regen_epochs requires LoRA (lora.r >= 1): full fine-tuning "
                f"(lora.r: 0) is not supported for DPO-family reference "
                f"regeneration on task={self.task!r}."
            )
        return self

    @model_validator(mode="after")
    def _validate_preference_loss_weights(self) -> "SoupConfig":
        """v0.40.0 Part D — multi-objective preference_loss_weights gate.

        Allowed: task='preference' only. Mutually exclusive with the scalar
        preference_loss. Validates value bounds + sum-to-1 + key allowlist.
        """
        tcfg = self.training
        weights = tcfg.preference_loss_weights
        if weights is None:
            return self
        if not isinstance(weights, dict):
            raise ValueError(
                "preference_loss_weights must be a dict, e.g. "
                "{'dpo': 0.7, 'simpo': 0.3}."
            )
        if self.task != "preference":
            raise ValueError(
                "preference_loss_weights requires task='preference'; got "
                f"task={self.task!r}."
            )
        if tcfg.preference_loss is not None:
            raise ValueError(
                "preference_loss_weights and (scalar) preference_loss are "
                "mutually exclusive — pick one."
            )
        if self.backend == "mlx":
            raise ValueError(
                "preference_loss_weights is not supported on the mlx backend "
                "in v0.40.0. Use backend='transformers'."
            )
        if not (2 <= len(weights) <= 5):
            raise ValueError(
                f"preference_loss_weights must have between 2 and 5 entries "
                "(single-entry blends are equivalent to the scalar "
                "preference_loss field; use that instead); got "
                f"{len(weights)}."
            )
        allowed = {"dpo", "simpo", "orpo", "ipo", "bco"}
        for key in weights:
            if not isinstance(key, str):
                raise ValueError(
                    f"preference_loss_weights keys must be strings; "
                    f"got {type(key).__name__}."
                )
            if "\x00" in key:
                raise ValueError(
                    "preference_loss_weights keys cannot contain null bytes."
                )
        unknown = set(weights.keys()) - allowed
        if unknown:
            raise ValueError(
                f"preference_loss_weights keys must be in {sorted(allowed)}; "
                f"unknown: {sorted(unknown)}."
            )
        for key, value in weights.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"preference_loss_weights[{key!r}] must be a number; "
                    f"got {type(value).__name__}."
                )
            if not (0 < float(value) <= 1):
                raise ValueError(
                    f"preference_loss_weights[{key!r}]={value!r} must be in (0, 1]."
                )
        total = sum(float(v) for v in weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"preference_loss_weights must sum to 1.0 (±1e-6); got {total!r}."
            )
        return self

    @model_validator(mode="after")
    def _validate_unlearn_compat(self) -> "SoupConfig":
        """v0.61.0 Part A — ``task='unlearn'`` cross-validator.

        Enforces:
        - ``unlearn_method`` is set when ``task='unlearn'``.
        - ``unlearn_method`` is rejected on any other task (silent no-op
          footgun — mirrors v0.52.0 distill / classifier task-gate).
        - ``data.forget_set`` is present when ``task='unlearn'``.
        - Backend != mlx (there is no MLX unlearning path).
        - ``loraplus_lr_ratio`` is refused (#745): unlearn drives its own
          ``torch.optim.AdamW`` loop, not a ``Trainer``, so there is nothing
          for ``attach_loraplus_optimizer`` to attach to and LoRA+ would be
          silently ignored. Every other PEFT-building task wires it.
        """
        tcfg = self.training
        method = tcfg.unlearn_method

        # method-set-outside-unlearn rejection (silent-no-op footgun).
        if method is not None and self.task != "unlearn":
            raise ValueError(
                f"training.unlearn_method={method!r} requires task='unlearn'; "
                f"got task={self.task!r}. Remove unlearn_method or set "
                f"task='unlearn'."
            )

        # unlearn_alpha-without-method rejection.
        if tcfg.unlearn_alpha is not None and method is None:
            raise ValueError(
                "training.unlearn_alpha requires training.unlearn_method "
                "to be set."
            )

        if self.task != "unlearn":
            return self

        # task='unlearn' requires the method.
        if method is None:
            raise ValueError(
                "task='unlearn' requires training.unlearn_method in "
                "{npo, simnpo, rmu}."
            )

        # task='unlearn' requires the forget_set.
        if not self.data.forget_set:
            raise ValueError(
                "task='unlearn' requires data.forget_set (path or HF "
                "dataset id pointing at rows to unlearn)."
            )

        # LoRA+ is refused here rather than wired (#745). unlearn.py drives a
        # self-contained torch.optim.AdamW loop, not a transformers Trainer, so
        # there is no trainer.optimizer for attach_loraplus_optimizer to
        # replace — LoRA+ would train the B matrices at the base rate the user
        # did not ask for, silently. Every Trainer-based task wires LoRA+; this
        # one names the incompatibility at parse (before sharding costs time)
        # instead of ignoring it.
        if tcfg.loraplus_lr_ratio is not None:
            raise ValueError(
                "Refused: training.loraplus_lr_ratio is not supported on "
                "task='unlearn'. Unlearning runs its own optimizer loop, not a "
                "Trainer, so the LoRA+ split learning rate (B at lr*ratio) "
                "cannot be applied and would be silently ignored. Remove "
                "training.loraplus_lr_ratio, or use a Trainer-based task "
                "(sft/dpo/kto/orpo/simpo/...) to train with LoRA+."
            )

        # Delegate backend gate to the pure helper so the runtime path
        # and schema-load path stay consistent.
        from soup_cli.utils.unlearning import validate_unlearn_compat

        try:
            validate_unlearn_compat(task=self.task, backend=self.backend)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_loraplus_has_a_trainable_lora_b(self) -> "SoupConfig":
        """#745: refuse ``loraplus_lr_ratio`` where no LoRA B matrix trains.

        LoRA+ gives the LoRA B matrices ``lr * ratio``. On these tasks there is
        no trainable B, so the ratio is either silently ignored or fails only
        after the base model has loaded:

        - ``prm`` is a full fine-tune with no adapter (``trainer/prm.py``).
        - ``moe_lora_routing`` loads existing adapters frozen and trains only
          the routing gate.
        - ``classifier`` / ``reranker`` / ``cross_encoder`` without
          ``classifier_lora``, and ``asr`` without ``asr_lora``, full fine-tune
          by default; the adapter exists only when the flag is on and
          ``lora.r > 0``.

        - ``lora.use_vera`` on any task: VeRA's A/B projections are frozen and
          shared, and it trains the ``vera_lambda_b`` / ``vera_lambda_d``
          scaling vectors instead. peft's
          ``create_loraplus_optimizer`` puts all of them in the ``lr * ratio``
          groups and leaves group A empty, so every trainable tensor would run
          at ``ratio`` times the learning rate.

        ``unlearn`` is refused in :meth:`_validate_unlearn_compat` for a
        different reason (it has an adapter but no ``Trainer`` optimizer).

        The ``mlx`` backend is refused separately, in
        :meth:`_validate_loraplus_backend` (#1324), after the MLX task gate.
        """
        tcfg = self.training
        if tcfg.loraplus_lr_ratio is None:
            return self
        task = self.task
        if getattr(tcfg.lora, "use_vera", False):
            raise ValueError(
                "Refused: training.loraplus_lr_ratio needs trainable LoRA A/B "
                "matrices. lora.use_vera trains scaling vectors, not A/B "
                "matrices, and peft's LoRA+ optimizer would put every one of "
                "them in the lr * ratio groups, so the whole adapter would "
                "train at ratio times the learning rate. Remove "
                "training.loraplus_lr_ratio or set lora.use_vera: false."
            )
        if task == "prm":
            reason = (
                "task='prm' is a full fine-tune with no LoRA adapter, so there "
                "are no LoRA B matrices to give the higher learning rate."
            )
        elif task == "moe_lora_routing":
            reason = (
                "task='moe_lora_routing' loads its adapters frozen and trains "
                "only the routing gate, so no LoRA B matrix is trained."
            )
        elif task in ("classifier", "reranker", "cross_encoder") and not (
            tcfg.classifier_lora and tcfg.lora.r > 0
        ):
            reason = (
                f"task={task!r} full fine-tunes unless training.classifier_lora "
                "is true with lora.r > 0, so there is no LoRA adapter here. Set "
                "training.classifier_lora: true to train a LoRA adapter."
            )
        elif task == "asr" and not (tcfg.asr_lora and tcfg.lora.r > 0):
            reason = (
                "task='asr' full fine-tunes unless training.asr_lora is true "
                "with lora.r > 0, so there is no LoRA adapter here. Set "
                "training.asr_lora: true to train a LoRA adapter."
            )
        else:
            return self
        raise ValueError(
            "Refused: training.loraplus_lr_ratio needs a trainable LoRA adapter. "
            f"{reason} Remove training.loraplus_lr_ratio for this run."
        )

    @model_validator(mode="after")
    def _validate_grace_codebook_compat(self) -> "SoupConfig":
        """v0.62.0 Part E — GRACE codebook cross-validator.

        Rules:
        * ``grace_codebook=True`` requires BOTH ``grace_codebook_size`` and
          ``grace_codebook_dim`` to be set (no codebook can be allocated
          without both knobs).
        * Setting ``grace_codebook_size`` / ``grace_codebook_dim`` without
          ``grace_codebook=True`` is a silent-no-op footgun — rejected.
        """
        tcfg = self.training
        flag = tcfg.grace_codebook
        size = tcfg.grace_codebook_size
        dim = tcfg.grace_codebook_dim

        if not flag and (size is not None or dim is not None):
            raise ValueError(
                "training.grace_codebook_size / grace_codebook_dim require "
                "training.grace_codebook=true."
            )
        if flag and (size is None or dim is None):
            raise ValueError(
                "training.grace_codebook=true requires BOTH "
                "training.grace_codebook_size and training.grace_codebook_dim."
            )
        return self

    @model_validator(mode="after")
    def _validate_citation_faithful_compat(self) -> "SoupConfig":
        """v0.62.0 Part D — citation-faithful FT cross-validator.

        Rules:
        * ``citation_faithful=True`` requires ``data.format='raft'`` (the
          RAFT row carries the doc references; other formats can't supply
          ground-truth citation IDs).
        * ``citation_faithful=True`` requires ``task='sft'``: only its
          RAFT route applies the citation span weights.
        * ``citation_style`` set without ``citation_faithful=True`` is a
          silent-no-op footgun — rejected (mirrors v0.61.0 unlearn_alpha /
          v0.62.0 Part B ra_dit_retriever_model policy).
        * Same rejection for ``citation_recall_threshold`` without the flag.
        """
        tcfg = self.training

        if tcfg.citation_style is not None and not tcfg.citation_faithful:
            raise ValueError(
                "training.citation_style requires "
                "training.citation_faithful=true."
            )
        if (
            tcfg.citation_recall_threshold is not None
            and not tcfg.citation_faithful
        ):
            raise ValueError(
                "training.citation_recall_threshold requires "
                "training.citation_faithful=true."
            )
        if tcfg.citation_faithful:
            if self.data.format != "raft":
                raise ValueError(
                    "training.citation_faithful=true requires "
                    f"data.format='raft'; got data.format={self.data.format!r}. "
                    "Citation-faithful FT pairs with the v0.62.0 Part A "
                    "RAFT data format (which carries the doc references)."
                )
            if self.task != "sft":
                raise ValueError(
                    "training.citation_faithful=true requires "
                    f"task='sft'; got task={self.task!r}. "
                    "Use task: sft with data.format: raft to apply citation span weights."
                )
        return self

    @model_validator(mode="after")
    def _validate_ra_dit_compat(self) -> "SoupConfig":
        """v0.62.0 Part B — RA-DIT stage / task pairing.

        Each stage requires the matching base task:

        * ``retriever`` -> ``task='embedding'``
        * ``generator`` -> ``task='sft'``

        Also rejects ``ra_dit_retriever_model`` set without ``ra_dit_stage``
        (silent no-op footgun — mirrors v0.61.0 ``unlearn_alpha`` policy).
        """
        tcfg = self.training
        stage = tcfg.ra_dit_stage

        if tcfg.ra_dit_retriever_model is not None and stage is None:
            raise ValueError(
                "training.ra_dit_retriever_model requires "
                "training.ra_dit_stage to be set ('retriever' or 'generator')."
            )

        if stage is None:
            return self

        from soup_cli.utils.ra_dit import validate_ra_dit_compat

        try:
            validate_ra_dit_compat(stage=stage, task=self.task)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @model_validator(mode="after")
    def _validate_mole_routing_compat(self) -> "SoupConfig":
        """v0.67.0 Part C / v0.71.12 #222 — MoLE per-token routing gate.

        Rules:
        * MoLE fields (``mole_task_adapters`` / ``mole_top_k`` /
          ``mole_temperature``) set outside ``task='moe_lora_routing'`` are
          rejected — silent-no-op footgun (mirrors v0.52.0 distill / v0.62.0
          citation task-gates).
        * ``task='moe_lora_routing'`` rejects ``backend='mlx'`` (the live gate
          needs torch dispatch).
        * ``task='moe_lora_routing'`` requires ``mole_task_adapters`` (2-64
          deduplicated paths — validated by the field validator).
        * ``mole_top_k`` must not exceed ``len(mole_task_adapters)``.
        """
        tcfg = self.training
        mole_fields_set = (
            tcfg.mole_task_adapters is not None
            or tcfg.mole_top_k is not None
            or tcfg.mole_temperature is not None
        )

        if self.task != "moe_lora_routing":
            if mole_fields_set:
                offenders = [
                    name
                    for name, val in (
                        ("mole_task_adapters", tcfg.mole_task_adapters),
                        ("mole_top_k", tcfg.mole_top_k),
                        ("mole_temperature", tcfg.mole_temperature),
                    )
                    if val is not None
                ]
                raise ValueError(
                    f"MoLE field(s) {offenders} require task='moe_lora_routing' "
                    f"(got task={self.task!r})."
                )
            return self

        if self.backend == "mlx":
            raise ValueError(
                "MoLE routing (task='moe_lora_routing') is not supported on "
                "the mlx backend (the gating kernel needs torch dispatch)."
            )
        if tcfg.mole_task_adapters is None:
            raise ValueError(
                "task='moe_lora_routing' requires training.mole_task_adapters "
                "(2-64 pre-trained task-LoRA paths to route over)."
            )
        if (
            tcfg.mole_top_k is not None
            and tcfg.mole_top_k > len(tcfg.mole_task_adapters)
        ):
            raise ValueError(
                f"mole_top_k={tcfg.mole_top_k} exceeds "
                f"len(mole_task_adapters)={len(tcfg.mole_task_adapters)}."
            )
        return self

    @model_validator(mode="after")
    def _validate_mlx_task_support(self) -> "SoupConfig":
        """MLX backend supports sft, dpo, orpo, simpo, kto and grpo.

        SFT runs through mlx-lm's tuner; DPO, ORPO, SimPO, KTO and GRPO through
        Soup's own loops in ``trainer/mlx_dpo.py`` / ``trainer/mlx_orpo.py`` /
        ``trainer/mlx_simpo.py`` / ``trainer/mlx_kto.py`` / ``trainer/mlx_grpo.py``.
        Scalar preference aliases share their native task's scope restrictions.
        Every other task is refused here rather than at ``train()`` time.
        """
        if self.backend != "mlx":
            return self
        task = resolve_mlx_task(self.task, self.training.preference_loss)
        task_label = f"task={self.task!r}"
        if self.task == "preference":
            task_label += f" with preference_loss={self.training.preference_loss!r}"
        if task == "grpo":
            _refuse_mlx_grpo_scope(self)
            return self
        if task in ("dpo", "orpo", "simpo", "kto"):
            # The native preference loops tokenize text and chat rows only and
            # train a LoRA adapter. DPO's and KTO's reference log-probs come
            # from the policy before training, which is the base model only
            # because a LoRA adapter's B starts at zero; ORPO and SimPO train
            # LoRA only (no full fine-tune on MLX yet).
            name = {"dpo": "DPO", "orpo": "ORPO", "simpo": "SimPO", "kto": "KTO"}[task]
            if self.modality != "text":
                raise ValueError(
                    f"modality='{self.modality}' is not supported by {task_label} "
                    f"on backend='mlx': MLX {name} trains on text and chat rows only. "
                    "Use backend=transformers, or modality: text."
                )
            if int(self.training.lora.r) < 1:
                why = (
                    "the reference model is the untrained LoRA policy, which needs "
                    "a LoRA adapter to exist"
                    if task in ("dpo", "kto")
                    else f"MLX {name} trains a LoRA adapter; full fine-tuning is not "
                    "implemented on backend='mlx'"
                )
                raise ValueError(
                    f"training.lora.r must be at least 1 for {task_label} on "
                    f"backend='mlx': {why}."
                )
            if task in ("orpo", "simpo", "kto") and self.training.quantization == "8bit":
                raise ValueError(
                    f"training.quantization='8bit' is not supported by {task_label} "
                    "on backend='mlx': use quantization: none, or a pre-quantized "
                    "mlx-community 4-bit base with quantization: 4bit."
                )
            return self
        if task in MLX_TASKS:
            return self
        raise ValueError(
            f"MLX backend only ships SFT, DPO, ORPO, SimPO, KTO and GRPO; "
            f"task='{self.task}' has "
            "no trainer on backend='mlx'."
            f" Use backend=transformers for task={self.task}."
        )

    @model_validator(mode="after")
    def _validate_loraplus_backend(self) -> "SoupConfig":
        """#1324: ``loraplus_lr_ratio`` is not implemented on ``backend: mlx``.

        MLX builds its LoRA adapter with ``mlx_lm``'s ``linear_to_lora_layers``
        and its optimizer from a single learning rate (``plan_optimizer`` in
        ``trainer/mlx_optim.py`` takes no parameter groups), so the ratio would
        validate, print nothing in ``soup doctor --config``, and train A and B
        at one learning rate. ``unsloth`` reaches the transformers wrappers'
        ``attach_loraplus_optimizer`` call, so it stays allowed (#1080).

        Defined after :meth:`_validate_mlx_task_support` and
        :meth:`_validate_loraplus_has_a_trainable_lora_b` on purpose: a task
        MLX cannot run, or one with no LoRA B matrix on any backend, is refused
        for that reason first, so "use backend: transformers" below always
        leads to a config that loads.
        """
        if self.backend == "mlx" and self.training.loraplus_lr_ratio is not None:
            raise ValueError(
                "Refused: training.loraplus_lr_ratio is not implemented on "
                "backend='mlx' (the MLX optimizer uses one "
                "learning rate for every LoRA tensor). Remove "
                "training.loraplus_lr_ratio, or use backend: transformers."
            )
        return self

    @model_validator(mode="after")
    def _validate_mlx_lora_patterns(self) -> "SoupConfig":
        """#1996 - ``lora.rank_pattern`` / ``alpha_pattern`` are not applied on
        ``backend: mlx``. Stop-gap: delete this validator (and
        ``tests/test_mlx_lora_pattern_refusal.py``) when the MLX trainer honours them.

        SFT, DPO, ORPO, SimPO, KTO and GRPO all build the adapter in
        ``MLXSFTTrainerWrapper._apply_lora`` from one scalar ``lora.r`` and
        ``lora.alpha``, so a config that set a pattern trained a uniform-rank adapter
        without a word. Not part of
        :meth:`_validate_peft_variant_backend_and_quantization`, which returns early
        for plain LoRA; defined after :meth:`_validate_mlx_task_support` (and the
        ``lora.r=0`` check) on purpose, so a task MLX cannot run, or a config with no
        adapter at all, is refused for that reason first and "use backend:
        transformers" below leads to a config that loads for the pattern. It is not
        unconditional: an MLX-only setting such as ``training.optimizer: muon`` or
        ``adamw_hf`` is refused on transformers for its own reason. MLX DoRA already
        refuses both fields in its own words, earlier. An empty ``{}`` sets nothing
        (``peft_wiring`` reads ``if rank_pattern:``) and still loads.
        """
        if self.backend != "mlx":
            return self
        message = _unapplied_lora_patterns_message(
            self.training.lora, "mlx", "the MLX trainer builds every adapter from"
        )
        if message is not None:
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _validate_unsloth_lora_patterns(self) -> "SoupConfig":
        """#2153 - ``lora.rank_pattern`` / ``alpha_pattern`` are not applied on
        ``backend: unsloth``. Stop-gap: delete this validator (and
        ``tests/test_unsloth_lora_pattern_refusal.py``) when the unsloth loader honours
        them; it is independent of :meth:`_validate_mlx_lora_patterns`.

        Every ``_setup_unsloth`` goes through ``utils/unsloth.py:load_model_and_tokenizer``,
        which hands ``FastLanguageModel.get_peft_model`` one scalar ``r`` and
        ``lora_alpha`` and has no pattern parameter, so a config that set one trained a
        uniform-rank adapter without a word. The refusal is limited to the configs it
        is the right answer for. A task outside :data:`UNSLOTH_SETUP_TASKS` is skipped:
        it has no unsloth setup, and :meth:`_validate_unsloth_has_a_setup` (last in the
        class, so ``distill``, ``asr`` and ``online_dpo`` keep their own earlier
        refusals) says so in the words that fix it. SFT with a non-text modality is
        skipped too: it loads through transformers, which applies the patterns, and
        :meth:`_validate_unsloth_sft_modality` (defined later) names the real problem.
        ``lora.r=0`` is refused for unsloth earlier still. An empty ``{}`` sets nothing
        and still loads.
        """
        if self.backend != "unsloth":
            return self
        if self.task not in UNSLOTH_SETUP_TASKS:
            return self
        if self.task == "sft" and self.modality != "text":
            return self
        message = _unapplied_lora_patterns_message(
            self.training.lora, "unsloth", "the unsloth loader attaches every adapter from"
        )
        if message is not None:
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _validate_save_strategy_is_honoured(self) -> "SoupConfig":
        """#2575 - ``training.save_strategy: epoch`` / ``no`` needs a trainer that writes
        ``checkpoint-N`` through the HF ``Trainer``.

        * ``backend: mlx`` runs its own loops (``mlx_sft`` / ``mlx_dpo`` / ``mlx_grpo``),
          which write a numbered adapter file every ``save_steps`` iterations and have no
          epoch or off setting. Wiring one into three loops that cannot run off Apple
          Silicon is a separate change; until then it is refused rather than ignored.
        * ``task: unlearn`` trains in its own loop and writes only the final model, so
          there is no checkpoint for a strategy to control.
        * TRL's PPO loop does not emit epoch-end callbacks, so only steps and no
          are available for PPO.

        Defined after :meth:`_validate_mlx_task_support`, so a task MLX cannot run is
        refused for that reason first and "use backend: transformers" leads to a config
        that loads. ``steps`` (the default) is always accepted.
        """
        strategy = self.training.save_strategy
        if strategy == "steps":
            return self
        if self.backend == "mlx":
            raise ValueError(
                f"Refused: training.save_strategy={strategy!r} is not implemented on "
                "backend: mlx (the MLX loops write an adapter file every "
                "training.save_steps iterations themselves, with no epoch or off "
                "setting). Remove training.save_strategy, or use backend: transformers."
            )
        if self.task == "unlearn":
            raise ValueError(
                f"Refused: training.save_strategy={strategy!r} has nothing to control on "
                "task: unlearn, which trains in its own loop and writes no checkpoint, "
                "only the final model. Remove training.save_strategy."
            )
        if self.task == "ppo" and strategy == "epoch":
            raise ValueError(
                "Refused: training.save_strategy='epoch' is not implemented on task: ppo "
                "(the PPO trainer does not emit epoch-end callbacks). "
                'Use save_strategy: steps or save_strategy: "no".'
            )
        return self

    @model_validator(mode="after")
    def _validate_uld_compat(self) -> "SoupConfig":
        """v0.70.0 Part B — Universal Logit Distillation gate.

        ``uld_strategy`` is only meaningful when ``task='distill'`` —
        cross-tokenizer distillation has no analogue outside the
        distillation trainer. Rejected on other tasks with a friendly
        message, and on MLX backend with a distinct message.

        Composes with v0.52 distillation task: when set, the
        :class:`uld.ULDConfig` validation fires (top_k cross-validation,
        vocab-size bounds) at config-load.
        """
        tcfg = self.training
        strategy = tcfg.uld_strategy
        top_k = tcfg.uld_top_k
        if strategy is None and top_k is None:
            return self
        if strategy is None:
            # top_k without strategy is a silent no-op footgun.
            raise ValueError(
                "uld_top_k requires uld_strategy to be set"
            )
        if self.task != "distill":
            raise ValueError(
                "uld_strategy / uld_top_k are only valid when "
                f"task='distill'; got task={self.task!r}"
            )
        if self.backend == "mlx":
            raise ValueError(
                "uld_strategy is not supported on backend=mlx in v0.70.0 "
                "(cross-tokenizer distillation is transformers-only)"
            )
        # Cross-check: topk_align requires top_k.
        if strategy == "topk_align" and top_k is None:
            raise ValueError(
                "uld_strategy='topk_align' requires uld_top_k to be set"
            )
        if strategy != "topk_align" and top_k is not None:
            raise ValueError(
                "uld_top_k is only valid when uld_strategy='topk_align'; "
                f"got uld_strategy={strategy!r}"
            )
        return self

    @model_validator(mode="after")
    def _validate_echo_trap_compat(self) -> "SoupConfig":
        """v0.70.0 Part F — echo-trap detector task gate.

        ``echo_trap_enabled`` (and ``echo_trap_halt``) only meaningful
        on RL tasks (grpo / ppo). Setting ``echo_trap_halt`` without
        ``echo_trap_enabled`` is a silent no-op footgun — reject.
        """
        tcfg = self.training
        if (
            not tcfg.echo_trap_enabled
            and not tcfg.echo_trap_halt
            and not tcfg.echo_trap_tokenizer_aware
        ):
            return self
        if not tcfg.echo_trap_enabled and (
            tcfg.echo_trap_halt or tcfg.echo_trap_tokenizer_aware
        ):
            raise ValueError(
                "echo_trap_halt / echo_trap_tokenizer_aware require "
                "echo_trap_enabled=True"
            )
        if self.task not in ("grpo", "ppo"):
            raise ValueError(
                "echo_trap_enabled / echo_trap_halt / "
                "echo_trap_tokenizer_aware are only valid on "
                f"task in {{'grpo', 'ppo'}}; got task={self.task!r}"
            )
        if self.backend == "mlx":
            raise ValueError(
                "echo_trap_enabled is not supported on backend=mlx in "
                "v0.70.0"
            )
        return self

    @model_validator(mode="after")
    def _validate_rl_checkpoint_compat(self) -> "SoupConfig":
        """v0.70.0 Part D — mid-epoch RL checkpoint task gate.

        ``rl_checkpoint_save_every_steps`` is only meaningful on RL
        tasks (grpo / ppo). Non-RL tasks already have HF Trainer's
        per-epoch checkpointing. Rejected on other tasks with a
        friendly message.
        """
        tcfg = self.training
        if tcfg.rl_checkpoint_save_every_steps is None:
            return self
        if self.task not in ("grpo", "ppo"):
            raise ValueError(
                "rl_checkpoint_save_every_steps is only valid on RL tasks "
                f"(grpo / ppo); got task={self.task!r}. Non-RL tasks use "
                "HF Trainer's per-epoch checkpointing already."
            )
        if self.backend == "mlx":
            raise ValueError(
                "rl_checkpoint_save_every_steps is not supported on "
                "backend=mlx in v0.70.0"
            )
        return self

    @model_validator(mode="after")
    def _validate_minillm_compat(self) -> "SoupConfig":
        """v0.70.0 Part C — MiniLLM compatibility gate.

        ``minillm_enabled`` requires ``task='distill'`` on a non-mlx
        backend. Setting any minillm_* tunable without
        ``minillm_enabled=True`` is rejected (silent no-op footgun
        mirroring v0.52 distill / v0.62 grace_codebook policy).

        #692 — ``minillm_enabled`` + offline blend + mix ratio 0
        is the inverse footgun: the teacher is loaded and forwarded, then
        given zero weight. Rejected at parse. Ratio 0 stays legal on the
        on-policy path (student-only sampling, loss still KL(student ||
        teacher)).
        """
        tcfg = self.training
        any_field_set = (
            tcfg.minillm_teacher_mix_ratio != 0.0
            or tcfg.minillm_length_normalize is not True
            or tcfg.minillm_pretrain_anchor_weight != 0.0
            or tcfg.minillm_pretrain_anchor_path is not None
            or tcfg.minillm_on_policy is True
            or tcfg.minillm_rollout_length is not None
        )
        if not tcfg.minillm_enabled and not any_field_set:
            return self
        if not tcfg.minillm_enabled and any_field_set:
            offenders = []
            if tcfg.minillm_teacher_mix_ratio != 0.0:
                offenders.append("minillm_teacher_mix_ratio")
            if tcfg.minillm_length_normalize is not True:
                offenders.append("minillm_length_normalize")
            if tcfg.minillm_pretrain_anchor_weight != 0.0:
                offenders.append("minillm_pretrain_anchor_weight")
            if tcfg.minillm_pretrain_anchor_path is not None:
                offenders.append("minillm_pretrain_anchor_path")
            if tcfg.minillm_on_policy is True:
                offenders.append("minillm_on_policy")
            if tcfg.minillm_rollout_length is not None:
                offenders.append("minillm_rollout_length")
            raise ValueError(
                f"MiniLLM tunables {offenders} require minillm_enabled=True"
            )
        if self.task != "distill":
            raise ValueError(
                "minillm_enabled requires task='distill'; "
                f"got task={self.task!r}"
            )
        if self.backend == "mlx":
            raise ValueError(
                "minillm_enabled is not supported on backend=mlx in v0.70.0"
            )
        # Cross-check: anchor weight + path mutual requirements.
        if (
            tcfg.minillm_pretrain_anchor_weight > 0.0
            and tcfg.minillm_pretrain_anchor_path is None
        ):
            raise ValueError(
                "minillm_pretrain_anchor_weight > 0 requires "
                "minillm_pretrain_anchor_path to be set"
            )
        if (
            tcfg.minillm_pretrain_anchor_weight == 0.0
            and tcfg.minillm_pretrain_anchor_path is not None
        ):
            raise ValueError(
                "minillm_pretrain_anchor_path is set but "
                "minillm_pretrain_anchor_weight is 0 (silent no-op)"
            )
        # v0.71.18 #257 — rollout_length only applies to the on-policy path.
        if tcfg.minillm_rollout_length is not None and not tcfg.minillm_on_policy:
            raise ValueError(
                "minillm_rollout_length requires minillm_on_policy=True "
                "(unused by the offline distribution blend)"
            )
        # #692 — offline blend at mix 0 is KL(student || stopgrad(student)).
        if (
            not tcfg.minillm_on_policy
            and tcfg.minillm_teacher_mix_ratio == 0.0
        ):
            raise ValueError(
                "minillm_enabled with minillm_on_policy=false requires "
                "minillm_teacher_mix_ratio > 0; ratio 0 makes the offline "
                "reverse-KL target the detached student (no teacher signal). "
                "Set minillm_teacher_mix_ratio in (0, 1], or set "
                "minillm_on_policy=true (ratio 0 then means student-only "
                "sampling while the loss stays KL(student || teacher))"
            )
        return self

    @model_validator(mode="after")
    def _validate_reward_hack_compat(self) -> "SoupConfig":
        """v0.70.0 Part A — reward-hacking detector task / backend gate.

        ``reward_hack_detector`` + ``reward_hack_halt`` are only meaningful
        for RL tasks (grpo / ppo). Rejected outside those tasks with a
        friendly message that names the offending fields. MLX backend
        rejected with a distinct message (matches v0.34.0 / v0.50.0
        review-fix policy of distinct error reasons).
        """
        tcfg = self.training
        detector = tcfg.reward_hack_detector
        halt = tcfg.reward_hack_halt
        mitigation = getattr(tcfg, "reward_hack_mitigation", "off")
        # v0.71.26 — footgun: control tunables set while mitigation is off.
        if mitigation == "off":
            offenders = _customized_reward_hack_tunables(tcfg)
            if offenders:
                raise ValueError(
                    f"reward-hack tunables {offenders} require "
                    "reward_hack_mitigation to be set (not 'off')"
                )
        if detector is None and not halt and mitigation == "off":
            return self
        # halt without detector is a silent no-op footgun — reject.
        if detector is None and halt:
            raise ValueError(
                "reward_hack_halt=True requires reward_hack_detector to be set"
            )
        # v0.71.26 — a non-'off' mitigation mode needs the detector as its
        # signal source; setting it without a detector is a silent no-op.
        if mitigation != "off" and detector is None:
            raise ValueError(
                f"reward_hack_mitigation={mitigation!r} requires "
                "reward_hack_detector to be set (the signal source)"
            )
        # v0.71.26 — the task / backend gate runs BEFORE the controller-config
        # checks so a task mismatch surfaces the actionable error (not a
        # numeric-bounds error) — python-review HIGH #3.
        if self.task not in ("grpo", "ppo"):
            raise ValueError(
                "reward_hack_detector / reward_hack_halt / "
                "reward_hack_mitigation are only valid on "
                f"task in {{'grpo', 'ppo'}}; got task={self.task!r}"
            )
        if self.backend == "mlx":
            raise ValueError(
                "reward_hack_detector / reward_hack_mitigation are not "
                "supported on backend=mlx (RL detectors are transformers-only)"
            )
        # Controller config (numeric bounds, signal allowlist, β-schedule
        # mutual exclusion) only when a mode is active.
        if mitigation != "off":
            _validate_reward_hack_controller(tcfg, task=self.task)
        return self

    @model_validator(mode="after")
    def _validate_callback_monitoring_task_compat(self) -> "SoupConfig":
        """#802, #1069 — prm, moe_lora_routing, and unlearn attach no
        SoupTrainerCallback. MLX text SFT implements its own watchdog (#1989),
        but other native tasks do not; MLX has no checkpoint-recovery path or
        VRAM budget for grad_accum_auto_tune. Enabled eval gates require the
        shared callback too (#1811).
        """
        gate = self.training.eval_gate
        if gate is not None and gate.enabled:
            from soup_cli.config.eval_gate_support import eval_gate_refusal

            refusal = eval_gate_refusal(task=self.task, backend=self.backend)
            if refusal is not None:
                raise ValueError(refusal)
        unsupported = ("prm", "moe_lora_routing", "unlearn")
        if self.task in unsupported:
            tcfg = self.training
            if getattr(tcfg, "loss_spike_recovery", False):
                raise ValueError(
                    f"training.loss_spike_recovery is not supported for task={self.task!r} "
                    f"because {self.task!r} does not attach a live training callback"
                )
            if getattr(tcfg, "loss_watchdog", False):
                raise ValueError(
                    f"training.loss_watchdog is not supported for task={self.task!r} "
                    f"because {self.task!r} does not attach a live training callback"
                )
            if getattr(tcfg, "grad_accum_auto_tune", False):
                raise ValueError(
                    f"training.grad_accum_auto_tune is not supported for task={self.task!r} "
                    f"because {self.task!r} does not attach a live training callback"
                )
        if self.backend == "mlx":
            tcfg = self.training
            if getattr(tcfg, "loss_spike_recovery", False):
                raise ValueError(
                    f"training.loss_spike_recovery is not supported for backend={self.backend!r} "
                    "because MLX does not implement checkpoint rollback or recovery hints"
                )
            if getattr(tcfg, "loss_watchdog", False) and (
                self.task != "sft" or self.modality != "text"
            ):
                raise ValueError(
                    f"training.loss_watchdog is not supported for backend={self.backend!r} "
                    "because the native watchdog supports only MLX text SFT"
                )
            if getattr(tcfg, "grad_accum_auto_tune", False):
                raise ValueError(
                    f"training.grad_accum_auto_tune is not supported for backend={self.backend!r} "
                    "because there is no VRAM total to measure pressure against on unified memory"
                )
        return self

    @model_validator(mode="after")
    def _validate_eval_steps_compat(self) -> "SoupConfig":
        """#1223 — refuse a ``training.eval_steps`` nothing would read.

        On MLX only SFT honours it (#1990, in completed optimizer updates);
        three tasks have no evaluation pass at all. Separately, a split of 0 on a
        source that cannot carry its own validation split leaves no rows to
        evaluate. A source that CAN carry one (an HF-hub dataset, a
        pre-tokenized cache) is let through: whether it does is only known at
        load time, and the trainer refuses at setup if no rows arrived.
        """
        from soup_cli.utils.eval_schedule import EVAL_STEPS_UNSUPPORTED_TASKS

        if self.training.eval_steps is None:
            return self
        if self.backend == "mlx" and self.task != "sft":
            # #1990 honours it for MLX SFT. The native preference loops evaluate
            # once per epoch and do not read it yet.
            raise ValueError(
                f"training.eval_steps is not supported for task={self.task!r} on "
                "backend='mlx': only task='sft' honours it there (#1990); the MLX "
                "preference loop evaluates once per epoch"
            )
        reason = EVAL_STEPS_UNSUPPORTED_TASKS.get(self.task)
        if reason is not None:
            raise ValueError(
                f"training.eval_steps is not supported for task={self.task!r} "
                f"because {reason} (#1223)"
            )
        if self.data.val_split == 0 and not _data_may_carry_its_own_validation_split(
            self.data
        ):
            raise ValueError(
                "training.eval_steps is set, but there is nothing to evaluate: "
                "data.val_split is 0 and data.train names no source that carries "
                "its own validation split (an HF-hub dataset or a pre-tokenized "
                "cache). Set data.val_split above 0, or remove training.eval_steps "
                "(#1223)"
            )
        return self

    @model_validator(mode="after")
    def _validate_freeze_is_applied(self) -> "SoupConfig":
        """#1497 — ``freeze_layers`` / ``freeze_ratio`` loaded on every task, but
        only the trainers in :data:`FREEZE_APPLYING_TASKS` freeze anything: on the
        others the run trained every layer without a word. Placed after the #795
        resolver and before the #1357 backend refusal, which stays last.

        #1581 — within those tasks only ``_setup_transformers`` reads them. The MLX
        trainer and the vision, audio, streaming and unsloth setups never do, and
        each of them always attaches an adapter, so those runs trained every
        layer too. Each setting that sends the run there is named, in the order
        ``resolve_trainer`` and ``SFTTrainerWrapper.setup`` check them; the rows
        come from :data:`SFT_PATHS`, the one table of the dispatch, which #1698's
        validator reads too."""
        tcfg = self.training
        fields = [
            f"training.{name}"
            for name in ("freeze_layers", "freeze_ratio")
            if getattr(tcfg, name) is not None
        ]
        if not fields:
            return self
        mlx_full_route = self._mlx_full_finetune_freezes()
        if mlx_full_route and tcfg.lora.r == 0:
            return self
        named = " and ".join(fields)
        verb, keys = ("are", "both keys") if len(fields) > 1 else ("is", "the key")
        if self.task not in FREEZE_APPLYING_TASKS:
            raise ValueError(
                f"{named} {verb} not applied by task={self.task!r}: only task='sft' "
                "(and 'tts', which trains through the SFT trainer) freezes layers, so "
                f"this run would train every layer. Use task: sft, or remove {keys}."
            )
        off_path = [
            (path.setting, path.change)
            for path in SFT_PATHS
            if path.taken(self) and not path.reads & _FREEZE_FIELDS
        ]
        if not off_path:
            return self
        settings = " and ".join(setting for setting, _ in off_path)
        changes = " and ".join(change for _, change in off_path)
        # #3086 T-2: a run that differs from the exemption above only in its LoRA
        # rank is told about the MLX route too, with the quantization that
        # ``_validate_full_finetune`` requires of it.
        route, alternative = (
            (", or in native MLX text SFT with lora.r: 0",
             ", or lora.r: 0 with quantization: none")
            if mlx_full_route else ("", "")
        )
        raise ValueError(
            f"{named} {verb} not applied by task={self.task!r} with {settings}: "
            "layers are frozen only on the text path with backend: transformers and "
            f"no layer streaming{route}, so this run would train every layer. "
            f"Use {changes}{alternative}, or remove {keys}."
        )

    def _mlx_full_finetune_freezes(self) -> bool:
        """Whether the run is on the one MLX route that freezes layers once
        ``training.lora.r`` is 0: native MLX text SFT without layer streaming.

        :meth:`_validate_freeze_is_applied` lets the fields through on this route
        with ``lora.r == 0`` and names the route in its refusal otherwise, so the
        exemption and the message read the same condition (#3086 T-2)."""
        return (
            self.backend == "mlx" and self.task == "sft" and self.modality == "text"
            and not self.training.stream_layers
        )

    @model_validator(mode="after")
    def _validate_sft_path_is_read(self) -> "SoupConfig":
        """#1698: inside ``task: sft``, four settings that load on the task are
        read by only some of its paths.

        ``reasoning_effort`` and ``train_on_eot`` are applied by
        ``data.sft_format.build_format_row``, which only the last dataset branch
        calls; ``use_flash_attn`` and ``use_liger`` are read by
        ``SFTTrainerWrapper._setup_transformers``, which is only the last model
        branch. The vision and audio setups, RAFT, a pre-tokenised cache, the MLX
        trainer and unsloth all loaded the fields and applied none of them. The
        task gates (#983, #1587) already stop every task that never reads them;
        this stops the paths within ``sft`` that do not, from the same table
        :meth:`_validate_freeze_is_applied` uses. Streaming is left out for the
        kernel flags, which #1692 refuses with its own message."""
        if self.task != "sft":
            return self
        taken = [path for path in SFT_PATHS if path.taken(self)]
        if not taken:
            return self
        unread: Dict[tuple[str, ...], List[str]] = {}
        for name in SFT_PATH_FIELDS:
            value = getattr(self.training, name)
            if value is None or value is False:
                continue
            offenders = tuple(
                path.setting
                for path in taken
                if name not in path.reads
                and name not in path.warned
                and name not in path.refused_elsewhere
            )
            if offenders:
                unread.setdefault(offenders, []).append(name)
        if not unread:
            return self
        settings, names = next(iter(unread.items()))
        rows = {path.setting: path for path in taken}
        fields = " and ".join(f"training.{name}" for name in names)
        verb = "is" if len(names) == 1 else "are"
        keys = {1: "the key", 2: "both keys"}.get(len(names), f"the {len(names)} keys")
        changes = " and ".join(rows[setting].change for setting in settings)
        reasons = " and ".join(rows[setting].reason for setting in settings)
        raise ValueError(
            f"{fields} {verb} not applied by task='sft' with "
            f"{' and '.join(settings)}: {reasons}, so this run would ignore "
            f"{'it' if len(names) == 1 else 'them'}. Use {changes}, or remove {keys}."
        )

    @model_validator(mode="after")
    def _validate_rope_scaling_is_applied(self) -> "SoupConfig":
        """#1697 — ``rope_scaling_type`` loaded on every task and path, but only
        the ``_setup_transformers`` of the SFT and pretrain wrappers reads it.
        Everywhere else the run trained on the checkpoint's own RoPE without a
        word. The ``yarn_*`` keys are named with it: they are legal only beside
        ``rope_scaling_type: yarn``, so removing one key alone would be refused
        next. Settings are named in the order ``resolve_trainer`` and the
        wrapper's ``setup`` check them, as in :meth:`_validate_freeze_is_applied`."""
        tcfg = self.training
        if tcfg.rope_scaling_type is None:
            return self
        fields = ["training.rope_scaling_type"] + [
            f"training.{name}"
            for name in ("yarn_factor", "yarn_attn_factor", "yarn_beta_fast", "yarn_beta_slow")
            if getattr(tcfg, name) is not None
        ]
        named = fields[0] if len(fields) == 1 else f"{', '.join(fields[:-1])} and {fields[-1]}"
        verb = "is" if len(fields) == 1 else "are"
        keys = {1: "the key", 2: "both keys"}.get(len(fields), f"the {len(fields)} keys")
        if self.task not in ROPE_SCALING_APPLYING_TASKS:
            raise ValueError(
                f"{named} {verb} not applied by task={self.task!r}: only task='sft', "
                "'tts' and 'pretrain' rescale RoPE, so this run would train on the "
                f"checkpoint's own RoPE. Use one of those tasks, or remove {keys}."
            )
        off_path = []
        # PretrainTrainerWrapper.setup branches on the backend only; sft and tts
        # share SFTTrainerWrapper.setup.
        if self.task != "pretrain":
            if self.backend == "mlx":
                if self.task == "sft" and self.modality == "text":
                    if tcfg.rope_scaling_type != "linear":
                        raise ValueError(
                            f"{named} {verb} not applied on backend='mlx': "
                            "MLX text SFT currently supports rope_scaling_type='linear' only "
                            f"(got {tcfg.rope_scaling_type!r}). Use rope_scaling_type: linear "
                            "and training.quantization: none, or backend: transformers, "
                            f"or remove {keys}."
                        )
                    if tcfg.quantization != "none":
                        raise ValueError(
                            f"{named} with backend='mlx' requires training.quantization='none' "
                            f"(got {tcfg.quantization!r}). Use training.quantization: none, "
                            f"or backend: transformers, or remove {keys}."
                        )
                else:
                    off_path.append(("backend='mlx'", "backend: transformers"))
            if self.modality in ("vision", "audio"):
                off_path.append((f"modality={self.modality!r}", "modality: text"))
            if tcfg.stream_layers:
                off_path.append(("training.stream_layers=true", "stream_layers: false"))
        if self.backend == "unsloth":
            off_path.append(("backend='unsloth'", "backend: transformers"))
        if not off_path:
            return self
        settings = " and ".join(setting for setting, _ in off_path)
        changes = " and ".join(change for _, change in off_path)
        # Only sft has a modality or a streaming setup to leave.
        where = (
            "on the text path with backend: transformers and no layer streaming"
            if self.task == "sft"
            else "with backend: transformers"
        )
        raise ValueError(
            f"{named} {verb} not applied by task={self.task!r} with {settings}: "
            f"RoPE is rescaled only {where}, so this run would train on the "
            f"checkpoint's own RoPE. Use {changes}, or remove {keys}."
        )

    @model_validator(mode="after")
    def _validate_use_mod_is_applied(self) -> "SoupConfig":
        """#1752 — ``use_mod`` loaded on every task, but a router is installed
        only by the LoRA arm of ``SFTTrainerWrapper._setup_transformers`` (which
        ``tts`` reaches through ``super()``) and by
        ``PretrainTrainerWrapper._setup_transformers`` after its LISA/LoRA
        split. Everywhere else the run trained without the router that was
        requested. Placed with the freeze / RoPE route checks, before the
        #1357 backend refusal, which stays last. Combinations an earlier
        validator already rejects keep that error."""
        tcfg = self.training
        if not tcfg.use_mod:
            return self
        if self.task not in MOD_APPLYING_TASKS:
            raise ValueError(
                f"training.use_mod is not applied by task={self.task!r}: only "
                "task='sft', 'tts' and 'pretrain' install a Mixture-of-Depths "
                "router, so this run would train without one. Use one of those "
                "tasks, or set use_mod: false."
            )
        off_path = []
        # PretrainTrainerWrapper.setup branches on the backend only and applies
        # MoD after the LISA/LoRA split, so LISA is included and SFT's modality,
        # streaming and parameter-selection gates are not. sft and tts share
        # SFTTrainerWrapper.setup, which reaches the call only on the resident
        # LoRA arm. Settings are named in the order resolve_trainer and that
        # setup check them, then the LoRA-arm chain inside _setup_transformers.
        if self.task == "pretrain":
            if self.backend == "unsloth":
                off_path.append(("backend='unsloth'", "backend: transformers"))
            where = "on backend: transformers, including a LISA run"
        else:
            if self.backend == "mlx":
                off_path.append(("backend='mlx'", "backend: transformers"))
            if self.modality in ("vision", "audio"):
                off_path.append((f"modality={self.modality!r}", "modality: text"))
            if tcfg.stream_layers:
                off_path.append(("training.stream_layers=true", "stream_layers: false"))
            if self.backend == "unsloth":
                off_path.append(("backend='unsloth'", "backend: transformers"))
            if tcfg.unfrozen_parameters:
                off_path.append(("training.unfrozen_parameters", "unfrozen_parameters: null"))
            if tcfg.lisa_enabled:
                off_path.append(("training.lisa_enabled=true", "lisa_enabled: false"))
            if tcfg.lora.r == 0:
                off_path.append(("training.lora.r=0", "lora.r >= 1"))
            where = (
                "on the resident text LoRA path with backend: transformers, "
                "no layer streaming, lora.r >= 1, and neither LISA nor Spectrum"
                if self.task == "sft"
                else (
                    "on the transformers LoRA path tts reaches through the SFT "
                    "trainer (lora.r >= 1, not unsloth)"
                )
            )
        if not off_path:
            return self
        settings = " and ".join(setting for setting, _ in off_path)
        changes = " and ".join(change for _, change in off_path)
        raise ValueError(
            f"training.use_mod is not applied by task={self.task!r} with {settings}: "
            f"a Mixture-of-Depths router is installed only {where}, so this run "
            "would train without one. "
            f"Use {changes}, or set use_mod: false."
        )

    @model_validator(mode="after")
    def _reject_resident_kimi_k2(self) -> "SoupConfig":
        """Resident K2 remote code cannot import or train on the supported 5.x stack.

        #2104 task 2: Kimi-K2-Base / -Instruct are admitted on sft/grpo (the resident
        route); every other task, and Thinking / 0905 for all tasks, stays refused.
        Review round 2: the admission holds only at ``training.quantization: none``
        (the resident route loads bf16 only); any other quantization is refused here,
        at config validation, instead of failing inside the model loader.
        """
        from soup_cli.utils.kimi import (
            _ResidentKimiK2QuantizationRefusal,
            resident_kimi_k2_refusal,
        )

        reason = resident_kimi_k2_refusal(
            self.base, backend=self.backend, hub=self.training.hub,
            stream_layers=self.training.stream_layers, task=self.task,
            modality=self.modality, quantization=self.training.quantization,
        )
        if reason is not None:
            if isinstance(reason, _ResidentKimiK2QuantizationRefusal):
                raise ValueError(str(reason))
            raise ValueError(
                f"{reason} base={self.base}. Its remote code uses removed APIs "
                "and an inference-only MoE training path. Choose a compatible base."
            )
        return self

    @model_validator(mode="after")
    def _validate_unsloth_sft_modality(self) -> "SoupConfig":
        """#1186: multimodal SFT setup does not use the requested Unsloth backend."""
        if self.task == "sft" and self.backend == "unsloth" and self.modality != "text":
            raise ValueError(
                "task='sft' with backend='unsloth' requires modality='text': "
                "the vision and audio setup paths load through transformers and "
                f"do not use Unsloth; got modality={self.modality!r}. "
                "Use backend: transformers for multimodal SFT."
            )
        return self

    @model_validator(mode="after")
    def _validate_frozen_prefix_cache(self) -> "SoupConfig":
        """``training.frozen_prefix_cache`` runs only where its frozen prefix is real.

        The cache holds the output of the bottom layers, so it needs a freeze
        plan to say where they end, a LoRA adapter (not full fine-tuning) to keep
        them frozen, and a forward pass that nothing else rewrites. The backend,
        modality and layer-streaming gates for the resident freeze fields run
        first in :meth:`_validate_freeze_is_applied`.
        """
        tcfg = self.training
        if tcfg.frozen_prefix_cache_gib is not None and not (
            tcfg.frozen_prefix_cache and tcfg.stream_layers
        ):
            raise ValueError(
                "training.frozen_prefix_cache_gib requires training.frozen_prefix_cache=true "
                "and training.stream_layers=true."
            )
        if not tcfg.frozen_prefix_cache:
            return self
        if self.task != "sft":
            raise ValueError(
                "training.frozen_prefix_cache requires task='sft'; "
                f"got task={self.task!r}."
            )
        if tcfg.stream_layers:
            if tcfg.lora_layers is None:
                raise ValueError(
                    "training.frozen_prefix_cache with training.stream_layers requires "
                    "training.lora_layers."
                )
            if tcfg.lora_layers.method == "lisa":
                raise ValueError(
                    "training.frozen_prefix_cache does not support "
                    "training.lora_layers.method='lisa': the trainable layers change."
                )
            if tcfg.lora.dropout:
                raise ValueError(
                    "training.frozen_prefix_cache with training.stream_layers requires "
                    "training.lora.dropout=0."
                )
            if tcfg.prefix_tree:
                raise ValueError(
                    "training.frozen_prefix_cache with training.stream_layers does not "
                    "support training.prefix_tree."
                )
        elif tcfg.freeze_layers is None and tcfg.freeze_ratio is None:
            raise ValueError(
                "training.frozen_prefix_cache requires training.freeze_layers or "
                "training.freeze_ratio: the cache holds the output of the frozen "
                "bottom layers, so it needs to know where they end."
            )
        if tcfg.lora.r < 1:
            raise ValueError(
                "training.frozen_prefix_cache requires training.lora.r >= 1: full "
                "fine-tuning (r=0) trains the embeddings and every layer, so no "
                "prefix stays frozen."
            )
        if tcfg.packing or tcfg.multipack:
            raise ValueError(
                "training.frozen_prefix_cache does not support training.packing or "
                "training.multipack: a packed batch differs every epoch."
            )
        if not tcfg.stream_layers and tcfg.gradient_checkpointing is not False:
            raise ValueError(
                "training.frozen_prefix_cache requires training.gradient_checkpointing=false."
            )
        if tcfg.neftune_alpha is not None:
            raise ValueError(
                "training.frozen_prefix_cache cannot be combined with "
                "training.neftune_alpha: NEFTune adds fresh noise to the embeddings "
                "on every step, so the cache would keep the first epoch's noise for "
                "all later epochs. Remove one of them."
            )
        if not tcfg.stream_layers and tcfg.batch_size != 1 and not (
            tcfg.curriculum and tcfg.curriculum_metric == "length"
        ):
            raise ValueError(
                "training.frozen_prefix_cache with training.batch_size above 1 (or "
                "'auto') needs a fixed data order: the cache is keyed per batch, and "
                "a shuffled order makes every batch new, so it would only write. Set "
                "training.batch_size: 1, or turn on training.curriculum with "
                "training.curriculum_metric: length, which reads the rows in a fixed "
                "order."
            )
        if tcfg.lora.use_vera:
            raise ValueError(
                "training.frozen_prefix_cache does not support training.lora.use_vera."
            )
        if tcfg.lora.target_parameters is not None:
            raise ValueError(
                "training.frozen_prefix_cache does not support "
                "training.lora.target_parameters."
            )
        return self

    @model_validator(mode="after")
    def _validate_unsloth_has_a_setup(self) -> "SoupConfig":
        """#1357 — ``backend: unsloth`` on a task outside
        :data:`UNSLOTH_SETUP_TASKS` was accepted and never applied: that trainer
        picks its load path by task alone and trains on plain transformers.
        Last in the class, so ``distill``, ``asr`` and ``online_dpo`` keep their
        own, earlier refusals."""
        if self.backend != "unsloth" or self.task in UNSLOTH_SETUP_TASKS:
            return self
        raise ValueError(
            f"backend='unsloth' is not applied by task={self.task!r}: that trainer has "
            "no unsloth setup and would train on plain transformers. Use backend: "
            f"transformers{_unsloth_flag_clause(self.training)}."
        )


# --- Built-in templates ---

# DEPRECATED (v0.39.0 Part E) — these inline templates are kept for back-compat.
# The canonical source is `soup_cli/templates/*.yaml` with `manifest.json`.
# Both sources are asserted equal in tests/test_templates_yaml.py — when editing
# a template, update both. It is kept until external consumers have migrated
# to the YAML registry.
TEMPLATES: dict[str, str] = {
    "chat": """# Soup template: Chat Assistant
# Fine-tune a model for conversational chat

base: meta-llama/Llama-3.1-8B-Instruct
task: sft
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/train.jsonl
  format: alpaca
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 2e-5
  batch_size: auto
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    "code": """# Soup template: Code Model
# Fine-tune a model for code generation / completion

base: codellama/CodeLlama-7b-Instruct-hf
task: sft
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/code_train.jsonl
  format: alpaca
  val_split: 0.1
  max_length: 4096

training:
  epochs: 2
  lr: 1e-5
  batch_size: auto
  lora:
    r: 128
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    "reasoning": """# Soup template: Reasoning / GRPO
# Fine-tune a model for chain-of-thought reasoning with GRPO

base: meta-llama/Llama-3.1-8B-Instruct
task: grpo
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/reasoning_train.jsonl
  format: sharegpt
  val_split: 0.1
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    "vision": """# Soup template: Vision / Multimodal
# Fine-tune a vision-language model for image understanding

base: meta-llama/Llama-3.2-11B-Vision-Instruct
task: sft
modality: vision
backend: transformers  # The vision SFT path does not use Unsloth.

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    "medical": """# Soup template: Medical / Domain Expert
# Fine-tune a model with domain-specific knowledge

base: meta-llama/Llama-3.1-8B-Instruct
task: sft
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/medical_train.jsonl
  format: alpaca
  val_split: 0.15
  max_length: 2048

training:
  epochs: 5
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 128
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    "kto": """# Soup template: KTO (Kahneman-Tversky Optimization)
# Align a model using unpaired preference data (no need for chosen+rejected pairs)
#
# Data format (JSONL):
#   {"prompt": "What is 2+2?", "completion": "4", "label": true}
#   {"prompt": "What is 2+2?", "completion": "Fish", "label": false}

base: meta-llama/Llama-3.1-8B-Instruct
task: kto
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/kto_train.jsonl
  format: kto
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit
  kto_beta: 0.1

output: ./output
""",
    "orpo": """# Soup template: ORPO (Odds Ratio Preference Optimization)
# Align a model without a reference model — simpler than DPO
#
# Data format (JSONL):
#   {"prompt": "What is 2+2?", "chosen": "4", "rejected": "Fish"}

base: meta-llama/Llama-3.1-8B-Instruct
task: orpo
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/preference_train.jsonl
  format: dpo
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit
  orpo_beta: 0.1

output: ./output
""",
    "bco": """# Soup template: BCO (Binary Classifier Optimization)
# Preference alignment via binary classification of chosen vs rejected.
#
# Data format (JSONL) — same as DPO:
#   {"prompt": "What is 2+2?", "chosen": "4", "rejected": "Fish"}

base: meta-llama/Llama-3.1-8B-Instruct
task: bco
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/preference_train.jsonl
  format: dpo
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  bco_beta: 0.1

output: ./output
""",
    "simpo": """# Soup template: SimPO (Simple Preference Optimization)
# Reference-free preference alignment with length-normalized rewards
#
# Data format (JSONL):
#   {"prompt": "What is 2+2?", "chosen": "4", "rejected": "Fish"}

base: meta-llama/Llama-3.1-8B-Instruct
task: simpo
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/preference_train.jsonl
  format: dpo
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit
  simpo_gamma: 0.5
  cpo_alpha: 1.0

output: ./output
""",
    "ipo": """# Soup template: IPO (Identity Preference Optimization)
# A theoretically grounded variant of DPO with stronger regularization
#
# Data format (JSONL):
#   {"prompt": "What is 2+2?", "chosen": "4", "rejected": "Fish"}

base: meta-llama/Llama-3.1-8B-Instruct
task: ipo
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/preference_train.jsonl
  format: dpo
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  ipo_tau: 0.1

output: ./output
""",
    "pretrain": """# Soup template: Continued Pre-training
# Continue pre-training a model on raw text data (domain adaptation)
#
# Data format (JSONL):
#   {"text": "Your raw text document here..."}
#
# Or plain .txt files (one document per line or entire file as one document).

base: meta-llama/Llama-3.1-8B
task: pretrain
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/corpus.jsonl
  format: plaintext
  val_split: 0.05
  max_length: 4096

training:
  epochs: 1
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output_pretrain
""",
    "moe": """# Soup template: MoE (Mixture of Experts) Fine-tuning
# Fine-tune a Mixture of Experts model with ScatterMoE LoRA
#
# Supported MoE models: Qwen3-30B-A3B, Mixtral-8x7B, DeepSeek-V3, etc.

base: Qwen/Qwen3-30B-A3B
task: sft
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/train.jsonl
  format: alpaca
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 64
    alpha: 16
    target_modules: auto
    # peft adapts fused expert parameters through a ParamWrapper, which refuses a
    # non-zero dropout, so moe_lora: true and the 0.05 default cannot both hold
    # (#798). Every shipped MoE recipe pins this line for the same reason.
    dropout: 0.0
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    "longcontext": """# Soup template: Long-Context Fine-tuning (128k+)
# Extend model context window for long-document understanding
#
# Uses RoPE scaling + gradient checkpointing + FlashAttention for 128k tokens.
# Optionally enable Liger Kernel for additional memory savings.
#
# The VRAM pre-flight prices the full logits over a 128k-token sequence, which is far
# more than one card holds. This model is outside the range that estimate was fitted
# on, so it prints that figure as a warning and launches anyway, unless its weights and
# training state (adapters, gradients, optimizer) alone do not fit the card.
# To avoid building the full logits, uncomment use_liger below (pip install
# "soup-cli[liger]"); the pre-flight still warns, as it cannot know the fused loss applies.

base: meta-llama/Llama-3.1-8B-Instruct
task: sft

data:
  train: ./data/long_context_train.jsonl
  format: alpaca
  val_split: 0.05
  max_length: 131072

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  rope_scaling_type: dynamic
  use_flash_attn: true
  # use_liger: true       # pip install "soup-cli[liger]" for fused ops
  # use_ring_attention: true  # Refused (#2044): use rope_scaling_type instead

output: ./output_longctx
""",
    "embedding": """# Soup template: Embedding Model Fine-tuning
# Fine-tune a sentence embedding model (BGE, E5, GTE, etc.)
#
# Data format (JSONL) — contrastive pairs:
#   {"anchor": "What is Python?", "positive": "Python is a programming language."}
#
# Data format (JSONL) — triplets:
#   {"anchor": "query", "positive": "relevant doc", "negative": "unrelated doc"}

base: BAAI/bge-base-en-v1.5
task: embedding
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/embedding_train.jsonl
  format: embedding
  val_split: 0.1
  max_length: 512

training:
  epochs: 3
  lr: 2e-5
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: none
  embedding_loss: contrastive
  embedding_margin: 0.5
  embedding_pooling: mean

output: ./output_embedding
""",
    "audio": """# Soup template: Audio / Speech
# Fine-tune an audio-language model for speech understanding
#
# Supported models: Qwen2-Audio, Whisper (via transformers)
#
# Data format (JSONL):
#   {"audio": "path/to/audio.wav", "messages": [
#     {"role": "user", "content": "Transcribe."},
#     {"role": "assistant", "content": "Hello world."}]}

base: Qwen/Qwen2-Audio-7B-Instruct
task: sft
modality: audio
backend: transformers  # The audio SFT path does not use Unsloth.

data:
  train: ./data/audio_train.jsonl
  format: audio
  audio_dir: ./data/audio
  val_split: 0.1
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output_audio
""",
    "tool-calling": """# Soup template: Tool-Calling / Agentic Fine-tuning
# Fine-tune a model to call tools / functions correctly
#
# Data format (JSONL):
#   {
#     "messages": [{"role": "user", "content": "What's the weather in Tokyo?"}],
#     "tools": [{"type": "function", "function": {
#       "name": "get_weather",
#       "description": "Get current weather for a city",
#       "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
#     }}],
#     "tool_calls": [{"function": {
#       "name": "get_weather",
#       "arguments": "{\\"city\\": \\"Tokyo\\"}"
#     }}]
#   }

base: meta-llama/Llama-3.1-8B-Instruct
task: sft
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/tool_calling_train.jsonl
  format: tool-calling
  val_split: 0.1
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    "rlhf": """# Soup template: Full RLHF Pipeline (SFT + Reward Model + PPO)
# Three-stage training: 1) SFT warmup, 2) Reward model, 3) PPO alignment
#
# Usage:
#   Step 1: soup train --config soup_sft.yaml       # SFT warmup
#   Step 2: soup train --config soup_rm.yaml         # Train reward model
#   Step 3: soup train --config soup_ppo.yaml        # PPO with reward model
#
# This template generates the PPO config (step 3).
# For steps 1-2, use: soup init --template chat (SFT) and edit task to reward_model.

base: meta-llama/Llama-3.1-8B-Instruct
task: ppo
# backend: unsloth  # 2-5x faster, pip install "soup-cli[fast]"

data:
  train: ./data/prompts.jsonl
  format: chatml
  val_split: 0.1
  max_length: 2048

training:
  epochs: 1
  lr: 1e-6
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 64
    alpha: 16
    target_modules: auto
  quantization: 4bit
  reward_model: ./output_rm
  ppo_epochs: 4
  ppo_clip_ratio: 0.2
  ppo_kl_penalty: 0.05

output: ./output_ppo
""",
}
