"""soup ship — the SHIP / DON'T-SHIP verdict (v0.71.25).

Top-level CLI command (NOT a sub-group) — operators type::

    soup ship --base <m> --adapter <lora> --task-eval tasks.jsonl
    soup ship --base <m> --base-adapter <prod-lora> --adapter <new-lora> --task-eval t.jsonl
    soup ship ... --gate loop-v2 --corrections c.jsonl --held-out h.jsonl   # the loop's gate
    soup ship --evidence ev.json            # offline, pre-computed scores
    soup ship ... --output verdict.json
    soup ship ... --config soup.yaml        # read eval.ship defaults + bind provenance
    soup ship ... --emit-evidence ev.json   # re-serialise scores as replayable input
    soup ship --evidence ev.json --push owner/repo#42   # verdict as a PR comment

After fine-tuning, answer ONE question: did the model get better, or did I
break it? The decision fuses two legs (task win + catastrophic-forgetting
guard) into a single binary verdict — see ``utils/ship_verdict.py`` for the
moat (``decide_ship``).

Exit codes so CI can gate on the result:
**0 = SHIP, 2 = DON'T SHIP, 3 = usage/validation error, 1 = runtime error**.
Usage errors moved off ``2`` in v0.71.38 — a typo'd flag was previously
indistinguishable from a caught regression (both exited ``2``); ``3`` mirrors
the unified taxonomy (EXIT_USAGE_ERROR = 3, EXIT_GATE_FAILED = 2). Offline
``--evidence`` read/parse errors exit ``3``.

Leg 1 (task win) modes: ``metric`` (reuses ``eval/custom.run_eval`` accuracy),
``judge_score`` (reuses ``eval/judge.JudgeEvaluator``), ``pairwise`` (true
judge win-rate, v0.71.31) and ``reward`` (a reward function scores each generated answer, a
float in [0, 1], and the mean decides; ``--reward-fn``, a ``.py`` file is EXECUTED). Leg 2
(general suite) defaults to the bundled offline suite (``eval/gate_suites`` — MCQ/arithmetic +
tool-call/JSON/safety, scored by the pure diagnose/custom scorers, v0.71.38);
``--general-suite`` with any non-bundled name routes through the existing lm-eval runner.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
import stat
from dataclasses import dataclass, field, replace
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    NoReturn,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

import typer
from rich.console import Console
from rich.markup import escape

from soup_cli import __version__
from soup_cli.eval.judge_templates import JUDGE_MODE_PREFERENCE, JUDGE_MODE_REFERENCE
from soup_cli.utils.config_bounds import has_control_character
from soup_cli.utils.exit_codes import (
    EXIT_GATE_FAILED as _EXIT_DONT_SHIP,
)
from soup_cli.utils.exit_codes import (
    EXIT_RUNTIME_ERROR as _EXIT_RUNTIME,
)
from soup_cli.utils.exit_codes import (
    EXIT_USAGE_ERROR as _EXIT_USAGE,
)
from soup_cli.utils.exit_codes import (
    GateGroup,
)
from soup_cli.utils.paths import (
    atomic_write_text,
    enforce_under_cwd_and_no_symlink,
    ensure_distinct_paths,
    is_network_or_device_path,
    open_no_follow,
    quote_path,
)
from soup_cli.utils.ship_loop_gate import (
    ANSWER_MAX_NEW_TOKENS,
    GATE_LOOP_V2,
    GATES,
    GateInputError,
    GateInputs,
    GateProgress,
    check_corrections,
    check_held_out,
    parse_corrections,
    parse_held_out,
    unmeasured_loop_gate,
)
from soup_cli.utils.ship_progress import group, jsonl_command
from soup_cli.utils.ship_task_rows import (
    build_task_rows,
    ensure_replaceable,
    task_rows_path,
    write_task_rows,
)

if TYPE_CHECKING:  # pydantic models — import for typing only (no eager cost)
    from soup_cli.config.schema import ShipConfig, SoupConfig
    from soup_cli.eval.custom import EvalResults
from soup_cli.utils.ship_verdict import (
    DECISION_DONT_SHIP,
    DECISION_SHIP,
    DEFAULT_FORGETTING_THRESHOLD,
    FAILED_ADAPTER_NOOP,
    JUDGE_TASK_MODES,
    MAX_NOISE_FLOOR_RUNS,
    MIN_NOISE_FLOOR_RUNS,
    MODE_REWARD,
    NUMERICS_FAMILY_FULL,
    REWARD_FN_MAX_CHARS,
    TASK_AXIS,
    TASK_MODES,
    AdapterChange,
    LegScore,
    NoiseFloor,
    RewardSpec,
    ShipVerdict,
    TaskDetail,
    TaskWin,
    apply_loop_gate,
    build_judged,
    build_task_detail,
    build_task_win,
    build_truncation,
    compute_benchmark_deltas,
    compute_noise_floor,
    decide_ship,
    decimal_mean,
    floor_exceeds_threshold,
    for_terminal,
    numerics_family,
    parse_numerics,
    render_ship_panel,
    verdict_from_evidence,
    verdict_to_dict,
    verdict_to_evidence,
)

console = Console()

_T = TypeVar("_T")

app = typer.Typer(cls=GateGroup, no_args_is_help=False)

# 16 MiB cap on evidence JSON (mirrors `soup diagnose` — prevents a
# multi-GB / symlink-pointed file from OOMing at json.load time).
_MAX_EVIDENCE_BYTES = 16 * 1024 * 1024

# 4 MiB cap on a soup.yaml passed via --config (configs are small).
_MAX_CONFIG_BYTES = 4 * 1024 * 1024

# 16 MiB cap on a --corrections / --held-out JSONL (at most MAX_ROWS rows of bounded text).
_MAX_GATE_FILE_BYTES = 16 * 1024 * 1024

# 8 GiB cap on the training file we fingerprint for provenance.data_sha
# (best-effort — skipped above this, never fatal).
_MAX_DATA_SHA_BYTES = 8 * 1024 * 1024 * 1024

# A canonical hex SHA-256 digest — used to sanity-check the config_sha we read
# out of an untrusted evidence file before echoing it in an error message (a
# raw value could smuggle terminal ESC bytes past rich.markup.escape).
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# lm-eval override defaults (kept minimal; the override is for users who
# already run lm-eval — they can tune via a future flag if needed).
_LM_EVAL_BATCH_SIZE = 1

# Bounds on the leg-2 general suite (DoS / input-hygiene guards).
_MAX_SUITE_BENCHMARKS = 50
_MAX_BENCHMARK_NAME_CHARS = 256


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _fail(message: str, code: int) -> NoReturn:
    """Print a friendly red error and raise ``typer.Exit(code)``."""
    console.print(f"[red]Error:[/] {escape(for_terminal(message))}")
    raise typer.Exit(code=code)


def _validate_threshold_flag(value: float) -> float:
    # Fast-fail a bad flag with a usage error (exit 3) here; the engine's own
    # _validate_threshold raises ValueError (-> exit 1 runtime), which is the
    # wrong exit code for a CLI typo. Intentional, narrow duplication.
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        _fail("--forgetting-threshold must be a number", _EXIT_USAGE)
    fvalue = float(value)
    # NaN fails both comparisons -> rejected.
    if not (0.0 <= fvalue <= 1.0):
        _fail("--forgetting-threshold must be in [0.0, 1.0]", _EXIT_USAGE)
    return fvalue


def _validate_noise_floor_flag(value: Optional[int]) -> Optional[int]:
    """``--noise-floor N`` — repeats of the BASE run, or ``None`` when unset.

    Bounded below because a floor is a spread and one sample has none, and
    above because every repeat is a full pass over the base model.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("--noise-floor must be an integer", _EXIT_USAGE)
    if not (MIN_NOISE_FLOOR_RUNS <= value <= MAX_NOISE_FLOOR_RUNS):
        _fail(
            f"--noise-floor must be in "
            f"[{MIN_NOISE_FLOOR_RUNS}, {MAX_NOISE_FLOOR_RUNS}]; got {value}",
            _EXIT_USAGE,
        )
    return value


def _screen_adapter_weights(path: str, flag: str) -> None:
    """Refuse an adapter directory holding pickle-format weights, before PEFT reads it.

    A ``.bin`` / ``.pt`` / ``.pth`` / ``.pkl`` / ``.pickle`` / ``.ckpt`` weight file (or a
    ``.safetensors`` file that is really a pickle or zip) runs code when it is loaded.
    Only that is refused: a safetensors file that is unreadable, truncated or has a bad
    header is not a code-execution vector, and ``soup ship`` keeps warning about it and
    carrying on (``_adapter_is_noop``).
    """
    from soup_cli.utils.strict_safetensors import assert_no_pickle_top_level_weights

    try:
        assert_no_pickle_top_level_weights(path)
    except ValueError as exc:
        _fail(f"{flag} {path}: {exc}", _EXIT_USAGE)


def _validate_base_adapter(
    base_adapter: str,
    *,
    adapter: Optional[str],
    base_only_flags: Mapping[str, bool],
    suite_names: Optional[List[str]] = None,
) -> None:
    """Refuse every ``--base-adapter`` combination whose meaning would be wrong (exit 3).

    ``--base-adapter`` makes the BEFORE side ``base + adapter`` (the version in
    production) for a live run against ``base + --adapter``. Everything that
    describes the base model alone, or scores it through a path that cannot load an
    adapter, would silently compare against the wrong "before":

    * ``--evidence`` / ``--require-provenance`` / ``--emit-evidence`` / ``--baseline``
      carry or store the scores of the bare base (``base_only_flags``);
    * a non-bundled benchmark goes through lm-eval, which would score the bare base;
    * without ``--adapter`` there is no second adapter to compare (``--tuned`` is a
      separate model, not ``base + adapter``);
    * the same path on both sides compares an adapter with itself.

    Called from ``ship()`` first (the flags that never reach ``_verdict_live``, and a
    ``--base-adapter`` with no live run at all) and again from ``_verdict_live`` with the
    baseline and suite it sees, which ``--config`` may have filled in. ``_verdict_live``
    is also reachable without ``ship()``.
    """
    for flag, given in base_only_flags.items():
        if given:
            _fail(
                f"--base-adapter cannot be used with {flag}: {flag} describes the base "
                "model alone, but --base-adapter makes the before side base + adapter "
                "(live run only)",
                _EXIT_USAGE,
            )
    if not adapter:
        _fail(
            "--base-adapter needs --adapter (it compares two adapters on one base "
            "model; it cannot be used with --tuned or alone)",
            _EXIT_USAGE,
        )
    if suite_names:
        from soup_cli.eval.gate_suites import is_bundled_suite

        lm_eval_names = sorted({name for name in suite_names if not is_bundled_suite(name)})
        if lm_eval_names:
            shown = ", ".join(lm_eval_names[:5]) + (" ..." if len(lm_eval_names) > 5 else "")
            _fail(
                f"--base-adapter cannot score non-bundled benchmark(s) {shown}: lm-eval "
                "would run on the bare base model, not base + adapter. Name only bundled "
                "suites in --general-suite",
                _EXIT_USAGE,
            )
    if not os.path.isdir(base_adapter):
        _fail(
            f"--base-adapter must be an existing directory; got '{base_adapter}'",
            _EXIT_USAGE,
        )
    if os.path.realpath(base_adapter) == os.path.realpath(adapter):
        _fail(
            "--base-adapter and --adapter are the same path; the comparison would be "
            "an adapter against itself",
            _EXIT_USAGE,
        )
    _screen_adapter_weights(base_adapter, "--base-adapter")
    if os.path.isdir(adapter):
        _screen_adapter_weights(adapter, "--adapter")


def _parse_chat_template_kwargs(value: Optional[str]) -> Optional[dict]:
    if value is None:
        return None
    from soup_cli.utils.live_eval import validate_chat_template_kwargs

    def reject_constant(constant: str) -> NoReturn:
        raise ValueError(f"non-finite JSON constant {constant}")

    try:
        options = json.loads(value, parse_constant=reject_constant)
        if not isinstance(options, dict):
            raise ValueError("expected a JSON object")
        return validate_chat_template_kwargs(options)
    except (ValueError, TypeError, RecursionError) as exc:
        _fail(f"--chat-template-kwargs: {exc}", _EXIT_USAGE)


def _validate_task_mode_flag(task_mode: str) -> None:
    # All three modes (metric / judge_score / pairwise) ship as of v0.71.31, so
    # SUPPORTED_TASK_MODES == TASK_MODES and the old "pairwise reserved" gate is
    # gone (it was dead code).
    if task_mode not in TASK_MODES:
        _fail(
            f"--task-mode must be one of {', '.join(TASK_MODES)}; got {task_mode!r}",
            _EXIT_USAGE,
        )


def _validate_judge_model_url(url: str) -> None:
    """SSRF guard for --judge-model: urlparse hostname check (not startswith).

    Blocks the ``http://localhost.attacker.com`` prefix-bypass that a bare
    ``startswith("http://localhost")`` check would allow through, and refuses a
    private / link-local / reserved IP literal as a usage error before any
    measurement runs.
    """
    from soup_cli.utils.net_guard import LOOPBACK_HOSTS, refuse_private_ip_literal
    from soup_cli.utils.redaction import parse_url_with_safe_error, url_without_userinfo

    parsed = parse_url_with_safe_error(url, label="judge_model")
    if parsed.scheme == "ollama":
        return
    if parsed.scheme == "https":
        try:
            refuse_private_ip_literal(parsed.hostname, label="--judge-model")
        except ValueError as exc:
            _fail(str(exc), _EXIT_USAGE)
        return
    if parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS:
        return
    _fail(
        f"--judge-model {url_without_userinfo(url)!r} uses a disallowed scheme/host; "
        "use ollama://, https://, or http://localhost",
        _EXIT_USAGE,
    )


def _reject_lm_eval_injection(value: str, field: str) -> None:
    """Block ',' / '=' in an lm-eval model id (model_args injection guard).

    lm-eval parses ``model_args`` as comma-separated ``key=value`` pairs, so an
    adapter path like ``lora,trust_remote_code=True`` would otherwise smuggle
    extra args (e.g. remote-code execution) into the harness.
    """
    if "," in value or "=" in value:
        raise ValueError(
            f"{field} must not contain ',' or '=' "
            f"(lm-eval model_args injection guard): {value!r}"
        )


# ---------------------------------------------------------------------------
# --config — read leg-1/leg-2 defaults from a committed soup.yaml (v0.71.39)
# ---------------------------------------------------------------------------

def _safe_read_text(path: str, field: str, max_bytes: int) -> str:
    """O_NOFOLLOW + fstat-capped read of a cwd-contained file.

    Shared TOCTOU-safe reader (mirrors v0.71.22 ``load_audio_mono``): opens with
    ``O_NOFOLLOW`` where available and fstats the open fd, so a symlink swapped
    in after the containment check cannot redirect the read. Raises ``ValueError``
    (incl. via ``enforce_under_cwd_and_no_symlink``) on any failure; callers map
    it to the right exit code.
    """
    enforce_under_cwd_and_no_symlink(path, field)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{field} unreadable: {type(exc).__name__}") from exc
    with os.fdopen(fd, "r", encoding="utf-8-sig") as handle:
        if os.fstat(handle.fileno()).st_size > max_bytes:
            raise ValueError(f"{field} exceeds {max_bytes} bytes")
        return handle.read()


def _parse_ship_config(path: str) -> "Tuple[SoupConfig, Optional[ShipConfig]]":
    """Load a soup.yaml and return ``(SoupConfig, ShipConfig | None)``.

    A read / parse / validation failure is a USAGE error (exit 3), mirroring
    ``soup plan`` / ``soup env check``.
    """
    import yaml

    from soup_cli.config.loader import load_config_from_string

    try:
        text = _safe_read_text(path, "--config path", _MAX_CONFIG_BYTES)
        cfg = load_config_from_string(text, max_bytes=_MAX_CONFIG_BYTES)
    except (ValueError, TypeError, yaml.YAMLError) as exc:
        _fail(f"--config: {exc}", _EXIT_USAGE)
    ship_cfg = cfg.eval.ship if cfg.eval is not None else None
    return cfg, ship_cfg


def _config_sha_of(cfg: "SoupConfig") -> str:
    """Canonical (order/whitespace-insensitive) SHA-256 of the training recipe.

    Semantic, not textual: a reformatted soup.yaml keeps the same sha but a real
    recipe change does not. Cheap — hashes only the config dict, never the data
    file (that's the ``data_sha`` in the full provenance).

    The gate's own read-time policy (``eval.ship`` — threshold / suite / judge)
    is EXCLUDED: it is applied at verdict time, not training time, so loosening
    ``forgetting_threshold`` must NOT invalidate evidence about an unchanged
    model (the staleness gate fingerprints the recipe, not the gate config).

    ``training.rewind_log`` is excluded on the same criterion: it decides whether
    the run writes ``rewind.jsonl`` beside the model, not what the model becomes.
    Measured on a CUDA run in the #1018 review, toggling it left ``train_loss``
    bit-identical while moving this sha, which would have invalidated evidence
    about a model that had not changed.
    """
    from soup_cli.registry.hashing import hash_config

    return hash_config(
        cfg.model_dump(
            mode="json", exclude={"eval": {"ship"}, "training": {"rewind_log"}}
        )
    )


def _safe_hash_file(path: str, max_bytes: int) -> Optional[str]:
    """SHA-256 of a cwd-local file via an O_NOFOLLOW fd (TOCTOU + size capped).

    ``data.train`` comes from a parsed ``--config`` YAML, so it must not follow a
    symlink out of the tree or stream an unbounded file. This mirrors
    ``_safe_read_text`` but hashes bytes and is best-effort — returns ``None``
    (never raises) for an absent / oversized / unreadable / out-of-cwd path,
    because ``data_sha`` is informational provenance, not a hard requirement.
    """
    import hashlib

    try:
        enforce_under_cwd_and_no_symlink(path, "data.train")
    except (ValueError, TypeError):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as handle:
            if os.fstat(handle.fileno()).st_size > max_bytes:
                return None
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _compute_provenance(cfg: "SoupConfig") -> Dict[str, object]:
    """Bind emitted evidence to the exact config that produced it (v0.71.39).

    ``config_sha`` (semantic recipe hash) + ``base_model`` + a best-effort
    ``data_sha`` over a cwd-local training file. Built only when we actually
    ``--emit-evidence`` (the ``data_sha`` streams the whole training file).
    Also carries the #404 scorer/version stamp so a later ``--baseline``
    consumer can detect scale drift.
    """
    from soup_cli.eval.gate import current_baseline_stamp

    prov: Dict[str, object] = dict(current_baseline_stamp())
    prov["config_sha"] = _config_sha_of(cfg)
    base = cfg.base
    if base:
        prov["base_model"] = base
    data = cfg.data.train
    if data:
        if isinstance(data, list):
            # #443 — data.interleave: combine per-file hashes into one
            # data_sha. Order preserved (not sorted) since reordering the
            # list is a real semantic change — it realigns data.interleave
            # .probs to different files.
            import hashlib

            shas = [
                sha for p in data
                if (sha := _safe_hash_file(p, _MAX_DATA_SHA_BYTES)) is not None
            ]
            data_sha = (
                hashlib.sha256("\x1e".join(shas).encode()).hexdigest()
                if shas
                else None
            )
        else:
            data_sha = _safe_hash_file(data, _MAX_DATA_SHA_BYTES)
        if data_sha is not None:
            prov["data_sha"] = data_sha
    return prov


def _check_evidence_staleness(payload: dict, expected_sha: str) -> None:
    """Refuse evidence whose ``config_sha`` != the committed config's (exit 3).

    Catches DRIFT: a PR that changed ``soup.yaml`` but forgot to recompute its
    ``ship_evidence.json`` is caught here instead of shipping a verdict about a
    *different* recipe than the one in the diff. This is staleness detection,
    NOT tamper-resistance — ``config_sha`` is an unkeyed hash, so it verifies
    "this evidence claims to describe the config at HEAD", not "these scores were
    actually produced by that config" (the ``--evidence`` trust model has always
    assumed a trusted artifact from your own pipeline; ``soup attest`` /
    ``adapters sign`` provide ed25519 signing if forgery is in scope). Pure — the
    payload is already loaded (read once per invocation).
    """
    prov = payload.get("provenance")
    got = prov.get("config_sha") if isinstance(prov, dict) else None
    # Validate the SHAPE before ever printing it: a non-hex value is both
    # malformed provenance AND a terminal-escape vector (rich.markup.escape does
    # not strip raw C0/ESC bytes). Never echo an unvalidated value.
    if not isinstance(got, str) or not _SHA256_RE.match(got):
        _fail(
            "evidence has no valid provenance.config_sha to verify against "
            "--config; re-produce it with "
            "`soup ship ... --config <cfg> --emit-evidence <ev>`",
            _EXIT_USAGE,
        )
    if got != expected_sha:
        # Both sides are now guaranteed [0-9a-f]{64}, so slicing is print-safe.
        _fail(
            "stale evidence: its config_sha does not match --config "
            f"(evidence={got[:12]}..., config={expected_sha[:12]}...). "
            "Re-run training + emit evidence against the current config.",
            _EXIT_USAGE,
        )


def _bind_reward(
    binding: Dict[str, object], reward: Optional[RewardSpec]
) -> Dict[str, object]:
    """``binding`` with the reward function added to its policy (its hash made again).

    The same result as building the binding with ``reward`` (``_compute_ship_binding``) without
    hashing the adapter and the task file once more. A live run uses it with the function the
    VERDICT records, the bytes that were hashed, compiled and run: the file is not read a second
    time for the binding, so what the evidence's ``task.reward.sha256`` says ran and what the
    stamped binding names cannot differ. A binding of another mode, or no function, is returned
    as it is.
    """
    policy = binding["policy"]
    if reward is None or not isinstance(policy, dict) or policy.get("task_mode") != MODE_REWARD:
        return binding
    from soup_cli.utils.ship_provenance import policy_hash

    with_reward = {**policy, "reward": {"fn": reward.fn, "sha256": reward.sha256}}
    return {**binding, "policy": with_reward, "policy_sha256": policy_hash(with_reward)}


def _bind_loop_gate(
    binding: Dict[str, object], verdict: ShipVerdict,
) -> Dict[str, object]:
    """Attach ``loop_gate_sha256`` to ``binding`` when ``verdict`` carries ``loop_gate``."""
    if verdict.loop_gate is None:
        return binding
    from soup_cli.utils.ship_provenance import loop_gate_payload_sha256

    gate_evidence = verdict_to_evidence(verdict)
    return {**binding, "loop_gate_sha256": loop_gate_payload_sha256(gate_evidence)}


def _compute_ship_binding(
    cfg: Optional["SoupConfig"], *, adapter: Optional[str], task_eval: Optional[str],
    suite_names: List[str], task_mode: str, judge_model: Optional[str],
    threshold: float, noise_floor_runs: Optional[int], data_sha256: Optional[str],
    reward: Optional[RewardSpec] = None,
    gate: Optional[str] = None,
    loop_gate_sha256: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Dict[str, object]:
    """Capture source bytes and the effective verdict policy separately from config_sha.

    ``reward`` (the ``reward`` mode only) is the function that scores leg 1: it is part of the
    policy, so a changed reward file is a changed policy. Every other mode's policy is unchanged.
    ``system_prompt`` (#3730) records the system turn the live eval used; it lives at the
    binding's root (NOT under ``policy``, so a missing field cannot collide with a policy hash
    written before this fix).
    """
    from soup_cli.utils.ship_provenance import judge_identity, make_binding

    source_sha = None
    if cfg is not None:
        data = cfg.data
        if (cfg.modality == "text" and isinstance(data.train, str)
                and data.format != "pre_tokenized" and not data.tokenized_path
                and not data.replay and not data.forget_set and not data.retain_set
                and data.interleave is None and not data.streaming):
            source_sha = _safe_hash_file(data.train, _MAX_DATA_SHA_BYTES)
    policy: Dict[str, object] = {
        "task_mode": task_mode,
        "forgetting_threshold": threshold,
        "general_suite": suite_names,
        "judge_model_sha256": judge_identity(judge_model)
        if task_mode in {"judge_score", "pairwise"} else None,
        "noise_floor_runs": noise_floor_runs,
    }
    if task_mode == MODE_REWARD and reward is not None:
        policy["reward"] = {"fn": reward.fn, "sha256": reward.sha256}
    if gate is not None:
        policy["gate"] = gate
    return make_binding(
        adapter=adapter,
        task_eval_sha256=_safe_hash_file(task_eval, _MAX_EVIDENCE_BYTES) if task_eval else None,
        source_data_sha256=source_sha, data_sha256=data_sha256,
        suites=suite_names, policy=policy,
        loop_gate_sha256=loop_gate_sha256,
        system_prompt=system_prompt,
    )


def _flag_is_default(ctx: typer.Context, name: str) -> bool:
    """True when ``name`` was left at its default (so --config may fill it).

    Uses Click's parameter-source tracking so an explicit CLI flag (or env var)
    always wins over the config value (CLI > config > hard default). Only a
    genuine ``DEFAULT`` source returns True; an untrackable / unknown name
    (source is None) returns False, so a future param rename cannot silently
    make a flag config-overridable.
    """
    try:
        from soup_cli.utils.typer_compat import ParameterSource

        source = ctx.get_parameter_source(name)
    except (ImportError, AttributeError):  # pragma: no cover — defensive
        return False
    return source == ParameterSource.DEFAULT


# ---------------------------------------------------------------------------
# --gate loop-v2 — the corrections and held-out files
# ---------------------------------------------------------------------------

def _read_gate_file(path: str, flag: str) -> str:
    """Read a ``--corrections`` / ``--held-out`` file: cwd-contained, not a symlink, size-capped."""
    try:
        enforce_under_cwd_and_no_symlink(path, f"{flag} path")
    except (ValueError, TypeError) as exc:
        _fail(str(exc), _EXIT_USAGE)
    if not os.path.isfile(path):
        _fail(f"{flag} {quote_path(path)} is not a file", _EXIT_USAGE)
    try:
        return _safe_read_text(path, f"{flag} path", _MAX_GATE_FILE_BYTES)
    except UnicodeDecodeError:
        _fail(f"{flag} {quote_path(path)} is not valid UTF-8 text", _EXIT_USAGE)
    except (ValueError, TypeError, OSError) as exc:
        _fail(str(exc), _EXIT_USAGE)


def _prepare_loop_gate(
    gate: Optional[str],
    corrections: Optional[str],
    held_out: Optional[str],
    *,
    is_evidence: bool = False,
) -> Optional[GateInputs]:
    """Validate ``--gate`` and read its two live-run files; every refusal is exit 3.

    Returns ``None`` without ``--gate`` (a ``--corrections`` / ``--held-out`` file without the gate
    is refused rather than silently ignored), or for an offline ``--evidence`` replay (which
    carries no models and reads its gate inputs from the evidence file). An absent live file is an
    empty one: no corrections means check 1 is ``not_applicable``, no held-out edits means check 2
    is ``not_measured``.
    """
    if gate is None:
        for flag, given in (("--corrections", corrections), ("--held-out", held_out)):
            if given is not None:
                _fail(f"{flag} needs --gate {GATE_LOOP_V2}", _EXIT_USAGE)
        return None
    if gate not in GATES:
        _fail(f"--gate must be {', '.join(GATES)}; got {gate!r}", _EXIT_USAGE)
    if is_evidence:
        for flag, given in (("--corrections", corrections), ("--held-out", held_out)):
            if given is not None:
                _fail(
                    f"{flag} applies only to a live run, not --evidence "
                    "(the evidence carries the gate results)",
                    _EXIT_USAGE,
                )
        return None
    parsed_corrections: tuple = ()
    parsed_held_out: tuple = ()
    try:
        if corrections is not None:
            parsed_corrections = parse_corrections(
                _read_gate_file(corrections, "--corrections"),
                f"--corrections {quote_path(corrections)}",
            )
        if held_out is not None:
            parsed_held_out = parse_held_out(
                _read_gate_file(held_out, "--held-out"), f"--held-out {quote_path(held_out)}",
            )
    except GateInputError as exc:
        _fail(str(exc), _EXIT_USAGE)
    return GateInputs(corrections=parsed_corrections, held_out=parsed_held_out)


# ---------------------------------------------------------------------------
# Offline path — --evidence
# ---------------------------------------------------------------------------

def _load_evidence(path: str) -> dict:
    """Load an evidence JSON (cwd-contained, symlink-rejected, size-capped)."""
    payload = json.loads(_safe_read_text(path, "evidence path", _MAX_EVIDENCE_BYTES))
    if not isinstance(payload, dict):
        raise ValueError("evidence file must contain a JSON object")
    return payload


def _verdict_from_evidence(
    payload: dict, *, forgetting_threshold: float, gate: Optional[str] = None,
) -> ShipVerdict:
    """Build a verdict from an already-loaded evidence payload (no model load)."""
    try:
        verdict = verdict_from_evidence(
            payload, forgetting_threshold=forgetting_threshold, gate=gate,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        _fail(str(exc), _EXIT_USAGE)
    _warn_if_floor_widens(
        verdict.noise_floor,
        verdict.forgetting_threshold,
        source="evidence-supplied",
    )
    return verdict


# ---------------------------------------------------------------------------
# Live path — load base + tuned, evaluate both legs
# ---------------------------------------------------------------------------

# live_eval only builds a BitsAndBytesConfig for these two (#367); the other
# quant_menu formats (gptq/awq/hqq/...) need a full TrainingConfig, so those
# still fall back to the device's full-precision dtype, as with no --config.
_LIVE_EVAL_QUANTIZATION_FORMATS = frozenset({"4bit", "8bit"})


def _live_eval_quantization_from_config(soup_config: Optional["SoupConfig"]) -> Optional[str]:
    """Reuse the training run's own quantization for the live eval load.

    Returns ``None`` (device-selected full precision) when no ``--config`` was given,
    or the run used a format live_eval cannot build directly.
    """
    if soup_config is None:
        return None
    quant = soup_config.training.quantization
    return quant if quant in _LIVE_EVAL_QUANTIZATION_FORMATS else None


def _live_eval_numerics(
    quantization: Optional[str], device: Optional[str]
) -> str:
    """The actual load precision this live run will use.

    Quantized loads stamp the format name; full-precision loads stamp the
    dtype that ``_resolve_generators`` passes to ``make_generator``. One
    helper so the console message, the verdict, and ``--emit-evidence``
    cannot disagree.
    """
    if quantization == "4bit" or quantization == "8bit":
        return quantization
    from soup_cli.utils import live_eval
    from soup_cli.utils.gpu import bf16_fp16_flags

    resolved = live_eval.resolve_device(device)
    bf16, fp16 = bf16_fp16_flags(resolved)
    if bf16:
        return "bfloat16"
    return "float16" if fp16 else "float32"


def _expected_numerics_family(soup_config: "SoupConfig") -> str:
    """Family ``--config`` implies for the evidence staleness gate.

    Does not import ``live_eval`` / torch — the offline ``--evidence`` path
    must stay GPU-free. Unsupported quant-menu formats (gptq/awq/...) fall
    through to ``full``, matching the live load.
    """
    quant = _live_eval_quantization_from_config(soup_config)
    return quant if quant is not None else NUMERICS_FAMILY_FULL


@dataclass(frozen=True)
class _ShipLoad:
    device: str
    quantization: Optional[str]
    numerics: str
    quantization_config: object = None

    @property
    def dtype(self) -> Optional[str]:
        return None if self.quantization else self.numerics


def _resolve_ship_load(quantization: Optional[str], device: Optional[str]) -> _ShipLoad:
    from soup_cli.utils import live_eval

    resolved = live_eval.resolve_device(device)
    return _ShipLoad(resolved, quantization, _live_eval_numerics(quantization, resolved))


def _validate_external_load(
    load: _ShipLoad, base: str, tuned: Optional[str], adapter: Optional[str],
) -> _ShipLoad:
    """Reject unsupported external evaluation before either engine loads a model."""
    from importlib.metadata import version

    from packaging.version import Version

    _reject_lm_eval_injection(base, "--base")
    _reject_lm_eval_injection(
        adapter if adapter else str(tuned), "--adapter" if adapter else "--tuned",
    )
    try:
        if Version(version("lm-eval")) < Version("0.4.1"):
            raise ValueError("external ship benchmarks need lm-eval>=0.4.1; upgrade soup-cli[eval]")
        from lm_eval.models.huggingface import HFLM  # noqa: F401

        from soup_cli.utils.run_provenance import recorded_adapter_base

        if adapter or recorded_adapter_base(base) or (tuned and recorded_adapter_base(tuned)):
            from peft import PeftModel  # noqa: F401
    except ImportError as exc:
        raise ValueError(
            "external ship dependencies unavailable; install soup-cli[train,eval] (lm-eval/PEFT)"
        ) from exc
    import torch

    selected = torch.device(load.device)
    if selected.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("external ship --device must select cpu, cuda or mps")
    if selected.type == "cuda" and (
        not torch.cuda.is_available()
        or (selected.index is not None and selected.index >= torch.cuda.device_count())
    ):
        raise ValueError("external ship --device selects an unavailable CUDA device")
    if selected.type == "mps":
        if not torch.backends.mps.is_available() or selected.index not in (None, 0):
            raise ValueError("external ship --device selects unavailable MPS")
        if load.quantization:
            raise ValueError("external ship quantization on MPS is unsupported; use cpu or cuda")
    quantization_config = None
    if load.quantization:
        try:
            import bitsandbytes  # noqa: F401
        except (ImportError, OSError) as exc:
            raise ValueError(
                "external ship quantization needs bitsandbytes; install soup-cli[train]"
            ) from exc
        from soup_cli.utils import live_eval

        quantization_config = live_eval._build_quantization_config(
            load.quantization, device=load.device,
        )
    return replace(load, quantization_config=quantization_config)


def _check_evidence_numerics(payload: dict, expected_family: str) -> None:
    """Refuse evidence whose numerics *family* does not match ``--config``.

    Missing stamp: warn, do not refuse (pre-#367 artifacts). Malformed stamp:
    usage error, and the unknown value is never echoed (terminal-escape).
    """
    raw = payload.get("numerics")
    if raw is None:
        console.print(
            "[yellow]Warning:[/] evidence has no numerics stamp; "
            "cannot verify the judge loaded the same precision as --config. "
            "Re-emit with soup ship ... --emit-evidence."
        )
        return
    try:
        got = parse_numerics(raw)
        got_family = numerics_family(got)
    except ValueError as exc:
        _fail(f"invalid evidence.numerics: {exc}", _EXIT_USAGE)
    if got_family != expected_family:
        _fail(
            "stale evidence: its numerics "
            f"{escape(got)} (family {escape(got_family)}) do not match "
            f"--config (family {escape(expected_family)}). "
            "Re-run live ship + emit evidence against the current config.",
            _EXIT_USAGE,
        )


def _resolve_generators(
    base: str,
    tuned: Optional[str],
    adapter: Optional[str],
    device: Optional[str],
    quantization: Optional[str] = None,
    chat_template_kwargs: Optional[dict] = None,
    base_adapter: Optional[str] = None,
    *,
    load: Optional[_ShipLoad] = None,
    system_prompt: Optional[str] = None,
) -> Tuple[Callable[[str], str], Callable[[str], str]]:
    """Build ``(base_gen, tuned_gen)`` from live_eval (greedy decode).

    With ``base_adapter`` the base side is ``base + base_adapter`` (``--base-adapter``).
    Every consumer of the base side (leg 1, leg 2 and the ``--noise-floor`` repeats)
    uses this one generator, so there is no second place that could fall back to the
    bare base. ``system_prompt`` (#3730) is forwarded to both ``make_generator``
    calls so the eval uses the same system turn the model was trained with.
    """
    # #316 — the behavioural suites need a budget that fits a real tool call.
    # At make_generator's default of 64, 31 of 40 tool calls and 15 of 40 JSON
    # fences were truncated ONE CLOSING BRACE short and scored 0.000 on a model
    # that produces them correctly. Extraction cannot repair truncated JSON and
    # must not try — a decoder lenient enough to guess the missing brace would
    # credit incidental braces in prose instead.
    from soup_cli.eval.gate_suites import BEHAVIOURAL_MAX_NEW_TOKENS
    from soup_cli.utils import live_eval

    load = load or _resolve_ship_load(quantization, device)
    device, quantization, numerics = load.device, load.quantization, load.numerics
    if quantization:
        console.print(
            f"[dim]Live eval: loading base/tuned at {numerics} "
            "(reused from --config training.quantization).[/]"
        )
        dtype = None
    else:
        # Both loaders receive the same device-selected dtype as the stamp.
        dtype = numerics
        console.print(
            f"[dim]Live eval: loading base/tuned at full precision ({dtype}); "
            "pass --config to reuse the training run's own quantization.[/]"
        )

    template_options = (
        {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs is not None else {}
    )
    # Passed only when set, so a run without --base-adapter builds the base side
    # exactly as before (no ``adapter`` keyword at all).
    base_adapter_options = {"adapter": base_adapter} if base_adapter is not None else {}
    # Same idea for ``system_prompt``: not passed on when unset, so existing
    # generators see exactly the call shape they always did (#3730).
    system_prompt_options = (
        {"system_prompt": system_prompt} if system_prompt is not None else {}
    )
    quantization_options: Dict[str, Any] = (
        {"quantization_config": load.quantization_config}
        if load.quantization_config is not None else {}
    )
    if base_adapter is not None:
        console.print(
            f"[dim]Live eval: base side = base + --base-adapter "
            f"{escape(for_terminal(base_adapter))}.[/]"
        )
    with group("load", side="base"):
        base_gen = live_eval.make_generator(
            base, device=device, max_new_tokens=BEHAVIOURAL_MAX_NEW_TOKENS,
            dtype=dtype, quantization=quantization,
            **base_adapter_options,
            **template_options,
            **system_prompt_options,
            **quantization_options,
        )
    if adapter:
        with group("load", side="tuned"):
            tuned_gen = live_eval.make_generator(
                base, adapter=adapter, device=device,
                max_new_tokens=BEHAVIOURAL_MAX_NEW_TOKENS,
                dtype=dtype, quantization=quantization,
                **template_options,
                **system_prompt_options,
                **quantization_options,
            )
    elif tuned:
        with group("load", side="tuned"):
            tuned_gen = live_eval.make_generator(
                tuned, device=device, max_new_tokens=BEHAVIOURAL_MAX_NEW_TOKENS,
                dtype=dtype, quantization=quantization,
                **template_options,
                **system_prompt_options,
                **quantization_options,
            )
    else:  # pragma: no cover — _verdict_live guarantees one of tuned/adapter
        raise ValueError("need --tuned or --adapter")
    return base_gen, tuned_gen


def _finite_number(value: object) -> bool:
    """A real, finite number: a bool is not one, and an integer beyond float range is not finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _metric_leg_score(results: "EvalResults") -> LegScore:
    """One side of the metric leg: its accuracy, with the per-row scores and flags behind it.

    Rows are scored 1.0 / 0.0 by ``matched`` (what the accuracy counts), never by
    ``EvalResult.score``: a semantic row carries a fractional similarity that is not what the
    accuracy reports. A row whose generation failed has no answer, so its truncation flag is
    unknown (``None``) and the count of that side is not measured.
    """
    from soup_cli.utils.live_eval import truncation_of

    rows = results.results
    return LegScore(
        results.accuracy,
        row_scores=tuple(1.0 if row.matched else 0.0 for row in rows),
        truncated=tuple(truncation_of(row.output) for row in rows),
        failures=sum(1 for row in rows if row.failed),
        # what the per-row file keeps: the answer each row was scored on (``""`` for a failed
        # generation), which rows failed, and the tasks behind them
        answers=tuple(row.output for row in rows),
        failed_rows=tuple(row.failed for row in rows),
        tasks=tuple(row.task for row in rows),
    )


def _task_detail_or_none(
    build: Callable[[], Optional[_T]], label: str = "Task detail (rows, truncation)",
) -> Optional[_T]:
    """What ``build`` makes, or ``None`` and one dim line when it cannot be built.

    Display only (the pattern of #2762): the detail decides nothing, so a failure to build it (a
    per-row judge score that is None or not finite, a flag of the wrong type) must not end a run
    that has its verdict. Only the type of the error is printed, its text may carry model output.
    The refusal of a side whose every generation failed is NOT built in here: it is raised by
    ``_refuse_a_dead_side`` before the detail is built, so this wrapper cannot swallow it.
    ``label`` names what was left out (the per-row records use it too).
    """
    try:
        return build()
    except Exception as exc:  # display only: no failure here may end the run
        console.print(
            f"[dim]{label} could not be built and is left out: {type(exc).__name__}[/]"
        )
        return None


def _with_task_rows(
    detail: Optional[TaskDetail], base_leg: object, tuned_leg: object, *, scoring_applies: bool,
    decimal: bool = False,
) -> Optional[TaskDetail]:
    """The detail with the per-row records for the file next to ``--output``, when it can.

    Display only like the detail itself: a leg whose rows do not add up to its reported number,
    or whose records cannot be built, leaves the file out (and says so in one dim line); the
    verdict, its counts and the exit code are the same.
    """
    if detail is None or detail.rows is None:
        return detail
    records = _task_detail_or_none(
        lambda: build_task_rows(
            base_leg, tuned_leg, scoring_applies=scoring_applies, decimal=decimal
        ),
        label="Task rows file (per-row results)",
    )
    return detail if records is None else replace(detail, records=records)


def _refuse_a_dead_side(side: str, leg: LegScore) -> None:
    """A side whose every generation failed is a failed measurement, not a score of 0.

    ``run_eval`` scores a generation that raised as a wrong answer, so a model that could not
    generate at all read as one that scored 0.0: a dead base made ANY tuned model beat it (a
    false SHIP), and a dead tuned model read as "got worse". Refused as a runtime error (exit 1).
    """
    total = len(leg.row_scores or ())
    if total and leg.failures == total:
        raise RuntimeError(
            f"every task generation failed on the {side} side ({total} of {total}); a model "
            "that fails on every row is not a score of 0, so no verdict is given. Check that "
            "the model loads and generates"
        )


def _leg1_metric(
    base_gen: Callable[[str], str],
    tuned_gen: Callable[[str], str],
    base_id: str,
    tuned_id: str,
    task_eval: str,
) -> TaskWin:
    from soup_cli.eval.custom import load_eval_tasks, run_eval
    from soup_cli.eval.gate_suites import BEHAVIOURAL_MAX_NEW_TOKENS

    tasks = load_eval_tasks(task_eval)
    if not tasks:
        raise ValueError(f"task-eval file {task_eval!r} has no tasks")
    with group("task_eval", side="base", countable=True):
        base_leg = _metric_leg_score(run_eval(base_id, tasks, generate_fn=base_gen))
    _refuse_a_dead_side("base", base_leg)
    with group("task_eval", side="tuned", countable=True):
        tuned_leg = _metric_leg_score(run_eval(tuned_id, tasks, generate_fn=tuned_gen))
    _refuse_a_dead_side("tuned", tuned_leg)
    detail = _task_detail_or_none(
        lambda: build_task_detail(
            base_leg, tuned_leg, max_new_tokens=BEHAVIOURAL_MAX_NEW_TOKENS
        )
    )
    detail = _with_task_rows(detail, base_leg, tuned_leg, scoring_applies=True)
    return build_task_win("metric", base_leg, tuned_leg, detail=detail)


def _judge_mode_of(task_mode: str, judge_reference: bool) -> Optional[str]:
    """The judge mode a verdict in ``task_mode`` is judged with (#2520)."""
    if task_mode not in JUDGE_TASK_MODES:
        return None
    return JUDGE_MODE_REFERENCE if judge_reference else JUDGE_MODE_PREFERENCE


def _task_references(task_eval: str) -> List[str]:
    """Each task row's ``expected``, read raw, for ``--judge-reference`` (#2520).

    ``load_eval_tasks`` cannot be used for this check: it stores
    ``str(row.get("expected", ""))``, so a missing key reads like ``""``, ``null``
    becomes ``"None"``, and the line number is gone. This reads the same file the
    same way (``.jsonl``, UTF-8, blank lines skipped, at most ``MAX_EVAL_TASKS``
    rows) and keeps physical line numbers. It returns one reference per task, in
    the loader's order, so ``references[i]`` belongs to ``tasks[i]``.

    Refused, naming the option, the field and the line: a missing, ``null``,
    non-string, empty or whitespace-only ``expected``, and a ``scoring: "regex"``
    row, whose ``expected`` is a pattern rather than an answer. ``load_eval_tasks``
    itself is unchanged for every other caller.
    """
    from pathlib import Path

    from soup_cli.eval.custom import MAX_EVAL_TASKS

    path = Path(task_eval)
    if not path.exists():
        raise ValueError(f"--judge-reference: task-eval file not found: {task_eval}")
    if path.suffix.lower() != ".jsonl":
        raise ValueError(f"--judge-reference: task-eval must be a .jsonl file, got {path.suffix}")

    def _refuse(line_num: int, problem: str) -> NoReturn:
        raise ValueError(f"--judge-reference: task-eval line {line_num}: {problem}")

    references: List[str] = []
    with open(path, encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            if len(references) >= MAX_EVAL_TASKS:
                _refuse(line_num, f"more than {MAX_EVAL_TASKS} tasks")
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                _refuse(line_num, "not valid JSON")
            if not isinstance(row, dict):
                _refuse(line_num, "not a JSON object")
            if row.get("scoring") == "regex":
                _refuse(
                    line_num,
                    "field 'expected' of a 'scoring: regex' row is a pattern, not a "
                    "reference answer; drop the row or use another scoring",
                )
            if "expected" not in row:
                _refuse(line_num, "field 'expected' is missing")
            expected = row["expected"]
            if expected is None:
                _refuse(line_num, "field 'expected' is null")
            if not isinstance(expected, str):
                _refuse(
                    line_num,
                    f"field 'expected' must be a string, got {type(expected).__name__}",
                )
            if not expected.strip():
                _refuse(line_num, "field 'expected' is empty or whitespace-only")
            references.append(expected)
    return references


def _aligned_references(
    task_eval: str, task_count: int, judge_reference: bool
) -> Optional[List[str]]:
    """``--judge-reference``'s references for the loaded tasks, or ``None``.

    Re-reads and re-checks the rows in the scorer builder, after the pre-load
    check in ``_verdict_live``: a file edited in between is refused here too.
    """
    if not judge_reference:
        return None
    references = _task_references(task_eval)
    if len(references) != task_count:
        raise ValueError(
            f"--judge-reference: task-eval has {len(references)} rows with an "
            f"'expected' for {task_count} loaded tasks; the file changed while it was read"
        )
    return references


def _build_judge_scorer(
    task_eval: str, judge_model: str, *, judge_reference: bool = False
) -> Callable[[Callable[[str], str]], float]:
    """A ``score(gen) -> [0, 1]`` scorer for one side of a judge_score leg.

    Lifted out of ``_leg1_judge`` (was an inner closure) so the base side can be
    scored on its own N times for the noise floor without also scoring the tuned
    side (#403). The tasks are loaded and the evaluator built once, then reused
    across every call. ``judge_reference`` (#2520) shows each task's ``expected``
    to the judge.
    """
    from soup_cli.eval.custom import load_eval_tasks
    from soup_cli.eval.gate import _parse_judge_url
    from soup_cli.eval.judge import JudgeEvaluator

    tasks = load_eval_tasks(task_eval, require_expected=False)  # prompt-only is valid (#3240)
    if not tasks:
        raise ValueError(f"task-eval file {task_eval!r} has no tasks")
    references = _aligned_references(task_eval, len(tasks), judge_reference)
    provider, model, api_base = _parse_judge_url(judge_model)
    evaluator = JudgeEvaluator(provider=provider, model=model, api_base=api_base)
    # Normalise to [0, 1] using the judge's ACTUAL rubric scale (DEFAULT_RUBRIC
    # is 1-5, not 1-10), via min-max so the rubric floor maps to 0.0. The
    # verdict is monotonic-safe either way, but the stored/displayed numbers
    # must be honest.
    scale = evaluator.rubric.get("scale", {}) if isinstance(evaluator.rubric, dict) else {}
    if not isinstance(scale, dict):
        scale = {}

    def _num(value: object, default: float) -> float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return default

    scale_min = _num(scale.get("min", 1), 1.0)
    scale_max = _num(scale.get("max", 5), 5.0)
    span = (scale_max - scale_min) or 1.0

    def _score(gen: Callable[[str], str]) -> float:
        from soup_cli.utils.live_eval import truncation_of

        answers = [gen(t.prompt) for t in tasks]
        items = [
            {"prompt": t.prompt, "response": answer, "category": t.category}
            for t, answer in zip(tasks, answers)
        ]
        if references is not None:
            # Same index, same row: the item and its reference come from one task.
            for item, reference in zip(items, references, strict=True):
                item["reference"] = reference
        judged = evaluator.evaluate_batch(items)
        overall = float(getattr(judged, "overall_score", scale_min))
        value = max(0.0, min(1.0, (overall - scale_min) / span))
        # The per-row judge scores (raw weighted scores: the rescale is monotonic, so row
        # comparisons are the same) and the truncation flags travel with the number. The values
        # are carried as they came and checked where the detail is built, which cannot end the
        # run (``_task_detail_or_none``): a score that is None or not a number leaves the detail
        # out and never decides the verdict.
        scores = getattr(judged, "scores", None)
        row_scores = (
            tuple(getattr(score, "weighted_score", None) for score in scores)
            if isinstance(scores, list) and len(scores) == len(tasks)
            else None
        )
        if row_scores is not None and all(_finite_number(raw) for raw in row_scores):
            # The rows are scored on the number's own scale, (score - min) / span, NOT clamped
            # (a score outside the scale stays a different row; the per-row file then cannot hold
            # it and is left out). The reported number stays the evaluator's own, exactly as
            # 0.77.x reported it: it is never rebuilt from the rows, which moved it by one
            # rounding and turned a mathematical tie into a win. A per-row file adds up to it
            # within 1e-12 (``JUDGE_MEAN_TOLERANCE``), and is left out when it does not.
            row_scores = tuple((raw - scale_min) / span for raw in row_scores)
        return LegScore(
            value, row_scores=row_scores,
            truncated=tuple(truncation_of(answer) for answer in answers),
            answers=tuple(answers), failed_rows=(False,) * len(answers), tasks=tuple(tasks),
        )

    return _score


def _leg1_judge(
    base_gen: Callable[[str], str],
    tuned_gen: Callable[[str], str],
    task_eval: str,
    judge_model: str,
    *,
    judge_reference: bool = False,
) -> TaskWin:
    from soup_cli.eval.gate_suites import BEHAVIOURAL_MAX_NEW_TOKENS

    reference_option = {"judge_reference": True} if judge_reference else {}
    score = _build_judge_scorer(task_eval, judge_model, **reference_option)
    with group("task_eval", side="base", countable=True):
        base_score = score(base_gen)
    with group("task_eval", side="tuned", countable=True):
        tuned_score = score(tuned_gen)
    detail = _task_detail_or_none(
        lambda: build_task_detail(
            base_score, tuned_score, max_new_tokens=BEHAVIOURAL_MAX_NEW_TOKENS
        )
    )
    detail = _with_task_rows(detail, base_score, tuned_score, scoring_applies=False)
    return build_task_win(
        "judge_score", base_score, tuned_score, detail=detail,
        judge_mode=_judge_mode_of("judge_score", judge_reference),
    )


# ---------------------------------------------------------------------------
# Reward mode (--task-mode reward): leg 1 scored by a reward function
# ---------------------------------------------------------------------------

_REWARD_BUILTINS = ("accuracy", "format")
_REWARD_VERIFIABLE_DOMAINS = ("math", "json_schema")
_REWARD_FN_CHOICES = (
    "accuracy, format, verifiable:math, verifiable:json_schema or the path of a .py file"
)

#: A reward file is read whole to be hashed: a bigger one is refused (they are small).
_MAX_REWARD_FILE_BYTES = 1 << 20

#: What the reward function is called with; a task column of the same name does not replace them.
_REWARD_CALL_ARGUMENTS = frozenset({"answer", "prompt", "completions"})


@dataclass(frozen=True)
class _RewardTarget:
    """What ``--reward-fn`` names, checked: a built-in, a verifiable domain or a ``.py`` file."""

    label: str  # what the verdict names (``RewardSpec.fn``): the text of the flag
    kind: str  # "builtin" | "verifiable" | "file"
    name: str  # the built-in name, the verifiable domain or the file path
    sha256: Optional[str] = None  # of the file's bytes, read once, which are the bytes that run
    #: The bytes that were hashed: the ones that are compiled and run (never read a second time).
    source: Optional[bytes] = field(default=None, repr=False, compare=False)

    @property
    def spec(self) -> RewardSpec:
        return RewardSpec(fn=self.label, sha256=self.sha256)


def _read_reward_file(path: str) -> bytes:
    """The bytes of a reward file: no symlink, a regular file, at most 1 MiB.

    Read to hash it, never to run it here. Raises ``ValueError`` naming the reason (the path as
    typed, control characters escaped).
    """
    where = f"--reward-fn path {quote_path(path)}"
    if not os.path.isfile(path):
        raise ValueError(f"{where} is not a file")
    try:
        descriptor = open_no_follow(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except OSError as exc:
        raise ValueError(f"{where} cannot be read ({type(exc).__name__})") from None
    with os.fdopen(descriptor, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{where} is not a file")
        if info.st_size > _MAX_REWARD_FILE_BYTES:
            raise ValueError(f"{where} is larger than {_MAX_REWARD_FILE_BYTES} bytes")
        data = handle.read(_MAX_REWARD_FILE_BYTES + 1)
    if len(data) > _MAX_REWARD_FILE_BYTES:
        raise ValueError(f"{where} is larger than {_MAX_REWARD_FILE_BYTES} bytes")
    return data


def _parse_reward_fn(value: object) -> _RewardTarget:
    """Check ``--reward-fn`` and name what it names; raises ``ValueError`` (a usage error).

    Nothing is executed. A ``.py`` file must sit under the working directory, not be a symlink
    and not be on a network share or a device; its bytes are read once to take their sha256.
    ``verifiable:code`` runs the model's output as code and ``judge_rank`` is built from a GRPO
    config: neither can score a ship run. A comma-separated list is a training feature.
    """
    if not isinstance(value, str):
        raise ValueError("--reward-fn must be text")
    if not value:
        raise ValueError("--reward-fn must not be empty")
    if "\x00" in value or has_control_character(value):
        raise ValueError("--reward-fn must not contain a control character")
    if value != value.strip():
        raise ValueError("--reward-fn must not start or end with whitespace")
    if len(value) > REWARD_FN_MAX_CHARS:
        raise ValueError(f"--reward-fn must be at most {REWARD_FN_MAX_CHARS} characters")
    if "," in value:
        raise ValueError(
            "--reward-fn takes one reward function, not a list (a list is a training feature; "
            "a path with a comma in it is refused)"
        )
    if value.endswith(".py"):
        if is_network_or_device_path(value):
            raise ValueError(
                f"--reward-fn path {quote_path(value)} names a network share or a device; a "
                "reward file must be a local file under the working directory"
            )
        try:
            enforce_under_cwd_and_no_symlink(value, "--reward-fn path")
        except (ValueError, TypeError) as exc:
            raise ValueError(str(exc)) from None
        source = _read_reward_file(value)
        return _RewardTarget(value, "file", value, hashlib.sha256(source).hexdigest(), source)
    if value == "judge_rank":
        raise ValueError(
            "--reward-fn judge_rank is built from a GRPO config (training.grpo_judge) and "
            "cannot score a ship run"
        )
    if value in _REWARD_BUILTINS:
        return _RewardTarget(value, "builtin", value)
    if value == "verifiable" or value.startswith("verifiable:"):
        domain = value.partition(":")[2]
        if domain == "code":
            raise ValueError(
                "--reward-fn verifiable:code is not supported: it runs the model's output as code"
            )
        if domain not in _REWARD_VERIFIABLE_DOMAINS:
            raise ValueError(
                "--reward-fn verifiable needs a domain: verifiable:math or verifiable:json_schema"
            )
        return _RewardTarget(value, "verifiable", domain)
    raise ValueError(f"--reward-fn must be {_REWARD_FN_CHOICES}")


def _resolve_reward_target(value: object) -> _RewardTarget:
    try:
        return _parse_reward_fn(value)
    except ValueError as exc:
        _fail(str(exc), _EXIT_USAGE)


def _short(text: object, limit: int = 200) -> str:
    """One bounded line of a message that may carry user or model text (the caller makes it
    terminal-safe)."""
    return " ".join(str(text).split())[:limit]


def _run_reward_source(target: _RewardTarget) -> Callable[..., object]:
    """Compile and run the bytes that were hashed; return the file's ``reward_fn``.

    The bytes were read ONCE, in ``_parse_reward_fn``, and hashed there: those same bytes are
    compiled here and run in a fresh module, so the recorded sha256 is that of the source that was
    compiled and run, no ``__pycache__`` is ever consulted (a stale or planted compiled copy
    cannot run in place of the source) and the file is not read a second time (a swap, or a swap
    and restore, cannot change what runs). It is the shared loader's behaviour otherwise:
    a module named ``custom_reward`` that knows its absolute real ``__file__``, not registered in
    ``sys.modules``, and a ``reward_fn`` attribute that must exist. Modules the file imports are
    not hashed. ``dont_inherit``: a file is compiled like a plain module, not with this module's
    ``from __future__`` flags.
    """
    import types

    module = types.ModuleType("custom_reward")
    module.__file__ = os.path.realpath(target.name)
    code = compile(target.source, target.name, "exec", dont_inherit=True)
    exec(code, module.__dict__)  # noqa: S102 - what --reward-fn is for: the user's own code
    if not hasattr(module, "reward_fn"):
        raise ValueError(
            f"Custom reward file {target.name} must define a 'reward_fn' callable "
            "(def reward_fn(completions, **kwargs): return [1.0] * len(completions))"
        )
    return module.reward_fn


def _load_reward_callable(target: _RewardTarget) -> Callable[..., object]:
    """The reward function itself (exit 3 on failure).

    A built-in or a ``verifiable`` domain goes through the loader ``soup train`` uses. A ``.py``
    file is EXECUTED here, from the bytes that were hashed (``_run_reward_source``), so the line
    saying so is printed first. It runs before any model loads, so a file that cannot load costs
    no GPU time; ``SystemExit`` from it (a ``sys.exit(0)`` must not read as a SHIP) and any other
    error are usage errors. A file can still end the process (``os._exit``): it is code the user
    trusts, and a run that ends without a verdict is not a verdict whatever its exit code.
    """
    label = escape(for_terminal(target.label))
    if target.kind == "file":
        console.print(
            f"[yellow]Warning:[/] --reward-fn {label} is a Python file and soup ship "
            f"EXECUTES it (sha256 {target.sha256[:12]}). Only use a reward file you trust."
        )
    try:
        if target.kind == "file":
            function = _run_reward_source(target)
        else:
            from soup_cli.trainer.rewards import load_reward_fn

            if target.kind == "verifiable":
                function = load_reward_fn("verifiable", verifiable_domain=target.name)
            else:
                function = load_reward_fn(target.name)
    except SystemExit:
        _fail("--reward-fn file called sys.exit while it was loaded", _EXIT_USAGE)
    except Exception as exc:  # noqa: BLE001 - the file ran arbitrary code
        _fail(
            f"could not load --reward-fn {target.label}: {type(exc).__name__}: {_short(exc)}",
            _EXIT_USAGE,
        )
    if not callable(function):
        _fail(f"--reward-fn {target.label}: reward_fn is not callable", _EXIT_USAGE)
    return function


def _reward_for_row(
    reward_fn: Callable[..., object], task: object, answer: str, index: int, side: str,
) -> float:
    """One row's reward: the function is handed one completion, and must return one number.

    ``fn([[{"role": "assistant", "content": answer}]], answer=[expected], prompt=[prompt],
    **{column: [value]})``. It must return a list of exactly one finite number in [0, 1]; anything
    else (a different count, a bool, NaN, a string, a number outside the range, an exception, an
    exit of the process) is a runtime error that names the row and the side: a verdict is never
    built on a score nobody could read.
    """
    where = f"for row {index} ({side})"
    extra = {
        key: [value] for key, value in getattr(task, "metadata", {}).items()
        if key not in _REWARD_CALL_ARGUMENTS
    }
    try:
        result = reward_fn(
            [[{"role": "assistant", "content": str(answer)}]],
            answer=[getattr(task, "expected", "")], prompt=[getattr(task, "prompt", "")], **extra,
        )
    except SystemExit:
        raise RuntimeError(f"reward function called sys.exit {where}") from None
    except Exception as exc:  # noqa: BLE001 - the function is the user's code
        raise RuntimeError(
            f"reward function raised {type(exc).__name__} {where}: {_short(exc)}"
        ) from None
    if not isinstance(result, (list, tuple)):
        raise RuntimeError(
            f"reward function returned a {type(result).__name__}, not a list {where}; it must "
            "return a list with exactly one score"
        )
    if len(result) != 1:
        raise RuntimeError(
            f"reward function returned {len(result)} scores {where}; it must return a list "
            "with exactly one score"
        )
    value = result[0]
    if isinstance(value, bool):
        raise RuntimeError(
            f"reward function returned a boolean {where}; a score is a number from 0 to 1"
        )
    if isinstance(value, int):  # an integer of any size compares without overflowing
        if not 0 <= value <= 1:
            shown = repr(value) if len(repr(value)) <= 24 else "a number"
            raise RuntimeError(f"reward function returned {shown}, outside [0, 1] {where}")
        return float(value)
    if not isinstance(value, numbers.Real):
        raise RuntimeError(
            f"reward function returned a {type(value).__name__}, not a number {where}"
        )
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise RuntimeError(
            f"reward function returned a {type(value).__name__}, not a number {where}"
        ) from None
    if not math.isfinite(number):
        raise RuntimeError(
            f"reward function returned a score that is not finite ({number!r}) {where}"
        )
    if not 0.0 <= number <= 1.0:
        raise RuntimeError(f"reward function returned {number!r}, outside [0, 1] {where}")
    return number


def _build_reward_scorer(
    task_eval: str, reward_fn: Callable[..., object]
) -> Callable[[Callable[[str], str], str], LegScore]:
    """A ``score(gen, side) -> LegScore`` for one side of a reward leg.

    Every task is generated, then scored by the reward function, one row per call. The number of
    the leg is the exact mean of the rows (``decimal_mean``), carried with the rows themselves. A
    row whose generation failed is 0.0 without a call: the function never sees a completion that
    does not exist.
    """
    from soup_cli.eval.custom import load_eval_tasks

    tasks = load_eval_tasks(task_eval, require_expected=False)  # prompt-only is valid (#3240)
    if not tasks:
        raise ValueError(f"task-eval file {task_eval!r} has no tasks")

    def _score(gen: Callable[[str], str], side: str) -> LegScore:
        from soup_cli.eval.generation import iter_outputs
        from soup_cli.utils.live_eval import truncation_of
        from soup_cli.utils.ship_progress import track

        scores: List[float] = []
        answers: List[str] = []
        failed: List[bool] = []
        flags: List[Optional[bool]] = []
        outputs = iter_outputs(gen, [task.prompt for task in tasks])
        for index, (task, output) in enumerate(track(zip(tasks, outputs), len(tasks))):
            if output is None:
                scores.append(0.0)
                answers.append("")
                failed.append(True)
                flags.append(None)
                continue
            scores.append(_reward_for_row(reward_fn, task, output, index, side))
            answers.append(output)
            failed.append(False)
            flags.append(truncation_of(output))
        return LegScore(
            decimal_mean(scores), row_scores=scores, truncated=flags, failures=sum(failed),
            answers=answers, failed_rows=failed, tasks=tasks,
        )

    return _score


def _leg1_reward(
    base_gen: Callable[[str], str],
    tuned_gen: Callable[[str], str],
    task_eval: str,
    reward_fn: Callable[..., object],
    spec: RewardSpec,
) -> TaskWin:
    """Leg 1 scored by a reward function: the mean of the per-row rewards, strict ``>``."""
    from soup_cli.eval.gate_suites import BEHAVIOURAL_MAX_NEW_TOKENS

    score = _build_reward_scorer(task_eval, reward_fn)
    with group("task_eval", side="base", countable=True):
        base_leg = score(base_gen, "base")
    _refuse_a_dead_side("base", base_leg)
    with group("task_eval", side="tuned", countable=True):
        tuned_leg = score(tuned_gen, "tuned")
    _refuse_a_dead_side("tuned", tuned_leg)
    detail = _task_detail_or_none(
        lambda: build_task_detail(
            base_leg, tuned_leg, max_new_tokens=BEHAVIOURAL_MAX_NEW_TOKENS, paired=True
        )
    )
    detail = _with_task_rows(detail, base_leg, tuned_leg, scoring_applies=False, decimal=True)
    return build_task_win(MODE_REWARD, base_leg, tuned_leg, detail=detail, reward=spec)


def _build_pairwise_scorer(
    task_eval: str, judge_model: str, *, judge_reference: bool = False
) -> Callable[[Callable[[str], str], Callable[[str], str]], float]:
    """A ``winrate(gen_a, gen_b) -> [0, 1]`` scorer for a pairwise leg (#284).

    Factored out of ``_leg1_pairwise`` so the noise floor can measure the base
    model judged against ITSELF (``winrate(base_gen, base_gen)``), whose expected
    value is 0.5 by construction — its spread over repeats is the combined
    decode + judge noise, directly measured rather than inferred (#403). Tasks
    and evaluator are built once and reused. ``judge_reference`` (#2520) passes
    each task's ``expected`` with its pair, to both swap orders.
    """
    from soup_cli.eval.custom import load_eval_tasks
    from soup_cli.eval.gate import _parse_judge_url
    from soup_cli.eval.judge import JudgeEvaluator, pairwise_winrate

    tasks = load_eval_tasks(task_eval, require_expected=False)  # prompt-only is valid (#3240)
    if not tasks:
        raise ValueError(f"task-eval file {task_eval!r} has no tasks")
    references = _aligned_references(task_eval, len(tasks), judge_reference)
    provider, model, api_base = _parse_judge_url(judge_model)
    evaluator = JudgeEvaluator(provider=provider, model=model, api_base=api_base)

    def _winrate(
        gen_a: Callable[[str], str], gen_b: Callable[[str], str]
    ) -> float:
        from soup_cli.utils.live_eval import truncation_of

        pairs = [(t.prompt, gen_a(t.prompt), gen_b(t.prompt)) for t in tasks]
        rate = (
            pairwise_winrate(pairs, evaluator)
            if references is None
            else pairwise_winrate(pairs, evaluator, references=references)
        )
        # No per-row scores: a pairwise judgment is one verdict per pair, recorded by the judge
        # rows, not here. The answers are in hand, so their truncation is counted.
        return LegScore(
            rate,
            truncated=tuple(truncation_of(pair[1]) for pair in pairs),
            truncated_other=tuple(truncation_of(pair[2]) for pair in pairs),
        )

    return _winrate


def _leg1_pairwise(
    base_gen: Callable[[str], str],
    tuned_gen: Callable[[str], str],
    task_eval: str,
    judge_model: str,
    *,
    judge_reference: bool = False,
) -> TaskWin:
    """Leg-1 via a true pairwise judge win-rate (#284).

    For each task prompt, generate a base and a tuned response and ask the judge
    which is better (swap-debiased). The tuned win-rate becomes leg 1, framed as
    ``TaskWin(base=0.5 coin-flip, tuned=win-rate)`` so ``won <=> win-rate > 0.5``.
    """
    from soup_cli.eval.gate_suites import BEHAVIOURAL_MAX_NEW_TOKENS

    reference_option = {"judge_reference": True} if judge_reference else {}
    winrate = _build_pairwise_scorer(task_eval, judge_model, **reference_option)
    with group("task_eval", side="tuned", countable=True):
        rate = winrate(base_gen, tuned_gen)
    def pairwise_detail() -> Optional[TaskDetail]:
        if (
            isinstance(rate, LegScore)
            and rate.truncated is not None
            and rate.truncated_other is not None
        ):
            return TaskDetail(
                truncated=build_truncation(
                    rate.truncated, rate.truncated_other,
                    max_new_tokens=BEHAVIOURAL_MAX_NEW_TOKENS,
                )
            )
        return None

    return build_task_win(
        "pairwise", 0.5, rate, detail=_task_detail_or_none(pairwise_detail),
        judge_mode=_judge_mode_of("pairwise", judge_reference),
    )


def _extract_lm_score(bench_data: Mapping[str, object]) -> Optional[float]:
    """Pull a single accuracy metric from an lm-eval per-task result block."""
    for key in ("acc,none", "acc_norm,none", "exact_match,none", "em,none"):
        if key in bench_data:
            val = bench_data[key]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
    for key, val in bench_data.items():
        key_str = str(key)
        if "stderr" in key_str or key_str.startswith("alias"):
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _lm_eval_leg2(
    names: List[str],
    base_id: str,
    tuned_id: Optional[str],
    adapter: Optional[str],
    baseline_scores: Mapping[str, float],
    device: Optional[str],
    *,
    load: Optional[_ShipLoad] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Score non-mini benchmarks via the existing lm-eval harness runner."""
    from soup_cli.commands import eval as eval_cmd
    from soup_cli.utils import live_eval

    load = load or _resolve_ship_load(None, device)
    _reject_lm_eval_injection(base_id, "--base")
    base_arg = f"pretrained={base_id}"
    if adapter:
        _reject_lm_eval_injection(adapter, "--adapter")
        tuned_arg = f"pretrained={base_id},peft={adapter}"
    else:
        _reject_lm_eval_injection(str(tuned_id), "--tuned")
        tuned_arg = f"pretrained={tuned_id}"

    base_map: Dict[str, object] = {}
    tuned_map: Dict[str, object] = {}

    with group("suite_eval", side="tuned", suite=",".join(names)):
        tuned_loaded = live_eval.load_model_and_tokenizer(
            base_id if adapter else str(tuned_id), adapter=adapter, device=load.device,
            dtype=load.dtype, quantization=load.quantization,
            quantization_config=load.quantization_config,
        )
        tuned_results = eval_cmd._run_lm_eval(
            tuned_arg, names, None, _LM_EVAL_BATCH_SIZE, load.device, loaded=tuned_loaded,
        )
        del tuned_loaded
    tuned_blocks = tuned_results.get("results", {})
    for name in names:
        score = _extract_lm_score(tuned_blocks.get(name, {}))
        if score is not None:
            tuned_map[name] = score

    base_to_run: List[str] = []
    for name in names:
        if name in baseline_scores:
            base_map[name] = float(baseline_scores[name])
        else:
            base_to_run.append(name)
    if base_to_run:
        with group("suite_eval", side="base", suite=",".join(base_to_run)):
            base_loaded = live_eval.load_model_and_tokenizer(
                base_id, device=load.device, dtype=load.dtype, quantization=load.quantization,
                quantization_config=load.quantization_config,
            )
            base_results = eval_cmd._run_lm_eval(
                base_arg, base_to_run, None, _LM_EVAL_BATCH_SIZE, load.device, loaded=base_loaded,
            )
            del base_loaded
        base_blocks = base_results.get("results", {})
        for name in base_to_run:
            score = _extract_lm_score(base_blocks.get(name, {}))
            if score is not None:
                base_map[name] = score

    return base_map, tuned_map


def _leg2_scores(
    suite_names: List[str],
    base_gen: Callable[[str], str],
    tuned_gen: Callable[[str], str],
    *,
    base_id: str,
    tuned_id: Optional[str],
    adapter: Optional[str],
    baseline_scores: Mapping[str, float],
    device: Optional[str],
    load: Optional[_ShipLoad] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Compute leg-2 ``(base_scores, tuned_scores)`` maps over the general suite.

    Bundled suite names (v0.71.38 — the MCQ/arithmetic *and* the behavioural
    tool-call / JSON-format / safety suites) are scored offline via
    ``gate_suites.score_bundled_suite``; any other name routes through the
    lm-eval override. ``baseline_scores`` supplies base scores directly
    (skipping the base run) for any name it covers.
    """
    from soup_cli.eval.gate_suites import (
        is_bundled_suite,
        score_bundled_suite,
    )

    bundled_names = [n for n in suite_names if is_bundled_suite(n)]
    other_names = [n for n in suite_names if not is_bundled_suite(n)]

    base_map: Dict[str, object] = {}
    tuned_map: Dict[str, object] = {}

    for name in bundled_names:
        with group("suite_eval", side="tuned", suite=name, countable=True):
            tuned_map[name] = score_bundled_suite(name, tuned_gen)
        if name in baseline_scores:
            base_map[name] = float(baseline_scores[name])
        else:
            with group("suite_eval", side="base", suite=name, countable=True):
                base_map[name] = score_bundled_suite(name, base_gen)

    if other_names:
        lm_base, lm_tuned = _lm_eval_leg2(
            other_names, base_id, tuned_id, adapter, baseline_scores, device, load=load,
        )
        base_map.update(lm_base)
        tuned_map.update(lm_tuned)

    # Never silently drop a requested benchmark: a name missing on either side
    # would vanish at the delta intersection and the moat would not see a
    # possible regression. Refuse loudly instead (-> exit 1).
    missing = [n for n in suite_names if n not in base_map or n not in tuned_map]
    if missing:
        raise ValueError(
            f"could not score benchmark(s) on both base and tuned: "
            f"{', '.join(sorted(missing))}"
        )

    return base_map, tuned_map


def _build_task_floor_scorer(
    task_mode: str,
    base_gen: Callable[[str], str],
    *,
    base_id: str,
    task_eval: str,
    judge_model: Optional[str],
    reward_fn: Optional[Callable[..., object]] = None,
    judge_reference: bool = False,
) -> Callable[[], float]:
    """A ``() -> float`` closure scoring the BASE side's leg-1 task axis once.

    Built once (tasks / evaluator resolved a single time) and called per
    noise-floor repeat so the spread reflects run-to-run variance, not setup.
    The judge modes require a judge model; its presence is validated upstream in
    ``_verdict_live``, so a missing one here is a programming error.
    ``judge_reference`` (#2520) makes the floor judge with the same template as
    the leg it guards, so the floor measures the noise of that instrument.
    """
    if judge_reference and task_mode not in JUDGE_TASK_MODES:
        raise ValueError(
            f"--judge-reference applies only to --task-mode judge_score or pairwise, "
            f"not {task_mode}"
        )
    if task_mode == "metric":
        from soup_cli.eval.custom import load_eval_tasks, run_eval

        tasks = load_eval_tasks(task_eval)
        if not tasks:
            raise ValueError(f"task-eval file {task_eval!r} has no tasks")

        def _metric_score() -> float:
            return run_eval(base_id, tasks, generate_fn=base_gen).accuracy

        return _metric_score

    if task_mode == MODE_REWARD:
        # decode-only noise: the reward function is a pure scorer of the generated text
        if reward_fn is None:
            raise ValueError("--task-mode reward needs a reward function to measure its floor")
        reward_scorer = _build_reward_scorer(task_eval, reward_fn)

        def _reward_score() -> float:
            return float(reward_scorer(base_gen, "base"))

        return _reward_score

    if not judge_model:
        raise ValueError(f"--task-mode {task_mode} needs a judge model")
    # Passed only when set, so the builders' call shape is unchanged without it.
    reference_option = {"judge_reference": True} if judge_reference else {}

    if task_mode == "judge_score":
        judge_scorer = _build_judge_scorer(task_eval, judge_model, **reference_option)

        def _judge_score() -> float:
            return judge_scorer(base_gen)

        return _judge_score

    if task_mode == "pairwise":
        pairwise_scorer = _build_pairwise_scorer(task_eval, judge_model, **reference_option)

        def _pairwise_score() -> float:
            # The base judged against itself: expected 0.5 by construction, so
            # the spread over repeats is the combined decode + judge noise (#403).
            return pairwise_scorer(base_gen, base_gen)

        return _pairwise_score

    raise ValueError(f"unknown task mode {task_mode!r}")


def _measure_noise_floor(
    runs: int,
    suite_names: List[str],
    base_gen: Callable[[str], str],
    *,
    base_id: str,
    task_mode: str,
    task_eval: str,
    judge_model: Optional[str],
    forgetting_threshold: float,
    reward_fn: Optional[Callable[..., object]] = None,
    judge_reference: bool = False,
) -> NoiseFloor:
    """Re-run the BASE model ``runs`` times and return the measured spread.

    Greedy decoding is not deterministic on GPU: measured on an H100, the same
    model with no adapter over five runs spread **0.015 strict / 0.020
    format-blind**, against a gate threshold of 0.05. Four of six paired deltas
    in that session sat inside the floor, so the gate was calling differences
    it could not resolve.

    Leg-2 axes are always measured (decode-only). The leg-1 task axis is now
    measured in every mode (#403):

    - ``metric``: the offline scorer, re-run — decode-only noise.
    - ``judge_score``: the base side scored N times through the judge.
    - ``pairwise``: the base model judged against ITSELF, whose expected
      win-rate is 0.5 by construction, so the spread is a directly measured
      quantity, not an inference.
    - ``reward``: the base's generated text scored by the reward function, re-run:
      decode-only noise (the function is a scorer of the text, not a judge).

    In the two judge modes the spread folds the judge's own sampling noise into
    the number, so the returned floor is stamped ``judge_inclusive`` and never
    presented as decode-only. That is why a judge-scored win smaller than the
    judge's own noise no longer counts.

    A ``--baseline`` file is deliberately NOT consulted here even though the
    verdict path uses one: a stored number is not a repeat of this instrument,
    and folding it in would report a spread that was never measured.
    """
    from soup_cli.eval.gate_suites import is_bundled_suite, score_bundled_suite

    bundled = [name for name in suite_names if is_bundled_suite(name)]
    skipped = [name for name in suite_names if not is_bundled_suite(name)]
    if skipped:
        console.print(
            "[yellow]Warning:[/] --noise-floor measures bundled suites only; "
            f"no floor for {escape(', '.join(sorted(skipped)))}"
        )

    judge_inclusive = task_mode in ("judge_score", "pairwise")
    task_score = _build_task_floor_scorer(
        task_mode,
        base_gen,
        base_id=base_id,
        task_eval=task_eval,
        judge_model=judge_model,
        reward_fn=reward_fn,
        judge_reference=judge_reference,
    )

    samples: List[Dict[str, float]] = []
    for index in range(runs):
        console.print(f"[dim]noise floor: base repeat {index + 1}/{runs}[/]")
        run: Dict[str, float] = {}
        for name in bundled:
            with group("suite_eval", side="base", suite=name,
                       repeat=index + 1, countable=True):
                run[name] = score_bundled_suite(name, base_gen)
        with group("task_eval", side="base", repeat=index + 1, countable=True):
            run[TASK_AXIS] = task_score()
        samples.append(run)

    floor = compute_noise_floor(samples, judge_inclusive=judge_inclusive)
    if floor.floors and all(value == 0.0 for _name, value in floor.floors):
        console.print(
            "[dim]noise floor: every axis repeated exactly — this instrument "
            "was deterministic over these runs.[/]"
        )
    _warn_if_floor_widens(floor, forgetting_threshold, source="measured")
    return floor


def _warn_if_floor_widens(
    floor: Optional[NoiseFloor], threshold: float, *, source: str
) -> None:
    """Announce any axis whose floor loosens the gate past ``threshold``.

    Shared by the live path and the ``--evidence`` reader on purpose: an
    evidence-supplied floor widens the gate exactly as much as a measured one,
    and an evidence file is untrusted input, so the quieter of the two paths is
    the one an attacker would choose.
    """
    widened = floor_exceeds_threshold(floor, threshold)
    if not widened:
        return
    detail = ", ".join(f"{for_terminal(name)} {value:.4f}" for name, value in widened)
    console.print(
        f"[yellow]Warning:[/] the {escape(source)} noise floor exceeds "
        f"--forgetting-threshold ({threshold:.4f}) on: {escape(detail)}. "
        "Those axes are gated at their floor, so the gate is LOOSER there "
        "than you asked."
    )


def _parse_suite(general_suite: Optional[str]) -> List[str]:
    from soup_cli.eval.gate_suites import DEFAULT_GENERAL_SUITE

    if not general_suite:
        return list(DEFAULT_GENERAL_SUITE)
    names = [chunk.strip() for chunk in general_suite.split(",")]
    return [name for name in names if name]


def _adapter_is_noop(adapter: str) -> bool:
    """True when every ``lora_B`` in a local adapter is zero, so tuned == base.

    Reuses ``soup adapters check``'s reader but not its verdict, which refuses
    more than this (partly-zero layers, orphans, ...). An adapter with no LoRA
    pairs (VeRA etc.) or a non-zero standalone tensor (saved head, bias) can
    still change the model and is left to the live eval. Hub ids are skipped.
    """
    if not os.path.isdir(adapter):
        return False
    from soup_cli.utils.adapter_check import check_adapter

    try:
        report = check_adapter(adapter)
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
        console.print(
            "[yellow]Warning:[/] could not read the adapter weights to check for an "
            f"all-zero lora_B: {escape(for_terminal(str(exc)))}"
        )
        return False
    return (
        report.total_layers > 0
        and len(report.all_zero_lora_b_layers) == report.total_layers
        and all(
            item.frobenius == 0.0 and not item.has_non_finite
            for item in report.standalone_tensors
        )
    )


def _held_out_win_rate(judge_model: str, pairs: List[Tuple[str, str, str]]) -> float:
    """The new version's pairwise win rate over ``(prompt, old answer, new answer)`` triples."""
    from soup_cli.eval.gate import _parse_judge_url
    from soup_cli.eval.judge import JudgeEvaluator, pairwise_winrate

    provider, model, api_base = _parse_judge_url(judge_model)
    evaluator = JudgeEvaluator(provider=provider, model=model, api_base=api_base)
    return pairwise_winrate(pairs, evaluator)


def _answer_generators(
    base_id: str,
    tuned_id: str,
    base_gen: Callable[[str], str],
    tuned_gen: Callable[[str], str],
    *,
    chat_template_kwargs: Optional[dict] = None,
    system_prompt: Optional[str] = None,
) -> Tuple[Callable[[str], str], Callable[[str], str]]:
    """The two versions again for the gate's questions: the same loaded models, a bigger budget.

    The task eval and the suites generate up to ``BEHAVIOURAL_MAX_NEW_TOKENS`` (256) and keep doing
    so. A corrections or held-out answer may need more to reach the corrected fact, so those
    questions get ``ANSWER_MAX_NEW_TOKENS`` (512, as the consuming application), still greedy.
    The generators are rebuilt on the models ``_resolve_generators`` already loaded
    (``loaded=``), so no weights are read twice and ``--base-adapter`` and the chat-template
    options carry over unchanged. ``system_prompt`` (#3730) carries over the same way, so the
    gate's questions see the system turn the model was scored on.
    """
    from soup_cli.utils import live_eval

    template_options = (
        {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs is not None else {}
    )
    system_prompt_options = (
        {"system_prompt": system_prompt} if system_prompt is not None else {}
    )

    def widen(model_id: str, generator: Callable[[str], str]) -> Callable[[str], str]:
        loaded = getattr(generator, "loaded", None)
        if loaded is None:
            raise ValueError("the live generator does not expose its loaded model")
        return live_eval.make_generator(
            model_id, loaded=loaded, max_new_tokens=ANSWER_MAX_NEW_TOKENS,
            **template_options, **system_prompt_options,
        )

    return widen(base_id, base_gen), widen(tuned_id, tuned_gen)


def _apply_loop_gate(
    verdict: ShipVerdict,
    inputs: GateInputs,
    old_gen: Callable[[str], str],
    new_gen: Callable[[str], str],
    *,
    task_mode: str,
    judge_model: Optional[str],
) -> ShipVerdict:
    """Run the corrections and held-out checks and let them decide (``--gate loop-v2``).

    The old version is ``old_gen`` (the base, or base + ``--base-adapter``) and the new one
    ``new_gen`` (the candidate). A pairwise judge, when ``--task-mode pairwise`` has one, also rates
    the held-out answers; that note is information and never decides.
    """
    console.print(
        f"[dim]Gate {GATE_LOOP_V2}: asking both versions "
        f"{sum(len(edit.paraphrases) for edit in inputs.corrections)} correction question(s) and "
        f"{len(inputs.held_out)} held-out question(s) (up to {ANSWER_MAX_NEW_TOKENS} new tokens "
        "each).[/]"
    )
    # Both versions answer every question one at a time: say where it is every few answers
    # (review 5, F8: a 40 minute gate that printed nothing read as a hang). Counts only.
    asked = 2 * (sum(len(edit.paraphrases) for edit in inputs.corrections) + len(inputs.held_out))
    progress = GateProgress(asked, lambda text: console.print(f"[dim]{for_terminal(text)}[/]"))
    old_gen, new_gen = progress.wrap(old_gen), progress.wrap(new_gen)
    corrections = check_corrections(old_gen, new_gen, inputs.corrections)
    judge_rate = None
    if task_mode == "pairwise" and judge_model:
        judge_rate = partial(_held_out_win_rate, judge_model)
    held_out = check_held_out(old_gen, new_gen, inputs.held_out, judge_rate=judge_rate)
    progress.finish()
    return apply_loop_gate(verdict, corrections, held_out)


def _local_base_dir(base: str, adapter: str) -> str:
    """The base's weights on disk: a local directory, or the cached Hub snapshot.

    Never downloads. The live evaluation has already loaded the base, so a Hub
    base is in the cache at the revision it was loaded from.
    """
    if os.path.isdir(base):
        return base
    from huggingface_hub import snapshot_download

    from soup_cli.utils.run_provenance import base_revision_kwargs, recorded_base_kwargs

    revision = base_revision_kwargs(base) or recorded_base_kwargs(adapter, base)
    return snapshot_download(base, local_files_only=True, **revision)


def _measure_adapter_change(adapter: str, base: str) -> AdapterChange:
    """The adapter's changed fraction for the verdict, or why it is not measured.

    Display only (#2762): no failure here changes the verdict or the exit code.
    """
    if not os.path.isdir(adapter):
        return AdapterChange.not_measured("the adapter is not a local directory")
    try:
        base_dir = _local_base_dir(base, adapter)
    except Exception:  # display only: no failure here may end the run (#2762)
        return AdapterChange.not_measured(
            "the base weights are not in a local directory or the local Hugging Face cache"
        )
    try:
        from soup_cli.utils.adapter_change import measure_adapter_change

        return measure_adapter_change(adapter, base_dir)
    except Exception as exc:  # display only: no failure here may end the run (#2762)
        return AdapterChange.not_measured(f"{type(exc).__name__}: {exc}")


def _verdict_live(
    *,
    base: Optional[str],
    tuned: Optional[str],
    adapter: Optional[str],
    task_eval: Optional[str],
    task_mode: str,
    judge_model: Optional[str],
    general_suite: Optional[str],
    baseline_spec: Optional[str],
    device: Optional[str],
    forgetting_threshold: float,
    noise_floor_runs: Optional[int] = None,
    quantization: Optional[str] = None,
    chat_template_kwargs: Optional[dict] = None,
    base_adapter: Optional[str] = None,
    gate_inputs: Optional[GateInputs] = None,
    before_models: Optional[Callable[[], None]] = None,
    reward_fn: Optional[str] = None,
    judge_reference: bool = False,
    system_prompt: Optional[str] = None,
) -> ShipVerdict:
    """Run a live verdict — validate flags (exit 2), then evaluate (exit 1).

    ``before_models`` runs once the run is known to evaluate (an adapter that changes nothing
    returns before it) and before any model loads: ``ship`` uses it for the checks of the file
    its results are written next to.
    """
    if not base:
        _fail("live run needs --base <model>", _EXIT_USAGE)
    if adapter and tuned:
        _fail("pass --adapter OR --tuned, not both", _EXIT_USAGE)
    if not adapter and not tuned:
        _fail("live run needs --tuned <model> or --adapter <adapter-path>", _EXIT_USAGE)
    if not task_eval:
        _fail("live run needs --task-eval <tasks.jsonl> for the leg-1 task win", _EXIT_USAGE)
    try:
        enforce_under_cwd_and_no_symlink(task_eval, "--task-eval path")
    except (ValueError, TypeError) as exc:
        _fail(str(exc), _EXIT_USAGE)

    suite_names = _parse_suite(general_suite)
    if not suite_names:
        _fail("--general-suite resolved to no benchmarks", _EXIT_USAGE)
    if len(suite_names) > _MAX_SUITE_BENCHMARKS:
        _fail(
            f"--general-suite has too many benchmarks (max {_MAX_SUITE_BENCHMARKS})",
            _EXIT_USAGE,
        )
    for _name in suite_names:
        if "\x00" in _name or len(_name) > _MAX_BENCHMARK_NAME_CHARS:
            _fail(
                "--general-suite names must be null-free and "
                f"< {_MAX_BENCHMARK_NAME_CHARS} chars",
                _EXIT_USAGE,
            )

    # Before --baseline is resolved: a stored base score describes the bare base.
    if base_adapter is not None:
        _validate_base_adapter(
            base_adapter,
            adapter=adapter,
            base_only_flags={"--baseline": bool(baseline_spec)},
            suite_names=suite_names,
        )

    # Resolve --baseline up front so a bad spec (outside cwd / missing file /
    # unknown registry id) is a USAGE error (exit 2), not a runtime error (1).
    baseline_scores: Dict[str, float] = {}
    if baseline_spec:
        from soup_cli.eval.gate import resolve_baseline

        try:
            baseline_scores = resolve_baseline(
                baseline_spec,
                warn=lambda msg: console.print(
                    f"[yellow]Warning:[/] {escape(msg)}"
                ),
            )
        except (ValueError, FileNotFoundError, OSError) as exc:
            _fail(f"--baseline: {exc}", _EXIT_USAGE)

    # Already validated by ``ship()``; re-checked because ``_verdict_live`` is
    # also reachable from tests / the SDK, and an unbounded repeat count here
    # would be an unbounded number of full model passes.
    noise_floor_runs = _validate_noise_floor_flag(noise_floor_runs)

    # Judge modes need a judge model. Validate it BEFORE the base and tuned
    # models load and before the noise floor is measured (it scores the leg-1
    # task axis through the judge as well, #403) — a missing or refused judge
    # URL is a usage error, not a runtime one discovered after a model load.
    if task_mode == "judge_score":
        if not judge_model:
            _fail("--task-mode judge_score needs --judge-model <url>", _EXIT_USAGE)
        _validate_judge_model_url(judge_model)
    elif task_mode == "pairwise":
        if not judge_model:
            _fail("--task-mode pairwise needs --judge-model <url>", _EXIT_USAGE)
        _validate_judge_model_url(judge_model)

    # The reward mode needs its function, and no other mode takes one. The flag is checked (and a
    # file hashed, never run) BEFORE any model loads; the file is only RUN after the run is known
    # to evaluate (an adapter that changes nothing never reaches it).
    reward_target: Optional[_RewardTarget] = None
    if task_mode == MODE_REWARD:
        if reward_fn is None:
            _fail(
                f"--task-mode reward needs --reward-fn <{_REWARD_FN_CHOICES}>", _EXIT_USAGE
            )
        reward_target = _resolve_reward_target(reward_fn)
    elif reward_fn is not None:
        _fail(
            f"--reward-fn applies only with --task-mode reward (got --task-mode {task_mode})",
            _EXIT_USAGE,
        )

    # --judge-reference (#2520): check every task row's ``expected`` before the
    # adapter-noop shortcut and before any model loads, so a bad reference file
    # is a usage error (exit 2) found in seconds, not after a model load. The
    # scorer builders read and check the rows again when they build.
    if judge_reference:
        if task_mode not in JUDGE_TASK_MODES:
            _fail(
                "--judge-reference applies only to --task-mode judge_score or pairwise, "
                f"not {task_mode}",
                _EXIT_USAGE,
            )
        try:
            _task_references(task_eval)
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            _fail(str(exc), _EXIT_USAGE)

    # Read the adapter before either model loads: an all-zero lora_B adds
    # nothing, and the live eval would only reach "task did not improve" (#2410).
    # An empty --adapter / --tuned is absent (the checks above treat "" as not given), so it is
    # recorded as null: an empty string would make the evidence unreadable.
    judged = build_judged(base=base, adapter=adapter or None, tuned=tuned or None)
    # Not with --base-adapter: "tuned == base" no longer holds there (the before side
    # is base + base_adapter), so a zero adapter is a real comparison.
    if adapter and base_adapter is None and _adapter_is_noop(adapter):
        return ShipVerdict(
            decision=DECISION_DONT_SHIP,
            task_win=TaskWin(
                mode=task_mode, base=0.0, tuned=0.0, won=False,
                reward=None if reward_target is None else reward_target.spec,
                judge_mode=_judge_mode_of(task_mode, judge_reference),
            ),
            benchmark_deltas=(),
            failed_rule=FAILED_ADAPTER_NOOP,
            forgetting_threshold=forgetting_threshold,
            soup_version=__version__,
            judged=judged,
            loop_gate=unmeasured_loop_gate(gate_inputs) if gate_inputs is not None else None,
        )

    try:
        load = _resolve_ship_load(quantization, device)
        from soup_cli.eval.gate_suites import is_bundled_suite

        if any(not is_bundled_suite(name) for name in suite_names):
            load = _validate_external_load(load, base, tuned, adapter)
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        _fail(f"live ship load settings: {exc}", _EXIT_USAGE)

    if before_models is not None:
        before_models()
    # the file is run HERE: after the run is known to evaluate, before any model loads
    reward_callable = _load_reward_callable(reward_target) if reward_target is not None else None
    tuned_id = tuned if tuned else base
    # Passed on only when set: the helpers' call shape is unchanged without it.
    reference_option = {"judge_reference": True} if judge_reference else {}
    try:
        base_gen, tuned_gen = _resolve_generators(
            base, tuned, adapter, device, quantization, load=load,
            chat_template_kwargs=chat_template_kwargs, base_adapter=base_adapter,
            system_prompt=system_prompt,
        )

        measured_floor: Optional[NoiseFloor] = None
        if noise_floor_runs is not None:
            measured_floor = _measure_noise_floor(
                noise_floor_runs,
                suite_names,
                base_gen,
                base_id=base,
                task_mode=task_mode,
                task_eval=task_eval,
                judge_model=judge_model,
                forgetting_threshold=forgetting_threshold,
                reward_fn=reward_callable,
                **reference_option,
            )
        if task_mode == "judge_score":
            task_win = _leg1_judge(
                base_gen, tuned_gen, task_eval, judge_model, **reference_option
            )
        elif task_mode == "pairwise":
            task_win = _leg1_pairwise(
                base_gen, tuned_gen, task_eval, judge_model, **reference_option
            )
        elif task_mode == MODE_REWARD:
            task_win = _leg1_reward(
                base_gen, tuned_gen, task_eval, reward_callable, reward_target.spec
            )
        else:
            task_win = _leg1_metric(base_gen, tuned_gen, base, tuned_id, task_eval)
        base_scores, tuned_scores = _leg2_scores(
            suite_names,
            base_gen,
            tuned_gen,
            base_id=base,
            tuned_id=tuned_id,
            adapter=adapter,
            baseline_scores=baseline_scores,
            device=device,
            load=load,
        )
        deltas = compute_benchmark_deltas(
            base_scores,
            tuned_scores,
            forgetting_threshold=forgetting_threshold,
            noise_floor=measured_floor,
        )
        verdict = decide_ship(
            task_win,
            deltas,
            forgetting_threshold=forgetting_threshold,
            noise_floor=measured_floor,
        )
        adapter_change = (
            _measure_adapter_change(adapter, base) if adapter else None
        )
        if gate_inputs is not None:
            # The old side is built from base_gen (base, + --base-adapter when given): the same
            # models that scored the task eval and the suites, so there is no second place to
            # fall back to the bare base. Only the token budget differs.
            old_answers, new_answers = _answer_generators(
                base, tuned_id, base_gen, tuned_gen,
                chat_template_kwargs=chat_template_kwargs,
                system_prompt=system_prompt,
            )
            verdict = _apply_loop_gate(
                verdict, gate_inputs, old_answers, new_answers,
                task_mode=task_mode, judge_model=judge_model,
            )
        return replace(
            verdict,
            numerics=load.numerics,
            adapter_change=adapter_change,
            judged=judged,
            base_adapter=base_adapter,
        )
    except typer.Exit:
        # typer.Exit subclasses RuntimeError — re-raise so in-try _fail() usage
        # errors (exit 3) keep their code instead of being re-coded as exit 1.
        raise
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
        _fail(f"live ship verdict failed: {type(exc).__name__}: {exc}", _EXIT_RUNTIME)


# ---------------------------------------------------------------------------
# Render + exit
# ---------------------------------------------------------------------------

def _push_pr_comment(verdict: ShipVerdict, target: str) -> None:
    """Post the verdict as a GitHub PR comment — best-effort (reuses adapter_pr).

    A comment-posting failure (missing token, ``gh`` not installed, API error)
    must NOT flip the verdict's exit code: the SHIP / DON'T-SHIP decision is the
    gate's contract, and a flaky CI runner should not turn a real SHIP into a
    "runtime error". So transport failures WARN loudly and preserve the exit
    code. The target *shape* is validated up front (a typo is a usage error).
    """
    from soup_cli.utils import adapter_pr
    from soup_cli.utils.ship_verdict import render_ship_pr_markdown

    body = render_ship_pr_markdown(verdict)
    try:
        url = adapter_pr.post_pr_comment(target, body)
    except (RuntimeError, TypeError, ValueError) as exc:
        console.print(
            f"[yellow]Warning:[/] could not post the PR comment to "
            f"{escape(target)}: {escape(str(exc))}"
        )
        return
    console.print(
        f"[green]Posted PR comment to[/] {escape(target)}"
        + (f" -> {escape(url)}" if url else "")
    )


# The task modes that write a per-row file: a rule, a judge or a reward function scores each row
# on its own. ``pairwise`` keeps its verdicts in the judge rows, not here.
_TASK_ROWS_MODES = ("metric", "judge_score", MODE_REWARD)


def _same_directory(first: str, second: str) -> bool:
    def directory(path: str) -> str:
        return os.path.normcase(os.path.dirname(os.path.realpath(path)))

    return directory(first) == directory(second)


def _check_task_rows_target(
    *,
    output: Optional[str],
    emit_evidence: Optional[str],
    task_eval: Optional[str],
    config: Optional[str],
    task_mode: str,
) -> None:
    """Refuse before any model loads a file name the per-row file cannot go under (exit 3).

    The file sits next to ``--output`` and only there: a name it cannot be written under, a file
    of the user's own that it would replace (the task file, the config, the other outputs), or a
    file at its path that soup ship did not write. A run that would write none (``pairwise``,
    an adapter that changes nothing: ``_verdict_live`` calls this after that is known) is not
    asked.
    """
    if not output or task_mode not in _TASK_ROWS_MODES:
        return
    try:
        path = task_rows_path(output)
        named = (
            ("--output", output), ("--emit-evidence", emit_evidence),
            ("--task-eval", task_eval), ("--config", config),
        )
        ensure_distinct_paths(
            [(field, value) for field, value in named if value],
            [("task-rows file", path)],
        )
        ensure_replaceable(path)
    except ValueError as exc:
        _fail(str(exc), _EXIT_USAGE)


def _windows_name(path: str) -> str:
    """The name Windows gives ``path``: case folded, real path, and without the trailing dots
    and spaces it drops from each part of a name (``x.json.`` and ``x.json `` are ``x.json``).

    ``realpath`` keeps those characters while the file does not exist, and ``samefile`` needs
    both files to exist, so two outputs that are not there yet and differ only by them were not
    seen as one file. Off Windows a trailing dot or space belongs to the name and is kept.
    """
    name = os.path.normcase(os.path.realpath(path))
    if os.name != "nt":
        return name
    drive, rest = os.path.splitdrive(name)
    return drive + os.sep.join(part.rstrip(" .") for part in rest.split(os.sep))


def _refuse_output_that_is_an_input(
    *,
    output: Optional[str],
    emit_evidence: Optional[str],
    evidence: Optional[str],
    task_eval: Optional[str],
    config: Optional[str],
    corrections: Optional[str],
    held_out: Optional[str],
    baseline: Optional[str],
    reward_fn: Optional[str],
    train: Union[str, list[str], None] = None,
) -> None:
    """Refuse an output path that is one of the run's input files, or the other output (exit 3).

    ``--output`` and ``--emit-evidence`` are written when the run ends, with the atomic writer,
    which replaces whatever is at the path: ``--output ev.json`` with ``--evidence ev.json``
    would destroy the evidence it had just read, and a live run would evaluate both models and
    then replace the user's task file or config. The check is by real path (``realpath`` and
    ``normcase``, plus ``samefile``: a link, a hard link or a case difference on Windows is the
    same file; on Windows also a trailing dot or space, see :func:`_windows_name`). It runs
    before any model loads and before anything is written: the config and the gate's files are
    read first, to know what the run is; ``--evidence`` and the task file are not. A
    ``--baseline`` or ``--reward-fn`` that is not a file (a ``registry://`` id, a built-in
    reward name) is not a path and is not compared. ``train`` is the ``data.train`` of the parsed
    ``--config``, the training file the provenance hashes: a path, or a list of paths, each of
    which is an input (named ``data.train of --config``, or ``data.train[i] of --config`` for an
    entry of the list, with the path as the config writes it). A relative one is taken relative to
    the working directory, as the hashing does; an entry that is not a file (a Hub dataset id, a
    path that does not exist) is not compared.
    """
    if not output and not emit_evidence:
        return
    named = [
        ("--evidence", evidence), ("--task-eval", task_eval), ("--config", config),
        ("--corrections", corrections), ("--held-out", held_out),
        ("--baseline", baseline), ("--reward-fn", reward_fn),
    ]
    inputs = [
        (flag, value) for flag, value in named
        if value and (flag not in ("--baseline", "--reward-fn") or _is_a_file(value))
    ]
    if isinstance(train, str):
        train_files = [("data.train of --config", train)]
    else:
        train_files = [
            (f"data.train[{index}] of --config", entry) for index, entry in enumerate(train or ())
        ]
    inputs += [
        (flag, value) for flag, value in train_files
        if isinstance(value, str) and value and _is_a_file(value)
    ]
    written = [(flag, value) for flag, value in (
        ("--output", output), ("--emit-evidence", emit_evidence)) if value]
    pairs = [
        (in_flag, in_path, out_flag, out_path)
        for out_flag, out_path in written for in_flag, in_path in inputs
    ]
    if output and emit_evidence:
        pairs.append(("--output", output, "--emit-evidence", emit_evidence))
    try:
        ensure_distinct_paths(inputs, written)
        if output and emit_evidence:
            ensure_distinct_paths([("--output", output)], [("--emit-evidence", emit_evidence)])
        for in_flag, in_path, out_flag, out_path in pairs:
            if _windows_name(in_path) == _windows_name(out_path):
                raise ValueError(
                    f"{out_flag} {quote_path(out_path)} is the same file as "
                    f"{in_flag} {quote_path(in_path)}; choose a different {out_flag}"
                )
    except ValueError as exc:
        _fail(str(exc), _EXIT_USAGE)


def _is_a_file(value: str) -> bool:
    try:
        return os.path.isfile(value)
    except (OSError, ValueError):
        return False


def _emit_and_exit(
    verdict: ShipVerdict,
    output: Optional[str],
    *,
    emit_evidence: Optional[str] = None,
    provenance: Optional[Mapping[str, object]] = None,
    push: Optional[str] = None,
) -> None:
    console.print(render_ship_panel(verdict))
    # The per-row file goes first so the verdict can name it only when it exists. Each requested
    # output is attempted independently: one failed path must not hide another useful artifact or
    # suppress the explicitly requested best-effort PR comment.
    records = verdict.task_win.detail.records if verdict.task_win.detail is not None else None
    rows_pointer: Optional[str] = None
    write_errors: list[str] = []
    if output and records:
        try:
            rows_path = write_task_rows(records, output)
            rows_pointer = os.path.basename(task_rows_path(output))
            console.print(
                f"[green]Wrote task rows[/] {escape(for_terminal(rows_path))} "
                f"({len(records)} rows; it holds your prompts and the answers)"
            )
        except (OSError, ValueError, TypeError) as exc:
            write_errors.append(
                f"cannot write the task rows next to --output: {type(exc).__name__}: {exc}"
            )
    if output:
        try:
            atomic_write_text(
                json.dumps(verdict_to_dict(verdict, task_rows=rows_pointer), indent=2),
                output, field="output",
            )
            console.print(f"[green]Wrote[/] {escape(output)}")
        except (OSError, ValueError, TypeError) as exc:
            write_errors.append(f"cannot write --output: {type(exc).__name__}: {exc}")
    if emit_evidence and verdict.failed_rule == FAILED_ADAPTER_NOOP:
        # Nothing was measured; 0.0 placeholder scores must not replay as evidence.
        console.print("[yellow]Warning:[/] no scores were measured; evidence not written")
    elif emit_evidence:
        try:
            # The evidence names the file only when it sits in the evidence's own directory (the
            # pointer is a bare name, resolved next to the file that holds it).
            payload = verdict_to_evidence(
                verdict,
                provenance=provenance,
                task_rows=(
                    rows_pointer
                    if rows_pointer is not None and _same_directory(emit_evidence, output)
                    else None
                ),
            )
            atomic_write_text(
                json.dumps(payload, indent=2), emit_evidence, field="emit-evidence"
            )
            console.print(f"[green]Wrote evidence[/] {escape(emit_evidence)}")
        except (OSError, ValueError, TypeError) as exc:
            write_errors.append(
                f"cannot write --emit-evidence: {type(exc).__name__}: {exc}"
            )
    # Reported before the push: a transport error escaping _push_pr_comment must not swallow them.
    for message in write_errors:
        console.print(f"[red]Error:[/] {escape(for_terminal(message))}")
    # Post the PR comment BEFORE the DON'T-SHIP exit so a regression is still
    # announced on the PR (the gate then blocks with exit 2).
    if push:
        _push_pr_comment(verdict, push)
    if write_errors and verdict.decision == DECISION_SHIP:
        raise typer.Exit(code=_EXIT_RUNTIME)
    if verdict.decision != DECISION_SHIP:
        raise typer.Exit(code=_EXIT_DONT_SHIP)


# ---------------------------------------------------------------------------
# CLI entrypoint (callback so `soup ship <opts>` needs no subcommand)
# ---------------------------------------------------------------------------

@app.callback(invoke_without_command=True)
@jsonl_command
def ship(
    ctx: typer.Context,
    progress: Optional[str] = typer.Option(
        None, "--progress", help="Opt-in JSONL progress on stderr (jsonl).",
    ),
    base: Optional[str] = typer.Option(
        None, "--base", help="Base model id/path (the 'before')."
    ),
    tuned: Optional[str] = typer.Option(
        None, "--tuned", help="Tuned model id/path (a separate 'after' model)."
    ),
    adapter: Optional[str] = typer.Option(
        None, "--adapter", help="LoRA adapter path (tuned = base + this adapter)."
    ),
    base_adapter: Optional[str] = typer.Option(
        None,
        "--base-adapter",
        help="LoRA adapter applied to the base side (before = base + this adapter), "
        "e.g. the current production version. Live run with --adapter only.",
    ),
    task_eval: Optional[str] = typer.Option(
        None, "--task-eval", help="JSONL of leg-1 task-win eval tasks."
    ),
    task_mode: str = typer.Option(
        "metric",
        "--task-mode",
        help="Leg-1 mode: metric | judge_score | pairwise (judge win-rate) | reward (a "
        "reward function scores each answer; needs --reward-fn).",
    ),
    reward_fn: Optional[str] = typer.Option(
        None,
        "--reward-fn",
        help="Reward function for --task-mode reward: accuracy | format | verifiable:math | "
        "verifiable:json_schema | path/to/file.py. A .py file is EXECUTED as Python code on "
        "this machine (it must sit under the working directory and not be a symlink): only use "
        "a file you trust. It is called once per row and returns one number in [0, 1]; the "
        "verdict is decided on the mean.",
    ),
    noise_floor: Optional[int] = typer.Option(
        None,
        "--noise-floor",
        help=(
            f"Re-run the BASE model N times ({MIN_NOISE_FLOOR_RUNS}-"
            f"{MAX_NOISE_FLOOR_RUNS}) to measure what this instrument can "
            "resolve, print it beside the verdict, and refuse to call any "
            "delta smaller than the measured floor significant. Costs N extra "
            "base passes. The leg-1 task floor is measured in every --task-mode; "
            "in judge_score / pairwise each repeat is N extra JUDGE passes "
            "(N x the judge API calls), and the floor is labelled decode + judge."
        ),
    ),
    judge_model: Optional[str] = typer.Option(
        None,
        "--judge-model",
        help="Judge model URL for --task-mode judge_score or pairwise.",
    ),
    general_suite: Optional[str] = typer.Option(
        None,
        "--general-suite",
        help="Comma list of leg-2 benchmarks (default: the bundled offline suite "
        "— MCQ/arithmetic + tool-call/JSON/safety; non-bundled names route "
        "through lm-eval).",
    ),
    baseline: Optional[str] = typer.Option(
        None,
        "--baseline",
        help="registry://<id> or stamped JSON of base leg-2 scores (skips base run). "
        "Unstamped or scorer_revision-mismatched baselines warn once — re-measure "
        "so both sides share one scorer scale (#404).",
    ),
    forgetting_threshold: float = typer.Option(
        DEFAULT_FORGETTING_THRESHOLD,
        "--forgetting-threshold",
        help="Max allowed leg-2 drop in absolute points before DON'T SHIP.",
    ),
    evidence: Optional[str] = typer.Option(
        None, "--evidence", help="JSON of pre-computed scores (offline, no model load)."
    ),
    output: Optional[str] = typer.Option(
        None, "--output", "-o", help="Write the verdict JSON to this path."
    ),
    emit_evidence: Optional[str] = typer.Option(
        None,
        "--emit-evidence",
        help="Write the scores in the --evidence INPUT schema so this run can be "
        "replayed offline (output-is-input). With --config it also STAMPS the "
        "config's provenance onto the emitted evidence.",
    ),
    config: Optional[str] = typer.Option(
        None,
        "--config",
        help="soup.yaml whose eval.ship block supplies defaults (CLI flags win). "
        "With --evidence alone it GATES (refuses evidence whose config_sha drifted "
        "from this config, or whose numerics family does not match); with "
        "--emit-evidence it STAMPS this config's provenance.",
    ),
    require_provenance: bool = typer.Option(
        False, "--require-provenance",
        help="Strict offline drift check: requires --evidence, --config, --adapter and task eval. "
        "Compare artifact/task/source bytes, suite version and effective verdict policy.",
    ),
    data_sha256: Optional[str] = typer.Option(
        None, "--data-sha256",
        help="Caller-asserted training-data SHA-256 for emitted/strict evidence; "
        "not proof of which bytes trained the model.",
    ),
    push: Optional[str] = typer.Option(
        None,
        "--push",
        help="Post the verdict as a GitHub PR comment (owner/repo#N). Auth via "
        "GITHUB_TOKEN / GH_TOKEN; needs the `gh` CLI.",
    ),
    device: Optional[str] = typer.Option(
        None, "--device", help="Device for the live run (cuda / cpu)."
    ),
    chat_template_kwargs: Optional[str] = typer.Option(
        None, "--chat-template-kwargs",
        help='Live chat-template variables as a JSON object, e.g. {"enable_thinking":false}.',
    ),
    system_prompt: Optional[str] = typer.Option(
        None, "--system-prompt",
        help="System prompt prepended to every live eval prompt (the system turn the model was "
        "trained with, when the training rows carry a `system` field; #3730). Empty / "
        "whitespace-only strings are rejected. Refused with --evidence.",
    ),
    gate: Optional[str] = typer.Option(
        None,
        "--gate",
        help="Decision gate: loop-v2 = SHIP needs --corrections learned, --held-out edits not "
        "significantly worse and the suites holding (live runs check inputs; --evidence replays "
        "stored gate results; task win is information only).",
    ),
    corrections: Optional[str] = typer.Option(
        None,
        "--corrections",
        help="JSONL of corrections for --gate loop-v2: {edit_id, expected, original, "
        "paraphrases}. Check 1 asks both versions every paraphrase.",
    ),
    held_out: Optional[str] = typer.Option(
        None,
        "--held-out",
        help="JSONL of held-out edits for --gate loop-v2: {edit_id, prompt, expected, original}. "
        "Check 2: the new version must not be significantly worse on them.",
    ),
    judge_reference: bool = typer.Option(
        False, "--judge-reference",
        help="Show the judge each task's `expected` answer as a reference "
        "(--task-mode judge_score or pairwise; live runs only).",
    ),
) -> None:
    """Decide SHIP / DON'T SHIP for a fine-tune (exit 0 = SHIP, 2 = DON'T)."""
    if progress is not None and progress != "jsonl":
        _fail("--progress must be jsonl", _EXIT_USAGE)
    if adapter is not None and os.path.isdir(adapter):
        _screen_adapter_weights(adapter, "--adapter")
    if base_adapter is not None:
        # The flags that never reach _verdict_live (it re-runs this check with the
        # config-resolved --baseline and --general-suite, which only it sees).
        _validate_base_adapter(
            base_adapter,
            adapter=adapter,
            base_only_flags={
                "--evidence": bool(evidence),
                "--require-provenance": require_provenance,
                "--emit-evidence": bool(emit_evidence),
            },
        )
    gate_inputs = _prepare_loop_gate(
        gate, corrections, held_out, is_evidence=bool(evidence),
    )
    soup_config = None
    from soup_cli.utils.run_provenance import warn_stopped_inputs
    from soup_cli.utils.ship_provenance import (
        check_binding,
        loop_gate_payload_sha256,
        validate_data_identity,
    )

    try:
        validate_data_identity(data_sha256)
    except ValueError as exc:
        _fail(str(exc), _EXIT_USAGE)
    if require_provenance and (not evidence or config is None or not adapter or tuned):
        _fail("--require-provenance needs --evidence, --config and a local --adapter", _EXIT_USAGE)
    if data_sha256 is not None and not (emit_evidence or require_provenance):
        _fail("--data-sha256 needs --emit-evidence or --require-provenance", _EXIT_USAGE)
    template_kwargs = _parse_chat_template_kwargs(chat_template_kwargs)
    if evidence and chat_template_kwargs is not None:
        _fail("--chat-template-kwargs applies only to a live run, not --evidence", _EXIT_USAGE)
    if evidence and system_prompt is not None:
        _fail("--system-prompt applies only to a live run, not --evidence", _EXIT_USAGE)
    if system_prompt is not None and (
        not isinstance(system_prompt, str) or not system_prompt.strip()
    ):
        # ``system_prompt`` is a Typer string option, so a non-string would have to come
        # through a test or programmatic caller; the public surface still rejects it with
        # the same exit code as a typo of a similar-named flag, named explicitly.
        _fail("--system-prompt must be a non-empty string", _EXIT_USAGE)
    if evidence and judge_reference:
        _fail("--judge-reference applies only to a live run, not --evidence", _EXIT_USAGE)
    # `is not None` (not truthiness): an explicit empty --config must fail loud
    # through _parse_ship_config, not silently disable the staleness gate.
    if config is not None:
        soup_config, ship_cfg = _parse_ship_config(config)
        if ship_cfg is not None:
            if _flag_is_default(ctx, "task_eval") and ship_cfg.task_eval is not None:
                task_eval = ship_cfg.task_eval
            if _flag_is_default(ctx, "task_mode"):
                task_mode = ship_cfg.task_mode
            if (
                _flag_is_default(ctx, "reward_fn") and ship_cfg.reward_fn is not None
                and task_mode == MODE_REWARD and (not evidence or require_provenance)
            ):
                # inherited only by a run that uses it: the mode is the effective one (a flag
                # that overrides the mode leaves a dormant config function unread and never run)
                # and the run is live, or an offline one that only hashes the file to compare it
                # (--require-provenance); a plain replay never reads or runs the config's file
                reward_fn = ship_cfg.reward_fn
            if _flag_is_default(ctx, "general_suite") and ship_cfg.general_suite is not None:
                general_suite = ship_cfg.general_suite
            if _flag_is_default(ctx, "judge_model") and ship_cfg.judge_model is not None:
                judge_model = ship_cfg.judge_model
            if _flag_is_default(ctx, "baseline") and ship_cfg.baseline is not None:
                baseline = ship_cfg.baseline
            if _flag_is_default(ctx, "forgetting_threshold"):
                forgetting_threshold = ship_cfg.forgetting_threshold
            if _flag_is_default(ctx, "noise_floor") and ship_cfg.noise_floor is not None:
                # A config floor is a live-measurement request just like the CLI
                # flag: _validate_noise_floor_flag re-checks bounds below, and the
                # --evidence guard refuses it there exactly as it refuses the flag
                # (a floor is measured against a live base, nothing to run
                # offline; a floor already in the evidence is applied on read).
                noise_floor = ship_cfg.noise_floor

    _validate_task_mode_flag(task_mode)
    if reward_fn is not None and evidence:
        # an offline run: the live path checks the pair in _verdict_live, before any model loads
        if task_mode != MODE_REWARD:
            _fail(
                f"--reward-fn applies only with --task-mode reward (got --task-mode {task_mode})",
                _EXIT_USAGE,
            )
        if not require_provenance:
            _fail(
                "--reward-fn applies only to a live run (the evidence names the reward function "
                "it was scored with, and an offline replay never runs a file)",
                _EXIT_USAGE,
            )
    # After the config fill: the task mode can come from eval.ship.task_mode.
    if judge_reference and task_mode not in JUDGE_TASK_MODES:
        _fail(
            "--judge-reference applies only to --task-mode judge_score or pairwise, "
            f"not {task_mode}",
            _EXIT_USAGE,
        )
    threshold = _validate_threshold_flag(forgetting_threshold)
    noise_floor = _validate_noise_floor_flag(noise_floor)
    # Before any model loads and before anything is written: an output may not replace one of
    # the inputs.
    _refuse_output_that_is_an_input(
        output=output, emit_evidence=emit_evidence, evidence=evidence, task_eval=task_eval,
        config=config, corrections=corrections, held_out=held_out, baseline=baseline,
        reward_fn=reward_fn, train=soup_config.data.train if soup_config is not None else None,
    )

    # Fail a mistyped --push target FAST (usage error) — before computing the
    # verdict — so a typo can't waste a live run; the actual POST later is
    # best-effort and never changes the verdict's exit code.
    if push is not None:
        from soup_cli.utils.adapter_pr import parse_pr_target

        try:
            parse_pr_target(push)
        except (ValueError, TypeError) as exc:
            _fail(f"--push: {exc}", _EXIT_USAGE)

    # config_sha is cheap (hashes only the config dict); the full provenance
    # (incl. data_sha over the training file) is built lazily, only when we
    # actually --emit-evidence.
    config_sha = _config_sha_of(soup_config) if soup_config is not None else None
    binding: Optional[Dict[str, object]] = None

    def current_reward() -> Optional[RewardSpec]:
        # the reward function as it is on disk NOW (named and hashed, never run): what an offline
        # gate compares with the evidence (a live run takes it from its verdict instead)
        if task_mode != MODE_REWARD or reward_fn is None:
            return None
        return _resolve_reward_target(reward_fn).spec

    def capture_binding(
        mode: str, names: List[str], floor_runs: Optional[int],
        reward: Optional[RewardSpec] = None,
        loop_gate_sha256: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, object]:
        return _compute_ship_binding(
            soup_config, adapter=adapter, task_eval=task_eval, suite_names=names,
            task_mode=mode, judge_model=judge_model, threshold=threshold,
            noise_floor_runs=floor_runs, data_sha256=data_sha256, reward=reward,
            gate=gate, loop_gate_sha256=loop_gate_sha256,
            system_prompt=system_prompt,
        )

    if evidence:
        # An offline verdict loads no model, so there is nothing to repeat. A
        # floor already recorded IN the evidence is still honoured on read —
        # this rejects only the request to MEASURE one that cannot be measured.
        if noise_floor is not None:
            _fail(
                "--noise-floor measures repeats of a live base model and has "
                "nothing to run under --evidence; a floor recorded in the "
                "evidence file is applied automatically",
                _EXIT_USAGE,
            )
        try:
            payload = _load_evidence(evidence)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _fail(f"cannot read --evidence: {exc}", _EXIT_USAGE)
        # --config has two intents here:
        #   * GATE (no --emit-evidence): verify this committed evidence is bound
        #     to the committed config — refuse if config_sha drifted or is absent,
        #     or if the numerics family does not match (#367).
        #   * PRODUCER (--emit-evidence): STAMP the config's provenance onto these
        #     scores (raw scores from an external eval tool -> bound evidence), so
        #     the input is NOT required to already carry a matching provenance.
        if config_sha is not None and (not emit_evidence or require_provenance):
            _check_evidence_staleness(payload, config_sha)
            assert soup_config is not None  # config_sha is computed from it
            _check_evidence_numerics(
                payload, _expected_numerics_family(soup_config)
            )
        # Decode/validate the complete evidence before its floor enters the
        # canonical policy encoder. Raw JSON may contain non-finite numbers.
        verdict = _verdict_from_evidence(payload, forgetting_threshold=threshold, gate=gate)
        recorded_runs = verdict.noise_floor.runs if verdict.noise_floor is not None else None
        gate_sha = (
            loop_gate_payload_sha256(verdict_to_evidence(verdict))
            if verdict.loop_gate is not None
            else None
        )
        if require_provenance:
            if task_mode == MODE_REWARD and reward_fn is None:
                _fail(
                    "--require-provenance with --task-mode reward needs --reward-fn (the file "
                    "the evidence was scored with is compared; it is hashed, never run)",
                    _EXIT_USAGE,
                )
            binding = capture_binding(
                task_mode, _parse_suite(general_suite), recorded_runs, current_reward(),
                loop_gate_sha256=gate_sha,
            )
            try:
                check_binding(payload, binding)
            except ValueError as exc:
                _fail(str(exc), _EXIT_USAGE)
        if emit_evidence and binding is None:
            # External scores are explicitly caller-trusted, not a claim that this
            # command evaluated a model. Bind the actual supplied axes/mode (and the reward
            # function the evidence names: nothing was run here).
            binding = capture_binding(
                verdict.task_win.mode, [item.name for item in verdict.benchmark_deltas],
                recorded_runs, verdict.task_win.reward,
                loop_gate_sha256=gate_sha,
            )
        recorded = payload.get("provenance")
        stopped_input = warn_stopped_inputs(
            adapter if require_provenance or emit_evidence else None,
            evidence_stopped=isinstance(recorded, dict)
            and recorded.get("training_status") == "stopped",
            stderr=progress != "jsonl",
        )
    elif base or tuned or adapter or task_eval:
        if emit_evidence:
            # without the reward function: that is added from the verdict below, so the file is
            # read once by the run and not again for the binding
            binding = capture_binding(
                task_mode, _parse_suite(general_suite), noise_floor,
                system_prompt=system_prompt,
            )
        verdict = _verdict_live(
            base=base,
            tuned=tuned,
            adapter=adapter,
            task_eval=task_eval,
            task_mode=task_mode,
            judge_model=judge_model,
            general_suite=general_suite,
            baseline_spec=baseline,
            device=device,
            forgetting_threshold=threshold,
            noise_floor_runs=noise_floor,
            quantization=_live_eval_quantization_from_config(soup_config),
            reward_fn=reward_fn,
            before_models=lambda: _check_task_rows_target(
                output=output, emit_evidence=emit_evidence, task_eval=task_eval, config=config,
                task_mode=task_mode,
            ),
            **({"chat_template_kwargs": template_kwargs} if template_kwargs is not None else {}),
            **({"base_adapter": base_adapter} if base_adapter is not None else {}),
            **({"gate_inputs": gate_inputs} if gate_inputs is not None else {}),
            **({"judge_reference": True} if judge_reference else {}),
            **({"system_prompt": system_prompt} if system_prompt is not None else {}),
        )
        stopped_input = warn_stopped_inputs(
            base, tuned, adapter, base_adapter, stderr=progress != "jsonl",
        )
        if emit_evidence:
            if binding != capture_binding(
                task_mode, _parse_suite(general_suite), noise_floor,
                system_prompt=system_prompt,
            ):
                _fail(
                    "provenance input changed during live evaluation; re-run before emitting",
                    _EXIT_USAGE,
                )
            # the function the verdict records is the one the binding names (one source of truth)
            binding = _bind_reward(binding, verdict.task_win.reward)
            binding = _bind_loop_gate(binding, verdict)
    else:
        _fail(
            "provide --evidence <json> for an offline verdict, or "
            "--base + (--tuned|--adapter) + --task-eval for a live run",
            _EXIT_USAGE,
        )

    # Full provenance (incl. data_sha) is only needed when writing evidence.
    # Always stamp scorer revision on emit (#404), even without --config.
    provenance: Optional[Dict[str, object]] = None
    if emit_evidence:
        from soup_cli.eval.gate import current_baseline_stamp

        provenance = dict(current_baseline_stamp())
        if soup_config is not None:
            provenance.update(_compute_provenance(soup_config))
        provenance["binding"] = binding
        if stopped_input:
            provenance["training_status"] = "stopped"
    _emit_and_exit(
        verdict, output, emit_evidence=emit_evidence, push=push, provenance=provenance
    )


__all__ = ["app", "ship"]
