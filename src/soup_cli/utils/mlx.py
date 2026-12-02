"""MLX backend utilities — detection + hardware info + batch size estimation.

MLX is Apple's ML framework for Apple Silicon (M1-M4 chips). This module
provides feature detection and helpers so the rest of Soup can opportunistically
enable MLX training paths without hard-depending on the ``mlx`` package.
"""

from __future__ import annotations

import os
import platform
from typing import Any, Optional

#: macOS ships sysctl at this fixed location.
_MACOS_SYSCTL = "/usr/sbin/sysctl"


def rng_snapshot() -> list:
    """Copy the keys held by MLX's actual random generator."""
    import mlx.core as mx

    return [mx.array(value) for value in mx.random.state]


def restore_rng(state: list) -> None:
    """Restore the generator's keys without replacing its state object."""
    import mlx.core as mx

    # 0.31 exposes a list; 0.32 exposes a read-only RandomState view. Rebinding
    # mx.random.state does NOT restore MLX's internal generator in either case.
    for current, saved in zip(mx.random.state, state, strict=True):
        current[:] = saved


def detect_mlx() -> bool:
    """Return True if the ``mlx`` package is importable on this machine.

    This does **not** check for Apple Silicon hardware — use ``get_mlx_info``
    for a full detection report.
    """
    try:
        import mlx  # noqa: F401
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def detect_mlx_vlm() -> bool:
    """Return True if the optional ``mlx_vlm`` package is importable."""
    try:
        import mlx_vlm  # noqa: F401
    except ImportError:
        return False
    return True


def import_mlx_vlm() -> Any:
    """Lazily import and return the ``mlx_vlm`` package (#1982)."""
    try:
        import mlx_vlm
    except ImportError as exc:
        raise ImportError(
            'mlx-vlm is not installed. Install it with: pip install "soup-cli[mlx-vision]"'
        ) from exc
    return mlx_vlm


def is_apple_silicon() -> bool:
    """Return True if the current machine is an Apple Silicon Mac."""
    return platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")


def get_mlx_version() -> Optional[str]:
    """Return the MLX version string, or None if not installed.

    The top-level ``mlx`` package does not export ``__version__`` — it lives on
    ``mlx.core`` (and in distribution metadata), so reading ``mlx.__version__``
    always reported "unknown" (#659). Try the canonical surface first, fall
    back to importlib.metadata, and only report "unknown" as a last resort.
    """
    try:
        import mlx.core

        version = getattr(mlx.core, "__version__", None)
        if version:
            return str(version)
    except ImportError:
        pass

    try:
        from importlib.metadata import version as _dist_version

        return _dist_version("mlx")
    except Exception:  # noqa: BLE001 — no package, no metadata, or missing dist
        return None


def get_chip_info() -> dict[str, str]:
    """Best-effort chip detection for Apple Silicon Macs."""
    info: dict[str, str] = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
    }
    if not is_apple_silicon():
        return info

    try:
        import subprocess  # noqa: S404 — used with list args only
        result = subprocess.run(  # noqa: S603
            [_MACOS_SYSCTL, "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if result.returncode == 0:
            info["chip"] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    return info


def get_unified_memory_bytes() -> Optional[int]:
    """Return total unified memory in bytes, or None if unavailable."""
    if not is_apple_silicon():
        return None
    try:
        import subprocess  # noqa: S404
        result = subprocess.run(  # noqa: S603
            [_MACOS_SYSCTL, "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if result.returncode == 0:
            return int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def get_mlx_working_set_bytes() -> Optional[int]:
    """Metal's recommended working-set size in bytes, or None if it cannot be read.

    The most the GPU should hold at once on Apple Silicon, below the total unified
    memory; ``soup profile`` checks a run's fit against it (#2049). Newer mlx has
    ``mlx.core.device_info``; older releases only ``mlx.core.metal.device_info``.
    """
    if not is_apple_silicon() or not detect_mlx():
        return None
    try:
        import mlx.core as mx

        reader = getattr(mx, "device_info", None) or mx.metal.device_info
        value = reader().get("max_recommended_working_set_size")
    except Exception:  # noqa: BLE001 - no Metal device, or an mlx without the call
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def get_mlx_info() -> dict[str, Any]:
    """Return a full MLX detection report suitable for ``soup doctor``."""
    available = detect_mlx()
    info: dict[str, Any] = {
        "available": available,
        "version": get_mlx_version(),
        "apple_silicon": is_apple_silicon(),
        "chip": get_chip_info(),
        "unified_memory_bytes": get_unified_memory_bytes(),
    }
    return info


def estimate_mlx_batch_size(
    model_params_b: float,
    unified_memory_bytes: int,
    max_length: int,
    quantization: str = "4bit",
) -> int:
    """Rough batch-size estimator for MLX training.

    Uses the same heuristic as ``utils.gpu.estimate_batch_size`` but scaled
    for Apple Silicon unified memory. Returns at least 1.
    """
    bytes_per_param = {"4bit": 0.5, "8bit": 1.0, "none": 2.0}.get(quantization, 2.0)
    model_bytes = model_params_b * 1e9 * bytes_per_param
    activation_budget = max(0, unified_memory_bytes - model_bytes * 1.6)
    # Rough: 2 bytes per token × seq × hidden * 4 (q/k/v/o) + grads
    tokens_cost = max_length * 2.0 * 4096 * 4 * 1.5
    if tokens_cost <= 0:
        return 1
    batch = int(activation_budget / tokens_cost)
    return max(1, min(batch, 32))


def mlx_revision_binding_reason() -> str | None:
    """Return why native train cannot bind HF identity, or None when qualified.

    Inspect the provider already imported by mlx-lm, not MLXLM_USE_MODELSCOPE:
    changing that variable later does not change its download receiver. Do not
    initialize a process group merely to qualify optional run metadata.
    """
    from soup_cli.utils.launcher import is_in_distributed

    if is_in_distributed() or any(key in os.environ for key in (
        "LOCAL_RANK", "MLX_RANK", "MLX_HOSTFILE", "OMPI_COMM_WORLD_RANK",
        "PMI_RANK", "PMIX_RANK",
    )):
        return "MLX distributed launcher is not qualified for revision binding"
    for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "MLX_WORLD_SIZE",
                "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        try:
            if int(os.environ.get(key, "1")) != 1:
                return "MLX distributed launcher is not qualified for revision binding"
        except ValueError:
            return "MLX launcher size is not qualified for revision binding"
    try:
        from huggingface_hub import snapshot_download
        from mlx_lm import load, utils

        if load is utils.load and utils.snapshot_download is snapshot_download:
            return None
    except (ImportError, AttributeError):
        pass
    return "MLX loader provider is not qualified as Hugging Face Hub"


def load_mlx_model(
    model_path: str,
    quantization: str = "4bit",
    model_config: Optional[dict[str, Any]] = None,
    return_config: bool = False,
) -> tuple[Any, ...]:
    """Thin wrapper around ``mlx_lm.load`` (lazy import).

    ``quantization`` is informational: MLX models are typically already
    quantized at build time (e.g. ``mlx-community/...-4bit``), so this
    parameter is currently advisory and is not forwarded to ``mlx_lm.load``.
    ``return_config`` also returns the effective loaded model config for standalone saves.
    """
    from soup_cli.utils.mlx_embedding import refuse_embedding_artifact

    refuse_embedding_artifact(model_path)

    del quantization  # advisory only — MLX models are pre-quantized
    from mlx_lm import load

    from soup_cli.utils.run_provenance import base_revision_kwargs

    kwargs: dict[str, Any] = dict(base_revision_kwargs(model_path))
    if model_config is not None:
        kwargs["model_config"] = model_config
    if return_config:
        kwargs["return_config"] = True
    return load(model_path, **kwargs)
