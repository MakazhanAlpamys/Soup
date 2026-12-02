"""Shared pytest fixtures and helpers."""

import functools
import gc
import json
import os
import re
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from tests import _source_scan

# MLX runs float32 matmuls at TF32 precision by default (``MLX_ENABLE_TF32``,
# ml-explore/mlx#3860). On an Apple M6 GPU that puts a float32 matmul about 1e-2
# off, so the native MLX tests' float32 oracles fail there (#2385). MLX reads the
# variable once, at its first matmul, so it is set here, before any test runs one;
# an explicit MLX_ENABLE_TF32=1 is left alone.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

# Hosted macOS can stall when a Gloo process group looks for an interface by host name,
# until the group timeout (test_multipack_distributed on 2026-11-30, see #3539). Workers are
# spawned from here and inherit the loopback interface; an explicit value is left alone.
if sys.platform == "darwin":
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

#: The skip message for a ``gpu``-marked test on a machine without CUDA (#833).
GPU_SKIP_REASON = "needs a CUDA device (run the GPU subset with: pytest -m gpu --no-cov)"


def _probe_initial_device_count() -> int:
    """Probe the visible CUDA device count before any test initialises CUDA (#1128).

    Under CUDA_VISIBLE_DEVICES="", PyTorch may report device_count() == 0 pre-init
    but report 1 if a CUDA tensor is allocated post-init. Pinning the pre-init
    count at session start keeps the gpu marker deterministic across the suite.
    """
    try:
        import torch
    except Exception:
        return 0
    try:
        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001 — broken CUDA install or driver
        return 0


_INITIAL_CUDA_DEVICE_COUNT: int = _probe_initial_device_count()


def _cuda_device_available() -> bool:
    """Check if a usable CUDA device was visible at session start (#1128)."""
    return _INITIAL_CUDA_DEVICE_COUNT > 0


@functools.lru_cache(maxsize=None)
def cuda_available() -> bool:
    """The build probe for test bodies; the gpu marker uses _cuda_device_available() (#833).

    Fifteen modules had grown a private copy of this, and nine of them turned it
    into an identical ``requires_cuda`` skipif, so ``pytest -m gpu`` had nothing
    to select. Gate a test that needs CUDA with ``@pytest.mark.gpu`` (optionally
    ``@pytest.mark.gpu(reason="...")``) rather than calling this in a skip;
    ``tests/test_issue833_gpu_marker.py`` holds that line.
    """
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 — a broken CUDA install counts as no CUDA
        return False


@functools.lru_cache(maxsize=None)
def mps_is_the_accelerator() -> bool:
    """True on Apple Silicon with no CUDA, where ``TrainingArguments`` picks ``mps`` (#1355)."""
    if cuda_available():
        return False
    try:
        import torch

        backend = getattr(torch.backends, "mps", None)
        return bool(backend is not None and backend.is_available())
    except Exception:  # noqa: BLE001 — a broken torch install counts as no MPS
        return False


def accelerator_device() -> str:
    """The device ``TrainingArguments`` picks by itself: cuda, else mps, else cpu (#1355).

    A streamed-model test that runs a trainer step builds on it, so model and batches agree;
    building on ``cpu`` on an MPS host fails the first step on a device mismatch.
    """
    if cuda_available():
        return "cuda"
    return "mps" if mps_is_the_accelerator() else "cpu"


#: Rich/Pygments emit SGR escapes *between* the tokens of one logical line, so a
#: multi-token substring like "modality: text" is absent from raw output and
#: yaml.safe_load rejects \x1b outright (#633). 38 test files had grown their
#: own copy of this regex; new code should import this one.
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: "str | None") -> str:
    """Return ``text`` with SGR escape sequences removed."""
    return _ANSI_ESCAPE.sub("", text or "")


class InlineThread(threading.Thread):
    """A ``threading.Thread`` whose ``start()`` runs its target on the calling thread.

    For a test that has to see a side effect of a background thread (``soup ui`` opening the
    browser) without waiting for one: ``patch("threading.Thread", InlineThread)``.

    It subclasses the real class on purpose. While the patch is live, anything else that builds
    a thread reaches ``Thread.__init__`` through that name: ``threading.Timer.__init__`` does,
    and a leftover background timer from an earlier test (a canary buffer retrying a failed
    flush) builds one on its own thread. A ``MagicMock`` standing there has its ``side_effect``
    cleared by that call from Python 3.13 on (``unittest.mock`` stopped reading the properties
    of the spec, so the call no longer raises), and the test's own thread then never runs.
    """

    def start(self) -> None:
        self.run()


#: Why a ``requires_symlink`` test was skipped. It names the account's missing capability, not
#: the platform: Windows creates symlinks fine with Developer Mode on or when elevated, which is
#: how the Windows CI cells run them (#832).
SYMLINK_SKIP_REASON = "this account cannot create symlinks (enable Developer Mode or run elevated)"


@functools.lru_cache(maxsize=None)
def can_symlink() -> bool:
    """Whether this process can create a symlink. Probed once per session."""
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "target")
        with open(target, "w", encoding="utf-8"):
            pass
        try:
            os.symlink(target, os.path.join(tmp, "link"))
        except (OSError, NotImplementedError, AttributeError):
            return False
    return True


#: Why a ``requires_hardlink`` test was skipped (#1158).
HARDLINK_SKIP_REASON = "this filesystem does not support hard links"


@functools.lru_cache(maxsize=None)
def can_hardlink() -> bool:
    """Whether this filesystem/account supports creating hard links (#1158).

    Probed once per session.
    """
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "target")
        with open(target, "w", encoding="utf-8"):
            pass
        try:
            os.link(target, os.path.join(tmp, "link"))
        except (OSError, NotImplementedError, AttributeError):
            return False
    return True


def pytest_collection_finish(session: pytest.Session) -> None:
    """Keep the collected items out of every later garbage collection.

    Each worker collects the whole suite and keeps it to the end: about 2.5 million tracked
    objects. Every ``gc.collect()`` in a test (accelerate and the HF Trainer call it) walked all
    of them, 1.5 s on a Linux box and much longer on a macOS runner short of memory. Frozen
    objects are still alive and still freed when their reference count reaches zero; only a
    cycle that was made before this point and dies later is not collected any more.
    """
    gc.collect()
    gc.freeze()


def pytest_runtest_setup(item: pytest.Item) -> None:
    """The one collection hook. All capability markers go through here (#832, #833, #1158).

    pytest calls a plugin hook once per definition, and a module can only hold one
    ``pytest_runtest_setup`` -- a second ``def`` silently replaces the first, taking its
    marker with it. Keeping the checks in one function is what makes that impossible
    rather than merely unlikely, so add the next capability marker here too.
    """
    gpu = item.get_closest_marker("gpu")
    if gpu is not None and not _cuda_device_available():
        why = gpu.kwargs.get("reason")
        pytest.skip(f"{GPU_SKIP_REASON}: {why}" if why else GPU_SKIP_REASON)

    if item.get_closest_marker("requires_symlink") is not None and not can_symlink():
        pytest.skip(SYMLINK_SKIP_REASON)

    if item.get_closest_marker("requires_hardlink") is not None and not can_hardlink():
        pytest.skip(HARDLINK_SKIP_REASON)


@pytest.fixture(autouse=True)
def _isolate_experiments_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the experiments DB at a per-test temp file.

    The MCP capacity gate now reads persisted runs from the tracker (issue
    #402), so a test must not see 'running' rows left in the real
    ``~/.soup/experiments.db`` by earlier tests or by the developer's own runs.
    A test that needs a specific DB overrides ``SOUP_DB_PATH`` itself; this only
    provides a clean, isolated default.
    """
    monkeypatch.setenv("SOUP_DB_PATH", str(tmp_path / "experiments.db"))


@pytest.fixture(autouse=True)
def _no_ambient_tool_auth_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test without ``SOUP_TOOL_AUTH_TOKEN`` from the developer's shell.

    ``soup serve --tool-auth-token`` reads it, so an exported token would turn a test
    of a refused bind, or of a route without a token, into one that passes the check.
    A test that needs it sets it itself.
    """
    monkeypatch.delenv("SOUP_TOOL_AUTH_TOKEN", raising=False)


@pytest.fixture(autouse=True)
def _no_hub_model_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the VRAM estimate's model-shape reader off the Hugging Face cache and Hub.

    ``model_shape.read_model_shape`` (#2049) reads ``config.json`` from a local
    directory, then the Hugging Face cache, then the Hub. A test that names a Hub
    model would otherwise get a different shape on a machine that has it cached, and
    reach the network on one that does not. A local model directory is still read.
    A test of the cache or Hub path patches these two functions back itself.
    """
    from soup_cli.utils import model_shape

    monkeypatch.setattr(model_shape, "_hub_lookup", lambda repo, **_kw: (None, None))
    monkeypatch.setattr(model_shape, "_hub_param_count", lambda repo, **_kw: None)


@pytest.fixture(autouse=True)
def _no_loop_vram_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the loop's ``quantization: auto`` off the GPU: no CUDA device is visible.

    The sft recipe's ``auto`` measures free VRAM when the train stage renders its config
    (``utils/loop_quantization.py``). Left alone it would answer differently on a machine
    with a card, and create a CUDA context on it. A test of the rule patches
    ``free_vram_bytes`` itself.
    """
    from soup_cli.utils import loop_quantization

    monkeypatch.setattr(loop_quantization, "free_vram_bytes", lambda: None)


@pytest.fixture(autouse=True)
def _no_loop_tokenizer_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the loop's ``data.max_length`` measurement from starting a tokenizer child.

    The sft / dpo / kto train stage measures the longest row of the dataset it built with the
    base model's tokenizer, in a short-lived child that imports transformers (and torch) and
    may reach the Hub (``utils/loop_max_length.py``). Left alone every test that renders the
    recipe would pay seconds for it and depend on the network. The measurement answers "could
    not measure" here, which leaves the schema default in the recipe; a test of the
    measurement patches ``_measure_in_child`` itself.
    """
    from soup_cli.utils import loop_max_length

    def refuse(base: str, data_path: str, method: str):
        raise loop_max_length.MeasureFailedError("no tokenizer is loaded in a test")

    monkeypatch.setattr(loop_max_length, "_measure_in_child", refuse)


@pytest.fixture(autouse=True)
def _no_ambient_windows_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep layer streaming's Windows commit pre-flight off this machine's real counters.

    ``utils.windows_commit.read_commit_info`` reads the system commit total and limit,
    and the staging pre-flight falls back to pageable staging when they are tight. A
    test that drives the setup path with a simulated CUDA device would otherwise get a
    different ``pin=`` on a Windows box with little commit left than on one with plenty.
    A test of the check patches the reader (and ``_on_windows``) itself.
    """
    from soup_cli.utils import windows_commit

    monkeypatch.setattr(windows_commit, "read_commit_info", lambda: None)


@pytest.fixture(autouse=True)
def _restore_working_directory():
    """Put the working directory back after every test.

    Some tests call ``os.chdir(tmp_path)`` and never return, and others open
    ``src/soup_cli/...`` by a path relative to the repository root. In file
    order the first kind happens to run after the second, so nothing fails.
    A pytest-xdist worker can run them the other way round, and the relative
    opens then raise ``FileNotFoundError``.
    """
    before = os.getcwd()
    yield
    os.chdir(before)


@pytest.fixture(autouse=True, scope="module")
def _release_scanned_sources():
    """Drop what a source-scanning guard parsed once its module is done.

    ``tests/_source_scan.py`` lets a guard keep the parsed trees of the files it walked,
    so that the module's next test does not parse them again. Every tree of
    ``src/soup_cli`` is 283 MB of private bytes, and while they are alive every
    ``gc.collect()`` in the worker walks them, so they go when the module goes.
    """
    yield
    _source_scan.release()


@pytest.fixture
def aten_half_matmuls(monkeypatch: pytest.MonkeyPatch):
    """Keep a CPU bf16/fp16 step off oneDNN and off MKL's half-precision GEMMs.

    For a test that runs a real step under CPU autocast: its half-precision matmuls
    run on ATen's precompiled kernels instead, and attention runs in fp32. Two routes
    in such a step pick their instruction set at run time from the library's own CPU
    probe:

    * a bf16 matmul whose ``m*n*k`` exceeds 16**3 goes to oneDNN whenever oneDNN
      reports bf16 for the CPU (an AVX-512 or AVX2-VNNI-2 host), and to ATen's
      precompiled ``gemm`` otherwise (``mkldnn_gemm``,
      ``aten/src/ATen/native/mkldnn/Matmul.cpp``); fp16 goes the same way;
    * the fused CPU SDPA kernel multiplies its bf16/fp16 blocks with MKL's
      ``cblas_gemm_bf16bf16f32`` / ``cblas_gemm_f16f16f32`` (``MKL_VERBOSE=1`` logs
      128 ``GEMM_BF16BF16F32`` calls in one step of #1235's test).

    On part of GitHub's ``windows-latest`` fleet the first such matmul, a oneDNN one,
    kills the interpreter with ``0xc000001d`` (main CI run 36251313755), while the
    same hosts run fp32 training (MKL SGEMM) and bf16 element-wise ops (ATen) without
    a fault. ``torch.backends.mkldnn.enabled = False`` sends the first route to ATen
    (it also gates the SDPA brgemm), and SDPA's math backend upcasts q/k/v to fp32,
    which puts attention on the SGEMM an fp32 run already uses.

    Unlike ``skip_on_windows_ci`` the test keeps running on every cell under the same
    autocast. A box without AVX-512 never reached oneDNN here anyway
    (``ONEDNN_VERBOSE=1`` logs no primitive for these steps).
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    monkeypatch.setattr(torch.backends.mkldnn, "enabled", False)
    with sdpa_kernel([SDPBackend.MATH]):
        yield


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Create a temp directory with sample training data."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def sample_alpaca_data(tmp_data_dir: Path) -> Path:
    """Create a sample alpaca-format JSONL file."""
    path = tmp_data_dir / "train.jsonl"
    samples = [
        {
            "instruction": "What is Python?",
            "input": "",
            "output": "Python is a programming language.",
        },
        {
            "instruction": "Explain gravity",
            "input": "",
            "output": "Gravity is a fundamental force.",
        },
        {
            "instruction": "Translate hello to Spanish",
            "input": "hello",
            "output": "hola",
        },
    ]
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    return path


@pytest.fixture
def sample_config(tmp_path: Path, sample_alpaca_data: Path) -> Path:
    """Create a sample soup.yaml config."""
    config_path = tmp_path / "soup.yaml"
    config_path.write_text(
        f"""base: meta-llama/Llama-3.1-8B-Instruct
task: sft
data:
  train: {sample_alpaca_data}
  format: alpaca
  val_split: 0.1
training:
  epochs: 1
  lr: 2e-5
  batch_size: 1
  lora:
    r: 8
    alpha: 16
  quantization: 4bit
output: {tmp_path / 'output'}
""",
        encoding="utf-8",
    )
    return config_path


def make_cli_runner(**extra_kwargs):
    """Return a CliRunner that keeps stderr separated from stdout on Click 8.1 and 8.2+ (#1551).

    On Click 8.1, CliRunner interleaves stderr into result.output unless created with
    mix_stderr=False. On Click 8.2+, mix_stderr was removed from CliRunner.__init__ and
    result.stdout is separated by default while result.output contains interleaved streams.
    Inspect Typer's runner rather than Click's version because Typer can vendor Click.
    The signature allows both versions to produce a clean result.stdout.
    """
    import inspect

    from typer.testing import CliRunner

    kwargs = dict(extra_kwargs)
    if "mix_stderr" in inspect.signature(CliRunner).parameters and "mix_stderr" not in kwargs:
        kwargs["mix_stderr"] = False
    return CliRunner(**kwargs)
