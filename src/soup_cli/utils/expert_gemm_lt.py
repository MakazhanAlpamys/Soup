"""Optional cuBLASLt execution for a segmented, frozen BF16 expert."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import sysconfig
import tempfile
import threading
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from soup_cli.utils.tool_paths import find_tool

FIELD = "training.stream_expert_gemm='lt_fused'"
MAX_VISIT_ROWS = 128
ROW_ALIGNMENT = 128  # BF16 values in a 256-byte row stride.
HEURISTIC_LIMIT = 32
SOURCE_DIR = Path(os.path.realpath(__file__)).parent
NVCC = "nvcc.exe" if sys.platform == "win32" else "nvcc"
_BUILD_LOCK = threading.Lock()


class ExactGemmUnavailableError(RuntimeError):
    """The requested exact expert GEMM cannot run on this setup."""


def check_supported(device: Any) -> None:
    """Check the selected device and the ATen reduction version without building anything."""
    import torch

    if (
        torch.device(device).type != "cuda"
        or not torch.cuda.is_available()
        or torch.version.cuda is None
    ):
        raise ExactGemmUnavailableError(f"{FIELD} requires a CUDA device")
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 0):
        raise ExactGemmUnavailableError(
            f"{FIELD} requires CUDA sm_80 or newer (found sm_{major}{minor})"
        )
    if not re.match(r"^2\.14(?:\.|\+|$)", str(torch.__version__)):
        raise ExactGemmUnavailableError(
            f"{FIELD} requires PyTorch 2.14.x (found {torch.__version__})"
        )


def visit_supported(counts: tuple[int, ...], gate_up: Any, down: Any) -> bool:
    """Large visits use the native segmented path. Raw Lt rows must be aligned."""
    if sum(counts) > MAX_VISIT_ROWS:
        return False
    sizes = (
        ("hidden size", gate_up.shape[1]),
        ("gate/up size", gate_up.shape[0]),
        ("expert intermediate size", down.shape[1]),
    )
    unaligned = [f"{name}={size}" for name, size in sizes if size % ROW_ALIGNMENT]
    if unaligned:
        raise ExactGemmUnavailableError(
            f"{FIELD} requires projection widths aligned to {ROW_ALIGNMENT} BF16 values "
            f"({ROW_ALIGNMENT * 2} bytes); found {', '.join(unaligned)}"
        )
    return True


class AlgoTable:
    """Find an Lt algorithm that reproduces native bits and cache the result, including misses."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.entries: dict[tuple[Any, ...], Any] = {}
        self.chosen: dict[tuple[Any, ...], list[Any]] = {}
        self.generators: dict[Any, Any] = {}

    def sample(self, like: Any, rows: int, width: int) -> Any:
        import torch

        if like.device not in self.generators:
            self.generators[like.device] = torch.Generator(device=like.device).manual_seed(0)
        return torch.randn(
            rows, width, device=like.device, generator=self.generators[like.device],
        ).to(like.dtype)

    def lookup(self, x: Any, weight: Any, transposed: bool) -> Any:
        import torch

        form = (weight.device, weight.dtype, tuple(weight.shape), transposed)
        key = (*form, x.shape[0])
        if key in self.entries:
            return self.entries[key]

        rhs = weight.t() if transposed else weight
        expected = (x @ rhs).view(torch.int16)
        probes = []
        candidates = self.chosen.setdefault(form, [])

        def matches(algo: Any) -> bool:
            try:
                if not torch.equal(self.backend.matmul(x, weight, transposed, algo).view(
                    torch.int16,
                ), expected):
                    return False
                if not probes:
                    for scale in (0.5, 2.0, 4.0):
                        probe = self.sample(x, *x.shape).mul_(scale)
                        probes.append((probe, (probe @ rhs).view(torch.int16)))
                return all(torch.equal(
                    self.backend.matmul(probe, weight, transposed, algo).view(torch.int16), want,
                ) for probe, want in probes)
            except RuntimeError:
                return False

        algo = next((candidate for candidate in candidates if matches(candidate)), None)
        if algo is None:
            algo = next((candidate for candidate in self.backend.heuristics(x, weight, transposed)
                         if matches(candidate)), None)
            if algo is not None:
                candidates.append(algo)
        self.entries[key] = algo
        return algo


class LtBackend:
    def __init__(self, module: Any) -> None:
        self.module = module
        self.context = module.ExpertContext()

    def heuristics(self, x: Any, weight: Any, transposed: bool) -> Any:
        return self.module.heuristics(x, weight, transposed, HEURISTIC_LIMIT).unbind(0)

    def matmul(self, x: Any, weight: Any, transposed: bool, algo: Any) -> Any:
        return self.module.matmul(x, weight, transposed, algo)

    def register_algo(
        self, out_cols: int, inner: int, transposed: bool, rows: int, algo: Any,
    ) -> None:
        self.context.register_algo(out_cols, inner, transposed, rows, algo.tolist())

    def expert_forward(self, *args: Any) -> Any:
        return self.context.expert_forward(*args)

    def expert_backward(self, *args: Any) -> Any:
        return self.context.expert_backward(*args)


class FusedExpert:
    """One lazy build, algorithm table and scratch owner per streamed model."""

    def __init__(self, device: str, *, strict: bool) -> None:
        self.device = device
        self.strict = strict
        self._lock = threading.Lock()
        self._loaded = False
        self._backend: LtBackend | None = None
        self._table: AlgoTable | None = None
        self._registered: set[tuple[int, int, bool, int]] = set()

    def backend(self) -> LtBackend | None:
        with self._lock:
            if not self._loaded:
                self._backend = load_extension(self.device, strict=self.strict)
                self._loaded = True
            return self._backend

    def prepare(
        self, hidden: Any, gate_up: Any, down: Any, counts: tuple[int, ...],
    ) -> LtBackend | None:
        import torch

        if not (
            hidden.is_cuda and hidden.dtype == torch.bfloat16 and hidden.dim() == 2
            and gate_up.device == down.device == hidden.device
            and gate_up.dtype == down.dtype == hidden.dtype
            and gate_up.is_contiguous() and down.is_contiguous()
        ):
            return None
        if not visit_supported(counts, gate_up, down):
            return None
        backend = self.backend()
        if backend is None:
            return None
        with self._lock:
            if self._table is None:
                self._table = AlgoTable(backend)
            table = self._table
            for rows in dict.fromkeys(counts):
                samples = {}
                for weight, transposed in ((gate_up, True), (down, True),
                                            (down, False), (gate_up, False)):
                    out_cols, inner = weight.shape if transposed else reversed(weight.shape)
                    key = (out_cols, inner, transposed, rows)
                    if key in self._registered:
                        continue
                    if inner not in samples:
                        samples[inner] = table.sample(weight, rows, inner)
                    algo = table.lookup(samples[inner], weight, transposed)
                    if algo is None:
                        return None
                    backend.register_algo(*key, algo)
                    self._registered.add(key)
        return backend


def load_extension(device: str, *, strict: bool) -> LtBackend | None:
    """A failed fused build is fatal in strict mode. Otherwise warn once and retry with ATen."""
    try:
        return _build_extension(device, kernels=True)
    except Exception as exc:
        failure = f"{FIELD} extension build failed: {_build_detail(exc)}"
        if strict:
            raise ExactGemmUnavailableError(failure) from exc

    from rich.console import Console

    try:
        backend = _build_extension(device, kernels=False)
    except Exception as exc:
        backend = None
        fallback = (
            f"using native segmented GEMMs (ATen extension build failed: {_build_detail(exc)})"
        )
    else:
        fallback = "using the ATen CUDA extension"
    # The build detail is compiler output, not ours: control bytes and markup are neutralised.
    from soup_cli.utils.terminal import for_terminal

    Console(stderr=True).print(
        f"[yellow]Warning:[/] {for_terminal(failure)}; {for_terminal(fallback)}", soft_wrap=True
    )
    return backend


def _build_detail(exc: Exception) -> str:
    detail = str(exc).strip() or type(exc).__name__
    lines = detail.splitlines()
    # Keep the actual compiler or linker diagnostic if Ninja included one.
    error = next((line.strip() for line in lines[1:] if re.search(
        r"error|not found|no such file|cannot find|unresolved", line, re.IGNORECASE,
    )), "")
    return f"{lines[0]} ({error})" if error else lines[0]


def _sources(*, kernels: bool) -> list[str]:
    files = [SOURCE_DIR / "expert_gemm_lt.cpp"]
    if kernels:
        files.append(SOURCE_DIR / "expert_gemm_lt.cu")
    for source in files:
        if not source.is_file():
            raise RuntimeError(f"installed CUDA extension source is missing: {source.name}")
    return [str(source) for source in files]


def _cuda_roots(cpp: Any) -> tuple[Path, ...]:
    roots = []
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or cpp.CUDA_HOME
    if home:
        roots.append(Path(home))
    nvcc = find_tool(NVCC)
    if nvcc:
        roots.append(Path(nvcc).parent.parent)
    spec = find_spec("nvidia")
    if spec:
        for namespace in spec.submodule_search_locations or ():
            roots.extend(sorted(path for path in Path(namespace).iterdir() if path.is_dir()))
    return tuple(dict.fromkeys(roots))


@dataclass(frozen=True)
class BuildSpec:
    home: Path
    includes: list[str]
    lt: Path
    runtime: Path


def _build_spec(cpp: Any, cuda_version: str, *, kernels: bool) -> BuildSpec:
    compiler = cpp.get_cxx_compiler()
    if not find_tool(compiler):
        raise RuntimeError("no C++ compiler found")
    if not cpp.is_ninja_available():
        raise RuntimeError("Ninja is required")
    roots = _cuda_roots(cpp)
    nvcc_home = next((root for root in roots if (root / "bin" / NVCC).is_file()), None)
    if kernels and nvcc_home is None:
        raise RuntimeError("nvcc was not found")

    includes = [root / "include" for root in roots]
    names = ["cublasLt.h", "cublas_api.h", "cuda_runtime.h", "cuda.h"]
    if kernels:
        names.append("cuda_bf16.h")
    headers = {}
    for name in names:
        location = next(
            (include / name for include in includes if (include / name).is_file()), None,
        )
        if location is None:
            raise RuntimeError(f"CUDA headers are missing: {name}")
        headers[name] = location

    major = cuda_version.split(".")[0]
    for header, macro, divisor in (("cublas_api.h", "CUBLAS_VER_MAJOR", 1),
                                    ("cuda.h", "CUDA_VERSION", 1000)):
        found = re.search(
            rf"^\s*#\s*define\s+{macro}\s+(\d+)",
            headers[header].read_text(encoding="utf-8", errors="replace"), re.MULTILINE,
        )
        if found and str(int(found[1]) // divisor) != major:
            raise RuntimeError(f"CUDA headers ({header}) do not match PyTorch CUDA {cuda_version}")

    if nvcc_home is not None and kernels:
        nvcc = nvcc_home / "bin" / NVCC
        try:
            version = subprocess.run(
                [str(nvcc), "--version"], capture_output=True, text=True, check=True, timeout=10,
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"nvcc could not run: {exc}") from exc
        release = re.search(r"release (\d+)\.", version)
        if not release or release[1] != major:
            raise RuntimeError(f"nvcc does not match PyTorch CUDA {cuda_version}")

    multiarch = sysconfig.get_config_var("MULTIARCH") or ""
    layouts = ("lib64", "lib/x64", f"lib/{multiarch}", "lib")
    libdirs = [root / lib for root in roots for lib in layouts]
    libraries = []
    for name in ("cublasLt", "cudart"):
        filenames = (f"{name}.lib",) if sys.platform == "win32" else (
            f"lib{name}.so.{major}", f"lib{name}.so",
        )
        library = next((lib / file for lib in libdirs for file in filenames
                        if (lib / file).is_file()), None)
        if library is None:
            raise RuntimeError(f"CUDA linker library {name} was not found")
        libraries.append(library)

    include_dirs = [include for include in includes if include.is_dir()]
    include_dirs.extend(include / "cccl" for include in includes if (include / "cccl").is_dir())
    return BuildSpec(
        nvcc_home or headers["cuda_runtime.h"].parent.parent,
        [str(include) for include in include_dirs], *libraries,
    )


def _build_extension(device: str, kernels: bool) -> LtBackend:
    import torch
    from torch.utils import cpp_extension

    sources = _sources(kernels=kernels)
    with _BUILD_LOCK, tempfile.TemporaryDirectory(prefix="soup-expert-gemm-") as staging:
        spec = _build_spec(cpp_extension, str(torch.version.cuda), kernels=kernels)
        if sys.platform == "win32":
            ldflags = [str(spec.lt), f"/LIBPATH:{spec.runtime.parent}"]
        else:
            runtime_dir = spec.runtime.parent
            if not (runtime_dir / "libcudart.so").is_file():
                # PyTorch adds -lcudart. Provide the wheel's versioned runtime under that name
                # in a private directory for the build.
                runtime_dir = Path(staging)
                (runtime_dir / "libcudart.so").symlink_to(spec.runtime)
            ldflags = [shlex.quote(flag) for flag in (
                str(spec.lt), f"-L{runtime_dir}", f"-Wl,-rpath,{spec.lt.parent}",
                f"-Wl,-rpath,{spec.runtime.parent}",
            )]

        flags = ["-DSOUP_EXPERT_GEMM_CUDA_KERNELS"] if kernels else []
        original_home = cpp_extension.CUDA_HOME
        original_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        major, minor = torch.cuda.get_device_capability(device)
        arch = original_arch or f"{major}.{minor}"
        # cpp_extension's JIT cache does not hash TORCH_CUDA_ARCH_LIST.
        arch_key = sha256(arch.encode()).hexdigest()[:12]
        variant = "cuda" if kernels else "aten"
        cpp_extension.CUDA_HOME = str(spec.home)
        try:
            os.environ["TORCH_CUDA_ARCH_LIST"] = arch
            module = cpp_extension.load(
                name=f"soup_expert_gemm_lt_{variant}_{arch_key}",
                sources=sources, with_cuda=True, extra_include_paths=spec.includes,
                extra_ldflags=ldflags, extra_cflags=flags, extra_cuda_cflags=flags,
            )
        finally:
            cpp_extension.CUDA_HOME = original_home
            if original_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = original_arch
    return LtBackend(module)
