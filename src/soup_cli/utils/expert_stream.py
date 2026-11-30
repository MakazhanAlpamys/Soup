"""Expert-granularity streaming for MoE decoder layers.

Layer streaming moves one decoder layer at a time, so the largest layer bounds
the card. A DeepSeek-V3-class MoE layer is mostly routed experts: one Kimi K2
layer (384 experts of 3 x 7168 x 2048) is ~9 GB at NF4, larger than an 8 GB
card on its own. Here the routed experts of a MoE layer live in their own file,
one tensor pair per expert, and the layer's experts module is replaced by
``StreamedExperts``: it loads each expert the router picked, uses it, and drops
it. The decoder-layer pool then carries only the dense part (attention, norms,
router, shared expert).

Numerics: ``StreamedExperts`` follows transformers' eager experts loop op for
op (the same body in ``DeepseekV3Experts``, ``OlmoeExperts``,
``Qwen3MoeExperts``, ``MixtralExperts``), so it equals a resident module run
with ``experts_implementation="eager"`` bit for bit, forward and backward.
Expert weights are frozen; the backward needs only the gradient of the
expert's input, so it fetches the expert again and recomputes the expert MLP
on a local graph. Inside a checkpointed decoder layer that is three reads of
every routed-to expert per step (forward, recompute, backward).

``two_reads=True`` makes it two. The routing multiply moves inside the expert's
autograd node, which then saves only the expert's input and routing weights. The
decoder layer's checkpoint gets :func:`two_read_checkpoint_contexts`: during its
recompute the MoE block's router hands back the forward's top-k decisions instead
of selecting again, and each expert node saves its inputs without reading the
expert. The backward reads each expert once and differentiates the same graph
the eager loop does, so the numbers do not change.

What it buys: the VRAM bound, nothing else. ``benchmarks/probe-moe-expert-coverage.md``
measured that a training step routes to 96.7-100% of the experts of a layer, so
an expert-streamed step reads at least the bytes a layer-streamed step reads.

``StreamedExperts`` reads through either an ``ExpertFetcher`` (a fresh dequantised copy per
use) or an ``ExpertBufferPool`` (one bounded arena leased one expert at a time, with optional
read-ahead, packed transfer and a host cache). Both give the same numbers. Two more levers, off
by default, change how the hit experts are found and not what is computed: ``grouped_expert_routes``
and ``fast_row_gather``.
"""

from __future__ import annotations

import functools
import math
import sys
import threading
import types
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from itertools import zip_longest
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple

from soup_cli.utils import expert_shard as _expert_shard
from soup_cli.utils.expert_shard import (  # noqa: F401 - storage layer, re-exported
    _MAX_EXPERT_BYTES,
    _MAX_EXPERTS,
    DOWN,
    EXPERT_LAYOUT_PER_EXPERT,
    EXPERT_PARTS,
    GATE_UP,
    ExpertShardInfo,
    ExpertShardReader,
    _checked_shape,
    _expected_tensors,
    _stored_torch_dtype,
    aligned_staging,
    expert_key,
    expert_shard_name,
    write_expert_shard,
)

#: The storage limits now live in ``expert_shard``, where the reader and writer
#: read them. This module used to own them, and callers (tests, probes) set them
#: here; a set on this module is forwarded so that keeps working.
_FORWARDED_LIMITS = frozenset({"_MAX_EXPERTS", "_MAX_EXPERT_BYTES"})


class _ForwardingModule(types.ModuleType):
    def __setattr__(self, name: str, value: Any) -> None:
        if name in _FORWARDED_LIMITS:
            setattr(_expert_shard, name, value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _ForwardingModule

#: Per thread, the two-read checkpoint scopes entered and not yet left, innermost
#: last. The forward enters one on the caller's thread, a recompute on the thread
#: that runs the backward.
_SCOPES = threading.local()


def expert_bytes(
    shapes: Mapping[str, Tuple[int, ...]], *, dtype_bytes: int, quantised: bool
) -> Tuple[int, int]:
    """(stored bytes, dense compute bytes) of ONE expert.

    Stored NF4 is half a byte per weight plus one fp32 absmax per 64-weight
    block (the nested statistics are smaller still and not counted).
    """
    weights = sum(shape[0] * shape[1] for shape in shapes.values())
    dense = weights * dtype_bytes
    if not quantised:
        return dense, dense
    stored = weights // 2 + (weights // 64) * 4
    return stored, dense


def expert_stream_vram_bytes(
    shapes: Mapping[str, Tuple[int, ...]], *, dtype_bytes: int, quantised: bool
) -> int:
    """Peak VRAM the expert path adds to a step, for the pre-flight.

    One expert's packed copy plus its dense weights, twice: the backward holds
    the expert it recomputes while the caching allocator may still keep the
    previous one's blocks.
    """
    stored, dense = expert_bytes(shapes, dtype_bytes=dtype_bytes, quantised=quantised)
    packed = stored if quantised else 0
    return 2 * (packed + dense)


class ExpertFetcher:
    """Turns stored expert tensors into dense weights on the compute device.

    Owns the one host staging buffer every reader it serves reads into, so a
    60-layer store costs one expert's span of host RAM, not sixty. Not
    thread-safe: one fetch at a time (the streamed forward and backward are
    sequential); a concurrent fetch would overwrite the staging under another.
    """

    def __init__(self, *, device: str, dtype: str, codes: Optional[Mapping[str, Any]] = None):
        self.device = device
        self.dtype = dtype
        self.codes = dict(codes or {})
        self._staging_owner: Any = None
        self._staging: Any = None

    def _staging_for(self, reader: ExpertShardReader) -> Any:
        if self._staging is None or self._staging.numel() < reader.max_span:
            self._staging_owner, self._staging = aligned_staging(reader.max_span)
        return self._staging

    def fetch(self, reader: ExpertShardReader, expert: int) -> Tuple[Any, Any]:
        from soup_cli.utils.layer_stream_runtime import _torch_dtype, rebuild_quant_state

        host = reader.read_host(expert, self._staging_for(reader))
        target = _torch_dtype(self.dtype)
        dense = []
        for part in EXPERT_PARTS:
            key = expert_key(expert, part)
            spec = reader.quant_specs.get(part)
            if spec is None:
                # copy=True: on a CPU target `.to` would hand back the staging
                # view, which the next read overwrites.
                dense.append(host[key].to(device=self.device, dtype=target, copy=True))
                continue
            from bitsandbytes.functional import dequantize_4bit

            moved = {
                name: tensor.to(self.device, copy=True)
                for name, tensor in host.items()
                if name == key or name.startswith(key + "::")
            }
            state = rebuild_quant_state(key, moved, spec, self.codes)
            dense.append(dequantize_4bit(moved[key], quant_state=state).to(target))
        return dense[0], dense[1]


@dataclass(frozen=True)
class ExpertBufferPlan:
    """Tensor storage in a single expert slot; independent of expert count.

    Weight bytes include arena padding, dense output, packed tensors, statistics,
    shared code tables and explicit nested-statistics scratch. Activations,
    backend workspaces and CUDA context/allocator reservations are separate.
    """

    dense_bytes: int
    packed_and_stats_bytes: int
    code_bytes: int
    scratch_bytes: int
    padding_bytes: int
    weight_bytes: int
    host_staging_bytes: int
    #: Bytes of the one contiguous region at the front of the arena that a packed transfer
    #: fills with a single copy; zero for the default per-component copies.
    packed_region_bytes: int = 0
    #: Pinned host bytes a packed transfer stages that region in (outside ``weight_bytes``).
    host_pinned_bytes: int = 0


TRANSFERS = ("sync", "packed")


def _check_transfer(transfer: Any) -> None:
    if transfer not in TRANSFERS:
        raise ValueError("transfer must be 'sync' or 'packed'")


def _buffer_layout(
    reader: ExpertShardReader, dtype: str, transfer: str = "sync"
) -> Tuple[ExpertBufferPlan, list]:
    import torch

    from soup_cli.utils.layer_stream_runtime import _torch_dtype
    from soup_cli.utils.safetensors_reader import SECTOR_BYTES

    _check_transfer(transfer)
    if dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("expert compute dtype must be float32, float16 or bfloat16")
    if transfer == "packed" and any(reader.quant_specs.get(part) is None for part in EXPERT_PARTS):
        raise ValueError("packed transfer needs NF4 in every expert matrix")
    target = _torch_dtype(dtype)
    entries = []
    counts = {"dense": 0, "packed": 0, "code": 0, "scratch": 0}
    offset = 0

    def add(name: str, shape: tuple, kind: Any, category: str) -> None:
        nonlocal offset
        size = math.prod(shape) * kind.itemsize
        offset = (offset + 255) // 256 * 256
        entries.append((name, shape, kind, offset, size))
        offset += size
        counts[category] += size

    blocks = 0
    dense_items, packed_items = [], []
    for part in EXPERT_PARTS:
        shape = tuple(reader.shapes[part])
        dense_items.append((part, shape, target, "dense"))
        spec = reader.quant_specs.get(part)
        if spec is None:
            continue
        if spec.dtype != dtype or spec.quant_type != "nf4":
            raise ValueError("NF4 expert compute dtype must match its stored NF4 spec")
        if spec.blocksize not in (32, 64, 128, 256, 512, 1024, 2048, 4096):
            raise ValueError("unsupported NF4 expert blocksize")
        for idx, (stored_shape, stored_dtype) in enumerate(_expected_tensors(part, shape, spec)):
            packed_items.append((f"{part}:{idx}", tuple(stored_shape), stored_dtype, "packed"))
        if spec.nested:
            blocks = max(blocks, -(-math.prod(shape) // spec.blocksize))
    if transfer == "packed":
        # One contiguous region at the front, so one copy fills every stored component.
        for item in packed_items:
            add(*item)
        region = offset
        for item in dense_items:
            add(*item)
    else:
        region = 0
        by_part = {part: [item for item in dense_items + packed_items
                          if item[0].split(":")[0] == part] for part in EXPERT_PARTS}
        for part in EXPERT_PARTS:
            for item in by_part[part]:
                add(*item)
    if reader.quant_specs:
        add("code", (16,), torch.float32, "code")
        if blocks:
            add("nested_code", (256,), torch.float32, "code")
            add("scratch", (blocks,), torch.float32, "scratch")
    total = (offset + 511) // 512 * 512
    plan = ExpertBufferPlan(
        dense_bytes=counts["dense"],
        packed_and_stats_bytes=counts["packed"],
        code_bytes=counts["code"],
        scratch_bytes=counts["scratch"],
        padding_bytes=total - sum(counts.values()),
        weight_bytes=total,
        host_staging_bytes=reader.max_span + SECTOR_BYTES,
        packed_region_bytes=region,
        host_pinned_bytes=region,
    )
    return plan, entries


def plan_expert_buffer(
    reader: ExpertShardReader, *, dtype: str, transfer: str = "sync"
) -> ExpertBufferPlan:
    """Plan storage without reading any expert or allocating the weight arena."""
    return _buffer_layout(reader, dtype, transfer)[0]


def _group_buffer_layout(reader, dtype, transfer, group_width, packed_only):
    """Use the regular slot format for a bounded number of experts."""
    if type(group_width) is not int or not 1 <= group_width <= 4:
        raise ValueError("training.stream_experts.group_width must be an integer from 1 to 4")
    plan, entries = _buffer_layout(reader, dtype, transfer)
    if packed_only:
        if dtype != "bfloat16" or set(reader.quant_specs) != set(EXPERT_PARTS):
            raise ValueError(
                "training.stream_experts.backend='fused_nf4' requires BF16 NF4 weights"
            )
        offset, packed = 0, []
        for name, shape, kind, _, size in entries:
            if name in EXPERT_PARTS or name == "scratch":
                continue
            offset = (offset + 255) // 256 * 256
            packed.append((name, shape, kind, offset, size))
            offset += size
        total = (offset + 511) // 512 * 512
        entries = packed
        plan = ExpertBufferPlan(
            0, plan.packed_and_stats_bytes, plan.code_bytes, 0,
            total - plan.packed_and_stats_bytes - plan.code_bytes, total,
            plan.host_staging_bytes,
        )
    return plan, entries


def plan_grouped_expert_buffer(reader, *, dtype, group_width, packed_only=False):
    """Plan the one arena and its reusable host staging before reading expert data."""
    plan, _ = _group_buffer_layout(reader, dtype, "sync", group_width, packed_only)
    return ExpertBufferPlan(
        plan.dense_bytes * group_width, plan.packed_and_stats_bytes * group_width,
        plan.code_bytes * group_width, plan.scratch_bytes * group_width,
        plan.padding_bytes * group_width, plan.weight_bytes * group_width, plan.host_staging_bytes,
    )


def expert_allocation_budget(plan: ExpertBufferPlan, *, device: str) -> int:
    """Include an explicit CUDA allocator allowance above logical tensor storage.

    Reused allocator blocks can be larger than the requested arena. The pool
    still checks the observed allocation against this finite budget; this is a
    reserve, not an assumption that every allocator configuration fits it.
    """
    return plan.weight_bytes + (32 * 2**20 if str(device).startswith("cuda") else 0)


def _check_prefetch_staging(staging: int, prefetch: bool, *, field: str = "prefetch") -> None:
    if type(staging) is not int or staging not in (1, 2):
        raise ValueError(f"{field}_staging must be 1 or 2")
    if staging == 2 and not prefetch:
        raise ValueError(f"{field}_staging=2 needs {field}=True")


class ExpertBufferPool:
    """One synchronous expert lease at a time, backed by one bounded arena.

    Returned weights are valid only inside ``lease``; they alias the reusable
    arena, never the host staging. Concurrent/reentrant leases fail explicitly,
    including a backward lease requested while another lease is active.
    CUDA work is synchronized before releasing a lease or recycling staging, unless
    ``async_lease`` narrows that for the packed transfer (see below).
    Readers belong to the caller; close them separately (including on success).
    """

    #: opt-in (class default, or set on an instance). Off: every lease ends with
    #: ``torch.cuda.synchronize``, so the host waits for all queued work before the next visit.
    #: On, packed transfer on CUDA only: a lease ends without a device-wide wait, and the only
    #: host wait left is for the H2D copy that reads the pinned staging region, before that
    #: region is written again. Weights, dequantisation and GEMMs stay ordered on their stream,
    #: so no bit changes; the host can prepare the next expert while the card computes. The one
    #: writer of the pinned staging region is ``_load_packed`` (after ``_wait_staging_free``); the
    #: prefetch worker writes its own staging buffer, never this region.
    async_lease = False
    _h2d_event: Any = None
    _resolved_paths: Dict[str, str]

    def __init__(
        self,
        reader: ExpertShardReader,
        *,
        device: str,
        dtype: str,
        weight_budget_bytes: int,
        codes: Optional[Mapping[str, Any]] = None,
        transfer: str = "sync",
        host_cache_bytes: int = 0,
        prefetch: bool = False,
        prefetch_staging: int = 1,
        group_width: int = 1,
        packed_only: bool = False,
    ) -> None:
        """``prefetch`` (off by default) reads hinted experts on one worker thread.
        ``prefetch_staging`` sets the number of aligned host slots to 1 (default) or 2.
        With one slot, a lease miss discards the pending read. With two, a miss waits
        for the pending reads and keeps them for later leases. Each slot is reused
        after its bytes have been copied out or its completed read has been discarded.

        ``transfer="packed"`` (CUDA, NF4 in both matrices) stages each expert's stored
        components in one pinned block and copies it to the arena once instead of once per
        component; the dequantised weights are the same. ``host_cache_bytes`` (packed only)
        also keeps whole packed blocks in pageable RAM up to that many bytes, first come first
        kept; a hit reads nothing from the experts file. The cache is not charged to any other
        RAM budget. Both are off by default."""
        import torch

        from soup_cli.utils.expert_shard import aligned_staging
        from soup_cli.utils.layer_shard import NF4_CODE_KEY, NF4_NESTED_CODE_KEY

        if (
            isinstance(weight_budget_bytes, bool)
            or not isinstance(weight_budget_bytes, int)
            or weight_budget_bytes < 1
        ):
            raise ValueError("weight_budget_bytes must be a positive integer")
        _check_transfer(transfer)
        if (
            isinstance(host_cache_bytes, bool)
            or not isinstance(host_cache_bytes, int)
            or host_cache_bytes < 0
        ):
            raise ValueError("host_cache_bytes must be a non-negative integer")
        if host_cache_bytes and transfer != "packed":
            raise ValueError("host_cache_bytes needs transfer='packed'")
        if type(prefetch) is not bool:
            raise ValueError("prefetch must be a bool")
        _check_prefetch_staging(prefetch_staging, prefetch)
        if prefetch_staging == 2:
            if group_width != 1:
                raise ValueError(
                    "prefetch_staging=2 cannot be combined with group_width other than 1"
                )
            if packed_only:
                raise ValueError("prefetch_staging=2 cannot be combined with packed_only=True")
        if (group_width != 1 or packed_only) and (
            transfer != "sync" or host_cache_bytes or prefetch
        ):
            raise ValueError("training.stream_experts needs synchronous expert transfer")
        slot, layout = _group_buffer_layout(reader, dtype, transfer, group_width, packed_only)
        self.plan = (
            slot if group_width == 1 else plan_grouped_expert_buffer(
                reader, dtype=dtype, group_width=group_width, packed_only=packed_only,
            )
        )
        if prefetch:
            self.plan = replace(
                self.plan, host_staging_bytes=self.plan.host_staging_bytes * (1 + prefetch_staging),
            )
        if self.plan.weight_bytes > weight_budget_bytes:
            raise ValueError(
                f"expert slot needs {self.plan.weight_bytes} bytes; budget is {weight_budget_bytes}"
            )
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("expert forward supports CPU or CUDA only")
        if transfer == "packed" and self.device.type != "cuda":
            raise ValueError("packed expert transfer requires CUDA")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = dtype
        self.group_width = group_width
        self.groups_loaded = 0
        self.group_compute = None
        self.expert_lt = None
        self.packed_only = packed_only
        self._lease_token = None
        self._slots: list[dict] = []
        self.transfer = transfer
        self.weight_budget_bytes = weight_budget_bytes
        self._shapes = dict(reader.shapes)
        self._specs = dict(reader.quant_specs)
        self._stored_dtype = reader.dtype
        self._max_span = reader.max_span
        tables = {}
        for name, key in (("code", NF4_CODE_KEY), ("nested_code", NF4_NESTED_CODE_KEY)):
            if not any(entry[0] == name for entry in layout):
                continue
            value = (codes or {}).get(key)
            count = 16 if name == "code" else 256
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.float32
                or tuple(value.shape) != (count,)
                or not torch.isfinite(value).all().item()
            ):
                raise ValueError(f"missing or invalid NF4 code table: {key}")
            tables[name] = value
        self._lock = threading.Lock()
        self._phase_lock = threading.Lock()
        self._closed = False
        self.fetches = 0
        self.logical_bytes_read = 0
        self.phase_read_tracking = False
        self._phase_read_counters: Dict[int, Dict[str, Dict[str, int]]] = {}
        self.h2d_copies = 0
        self._resolved_paths = {}
        self._arena = None
        self._buffers: dict = {}
        self._staging_owner = self._staging = None
        self._pinned = None
        #: Prefetch state. ``prefetch_enabled`` may be switched at run time; it has an effect
        #: only on a pool built with ``prefetch=True`` (the staging and the worker exist).
        self.prefetch_enabled = prefetch
        self.prefetch_staging = prefetch_staging
        self._prefetch_buffers: list[tuple[Any, Any]] = []
        self._prefetch_executor: Any = None
        self._prefetch_lock = threading.Lock()
        # In insertion order, keyed by the staging slot occupied by the read.
        self._pending: dict[int, tuple[ExpertShardReader, int, Any]] = {}
        self.prefetch_hits = 0
        self.prefetch_discards = 0
        #: Stored bytes the latest lease took from its reader (0 for a host-cache hit).
        self.last_lease_bytes = 0
        self._packed_rows: list = []
        self._host_cache = None
        if transfer == "packed":
            from soup_cli.utils.expert_transfer import PackedHostHotset

            self._packed_rows = [
                (name, offset, size, kind, shape)
                for name, shape, kind, offset, size in layout if ":" in name
            ]
            self._packed_bytes = self.plan.packed_region_bytes
            if host_cache_bytes:
                self._host_cache = PackedHostHotset(host_cache_bytes)
        before = torch.cuda.memory_allocated(self.device) if self.device.type == "cuda" else 0
        try:
            self._arena = torch.empty(self.plan.weight_bytes, dtype=torch.uint8, device=self.device)
            for index in range(group_width):
                start = index * slot.weight_bytes
                buffers = {}
                for name, shape, kind, offset, size in layout:
                    buffers[name] = self._arena[start + offset:start + offset + size].view(
                        kind
                    ).view(shape)
                for name, value in tables.items():
                    buffers[name].copy_(value, non_blocking=False)
                self._slots.append(buffers)
            self._buffers = self._slots[0]
            self._staging_owner, self._staging = aligned_staging(reader.max_span)
            for _ in range(prefetch_staging if prefetch else 0):
                self._prefetch_buffers.append(aligned_staging(reader.max_span))
            if transfer == "packed":
                self._pinned = torch.empty(self._packed_bytes, dtype=torch.uint8, pin_memory=True)
            self._synchronize()
            self.cuda_allocation_delta = (
                torch.cuda.memory_allocated(self.device) - before
                if self.device.type == "cuda" else 0
            )
            if self.cuda_allocation_delta > weight_budget_bytes:
                raise ValueError(
                    "CUDA allocator rounded the expert slot above the weight budget: "
                    f"observed {self.cuda_allocation_delta}, budget {weight_budget_bytes}, "
                    f"logical storage {self.plan.weight_bytes} bytes"
                )
        except BaseException:
            self._buffers.clear()
            self._slots.clear()
            self._arena = self._staging_owner = self._staging = self._pinned = None
            self._prefetch_buffers.clear()
            self._closed = True
            raise

    def validate_reader(self, reader: ExpertShardReader) -> None:
        """All layers sharing this slot must have the same storage contract."""
        if self._closed:
            raise RuntimeError("expert buffer pool is closed")
        if (
            dict(reader.shapes) != self._shapes
            or dict(reader.quant_specs) != self._specs
            or reader.dtype != self._stored_dtype
            or reader.max_span > self._max_span
        ):
            raise ValueError("expert reader does not match the buffer pool; build a matching pool")

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            import torch

            torch.cuda.synchronize(self.device)

    def _host_key(self, reader: ExpertShardReader, expert: int) -> Tuple[str, int]:
        """The host-cache key of ``expert``: the resolved path of its reader and the index.

        ``os.path.realpath`` is a chain of system calls that every load and every prefetch hint
        used to repeat. Under ``async_lease`` a path is resolved once per pool; by default it is
        resolved on every call, as before."""
        import os

        if not self.async_lease:
            return (os.path.realpath(reader.path), expert)
        resolved = self._resolved_paths.get(reader.path)
        if resolved is None:
            resolved = self._resolved_paths[reader.path] = os.path.realpath(reader.path)
        return (resolved, expert)

    def _lease_end(self) -> None:
        """The wait a finished lease owes: the whole device, or none under ``async_lease``."""
        if self.async_lease and self.transfer == "packed" and self.device.type == "cuda":
            return
        self._synchronize()

    def _wait_staging_free(self) -> None:
        """Wait for the last H2D copy that reads the pinned staging region (``async_lease``)."""
        event = self._h2d_event
        if event is not None:
            event.synchronize()
            self._h2d_event = None

    def _mark_staging_busy(self) -> None:
        """Record that an H2D copy now reads the pinned staging region (``async_lease``)."""
        if self.async_lease and self.device.type == "cuda":
            import torch

            event = torch.cuda.Event()
            event.record()
            self._h2d_event = event

    def _load(
        self,
        reader: ExpertShardReader,
        expert: int,
        *,
        phase: Optional[str] = None,
        layer_idx: Optional[int] = None,
        restore: bool = True,
    ) -> None:
        from soup_cli.utils.expert_shard import expert_key
        from soup_cli.utils.layer_stream_runtime import quant_sidecar_keys

        fetch_succeeded = False
        self.last_lease_bytes = 0
        try:
            if self.transfer == "packed":
                self._load_packed(reader, expert)
            else:
                with self._read_host(reader, expert) as host:
                    for part in EXPERT_PARTS:
                        key = expert_key(expert, part)
                        spec = self._specs.get(part)
                        if spec is None:
                            self._buffers[part].copy_(host[key], non_blocking=False)
                            continue
                        for idx, name in enumerate(quant_sidecar_keys(key, spec)):
                            self._buffers[f"{part}:{idx}"].copy_(host[name], non_blocking=False)
                        if restore and not self.packed_only:
                            self._dequantize(part, spec)
            self.fetches += 1
            fetch_succeeded = True
        finally:
            bytes_read = self.last_lease_bytes
            self.logical_bytes_read += bytes_read
            if self.phase_read_tracking and phase is not None and layer_idx is not None:
                with self._phase_lock:
                    row = self._phase_read_counters.setdefault(layer_idx, {}).setdefault(
                        phase,
                        {"expert_fetches": 0, "expert_bytes_read": 0},
                    )
                    row["expert_fetches"] += int(fetch_succeeded)
                    row["expert_bytes_read"] += bytes_read

    def _load_packed(self, reader: ExpertShardReader, expert: int) -> None:
        """Fill the packed region with one H2D copy (from the host cache on a hit), then decode."""
        from soup_cli.utils.expert_shard import expert_key
        from soup_cli.utils.expert_transfer import pack_into
        from soup_cli.utils.layer_stream_runtime import quant_sidecar_keys

        self._wait_staging_free()
        region = self._pinned[: self._packed_bytes]
        key = self._host_key(reader, expert)
        block = self._host_cache.get(key) if self._host_cache is not None else None
        if block is not None:
            region.copy_(block)
        else:
            with self._read_host(reader, expert) as host:
                stored = {}
                for part in EXPERT_PARTS:
                    names = quant_sidecar_keys(expert_key(expert, part), self._specs[part])
                    for idx, name in enumerate(names):
                        stored[f"{part}:{idx}"] = host[name]
                pack_into(region, self._packed_rows, stored)
                if self._host_cache is not None:
                    self._host_cache.put(key, region)
        # One copy for every stored component; the arena's dequantised part is rebuilt below.
        self._arena[: self._packed_bytes].copy_(region, non_blocking=True)
        self._mark_staging_busy()
        self.h2d_copies += 1
        for part in EXPERT_PARTS:
            self._dequantize(part, self._specs[part])

    # ------------------------------------------------------------------ prefetch
    def _cached(self, reader: ExpertShardReader, expert: int) -> bool:
        return self._host_cache is not None and self._host_cache.holds(
            self._host_key(reader, expert)
        )

    def _read_background(
        self, reader: ExpertShardReader, expert: int, staging: Any,
    ) -> Tuple[Any, int]:
        before = reader.bytes_read
        host = reader.read_host(expert, staging)
        return host, reader.bytes_read - before

    @staticmethod
    def _wait_prefetch(future: Any) -> None:
        from concurrent.futures import wait

        # Observe completion without surfacing a read error for an unrelated expert.
        wait((future,))

    def _discard_pending(self) -> None:
        """Drain every read and release its slot with the prefetch lock held."""
        for _, _, future in self._pending.values():
            self._wait_prefetch(future)
        self.prefetch_discards += len(self._pending)
        self._pending.clear()

    def prefetch(self, reader: ExpertShardReader, expert: int) -> None:
        """Start reading ``expert`` in the background; a hint, never required.

        Skip duplicates and cached experts. If all staging slots are occupied, wait
        for the oldest read and discard it to make room. One worker serializes reads.
        """
        if not self.prefetch_enabled or expert is None:
            return
        with self._prefetch_lock:
            if self._closed or not self._prefetch_buffers or self._cached(reader, expert):
                return
            if any(r is reader and e == expert for r, e, _ in self._pending.values()):
                return
            slot = next(
                (i for i in range(len(self._prefetch_buffers)) if i not in self._pending), None,
            )
            if slot is None:
                slot = next(iter(self._pending))
                self._wait_prefetch(self._pending[slot][2])
                del self._pending[slot]
                self.prefetch_discards += 1
            if self._prefetch_executor is None:
                from concurrent.futures import ThreadPoolExecutor

                self._prefetch_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="expert-prefetch"
                )
            future = self._prefetch_executor.submit(
                self._read_background, reader, expert, self._prefetch_buffers[slot][1],
            )
            self._pending[slot] = reader, expert, future

    @contextmanager
    def _read_host(self, reader: ExpertShardReader, expert: int) -> Iterator[Dict[str, Any]]:
        """Keep the host views valid until the caller has copied out their bytes."""
        with self._prefetch_lock:
            slot = next(
                (i for i, (r, e, _) in self._pending.items() if r is reader and e == expert), None,
            )
            if slot is not None:
                _, _, future = self._pending[slot]
                try:
                    host, self.last_lease_bytes = future.result()
                finally:
                    if future.done():
                        del self._pending[slot]
                self.prefetch_hits += 1
            else:
                if self.prefetch_staging == 1:
                    self._discard_pending()
                else:
                    # Wait before using the reader on the caller, preserving both hints.
                    for _, _, future in self._pending.values():
                        self._wait_prefetch(future)
                before = reader.bytes_read
                host = reader.read_host(expert, self._staging)
                self.last_lease_bytes = reader.bytes_read - before
            yield host

    def _dequantize(self, part: str, spec: Any) -> None:
        from bitsandbytes.functional import QuantState, dequantize_4bit, dequantize_blockwise

        from soup_cli.utils.layer_stream_runtime import _torch_dtype

        absmax = self._buffers[f"{part}:1"]
        if spec.nested:
            nested = QuantState(
                absmax=self._buffers[f"{part}:2"],
                code=self._buffers["nested_code"],
                blocksize=spec.nested_blocksize,
                dtype=_torch_dtype("float32"),
            )
            scratch = self._buffers["scratch"][: absmax.numel()]
            if self.device.type == "cpu":
                # bnb 0.50 CPU has no .out kernel. Its temporary is CPU-only;
                # do not silently take this allocating path on CUDA.
                scratch.copy_(dequantize_blockwise(absmax, quant_state=nested))
            else:
                dequantize_blockwise(absmax, quant_state=nested, out=scratch)
            scratch.add_(self._buffers[f"{part}:3"])
            absmax = scratch
        state = QuantState(
            absmax=absmax,
            code=self._buffers["code"],
            shape=self._buffers[part].shape,
            dtype=self._buffers[part].dtype,
            blocksize=spec.blocksize,
            quant_type=spec.quant_type,
        )
        if self.device.type == "cpu":
            self._buffers[part].copy_(
                dequantize_4bit(self._buffers[f"{part}:0"], quant_state=state)
            )
        else:
            dequantize_4bit(self._buffers[f"{part}:0"], quant_state=state, out=self._buffers[part])

    @contextmanager
    def lease(
        self,
        reader: ExpertShardReader,
        expert: int,
        *,
        phase: Optional[str] = None,
        layer_idx: Optional[int] = None,
    ) -> Iterator[Tuple[Any, Any]]:
        """Hold one expert until all its computation has finished."""
        with self._lease_many(reader, (expert,), phase=phase, layer_idx=layer_idx) as pairs:
            yield pairs[0]

    @contextmanager
    def lease_group(self, reader, experts, *, phase, layer_idx, read_bytes):
        """Lease one group in ascending expert order through both projections."""
        if (
            not 1 <= len(experts) <= self.group_width
            or any(type(expert) is not int or not 0 <= expert < reader.count for expert in experts)
            or list(experts) != sorted(set(experts))
        ):
            raise ValueError("group IDs must be unique, ascending and within width/reader")
        with self._lease_many(
            reader, experts, phase=phase, layer_idx=layer_idx, read_bytes=read_bytes,
        ) as pairs:
            self.groups_loaded += 1
            yield pairs

    def _packed_pair(self, buffers, lease_token):
        from soup_cli.utils.expert_group_fused import PackedNF4

        def check_owner():
            if self._closed or self._lease_token is not lease_token:
                raise RuntimeError("packed expert lease expired or pool was recycled")

        pairs = []
        for part in EXPERT_PARTS:
            spec = self._specs[part]
            packed = buffers[f"{part}:0"].reshape(-1)
            packed._soup_stream_owner_check = check_owner
            pairs.append(PackedNF4(
                packed, buffers[f"{part}:1"].reshape(-1), buffers["code"], self._shapes[part],
                blocksize=spec.blocksize,
                nested_scales=buffers[f"{part}:2"].reshape(-1) if spec.nested else None,
                nested_code=buffers["nested_code"] if spec.nested else None,
                offset=buffers[f"{part}:3"].reshape(1) if spec.nested else None,
                nested_blocksize=spec.nested_blocksize if spec.nested else 256,
            ))
        return tuple(pairs)

    @contextmanager
    def _lease_many(self, reader, experts, *, phase, layer_idx, read_bytes=None):
        if phase is not None and phase not in (
            "init_forward",
            "recompute_forward",
            "backward_dX",
        ):
            raise ValueError(f"unsupported expert-read phase: {phase!r}")
        if (phase is None) != (layer_idx is None):
            raise ValueError("phase and layer_idx must be provided together")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("expert buffer pool already has an active lease")
        try:
            self.validate_reader(reader)
            if self.group_compute is not None:
                self.group_compute.check_reference_policy()
                reader.validate_identity()
            failed = False
            try:
                grouped_decode = (
                    read_bytes is not None and self.device.type == "cuda" and self._specs
                    and getattr(self.group_compute, "gemm", None) is not None
                    and not self.packed_only
                )
                self._lease_token = object() if self.packed_only else None
                pairs = []
                for expert, buffers in zip(experts, self._slots):
                    self._buffers = buffers
                    try:
                        self._load(
                            reader, expert, phase=phase, layer_idx=layer_idx,
                            **({"restore": False} if grouped_decode else {}),
                        )
                    finally:
                        if read_bytes is not None:
                            read_bytes.append(self.last_lease_bytes)
                    pairs.append(
                        self._packed_pair(buffers, self._lease_token) if self.packed_only
                        else (buffers[GATE_UP], buffers[DOWN])
                    )
                if grouped_decode:
                    from soup_cli.utils.expert_group_decode import restore_group

                    restore_group(self._slots[:len(pairs)], self._shapes, self._specs, self.device)
                yield pairs
            except BaseException:
                failed = True
                with self._prefetch_lock:
                    self._discard_pending()  # the worker may be reading through this handle
                    reader.close()
                raise
            finally:
                self._buffers = self._slots[0]
                self._lease_token = None
                try:
                    if failed:
                        self._synchronize()  # an error keeps the full wait
                    else:
                        self._lease_end()
                except BaseException:
                    if self.group_compute is not None:
                        self._closed = True  # completion is unknown, so the arena cannot be reused
                    raise
        finally:
            self._lock.release()

    def phase_read_snapshot(self) -> Dict[int, Dict[str, Dict[str, int]]]:
        """Return actual expert leases tagged by the caller's forward/backward phase."""
        with self._phase_lock:
            return {
                layer: {phase: dict(counts) for phase, counts in phases.items()}
                for layer, phases in self._phase_read_counters.items()
            }

    def stats(self) -> dict:
        return {
            "slot_count": self.group_width,
            "weight_budget_bytes": self.weight_budget_bytes,
            "plan": asdict(self.plan),
            "cuda_allocation_delta": self.cuda_allocation_delta,
            "fetches": self.fetches,
            "logical_bytes_read": self.logical_bytes_read,
            "transfer": self.transfer,
            "h2d_copies": self.h2d_copies,
            "prefetch": {
                "enabled": bool(self.prefetch_enabled and self._prefetch_buffers),
                "staging": self.prefetch_staging,
                "host_staging_bytes": sum(owner.numel() for owner, _ in self._prefetch_buffers),
                "hits": self.prefetch_hits,
                "discards": self.prefetch_discards,
            },
            "host_cache": self._host_cache.stats() if self._host_cache is not None else None,
            "closed": self._closed,
            "cpu_nf4_temporaries": self.device.type == "cpu" and bool(self._specs),
        }

    def close(self) -> None:
        """Release this pool's buffers; it does not own its readers."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("cannot close an expert pool with an active lease")
        try:
            try:
                try:
                    self._synchronize()
                finally:
                    if self.group_compute is not None:
                        self.group_compute.close()
            finally:
                with self._prefetch_lock:
                    self._closed = True
                    self._discard_pending()
                    if self._prefetch_executor is not None:
                        self._prefetch_executor.shutdown(wait=True)
                        self._prefetch_executor = None
                    self._prefetch_buffers.clear()
                self._buffers.clear()
                self._slots.clear()
                self._arena = self._staging_owner = self._staging = self._pinned = None
                self._host_cache = None
                self.expert_lt = None
        finally:
            self._lock.release()



class _TwoReadRecord:
    """What one checkpointed call of a decoder layer keeps for its recompute:
    each top-k result its routers took in the forward, in call order."""

    __slots__ = ("topk", "cursor")

    def __init__(self) -> None:
        #: ``(signature, (values, indices))`` per top-k call.
        self.topk: list = []
        self.cursor = 0


class _TwoReadScope:
    """Makes ``record`` the active scope: the forward's, or the recompute's."""

    def __init__(
        self, record: _TwoReadRecord, replay: bool, guard: Optional["_TwoReadHookGuard"] = None
    ) -> None:
        self.record = record
        self.replay = replay
        self.guard = guard

    def __enter__(self) -> "_TwoReadScope":
        if self.guard is not None:
            # Before the layer runs, in the forward and again in every recompute, so a
            # hook registered at any time is refused before it sees a recompute output.
            self.guard()
        if self.replay:
            # Every recompute replays from the first decision.
            self.record.cursor = 0
        stack = getattr(_SCOPES, "stack", None)
        if stack is None:
            stack = _SCOPES.stack = []
        stack.append(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        _SCOPES.stack.pop()


def _active_scope() -> Optional[_TwoReadScope]:
    stack = getattr(_SCOPES, "stack", None)
    return stack[-1] if stack else None


class _TwoReadHookGuard:
    """Refuses a two-read checkpoint call while a forward hook would see a recompute output.

    In the recompute the routed experts return zeros, so the outputs of the experts module,
    of the MoE block holding it and of the decoder layer differ from the forward's; every
    other module inside the layer (attention, norms, router, shared expert) sees the
    forward's values. A forward hook on one of those three modules, or a global forward
    hook, is refused; no hook is judged safe by what it does. Forward pre-hooks and hooks
    on any other module are not checked, and neither is a patched or replaced ``forward``.
    """

    __slots__ = ("layer_idx", "watched")

    def __init__(self, layer: Any) -> None:
        cls = streamed_experts_class()
        watched: Dict[int, Tuple[str, Any]] = {id(layer): ("the decoder layer", layer)}
        layer_idx = None
        for name, module in layer.named_modules():
            if not (isinstance(module, cls) and module.two_reads):
                continue
            layer_idx = module.layer_idx
            parent_name = name.rpartition(".")[0]
            parent = layer.get_submodule(parent_name) if parent_name else layer
            watched.setdefault(id(parent), (f"the MoE block `{parent_name}`", parent))
            watched.setdefault(id(module), (f"the routed experts `{name}`", module))
        self.layer_idx = layer_idx
        self.watched = tuple(watched.values())

    def __call__(self) -> None:
        import torch.nn.modules.module as nn_module

        where = None
        hooks = getattr(nn_module, "_global_forward_hooks", None)
        if hooks:
            where = "a global forward hook (register_module_forward_hook), which runs on it,"
        else:
            for label, module in self.watched:
                hooks = module._forward_hooks
                if hooks:
                    where = f"{label}, which has a forward hook,"
                    break
        if where is None:
            return
        hook = next(iter(hooks.values()))
        name = getattr(hook, "__qualname__", type(hook).__name__)
        raise RuntimeError(
            f"two-read expert streaming refuses decoder layer {self.layer_idx}: {where} "
            f"({name}). Its checkpoint recompute runs the routed experts at zero, so a "
            f"forward hook on the decoder layer, its MoE block or its routed experts would "
            f"see a different output there and could produce wrong gradients without an "
            f"error. Remove the hook, move it to the router, the attention or the streamed "
            f"layer wrapper, or build with two_read_experts=False."
        )


def two_read_checkpoint_contexts(
    guard: Optional[_TwoReadHookGuard] = None,
) -> Tuple[_TwoReadScope, _TwoReadScope]:
    """``context_fn`` for ``torch.utils.checkpoint.checkpoint`` around a decoder
    layer holding two-read experts: one fresh record, entered by the forward and
    by every recompute of this call. :func:`checkpoint_context_fn` binds ``guard``."""
    record = _TwoReadRecord()
    return (_TwoReadScope(record, replay=False, guard=guard),
            _TwoReadScope(record, replay=True, guard=guard))


def checkpoint_context_fn(layer: Any) -> Optional[Any]:
    """The ``context_fn`` a checkpointed ``layer`` needs: :func:`two_read_checkpoint_contexts`
    with ``layer``'s hook guard when it holds two-read ``StreamedExperts``, else ``None``."""
    cls = streamed_experts_class()
    for module in layer.modules():
        if isinstance(module, cls) and module.two_reads:
            return functools.partial(two_read_checkpoint_contexts, _TwoReadHookGuard(layer))
    return None


def _build_topk_decisions_class():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    topk = torch.ops.aten.topk.default

    class TopkDecisions(TorchDispatchMode):
        """Active for one router call. In the forward it keeps every top-k result;
        in a recompute it hands them back in order and never selects. Below
        autograd, so the recompute's top-k node still saves the indices the
        checkpoint expects; every other op runs unchanged."""

        def __init__(self, scope: _TwoReadScope) -> None:
            super().__init__()
            self.scope = scope

        def __torch_dispatch__(self, func, _types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is not topk:
                return func(*args, **kwargs)
            source = args[0]
            signature = (
                tuple(source.shape), source.dtype, source.device, tuple(args[1:]),
                tuple(sorted(kwargs.items())),
            )
            record = self.scope.record
            if not self.scope.replay:
                out = func(*args, **kwargs)
                # Owned copies: nothing the router's caller does to its outputs
                # can change what the recompute receives.
                record.topk.append((signature, tuple(tensor.clone() for tensor in out)))
                return out
            cursor = record.cursor
            if cursor >= len(record.topk) or record.topk[cursor][0] != signature:
                raise RuntimeError(
                    f"two-read experts: the checkpoint recompute asked a router for top-k "
                    f"#{cursor} {signature[:2]}, which the forward did not take "
                    f"({len(record.topk)} recorded)"
                )
            record.cursor = cursor + 1
            return tuple(tensor.clone() for tensor in record.topk[cursor][1])

    return TopkDecisions


_TOPK_DECISIONS_CLASS = None


def _topk_decisions(scope: _TwoReadScope) -> Any:
    global _TOPK_DECISIONS_CLASS
    if _TOPK_DECISIONS_CLASS is None:
        _TOPK_DECISIONS_CLASS = _build_topk_decisions_class()
    return _TOPK_DECISIONS_CLASS(scope)


def _routing_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Forward of a two-read MoE block's router: under a two-read scope its top-k
    decisions are kept (forward) or replayed (recompute); scoring always runs."""
    forward = type(self).forward
    scope = _active_scope()
    if scope is None:
        return forward(self, *args, **kwargs)
    with _topk_decisions(scope):
        return forward(self, *args, **kwargs)


def _validate_routing(hidden: Any, index: Any, weights: Any, pool: ExpertBufferPool) -> None:
    """Refuse routing tensors the pooled expert loop cannot visit safely."""
    import torch

    from soup_cli.utils.layer_stream_runtime import _torch_dtype

    if hidden.ndim != 2 or index.ndim != 2 or weights.shape != index.shape:
        raise ValueError("expected hidden [tokens, hidden] and routing indices/weights [tokens, k]")
    if index.shape[0] != hidden.shape[0] or not 1 <= index.shape[1]:
        raise ValueError("routing token count or top-k does not match hidden states")
    if index.dtype != torch.int64 or not weights.is_floating_point():
        raise ValueError("routing indices must be int64 and weights must be floating point")
    if hidden.dtype != _torch_dtype(pool.dtype):
        raise ValueError("hidden dtype must match the expert pool compute dtype")
    if any(value.device != pool.device for value in (hidden, index, weights)):
        raise ValueError("hidden and routing tensors must be on the expert pool device")
    if hidden.shape[1] != pool._shapes[GATE_UP][1]:
        raise ValueError("hidden dimension does not match the expert pool")
    if not torch.isfinite(weights).all().item():
        raise ValueError("routing weights must be finite")


def _validate_training_activation(act_fn: Any) -> None:
    """Recomputation is only valid for the native stateless SiLU implementations."""
    import torch.nn as nn
    from torch.nn.modules import module as module_hooks
    from transformers.activations import SiLUActivation

    if type(act_fn) not in (nn.SiLU, SiLUActivation):
        raise ValueError("expert backward requires an unmodified stateless SiLU activation")
    if (
        getattr(act_fn, "inplace", False)
        or "forward" in vars(act_fn)
        or any(True for _ in act_fn.parameters())
        or any(True for _ in act_fn.buffers())
        or any(True for _ in act_fn.children())
        or act_fn._forward_hooks
        or act_fn._forward_pre_hooks
        or act_fn._backward_hooks
        or act_fn._backward_pre_hooks
        or module_hooks._global_forward_hooks
        or module_hooks._global_forward_pre_hooks
        or module_hooks._global_backward_hooks
        or module_hooks._global_backward_pre_hooks
    ):
        raise ValueError("expert backward requires an unmodified stateless SiLU activation")


def _default_expert_routes(expert_mask: Any, expert_hit: Any) -> Iterator[Tuple[int, Any, Any]]:
    """The per-expert ``where`` walk: hit experts ascending, each with its (slot, token) rows."""
    import torch

    for expert_idx in expert_hit:
        expert = int(expert_idx[0])
        top_k_pos, token_idx = torch.where(expert_mask[expert])
        yield expert, top_k_pos, token_idx


def _grouped_expert_routes(expert_mask: Any) -> Iterator[Tuple[int, Any, Any]]:
    """Hit experts with their (top-k slot, token) rows from one nonzero and one count read.

    ``expert_mask`` is the one-hot routing ordered (expert, top-k slot, token). ``nonzero`` walks
    it in C order, so the experts come out ascending and each expert's rows in the order
    ``torch.where`` gives. The slices are views of one coordinate tensor made for this call.
    """
    import torch

    coordinates = torch.nonzero(expert_mask, as_tuple=False)
    counts = expert_mask.sum(dim=(-1, -2)).tolist()
    offset = 0
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        if count < 0 or offset + count > coordinates.shape[0]:
            raise ValueError("grouped expert routes require a binary one-hot mask")
        group = coordinates.narrow(0, offset, count)
        offset += count
        yield expert, group[:, 1], group[:, 2]
    if offset != coordinates.shape[0]:
        raise ValueError("grouped expert routes omitted nonzero coordinates")


_FAST_GATHER_FUNCTIONS = None


def fast_gather_functions() -> Any:
    """``(GatherRows, GatherRouteWeights)``: the expert loop's gathers under ``fast_row_gather``.

    ``hidden_states[token_idx]`` and ``top_k_weights[token_idx, top_k_pos, None]`` backpropagate
    through ``index_put_(accumulate=True)``, which sorts and launches about a dozen kernels. Each
    token reaches an expert once, so those indices are unique and the backward is a scatter into
    zeros, one ``index_add_``: ``0 + g`` gives the same bits as the accumulate (the sign of a zero
    included), and nothing is summed. The indices must be unique; duplicates would be summed in
    an undefined order by the atomics.
    """
    global _FAST_GATHER_FUNCTIONS
    if _FAST_GATHER_FUNCTIONS is not None:
        return _FAST_GATHER_FUNCTIONS
    import torch

    class GatherRows(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, source: Any, index: Any) -> Any:
            ctx.save_for_backward(index)
            ctx.source_shape = source.shape
            return source.index_select(0, index)

        @staticmethod
        def backward(ctx: Any, grad: Any) -> Any:
            if not ctx.needs_input_grad[0]:
                return None, None
            (index,) = ctx.saved_tensors
            out = grad.new_zeros(ctx.source_shape)
            return out.index_add_(0, index, grad), None

    class GatherRouteWeights(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, weights: Any, token_idx: Any, top_k_pos: Any) -> Any:
            ctx.save_for_backward(token_idx, top_k_pos)
            ctx.weights_shape = weights.shape
            return weights[token_idx, top_k_pos, None]

        @staticmethod
        def backward(ctx: Any, grad: Any) -> Any:
            if not ctx.needs_input_grad[0]:
                return None, None, None
            token_idx, top_k_pos = ctx.saved_tensors
            out = grad.new_zeros(ctx.weights_shape)
            flat = token_idx * ctx.weights_shape[1] + top_k_pos
            out.view(-1).index_add_(0, flat, grad.reshape(-1))
            return out, None, None

    _FAST_GATHER_FUNCTIONS = (GatherRows, GatherRouteWeights)
    return _FAST_GATHER_FUNCTIONS


def _build_streamed_experts_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional

    def expert_mlp(
        hidden: Any, gate_up: Any, down: Any, act_fn: Any, linear: Any = functional.linear,
    ) -> Any:
        # transformers' eager experts body, line for line.
        gate, up = linear(hidden, gate_up).chunk(2, dim=-1)
        current = act_fn(gate) * up
        return linear(current, down)

    def weighted_mlp(
        hidden: Any, weights: Any, gate_up: Any, down: Any, owner: Any, act_fn: Any,
    ) -> Any:
        return owner.scale(expert_mlp(hidden, gate_up, down, act_fn, owner.linear), weights)

    def _autocast_state(device_type: str) -> Dict[str, Any]:
        return {
            "enabled": torch.is_autocast_enabled(device_type),
            "dtype": torch.get_autocast_dtype(device_type),
            "cache_enabled": torch.is_autocast_cache_enabled(),
        }

    def lt_input(hidden: Any, autocast: Dict[str, Any]) -> Any:
        if not autocast["enabled"]:
            return hidden
        if autocast["dtype"] == torch.bfloat16 and hidden.dtype in (torch.float32, torch.bfloat16):
            return hidden.to(torch.bfloat16)
        return None

    def weighted_expert_vjp(
        hidden: Any, weights: Any, grad_out: Any, gate_up: Any, down: Any, act_fn: Any,
        autocast_kwargs: Dict[str, Any], *, need_hidden: bool, need_weights: bool,
    ) -> Tuple[Any, ...]:
        local_hidden = hidden.detach().requires_grad_(need_hidden)
        local_weights = weights.detach().requires_grad_(need_weights)
        with torch.enable_grad(), torch.autocast(hidden.device.type, **autocast_kwargs):
            result = expert_mlp(local_hidden, gate_up, down, act_fn) * local_weights
        wanted = [tensor for tensor in (local_hidden, local_weights) if tensor.requires_grad]
        return torch.autograd.grad(result, wanted, grad_out.to(result.dtype))

    class _ExpertMLP(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, owner, expert):  # noqa: D401 - autograd API
            ctx.device_type = hidden.device.type
            ctx.autocast_kwargs = _autocast_state(ctx.device_type)
            gate_up, down = owner.fetch(expert)
            out = expert_mlp(hidden, gate_up, down, owner.act_fn)
            ctx.owner = owner
            ctx.expert = expert
            ctx.save_for_backward(hidden)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            (hidden,) = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None
            gate_up, down = ctx.owner.fetch(ctx.expert)
            # Backward usually runs outside the forward's autocast region.
            with torch.enable_grad(), torch.autocast(ctx.device_type, **ctx.autocast_kwargs):
                local = hidden.detach().requires_grad_(True)
                out = expert_mlp(local, gate_up, down, ctx.owner.act_fn)
                (grad_hidden,) = torch.autograd.grad(out, local, grad_out)
            return grad_hidden, None, None

    class _WeightedExpert(torch.autograd.Function):
        """``expert_mlp(hidden) * weights`` as one node. It saves only the expert's
        input and routing weights, so a checkpoint recompute rebuilds what its
        backward needs without reading the expert."""

        @staticmethod
        def forward(ctx, hidden, weights, owner, expert, replay):  # noqa: D401 - autograd API
            ctx.device_type = hidden.device.type
            ctx.autocast_kwargs = _autocast_state(ctx.device_type)
            ctx.owner = owner
            ctx.expert = expert
            ctx.save_for_backward(hidden, weights)
            if replay:
                # Only the cast and index_add_ consume the product, and index_add_
                # saves it for its shape alone: the backward never reads this zero.
                return hidden.new_zeros(()).expand_as(hidden)
            gate_up, down = owner.fetch(expert)
            return expert_mlp(hidden, gate_up, down, owner.act_fn) * weights

        @staticmethod
        def backward(ctx, grad_out):
            hidden, weights = ctx.saved_tensors
            need_hidden, need_weights = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
            if not (need_hidden or need_weights):
                return None, None, None, None, None
            gate_up, down = ctx.owner.fetch(ctx.expert)
            # The graph the eager loop differentiates, under the forward's autocast.
            with torch.enable_grad(), torch.autocast(ctx.device_type, **ctx.autocast_kwargs):
                local_hidden = hidden.detach().requires_grad_(need_hidden)
                local_weights = weights.detach().requires_grad_(need_weights)
                out = expert_mlp(local_hidden, gate_up, down, ctx.owner.act_fn) * local_weights
                wanted = [
                    tensor for tensor in (local_hidden, local_weights) if tensor.requires_grad
                ]
                grads = list(torch.autograd.grad(out, wanted, grad_out))
            grad_hidden = grads.pop(0) if need_hidden else None
            grad_weights = grads.pop(0) if need_weights else None
            return grad_hidden, grad_weights, None, None, None

    class PooledExpert(torch.autograd.Function):
        """One hit expert as one autograd node that leases its weights again in backward.

        Forward computes under a pool lease and saves only the gathered hidden slice (activation
        memory, never an arena view). Backward leases the same expert through the same reader
        and pool, rebuilds the body under the forward's autocast state and differentiates it
        with respect to the hidden slice only. The routing weight is multiplied outside this
        node. The activation is validated as the stateless SiLU again before any expert is
        read, so the recompute draws nothing the forward did not. Backward is first-order only:
        the gradients carry no graph over the arena weights, which the next lease overwrites,
        so a higher-order derivative is refused rather than taken against stale memory.
        """

        @staticmethod
        def forward(
            ctx: Any, hidden: Any, owner: Any, expert: int, nxt: Any, prv: Any, computed: Any,
        ) -> Any:
            ctx.owner = owner
            ctx.act_fn = owner.act_fn
            ctx.expert = expert
            ctx.hint_prev = prv  # the backward visits experts in the reverse order
            ctx.device_type = hidden.device.type
            ctx.autocast_kwargs = _autocast_state(ctx.device_type)
            ctx.save_for_backward(hidden)
            if computed is not None:
                return computed
            with owner.pool.lease(owner.reader, expert) as (gate_up, down):
                for hint in nxt:
                    owner.pool.prefetch(owner.reader, hint)
                return expert_mlp(hidden, gate_up, down, owner.act_fn)

        @staticmethod
        def backward(ctx, grad_out):
            if torch.is_grad_enabled():
                raise RuntimeError("expert streaming does not support higher-order gradients")
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None, None
            _validate_training_activation(ctx.act_fn)
            (hidden,) = ctx.saved_tensors
            with ctx.owner.pool.lease(ctx.owner.reader, ctx.expert) as (gate_up, down):
                for hint in ctx.hint_prev:
                    ctx.owner.pool.prefetch(ctx.owner.reader, hint)
                if ctx.owner.pool.packed_only:
                    (grad_hidden, _) = ctx.owner.pool.group_compute.gemm.vjp(
                        ctx.act_fn, hidden, (gate_up, down), grad_out,
                    )
                    return grad_hidden, None, None, None, None, None
                local = hidden.detach().requires_grad_(True)
                # Only the recompute replays the forward's autocast state. The VJP itself runs
                # in the caller's backward state, as eager autograd does, so a backward inside
                # or outside an autocast region matches the resident module either way.
                with torch.enable_grad(), torch.autocast(ctx.device_type, **ctx.autocast_kwargs):
                    result = expert_mlp(local, gate_up, down, ctx.act_fn)
                (grad_hidden,) = torch.autograd.grad(result, local, grad_out)
            return grad_hidden, None, None, None, None, None

    class PooledWeightedExpert(torch.autograd.Function):
        """``expert_mlp(hidden) * weights`` as one node over a pool, for two reads.

        It saves only the gathered hidden slice and the routing weights, never the expert's
        output, so a checkpoint recompute can run it with ``replay=True``: no lease, a zero
        output, and the same two saved inputs the backward needs. Backward leases the expert
        once, rebuilds the multiply under the forward's autocast state and differentiates with
        respect to the hidden slice and the routing weights. First-order only, like
        ``PooledExpert``. The forward's routing decisions reach a recompute through the router
        replay of ``_routing_forward``; a recompute that routed elsewhere would be a bug there.
        A group can keep its micro-batch GEMM and routing-weight multiply shapes while sharing
        each expert lease. This node saves its own segment sizes for backward, including when
        the replay skips computation. Segmented mode uses the direct VJP for those segments.
        """

        @staticmethod
        def forward(ctx, hidden, weights, owner, expert, replay, nxt, prv, segments, computed):
            ctx.owner = owner
            ctx.act_fn = owner.act_fn
            ctx.expert = expert
            ctx.hint_prev = prv  # the backward visits experts in the reverse order
            ctx.device_type = hidden.device.type
            ctx.autocast_kwargs = _autocast_state(ctx.device_type)
            ctx.segments = segments
            ctx.direct_vjp = segments is not None and owner.expert_gemm in ("segmented", "lt_fused")
            ctx.save_for_backward(hidden, weights)
            if replay:
                # The consumers of this product (the cast and index_add_) keep it for its
                # shape alone, so the backward never reads this zero.
                return hidden.new_zeros(()).expand_as(hidden)
            if computed is not None:
                return owner.scale(computed, weights)
            scope = _active_scope()
            phase = "recompute_forward" if scope is not None and scope.replay else "init_forward"
            with owner.pool.lease(
                owner.reader, expert, phase=phase, layer_idx=owner.layer_idx
            ) as (gate_up, down):
                for hint in nxt:
                    owner.pool.prefetch(owner.reader, hint)
                if segments is not None and owner.expert_lt is not None:
                    compute_hidden = lt_input(hidden, ctx.autocast_kwargs)
                    if compute_hidden is not None:
                        with torch.autocast(ctx.device_type, enabled=False):
                            backend = owner.expert_lt.prepare(
                                compute_hidden, gate_up, down, segments,
                            )
                            if backend is not None:
                                return backend.expert_forward(
                                    compute_hidden, weights, gate_up, down, segments,
                                )
                if segments is not None and len(segments) > 1:
                    return torch.cat([
                        weighted_mlp(rows, routing, gate_up, down, owner, ctx.act_fn)
                        for rows, routing in zip(hidden.split(segments), weights.split(segments))
                    ])
                return weighted_mlp(hidden, weights, gate_up, down, owner, ctx.act_fn)

        @staticmethod
        def backward(ctx, grad_out):
            if torch.is_grad_enabled():
                raise RuntimeError("expert streaming does not support higher-order gradients")
            need_hidden, need_weights = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
            if not (need_hidden or need_weights):
                return None, None, None, None, None, None, None, None, None
            _validate_training_activation(ctx.act_fn)
            hidden, weights = ctx.saved_tensors

            def vjp(rows: Any, routing: Any, grad: Any) -> Tuple[Any, ...]:
                if ctx.direct_vjp:
                    from soup_cli.utils.direct_expert_backward import expert_vjp

                    autocast = ctx.autocast_kwargs
                    with torch.autocast(ctx.device_type, enabled=False):
                        pair = expert_vjp(
                            rows, routing, gate_up, down, grad,
                            need_hidden=need_hidden, need_weights=need_weights,
                            autocast_dtype=autocast["dtype"] if autocast["enabled"] else None,
                        )
                    return tuple(value for value in pair if value is not None)
                if ctx.owner.pool.packed_only:
                    packed = ctx.owner.pool.group_compute.gemm
                    pair = packed.vjp(
                        ctx.act_fn, rows, (gate_up, down), grad, routing,
                        need_hidden=need_hidden, need_routing=need_weights,
                    )
                    return tuple(value for value in pair if value is not None)
                return weighted_expert_vjp(
                    rows, routing, grad, gate_up, down, ctx.owner, ctx.act_fn,
                    ctx.autocast_kwargs, need_hidden=need_hidden, need_weights=need_weights,
                )

            with ctx.owner.pool.lease(
                ctx.owner.reader, ctx.expert, phase="backward_dX", layer_idx=ctx.owner.layer_idx
            ) as (gate_up, down):
                for hint in ctx.hint_prev:
                    ctx.owner.pool.prefetch(ctx.owner.reader, hint)
                if ctx.segments is not None and ctx.owner.expert_lt is not None:
                    compute_hidden = lt_input(hidden, ctx.autocast_kwargs)
                    if compute_hidden is not None:
                        with torch.autocast(ctx.device_type, enabled=False):
                            backend = ctx.owner.expert_lt.prepare(
                                compute_hidden, gate_up, down, ctx.segments,
                            )
                            if backend is not None:
                                dx, dw = backend.expert_backward(
                                    compute_hidden, weights, gate_up, down, grad_out, ctx.segments,
                                    need_hidden, need_weights,
                                )
                                return (
                                    dx.to(hidden.dtype) if need_hidden else None,
                                    dw if need_weights else None,
                                    None, None, None, None, None, None, None,
                                )
                if ctx.segments is None or len(ctx.segments) == 1:
                    grads = vjp(hidden, weights, grad_out)
                else:
                    segment_grads = [
                        vjp(rows, routing, grad)
                        for rows, routing, grad in zip(
                            hidden.split(ctx.segments),
                            weights.split(ctx.segments),
                            grad_out.split(ctx.segments),
                        )
                    ]
                    grads = tuple(torch.cat(parts) for parts in zip(*segment_grads))
            grad_hidden = grads[0] if need_hidden else None
            grad_weights = grads[-1] if need_weights else None
            return grad_hidden, grad_weights, None, None, None, None, None, None, None

    native_weighted_forward = PooledWeightedExpert.forward
    native_weighted_backward = PooledWeightedExpert.backward

    def expert_segments(
        token_idx: Any, top_k_pos: Any, boundaries: Any, group_count: int,
    ) -> Tuple[Any, Any, Optional[list[int]]]:
        if boundaries is None:
            return token_idx, top_k_pos, None
        # Stable sorting keeps the original top-k/row order within every micro-batch.
        batch = torch.bucketize(token_idx.contiguous(), boundaries, right=True)
        counts = [count for count in torch.bincount(batch, minlength=group_count).tolist() if count]
        if len(counts) <= 1:
            return token_idx, top_k_pos, None
        order = batch.argsort(stable=True)
        return token_idx[order], top_k_pos[order], counts

    class StreamedExperts(nn.Module):
        """Drop-in for a transformers experts module; reads each expert on use.

        ``source`` is either an :class:`ExpertFetcher` (every use dequantises the expert into
        fresh tensors) or an :class:`ExpertBufferPool` (every use leases the one bounded arena,
        validates routing and the activation, and records :attr:`last_trace`). The two numerics
        are the same eager loop.

        Opt-in levers, all off by default and all on either source: ``two_reads`` (the routing
        multiply moves inside the expert node so a checkpoint recompute reads nothing),
        ``grouped_expert_routes`` (one ``nonzero`` finds the hit experts and their rows) and
        the instance or class attribute ``fast_row_gather`` (light autograd gathers, see
        :func:`fast_gather_functions`).

        ``materialize_recompute`` (off) keeps a two-read recompute from skipping the experts:
        for a caller that needs a real recompute output they are computed again.
        """

        fast_row_gather = False
        materialize_recompute = False

        def __init__(
            self, reader, source, act_fn, layer_idx, two_reads=False, grouped_expert_routes=False,
            expert_gemm="native", expert_lt=None,
        ):
            super().__init__()
            if type(grouped_expert_routes) is not bool:
                raise ValueError("grouped_expert_routes must be a bool")
            self.pool = source if isinstance(source, ExpertBufferPool) else None
            self.fetcher = None if self.pool is not None else source
            if self.pool is not None:
                self.pool.validate_reader(reader)
                if not callable(act_fn) or (
                    isinstance(act_fn, nn.Module) and any(True for _ in act_fn.parameters())
                ):
                    raise ValueError("expert activation must be callable without parameters")
            self.reader = reader
            self.act_fn = act_fn
            self.layer_idx = layer_idx
            self.num_experts = reader.count
            self.two_reads = bool(two_reads)
            self.grouped_expert_routes = grouped_expert_routes
            if expert_gemm in ("segmented", "lt_fused"):
                if not (self.pool is not None and self.two_reads and grouped_expert_routes):
                    raise ValueError(
                        f"training.stream_expert_gemm={expert_gemm!r} requires pooled experts, "
                        "two_reads=True and grouped_expert_routes=True"
                    )
                if self.pool.group_compute is not None:
                    if expert_gemm == "lt_fused":
                        raise ValueError(
                            "training.stream_expert_gemm='lt_fused' requires "
                            "training.stream_experts to be unset"
                        )
                    from soup_cli.utils.expert_training import validate_segmented_group_backend

                    validate_segmented_group_backend(
                        self.pool.group_compute.options.backend, device=self.pool.device,
                    )
            if expert_gemm == "lt_fused":
                if expert_lt is None:
                    from soup_cli.utils.expert_gemm_lt import FusedExpert, check_supported

                    check_supported(self.pool.device)
                    expert_lt = FusedExpert(str(self.pool.device), strict=True)
                self.pool.expert_lt = expert_lt
            self.expert_gemm = expert_gemm
            self.linear, self.scale = functional.linear, torch.mul
            if expert_gemm == "batch_invariant":
                from soup_cli.utils import invariant_gemm

                self.linear, self.scale = invariant_gemm.linear, invariant_gemm.scale_rows
            #: One row per expert visited by the latest pooled ``forward`` call, bounded by the
            #: expert count; a checkpoint recompute is a forward call and replaces it. Backward
            #: leases add no rows (``pool.fetches`` counts them).
            self.last_trace: list = []
            self._forward_lock = threading.Lock()

        @property
        def expert_lt(self) -> Any:
            return self.pool.expert_lt if self.expert_gemm == "lt_fused" else None

        def fetch(self, expert):
            if self.fetcher is None:
                raise RuntimeError("pooled experts are leased from their pool, not fetched")
            return self.fetcher.fetch(self.reader, expert)

        def _routes(self, expert_mask):
            if self.grouped_expert_routes:
                return _grouped_expert_routes(expert_mask)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            return _default_expert_routes(expert_mask, expert_hit)

        def _gather(self, hidden_states, top_k_weights, token_idx, top_k_pos):
            if self.fast_row_gather:
                gather_rows, gather_weights = fast_gather_functions()
                return (
                    gather_rows.apply(hidden_states, token_idx),
                    gather_weights.apply(top_k_weights, token_idx, top_k_pos),
                )
            return hidden_states[token_idx], top_k_weights[token_idx, top_k_pos, None]

        def _replaying(self):
            # Inside a two-read checkpoint recompute no expert is read.
            scope = _active_scope() if self.two_reads else None
            return scope is not None and scope.replay and not self.materialize_recompute

        def _segment_route(self, token_idx, top_k_pos, boundaries, group_sizes):
            if boundaries is not None:
                # Preserve top-k/row order inside each micro-batch segment.
                batch = torch.bucketize(token_idx.contiguous(), boundaries, right=True)
                counts = torch.bincount(batch, minlength=len(group_sizes)).tolist()
                segments = tuple(count for count in counts if count)
                if len(segments) > 1:
                    order = batch.argsort(stable=True)
                    return token_idx[order], top_k_pos[order], segments
            if group_sizes is not None and self.expert_gemm in ("segmented", "lt_fused"):
                # An expert reached by only one micro-batch still uses the direct VJP.
                return token_idx, top_k_pos, (token_idx.numel(),)
            return token_idx, top_k_pos, None

        def _forward_grouped(self, hidden, route_weights, output, routes, boundaries, sizes):
            compute = self.pool.group_compute
            if compute.gemm is not None:
                if hidden.dtype != torch.bfloat16 or (
                    torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") != torch.bfloat16
                ):
                    raise ValueError("training.stream_experts requires CUDA BF16 activations")
            visit = []
            for expert, position, tokens in routes:
                tokens, position, segments = self._segment_route(
                    tokens, position, boundaries, sizes,
                )
                visit.append((expert, position, tokens, segments))

            # Check the actual largest bucket across the entire layer before leasing any weights.
            buckets = []
            for start in range(0, len(visit), compute.width):
                group = visit[start:start + compute.width]
                counts = [segments or [tokens.numel()] for _, _, tokens, segments in group]
                calls = list(zip_longest(*counts, fillvalue=0))
                for rows in calls:
                    compute.check_call(rows)
                buckets.append((group, calls))

            scope = _active_scope()
            phase = "recompute_forward" if scope is not None and scope.replay else "init_forward"
            for group, calls in buckets:
                rows = [
                    {
                        "layer": self.layer_idx, "expert": expert, "token_routes": tokens.numel(),
                        "logical_bytes_read": 0, "status": "loading",
                    }
                    for expert, _, tokens, _ in group
                ]
                self.last_trace.extend(rows)
                experts = [expert for expert, _, _, _ in group]
                read_bytes = []
                try:
                    with self.pool.lease_group(
                        self.reader, experts, phase=phase, layer_idx=self.layer_idx,
                        read_bytes=read_bytes,
                    ) as pairs, torch.no_grad():
                        indices = [tokens.split(segments or [tokens.numel()])
                                   for _, _, tokens, segments in group]
                        results = [[] for _ in group]
                        for call, counts in enumerate(calls):
                            active = [index for index, count in enumerate(counts) if count]
                            computed = compute.forward(
                                [hidden[indices[index][call]] for index in active],
                                [pairs[index] for index in active], self.act_fn,
                            )
                            for index, value in zip(active, computed):
                                results[index].append(value)
                except BaseException:
                    for row in rows:
                        row["status"] = "error"
                    raise
                finally:
                    for row, count in zip(rows, read_bytes):
                        row["logical_bytes_read"] = count
                # Build the same autograd nodes in the same expert order as the single-slot path.
                # Only the gathered inputs are saved by these nodes, never an arena view.
                for (expert, position, tokens, segments), parts, row in zip(group, results, rows):
                    state, weights = self._gather(hidden, route_weights, tokens, position)
                    computed = parts[0] if len(parts) == 1 else torch.cat(parts)
                    if self.two_reads:
                        current = PooledWeightedExpert.apply(
                            state, weights, self, expert, False, (), (), segments, computed,
                        )
                    else:
                        current = PooledExpert.apply(state, self, expert, (), (), computed)
                        current = current * weights
                    row["status"] = "ok"
                    output.index_add_(0, tokens, current.to(output.dtype))
            return output

        def validate_decoupled_backward(self) -> None:
            if getattr(self, "expert_gemm", "native") != "native":
                raise ValueError("mbr_decoupled_subwindow requires native expert GEMM")
            if getattr(self.pool, "group_compute", None) is not None:
                raise ValueError("mbr_decoupled_subwindow does not support grouped expert compute")
            if PooledWeightedExpert.forward is not native_weighted_forward:
                raise ValueError(
                    "mbr_decoupled_subwindow requires the native pooled expert forward"
                )
            if PooledWeightedExpert.backward is not native_weighted_backward:
                raise ValueError(
                    "mbr_decoupled_subwindow requires the native pooled expert backward"
                )

        def backward_from_inputs(
            self, hidden: Any, ids: Any, weights: Any, grad_output: Any, *,
            group_sizes: Sequence[int], autocast_kwargs: Dict[str, Any],
        ) -> Tuple[Any, Any, int]:
            """Differentiate detached routed inputs with one lease per hit expert.

            Reuse the pooled expert node's VJP on one micro-batch segment at a time.
            Reverse expert order matches the normal autograd accumulation order.
            """
            self.validate_decoupled_backward()
            if self.pool is None or not self.two_reads:
                raise ValueError("decoupled expert backward requires a two-read expert buffer pool")
            if any(tensor.requires_grad for tensor in (hidden, weights, grad_output)):
                raise ValueError("decoupled expert backward requires detached inputs")
            if grad_output.shape != hidden.shape:
                raise ValueError("expert backward grad_output shape must match hidden states")
            if not group_sizes or sum(group_sizes) != len(hidden) or min(group_sizes) < 0:
                raise ValueError("expert backward group sizes must cover the hidden states")
            if not self._forward_lock.acquire(blocking=False):
                raise RuntimeError("expert forward is already active")
            try:
                self._validate_pooled_routing(hidden, ids, weights, differentiable=True)
                expert_mask = functional.one_hot(ids, num_classes=self.num_experts).permute(2, 1, 0)
                routes = list(self._routes(expert_mask))
                del expert_mask
                boundaries = (
                    ids.new_tensor(group_sizes).cumsum(0)[:-1] if len(group_sizes) > 1 else None
                )
                grad_hidden = torch.zeros_like(hidden)
                grad_weights = torch.zeros_like(weights)
                with torch.no_grad(), torch.autocast(hidden.device.type, enabled=False):
                    for expert, slots, tokens in reversed(routes):
                        tokens, slots, segments = self._segment_route(
                            tokens, slots, boundaries, group_sizes,
                        )
                        sizes = segments if segments is not None else [tokens.numel()]
                        with self.pool.lease(
                            self.reader, expert, phase="backward_dX", layer_idx=self.layer_idx
                        ) as (gate_up, down):
                            for rows, positions in zip(tokens.split(sizes), slots.split(sizes)):
                                d_hidden, d_weights = weighted_expert_vjp(
                                    hidden[rows], weights[rows, positions, None], grad_output[rows],
                                    gate_up, down, self, self.act_fn, autocast_kwargs,
                                    need_hidden=True, need_weights=True,
                                )
                                grad_hidden.index_add_(0, rows, d_hidden)
                                grad_weights[rows, positions] = d_weights.squeeze(-1)
                return grad_hidden, grad_weights, len(routes)
            finally:
                self._forward_lock.release()

        def forward(self, hidden_states, top_k_index, top_k_weights, *, group_sizes=None):
            if self.pool is not None:
                return self._forward_pooled(
                    hidden_states, top_k_index, top_k_weights, group_sizes
                )
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = functional.one_hot(top_k_index, num_classes=self.num_experts)
                expert_mask = expert_mask.permute(2, 1, 0)
            replay = self._replaying()
            for expert, top_k_pos, token_idx in self._routes(expert_mask):
                current_state, weights = self._gather(
                    hidden_states, top_k_weights, token_idx, top_k_pos
                )
                if self.two_reads:
                    current = _WeightedExpert.apply(current_state, weights, self, expert, replay)
                else:
                    current = _ExpertMLP.apply(current_state, self, expert)
                    current = current * weights
                final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
            return final_hidden_states

        def _validate_pooled_routing(
            self, hidden_states: Any, top_k_index: Any, top_k_weights: Any, *,
            differentiable: bool,
        ) -> None:
            self.pool.validate_reader(self.reader)
            _validate_routing(hidden_states, top_k_index, top_k_weights, self.pool)
            if differentiable:
                _validate_training_activation(self.act_fn)
            if top_k_index.shape[1] > self.num_experts:
                raise ValueError("routing top-k exceeds the expert count")
            if top_k_index.numel() and (
                top_k_index.min().item() < 0 or top_k_index.max().item() >= self.num_experts
            ):
                raise ValueError("routing contains an expert outside the reader")

        def _forward_pooled(self, hidden_states, top_k_index, top_k_weights, group_sizes):
            if not self._forward_lock.acquire(blocking=False):
                raise RuntimeError("expert forward is already active")
            try:
                self.last_trace = []
                if group_sizes is not None:
                    rows = hidden_states.shape[0]
                    if not isinstance(group_sizes, Sequence) or not group_sizes or any(
                        type(size) is not int or size <= 0 for size in group_sizes
                    ) or sum(group_sizes) != rows:
                        raise ValueError(
                            f"group_sizes must be positive integers covering all {rows} rows"
                        )
                differentiable = torch.is_grad_enabled() and (
                    hidden_states.requires_grad or top_k_weights.requires_grad
                )
                self._validate_pooled_routing(
                    hidden_states, top_k_index, top_k_weights, differentiable=differentiable
                )
                compute = self.pool.group_compute
                replay = self._replaying()
                if compute is not None and not replay:
                    compute.check_activations(
                        tokens=hidden_states.shape[0], top_k=top_k_index.shape[1],
                        experts=self.num_experts,
                    )
                final_hidden_states = torch.zeros_like(hidden_states)
                expert_mask = functional.one_hot(top_k_index, num_classes=self.num_experts)
                expert_mask = expert_mask.permute(2, 1, 0)
                routes = self._routes(expert_mask)
                boundaries = None
                if group_sizes is not None and len(group_sizes) > 1:
                    boundaries = top_k_index.new_tensor(group_sizes).cumsum(0)[:-1]
                if compute is not None and not replay:
                    return self._forward_grouped(
                        hidden_states, top_k_weights, final_hidden_states, routes,
                        boundaries, group_sizes,
                    )
                # Look ahead in this layer's visit order only. Backward walks it in reverse.
                hinting = bool(self.pool.prefetch_enabled)
                if hinting:
                    routes = list(routes)
                    visit = tuple(expert for expert, _, _ in routes)
                    depth = self.pool.prefetch_staging
                for position, (expert, top_k_pos, token_idx) in enumerate(routes):
                    nxt = prv = ()
                    if hinting:
                        nxt = visit[position + 1:position + 1 + depth]
                        prv = visit[max(0, position - depth):position][::-1]
                    row = {
                        "layer": self.layer_idx, "expert": expert,
                        "token_routes": token_idx.numel(),
                        "logical_bytes_read": 0, "status": "loading",
                    }
                    self.last_trace.append(row)
                    before = self.reader.bytes_read
                    fetches = self.pool.fetches
                    try:
                        token_idx, top_k_pos, segments = self._segment_route(
                            token_idx, top_k_pos, boundaries, group_sizes,
                        )
                        current_state, weights = self._gather(
                            hidden_states, top_k_weights, token_idx, top_k_pos
                        )
                        if self.two_reads:
                            current = PooledWeightedExpert.apply(
                                current_state, weights, self, expert, replay, nxt, prv, segments,
                                None,
                            )
                        else:
                            current = PooledExpert.apply(
                                current_state, self, expert, nxt, prv, None,
                            )
                            current = current * weights
                        row["status"] = "replay" if replay else "ok"
                    except BaseException:
                        row["status"] = "error"
                        raise
                    finally:
                        if hinting:
                            # The reader's counter also moves for the expert read ahead.
                            row["logical_bytes_read"] = (
                                self.pool.last_lease_bytes if self.pool.fetches != fetches else 0
                            )
                        else:
                            row["logical_bytes_read"] = self.reader.bytes_read - before
                    # Outside the load status on purpose: the lease is over, and a non-reentrant
                    # checkpoint recompute may stop here (it raises once every saved tensor has
                    # been recomputed), which is not an expert load failure.
                    final_hidden_states.index_add_(
                        0, token_idx, current.to(final_hidden_states.dtype)
                    )
                return final_hidden_states
            finally:
                self._forward_lock.release()

    return StreamedExperts


_STREAMED_EXPERTS_CLASS = None


def streamed_experts_class() -> Any:
    global _STREAMED_EXPERTS_CLASS
    if _STREAMED_EXPERTS_CLASS is None:
        _STREAMED_EXPERTS_CLASS = _build_streamed_experts_class()
    return _STREAMED_EXPERTS_CLASS


def find_experts_module(layer: Any) -> Optional[Tuple[Any, str, Any]]:
    """``(parent, attribute, module)`` of a layer's fused routed-experts module.

    Matched by shape of contract, not by class name: a child named ``experts``
    holding 3-D ``gate_up_proj`` and ``down_proj`` parameters, the layout every
    transformers 5.x MoE uses. ``None`` for a dense layer.
    """
    for name, module in layer.named_modules():
        parent_name, _, leaf = name.rpartition(".")
        if leaf != "experts":
            continue
        gate_up = getattr(module, "gate_up_proj", None)
        down = getattr(module, "down_proj", None)
        if getattr(gate_up, "dim", lambda: 0)() == 3 and getattr(down, "dim", lambda: 0)() == 3:
            parent = layer.get_submodule(parent_name) if parent_name else layer
            return parent, leaf, module
    return None


#: Decoder layers whose MoE output reaches only views and additions before the residual,
#: none of which saves it for its values (transformers 5.19, read per class), and whose real
#: layer has a gradient comparison with the resident model. A two-read recompute returns
#: zeros there; any op that saved them would corrupt the gradients.
TWO_READ_DECODERS = frozenset({"DeepseekV3DecoderLayer"})


def install_expert_streaming(
    layers: Sequence[Any],
    readers: Mapping[int, ExpertShardReader],
    source: Any,
    *,
    two_reads: bool = False,
    grouped_expert_routes: bool = False,
    expert_gemm: str = "native",
    expert_gemm_strict: bool = True,
) -> int:
    """Replace each MoE layer's experts module with a ``StreamedExperts``.

    ``source`` is an :class:`ExpertFetcher` or an :class:`ExpertBufferPool`; both are
    caller-owned, and so are the readers. Every layer is validated before any is replaced,
    so a refused install leaves the model as it was. With a pool the routed experts must also
    hold exactly the frozen ``gate_up_proj`` and ``down_proj`` parameters, and every reader
    must fit the pool's slot. ``grouped_expert_routes`` (off) makes each replacement find its
    hit experts and their rows with one ``nonzero``.

    Runs before the decoder-layer name maps are taken, so the fused expert
    parameters leave the layer and the layer pool never allocates them.
    ``two_reads`` also routes the MoE block's router (``.gate``) through
    :func:`_routing_forward`, whose decisions a two-read recompute replays.
    ``expert_gemm="batch_invariant"`` selects the fixed-order CUDA matmul and
    routing-weight reduction for pooled, two-read experts with grouped routes.
    ``expert_gemm="segmented"`` uses native per-micro-batch projections and a direct VJP
    for those experts when called with group sizes.
    ``expert_gemm="lt_fused"`` uses that visit geometry and can fuse BF16 CUDA visits.
    ``expert_gemm_strict=False`` allows a warned fallback if the fused extension build fails.

    Two-read contract. Each checkpointed layer call keeps its own record, so gradient
    accumulation, several forwards before one backward, ``retain_graph`` backwards, no-grad
    forwards and exceptions are handled as on the default path. In the recompute the
    routed-experts output is zero (the MoE output is shared expert + 0).

    Forward hooks: the checkpoint context from :func:`checkpoint_context_fn` refuses the
    layer call with a ``RuntimeError`` while the decoder layer, its MoE block or its routed
    experts carries a forward hook, or while a global forward hook is registered. It checks
    when the layer's forward starts and again when its recompute starts, so a hook
    registered after ``build_streamed_model`` (or between forward and backward) is refused
    before its gradient is used. A refused call has not stepped the optimizer, so nothing
    is updated from wrong gradients. Hooks on the router, attention, norms or the
    ``StreamedDecoderLayer`` wrapper, and forward pre-hooks, see the forward's values and
    are allowed. No hook is accepted on the strength of what it does, and there is no
    fallback to three reads.

    Patched ``forward``: not checked. A ``forward`` replaced on the decoder layer or on
    any module inside it that uses the MoE output's values in the backward receives
    wrong gradients without an error; do not patch a two-read layer.
    Returns the number of layers converted.
    """
    import torch.nn as nn

    from soup_cli.utils.invariant_gemm import EXPERT_GEMMS, check_supported

    if type(grouped_expert_routes) is not bool:
        raise ValueError("grouped_expert_routes must be a bool")
    if any(
        isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < len(layers)
        for idx in readers
    ):
        raise ValueError("expert reader layer index is outside the supplied layers")
    pooled = isinstance(source, ExpertBufferPool)
    if expert_gemm not in EXPERT_GEMMS:
        raise ValueError(f"training.stream_expert_gemm must be one of {EXPERT_GEMMS}")
    if expert_gemm == "batch_invariant":
        if not (pooled and two_reads and grouped_expert_routes):
            raise ValueError(
                "training.stream_expert_gemm='batch_invariant' requires pooled experts, "
                "two_reads=True and grouped_expert_routes=True"
            )
        from soup_cli.utils.layer_stream_runtime import _torch_dtype

        check_supported(source.device, _torch_dtype(source.dtype))
    lt_options = {}
    if expert_gemm == "lt_fused":
        if not (pooled and two_reads and grouped_expert_routes):
            raise ValueError(
                "training.stream_expert_gemm='lt_fused' requires pooled experts, "
                "two_reads=True and grouped_expert_routes=True"
            )
        from soup_cli.utils.expert_gemm_lt import FusedExpert
        from soup_cli.utils.expert_gemm_lt import check_supported as check_lt_supported

        check_lt_supported(source.device)
        lt_options["expert_lt"] = FusedExpert(str(source.device), strict=expert_gemm_strict)
    cls = streamed_experts_class()
    replacements = []
    experts_modules = []
    for idx, layer in enumerate(layers):
        reader = readers.get(idx)
        found = find_experts_module(layer)
        if reader is None:
            if found is not None:
                raise ValueError(
                    f"decoder layer {idx} has a routed-experts module but the cache has "
                    f"no experts file for it — reshard the checkpoint"
                )
            continue
        if found is None:
            raise ValueError(
                f"the cache has an experts file for decoder layer {idx}, which has no "
                f"routed-experts module — reshard the checkpoint"
            )
        parent, attr, module = found
        expected_gate_up = tuple(int(dim) for dim in module.gate_up_proj.shape)
        expected_down = tuple(int(dim) for dim in module.down_proj.shape)
        stored_gate_up = (reader.count, *reader.shapes[GATE_UP])
        stored_down = (reader.count, *reader.shapes[DOWN])
        if (expected_gate_up, expected_down) != (stored_gate_up, stored_down):
            raise ValueError(
                f"decoder layer {idx}: the model's experts are {expected_gate_up} / "
                f"{expected_down} but the experts file holds {reader.count} x "
                f"{reader.shapes[GATE_UP]} / {reader.shapes[DOWN]} — reshard the checkpoint"
            )
        names = [name for name, _ in module.named_parameters()]
        if any(name.startswith("lora_") or ".lora_" in name for name in names):
            raise ValueError(
                f"decoder layer {idx}: adapters on the routed experts cannot be trained "
                f"while the experts are streamed one at a time; target attention or the "
                f"shared expert instead"
            )
        if pooled:
            source.validate_reader(reader)
            if set(names) != {"gate_up_proj", "down_proj"}:
                raise ValueError(
                    f"decoder layer {idx}: routed experts must hold exactly the frozen "
                    f"gate_up_proj and down_proj parameters but hold {sorted(names)}; extra "
                    f"parameters on routed experts are unsupported"
                )
            if any(parameter.requires_grad for parameter in module.parameters()):
                raise ValueError(
                    f"decoder layer {idx}: routed-expert weights must stay frozen; the "
                    f"backward goes through streamed routed experts but never trains them"
                )
        router = getattr(parent, "gate", None) if two_reads else None
        if two_reads and type(layer).__name__ not in TWO_READ_DECODERS:
            raise ValueError(
                f"decoder layer {idx} is a {type(layer).__name__}: two reads are admitted "
                f"only where the MoE output is consumed by views and additions "
                f"({', '.join(sorted(TWO_READ_DECODERS))})"
            )
        if two_reads and not isinstance(router, nn.Module):
            raise ValueError(
                f"decoder layer {idx}: two reads replay the router's top-k decisions, but "
                f"the MoE block has no router module at `.gate`"
            )
        if any(module is other for other in experts_modules):
            raise ValueError(
                f"decoder layer {idx}: its routed-experts module is also the one of an "
                f"earlier layer; aliased modules cannot take two replacements"
            )
        experts_modules.append(module)
        replacements.append((
            parent, attr,
            cls(
                reader, source, module.act_fn, idx,
                two_reads=two_reads, grouped_expert_routes=grouped_expert_routes,
                expert_gemm=expert_gemm,
                **lt_options,
            ),
            router,
        ))
    for parent, attr, replacement, router in replacements:
        setattr(parent, attr, replacement)
        if router is not None:
            router.forward = types.MethodType(_routing_forward, router)
    return len(replacements)
