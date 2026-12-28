"""Architecture-aware async B-side staging, 1 MiB subtree checkpoint commitments,
256-slot pinned key ring, and non-blocking background win handover.

Architecture routing:
  - x86_64: supports optional off-GPU cpu_b worker (AVX-512 SIMD in upstream cpu_b.rs).
  - aarch64 (GB10 Grace): strictly routes to low-priority GPU side-stream staggered
    1-layer/step staging so we NEVER hit upstream cpu_b.rs's unvectorized scalar path.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
import platform
import struct
import threading
import time
from typing import Any, Callable, Sequence

CHUNK_BYTES = 1024
SUBTREE_LEAVES_1MIB = 1024  # 1024 * 1024B = 1 MiB per checkpoint subtree

_U32 = 0xFFFFFFFF
_B3_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
_B3_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_KEY_WORDS = struct.Struct("<8I")
_B3_BLOCK_WORDS = struct.Struct("<16I")
_B3_CHUNK_START = 1
_B3_CHUNK_END = 2
_B3_PARENT = 4
_B3_ROOT = 8
_B3_KEYED_HASH = 16


def _rotr32(v: int, n: int) -> int:
    return ((v >> n) | ((v << (32 - n)) & _U32)) & _U32


def _b3_g(s: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    s[a] = (s[a] + s[b] + mx) & _U32
    s[d] = _rotr32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & _U32
    s[b] = _rotr32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + my) & _U32
    s[d] = _rotr32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & _U32
    s[b] = _rotr32(s[b] ^ s[c], 7)


def _b3_compress_cv(
    cv: tuple[int, ...] | list[int],
    msg: tuple[int, ...] | list[int],
    counter: int,
    block_len: int,
    flags: int,
) -> list[int]:
    s = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        _B3_IV[0], _B3_IV[1], _B3_IV[2], _B3_IV[3],
        counter & _U32, (counter >> 32) & _U32, block_len, flags,
    ]
    m = list(msg)
    for r in range(7):
        _b3_g(s, 0, 4, 8, 12, m[0], m[1])
        _b3_g(s, 1, 5, 9, 13, m[2], m[3])
        _b3_g(s, 2, 6, 10, 14, m[4], m[5])
        _b3_g(s, 3, 7, 11, 15, m[6], m[7])
        _b3_g(s, 0, 5, 10, 15, m[8], m[9])
        _b3_g(s, 1, 6, 11, 12, m[10], m[11])
        _b3_g(s, 2, 7, 8, 13, m[12], m[13])
        _b3_g(s, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in _B3_PERM]
    return [s[i] ^ s[i + 8] for i in range(8)]


def detect_b_prep_backend(override: str | None = None, *, machine: str | None = None) -> str:
    """Choose the optimal B-preparation backend for the host CPU/GPU architecture."""
    raw = (override if override is not None else os.environ.get("PEARL_B_PREP_BACKEND", "auto")).strip().lower()
    if raw in ("cpu_b", "gpu_staggered", "sync"):
        return raw
    if raw not in ("", "auto"):
        raise ValueError(f"Unsupported PEARL_B_PREP_BACKEND={raw!r} (expected auto, cpu_b, gpu_staggered, sync)")
    arch = (machine if machine is not None else platform.machine()).strip().lower()
    if arch in ("aarch64", "arm64"):
        # Upstream cpu_b.rs lacks ARM64 SIMD and falls back to scalar loops.
        return "gpu_staggered"
    if arch in ("x86_64", "amd64"):
        return "cpu_b"
    return "gpu_staggered"


def blake3_chunk_cv(
    chunk: bytes | memoryview,
    key: bytes,
    chunk_index: int,
    *,
    is_only_leaf: bool = False,
) -> bytes:
    """Compute one Pearl V4 keyed BLAKE3 1024-byte chunk chaining value.

    Uses exact BLAKE3 chunk compression with `chunk_counter = chunk_index`,
    `KEYED_HASH | CHUNK_START` on block 0, `KEYED_HASH | CHUNK_END` on block 15,
    and `ROOT` on block 15 strictly when `is_only_leaf=True`.
    """
    if len(key) != 32:
        raise ValueError("BLAKE3 key must be 32 bytes")
    if chunk_index < 0:
        raise ValueError("chunk_index must be nonnegative")
    mv = memoryview(chunk).cast("B")
    if len(mv) > CHUNK_BYTES:
        raise ValueError(f"chunk exceeds {CHUNK_BYTES} bytes")
    padded = bytes(mv) if len(mv) == CHUNK_BYTES else bytes(mv) + bytes(CHUNK_BYTES - len(mv))
    cv: list[int] = list(_B3_KEY_WORDS.unpack(key))
    for blk in range(16):
        words = _B3_BLOCK_WORDS.unpack_from(padded, blk * 64)
        flags = _B3_KEYED_HASH
        if blk == 0:
            flags |= _B3_CHUNK_START
        if blk == 15:
            flags |= _B3_CHUNK_END | (_B3_ROOT if is_only_leaf else 0)
        cv = _b3_compress_cv(cv, words, chunk_index, 64, flags)
    return _B3_KEY_WORDS.pack(*cv)


def _blake3_chunk_cv(chunk: bytes | memoryview, key: bytes, chunk_index: int, is_only_leaf: bool) -> bytes:
    return blake3_chunk_cv(chunk, key, chunk_index, is_only_leaf=is_only_leaf)


def _fold_pair(left: bytes, right: bytes, key: bytes, *, is_root: bool = False) -> bytes:
    """Fold two 32-byte CVs using exact Pearl V4 BLAKE3 PARENT compression."""
    key_words = _B3_KEY_WORDS.unpack(key)
    msg_words = _B3_BLOCK_WORDS.unpack(left + right)
    flags = _B3_KEYED_HASH | _B3_PARENT | (_B3_ROOT if is_root else 0)
    return _B3_KEY_WORDS.pack(*_b3_compress_cv(key_words, msg_words, 0, 64, flags))


def _reduce_level(nodes: list[bytes], key: bytes, *, is_final_root: bool = False) -> list[bytes]:
    out: list[bytes] = []
    n = len(nodes)
    use_root = bool(is_final_root and n == 2)
    i = 0
    while i < n:
        if i + 1 < n:
            out.append(_fold_pair(nodes[i], nodes[i + 1], key, is_root=use_root))
        else:
            out.append(nodes[i])
        i += 2
    return out


def compute_tree_root(leaves: Sequence[bytes], key: bytes, *, is_final_root: bool = True) -> bytes:
    if not leaves:
        raise ValueError("Merkle tree requires at least one leaf")
    if len(key) != 32:
        raise ValueError("BLAKE3 key must be 32 bytes")
    cur = list(leaves)
    while len(cur) > 1:
        cur = _reduce_level(cur, key, is_final_root=is_final_root)
    return cur[0]


def multileaf_siblings(leaves: Sequence[bytes], indices: Sequence[int], key: bytes) -> list[bytes]:
    """Compute canonical bottom-up multileaf sibling hashes for sorted unique indices."""
    total = len(leaves)
    if total == 0:
        raise ValueError("Merkle tree requires at least one leaf")
    if len(key) != 32:
        raise ValueError("BLAKE3 key must be 32 bytes")
    idx_set = sorted(set(indices))
    if not idx_set or idx_set[0] < 0 or idx_set[-1] >= total:
        raise ValueError("Leaf indices out of range")
    cur_nodes = list(leaves)
    cur_open = set(idx_set)
    siblings: list[bytes] = []
    while len(cur_nodes) > 1:
        n = len(cur_nodes)
        next_open: set[int] = set()
        for idx in sorted(cur_open):
            sib = idx ^ 1
            if sib < n and sib not in cur_open:
                siblings.append(cur_nodes[sib])
            next_open.add(idx // 2)
        cur_nodes = _reduce_level(cur_nodes, key, is_final_root=True)
        cur_open = next_open
    return siblings


@dataclass(frozen=True)
class RetainedPlanarCommitment:
    """1 MiB subtree checkpoint commitment (~0.003% RAM of full plane).

    Stores ONLY one 32-byte CV per 1 MiB subtree (1024 leaves of 1024B).
    On a rare winning hit, only the 1..2 subtrees intersecting the opened rows
    are rebuilt on demand, verifying every subtree CV against the stored checkpoint.
    """

    key: bytes
    total_leaves: int
    subtree_leaves: int
    checkpoints: tuple[bytes, ...]
    root: bytes

    @property
    def num_subtrees(self) -> int:
        return len(self.checkpoints)

    @property
    def checkpoint_bytes(self) -> int:
        return len(self.checkpoints) * 32

    @classmethod
    def from_leaf_digests(
        cls,
        leaf_digests: Sequence[bytes],
        key: bytes,
        *,
        subtree_leaves: int = SUBTREE_LEAVES_1MIB,
    ) -> RetainedPlanarCommitment:
        if len(key) != 32:
            raise ValueError("BLAKE3 key must be 32 bytes")
        if subtree_leaves < 1 or (subtree_leaves & (subtree_leaves - 1)) != 0:
            raise ValueError("subtree_leaves must be a positive power of two")
        total = len(leaf_digests)
        if total == 0:
            raise ValueError("leaf_digests must not be empty")
        single_subtree = total <= subtree_leaves
        cps: list[bytes] = []
        for start in range(0, total, subtree_leaves):
            sub = leaf_digests[start : min(start + subtree_leaves, total)]
            cps.append(compute_tree_root(sub, key, is_final_root=single_subtree))
        root = cps[0] if single_subtree else compute_tree_root(cps, key, is_final_root=True)
        return cls(
            key=key,
            total_leaves=total,
            subtree_leaves=subtree_leaves,
            checkpoints=tuple(cps),
            root=root,
        )

    @classmethod
    def from_plane_bytes(
        cls,
        raw_plane: bytes | bytearray | memoryview,
        key: bytes,
        *,
        subtree_leaves: int = SUBTREE_LEAVES_1MIB,
    ) -> RetainedPlanarCommitment:
        """Build a Pearl V4 keyed BLAKE3 subtree checkpoint commitment directly from plane bytes."""
        mv = memoryview(raw_plane).cast("B")
        total_leaves = max(1, (len(mv) + CHUNK_BYTES - 1) // CHUNK_BYTES)
        only_leaf = total_leaves == 1
        leaves = [
            blake3_chunk_cv(
                mv[i * CHUNK_BYTES : min((i + 1) * CHUNK_BYTES, len(mv))],
                key,
                i,
                is_only_leaf=only_leaf,
            )
            for i in range(total_leaves)
        ]
        return cls.from_leaf_digests(leaves, key, subtree_leaves=subtree_leaves)

    def touched_subtrees(self, leaf_indices: Sequence[int]) -> list[int]:
        if not leaf_indices:
            raise ValueError("leaf_indices must not be empty")
        out = sorted({int(i) // self.subtree_leaves for i in leaf_indices})
        if out[0] < 0 or out[-1] >= self.num_subtrees:
            raise ValueError("leaf_indices out of range")
        return out

    def open_on_demand(
        self,
        leaf_indices: Sequence[int],
        rebuild_subtree_leaves: Callable[[int, int, int], Sequence[bytes]],
    ) -> tuple[list[bytes], list[int]]:
        """Rebuild ONLY subtrees touched by leaf_indices and return (siblings, touched_subtrees).

        `rebuild_subtree_leaves(subtree_idx, leaf_start, leaf_end)` returns the leaf
        digests for `[leaf_start, leaf_end)`. Raises ValueError if any rebuilt subtree
        disagrees with its retained checkpoint CV.
        """
        idx_sorted = sorted(set(int(i) for i in leaf_indices))
        if not idx_sorted or idx_sorted[0] < 0 or idx_sorted[-1] >= self.total_leaves:
            raise ValueError("leaf_indices out of range")
        single_subtree = self.num_subtrees == 1
        touched = self.touched_subtrees(idx_sorted)
        rebuilt: dict[int, list[bytes]] = {}
        for st in touched:
            lo = st * self.subtree_leaves
            hi = min(lo + self.subtree_leaves, self.total_leaves)
            sub_leaves = list(rebuild_subtree_leaves(st, lo, hi))
            if len(sub_leaves) != hi - lo:
                raise ValueError(f"Rebuilt subtree {st} returned {len(sub_leaves)} leaves, expected {hi - lo}")
            cv = compute_tree_root(sub_leaves, self.key, is_final_root=single_subtree)
            if cv != self.checkpoints[st]:
                raise ValueError(f"Rebuilt subtree {st} CV disagrees with retained checkpoint")
            rebuilt[st] = sub_leaves

        # Walk levels inside each touched subtree (0 .. log2(subtree_leaves)-1),
        # then finish upper levels directly over the small checkpoints array.
        sub_levels = self.subtree_leaves.bit_length() - 1
        siblings: list[bytes] = []
        sub_state: dict[int, tuple[list[bytes], set[int]]] = {}
        for st in touched:
            lo = st * self.subtree_leaves
            local_open = {i - lo for i in idx_sorted if lo <= i < lo + self.subtree_leaves}
            sub_state[st] = (rebuilt[st], local_open)

        for _lvl in range(sub_levels):
            # Emit siblings in global left-to-right index order across touched subtrees.
            for st in touched:
                nodes, open_set = sub_state[st]
                n = len(nodes)
                if n <= 1:
                    continue
                next_open: set[int] = set()
                for loc in sorted(open_set):
                    sib = loc ^ 1
                    if sib < n and sib not in open_set:
                        siblings.append(nodes[sib])
                    next_open.add(loc // 2)
                sub_state[st] = (_reduce_level(nodes, self.key, is_final_root=single_subtree), next_open)

        # Upper tree above checkpoints
        cur_nodes = list(self.checkpoints)
        cur_open = set(touched)
        while len(cur_nodes) > 1:
            n = len(cur_nodes)
            next_open = set()
            for idx in sorted(cur_open):
                sib = idx ^ 1
                if sib < n and sib not in cur_open:
                    siblings.append(cur_nodes[sib])
                next_open.add(idx // 2)
            cur_nodes = _reduce_level(cur_nodes, self.key, is_final_root=True)
            cur_open = next_open

        if cur_nodes[0] != self.root:
            raise ValueError("Upper checkpoint reduction disagrees with retained root")
        return siblings, touched


class PinnedKeyRing:
    """256-slot reusable ring for per-header (key_a, threshold) pairs.

    Deduplicates identical (key_a, threshold) pairs across projections so a 256-layer
    model only consumes 1 slot per distinct (key_a, threshold) per block header,
    eliminating both repeated small CUDA allocations and wraparound slot aliasing.
    """

    def __init__(self, slots: int = 256, *, use_torch: bool = True, device: Any = None):
        if slots < 2:
            raise ValueError("PinnedKeyRing requires at least 2 slots")
        self.slots = int(slots)
        self._cursor = 0
        self._lock = threading.Lock()
        self._key_ring: list[bytes] = [bytes(32)] * self.slots
        self._thr_ring: list[bytes] = [bytes(32)] * self.slots
        self._pair_to_slot: dict[tuple[bytes, bytes], int] = {}
        self._slot_pairs: list[tuple[bytes, bytes] | None] = [None] * self.slots
        self._cuda_keys = None
        self._cuda_thrs = None
        self._host_keys = None
        self._host_thrs = None
        if use_torch:
            try:
                import torch

                if device is not None or torch.cuda.is_available():
                    dev = torch.device("cuda", 0) if device is None else torch.device(device)
                    if dev.type == "cuda":
                        self._host_keys = torch.empty((self.slots, 32), dtype=torch.uint8, pin_memory=True)
                        self._host_thrs = torch.empty((self.slots, 32), dtype=torch.uint8, pin_memory=True)
                        self._cuda_keys = torch.empty((self.slots, 32), dtype=torch.uint8, device=dev)
                        self._cuda_thrs = torch.empty((self.slots, 32), dtype=torch.uint8, device=dev)
            except Exception:
                self._cuda_keys = None

    @property
    def is_cuda_pinned(self) -> bool:
        return self._cuda_keys is not None

    def publish(self, key_a: bytes, threshold: bytes) -> tuple[int, Any, Any]:
        if len(key_a) != 32 or len(threshold) != 32:
            raise ValueError("key_a and threshold must be exactly 32 bytes")
        pair = (bytes(key_a), bytes(threshold))
        with self._lock:
            cached = self._pair_to_slot.get(pair)
            if cached is not None:
                if self._cuda_keys is not None:
                    return cached, self._cuda_keys[cached], self._cuda_thrs[cached]
                return cached, self._key_ring[cached], self._thr_ring[cached]

            slot = self._cursor
            if self._cuda_keys is not None:
                import torch

                self._host_keys[slot].copy_(torch.frombuffer(bytearray(pair[0]), dtype=torch.uint8))
                self._host_thrs[slot].copy_(torch.frombuffer(bytearray(pair[1]), dtype=torch.uint8))
                self._cuda_keys[slot].copy_(self._host_keys[slot], non_blocking=True)
                self._cuda_thrs[slot].copy_(self._host_thrs[slot], non_blocking=True)

            old_pair = self._slot_pairs[slot]
            if old_pair is not None:
                self._pair_to_slot.pop(old_pair, None)
            self._slot_pairs[slot] = pair
            self._pair_to_slot[pair] = slot
            self._key_ring[slot] = pair[0]
            self._thr_ring[slot] = pair[1]
            self._cursor = (slot + 1) % self.slots
            if self._cuda_keys is not None:
                return slot, self._cuda_keys[slot], self._cuda_thrs[slot]
            return slot, self._key_ring[slot], self._thr_ring[slot]


class AsyncBStager:
    """Non-blocking B-side rotation stager with replace_lead=1 and single staging slot.

    - On aarch64 (GB10): staggered 1-layer/step preparation on a low-priority side stream,
      swapping at most `layers_per_step` (default 1) per inference step so no single step
      suffers a 1.0s multi-layer rebuild spike.
    - On x86_64: supports asynchronous background thread preparation (`cpu_b`) feeding a
      ready queue whose entries swap into active layers between forward steps.
    """

    def __init__(
        self,
        *,
        backend: str | None = None,
        replace_lead: int = 1,
        layers_per_step: int = 1,
    ):
        if replace_lead < 0:
            raise ValueError("replace_lead must be nonnegative")
        if layers_per_step < 1:
            raise ValueError("layers_per_step must be >= 1")
        self.backend = detect_b_prep_backend(backend)
        self.replace_lead = int(replace_lead)
        self.layers_per_step = int(layers_per_step)
        self._lock = threading.Lock()
        self._pending: deque[tuple[str, Any, Callable[[], Any]]] = deque()
        self._ready: deque[tuple[str, Any, Any]] = deque()
        self._target_job: Any = None
        self._executor: ThreadPoolExecutor | None = None
        self._inflight: Future | None = None
        self._closed = False
        self.staged_swaps = 0
        self.staggered_steps = 0
        self.cancelled_rotations = 0
        self.errors = 0

    def needs_preemptive_rotation(self, ancestor_age: int, max_window: int = 4) -> bool:
        """True when an ancestor is within `replace_lead` blocks of falling out of window."""
        return ancestor_age >= max(1, max_window - self.replace_lead)

    def schedule_rotation(
        self,
        target_job: Any,
        items: Sequence[tuple[str, Callable[[], Any]]],
    ) -> int:
        """Queue layers to stage for `target_job`. Supersedes any older unfinished rotation."""
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncBStager is closed")
            if self._pending or self._ready:
                self.cancelled_rotations += 1
            self._pending.clear()
            self._ready.clear()
            self._target_job = target_job
            for name, prep_fn in items:
                self._pending.append((name, target_job, prep_fn))
            if self.backend == "cpu_b" and self._pending:
                self._ensure_worker_unlocked()
            return len(self._pending)

    def _ensure_worker_unlocked(self) -> None:
        if self._closed or not self._pending:
            return
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pearl-b-stage")
        if self._inflight is None or self._inflight.done():
            name, job, prep_fn = self._pending.popleft()
            self._inflight = self._executor.submit(self._run_bg, name, job, prep_fn)

    def _run_bg(self, name: str, job: Any, prep_fn: Callable[[], Any]) -> None:
        payload: Any = None
        ok = False
        try:
            payload = prep_fn()
            ok = True
        except Exception:
            with self._lock:
                self.errors += 1
        finally:
            with self._lock:
                self._inflight = None
                if ok and not self._closed and job == self._target_job:
                    self._ready.append((name, job, payload))
                if not self._closed and self._pending:
                    self._ensure_worker_unlocked()

    def step_tick(self, apply_fn: Callable[[str, Any, Any], None]) -> int:
        """Advance staged rotation by up to `layers_per_step` and apply ready swaps."""
        swapped = 0
        if self.backend in ("gpu_staggered", "sync"):
            budget = self.layers_per_step if self.backend == "gpu_staggered" else 10**9
            batch: list[tuple[str, Any, Callable[[], Any]]] = []
            with self._lock:
                while self._pending and len(batch) < budget:
                    batch.append(self._pending.popleft())
                if batch:
                    self.staggered_steps += 1
            for name, job, prep_fn in batch:
                try:
                    payload = prep_fn()
                except Exception:
                    with self._lock:
                        self.errors += 1
                    continue
                with self._lock:
                    still_current = (not self._closed) and (job == self._target_job)
                if still_current:
                    apply_fn(name, job, payload)
                    with self._lock:
                        self.staged_swaps += 1
                    swapped += 1
            return swapped

        # cpu_b async background staging: drain whatever finished without blocking forward!
        ready_items: list[tuple[str, Any, Any]] = []
        with self._lock:
            while self._ready and len(ready_items) < self.layers_per_step:
                ready_items.append(self._ready.popleft())
            if ready_items:
                self.staggered_steps += 1
            if not self._closed and self._pending:
                self._ensure_worker_unlocked()
        for name, job, payload in ready_items:
            with self._lock:
                still_current = (not self._closed) and (job == self._target_job)
            if still_current:
                apply_fn(name, job, payload)
                with self._lock:
                    self.staged_swaps += 1
                swapped += 1
        return swapped

    def pending_count(self) -> int:
        with self._lock:
            inflight = 1 if (self._inflight is not None and not self._inflight.done()) else 0
            return len(self._pending) + len(self._ready) + inflight

    def report(self) -> dict[str, Any]:
        with self._lock:
            inflight = 1 if (self._inflight is not None and not self._inflight.done()) else 0
            return {
                "backend": self.backend,
                "replace_lead": self.replace_lead,
                "layers_per_step": self.layers_per_step,
                "pending": len(self._pending) + len(self._ready) + inflight,
                "staged_swaps": self.staged_swaps,
                "staggered_steps": self.staggered_steps,
                "cancelled_rotations": self.cancelled_rotations,
                "errors": self.errors,
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._pending.clear()
            self._ready.clear()
            ex = self._executor
            self._executor = None
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=True)


class BackgroundWinHandover:
    """Non-blocking background worker for winning-proof opening and saving.

    Keeps CPU Merkle construction, verification, and atomic disk persistence off
    the GPU serving forward thread.
    """

    def __init__(self, *, max_workers: int = 2, max_pending: int = 8):
        if max_workers < 1 or max_pending < 1:
            raise ValueError("max_workers and max_pending must be >= 1")
        self.max_pending = int(max_pending)
        self._executor = ThreadPoolExecutor(max_workers=int(max_workers), thread_name_prefix="pearl-win")
        self._lock = threading.Lock()
        self._inflight: set[Future] = set()
        self.submitted = 0
        self.completed = 0
        self.failed = 0
        self.dropped_backpressure = 0
        self.results: list[Any] = []
        self.last_error = ""
        self._closed = False

    def _on_future_done(self, fut: Future) -> None:
        with self._lock:
            self._inflight.discard(fut)

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future | None:
        with self._lock:
            if self._closed:
                return None
            done = [f for f in self._inflight if f.done()]
            for f in done:
                self._inflight.discard(f)
            if len(self._inflight) >= self.max_pending:
                self.dropped_backpressure += 1
                return None
            fut = self._executor.submit(self._run, fn, args, kwargs)
            self._inflight.add(fut)
            self.submitted += 1
        fut.add_done_callback(self._on_future_done)
        return fut

    def _run(self, fn: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
        try:
            res = fn(*args, **kwargs)
        except Exception as exc:
            with self._lock:
                self.failed += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        with self._lock:
            self.completed += 1
            if res is not None:
                self.results.append(res)
        return res

    def _prune_done(self) -> None:
        with self._lock:
            done = [f for f in self._inflight if f.done()]
            for f in done:
                self._inflight.discard(f)

    def flush(self, timeout: float = 30.0) -> int:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self._prune_done()
            with self._lock:
                pending = list(self._inflight)
                completed_now = self.completed
            if not pending:
                return completed_now
            rem = deadline - time.monotonic()
            if rem <= 0:
                return completed_now
            for fut in pending:
                left = deadline - time.monotonic()
                if left <= 0:
                    with self._lock:
                        return self.completed
                try:
                    fut.result(timeout=min(0.25, left))
                except Exception:
                    pass

    def snapshot(self) -> dict[str, Any]:
        self._prune_done()
        with self._lock:
            return {
                "submitted": self.submitted,
                "completed": self.completed,
                "failed": self.failed,
                "pending": len(self._inflight),
                "dropped_backpressure": self.dropped_backpressure,
                "last_error": self.last_error,
            }

    def close(self, timeout: float = 30.0) -> None:
        with self._lock:
            self._closed = True
        self.flush(timeout=timeout)
        with self._lock:
            has_pending = bool(self._inflight)
        self._executor.shutdown(wait=not has_pending, cancel_futures=has_pending)
