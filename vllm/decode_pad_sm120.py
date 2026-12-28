"""SM120/SM121 Decode-Phase Pad Mining (pure-CPU PadPlaneHasher + 16-slot ring).

Exploits the bandwidth-bound decode regime by riding the existing weight read:
  - Dense projections: pads small decode batches (1..64 rows) up to T=64 or T=128
    using a pre-committed shared synthetic zero+nonce activation plane, slicing
    output[:real_rows] back to inference with zero accuracy impact.
  - Single-GPU MoE w13: STRICTLY pads ONLY experts already activated in the step
    (m_real[e] > 0) up to target_per_active (64..128), keeping all inactive
    experts at 0 rows so weight traffic never balloons on Qwen4 (E=256, top_k=8).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
import threading
import time
from typing import Sequence

PAD_RECORD_BYTES = 256
PAD_RING_SLOTS = 16
CHUNK_BYTES = 1024
TILE_ROWS = 4
SCALE_ONE_BF16 = b"\x80\x3f"


@dataclass(frozen=True)
class PadCommitRecord:
    """Compact 256-byte pre-committed pad plane record placed in the 16-slot ring."""

    slot: int
    key_a: bytes
    nonce: int
    rows: int
    k: int
    values_root: bytes
    scales_root: bytes
    combined_digest: bytes
    created_at: float

    def to_wire_256(self) -> bytes:
        """Pack into a fixed 256-byte aligned record for pinned H2D upload."""
        head = struct.pack(
            "<4sIIIIQ32s32s32s32s",
            b"PPAD",
            self.slot,
            self.rows,
            self.k,
            0,
            self.nonce,
            self.key_a,
            self.values_root,
            self.scales_root,
            self.combined_digest,
        )
        return head.ljust(PAD_RECORD_BYTES, b"\x00")


def _blake3_keyed(data: bytes | memoryview, key: bytes) -> bytes:
    from blake3 import blake3

    return blake3(data, key=key).digest()


def _commit_padded_plane(raw: bytes | memoryview, key: bytes) -> bytes:
    """Compute keyed BLAKE3 root over 1024-byte padded plane (matching Pearl V4)."""
    from blake3 import blake3

    mv = memoryview(raw).cast("B")
    h = blake3(key=key)
    h.update(mv)
    rem = (-len(mv)) % CHUNK_BYTES
    if rem:
        h.update(bytes(rem))
    return h.digest()


def build_pad_plane_bytes(rows: int, k: int, nonce: int) -> tuple[bytes, bytes]:
    """Build deterministic zero+nonce int8 values and unit BF16 scales for decode pad.

    First 8 bytes of each row encode (nonce, row_idx) as non-zero low-energy int8
    markers so every (nonce, row) produces a unique cryptographic commitment without
    perturbing real served rows (which live in rows [0, real_rows) and are sliced back).
    """
    if rows < TILE_ROWS or rows % TILE_ROWS != 0:
        raise ValueError("pad rows must be a positive multiple of 4")
    if k < 1024 or k % 128 != 0:
        raise ValueError("k must be >= 1024 and a multiple of 128")
    values = bytearray(rows * k)
    for r in range(rows):
        seed_bytes = hashlib.blake2s(struct.pack("<QI", nonce, r), digest_size=16).digest()
        off = r * k
        # Keep values bounded in [-127, 127] (signed int8, avoiding -128)
        for j, b in enumerate(seed_bytes):
            values[off + j] = (b & 0x7F) if (b & 0x80) == 0 else ((256 - ((b & 0x7E) or 1)) & 0xFF)
    scales = SCALE_ONE_BF16 * (rows * (k // 8))
    return bytes(values), scales


class PadPlaneHasher:
    """Pure-CPU background pre-committer filling a 16-slot 256-byte ring buffer."""

    def __init__(self, rows: int = 128, k: int = 2048, *, ring_slots: int = PAD_RING_SLOTS):
        if rows < TILE_ROWS or rows % TILE_ROWS != 0:
            raise ValueError("rows must be a positive multiple of 4")
        if k < 1024 or k % 128 != 0:
            raise ValueError("k must be >= 1024 and a multiple of 128")
        if ring_slots < 2:
            raise ValueError("ring_slots must be >= 2")
        self.rows = int(rows)
        self.k = int(k)
        self.ring_slots = int(ring_slots)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._key_a: bytes | None = None
        self._key_epoch = 0
        self._nonce = 0
        self._ring: list[PadCommitRecord | None] = [None] * self.ring_slots
        self._write_pos = 0
        self._read_pos = 0
        self._count = 0
        self._stop = False
        self._thread: threading.Thread | None = None
        self.produced = 0
        self.consumed = 0
        self.key_rotations = 0

    def set_key_a(self, key_a: bytes) -> None:
        if len(key_a) != 32:
            raise ValueError("key_a must be 32 bytes")
        with self._cond:
            if self._key_a == key_a:
                return
            self._key_a = bytes(key_a)
            self._key_epoch += 1
            self._ring = [None] * self.ring_slots
            self._write_pos = 0
            self._read_pos = 0
            self._count = 0
            self.key_rotations += 1
            self._cond.notify_all()

    def produce_one_sync(self) -> PadCommitRecord:
        """Synchronously produce one fresh pad record into the ring (useful for tests/prewarm)."""
        with self._cond:
            if self._key_a is None:
                raise RuntimeError("set_key_a must be called before producing pad records")
            key_a = self._key_a
            epoch = self._key_epoch
            self._nonce += 1
            nonce = self._nonce
        vals, scales = build_pad_plane_bytes(self.rows, self.k, nonce)
        vr = _commit_padded_plane(vals, key_a)
        sr = _commit_padded_plane(scales, key_a)
        comb = _blake3_keyed(vr + sr, key_a)
        now = time.monotonic()
        with self._cond:
            if self._key_epoch == epoch:
                slot = self._write_pos
                rec = PadCommitRecord(
                    slot=slot,
                    key_a=key_a,
                    nonce=nonce,
                    rows=self.rows,
                    k=self.k,
                    values_root=vr,
                    scales_root=sr,
                    combined_digest=comb,
                    created_at=now,
                )
                self._ring[slot] = rec
                self._write_pos = (self._write_pos + 1) % self.ring_slots
                if self._count < self.ring_slots:
                    self._count += 1
                else:
                    self._read_pos = (self._read_pos + 1) % self.ring_slots
                self.produced += 1
                self._cond.notify_all()
                return rec
        return PadCommitRecord(
            slot=-1,
            key_a=key_a,
            nonce=nonce,
            rows=self.rows,
            k=self.k,
            values_root=vr,
            scales_root=sr,
            combined_digest=comb,
            created_at=now,
        )

    def start(self) -> None:
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = False
            self._thread = threading.Thread(target=self._loop, name="pearl-pad-hasher", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop and (self._key_a is None or self._count >= self.ring_slots):
                    self._cond.wait(timeout=0.1)
                if self._stop:
                    return
                key_a = self._key_a
                epoch = self._key_epoch
                self._nonce += 1
                nonce = self._nonce
            assert key_a is not None
            vals, scales = build_pad_plane_bytes(self.rows, self.k, nonce)
            vr = _commit_padded_plane(vals, key_a)
            sr = _commit_padded_plane(scales, key_a)
            comb = _blake3_keyed(vr + sr, key_a)
            now = time.monotonic()
            with self._cond:
                if self._stop:
                    return
                if self._key_epoch == epoch and self._count < self.ring_slots:
                    slot = self._write_pos
                    rec = PadCommitRecord(
                        slot=slot,
                        key_a=key_a,
                        nonce=nonce,
                        rows=self.rows,
                        k=self.k,
                        values_root=vr,
                        scales_root=sr,
                        combined_digest=comb,
                        created_at=now,
                    )
                    self._ring[slot] = rec
                    self._write_pos = (self._write_pos + 1) % self.ring_slots
                    self._count += 1
                    self.produced += 1
                    self._cond.notify_all()

    def pop_ready(self, expected_key_a: bytes | None = None) -> PadCommitRecord | None:
        """Non-blocking pop of one pre-committed pad record for the active key_a."""
        with self._cond:
            while self._count > 0:
                rec = self._ring[self._read_pos]
                self._ring[self._read_pos] = None
                self._read_pos = (self._read_pos + 1) % self.ring_slots
                self._count -= 1
                self._cond.notify_all()
                if rec is not None and (expected_key_a is None or rec.key_a == expected_key_a):
                    self.consumed += 1
                    return rec
            return None

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=2.0)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "rows": self.rows,
                "k": self.k,
                "ring_slots": self.ring_slots,
                "buffered": self._count,
                "produced": self.produced,
                "consumed": self.consumed,
                "key_rotations": self.key_rotations,
            }


@dataclass(frozen=True)
class DenseDecodePadPlan:
    real_rows: int
    pad_rows: int
    total_rows: int
    tiles: int


def plan_dense_decode_pad(
    real_rows: int,
    *,
    target_m: int = 64,
    max_real_rows: int = 64,
) -> DenseDecodePadPlan | None:
    """Plan dense decode padding for T=64 or T=128 without perturbing real rows."""
    if target_m not in (64, 128, 256):
        raise ValueError("target_m must be 64, 128, or 256")
    if real_rows < 1 or real_rows > min(max_real_rows, target_m):
        return None
    pad_rows = target_m - real_rows
    return DenseDecodePadPlan(
        real_rows=int(real_rows),
        pad_rows=int(pad_rows),
        total_rows=int(target_m),
        tiles=int(target_m // TILE_ROWS),
    )


@dataclass(frozen=True)
class MoeDecodePadPlan:
    enabled: bool
    reason: str
    active_experts: int
    total_experts: int
    padded_counts: tuple[int, ...]
    added_pad_rows: int
    total_routed_rows: int


def plan_active_moe_decode_pad(
    expert_counts: Sequence[int],
    *,
    target_per_active: int = 64,
    max_active_experts: int = 48,
) -> MoeDecodePadPlan:
    """Active-expert-only single-GPU MoE w13 decode pad planner.

    INVARIANT: Any inactive expert (count == 0) MUST stay at 0 rows so we NEVER
    trigger extra weight DRAM reads on Qwen4 (E=256, top_k=8).
    """
    if target_per_active < TILE_ROWS or target_per_active % TILE_ROWS != 0 or target_per_active > 128:
        raise ValueError("target_per_active must be a multiple of 4 in [4, 128]")
    if max_active_experts < 1:
        raise ValueError("max_active_experts must be >= 1")
    counts = [int(c) for c in expert_counts]
    if any(c < 0 for c in counts):
        raise ValueError("expert_counts must be nonnegative")
    total_e = len(counts)
    active = sum(1 for c in counts if c > 0)
    if active == 0:
        return MoeDecodePadPlan(False, "no_active_experts", 0, total_e, tuple(counts), 0, 0)
    if active > max_active_experts:
        return MoeDecodePadPlan(
            False, "too_many_active_experts", active, total_e, tuple(counts), 0, sum(counts)
        )
    padded: list[int] = []
    added = 0
    for c in counts:
        if c == 0:
            padded.append(0)
        else:
            # Round up active expert rows to at least target_per_active (aligned to 4-row tile)
            aligned = ((max(c, target_per_active) + TILE_ROWS - 1) // TILE_ROWS) * TILE_ROWS
            padded.append(aligned)
            added += aligned - c
    return MoeDecodePadPlan(
        enabled=True,
        reason="active_only_padded",
        active_experts=active,
        total_experts=total_e,
        padded_counts=tuple(padded),
        added_pad_rows=added,
        total_routed_rows=sum(padded),
    )
