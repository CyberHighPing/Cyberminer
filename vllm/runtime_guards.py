"""Runtime safety guards for Cyberminer vllm/ (SM120/SM121 Blackwell).

Provides:
  - Memory-bounded Ninja/FlashInfer MAX_JOBS capping to avoid compile OOM.
  - DeviceCircuitBreaker with 30s cooldown & single-probe half-open recovery.
  - SM120/SM121 activation_peel unlock helper for B'-direct serving.
  - Capability detection for GIL-free MerkleTree(memoryview).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time
from typing import Any


def read_mem_available_gib() -> float:
    """Return Linux MemAvailable in GiB, or 0.0 when /proc/meminfo is absent."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0.0
    try:
        for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                return (int(line.split()[1]) * 1024) / float(1 << 30)
    except (OSError, ValueError):
        return 0.0
    return 0.0


def limit_parallel_compiles(
    *,
    mem_per_job_gib: float = 2.5,
    max_cap: int = 8,
    mem_available_gib: float | None = None,
    cpu_count: int | None = None,
) -> int:
    """Cap MAX_JOBS / FLASHINFER_MAX_JOBS by available memory before JIT imports.

    Respects an explicit positive integer MAX_JOBS already set in the environment.
    """
    if not math.isfinite(mem_per_job_gib) or mem_per_job_gib <= 0:
        raise ValueError("mem_per_job_gib must be finite and positive")
    if max_cap < 1:
        raise ValueError("max_cap must be >= 1")

    existing = os.environ.get("MAX_JOBS", "").strip()
    if existing.isascii() and existing.isdigit() and int(existing) >= 1:
        jobs = int(existing)
        os.environ.setdefault("FLASHINFER_MAX_JOBS", str(jobs))
        return jobs

    cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    avail = read_mem_available_gib() if mem_available_gib is None else float(mem_available_gib)
    if math.isfinite(avail) and avail > 0:
        by_mem = max(1, int(avail // mem_per_job_gib))
        jobs = max(1, min(cpus, max_cap, by_mem))
    else:
        jobs = max(1, min(cpus, max_cap))
    os.environ["MAX_JOBS"] = str(jobs)
    os.environ.setdefault("FLASHINFER_MAX_JOBS", str(jobs))
    return jobs


def is_oom_error(exc: BaseException) -> bool:
    """Return True for host MemoryError, CUDA OutOfMemoryError, or OOM RuntimeError."""
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "out of memory" in msg or "cuda error: out of memory" in msg or "memory allocation" in msg:
            return True
    return False


class DeviceCircuitBreaker:
    """Thread-safe cooldown breaker so transient GPU OOMs never disrupt serving.

    States:
      - closed:    all mining launches allowed.
      - open:      launches bypassed until cooldown_s expires.
      - half_open: after cooldown_s, exactly one probe launch is admitted;
                   record_success() closes the breaker, record_failure() re-opens it.
    """

    def __init__(self, cooldown_s: float = 30.0, *, clock=time.monotonic):
        if not math.isfinite(cooldown_s) or cooldown_s <= 0:
            raise ValueError("cooldown_s must be finite and positive")
        self.cooldown_s = float(cooldown_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "closed"
        self._open_until = 0.0
        self._probe_in_flight = False
        self._probe_seq = 0
        self._active_probe_token: int | None = None
        self.trip_count = 0
        self.bypass_count = 0
        self.recovery_count = 0
        self.last_error_type = ""

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == "open" and self._clock() >= self._open_until:
                return "half_open"
            return self._state

    def allow_launch_token(self) -> tuple[bool, int]:
        """Return (allowed, token). Half-open probes carry a unique positive token."""
        with self._lock:
            if self._state == "closed":
                return True, 0
            now = self._clock()
            if self._state == "open":
                if now < self._open_until:
                    self.bypass_count += 1
                    return False, 0
                self._state = "half_open"
                self._probe_in_flight = True
                self._probe_seq += 1
                self._active_probe_token = self._probe_seq
                return True, self._probe_seq
            # half_open: allow only the single active probe
            if self._probe_in_flight:
                self.bypass_count += 1
                return False, 0
            self._probe_in_flight = True
            self._probe_seq += 1
            self._active_probe_token = self._probe_seq
            return True, self._probe_seq

    def allow_launch(self) -> bool:
        return self.allow_launch_token()[0]

    def record_success(self, token: int | None = None) -> None:
        with self._lock:
            if self._state == "closed":
                return
            if token is not None:
                if (
                    self._state != "half_open"
                    or not self._probe_in_flight
                    or token != self._active_probe_token
                ):
                    return
            self._state = "closed"
            self._open_until = 0.0
            self._probe_in_flight = False
            self._active_probe_token = None
            self.recovery_count += 1

    def release_probe(self, token: int | None = None) -> None:
        """Release an unused half-open probe slot after a non-OOM early decline."""
        with self._lock:
            if self._state != "half_open" or not self._probe_in_flight:
                return
            if token is not None and token != self._active_probe_token:
                return
            self._probe_in_flight = False
            self._active_probe_token = None

    def record_failure(self, exc: BaseException | None = None) -> None:
        with self._lock:
            self._state = "open"
            self._open_until = self._clock() + self.cooldown_s
            self._probe_in_flight = False
            self._active_probe_token = None
            self.trip_count += 1
            if exc is not None:
                self.last_error_type = type(exc).__name__

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            eff_state = "half_open" if (self._state == "open" and now >= self._open_until) else self._state
            remaining = max(0.0, self._open_until - now) if eff_state == "open" else 0.0
            return {
                "state": eff_state,
                "cooldown_s": self.cooldown_s,
                "cooldown_remaining_s": round(remaining, 2),
                "trip_count": self.trip_count,
                "bypass_count": self.bypass_count,
                "recovery_count": self.recovery_count,
                "last_error_type": self.last_error_type,
            }


def unlock_activation_peel_sm120() -> bool:
    """Enable Arch.SM120/SM121 in pearl_gemm.activation_peel._host when installed.

    Upstream activation_peel is a pure Triton kernel whose host allowlist only
    listed SM90/SM100. Adding SM120/SM121 unlocks B'-direct serving without
    duplicating weights on consumer Blackwell and GB10.
    """
    try:
        from pearl_gemm import _arch as arch_mod
        from pearl_gemm.activation_peel import _host as peel_host
    except Exception:
        return False

    arch_cls = getattr(arch_mod, "Arch", None)
    if arch_cls is None:
        return False
    extra = [getattr(arch_cls, name) for name in ("SM120", "SM121") if hasattr(arch_cls, name)]
    if not extra:
        return False

    updated = False
    for attr in ("SUPPORTED_ARCHES", "_SUPPORTED_ARCHES"):
        cur = getattr(peel_host, attr, None)
        if cur is None:
            continue
        if isinstance(cur, frozenset):
            setattr(peel_host, attr, cur | frozenset(extra))
            updated = True
        elif isinstance(cur, set):
            cur.update(extra)
            updated = True
        elif isinstance(cur, tuple):
            merged = tuple(dict.fromkeys((*cur, *extra)))
            setattr(peel_host, attr, merged)
            updated = True
        elif isinstance(cur, list):
            for item in extra:
                if item not in cur:
                    cur.append(item)
            updated = True
    return updated


def check_gil_free_merkle_support(pm: Any) -> bool:
    """Detect whether pearl_mining.MerkleTree accepts zero-copy memoryview buffers."""
    mt = getattr(pm, "MerkleTree", None)
    if mt is None:
        return False
    probe = memoryview(bytearray(1024))
    key = bytes(32)
    try:
        mt(data=probe, key=key, chunk_len=1024)
        return True
    except TypeError:
        return False
    except Exception:
        return False


def build_merkle_tree(pm: Any, data: bytes | bytearray | memoryview, key: bytes, chunk_len: int = 1024):
    """Build a MerkleTree using zero-copy memoryview when supported, with bytes fallback."""
    view = memoryview(data).cast("B")
    try:
        return pm.MerkleTree(data=view, key=key, chunk_len=chunk_len)
    except TypeError:
        return pm.MerkleTree(data=bytes(view), key=key, chunk_len=chunk_len)
