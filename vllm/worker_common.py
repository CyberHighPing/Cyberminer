"""Shared layout, multi-window slicing, CPU decode-reject, and sampling guards for vLLM workers."""

from dataclasses import dataclass

import numpy as np
import torch

from worker_mixed import MixedLayout
from worker_rows import Layout, PromptRows, _int

TILE = 4
LEGAL_M = (1024, 2048, 4096)


@dataclass
class WindowSlice(Layout):
    """One contiguous prompt-only legal Pearl matrix window (1024, 2048, or 4096) inside a larger batch."""

    window: int = 1024
    start: int = 0
    source_sizes: tuple = ()
    source_reason: str = ""
    logical_positions: tuple = ()

    @property
    def outer_rows(self):
        return sum(self.source_sizes)

    def extra_workspace(self, n, k):
        outside = self.outer_rows - self.window
        witness = 8 * n * 2 * 3
        if not outside:
            return witness
        return 2 * self.outer_rows * n + outside * (4 * n + 4 * k + 16) + witness + 64 * 2**20


@dataclass
class MultiWindowLayout:
    """One or more non-overlapping contiguous legal Pearl windows inside a larger batch."""

    windows: tuple  # tuple[WindowSlice, ...] sorted by start
    outer_rows: int
    source_sizes: tuple
    source_reason: str

    def extra_workspace(self, n, k):
        covered = sum(w.window for w in self.windows)
        outside = self.outer_rows - covered
        return 2 * self.outer_rows * n + outside * (4 * n + 4 * k + 16) + 64 * 2**20


class LegalMixedLayout(MixedLayout):
    """MixedLayout valid for any LEGAL_M (1024, 2048, 4096) without relying on mutable worker_mixed.ROWS."""

    def tiles(self, tile_rows):
        if tile_rows != TILE:
            raise ValueError("Unsupported V4 row geometry")
        return self._credit if len(self.slots) in LEGAL_M else 0

    def policy(self, device):
        if len(self.slots) not in LEGAL_M or len(self._policy) != len(self.slots):
            raise ValueError("A short mixed layout cannot launch/repair as a full matrix")
        if device not in self._device_policy:
            self._device_policy[device] = torch.tensor(
                list(self._policy), device=device, dtype=torch.uint8
            )
        return self._device_policy[device]


def decode_only_policy_bytes(layout: MixedLayout) -> bytes:
    """Only force native repair on actual decode rows (not finite already-seen prompt rows)."""
    n = len(layout.slots)
    pol = bytearray(n)
    for idx in layout.decode_rows:
        pol[idx] = 8
    return bytes(pol)


def close_small_step_cpu(rows: PromptRows, sched, batch, requests) -> Layout | None:
    """Pure-CPU handling for steps with <1024 scheduled tokens (zero GPU sync even if CUDA graph pads)."""
    try:
        counts = sched.num_scheduled_tokens
        if not isinstance(counts, dict) or not counts:
            return None
        order = list(batch.req_ids[: _int(batch.num_reqs)])
        sizes = tuple(_int(counts[k]) for k in order)
        starts_cpu = batch.num_computed_tokens_cpu
        if str(getattr(starts_cpu, "device", "cpu")) != "cpu":
            return None
        starts = [_int(v) for v in starts_cpu[: len(order)]]
        if sizes and max(sizes) == 1:
            all_decode = True
            checked = []
            for key, start in zip(order, starts, strict=True):
                req = requests.get(key)
                if req is None or getattr(req, "req_id", None) != key or key in rows.opaque:
                    all_decode = False
                    break
                prompt = getattr(req, "prompt_token_ids", None)
                if type(prompt) is not list or not prompt or start < len(prompt):
                    all_decode = False
                    break
                snap = rows.decode_closed.get(key)
                same = snap is not None and prompt == snap[0]
                src = rows.prefill_sources.get(key)
                prev = rows.state.get(key)
                trusted = (
                    src[1]
                    if not same
                    and src is not None
                    and src[0] is prompt
                    and prev is not None
                    and 0 <= prev[0] <= len(prompt)
                    and prev[2] is prompt
                    and prompt == src[1]
                    else None
                )
                checked.append((key, prompt, same, trusted))
            if all_decode:
                for key, prompt, same, trusted in checked:
                    rows._remember_decode_prefix(key, prompt, same, trusted)
                rows.decode_stats["cpu_rejected_steps"] += 1
                rows.decode_stats["single_token_request_rows"] += len(order)
                return rows._decline("decode_or_mixed_step", sizes)
    except Exception:
        pass
    return None


def plan_multi_windows(layout, max_observe_rows: int) -> MultiWindowLayout | None:
    """Greedily carve non-overlapping contiguous prompt-only windows (4096, 2048, 1024) from a batch."""
    if not isinstance(layout, Layout) or layout.reason not in ("pure_prefill", "verified_mixed"):
        return None
    sizes = tuple(layout.sizes)
    if not sizes or any(type(n) is not int or n <= 0 for n in sizes):
        return None
    m = sum(sizes)
    if m < 1024 or m > max_observe_rows or len(layout.slots) != m or len(layout.fingerprints) != m:
        return None

    mixed = layout.reason == "verified_mixed"
    decode = tuple(getattr(layout, "decode_rows", ())) if mixed else ()
    locations = tuple(getattr(layout, "logical_positions", ())) if mixed else ()
    owners = getattr(layout, "physical_slots", None) if mixed else None

    runs = []
    cur = 0
    for b in (*decode, m):
        if b - cur >= 1024:
            runs.append((cur, b))
        cur = b + 1
    if not runs:
        return None

    phys_owner = []
    for owner, cnt in enumerate(sizes):
        phys_owner.extend([owner] * cnt)

    def make_slice(start, window):
        stop = start + window
        slots = []
        digests = []
        window_sizes = [0] * len(sizes)
        for pos in range(start, stop):
            owner = phys_owner[pos]
            window_sizes[owner] += 1
            slot = layout.slots[pos]
            digest = layout.fingerprints[pos]
            if type(slot) is not int or slot not in (-1, owner):
                return None
            if owners is not None and owners[pos] != owner:
                return None
            if slot >= 0 and (not isinstance(digest, bytes) or len(digest) != 16):
                return None
            slots.append(slot)
            digests.append(digest)
        w = WindowSlice(
            tuple(slots),
            tuple(window_sizes),
            "verified_subchunk",
            tuple(digests),
            window,
            start,
            sizes,
            layout.reason,
            tuple(locations[start:stop]) if locations else (),
        )
        return w if w.tiles(TILE) else None

    chosen = []
    for lo, hi in runs:
        pos = lo
        while hi - pos >= 1024:
            rem = hi - pos
            win = 4096 if rem >= 4096 else (2048 if rem >= 2048 else 1024)
            sl = make_slice(pos, win)
            if sl is not None:
                chosen.append(sl)
            pos += win
    if not chosen:
        return None
    return MultiWindowLayout(tuple(chosen), m, sizes, layout.reason)


def apply_native_fast(orig_apply, layer, x, bias=None, shape_nk=None):
    """GB10-optimal native FP8 CUTLASS fallback: split K > 5120 shapes at M > 2048."""
    if bias is None and x.ndim == 2 and getattr(layer.weight, "dtype", None) != torch.bfloat16:
        m, k = x.shape
        if (k >= 16384 and m > 2048) or (k > 5120 and m >= 3584):
            n = shape_nk[0] if shape_nk is not None else int(getattr(layer, "output_size_per_partition", layer.weight.shape[0]))
            out = torch.empty((m, n), dtype=x.dtype, device=x.device)
            pos = 0
            while pos < m:
                rem = m - pos
                step = rem if rem <= 2048 else (2048 if rem >= 2560 else rem // 2)
                out[pos : pos + step].copy_(orig_apply(layer, x[pos : pos + step], bias=None))
                pos += step
            return out
    return orig_apply(layer, x, bias=bias)


def check_sample_any_m(native, flat, mined, mask, h):
    """Verify cosine similarity and relative L2 on 4 sampled admitted rows against native reference."""
    m = len(flat)
    if m not in LEGAL_M or len(mined) != m or mask < 0 or mask >> (m // h):
        raise ArithmeticError(f"Unexpected sampled physical A geometry m={m}")
    good = [i * h for i in range(m // h) if mask & (1 << i)]
    if len(good) < 4:
        return False, {"admitted": False, "sample_rows": 0}
    samples = [good[i] for i in (0, len(good) // 3, 2 * len(good) // 3, len(good) - 1)]
    ids = torch.tensor(samples, dtype=torch.long, device=flat.device)
    reference = native(flat.index_select(0, ids)).float()
    out = mined.index_select(0, ids).float()
    if reference.shape != out.shape or not torch.isfinite(reference).all().item() or not torch.isfinite(out).all().item():
        return False, {"admitted": False, "sample_rows": 4, "finite": False}
    norm = reference.norm(dim=1)
    if norm.min().item() <= 1e-7:
        return False, {"admitted": False, "sample_rows": 4, "finite": True, "nonzero": False}
    relative = ((reference - out).norm(dim=1) / norm).max().item()
    cosine = torch.nn.functional.cosine_similarity(reference, out, dim=1).min().item()
    ok = relative <= 0.35 and cosine >= 0.95
    return ok, {
        "admitted": ok,
        "sample_rows": 4,
        "sample_row_indices": samples,
        "finite": True,
        "max_relative_l2": round(relative, 5),
        "min_cosine": round(cosine, 6),
    }


def flags_to_mask_and_bad(flags_cpu: torch.Tensor, actual: int, tile_rows: int, name: str):
    """Convert per-row finiteness/floor bitflags into a tile bitmask and indices needing repair."""
    from finite_guard import InvalidServingInput

    array = flags_cpu.contiguous().numpy()
    tile_count = actual // tile_rows
    if array.tobytes().count(7) == actual:
        return None, (1 << tile_count) - 1, 0, 0
    if not np.all(array & 4):
        raise InvalidServingInput(f"{name}: nonfinite model input cannot be repaired")
    kept = array == 7
    bad = torch.from_numpy(np.flatnonzero(~kept).astype(np.int64, copy=False))
    full = kept[: tile_count * tile_rows].reshape(tile_count, tile_rows).all(axis=1)
    bits = int.from_bytes(np.packbits(full, bitorder="little").tobytes(), "little")
    below_floor = actual - int(np.count_nonzero(array & 1))
    nonfinite = actual - int(np.count_nonzero(array & 2))
    return bad, bits, below_floor, nonfinite
