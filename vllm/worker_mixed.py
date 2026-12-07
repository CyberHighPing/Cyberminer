"""Opt-in admission of genuine 2048-row mixed batches for the pinned eager vLLM v1 worker."""

from collections import Counter, deque
from copy import copy
from dataclasses import dataclass, field
import os
from types import SimpleNamespace

from worker_rows import Layout, _int, _list


ROWS = 2048
MIN_ROWS = 1024
TILE = 4


def mixed_choice(successful_activations):
    modes = os.environ.get("PEARL_VLLM_MIXED_PROMPT_TILES", "0").split(",")
    if any(v not in ("0", "1") for v in modes):
        raise ValueError("PEARL_VLLM_MIXED_PROMPT_TILES expects 0, 1, or an A/B cycle")
    return modes[successful_activations % len(modes)] == "1"


class _Invalid(ValueError):
    pass


def _require(test, reason):
    if not test:
        raise _Invalid(reason)


@dataclass
class MixedLayout(Layout):
    decode_rows: tuple = ()
    logical_positions: tuple = ()
    row_policy: bytes = b""
    _credit: int = 0
    _policy: bytes = b""
    _device_policy: dict = field(default_factory=dict, repr=False)

    def tiles(self, tile_rows):
        if tile_rows != TILE:
            raise ValueError("Unsupported V4 row geometry")
        # A short packed batch has no physical 2048-row mining layout. Its
        # candidate rows must be retiled from the true start of the selected slice.
        return self._credit if len(self.slots) == ROWS else 0

    @property
    def physical_slots(self):
        return tuple(slot for slot, n in enumerate(self.sizes) for _ in range(n))

    def policy(self, device):
        import torch

        if len(self.slots) != ROWS or len(self._policy) != ROWS:
            raise ValueError(
                "A short mixed layout cannot launch/repair as a 2048-row matrix"
            )
        if device not in self._device_policy:
            self._device_policy[device] = torch.tensor(
                list(self._policy), device=device, dtype=torch.uint8
            )
        return self._device_policy[device]

    def numeric_summary(self):
        data = {
            "physical_rows": len(self.slots),
            "decode_rows": len(self.decode_rows),
            "new_complete_prompt_rows": self._credit.bit_count() * TILE,
            "mandatory_native_rows": (
                self._policy if len(self.slots) == ROWS else self.row_policy
            ).count(8),
        }
        if len(self.slots) < ROWS:
            data.update(
                requires_verified_subchunk=True,
                fresh_rows_before_retiling=self.row_policy.count(0),
            )
        return data


def _starts(sched):
    """Cross-check the scheduler's explicit row starts with the independent packed InputBatch view."""
    data = {}
    for new in sched.scheduled_new_reqs:
        key = new.req_id
        _require(key not in data, "duplicate_schedule_id")
        data[key] = (_int(new.num_computed_tokens), None, new)
    c = sched.scheduled_cached_reqs
    for key, start, outputs in zip(
        c.req_ids, c.num_computed_tokens, c.num_output_tokens, strict=True
    ):
        _require(key not in data, "duplicate_schedule_id")
        data[key] = (_int(start), _int(outputs), None)
    return data


def _physical_plan(sched, batch, requests, physical, positions):
    """Pure CPU checks after the actual forward's IDs/positions have been copied once."""
    count = len(physical)
    _require(
        MIN_ROWS <= count <= ROWS
        and all(type(v) is int and 0 <= v < 2**32 for v in physical),
        "invalid_actual_token_ids",
    )
    if positions and isinstance(positions[0], (tuple, list)):
        _require(
            len(positions) in (1, 3)
            and all(axis == positions[0] for axis in positions),
            "position_axes_differ",
        )
        positions = positions[0]
    _require(
        len(positions) == count and all(type(v) is int for v in positions),
        "invalid_actual_position_ids",
    )
    counts = sched.num_scheduled_tokens
    _require(
        sched.total_num_scheduled_tokens == count
        and isinstance(counts, dict)
        and counts,
        "unexpected_total",
    )
    _require(
        sched.scheduled_spec_decode_tokens == {}
        and sched.scheduled_encoder_inputs == {},
        "speculative_or_encoder",
    )
    _require(batch.prev_sampled_token_ids is None, "device_only_sampled_ids")
    order = list(batch.req_ids[: _int(batch.num_reqs)])
    data = _starts(sched)
    _require(
        len(order) == len(set(order)) and set(order) == set(counts) == set(data),
        "owner_map_differs",
    )
    sizes = tuple(_int(counts[k]) for k in order)
    _require(all(n > 0 for n in sizes) and sum(sizes) == count, "padded_or_incomplete")
    segments = []
    offset = 0
    for slot, (key, n) in enumerate(zip(order, sizes, strict=True)):
        state = requests[key]
        start, scheduled_outputs, new = data[key]
        end = start + n
        prompt = state.prompt_token_ids
        out = state.output_token_ids
        _require(
            state.req_id == key and _int(batch.req_id_to_index[key]) == slot,
            "request_slot_mismatch",
        )
        _require(
            type(prompt) is list
            and prompt
            and type(out) is list
            and state.prompt_embeds is None
            and type(state.mm_features) in (list, tuple)
            and not state.mm_features
            and state.lora_request is None,
            "plain_text_required",
        )
        _require(
            start >= 0
            and start
            == _int(batch.num_computed_tokens_cpu[slot])
            == _int(state.num_computed_tokens),
            "scheduler_start_mismatch",
        )
        _require(
            len(prompt)
            == _int(batch.num_prompt_tokens[slot])
            == _int(state.num_prompt_tokens),
            "prompt_length_mismatch",
        )
        valid_count = _int(batch.num_tokens_no_spec[slot])
        _require(
            end <= valid_count == _int(state.num_tokens) == len(prompt) + len(out),
            "missing_known_tokens",
        )
        if new is not None:
            _require(
                new.prompt_token_ids == prompt
                and getattr(new, "prompt_embeds", None) is None,
                "new_request_changed",
            )
        else:
            _require(scheduled_outputs == len(out), "scheduler_output_count_mismatch")
        _require(
            positions[offset : offset + n] == list(range(start, end)),
            "actual_position_mismatch",
        )
        ids = physical[offset : offset + n]
        table = [_int(v) for v in _list(batch.token_ids_cpu[slot, start:end])]
        id_flags = _list(batch.is_token_ids[slot, start:end])
        _require(
            table == ids and len(id_flags) == n and all(v is True for v in id_flags),
            "input_batch_id_mismatch",
        )
        p = max(0, min(end, len(prompt)) - start)
        _require(ids[:p] == prompt[start : start + p], "actual_prompt_id_mismatch")
        # Pinned gpu_input_batch.py:79-89 returns -1 beyond committed output.
        # gpu_model_runner.py:3909-3923 publishes the sampled ID to both the table
        # and CachedRequestState. No async, speculative, historic or unknown token qualifies.
        if n > p:
            _require(
                n - p == 1 and end == valid_count and end - 1 >= len(prompt),
                "not_current_single_decode",
            )
            decoded = _int(state.get_token_id(end - 1))
            _require(
                decoded == _int(out[end - 1 - len(prompt)]) == ids[-1] and decoded >= 0,
                "actual_decode_id_mismatch",
            )
        segments.append((key, slot, offset, n, start, p))
        offset += n
    _require(
        any(s[-1] > 0 for s in segments) and any(s[-1] < s[3] for s in segments),
        "not_mixed",
    )
    return segments, sizes, positions


def _tracker_view(rows):
    # Reuse the original admission implementation and the SAME sets/hash states.
    # Its per-subrange diagnostic counters must not masquerade as physical steps.
    view = copy(rows)
    view.reasons = Counter()
    view.decode_stats = Counter()
    view.fast_decode_reject = False
    return view


def _subrange(tracker, requests, key, start, ids, positions):
    count = len(ids)
    sched = SimpleNamespace(
        num_scheduled_tokens={key: count},
        total_num_scheduled_tokens=count,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
    )
    batch = SimpleNamespace(req_ids=[key], num_reqs=1, num_computed_tokens_cpu=[start])
    return tracker.observe(sched, batch, requests, ids, positions)


class _RecentAdds:
    """Observe the exact salted digests already produced by PromptRows, including replayed prefixes."""

    def __init__(self, seen, count):
        self.seen = seen
        self.tail = deque(maxlen=count)

    def __contains__(self, value):
        return value in self.seen

    def add(self, value):
        self.seen.add(value)
        self.tail.append(value)


def _claim_verified(rows, requests, segments, sizes, physical, positions):
    tracker = _tracker_view(rows)
    count = len(physical)
    slots = [-1] * count
    fingerprints = [None] * count
    decode = []
    for key, slot, offset, n, start, p in segments:
        if p:
            trace = _RecentAdds(rows.seen, p) if count < ROWS else None
            if trace is not None:
                tracker.seen = trace
            try:
                sub = _subrange(
                    tracker,
                    requests,
                    key,
                    start,
                    physical[offset : offset + p],
                    positions[offset : offset + p],
                )
            finally:
                tracker.seen = rows.seen
            if sub.reason == "pure_prefill":
                if (
                    len(sub.slots) != p
                    or len(sub.fingerprints) != p
                    or any(s not in (-1, 0) for s in sub.slots)
                ):
                    raise ArithmeticError("Unexpected legacy prompt-row admission")
                slots[offset : offset + p] = [slot if s == 0 else -1 for s in sub.slots]
                fingerprints[offset : offset + p] = sub.fingerprints
            elif sub.reason != "all_previously_seen":
                return rows._decline("mixed_legacy_prompt_declined", sizes)
            if trace is not None:
                digests = tuple(trace.tail)
                if (
                    len(digests) != p
                    or sub.fingerprints
                    and digests != tuple(sub.fingerprints)
                ):
                    raise ArithmeticError(
                        "Prompt fingerprints diverged from the actual legacy admission"
                    )
                fingerprints[offset : offset + p] = digests
        if n > p:
            part = _subrange(
                tracker,
                requests,
                key,
                start + p,
                physical[offset + p : offset + n],
                positions[offset + p : offset + n],
            )
            if part.reason != "decode_or_mixed_step":
                return rows._decline("mixed_legacy_decode_declined", sizes)
            decode.append(offset + p)
            # A verified generated token closes this ID for future prompt credit.
            # The original per-request state already contains the full prompt hash.
            if key not in rows.decode_closed:
                stop, digest, source = rows.state[key]
                if source is not requests[key].prompt_token_ids or stop != len(source):
                    raise ArithmeticError(
                        "A verified decode lacks the completed prompt prefix"
                    )
                rows.decode_closed[key] = (source.copy(), digest.copy())
    # Physical offsets stay in exactly the same order as the original commitment.
    layout = MixedLayout(
        tuple(slots),
        sizes,
        "verified_mixed",
        tuple(fingerprints),
        tuple(decode),
        tuple(positions),
        bytes(0 if slot >= 0 else 8 for slot in slots),
    )
    if count < ROWS:
        # Keep owner/fingerprint evidence even when zero rows are fresh. The
        # short-window caller must build its own 4-row groups and actual complement.
        return layout
    mask = Layout.tiles(layout, TILE)
    if not mask:
        return rows._decline("mixed_no_fresh_prompt_tile", sizes)
    layout._credit = mask
    policy = bytearray([8]) * ROWS
    for t in range(ROWS // TILE):
        if mask & (1 << t):
            policy[t * TILE : (t + 1) * TILE] = b"\x00" * TILE
    if not all(policy[i] for i in decode):
        raise ArithmeticError("A decoder entered an eligible prompt tile")
    layout._policy = bytes(policy)
    return layout


def observe_mixed_or_base(
    rows, sched, batch, requests, actual_ids, actual_positions, *, has_embeds=False
):
    """Called only when the opt-in is set; other schedules retain the legacy route."""

    def base():
        return rows.observe(
            sched, batch, requests, actual_ids, actual_positions, has_embeds=has_embeds
        )

    try:
        count = _int(sched.total_num_scheduled_tokens)
    except (TypeError, ValueError, AttributeError, OverflowError):
        return base()
    if has_embeds or not MIN_ROWS <= count <= ROWS:
        return base()
    try:
        sizes = sched.num_scheduled_tokens
        order = batch.req_ids[: _int(batch.num_reqs)]
        pieces = [
            (
                _int(batch.num_computed_tokens_cpu[i]),
                _int(sizes[k]),
                len(requests[k].prompt_token_ids),
            )
            for i, k in enumerate(order)
        ]
        maybe_mixed = any(start < length for start, n, length in pieces) and any(
            start + n > length for start, n, length in pieces
        )
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError):
        return base()
    if not maybe_mixed:
        return base()
    try:
        import torch

        _require(
            isinstance(actual_ids, torch.Tensor)
            and isinstance(actual_positions, torch.Tensor)
            and actual_ids.device == torch.device("cuda", 0)
            and actual_positions.device == actual_ids.device
            and actual_ids.dtype in (torch.int32, torch.int64)
            and actual_positions.dtype in (torch.int32, torch.int64)
            and tuple(actual_ids.shape) == (count,)
            and tuple(actual_positions.shape) in ((count,), (1, count), (3, count)),
            "expected_real_cuda_vectors",
        )
        physical = actual_ids.detach().cpu().tolist()
        positions = actual_positions.detach().cpu().tolist()
        segments, spans, positions = _physical_plan(
            sched, batch, requests, physical, positions
        )
    except (
        _Invalid,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        OverflowError,
    ) as exc:
        # Legacy bookkeeping still observes native-only work, but cannot authorize
        # ANY mixed launch. Unknown owners remain ineligible up to finished().
        _tracker_view(rows).observe(
            sched, batch, requests, actual_ids, actual_positions, has_embeds=has_embeds
        )
        rows.opaque.update(sizes)
        reason = str(exc) if isinstance(exc, _Invalid) else "metadata_unavailable"
        return rows._decline("mixed_" + reason, tuple(n for _, n, _ in pieces))
    return _claim_verified(rows, requests, segments, spans, physical, positions)


class _MixedGuardView:
    def __init__(self, guard, layout):
        self.guard = guard
        self.layout = layout
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.guard, name)

    def _flags(self, role, *args, **kwargs):
        if role != "A" or self.calls:
            raise ArithmeticError("Unexpected mixed row-guard contract")
        self.calls += 1
        raw = self.guard._flags(role, *args, **kwargs)
        if tuple(raw.shape) != (ROWS,):
            raise ArithmeticError(
                "Expected one official numeric decision per physical row"
            )
        # The pinned guard accepts exactly flags==7. Bits 0/1/2 are respectively
        # numeric floor, finite output, finite input. An independent bit forces
        # the stock subset into the existing native index_select/index_copy path
        # without falsely flagging a numeric failure, or recomputing a row twice.
        return raw.bitwise_or(self.layout.policy(raw.device))


def choose_serving_rows(guard, layout, name, x, flat, mined, native, tap, tile_rows):
    """Replacement for guard.choose at the SAME point, before winner extraction/opening."""
    if not isinstance(layout, MixedLayout):
        return guard.choose(name, x, flat, mined, native, tap, tile_rows)
    import torch

    if (
        tile_rows != TILE
        or len(layout.slots) != ROWS
        or tuple(x.shape) != (ROWS, 5120)
        or tuple(flat.shape) != (ROWS, 5120)
        or tuple(mined.shape) != (ROWS, 34816)
        or any(
            t.device != torch.device("cuda", 0) or t.dtype != torch.bfloat16
            for t in (x, flat, mined)
        )
    ):
        raise ArithmeticError(
            "Mixed native repair requires actual complete GB10 BF16 gate/up tensors"
        )
    return _choose_verified_mask(
        guard, layout, name, x, flat, mined, native, tap, tile_rows
    )


def _choose_verified_mask(guard, layout, name, x, flat, mined, native, tap, tile_rows):
    proxy = _MixedGuardView(guard, layout)
    output, mask, repaired = type(guard).choose(
        proxy, name, x, flat, mined, native, tap, tile_rows
    )
    if (
        proxy.calls != 1
        or mask & ~layout.tiles(TILE)
        or repaired < layout._policy.count(8)
        or output.untyped_storage().data_ptr() == mined.untyped_storage().data_ptr()
    ):
        raise ArithmeticError("Ineligible rows remained in mixed serving output")
    return output, mask, repaired
