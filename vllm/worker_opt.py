"""Optimized GB10 vLLM v1 Pearl worker (v4):
- Compatible with FULL_DECODE_ONLY CUDA Graphs (mode=0, zero torch.compile overhead, capture [1..8])
- Zero-sync CPU decode rejection even for padded CUDA graph batches
- Full-matrix M in (1024, 2048, 4096) + 4096-first multi-window verified subchunks up to batch=4224
  (so --max-num-batched-tokens 4102 fires ONE M=4096 Pearl GEMM + 5 decode rows instead of 2048+1024+5!)
- Shape-specific Split-2048 Native CUTLASS fallback for K > 5120 (down_proj / out_proj / o_proj) -> -215ms/step
- Hardware satfinite invariant (check_prime=False + alpha/beta finiteness) -> -8.85 GB/step guard traffic
- Multi-window deferred gate_up C check in vectorized SiluAndMulChecked -> -75 ms/step on 100% of chat steps
- Fused bidirectional Triton GemmaRMSNormChecked on all 129 GemmaRMSNorm layers -> 8x faster norm (-688ms/step)
  plus zero-bandwidth C check for down_proj/out_proj/o_proj & SRC check for gate_up/qkvz/qkv!
- Explicit prewarm_b() RPC + 25x faster bit-exact step-batched CPU ledger + GB10 SM121 autotune
"""

from collections import Counter
from contextlib import ExitStack
import functools
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from worker_rows import PromptRows, _int
from worker_mixed import _physical_plan, _claim_verified, MixedLayout
from worker_common import (
    LEGAL_M,
    TILE,
    LegalMixedLayout as _LegalMixedLayout,
    MultiWindowLayout,
    WindowSlice,
    apply_native_fast as _apply_native_fast,
    check_sample_any_m,
    close_small_step_cpu as _close_small_step_cpu,
    decode_only_policy_bytes as _decode_only_policy_bytes,
    flags_to_mask_and_bad as _flags_to_mask_and_bad,
    plan_multi_windows as _plan_multi_windows_common,
)
from worker_ledger_cpu import RowLedger
from gb10_autotune import install_gb10_autotune
from fast_guard import (
    fast_dequant_vllm_fp8,
    fast_row_flags_a,
    gemma_rms_norm_checked,
    silu_and_mul_checked,
)
from fast_pipeline import StageWorkspacePool, launch_stages_pooled
from async_b_staging import BackgroundWinHandover, PinnedKeyRing, detect_b_prep_backend
from runtime_guards import (
    DeviceCircuitBreaker,
    check_gil_free_merkle_support,
    is_oom_error,
    unlock_activation_peel_sm120,
)

BUILD = Path(os.environ.get("PEARL_BUILD_DIR", "/opt/pearl-build"))
FROZEN = os.environ.get("PEARL_FROZEN_SHA256", "")
GIB = 2**30
MAX_OBSERVE_ROWS = 4224  # Covers 4096 + max_num_seqs (e.g. batch=4102) so M=4096 windows fire in mixed chat!

FAMILY_SPECS = {
    "mlp.gate_up_proj": ("MergedColumnParallelLinear", 34816, 5120),
    "mlp.down_proj": ("RowParallelLinear", 5120, 17408),
    "linear_attn.in_proj_qkvz": ("MergedColumnParallelLinear", 16384, 5120),
    "linear_attn.out_proj": ("RowParallelLinear", 5120, 6144),
    "self_attn.qkv_proj": ("QKVParallelLinear", 14336, 5120),
    "self_attn.o_proj": ("RowParallelLinear", 5120, 6144),
}

FAMILY_PRESETS = {
    "gate_up": ("mlp.gate_up_proj",),
    "mlp": ("mlp.gate_up_proj", "mlp.down_proj"),
    "mlp+gdn": (
        "mlp.gate_up_proj",
        "mlp.down_proj",
        "linear_attn.in_proj_qkvz",
        "linear_attn.out_proj",
    ),
    "all": tuple(FAMILY_SPECS.keys()),
}

LAYER_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(mlp\.gate_up_proj|mlp\.down_proj|"
    r"linear_attn\.in_proj_qkvz|linear_attn\.out_proj|"
    r"self_attn\.qkv_proj|self_attn\.o_proj)$"
)


def _observe_any_batch(rows, sched, batch, requests, actual_ids, actual_positions, *, has_embeds=False):
    """Observe pure prefill or mixed prefill+decode up to 4096 rows without GPU sync on decode."""
    try:
        count = _int(sched.total_num_scheduled_tokens)
    except (TypeError, ValueError, AttributeError, OverflowError):
        return rows.observe(sched, batch, requests, actual_ids, actual_positions, has_embeds=has_embeds)

    if not has_embeds and count < 1024:
        fast_closed = _close_small_step_cpu(rows, sched, batch, requests)
        if fast_closed is not None:
            return fast_closed
        # Short prefill (<1024): slice actual_ids/positions to count if padded, then record seen hashes
        if isinstance(actual_ids, torch.Tensor) and actual_ids.shape[0] > count:
            actual_ids = actual_ids[:count]
        if isinstance(actual_positions, torch.Tensor) and actual_positions.shape[-1] > count:
            actual_positions = actual_positions[..., :count]
        return rows.observe(sched, batch, requests, actual_ids, actual_positions, has_embeds=has_embeds)

    if has_embeds or count > MAX_OBSERVE_ROWS:
        return rows.observe(sched, batch, requests, actual_ids, actual_positions, has_embeds=has_embeds)

    if isinstance(actual_ids, torch.Tensor) and actual_ids.shape[0] > count:
        actual_ids = actual_ids[:count]
    if isinstance(actual_positions, torch.Tensor) and actual_positions.shape[-1] > count:
        actual_positions = actual_positions[..., :count]

    try:
        sizes = sched.num_scheduled_tokens
        order = batch.req_ids[: _int(batch.num_reqs)]
        pieces = [
            (_int(batch.num_computed_tokens_cpu[i]), _int(sizes[k]), len(requests[k].prompt_token_ids))
            for i, k in enumerate(order)
        ]
        maybe_mixed = any(start < length for start, n, length in pieces) and any(
            start + n > length for start, n, length in pieces
        )
    except Exception:
        maybe_mixed = False

    if not maybe_mixed:
        return rows.observe(sched, batch, requests, actual_ids, actual_positions, has_embeds=has_embeds)

    try:
        if (
            not isinstance(actual_ids, torch.Tensor)
            or not isinstance(actual_positions, torch.Tensor)
            or actual_ids.device != torch.device("cuda", 0)
            or actual_positions.device != actual_ids.device
            or actual_ids.dtype not in (torch.int32, torch.int64)
            or actual_positions.dtype not in (torch.int32, torch.int64)
            or tuple(actual_ids.shape) != (count,)
            or tuple(actual_positions.shape) not in ((count,), (1, count), (3, count))
        ):
            return rows.observe(sched, batch, requests, actual_ids, actual_positions, has_embeds=has_embeds)
        physical = actual_ids.detach().cpu().tolist()
        positions = actual_positions.detach().cpu().tolist()
        import worker_mixed as wm
        old_rows = wm.ROWS
        try:
            # For non-LEGAL_M mixed batches (e.g. 3077 or 4101), ensure count < wm.ROWS so
            # worker_mixed._claim_verified records full fingerprints and returns for multi-window slicing!
            wm.ROWS = count if count in LEGAL_M else max(4096, count + 1)
            segments, req_sizes, flat_pos = _physical_plan(sched, batch, requests, physical, positions)
            res = _claim_verified(rows, requests, segments, req_sizes, physical, flat_pos)
            if isinstance(res, MixedLayout) and type(res) is MixedLayout:
                res.__class__ = _LegalMixedLayout
            return res
        finally:
            wm.ROWS = old_rows
    except Exception:
        return rows.observe(sched, batch, requests, actual_ids, actual_positions, has_embeds=has_embeds)


def plan_multi_windows(layout) -> MultiWindowLayout | None:
    return _plan_multi_windows_common(layout, MAX_OBSERVE_ROWS)


class OptOfficialGates:
    """Multi-projection, multi-M, pooled-workspace, GB10-autotuned official Pearl launcher."""

    def __init__(
        self,
        entries,
        *,
        issued,
        candidate_dir,
        job_mode,
        seen,
        logical,
        compact_gib=28,
        reserve_gib=24,
        use_fast_dequant=True,
        use_fused_swiglu=True,
        use_gb10_autotune=True,
        use_row_ledger=True,
        use_pipelined_guard=True,
        use_fast_norm=True,
        use_satfinite_guard=True,
        fixed_job=None,
    ):
        from pearl_forward import build_paths, available_bytes, RunStats, _IssueReader, _ByteBoundCompactCache
        from guard_rows import RowGuard

        if job_mode not in ("live", "frozen", "fixture"):
            raise ValueError("Unsupported job_mode")
        if type(compact_gib) is not int or not (4 <= compact_gib <= 40):
            raise ValueError(f"compact_gib must be an int in [4, 40], got {compact_gib}")
        if type(reserve_gib) is not int or not (16 <= reserve_gib <= 48):
            raise ValueError(f"reserve_gib must be an int in [16, 48], got {reserve_gib}")
        self.reserve_bytes = reserve_gib * GIB
        self.stack = ExitStack()
        self.entries = entries
        self.issued = Path(issued) if issued is not None else None
        self.output = Path(candidate_dir)
        self.mode = job_mode
        self.after_height = int(os.environ.get("PEARL_VLLM_AFTER_HEIGHT", "0")) if job_mode == "live" else 0
        self.use_fast_dequant = use_fast_dequant
        self.use_fused_swiglu = use_fused_swiglu
        self.use_gb10_autotune = use_gb10_autotune
        self.row_ledger = RowLedger() if use_row_ledger else None
        self.use_pipelined_guard = bool(use_pipelined_guard and job_mode != "fixture")
        self.use_fast_norm = bool(use_fast_norm)
        self.use_satfinite_guard = bool(use_satfinite_guard and job_mode != "fixture")
        self.sync_layers = {name for name, v in entries.items() if v[2] == "mlp.down_proj"}
        self.force_sync_c_layers = set()
        self.fixed_job = fixed_job
        self._step_job = None
        self._step_all_resident = False
        self._step_max_slot = 0
        self._available_bytes = available_bytes

        self.stats = RunStats()
        self.meter = Counter()
        self.per_family = {fam: Counter() for fam in FAMILY_SPECS}
        self.per_layer = {name: Counter() for name in entries}
        self.heights = Counter()
        self.seen = seen
        self.logical = logical
        self.layer_bits = {name: (1 << idx) for idx, name in enumerate(sorted(entries))}
        self.quality = {}
        self.checked_shapes = {name: [] for name in entries}
        self.b_guards = {name: RowGuard(fused=True, fast_host=True) for name in entries}
        self.proofs_saved = []
        self._metrics_lock = threading.RLock()
        self._proof_lock = self._metrics_lock
        self._decode_policy_cache = {}
        self.b_prep_backend = detect_b_prep_backend()
        self.circuit_breaker = DeviceCircuitBreaker(cooldown_s=30.0)
        self.win_handover = BackgroundWinHandover(max_workers=2, max_pending=8)
        self.activation_peel_sm120 = False
        self.gil_free_merkle = False
        self.key_ring = PinnedKeyRing(256, device="cuda:0")

        cap = torch.cuda.get_device_capability(0)
        allow_sm120 = os.environ.get("PEARL_ALLOW_SM120", "1").strip().lower() not in ("0", "false", "no", "off")
        valid_caps = ((12, 1), (12, 0)) if allow_sm120 else ((12, 1),)
        if cap not in valid_caps or torch.cuda.current_device() != 0:
            raise ValueError(f"Expected NVIDIA Blackwell (cc in {valid_caps}) on cuda:0, got {cap}")
        self.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        if available_bytes() < self.reserve_bytes:
            raise MemoryError(f"System {self.reserve_bytes // GIB} GiB reserve is unavailable")

        roots, extension = build_paths(BUILD)
        try:
            self.stack.enter_context(patch.object(sys, "path", [str(extension.parent), *map(str, roots), *sys.path]))
            import pearl_mining as pm
            if not Path(pm.__file__).samefile(extension):
                raise RuntimeError("Imported pearl_mining does not match verified PEARL_BUILD_DIR extension")
            import pearl_gemm
            from pearl_gateway.comm.dataclasses import MiningJob
            from vllm_miner import pipeline
            from vllm_miner.cutlass_compat import apply_cutlass_46_compat

            apply_cutlass_46_compat()
            self.activation_peel_sm120 = unlock_activation_peel_sm120()
            self.gil_free_merkle = check_gil_free_merkle_support(pm)
            if self.use_gb10_autotune:
                install_gb10_autotune()
            self.pm, self.gemm, self.pipeline = pm, pearl_gemm, pipeline

            if job_mode == "fixture":
                if fixed_job is None:
                    raise ValueError("job_mode='fixture' requires an explicit fixed_job")
                self.reader = None
            elif job_mode == "live":
                from pearl_forward import validator
                self.reader = _IssueReader(self.issued, MiningJob.from_dict, validator(self.issued), self.stats)
                self.reader.get()
            else:
                if FROZEN and hashlib.sha256(self.issued.read_bytes()).hexdigest() != FROZEN:
                    raise ValueError("Unrecognized frozen testnet2 issue")
                def _v(_rec):
                    if FROZEN and hashlib.sha256(self.issued.read_bytes()).hexdigest() != FROZEN:
                        raise ValueError("The archived issue changed")
                self.reader = _IssueReader(self.issued, MiningJob.from_dict, _v, self.stats)
                self.reader.get()

            max_k = max(v[4] for v in entries.values())
            self.signal = pearl_gemm.HitSignal(
                pearl_gemm.HitSignalConfig(max_m=4096, max_k=max_k), device="cuda:0"
            )
            # Reserve enough slots for all layers across max possible 1024-row windows + 1 global OUT_BAD slot
            max_wins = max(MAX_OBSERVE_ROWS // 1024, 1)
            self.pool = StageWorkspacePool(
                torch.device("cuda", 0),
                max_layers_per_step=max(len(entries) * max_wins + 32, 600),
            )
            self.norm_out_bad_slot = int(self.pool.step_summaries.shape[0]) - 1
            shape_map = {name: (v[3], v[4]) for name, v in entries.items()}
            self.cache = _ByteBoundCompactCache(
                shape_map, compact_gib * GIB, len(entries),
                self._drain, self.stats, torch.cuda.empty_cache, lambda _owner: None,
                policy="grouped_layers",
            )
        except BaseException:
            self.stack.close()
            raise

    @staticmethod
    def _drain(wait):
        if wait:
            torch.cuda.current_stream(0).synchronize()

    def close(self):
        self._drain(True)
        self.win_handover.close()
        self.pool.clear()
        self.cache.release_ready(final=True)
        self.cache.states.clear()
        self.stack.close()
        gc.collect()
        torch.cuda.empty_cache()

    def _get_job(self):
        if self._step_job is not None:
            return self._step_job
        if self.mode == "fixture":
            return self.fixed_job
        return self.reader.get()

    def begin_step(self, max_m: int = 4096):
        """Step-level setup: zero summary array once, cache job & resident headroom check once."""
        self.pool.step_summaries.zero_()
        self._step_job = None
        self._step_all_resident = False
        self._step_max_slot = 0
        try:
            self._step_job = self._get_job()
        except Exception:
            self._step_job = None
        # Fast path when all layers are already resident in Compact B cache and host has ample headroom.
        if (
            len(self.cache.states) == len(self.entries)
            and not self.cache.working
            and self.cache.transient is None
        ):
            max_launch_bytes = max_m * (16 * 17408 + 4 * 34816) + 512 * 2**20
            if self._available_bytes() >= self.reserve_bytes + max_launch_bytes:
                self._step_all_resident = True

    def _drain_signal_range(self, start_slot: int, end_slot: int) -> None:
        if end_slot <= start_slot or not self.signal.doorbell():
            return
        try:
            torch.cuda.current_stream(0).synchronize()
            keys_host = self.pool.step_keys[start_slot:end_slot].cpu().numpy()
            for row in keys_host:
                self.signal.take_owned_hit(row.tobytes())
                if not self.signal.doorbell():
                    break
        except Exception:
            pass

    def end_step(self):
        self._drain_signal_range(0, self._step_max_slot)
        self._step_job = None
        self._step_all_resident = False
        self._step_max_slot = 0

    def prewarm_b(self, warmup_jit=True, jit_ms=(1024, 2048, 4096)):
        """Prepare all resident B layers + precompile CuTe-DSL/Triton kernels before serving."""
        t0 = time.monotonic()
        _issue, job = self._get_job()
        prepared = 0
        skipped = 0
        sample_by_nk = {}
        for name in sorted(self.entries):
            if name not in self.cache.keep:
                skipped += 1
                continue
            module, _src, fam, n, k = self.entries[name]
            class _FakeLen:
                device = module.weight.device
                def __len__(self): return 2048
            layer, ctx = self._acquire(name, job, _FakeLen(), 0)
            self.cache.release_ready()
            prepared += 1
            if (n, k) not in sample_by_nk:
                sample_by_nk[(n, k)] = (name, fam, layer, ctx)
        self._drain(True)
        b_s = round(time.monotonic() - t0, 3)

        jit_compiled = 0
        t1 = time.monotonic()
        if warmup_jit and sample_by_nk:
            device = torch.device("cuda", 0)
            for (n, k), (name, fam, layer, ctx) in sample_by_nk.items():
                for m in jit_ms:
                    dummy_x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
                    ws, c_out = launch_stages_pooled(
                        self.pool, ctx, dummy_x, self.signal,
                        layer_id=layer.layer_id, step_slot=0, record_hits=False,
                    )
                    # Compile conservative first-step check + v4 steady-state Triton guard variants
                    fast_row_flags_a(
                        ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, dummy_x, c_out,
                        beta=ws.beta_a, policy=None, check_prime=True, check_src=True, check_c=True,
                        flags_buf=ws.flags, summary_buf=ws.summary,
                    )
                    if self.use_satfinite_guard:
                        if fam == "mlp.gate_up_proj":
                            fast_row_flags_a(
                                ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, dummy_x, c_out,
                                beta=ws.beta_a, policy=None, check_prime=False, check_src=False, check_c=False,
                                flags_buf=ws.flags, summary_buf=ws.summary,
                            )
                            fast_row_flags_a(
                                ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, dummy_x, c_out,
                                beta=ws.beta_a, policy=None, check_prime=False, check_src=True, check_c=False,
                                flags_buf=ws.flags, summary_buf=ws.summary,
                            )
                        elif fam == "mlp.down_proj":
                            fast_row_flags_a(
                                ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, dummy_x, c_out,
                                beta=ws.beta_a, policy=None, check_prime=False, check_src=False, check_c=False,
                                flags_buf=ws.flags, summary_buf=ws.summary,
                            )
                            fast_row_flags_a(
                                ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, dummy_x, c_out,
                                beta=ws.beta_a, policy=None, check_prime=False, check_src=False, check_c=True,
                                flags_buf=ws.flags, summary_buf=ws.summary,
                            )
                        elif fam in ("linear_attn.in_proj_qkvz", "self_attn.qkv_proj"):
                            fast_row_flags_a(
                                ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, dummy_x, c_out,
                                beta=ws.beta_a, policy=None, check_prime=False, check_src=False, check_c=True,
                                flags_buf=ws.flags, summary_buf=ws.summary,
                            )
                        elif fam in ("linear_attn.out_proj", "self_attn.o_proj"):
                            fast_row_flags_a(
                                ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, dummy_x, c_out,
                                beta=ws.beta_a, policy=None, check_prime=False, check_src=True, check_c=False,
                                flags_buf=ws.flags, summary_buf=ws.summary,
                            )
                    if fam == "mlp.gate_up_proj" and self.use_fused_swiglu:
                        silu_and_mul_checked(
                            c_out, bad_row_buf=ws.c_bad_rows, any_bad_buf=ws.c_any_bad, out_bad_buf=ws.c_any_bad,
                        )
                        silu_and_mul_checked(
                            c_out, any_bad_buf=ws.c_any_bad, out_bad_buf=ws.c_any_bad,
                            record_bad_rows=False, zero_any_bad=False,
                        )
                    del dummy_x, c_out
                    jit_compiled += 1
            if self.use_fast_norm:
                dx = torch.randn((1024, 5120), dtype=torch.bfloat16, device=device)
                dr = torch.randn((1024, 5120), dtype=torch.bfloat16, device=device)
                dw = torch.ones(5120, dtype=torch.float32, device=device)
                db = torch.zeros(1, dtype=torch.int32, device=device)
                for has_r in (False, True):
                    for cin in (None, db):
                        for cout in (None, db):
                            gemma_rms_norm_checked(dx, dr if has_r else None, dw, 1e-6, in_bad_buf=cin, out_bad_buf=cout)
                del dx, dr, dw, db
            self._drain(True)
            torch.cuda.empty_cache()
        jit_s = round(time.monotonic() - t1, 3)
        return {
            "prepared": prepared, "skipped_nonresident": skipped,
            "b_prep_s": b_s, "jit_shapes": jit_compiled, "jit_s": jit_s,
            "elapsed_s": round(b_s + jit_s, 3),
        }

    def _acquire(self, name, job, x, extra_workspace=0):
        from compact_b import CompactLayer
        from vllm_miner.upcast import reconstruct_bf16

        # Ultra-fast path: all layers prewarmed resident and step-level reserve already verified once.
        if self._step_all_resident and extra_workspace == 0:
            layer = self.cache.states.get(name)
            if layer is not None:
                self.cache.report["resident_hits"] += 1
                prior = self.stats.compact_b_preparations
                ctx = layer.context(
                    job, self._drain,
                    lambda: self.cache.make_room(18 * self.entries[name][3] * self.entries[name][4] + 1024 * 2**20, self.reserve_bytes, protected=name),
                    self.stats,
                )
                if self.stats.compact_b_preparations != prior:
                    self.cache.checked_context(name, layer, self.stats.compact_b_preparations - prior)
                return layer, ctx

        module, source, _fam, n, k = self.entries[name]
        launch_bytes = len(x) * (16 * k + 4 * n) + 256 * 2**20 + extra_workspace

        def create():
            logical = SimpleNamespace(weight=SimpleNamespace(shape=(n, k), device=x.device))
            if self.use_fast_dequant:
                def decode():
                    return fast_dequant_vllm_fp8(module, n, k)
            else:
                delegate = SimpleNamespace(apply=source)
                def decode():
                    return reconstruct_bf16(module, delegate, n, k, x.device, chunk_rows=256)
            return CompactLayer(
                name, logical, decode, self.checked_shapes[name], self.b_guards[name].check_b, key_ring=self.key_ring
            )

        layer = self.cache.acquire(name, create, launch_bytes, self.reserve_bytes)
        prior = self.stats.compact_b_preparations
        ctx = layer.context(
            job, self._drain,
            lambda: self.cache.make_room(18 * n * k + launch_bytes, self.reserve_bytes, protected=name),
            self.stats,
        )
        self.cache.checked_context(name, layer, self.stats.compact_b_preparations - prior)
        return layer, ctx

    def _draft(self, hit, layer, ctx, issue, key, physical_m, n, k):
        from pearl_forward import open_winner

        with tempfile.TemporaryDirectory(prefix="vllm-pearl-opt-unpublished-") as d:
            path = open_winner(hit, layer, ctx, issue, key, physical_m, Path(d))
            if path is None:
                return None
            path = Path(path)
            raw = path.read_bytes()
            meta = json.loads((path.parent / "metadata.json").read_bytes())
        header = self.pm.IncompleteBlockHeader.from_bytes(bytes(ctx.job.incomplete_header_bytes))
        proof = self.pm.PlainProofV4.from_bytes(raw)
        valid, reason = self.pm.verify_plain_proof_for_cert_version(4, header, proof)
        if (
            not valid
            or bytes(proof.to_bytes()) != raw
            or proof.a.num_rows != physical_m
            or proof.b.num_rows != n
            or proof.common.k != k
            or (proof.a.tile_size, proof.b.tile_size) != (4, 64)
        ):
            raise ArithmeticError(f"Same-forward proof failed official CPU verifier: valid={valid} reason={reason}")
        return raw, meta

    def _fresh_mask(self, header, name, layout, mask):
        used = self.logical.get(header, {})
        bit = self.layer_bits[name]
        if not used:
            return mask
        for tile in range(len(layout.slots) // 4):
            flag = 1 << tile
            if mask & flag and any(used.get(d, 0) & bit for d in layout.fingerprints[tile * 4 : tile * 4 + 4]):
                mask &= ~flag
        return mask

    def launch(
        self,
        name,
        x,
        layout,
        step_slot: int,
        *,
        allow_defer_c: bool = True,
        allow_defer_norm_c: bool = False,
        check_src: bool = True,
        c_out: torch.Tensor | None = None,
    ):
        from pearl_forward import BudgetHeadroomError
        from vllm_miner.upcast import UpcastBudgetError
        from finite_guard import InvalidServingInput

        module, source, family, n, k = self.entries[name]
        gauge = self.per_layer[name]
        fam_gauge = self.per_family[family]
        m = len(layout.slots)
        is_window = isinstance(layout, WindowSlice)
        if m not in LEGAL_M or sum(layout.sizes) != m or tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected activation {tuple(x.shape)} for {name} (m={m}, k={k})")
        if not layout.tiles(TILE):
            return None
        try:
            issue, job = self._get_job()
        except ValueError as exc:
            if str(exc) != "stale or unconfirmed testnet2 job":
                raise
            gauge["stale_issue_fallbacks"] += 1
            return None
        if self.after_height and int(issue["height"]) <= self.after_height:
            gauge["prior_window_height_fallbacks"] += 1
            return None
        cb_ok, cb_token = self.circuit_breaker.allow_launch_token()
        if not cb_ok:
            gauge["circuit_breaker_fallbacks"] += 1
            return None
        probe_settled = False
        try:
            try:
                layer, ctx = self._acquire(name, job, x, layout.extra_workspace(n, k) if is_window else 0)
            except (BudgetHeadroomError, UpcastBudgetError):
                self.cache.discard_unprepared(name)
                gauge["reserve_fallbacks"] += 1
                return None
            except Exception as exc:
                if is_oom_error(exc):
                    self.cache.discard_unprepared(name)
                    torch.cuda.empty_cache()
                    self.circuit_breaker.record_failure(exc)
                    probe_settled = True
                    gauge["oom_circuit_breaker_trips"] += 1
                    return None
                raise

            b_guard = self.b_guards[name]
            quality_name = name
            q = self.quality.get(quality_name)
            anchor = ctx.anchor.ancestor
            if not b_guard.allow_b(layer, ctx) or (q is not None and q[0] == anchor and not q[1]):
                gauge["weight_or_quality_fallbacks"] += 1
                self.cache.release_ready()
                return None

            h, w = ctx.config.tile_rows, ctx.config.tile_cols
            if (h, w) != (4, 64):
                raise ArithmeticError(f"Unexpected lottery geometry {(h, w)}")

            try:
                flat = x.contiguous()
                ws, y = launch_stages_pooled(
                    self.pool, ctx, flat, self.signal,
                    layer_id=layer.layer_id, step_slot=step_slot, record_hits=True,
                    c_out=c_out,
                )
            except Exception as exc:
                if is_oom_error(exc):
                    torch.cuda.empty_cache()
                    self.circuit_breaker.record_failure(exc)
                    probe_settled = True
                    gauge["oom_circuit_breaker_trips"] += 1
                    if not self._step_all_resident:
                        self.cache.release_ready()
                    return None
                raise
            self._step_max_slot = max(self._step_max_slot, step_slot + 1)
            self.circuit_breaker.record_success(cb_token)
            probe_settled = True
        finally:
            if not probe_settled:
                self.circuit_breaker.release_probe(cb_token)
        with self._metrics_lock:
            self.meter["actual_official_launches"] += 1
            gauge["actual_official_launches"] += 1
            fam_gauge["actual_official_launches"] += 1
            self.heights[int(issue["height"])] += 1

        def native(a):
            return _apply_native_fast(source, module, a, bias=None, shape_nk=(n, k))

        policy_dev = None
        if isinstance(layout, MixedLayout) and layout.decode_rows:
            pkey = (len(layout.slots), layout.decode_rows)
            policy_dev = self._decode_policy_cache.get(pkey)
            if policy_dev is None:
                if len(self._decode_policy_cache) > 64:
                    self._decode_policy_cache.clear()
                pol_bytes = _decode_only_policy_bytes(layout)
                policy_dev = torch.tensor(list(pol_bytes), device=flat.device, dtype=torch.uint8)
                self._decode_policy_cache[pkey] = policy_dev

        need_quality = (q is None or q[0] != anchor)
        pipelined = (
            self.use_pipelined_guard
            and (name not in self.sync_layers)
            and (policy_dev is None)
            and (not need_quality)
        )
        check_prime = (not self.use_satfinite_guard) or need_quality or (policy_dev is not None)
        eff_check_src = check_src or need_quality or (policy_dev is not None)
        defer_swiglu_c = (
            allow_defer_c
            and family == "mlp.gate_up_proj"
            and self.use_fused_swiglu
            and (name not in self.force_sync_c_layers)
            and (not need_quality)
            and (policy_dev is None)
            and ((not is_window) or pipelined)
        )
        defer_norm_c = (
            allow_defer_norm_c
            and family in ("mlp.down_proj", "linear_attn.out_proj", "self_attn.o_proj")
            and self.use_fast_norm
            and (name not in self.force_sync_c_layers)
            and (not need_quality)
            and (policy_dev is None)
        )
        defer_c_check = defer_swiglu_c or defer_norm_c
        defer_c_kind = "swiglu" if defer_swiglu_c else ("norm" if defer_norm_c else None)

        if pipelined:
            summary_slice = self.pool.step_summaries[step_slot : step_slot + 1]
            fast_row_flags_a(
                ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, flat, y,
                beta=ws.beta_a, policy=None,
                check_prime=check_prime, check_src=eff_check_src, check_c=(not defer_c_check),
                flags_buf=ws.flags, summary_buf=summary_slice, zero_summary=False,
            )
            mask = (1 << (m // h)) - 1
            num_bad = 0
            served = y
            checked_model_rows = ()
            hit = None
            key_immediate = None
            tile = None
            draft = None
            proof_budget = False
            header_bytes = bytes(ctx.job.incomplete_header_bytes)
            allowed = mask & layout.tiles(h)
            if not self._step_all_resident:
                self.cache.release_ready()
            return {
                "served": served,
                "name": name,
                "family": family,
                "n": n,
                "k": k,
                "layout": layout,
                "allowed": allowed,
                "mask": mask,
                "issue": issue,
                "header_bytes": header_bytes,
                "key_immediate": None,
                "step_slot": step_slot,
                "numeric_target": int(ctx.job.target),
                "repaired": 0,
                "consumed": False,
                "physical_m": m,
                "checked_model_rows": (),
                "hit_tile": None,
                "draft": None,
                "insufficient_proof_memory": False,
                "defer_c_check": defer_c_check,
                "defer_c_kind": defer_c_kind,
                "deferred_c_slot": None,
                "deferred_c_checked": (not defer_c_check),
                "pipelined": True,
                "layer_ref": layer,
                "ctx_ref": ctx,
                "flat_input": None,
                "native_fn": None,
                "ws": ws if defer_swiglu_c else None,
            }

        flags_dev, summary_dev = fast_row_flags_a(
            ws.stats, ws.alpha_a, ws.a_prime, ws.a_peel, flat, y,
            beta=ws.beta_a, policy=policy_dev,
            check_prime=check_prime, check_src=eff_check_src, check_c=(not defer_c_check),
            flags_buf=ws.flags, summary_buf=ws.summary, zero_summary=True,
        )
        summary_val = int(summary_dev.item())
        if summary_val == 0:
            mask = (1 << (m // h)) - 1
            num_bad = 0
            below_floor = 0
            nonfinite = 0
            served = y
        else:
            if summary_val & 2:
                raise InvalidServingInput(f"{name}: nonfinite model input")
            flags_cpu = flags_dev.cpu()
            bad_idx, mask, below_floor, nonfinite = _flags_to_mask_and_bad(flags_cpu, m, h, name)
            num_bad = 0 if bad_idx is None else int(bad_idx.numel())
            if num_bad == m:
                rep_full = native(flat)
                if c_out is not None:
                    y.copy_(rep_full)
                    served = y
                else:
                    served = rep_full
            elif num_bad:
                idx = bad_idx.to(flat.device)
                replacement = native(flat.index_select(0, idx))
                if c_out is not None:
                    y.index_copy_(0, idx, replacement)
                    served = y
                else:
                    y.index_copy_(0, idx, replacement)
                    served = y
            else:
                served = y

        with self._metrics_lock:
            gauge["native_repaired_rows"] += num_bad
            fam_gauge["native_repaired_rows"] += num_bad
            fam_gauge["below_floor_rows"] += below_floor
            fam_gauge["nonfinite_rows"] += nonfinite

        checked_model_rows = ()
        if need_quality:
            if (is_window or isinstance(layout, MixedLayout)) and mask.bit_count() < 4:
                self._drain_signal_range(step_slot, step_slot + 1)
                with self._metrics_lock:
                    gauge["awaiting_four_usable_tiles"] += 1
                if not self._step_all_resident:
                    self.cache.release_ready()
                return None
            ok, measured = check_sample_any_m(native, flat, served, mask, h)
            self.quality[quality_name] = (anchor, ok, measured)
            if ok:
                checked_model_rows = tuple(measured["sample_row_indices"])
            else:
                self._drain_signal_range(step_slot, step_slot + 1)
                with self._metrics_lock:
                    gauge["first_real_sample_fallbacks"] += 1
                    fam_gauge["first_real_sample_fallbacks"] += 1
                if not self._step_all_resident:
                    self.cache.release_ready()
                return None

        hit = None
        key_immediate = None
        if self.signal.doorbell():
            key_immediate = bytes(ws.a_keys[64:96].cpu().tolist())
            hit = self.signal.take_owned_hit(key_immediate)
            if (
                hit is None
                or not hit.valid
                or hit.m != m
                or hit.n != n
                or hit.k != k
                or not (0 <= hit.tile_row < m // h)
                or not (0 <= hit.tile_column < n // w)
                or hit.ltile_rows != h
                or hit.ltile_cols != w
                or self.signal.doorbell()
            ):
                # In mixed pipelined+sync step, doorbell might belong to an earlier pipelined layer!
                if self.use_pipelined_guard and hit is None:
                    key_immediate = None
                else:
                    raise ArithmeticError("Doorbell did not match this launch")

        allowed = mask & layout.tiles(h)
        tile = hit.tile_row if hit is not None else None
        header_bytes = bytes(ctx.job.incomplete_header_bytes)
        draft = None
        proof_budget = False
        if hit is not None:
            ident_imm = (header_bytes, key_immediate)
            if self._fresh_mask(header_bytes, name, layout, allowed & ~self.seen.get(ident_imm, 0)) & (1 << tile):
                lo = tile * h
                if not torch.isfinite(y[lo : lo + h]).all().item():
                    hit = None
                elif not torch.equal(y[lo : lo + h].view(torch.int16), served[lo : lo + h].view(torch.int16)):
                    raise ArithmeticError("Winning rows modified before serving")
                else:
                    try:
                        self.cache.make_room(18 * n * k + 512 * 2**20, self.reserve_bytes, protected=name)
                    except BudgetHeadroomError:
                        proof_budget = True
                    else:
                        draft = self._draft(hit, layer, ctx, issue, key_immediate, m, n, k)

        if not self._step_all_resident:
            self.cache.release_ready()
        return {
            "served": served,
            "name": name,
            "family": family,
            "n": n,
            "k": k,
            "layout": layout,
            "allowed": allowed,
            "mask": mask,
            "issue": issue,
            "header_bytes": header_bytes,
            "key_immediate": key_immediate,
            "step_slot": step_slot,
            "numeric_target": int(ctx.job.target),
            "repaired": num_bad,
            "consumed": False,
            "physical_m": m,
            "checked_model_rows": checked_model_rows,
            "hit_tile": tile,
            "draft": draft,
            "insufficient_proof_memory": proof_budget,
            "defer_c_check": defer_c_check,
            "defer_c_kind": defer_c_kind,
            "deferred_c_slot": None,
            "deferred_c_checked": (not defer_c_check),
            "pipelined": False,
            "flat_input": flat if defer_swiglu_c else None,
            "native_fn": native if defer_swiglu_c else None,
            "ws": ws if defer_swiglu_c else None,
        }

    def finalize_step(self, receipts):
        from finite_guard import InvalidServingInput
        from pearl_forward import BudgetHeadroomError

        if not receipts:
            self.end_step()
            return
        max_slot = max(r["step_slot"] for r in receipts) + 1
        # Single bulk D2H transfer for BOTH keys and all guard summary flags (including norm_out_bad_slot)!
        keys_host = self.pool.step_keys[:max_slot].cpu().numpy()
        summaries_host = self.pool.step_summaries.cpu().tolist()

        if summaries_host[self.norm_out_bad_slot] != 0:
            raise InvalidServingInput("Nonfinite model activation detected by fused norm/SwiGLU guard")

        # Verify pipelined + deferred-C guard summaries and catch any deferred HitSignal winner
        has_doorbell = self.use_pipelined_guard and self.signal.doorbell()
        for r in receipts:
            if r.get("defer_c_check") and not r.get("deferred_c_checked"):
                raise ArithmeticError(f"Deferred C guard was never executed for {r['name']}")
            key = r["key_immediate"] if r["key_immediate"] is not None else keys_host[r["step_slot"]].tobytes()
            r["ident"] = (r["header_bytes"], key)

            sval = 0
            if r.get("pipelined"):
                sval |= summaries_host[r["step_slot"]]
            c_slot = r.get("deferred_c_slot")
            if c_slot is not None:
                sval |= summaries_host[c_slot]

            if sval != 0:
                if sval & 2:
                    raise InvalidServingInput(f"{r['name']}: nonfinite model input (deferred/pipelined guard)")
                r["mask"] = 0
                r["allowed"] = 0
                if r.get("pipelined"):
                    if has_doorbell:
                        self.signal.take_owned_hit(key)
                        has_doorbell = self.signal.doorbell()
                    self.sync_layers.add(r["name"])
                    with self._metrics_lock:
                        self.meter["speculative_guard_trips"] += 1
                if c_slot is not None:
                    self.force_sync_c_layers.add(r["name"])
                    with self._metrics_lock:
                        self.meter["deferred_c_trips"] += 1
            elif r.get("pipelined") and has_doorbell:
                hit = self.signal.take_owned_hit(key)
                if hit is not None:
                    h_t, w_t = 4, 64
                    m, n, k = r["physical_m"], r["n"], r["k"]
                    if (
                        not hit.valid
                        or hit.m != m or hit.n != n or hit.k != k
                        or not (0 <= hit.tile_row < m // h_t)
                        or not (0 <= hit.tile_column < n // w_t)
                        or hit.ltile_rows != h_t or hit.ltile_cols != w_t
                    ):
                        raise ArithmeticError("Deferred doorbell did not match pipelined launch")
                    r["hit_tile"] = hit.tile_row
                    ident_imm = r["ident"]
                    if self._fresh_mask(r["header_bytes"], r["name"], r["layout"], r["allowed"] & ~self.seen.get(ident_imm, 0)) & (1 << hit.tile_row):
                        try:
                            self.cache.make_room(18 * n * k + 512 * 2**20, self.reserve_bytes, protected=r["name"])
                        except BudgetHeadroomError:
                            r["insufficient_proof_memory"] = True
                        else:
                            r["draft"] = self._draft(hit, r["layer_ref"], r["ctx_ref"], r["issue"], key, m, n, k)
                    has_doorbell = self.signal.doorbell()
            r.pop("layer_ref", None)
            r.pop("ctx_ref", None)

        # Group receipts by (header_bytes, id(layout)) for 256x faster batched CPU ledger commit!
        groups = {}
        for r in receipts:
            if not r["consumed"]:
                raise ArithmeticError(f"Projection {r['name']} was not consumed by downstream model op")
            gk = (r["header_bytes"], id(r["layout"]))
            groups.setdefault(gk, []).append(r)

        for (header_bytes, _lid), grp in groups.items():
            if not self._complete_batched_group(header_bytes, grp):
                for r in grp:
                    self.complete(r)

        self.end_step()

    def _complete_batched_group(self, header_bytes, grp):
        """Bit-exact step-batched ledger commit: 1 dict lookup + 1 dict write per chunk across all 256 layers."""
        h, w = 4, 64
        layout = grp[0]["layout"]
        fps = layout.fingerprints
        n_rows = len(layout.slots)
        if type(fps) is not tuple or len(fps) != n_rows:
            return False
        n_tiles = n_rows // h
        all_tiles_mask = (1 << n_tiles) - 1

        # Compute physical_new for every receipt in group & check if any receipt has allowed tiles
        union_phys = 0
        phys_list = []
        for r in grp:
            ident = r["ident"]
            previous = self.seen.get(ident, 0)
            p_new = r["allowed"] & ~previous
            p_after = previous | r["allowed"]
            phys_list.append((p_new, p_after))
            union_phys |= p_new

        if union_phys == 0:
            for r, (p_new, p_after) in zip(grp, phys_list):
                self.seen[r["ident"]] = p_after
                self._record_complete_metrics(r, 0, 0)
            return True

        # Check all active fingerprints are valid 16-byte keys and unique within this layout
        if union_phys == all_tiles_mask:
            active_fps = fps
            if not all(type(d) is bytes and len(d) == 16 for d in active_fps) or len(set(active_fps)) != n_rows:
                return False
            used = self.logical.setdefault(header_bytes, {})
            if used:
                prior_vals = [used.get(d, 0) for d in active_fps]
                distinct_prior = set(prior_vals)
            else:
                prior_vals = [0] * n_rows
                distinct_prior = {0}
            prior_union = 0
            for v in distinct_prior:
                prior_union |= v

            full_union = 0
            partial_updates = []
            dirty_prior = False
            newly_list = []
            for r, (p_new, p_after) in zip(grp, phys_list):
                self.seen[r["ident"]] = p_after
                bit = self.layer_bits[r["name"]]
                if not p_new:
                    newly_list.append(0)
                elif (prior_union & bit) == 0:
                    newly_list.append(p_new)
                    if p_new == all_tiles_mask:
                        full_union |= bit
                    else:
                        partial_updates.append((p_new, bit))
                else:
                    newly = p_new
                    bits_rem = p_new
                    while bits_rem:
                        flag = bits_rem & -bits_rem
                        t = flag.bit_length() - 1
                        base = t * h
                        if (prior_vals[base] | prior_vals[base + 1] | prior_vals[base + 2] | prior_vals[base + 3]) & bit:
                            newly &= ~flag
                        else:
                            prior_vals[base] |= bit
                            prior_vals[base + 1] |= bit
                            prior_vals[base + 2] |= bit
                            prior_vals[base + 3] |= bit
                            dirty_prior = True
                        bits_rem ^= flag
                    newly_list.append(newly)

            # Single bulk commit into `used` for ALL layers in this step!
            if not dirty_prior and not partial_updates and len(distinct_prior) == 1:
                if full_union:
                    used.update(dict.fromkeys(active_fps, next(iter(distinct_prior)) | full_union))
            else:
                tile_bits = [full_union] * n_tiles
                for newly_m, bit in partial_updates:
                    b = newly_m
                    while b:
                        lb = b & -b
                        tile_bits[lb.bit_length() - 1] |= bit
                        b ^= lb
                if not dirty_prior and len(distinct_prior) == 1:
                    p0 = next(iter(distinct_prior))
                    used.update((active_fps[i], p0 | tile_bits[i >> 2]) for i in range(n_rows) if tile_bits[i >> 2])
                else:
                    used.update(
                        (active_fps[i], prior_vals[i] | tile_bits[i >> 2])
                        for i in range(n_rows)
                        if (tile_bits[i >> 2] or dirty_prior)
                    )

            for r, (p_new, _p_after), newly in zip(grp, phys_list, newly_list):
                self._record_complete_metrics(r, p_new, newly)
            return True

        # Partial active tile mask (e.g. mixed batch with already-seen rows): compact to active tiles only
        active_tiles = []
        b = union_phys
        while b:
            lb = b & -b
            active_tiles.append(lb.bit_length() - 1)
            b ^= lb
        active_fps = []
        for t in active_tiles:
            active_fps.extend(fps[t * h : t * h + h])
        if not all(type(d) is bytes and len(d) == 16 for d in active_fps) or len(set(active_fps)) != len(active_fps):
            return False

        used = self.logical.setdefault(header_bytes, {})
        prior_vals = [used.get(d, 0) for d in active_fps] if used else [0] * len(active_fps)
        distinct_prior = set(prior_vals)
        prior_union = 0
        for v in distinct_prior:
            prior_union |= v

        tile_to_pos = {t: idx for idx, t in enumerate(active_tiles)}
        tile_bits = [0] * len(active_tiles)
        dirty_prior = False
        newly_list = []
        for r, (p_new, p_after) in zip(grp, phys_list):
            self.seen[r["ident"]] = p_after
            bit = self.layer_bits[r["name"]]
            if not p_new:
                newly_list.append(0)
            elif (prior_union & bit) == 0:
                newly_list.append(p_new)
                if p_new == union_phys:
                    for idx in range(len(tile_bits)):
                        tile_bits[idx] |= bit
                else:
                    bm = p_new
                    while bm:
                        lb = bm & -bm
                        tile_bits[tile_to_pos[lb.bit_length() - 1]] |= bit
                        bm ^= lb
            else:
                newly = p_new
                bm = p_new
                while bm:
                    flag = bm & -bm
                    pos = tile_to_pos[flag.bit_length() - 1]
                    base = pos * h
                    if (prior_vals[base] | prior_vals[base + 1] | prior_vals[base + 2] | prior_vals[base + 3]) & bit:
                        newly &= ~flag
                    else:
                        prior_vals[base] |= bit
                        prior_vals[base + 1] |= bit
                        prior_vals[base + 2] |= bit
                        prior_vals[base + 3] |= bit
                        dirty_prior = True
                    bm ^= flag
                newly_list.append(newly)

        used.update(
            (active_fps[i], prior_vals[i] | tile_bits[i >> 2])
            for i in range(len(active_fps))
            if (tile_bits[i >> 2] or dirty_prior)
        )
        for r, (p_new, _p_after), newly in zip(grp, phys_list, newly_list):
            self._record_complete_metrics(r, p_new, newly)
        return True

    def _record_complete_metrics(self, r, physical_new, newly):
        h, w = 4, 64
        ident, layout, issue = r["ident"], r["layout"], r["issue"]
        m, n, k = r["physical_m"], r["n"], r["k"]
        family = r["family"]

        credited = newly.bit_count() * h * n * k
        values = {
            "completed_served_matrices": 1,
            "model_used_tile_macs": r["mask"].bit_count() * h * n * k,
            "fresh_admitted_macs": r["allowed"].bit_count() * h * n * k,
            "unique_macs": credited,
            "multi_request_matrices": int(sum(v > 0 for v in layout.sizes) > 1),
            f"completed_matrices_m{m}": 1,
            f"unique_macs_m{m}": credited,
            "same_header_repacked_duplicate_rows": (physical_new & ~newly).bit_count() * h,
        }
        target = r["numeric_target"]
        values["expected_original_hits"] = (credited // (h * w * k)) * (min((1 << 256) - 1, target * h * w * k) + 1) / (1 << 256)
        with self._metrics_lock:
            self.meter.update(values)
            self.per_layer[r["name"]].update(values)
            self.per_family[family].update(values)

        tile = r["hit_tile"]
        if tile is None:
            return
        if not (newly & (1 << tile)):
            with self._metrics_lock:
                self.meter["filtered_duplicate_or_fallback_hits"] += 1
            return
        with self._metrics_lock:
            self.meter["original_difficulty_hits"] += 1
        if not r["draft"]:
            with self._metrics_lock:
                self.meter["insufficient_proof_memory" if r.get("insufficient_proof_memory") else "policy_filtered_hits"] += 1
            return
        if self.mode == "live":
            try:
                current, job = self.reader.get()
            except ValueError as exc:
                if str(exc) != "stale or unconfirmed testnet2 job":
                    raise
                with self._metrics_lock:
                    self.meter["stale_hits"] += 1
                return
            if bytes(job.incomplete_header_bytes) != ident[0] or current["height"] != issue["height"]:
                with self._metrics_lock:
                    self.meter["stale_hits"] += 1
                return
        raw, meta = r["draft"]
        from pearl_forward import save_candidate

        def _persist():
            saved = save_candidate(self.output, raw, meta, issue)
            entry = {"name": r["name"], "family": family, "mnk": [m, n, k], "path": str(saved), "bytes": len(raw)}
            with self._metrics_lock:
                self.meter["verified_openings"] += 1
                self.per_family[family]["verified_openings"] += 1
                self.proofs_saved.append(entry)
            return entry

        if self.mode == "live" and os.environ.get("PEARL_ASYNC_WIN_HANDOVER", "1").strip().lower() not in ("0", "false", "no", "off"):
            if self.win_handover.submit(_persist) is None:
                _persist()
        else:
            _persist()

    def complete(self, r):
        if not r["consumed"]:
            raise ArithmeticError(f"Projection {r['name']} was not consumed by downstream model op")
        h = 4
        ident, layout = r["ident"], r["layout"]
        previous = self.seen.get(ident, 0)
        physical_new = r["allowed"] & ~previous
        physical_after = previous | r["allowed"]

        newly = None
        if self.row_ledger is not None:
            newly = self.row_ledger.try_claim(self, ident, r["name"], layout, physical_new, physical_after)
        if newly is None:
            newly = self._fresh_mask(ident[0], r["name"], layout, physical_new)
            self.seen[ident] = physical_after
            used = self.logical.setdefault(ident[0], {})
            bit = self.layer_bits[r["name"]]
            for tile in range(len(layout.slots) // h):
                if newly & (1 << tile):
                    for d in layout.fingerprints[tile * h : tile * h + h]:
                        used[d] = used.get(d, 0) | bit
        self._record_complete_metrics(r, physical_new, newly)

    def report(self):
        with self._metrics_lock:
            work_snap = dict(self.meter)
            per_fam_snap = {k: dict(v) for k, v in self.per_family.items() if v}
            heights_snap = dict(self.heights)
            proofs_snap = list(self.proofs_saved)
        return {
            "work": work_snap,
            "per_family": per_fam_snap,
            "fidelity_summary": {
                fam: {
                    "checked": sum(1 for k, v in self.quality.items() if fam in k),
                    "passed": sum(1 for k, v in self.quality.items() if fam in k and v[1]),
                    "min_cosine": min((v[2].get("min_cosine", 1.0) for k, v in self.quality.items() if fam in k and v[1]), default=None),
                    "max_rel_l2": max((v[2].get("max_relative_l2", 0.0) for k, v in self.quality.items() if fam in k and v[1]), default=None),
                }
                for fam in FAMILY_SPECS
                if any(fam in k for k in self.quality)
            },
            "compact_b": dict(self.cache.report),
            "weight_preparations": self.stats.compact_b_preparations,
            "ancestor_reuses": self.stats.compact_b_ancestor_reuses,
            "template_launch_counts": heights_snap,
            "work_keys_in_worker_lifetime": len(self.seen),
            "proofs_saved": proofs_snap,
            "options": {
                "fast_dequant": self.use_fast_dequant,
                "fused_swiglu": self.use_fused_swiglu,
                "gb10_autotune": self.use_gb10_autotune,
                "row_ledger": self.row_ledger is not None,
                "pipelined_guard": self.use_pipelined_guard,
                "fast_norm": self.use_fast_norm,
                "satfinite_guard": self.use_satfinite_guard,
                "batched_ledger": True,
                "reserve_gib": self.reserve_bytes // GIB,
                "b_prep_backend": self.b_prep_backend,
                "activation_peel_sm120": self.activation_peel_sm120,
                "gil_free_merkle": self.gil_free_merkle,
                "key_ring_cuda_pinned": self.key_ring.is_cuda_pinned,
            },
            "circuit_breaker": self.circuit_breaker.snapshot(),
            "win_handover": self.win_handover.snapshot(),
        }


class _OptAdapter:
    def __init__(
        self,
        worker,
        *,
        mode="joint",
        issued=None,
        candidate_dir="/candidates",
        job_mode="live",
        families="all",
        layers=64,
        compact_gib=28,
        reserve_gib=24,
        use_fast_dequant=True,
        use_fused_swiglu=True,
        use_gb10_autotune=True,
        use_row_ledger=True,
        use_pipelined_guard=True,
        use_fast_norm=True,
        use_satfinite_guard=True,
        use_split_native=True,
        fixed_job=None,
        reset_ledger=False,
    ):
        if mode not in ("observe", "joint", "native_opt"):
            raise ValueError("Unsupported mode")
        self.runner = worker.model_runner
        self.config = worker.vllm_config
        pc = self.config.parallel_config
        if self.config.model_config.quantization != "fp8":
            raise ValueError("Requires native FP8 quantization")
        if any(getattr(pc, k, 1) != 1 for k in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size")):
            raise ValueError("Requires TP1/PP1/DP1")
        comp_mode = getattr(self.config.compilation_config, "mode", None)
        if not self.config.model_config.enforce_eager and str(comp_mode) not in ("0", "CompilationMode.NONE"):
            raise ValueError(f"Unsupported compilation mode {comp_mode}")

        self.model = self.runner.get_model()
        if not type(self.model).__module__.startswith("vllm.model_executor.models."):
            raise ValueError("Expected unwrapped vLLM text model")

        if isinstance(families, str):
            if families not in FAMILY_PRESETS:
                raise ValueError(f"Unknown families preset {families}")
            selected_fams = set(FAMILY_PRESETS[families])
        else:
            selected_fams = set(families)
            if not selected_fams or not selected_fams.issubset(FAMILY_SPECS):
                raise ValueError(f"Invalid families {families}")

        layer_set = set(range(layers)) if isinstance(layers, int) else set(layers)

        self.entries = {}
        self.all_linear_entries = {}
        for name, mod in self.model.named_modules():
            m = LAYER_RE.search(name)
            if not m:
                continue
            idx, fam = int(m.group(1)), m.group(2)
            exp_cls, exp_n, exp_k = FAMILY_SPECS[fam]
            if type(mod).__name__ != exp_cls or tuple(mod.weight.shape) != (exp_n, exp_k):
                continue
            self.all_linear_entries[name] = (mod, mod.quant_method, mod.quant_method.apply, fam, exp_n, exp_k)
            if mode == "native_opt" or idx not in layer_set or fam not in selected_fams:
                continue
            parent = self.model.get_submodule(name.rsplit(".", 1)[0])
            self.entries[name] = (mod, mod.quant_method, mod.quant_method.apply, fam, exp_n, exp_k, parent)

        if mode != "native_opt" and not self.entries:
            raise ValueError("No projections matched")

        self.mode = mode
        self.use_fused_swiglu = use_fused_swiglu
        self.use_fast_norm = bool(use_fast_norm)
        self.use_satfinite_guard = bool(use_satfinite_guard)
        self.use_split_native = bool(use_split_native)
        self.norm_modules = []
        self.norm_c_deferred_layers = set()
        if self.use_fast_norm:
            self._discover_norms()
        self.clock = Counter()
        self.physical_rows = Counter()
        self.reasons = Counter()
        if mode == "joint":
            if reset_ledger or not hasattr(worker, "_vllm_pearl_prefix_base"):
                worker._vllm_pearl_prefix_base = PromptRows().base
            if reset_ledger or not hasattr(worker, "_vllm_pearl_work_keys"):
                worker._vllm_pearl_work_keys = {}
                worker._vllm_pearl_logical_work = {}
        self.rows = PromptRows(
            getattr(worker, "_vllm_pearl_prefix_base", None) if mode == "joint" else None,
            fast_decode_reject=True,
        )
        self.hooks = ExitStack()
        self.official = None
        self.frame = None
        self.thread = None
        try:
            if mode == "joint":
                sources = {n: (v[0], v[2], v[3], v[4], v[5]) for n, v in self.entries.items()}
                self.official = OptOfficialGates(
                    sources,
                    issued=issued,
                    candidate_dir=candidate_dir,
                    job_mode=job_mode,
                    seen=worker._vllm_pearl_work_keys,
                    logical=worker._vllm_pearl_logical_work,
                    compact_gib=compact_gib,
                    reserve_gib=reserve_gib,
                    use_fast_dequant=use_fast_dequant,
                    use_fused_swiglu=use_fused_swiglu,
                    use_gb10_autotune=use_gb10_autotune,
                    use_row_ledger=use_row_ledger,
                    use_pipelined_guard=use_pipelined_guard,
                    use_fast_norm=self.use_fast_norm,
                    use_satfinite_guard=self.use_satfinite_guard,
                    fixed_job=fixed_job,
                )
                self.hooks.callback(self.official.close)
            self._install()
        except BaseException:
            self.hooks.close()
            raise

    def _discover_norms(self):
        """Locate all GemmaRMSNorm modules (input_layernorm, post_attention_layernorm, final norm)
        and determine which Pearl projections can safely defer their C finiteness check to them."""
        dec_layers = {}
        dec_re = re.compile(r"(?:^|\.)layers\.(\d+)$")
        for name, mod in self.model.named_modules():
            dm = dec_re.search(name)
            if dm:
                dec_layers[int(dm.group(1))] = (name, mod)
            if (
                type(mod).__name__ == "GemmaRMSNorm"
                and hasattr(mod, "weight")
                and hasattr(mod, "variance_epsilon")
                and mod.weight.ndim == 1
                and int(mod.weight.shape[0]) == 5120
                and (
                    name.endswith(".input_layernorm")
                    or name.endswith(".post_attention_layernorm")
                    or name.endswith(".norm")
                )
            ):
                emit_verified = name.endswith(".input_layernorm") or name.endswith(".post_attention_layernorm")
                w_p1 = (mod.weight.detach().float() + 1.0).contiguous()
                self.norm_modules.append((name, mod, w_p1, float(mod.variance_epsilon), emit_verified))

        hooked_ids = {id(m) for _, m, _, _, _ in self.norm_modules}
        for name, (_mod, _meth, _orig, fam, _n, _k, _parent) in self.entries.items():
            m = LAYER_RE.search(name)
            if not m:
                continue
            idx = int(m.group(1))
            if idx not in dec_layers:
                continue
            _, dec = dec_layers[idx]
            if getattr(dec, "layer_scale", False) or getattr(dec, "use_attn_reduce_scatter_for_moe", False):
                continue
            if fam in ("linear_attn.out_proj", "self_attn.o_proj"):
                if id(getattr(dec, "post_attention_layernorm", None)) in hooked_ids:
                    self.norm_c_deferred_layers.add(name)
            elif fam == "mlp.down_proj":
                nxt = dec_layers.get(idx + 1)
                if nxt is not None and id(getattr(nxt[1], "input_layernorm", None)) in hooked_ids:
                    self.norm_c_deferred_layers.add(name)

    def _install(self):
        # 1. Install fast Triton GemmaRMSNormChecked on all 129 GemmaRMSNorm layers (8x faster on prefill + free C/SRC guards!)
        if self.use_fast_norm and self.norm_modules:
            for _nname, nmod, w_p1, eps, emit_verified in self.norm_modules:
                orig_nfwd = nmod.forward
                def wrapped_norm(x, residual=None, _orig=orig_nfwd, _wp1=w_p1, _eps=eps, _emit=emit_verified):
                    if (
                        not torch.cuda.is_current_stream_capturing()
                        and x.ndim == 2
                        and x.dtype == torch.bfloat16
                        and x.stride(1) == 1
                        and (
                            residual is None
                            or (residual.ndim == 2 and residual.dtype == torch.bfloat16 and residual.stride(1) == 1)
                        )
                    ):
                        f = self.frame
                        if f is not None and f["layout"] is not None and self.official is not None:
                            in_bad_buf = None
                            pnc = f.get("pending_norm_c")
                            if pnc is not None and pnc[0] == x.data_ptr():
                                c_recs = pnc[1]
                                c_slot = c_recs[0]["step_slot"]
                                in_bad_buf = self.official.pool.step_summaries[c_slot : c_slot + 1]
                                for r in c_recs:
                                    r["deferred_c_slot"] = c_slot
                                    r["deferred_c_checked"] = True
                                f["pending_norm_c"] = None
                            out_bad_buf = (
                                self.official.pool.step_summaries[
                                    self.official.norm_out_bad_slot : self.official.norm_out_bad_slot + 1
                                ]
                                if _emit
                                else None
                            )
                            res = gemma_rms_norm_checked(
                                x, residual, _wp1, _eps, in_bad_buf=in_bad_buf, out_bad_buf=out_bad_buf,
                            )
                            if _emit:
                                f["verified_finite_ptr"] = (res[0] if residual is not None else res).data_ptr()
                            return res
                        return gemma_rms_norm_checked(x, residual, _wp1, _eps, in_bad_buf=None, out_bad_buf=None)
                    return _orig(x, residual)
                self.hooks.enter_context(patch.object(nmod, "forward", wrapped_norm))

        # Collect ALL Fp8LinearMethod instances across all 256 linear layers (even non-selected ones in mlp/native_opt mode!)
        by_method = {}
        for name, (mod, method, orig_apply, fam, n, k) in self.all_linear_entries.items():
            entry = by_method.setdefault(id(method), (method, orig_apply, {}, {}))
            entry[3][id(mod)] = (n, k)

        if self.mode == "native_opt":
            if self.use_split_native:
                for method, orig_apply, _owners, all_shapes in by_method.values():
                    def native_only_apply(layer, x, bias=None, _orig=orig_apply, _shapes=all_shapes):
                        return _apply_native_fast(_orig, layer, x, bias=bias, shape_nk=_shapes.get(id(layer)))
                    self.hooks.enter_context(patch.object(method, "apply", native_only_apply))
            return

        original_exec = self.runner.execute_model
        original_fwd = self.runner._model_forward

        @functools.wraps(original_fwd)
        def forward_model(*args, **kwargs):
            self._pre(args, kwargs)
            return original_fwd(*args, **kwargs)

        @functools.wraps(original_exec)
        def execute(*args, **kwargs):
            sched = kwargs.get("scheduler_output", args[0] if args else None)
            if self.frame is not None:
                raise RuntimeError("Concurrent execute_model unsupported")
            caller = threading.get_ident()
            if self.thread is None:
                self.thread = caller
            elif caller != self.thread:
                raise RuntimeError("Worker thread changed")
            self.rows.finished(getattr(sched, "finished_req_ids", ()) or ())
            frame = {
                "sched": sched, "root_calls": 0, "layout": None, "pending": None,
                "launched": set(), "completed": [], "step_slot": 0,
                "verified_finite_ptr": 0, "pending_norm_c": None,
            }
            self.frame = frame
            try:
                result = original_exec(*args, **kwargs)
                self._finish(frame)
                return result
            finally:
                self.frame = None
                if self.official is not None:
                    self.official.end_step()

        self.hooks.enter_context(patch.object(self.runner, "execute_model", execute))
        self.hooks.enter_context(patch.object(self.runner, "_model_forward", forward_model))

        for name, (mod, method, orig_apply, fam, n, k, parent) in self.entries.items():
            entry = by_method.setdefault(id(method), (method, orig_apply, {}, {}))
            entry[2][id(mod)] = (name, fam, n, k)
            entry[3][id(mod)] = (n, k)
            self._install_consumer_hook(name, mod, fam, parent)

        for method, orig_apply, owners, all_shapes in by_method.values():
            def apply(layer, x, bias=None, _orig=orig_apply, _owners=owners, _shapes=all_shapes):
                info = _owners.get(id(layer))
                f = self.frame
                if info is None or f is None or f["layout"] is None or bias is not None:
                    if self.use_split_native:
                        return _apply_native_fast(_orig, layer, x, bias=bias, shape_nk=_shapes.get(id(layer)))
                    return _orig(layer, x, bias=bias)
                name, fam, n, k = info
                layout = f["layout"]
                physical_rows = layout.outer_rows if isinstance(layout, MultiWindowLayout) else len(layout.slots)
                if f["root_calls"] != 1 or f["pending"] is not None or name in f["launched"] or tuple(x.shape) != (physical_rows, k):
                    self.reasons["unexpected_projection_or_duplicate"] += 1
                    if self.use_split_native:
                        return _apply_native_fast(_orig, layer, x, bias=bias, shape_nk=(n, k))
                    return _orig(layer, x, bias=bias)
                f["launched"].add(name)
                if self.mode == "observe":
                    y = _apply_native_fast(_orig, layer, x, bias=bias, shape_nk=(n, k)) if self.use_split_native else _orig(layer, x, bias=bias)
                    f["pending"] = {"served": y, "name": name, "receipts": []}
                    return y
                skip_src = (
                    fam in ("mlp.down_proj", "mlp.gate_up_proj", "linear_attn.in_proj_qkvz", "self_attn.qkv_proj")
                    and x.data_ptr() == f.get("verified_finite_ptr", 0)
                )
                allow_norm_c = name in self.norm_c_deferred_layers
                if isinstance(layout, MultiWindowLayout):
                    def _nat(rest):
                        return _apply_native_fast(_orig, layer, rest, bias=None, shape_nk=(n, k)) if self.use_split_native else _orig(layer, rest, bias=None)
                    pending = self._serve_multi_window(
                        layout, name, n, x, f, _nat,
                        skip_src=skip_src, allow_defer_norm_c=allow_norm_c,
                    )
                    if pending is None:
                        return _apply_native_fast(_orig, layer, x, bias=bias, shape_nk=(n, k)) if self.use_split_native else _orig(layer, x, bias=bias)
                    f["pending"] = pending
                    return pending["served"]
                slot = f["step_slot"]
                if slot >= self.official.norm_out_bad_slot:
                    self.reasons["step_slot_exhausted"] += 1
                    return _apply_native_fast(_orig, layer, x, bias=bias, shape_nk=(n, k)) if self.use_split_native else _orig(layer, x, bias=bias)
                f["step_slot"] = slot + 1
                receipt = self.official.launch(
                    name, x, layout, slot,
                    allow_defer_c=True, allow_defer_norm_c=allow_norm_c, check_src=(not skip_src),
                )
                if receipt is None:
                    return _apply_native_fast(_orig, layer, x, bias=bias, shape_nk=(n, k)) if self.use_split_native else _orig(layer, x, bias=bias)
                f["pending"] = {"served": receipt["served"], "name": name, "receipts": [receipt], "single": receipt}
                return receipt["served"]

            self.hooks.enter_context(patch.object(method, "apply", apply))

    def _serve_multi_window(
        self,
        layout: MultiWindowLayout,
        name: str,
        n: int,
        x: torch.Tensor,
        frame: dict,
        native,
        *,
        skip_src: bool = False,
        allow_defer_norm_c: bool = False,
    ):
        """Zero-copy multi-window launcher: Pearl writes directly into slices of one pre-allocated output tensor."""
        m = x.shape[0]
        merged = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        receipts = []
        witnesses = []
        covered_ranges = []
        for win in layout.windows:
            lo, hi = win.start, win.start + win.window
            slot = frame["step_slot"]
            if slot >= self.official.norm_out_bad_slot:
                self.reasons["step_slot_exhausted"] += 1
                continue
            frame["step_slot"] = slot + 1
            out_slice = merged.narrow(0, lo, win.window)
            rec = self.official.launch(
                name, x.narrow(0, lo, win.window), win, slot,
                allow_defer_c=True, allow_defer_norm_c=allow_defer_norm_c,
                check_src=(not skip_src), c_out=out_slice,
            )
            if rec is None:
                continue
            central = rec["served"]
            selected = set(rec.get("checked_model_rows", ()))
            tile = rec.get("hit_tile")
            if tile is not None and (rec["allowed"] & (1 << tile)):
                selected.update(range(tile * TILE, (tile + 1) * TILE))
            if selected:
                local = torch.tensor(sorted(selected), device=central.device, dtype=torch.long)
                witnesses.append((local + lo, central.index_select(0, local)))
            receipts.append(rec)
            covered_ranges.append((lo, hi))

        if not receipts:
            return None

        ext_ranges = []
        cursor = 0
        for lo, hi in covered_ranges:
            if lo > cursor:
                ext_ranges.append((cursor, lo))
            cursor = hi
        if cursor < m:
            ext_ranges.append((cursor, m))

        if ext_ranges:
            if len(ext_ranges) == 1:
                a, b = ext_ranges[0]
                merged[a:b].copy_(native(x[a:b]))
            else:
                ext_out = native(torch.cat([x[a:b] for a, b in ext_ranges], dim=0))
                pos = 0
                for a, b in ext_ranges:
                    ln = b - a
                    merged[a:b].copy_(ext_out[pos : pos + ln])
                    pos += ln

        for rec in receipts:
            rec.pop("served", None)
        return {"served": merged, "name": name, "receipts": receipts, "witnesses": witnesses}

    def _install_consumer_hook(self, name, mod, fam, parent):
        if fam == "mlp.gate_up_proj":
            act_fn = parent.act_fn
            if self.mode == "joint" and self.use_fused_swiglu:
                orig_act_fwd = act_fn.forward
                def wrapped_act_fwd(x_in, _orig=orig_act_fwd, _name=name):
                    f = self.frame
                    if f is not None and f["pending"] is not None and f["pending"]["name"] == _name:
                        pend = f["pending"]
                        single = pend.get("single")
                        y = pend["served"]
                        if x_in.shape != y.shape or x_in.dtype != y.dtype or x_in.data_ptr() != y.data_ptr():
                            raise ArithmeticError(f"{_name}: SwiGLU did not receive exact Pearl tensor")
                        out_bad_slice = self.official.pool.step_summaries[
                            self.official.norm_out_bad_slot : self.official.norm_out_bad_slot + 1
                        ]
                        if single is not None and single.get("defer_c_kind") == "swiglu":
                            ws = single["ws"]
                            if single.get("pipelined"):
                                slot = single["step_slot"]
                                sum_slice = self.official.pool.step_summaries[slot : slot + 1]
                                act_out, _, _ = silu_and_mul_checked(
                                    x_in, any_bad_buf=sum_slice, out_bad_buf=out_bad_slice,
                                    record_bad_rows=False, zero_any_bad=False,
                                )
                                single["deferred_c_slot"] = slot
                                single["deferred_c_checked"] = True
                                f["verified_finite_ptr"] = act_out.data_ptr()
                            else:
                                act_out, bad_rows, any_bad = silu_and_mul_checked(
                                    x_in, bad_row_buf=ws.c_bad_rows, any_bad_buf=ws.c_any_bad,
                                    out_bad_buf=out_bad_slice,
                                    record_bad_rows=True, zero_any_bad=True,
                                )
                                if int(any_bad.item()) != 0:
                                    bad_idx = bad_rows.nonzero(as_tuple=True)[0]
                                    rep_c = single["native_fn"](single["flat_input"].index_select(0, bad_idx))
                                    rep_act = _orig(rep_c)
                                    act_out.index_copy_(0, bad_idx, rep_act)
                                    for t in {int(r) // TILE for r in bad_idx.cpu().tolist()}:
                                        single["mask"] &= ~(1 << t)
                                        single["allowed"] &= ~(1 << t)
                                    single["repaired"] += int(bad_idx.numel())
                                single["deferred_c_checked"] = True
                                f["verified_finite_ptr"] = act_out.data_ptr()
                            single["flat_input"] = None
                            single["native_fn"] = None
                            single["ws"] = None
                            single["consumed"] = True
                            single.pop("served", None)
                            f["pending"] = None
                            f["completed"].append(single)
                            return act_out
                        else:
                            self._mark_consumed(_name, x_in)
                            # Multi-window (or non-deferred) SwiGLU: checks BOTH gate_up C (bit 1) AND down_proj A (bit 2)!
                            if pend["receipts"]:
                                s_idx = pend["receipts"][0]["step_slot"]
                                act_out, _, _ = silu_and_mul_checked(
                                    x_in,
                                    any_bad_buf=self.official.pool.step_summaries[s_idx : s_idx + 1],
                                    out_bad_buf=out_bad_slice,
                                    record_bad_rows=False, zero_any_bad=False,
                                )
                                for rec in pend["receipts"]:
                                    if rec.get("defer_c_kind") == "swiglu":
                                        rec["deferred_c_slot"] = s_idx
                                        rec["deferred_c_checked"] = True
                                f["verified_finite_ptr"] = act_out.data_ptr()
                                return act_out
                    return _orig(x_in)
                self.hooks.enter_context(patch.object(act_fn, "forward", wrapped_act_fwd))
            else:
                def on_act(_m, args, _name=name):
                    self._mark_consumed(_name, args[0])
                self.hooks.callback(act_fn.register_forward_pre_hook(on_act).remove)
        elif fam in ("mlp.down_proj", "linear_attn.out_proj", "self_attn.o_proj"):
            def on_parent_out(_m, _args, output, _name=name):
                self._mark_consumed(_name, output)
            self.hooks.callback(parent.register_forward_hook(on_parent_out).remove)
        elif fam == "linear_attn.in_proj_qkvz":
            def on_qkvz_out(_m, _args, output, _name=name):
                tensor = output[0] if isinstance(output, tuple) else output
                self._mark_consumed(_name, tensor)
            self.hooks.callback(mod.register_forward_hook(on_qkvz_out).remove)
        elif fam == "self_attn.qkv_proj":
            orig_proj = parent._project_qkv_gate
            def wrapped_proj(qkv, positions, _orig=orig_proj, _name=name):
                self._mark_consumed(_name, qkv)
                return _orig(qkv, positions)
            self.hooks.enter_context(patch.object(parent, "_project_qkv_gate", wrapped_proj))

    def _mark_consumed(self, name, actual):
        f = self.frame
        if f is None or f["pending"] is None or f["pending"]["name"] != name:
            return
        pend = f["pending"]
        y = pend["served"]
        if actual.shape != y.shape or actual.dtype != y.dtype or actual.data_ptr() != y.data_ptr():
            raise ArithmeticError(f"{name}: downstream consumer did not receive exact Pearl tensor")
        for positions, expected in pend.get("witnesses", ()):
            observed = actual.index_select(0, positions)
            if not torch.equal(observed.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)):
                raise ArithmeticError(f"{name}: multi-window witness row changed before consumer")
        norm_c_recs = [rec for rec in pend["receipts"] if rec.get("defer_c_kind") == "norm"]
        if norm_c_recs:
            if f.get("pending_norm_c") is not None:
                raise ArithmeticError(f"{name}: previous pending norm C guard was never consumed")
            f["pending_norm_c"] = (y.data_ptr(), norm_c_recs)
        for rec in pend["receipts"]:
            rec["consumed"] = True
            rec.pop("served", None)
            f["completed"].append(rec)
        f["pending"] = None

    def _pre(self, args, kwargs):
        f = self.frame
        if f is None:
            self.reasons["outside_real_execute"] += 1
            return
        f["root_calls"] += 1
        f["layout"] = None
        if f["root_calls"] != 1 or torch.cuda.is_current_stream_capturing():
            self.reasons["multiple_real_forwards_or_capture"] += 1
            return
        ids = kwargs.get("input_ids", args[0] if args else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        embeddings = kwargs.get("inputs_embeds") is not None
        self.clock["physical_model_forwards"] += 1
        if f["sched"] is None:
            self.reasons["no_scheduler_metadata"] += 1
            return
        layout = _observe_any_batch(
            self.rows, f["sched"], self.runner.input_batch, self.runner.requests,
            ids, positions, has_embeds=embeddings,
        )
        n_sched = int(getattr(f["sched"], "total_num_scheduled_tokens", 0) or 0)
        self.physical_rows[(str(n_sched), layout.reason)] += 1
        if layout.reason not in ("pure_prefill", "verified_mixed"):
            return
        self.clock["pure_prefill_forwards" if layout.reason == "pure_prefill" else "verified_mixed_forwards"] += 1
        if len(layout.slots) in LEGAL_M and layout.tiles(TILE):
            f["layout"] = layout
            self.clock[f"full_matrix_m{len(layout.slots)}_forwards"] += 1
        else:
            mw = plan_multi_windows(layout)
            f["layout"] = mw
            if mw is not None:
                self.clock[f"multi_window_{len(mw.windows)}w_forwards"] += 1
                for w in mw.windows:
                    self.clock[f"subchunk_m{w.window}_windows"] += 1
        if f["layout"] is None:
            self.reasons["nonstandard_or_no_fresh_tile"] += 1
        elif self.official is not None:
            max_m = f["layout"].outer_rows if isinstance(f["layout"], MultiWindowLayout) else len(f["layout"].slots)
            self.official.begin_step(max_m=max_m)

    def _finish(self, f):
        try:
            if f["pending"] is not None:
                raise ArithmeticError(f"Launched projection {f['pending']['name']} lacked downstream consumer")
            if f.get("pending_norm_c") is not None:
                raise ArithmeticError("Pending norm deferred C guard was never consumed")
            if not f["completed"]:
                return
            self.clock["consumed_projections"] += len(f["completed"])
            if self.official:
                self.official.finalize_step(f["completed"])
        finally:
            if self.official:
                self.official.end_step()

    def prewarm_b(self, warmup_jit=True, jit_ms=(1024, 2048, 4096)):
        if self.official is not None:
            return self.official.prewarm_b(warmup_jit=warmup_jit, jit_ms=jit_ms)
        if self.use_fast_norm and warmup_jit:
            t0 = time.monotonic()
            dev = torch.device("cuda", 0)
            dx = torch.randn((1024, 5120), dtype=torch.bfloat16, device=dev)
            dr = torch.randn((1024, 5120), dtype=torch.bfloat16, device=dev)
            dw = torch.ones(5120, dtype=torch.float32, device=dev)
            gemma_rms_norm_checked(dx, None, dw, 1e-6)
            gemma_rms_norm_checked(dx, dr, dw, 1e-6)
            torch.cuda.current_stream(0).synchronize()
            del dx, dr, dw
            return {"prepared": 0, "norm_jit_s": round(time.monotonic() - t0, 3)}
        return {"prepared": 0}

    def report(self):
        return {
            "mode": self.mode,
            "architecture": type(self.model).__name__,
            "cudagraph_mode": str(self.config.compilation_config.cudagraph_mode),
            "max_num_batched_tokens": int(self.config.scheduler_config.max_num_batched_tokens),
            "selected_projection_count": len(self.entries),
            "selected_families": sorted({v[3] for v in self.entries.values()}),
            "fast_norms_hooked": len(self.norm_modules),
            "norm_c_deferred_layers": len(self.norm_c_deferred_layers),
            "split_native_enabled": self.use_split_native,
            "cpu_decode_reject": {"enabled": self.rows.fast_decode_reject, **dict(self.rows.decode_stats)},
            "physical_forward_counts": {f"{r}/{w}": c for (r, w), c in self.physical_rows.items()},
            "counters": dict(self.clock),
            "declined": dict(self.reasons + self.rows.reasons),
            "official": self.official.report() if self.official else None,
        }

    def close(self):
        if self.frame is not None:
            raise RuntimeError("Deactivate after execute_model finishes")
        if self.official is not None:
            self.official.win_handover.flush()
        try:
            return self.report()
        finally:
            self.hooks.close()


class OptPearlWorkerExtension:
    def pearl_opt_activate(self, **kwargs):
        if getattr(self, "_pearl_opt_adapter", None) is not None:
            raise RuntimeError("OptPearlAdapter is already active")
        adapter = _OptAdapter(self, **kwargs)
        self._pearl_opt_adapter = adapter
        return adapter.report()

    def pearl_opt_prewarm_b(self, warmup_jit=True, jit_ms=(1024, 2048, 4096)):
        adapter = getattr(self, "_pearl_opt_adapter", None)
        if adapter is None:
            raise RuntimeError("OptPearlAdapter is not active")
        return adapter.prewarm_b(warmup_jit=warmup_jit, jit_ms=tuple(jit_ms))

    def pearl_opt_stats(self):
        adapter = getattr(self, "_pearl_opt_adapter", None)
        return adapter.report() if adapter is not None else {"active": False}

    def pearl_opt_deactivate(self):
        adapter = getattr(self, "_pearl_opt_adapter", None)
        if adapter is None:
            return {"active": False}
        res = adapter.close()
        del self._pearl_opt_adapter
        return res
