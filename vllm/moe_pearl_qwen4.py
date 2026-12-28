#!/usr/bin/env python3
"""Optimized Pearl V4 routed-MoE (w13) dual-mining engine for Qwen4-35B-A3B-FP8 on GB10 (SM121).

Design invariants:
1. Strict compute reuse: replaces only w13 (gate_proj + up_proj, E=256, n_e=1024, K=2048) with
   Pearl's `grouped_mixed_gemm` (tile 4x64, V4 consensus) and feeds its exact BF16 output through
   a fused Triton `silu_mul_ue8m0_quant_scatter_checked` kernel directly into vLLM's fast
   DeepGemm `w2` (`m_grouped_fp8_gemm_nt_contiguous`). Zero duplicate GEMMs.
2. Zero slow Triton fallback: keeps `w2` on DeepGemm (`~2.0 ms/layer` vs Triton's `~12 ms/layer`)
   and keeps decode (`M < moe_min_m` or CUDA-graph capture) on the untouched native path.
3. SM121 hash determinism: enforces `TensorHashConfig(sync_loads=True)` for routing/offset roots
   (`HR || HO`) and relies on GB10 autotuned `sync_loads=True` for `tensor_hash_plus_stats`.
4. Memory-bounded CompactB: retains ONLY `b_prime` (512 MiB) + `b_peel` (32 MiB) + `inv_alpha_b`
   (1 MiB) + tiny noise/key buffers = 545.13 MiB per mined MoE layer, reusing a single temporary
   prep scratch across layers on ancestor rotation (`~26.6 ms/layer`, freed right after).
5. Zero per-layer sync + guaranteed winner capture: each active MoE layer in a step writes its
   unpermuted committed A planes (`codes`, `scales`) and routing (`tokens`, `m_indptr`, `commitments`)
   directly into its own reusable per-step ring slot (`~10.13 MiB` at M=4096), paired with a
   dedicated payload-less `HitSignal` checked once at `finalize_step()`.
"""

from collections import Counter
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from async_b_staging import BackgroundWinHandover, detect_b_prep_backend
from runtime_guards import DeviceCircuitBreaker, is_oom_error

GIB = 1 << 30
MOE_FAMILY = "mlp.experts.w13"
MOE_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")


def moe_freeze_slot_enabled() -> bool:
    """Return True unless PEARL_MOE_FREEZE_SLOT explicitly disables ping-pong + freeze slot."""
    raw = os.environ.get("PEARL_MOE_FREEZE_SLOT", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


# =============================================================================
# Fused Triton Kernels (SM121 / GB10 optimized)
# =============================================================================

@triton.jit
def _dequant_fp8_ue8m0_kernel(
    w_ptr,      # fp8_e4m3fn [E*N_e, K] contiguous
    s_ptr,      # int32 [E, N_e, K//512] packed 4x UE8M0 bytes
    out_ptr,    # bf16 [E*N_e, K] contiguous
    N_total,
    N_E: tl.constexpr,
    K: tl.constexpr,
    SK: tl.constexpr,
    stride_se,
    stride_sn,
    stride_sp,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rows < N_total
    e = (rows // N_E).to(tl.int64)
    n_loc = (rows % N_E).to(tl.int64)
    r64 = rows.to(tl.int64)
    offs_blk = tl.arange(0, 128)
    for kp in tl.static_range(0, SK // 4):
        packed = tl.load(
            s_ptr + e * stride_se + n_loc * stride_sn + kp * stride_sp,
            mask=mask_n,
            other=0,
        )
        for j in tl.static_range(0, 4):
            kb = kp * 4 + j
            s_byte = (packed >> (j * 8)) & 0xFF
            sc = (s_byte << 23).to(tl.float32, bitcast=True)
            w = tl.load(
                w_ptr + r64[:, None] * K + kb * 128 + offs_blk[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            tl.store(
                out_ptr + r64[:, None] * K + kb * 128 + offs_blk[None, :],
                (w * sc[:, None]).to(tl.bfloat16),
                mask=mask_n[:, None],
                eviction_policy="evict_first",
            )


@triton.jit
def _dequant_fp8_blk128_f32_kernel(
    w_ptr,      # fp8_e4m3fn [N_total, K]
    s_ptr,      # float32 [N_total//128, K//128]
    out_ptr,    # bf16 [N_total, K]
    N_total,
    K: tl.constexpr,
    SK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rows < N_total
    s_row = (rows // 128).to(tl.int64)
    r64 = rows.to(tl.int64)
    offs_blk = tl.arange(0, 128)
    for kb in tl.static_range(0, SK):
        sc = tl.load(s_ptr + s_row * SK + kb, mask=mask_n, other=0.0)
        w = tl.load(
            w_ptr + r64[:, None] * K + kb * 128 + offs_blk[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        tl.store(
            out_ptr + r64[:, None] * K + kb * 128 + offs_blk[None, :],
            (w * sc[:, None]).to(tl.bfloat16),
            mask=mask_n[:, None],
            eviction_policy="evict_first",
        )


def fast_dequant_w13_to_bf16(
    w13: torch.Tensor, w13_scale: torch.Tensor, out_bf16: torch.Tensor | None = None
) -> torch.Tensor:
    """Dequantize DeepGemm packed-UE8M0 (`int32`) or raw block-128 (`float32`) w13 into `(E*N_e, K)` BF16."""
    e, n_e, k = map(int, w13.shape)
    nt = e * n_e
    if out_bf16 is None:
        out_bf16 = torch.empty((nt, k), dtype=torch.bfloat16, device=w13.device)
    grid = (triton.cdiv(nt, 4),)
    if w13_scale.dtype == torch.int32 and w13_scale.ndim == 3 and w13_scale.shape == (e, n_e, k // 512):
        _dequant_fp8_ue8m0_kernel[grid](
            w13.contiguous().view(nt, k),
            w13_scale,
            out_bf16,
            nt,
            N_E=n_e,
            K=k,
            SK=k // 128,
            stride_se=w13_scale.stride(0),
            stride_sn=w13_scale.stride(1),
            stride_sp=w13_scale.stride(2),
            BLOCK_N=4,
            num_warps=4,
        )
        return out_bf16
    if w13_scale.dtype in (torch.float32, torch.bfloat16, torch.float16) and w13_scale.shape == (e, n_e // 128, k // 128):
        s_f32 = w13_scale.float().contiguous()
        _dequant_fp8_blk128_f32_kernel[grid](
            w13.contiguous().view(nt, k),
            s_f32.view(nt // 128, k // 128),
            out_bf16,
            nt,
            K=k,
            SK=k // 128,
            BLOCK_N=4,
            num_warps=4,
        )
        return out_bf16
    raise ValueError(
        f"Unsupported w13_scale layout: shape={tuple(w13_scale.shape)} dtype={w13_scale.dtype} "
        f"for w13={tuple(w13.shape)}"
    )


@triton.jit
def _fused_gather_a_checked_kernel(
    ap_ptr,          # int32 [M, K//4] (evict_last so 8 MiB stays hot in L2!)
    peel_ptr,        # int32 [M, 32] (64 bf16)
    alpha_ptr,       # uint16 [M] (bf16 raw bits)
    rows_ptr,        # int32 [cum_m]
    ap_out_ptr,      # int32 [cum_m, K//4] (streaming evict_first write)
    peel_out_ptr,    # int32 [cum_m, 32]
    alpha_out_ptr,   # uint16 [cum_m]
    any_bad_ptr,     # int32 [1]
    cum_m,
    K_I32: tl.constexpr,
    PEEL_I32: tl.constexpr,
    CHECK_ALPHA: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= cum_m:
        return
    src = tl.load(rows_ptr + pid).to(tl.int64)
    dst = pid.to(tl.int64)

    offs_k = tl.arange(0, K_I32)
    v_ap = tl.load(ap_ptr + src * K_I32 + offs_k, eviction_policy="evict_last")
    tl.store(ap_out_ptr + dst * K_I32 + offs_k, v_ap, eviction_policy="evict_first")

    offs_p = tl.arange(0, PEEL_I32)
    v_p = tl.load(peel_ptr + src * PEEL_I32 + offs_p, eviction_policy="evict_last")
    tl.store(peel_out_ptr + dst * PEEL_I32 + offs_p, v_p, eviction_policy="evict_first")

    v_a = tl.load(alpha_ptr + src, eviction_policy="evict_last")
    tl.store(alpha_out_ptr + dst, v_a, eviction_policy="evict_first")
    if CHECK_ALPHA:
        # BF16 NaN/Inf iff exponent bits (0x7F80) are all 1
        if (v_a.to(tl.int32) & 0x7F80) == 0x7F80:
            tl.atomic_or(any_bad_ptr, 2)


@triton.jit
def _build_aligned_start_kernel(
    m_indptr_ptr,       # int32 [E + 1]
    m_valid_ptr,        # int32 [E]
    aligned_start_ptr,  # int32 [E]
    total_aligned_ptr,  # int32 [1]
    E: tl.constexpr,
    E_PAD: tl.constexpr,  # next power of 2 >= E (256 for Qwen4)
    ALIGN: tl.constexpr,
):
    offs = tl.arange(0, E_PAD)
    mask = offs < E
    s0 = tl.load(m_indptr_ptr + offs, mask=mask, other=0)
    s1 = tl.load(m_indptr_ptr + offs + 1, mask=mask, other=0)
    cnt = tl.where(mask, s1 - s0, 0)
    tl.store(m_valid_ptr + offs, cnt, mask=mask)
    acnt = ((cnt + (ALIGN - 1)) // ALIGN) * ALIGN
    aend = tl.cumsum(acnt, axis=0)
    astart = aend - acnt
    tl.store(aligned_start_ptr + offs, astart, mask=mask)
    total = tl.sum(acnt, axis=0)
    tl.store(total_aligned_ptr, total)


@triton.jit
def _fill_m_indices_exact_kernel(
    aligned_start_ptr,  # int32 [E]
    m_valid_ptr,        # int32 [E]
    total_aligned_ptr,  # int32 [1]
    m_indices_ptr,      # int32 [M_sum]
    total_blocks,       # M_sum // ALIGN
    E: tl.constexpr,
    ALIGN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, ALIGN)
    if pid < E:
        cnt = tl.load(m_valid_ptr + pid)
        if cnt <= 0:
            return
        start = tl.load(aligned_start_ptr + pid)
        n_blk = (cnt + ALIGN - 1) // ALIGN
        for b in range(n_blk):
            tl.store(m_indices_ptr + start + b * ALIGN + offs, pid, eviction_policy="evict_first")
    else:
        # Tail clearer programs write -1 ONLY past total_aligned (never overwrites live blocks!)
        tail_idx = pid - E
        used_blocks = tl.load(total_aligned_ptr) // ALIGN
        blk = used_blocks + tail_idx
        stride = tl.num_programs(0) - E
        while blk < total_blocks:
            tl.store(m_indices_ptr + blk * ALIGN + offs, -1, eviction_policy="evict_first")
            blk += stride


@triton.jit
def _silu_mul_ue8m0_scatter_checked_kernel(
    c_ptr,              # bf16 [cum_m, 2*H]
    m_indptr_ptr,       # int32 [E + 1]
    aligned_start_ptr,  # int32 [E]
    slots_ptr,          # int32 [cum_m]
    expert_of_row_ptr,  # int32 [cum_m]
    a2q_ptr,            # fp8_e4m3fn [M_sum, H]
    a2q_scale_ptr,      # int32 [M_sum] (packed 4 UE8M0 bytes, stride 1 along M)
    inv_perm_ptr,       # int32 [cum_m]
    any_bad_ptr,        # int32 [1]
    cum_m,
    H: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    N_GROUPS: tl.constexpr,
    CHECK_FINITE: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= cum_m:
        return
    e = tl.load(expert_of_row_ptr + r)
    e_src0 = tl.load(m_indptr_ptr + e)
    e_dst0 = tl.load(aligned_start_ptr + e)
    dst_r = e_dst0 + (r - e_src0)

    slot = tl.load(slots_ptr + r)
    tl.store(inv_perm_ptr + slot, dst_r)

    r64 = r.to(tl.int64)
    d64 = dst_r.to(tl.int64)
    offs = tl.arange(0, H)
    gate_bf = tl.load(c_ptr + r64 * (2 * H) + offs, eviction_policy="evict_first")
    up_bf = tl.load(c_ptr + r64 * (2 * H) + H + offs, eviction_policy="evict_first")

    gate = gate_bf.to(tl.float32)
    up = up_bf.to(tl.float32)

    if CHECK_FINITE:
        bad_g = tl.sum((~(tl.abs(gate) < 3.4e38)).to(tl.int32), axis=0)
        bad_u = tl.sum((~(tl.abs(up) < 3.4e38)).to(tl.int32), axis=0)
        if (bad_g + bad_u) != 0:
            tl.atomic_or(any_bad_ptr, 1)

    glu = gate / (1.0 + tl.exp(-gate))
    y = (up * glu).to(tl.bfloat16).to(tl.float32)

    y_g = tl.reshape(y, (N_GROUPS, GROUP_SIZE))
    absmax = tl.max(tl.abs(y_g), axis=1)
    scale_raw = tl.maximum(absmax / 448.0, 1e-10)
    exponent = tl.ceil(tl.log2(scale_raw))
    scale = tl.math.exp2(exponent)
    y_q = tl.clamp(y_g / scale[:, None], -448.0, 448.0)
    tl.store(a2q_ptr + d64 * H + offs, tl.reshape(y_q, (H,)).to(a2q_ptr.dtype.element_ty))

    scale_byte = tl.clamp(exponent + 127.0, 0.0, 255.0).to(tl.int32)
    shifts = tl.arange(0, N_GROUPS) * 8
    packed = tl.sum(scale_byte << shifts, axis=0)
    tl.store(a2q_scale_ptr + d64, packed)


# =============================================================================
# Workspace Pool & Per-Slot Retained A-Side Ring (Zero Sync Winner Capture)
# =============================================================================

@dataclass
class _RetainedASlot:
    codes: torch.Tensor       # int8 [M, K]
    scales: torch.Tensor      # bf16 [M, K//8]
    tok_pad: torch.Tensor     # int32 [pad_r // 4] (first cum_m are canonical routing tokens)
    m_indptr: torch.Tensor    # int32 [E + 1]
    commitments: torch.Tensor # uint8 [64] (HR || HO)


@dataclass
class _MoeBucketWS:
    m_tok: int
    cum_m: int
    m_sum: int
    align: int
    roots: torch.Tensor
    root_codes: torch.Tensor
    root_scales: torch.Tensor
    a_keys: torch.Tensor
    stats: torch.Tensor
    alpha_a: torch.Tensor
    beta_a: torch.Tensor
    e1: torch.Tensor
    a_prime: torch.Tensor
    a_peel: torch.Tensor
    slot_arange: torch.Tensor
    r_roots: torch.Tensor
    o_roots: torch.Tensor
    off_pad: torch.Tensor
    ap_g: torch.Tensor
    apl_g: torch.Tensor
    aa_g: torch.Tensor
    c: torch.Tensor
    aligned_start: torch.Tensor
    total_aligned: torch.Tensor
    m_indices: torch.Tensor
    inv_perm: torch.Tensor
    a2q: torch.Tensor
    a2qs: torch.Tensor
    a2qs_1d: torch.Tensor
    mm2: torch.Tensor
    ring: list[_RetainedASlot]


class MoeWorkspacePool:
    def __init__(
        self,
        device: torch.device,
        experts: int,
        topk: int,
        n_e: int,
        k: int,
        max_slots: int = 96,
        *,
        single_freeze_slot: bool | None = None,
    ):
        from pearl_gemm import TensorHashConfig

        self.device = device
        self.experts = experts
        self.topk = topk
        self.n_e = n_e
        self.h_mid = n_e // 2
        self.k = k
        self.single_freeze_slot = moe_freeze_slot_enabled() if single_freeze_slot is None else bool(single_freeze_slot)
        self.th_cfg = TensorHashConfig(sync_loads=True)
        self.expert_arange = torch.arange(experts, device=device, dtype=torch.int32)
        self.step_pow_keys = torch.empty((max_slots, 32), dtype=torch.uint8, device=device)
        self.step_any_bad = torch.zeros((max_slots,), dtype=torch.int32, device=device)
        self.step_m_valid = torch.empty((max_slots, experts), dtype=torch.int32, device=device)
        # Tiny dedicated per-launch buffers (never aliased into main scratch slab)
        self._root_codes = torch.empty(32, dtype=torch.uint8, device=device)
        self._root_scales = torch.empty(32, dtype=torch.uint8, device=device)
        self._a_keys = torch.empty(96, dtype=torch.uint8, device=device)
        self._aligned_start = torch.empty((experts,), dtype=torch.int32, device=device)
        self._total_aligned = torch.empty((1,), dtype=torch.int32, device=device)
        raw_o = experts * 4
        pad_o = -(-raw_o // self.th_cfg.chunk_size) * self.th_cfg.chunk_size
        self._off_pad = torch.zeros(pad_o // 4, dtype=torch.int32, device=device)
        # Grow-only shared backing slabs reused across M={1024,2048,4096} and disjoint Phases A/B vs C (mm2)
        self._slab_main = torch.empty(0, dtype=torch.uint8, device=device)
        self._slab_a2q = torch.empty(0, dtype=torch.uint8, device=device)
        self._slab_a2qs = torch.empty(0, dtype=torch.int32, device=device)
        self._slot_arange = torch.empty(0, dtype=torch.int32, device=device)
        self._m_indices = torch.empty(0, dtype=torch.int32, device=device)
        self._inv_perm = torch.empty(0, dtype=torch.int32, device=device)
        self._buckets: dict[int, _MoeBucketWS] = {}
        self._rings: dict[int, list[_RetainedASlot]] = {}
        self._freeze_slots: dict[int, _RetainedASlot] = {}
        self._cfg_cache: dict[tuple, tuple] = {}

    @staticmethod
    def _align256(n: int) -> int:
        return (n + 255) & ~255

    @classmethod
    def _carve(cls, slab: torch.Tensor, off: int, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, int]:
        off = cls._align256(off)
        numel = 1
        for s in shape:
            numel *= s
        nbytes = numel * dtype.itemsize
        t = slab.narrow(0, off, nbytes).view(dtype).view(shape)
        return t, off + nbytes

    def configs_for(self, m_tok: int, committed_device):
        key = (m_tok, self.n_e, self.k, committed_device)
        got = self._cfg_cache.get(key)
        if got is not None:
            return got
        from pearl_gemm import GroupedMixedGemmConfig
        from vllm_miner import pipeline as vm_pipe
        from vllm_miner.mining_config import select_tile
        from vllm_miner.tuning import device_config_name

        pq_c, cm_c, pr_c, _ = vm_pipe._configs(
            device_config_name(self.device), m_tok, self.n_e, self.k, device=committed_device
        )
        tile = select_tile(self.n_e, self.k, device=committed_device)
        if tile is None:
            raise RuntimeError(f"No lottery tile for MoE shape (n_e={self.n_e}, k={self.k})")
        gcfg = GroupedMixedGemmConfig.auto(
            m_tok * self.topk,
            self.experts,
            n=self.n_e,
            device=self.device,
            ltile_rows=tile.rows,
            ltile_cols=tile.cols,
        )
        got = (pq_c, cm_c, pr_c, gcfg, tile)
        self._cfg_cache[key] = got
        return got

    def get_bucket(self, m_tok: int, cm_c) -> _MoeBucketWS:
        ws = self._buckets.get(m_tok)
        if ws is not None:
            return ws
        from pearl_gemm import R, tensor_hash_scratchpad_bytes, tensor_hash_workspace_bytes
        from vllm.model_executor.layers.fused_moe.deep_gemm_utils import compute_aligned_M_and_alignment
        from vllm.utils.deep_gemm import get_mk_alignment_for_contiguous_layout

        d = self.device
        cum_m = m_tok * self.topk
        align_base = get_mk_alignment_for_contiguous_layout()[0]
        m_sum, align = compute_aligned_M_and_alignment(m_tok, self.topk, self.experts, align_base, None)
        raw_r = cum_m * 4
        pad_r = -(-raw_r // self.th_cfg.chunk_size) * self.th_cfg.chunk_size
        raw_o = self.experts * 4
        pad_o = -(-raw_o // self.th_cfg.chunk_size) * self.th_cfg.chunk_size
        aligned_m4 = triton.cdiv(m_sum, 4) * 4

        roots_b = tensor_hash_workspace_bytes(m_tok, self.k, cm_c)
        r_roots_b = tensor_hash_scratchpad_bytes(pad_r, self.th_cfg)
        o_roots_b = tensor_hash_scratchpad_bytes(pad_o, self.th_cfg)
        stats_n = 2 * (m_tok * self.k // 512)

        # Phase A+B buffers are disjoint from each other and 100% dead before Phase C writes mm2.
        phase_ab_specs = (
            ((roots_b,), torch.uint8),
            ((r_roots_b,), torch.uint8),
            ((o_roots_b,), torch.uint8),
            ((stats_n,), torch.float32),
            ((m_tok,), torch.bfloat16),
            ((m_tok,), torch.bfloat16),
            ((m_tok, R), torch.float8_e4m3fn),
            ((m_tok, self.k), torch.float8_e4m3fn),
            ((m_tok, 2 * R), torch.bfloat16),
            ((cum_m, self.k), torch.float8_e4m3fn),
            ((cum_m, 2 * R), torch.bfloat16),
            ((cum_m,), torch.bfloat16),
            ((cum_m, self.n_e), torch.bfloat16),
        )
        phase_ab_bytes = 0
        for shape, dt in phase_ab_specs:
            numel = 1
            for s in shape:
                numel *= s
            phase_ab_bytes = self._align256(phase_ab_bytes) + numel * dt.itemsize
        mm2_bytes = m_sum * self.k * torch.bfloat16.itemsize
        need_main = self._align256(max(phase_ab_bytes, mm2_bytes))
        need_a2q = self._align256(m_sum * self.h_mid * torch.float8_e4m3fn.itemsize)

        grew = False
        if need_main > self._slab_main.numel():
            self._slab_main = torch.empty(need_main, dtype=torch.uint8, device=d)
            grew = True
        if need_a2q > self._slab_a2q.numel():
            self._slab_a2q = torch.empty(need_a2q, dtype=torch.uint8, device=d)
            grew = True
        if aligned_m4 > self._slab_a2qs.numel():
            self._slab_a2qs = torch.empty(aligned_m4, dtype=torch.int32, device=d)
            grew = True
        if cum_m > self._slot_arange.numel():
            self._slot_arange = torch.arange(cum_m, dtype=torch.int32, device=d)
            grew = True
        if m_sum > self._m_indices.numel():
            self._m_indices = torch.empty(m_sum, dtype=torch.int32, device=d)
            grew = True
        if cum_m > self._inv_perm.numel():
            self._inv_perm = torch.empty(cum_m, dtype=torch.int32, device=d)
            grew = True
        if grew:
            # Drop stale smaller bucket views so old storages can be reclaimed; retained rings stay intact.
            self._buckets.clear()

        off = 0
        roots, off = self._carve(self._slab_main, off, (roots_b,), torch.uint8)
        r_roots, off = self._carve(self._slab_main, off, (r_roots_b,), torch.uint8)
        o_roots, off = self._carve(self._slab_main, off, (o_roots_b,), torch.uint8)
        stats, off = self._carve(self._slab_main, off, (stats_n,), torch.float32)
        alpha_a, off = self._carve(self._slab_main, off, (m_tok,), torch.bfloat16)
        beta_a, off = self._carve(self._slab_main, off, (m_tok,), torch.bfloat16)
        e1, off = self._carve(self._slab_main, off, (m_tok, R), torch.float8_e4m3fn)
        a_prime, off = self._carve(self._slab_main, off, (m_tok, self.k), torch.float8_e4m3fn)
        a_peel, off = self._carve(self._slab_main, off, (m_tok, 2 * R), torch.bfloat16)
        ap_g, off = self._carve(self._slab_main, off, (cum_m, self.k), torch.float8_e4m3fn)
        apl_g, off = self._carve(self._slab_main, off, (cum_m, 2 * R), torch.bfloat16)
        aa_g, off = self._carve(self._slab_main, off, (cum_m,), torch.bfloat16)
        c, off = self._carve(self._slab_main, off, (cum_m, self.n_e), torch.bfloat16)
        mm2, _ = self._carve(self._slab_main, 0, (m_sum, self.k), torch.bfloat16)
        a2q, _ = self._carve(self._slab_a2q, 0, (m_sum, self.h_mid), torch.float8_e4m3fn)
        a2qs_base = self._slab_a2qs.narrow(0, 0, aligned_m4).view(1, aligned_m4)
        ring = self._rings.setdefault(m_tok, [])

        ws = _MoeBucketWS(
            m_tok=m_tok,
            cum_m=cum_m,
            m_sum=m_sum,
            align=align,
            roots=roots,
            root_codes=self._root_codes,
            root_scales=self._root_scales,
            a_keys=self._a_keys,
            stats=stats,
            alpha_a=alpha_a,
            beta_a=beta_a,
            e1=e1,
            a_prime=a_prime,
            a_peel=a_peel,
            slot_arange=self._slot_arange.narrow(0, 0, cum_m),
            r_roots=r_roots,
            o_roots=o_roots,
            off_pad=self._off_pad,
            ap_g=ap_g,
            apl_g=apl_g,
            aa_g=aa_g,
            c=c,
            aligned_start=self._aligned_start,
            total_aligned=self._total_aligned,
            m_indices=self._m_indices.narrow(0, 0, m_sum),
            inv_perm=self._inv_perm.narrow(0, 0, cum_m).view(m_tok, self.topk),
            a2q=a2q,
            a2qs=a2qs_base.T[:m_sum, :],
            a2qs_1d=a2qs_base.view(-1),
            mm2=mm2,
            ring=ring,
        )
        self._buckets[m_tok] = ws
        return ws

    def _alloc_retained_slot(self, m_tok: int, cum_m: int) -> _RetainedASlot:
        from pearl_gemm import pre_quant_output_shapes

        d = self.device
        cs, ss = pre_quant_output_shapes(m_tok, self.k)
        raw_r = cum_m * 4
        pad_r = -(-raw_r // self.th_cfg.chunk_size) * self.th_cfg.chunk_size
        return _RetainedASlot(
            codes=torch.empty(cs, dtype=torch.int8, device=d),
            scales=torch.empty(ss, dtype=torch.bfloat16, device=d),
            tok_pad=torch.zeros(pad_r // 4, dtype=torch.int32, device=d),
            m_indptr=torch.zeros(self.experts + 1, dtype=torch.int32, device=d),
            commitments=torch.empty(64, dtype=torch.uint8, device=d),
        )

    def get_ring_slot(self, ws: _MoeBucketWS, ring_idx: int) -> _RetainedASlot:
        while len(ws.ring) <= ring_idx:
            ws.ring.append(self._alloc_retained_slot(ws.m_tok, ws.cum_m))
        return ws.ring[ring_idx]

    def get_freeze_slot(self, m_tok: int, cum_m: int) -> _RetainedASlot:
        sl = self._freeze_slots.get(m_tok)
        if sl is None:
            sl = self._alloc_retained_slot(m_tok, cum_m)
            self._freeze_slots[m_tok] = sl
        return sl

    @staticmethod
    def copy_slot_into(src: _RetainedASlot, dst: _RetainedASlot) -> _RetainedASlot:
        dst.codes.copy_(src.codes)
        dst.scales.copy_(src.scales)
        dst.tok_pad.copy_(src.tok_pad)
        dst.m_indptr.copy_(src.m_indptr)
        dst.commitments.copy_(src.commitments)
        return dst

    @staticmethod
    def clone_slot_cpu(src: _RetainedASlot) -> _RetainedASlot:
        return _RetainedASlot(
            codes=src.codes.cpu().clone(),
            scales=src.scales.cpu().clone(),
            tok_pad=src.tok_pad.cpu().clone(),
            m_indptr=src.m_indptr.cpu().clone(),
            commitments=src.commitments.cpu().clone(),
        )

    def reset_step(self, n_slots: int | None = None):
        if n_slots is None:
            self.step_any_bad.zero_()
        elif n_slots > 0:
            self.step_any_bad[:n_slots].zero_()

    def bytes_allocated(self) -> int:
        seen_storages: set[int] = set()
        total = 0

        def _acc(t: torch.Tensor):
            nonlocal total
            st = t.untyped_storage()
            nb = st.nbytes()
            if nb <= 0:
                return
            ptr = st.data_ptr()
            if ptr not in seen_storages:
                seen_storages.add(ptr)
                total += nb

        for t in (
            self.step_pow_keys,
            self.step_any_bad,
            self.step_m_valid,
            self.expert_arange,
            self._root_codes,
            self._root_scales,
            self._a_keys,
            self._aligned_start,
            self._total_aligned,
            self._off_pad,
            self._slab_main,
            self._slab_a2q,
            self._slab_a2qs,
            self._slot_arange,
            self._m_indices,
            self._inv_perm,
        ):
            _acc(t)
        for ring in self._rings.values():
            for sl in ring:
                for t in (sl.codes, sl.scales, sl.tok_pad, sl.m_indptr, sl.commitments):
                    _acc(t)
        for sl in self._freeze_slots.values():
            for t in (sl.codes, sl.scales, sl.tok_pad, sl.m_indptr, sl.commitments):
                _acc(t)
        return total

    def clear(self):
        self._buckets.clear()
        self._rings.clear()
        self._freeze_slots.clear()
        self._cfg_cache.clear()
        d = self.device
        self._slab_main = torch.empty(0, dtype=torch.uint8, device=d)
        self._slab_a2q = torch.empty(0, dtype=torch.uint8, device=d)
        self._slab_a2qs = torch.empty(0, dtype=torch.int32, device=d)
        self._slot_arange = torch.empty(0, dtype=torch.int32, device=d)
        self._m_indices = torch.empty(0, dtype=torch.int32, device=d)
        self._inv_perm = torch.empty(0, dtype=torch.int32, device=d)


# =============================================================================
# CompactB for Routed MoE w13 (545.13 MiB/layer resident; shared temp prep)
# =============================================================================

@dataclass(frozen=True)
class MoeBAnchor:
    ancestor: bytes
    key_b: bytes
    seed_b: bytes
    p_b: bytes
    leaf: int


def _get_scale_attr(mod, prefix: str) -> torch.Tensor | None:
    for suffix in ("_weight_scale_inv", "_weight_scale"):
        t = getattr(mod, f"{prefix}{suffix}", None)
        if isinstance(t, torch.Tensor):
            return t
    return None


class MoeCompactLayer:
    """Retains only (b_prime, b_peel, inv_alpha_b, f1_hl, f2, keys) for one routed MoE w13."""

    def __init__(self, name: str, layer_idx: int, mod, hook_mod, orig_apply, experts: int, topk: int, n_e: int, k: int):
        from vllm_miner import state as vm_state

        self.layer_name = name
        self.layer_idx = layer_idx
        self.layer_id = next(vm_state._NEXT_LAYER_ID)
        self.mod = mod
        self.hook_mod = hook_mod
        self.orig_apply = orig_apply
        self.experts = experts
        self.topk = topk
        self.n_e = n_e
        self.n_stacked = experts * n_e
        self.k = k
        self.anchor: MoeBAnchor | None = None
        self.ctx = None
        self.bytes_retained = 0

    def release(self):
        self.ctx = None
        self.anchor = None
        self.bytes_retained = 0

    def needs_rebuild(self, job) -> bool:
        return self.ctx is None or self.anchor is None or not job.keeps_ancestor(self.anchor.ancestor)

    def refresh_same_ancestor(self, job) -> bool:
        if self.ctx is None or self.anchor is None or not job.keeps_ancestor(self.anchor.ancestor):
            return False
        if self.ctx.job == job:
            return True
        from vllm_miner.mining_config import commitment_keys_for, threshold_bytes_for

        key_a, key_b = commitment_keys_for(job, self.anchor.ancestor)
        if key_b != self.anchor.key_b:
            raise ValueError(f"{self.layer_name}: reusable B ancestor disagrees with original key_b")
        dev = self.ctx.b_prime.device
        target = threshold_bytes_for(job, self.k, self.n_e, device=self.ctx.config.device)
        # Update 32-byte key_a_dev & threshold_dev cleanly (new small tensors keep pending ops safe)
        self.ctx = SimpleNamespace(
            **(
                vars(self.ctx)
                | {
                    "job": job,
                    "key_a": bytes(key_a),
                    "key_a_dev": torch.tensor(list(key_a), dtype=torch.uint8, device=dev),
                    "threshold_dev": torch.tensor(list(target), dtype=torch.uint8, device=dev),
                }
            )
        )
        return True

    def build_with_scratch(self, job, bf16_buf: torch.Tensor, b_codes: torch.Tensor, b_scales: torch.Tensor, buffers):
        from pearl_gemm import pre_quant
        from vllm_miner import job_prep, state as vm_state

        w13 = self.mod.w13_weight
        w13_s = _get_scale_attr(self.mod, "w13")
        if w13_s is None:
            raise RuntimeError(f"{self.layer_name}: missing w13 weight scale tensor")
        fast_dequant_w13_to_bf16(w13, w13_s, bf16_buf)
        pre_quant(bf16_buf, b_codes, b_scales)

        scratch = vm_state.LayerState(
            experts=self.experts,
            top_k=self.topk,
            layer_name=self.layer_name,
            layer_id=self.layer_id,
            weight=b_codes,
            weight_scale=b_scales,
            weight_cpu=torch.empty(0, dtype=torch.int8),
            weight_scale_cpu=torch.empty(0, dtype=torch.bfloat16),
            n=self.n_stacked,
            k=self.k,
            mineable=True,
            buffers=buffers,
            w_fp8=None,
            w_fp8_scale=None,
        )
        initial = job_prep.prepare_layer(scratch, job)
        if initial is None or initial.job != job:
            raise RuntimeError(f"{self.layer_name}: prepare_layer did not publish job")
        bp = initial.b_proof
        anchor = MoeBAnchor(
            ancestor=bytes(bp.ancestor_header),
            key_b=bytes(bp.key_b),
            seed_b=bytes(bp.seed_b),
            p_b=bytes(bp.p_b),
            leaf=int(bp.commit_leaf),
        )
        # Copy out into layer-owned immutable CompactB tensors so `buffers` can be reused across all layers!
        prev = self.ctx
        if prev is not None and prev.b_prime.shape == initial.b_prime.shape:
            prev.b_prime.copy_(initial.b_prime)
            prev.b_peel.copy_(initial.b_peel)
            prev.inv_alpha_b.copy_(initial.inv_alpha_b)
            prev.f1_hl.copy_(initial.f1_hl)
            prev.f2.copy_(initial.f2)
            prev.seed_b_dev.copy_(initial.seed_b_dev)
            b_prime, b_peel, inv_alpha_b = prev.b_prime, prev.b_peel, prev.inv_alpha_b
            f1_hl, f2, seed_b_dev = prev.f1_hl, prev.f2, prev.seed_b_dev
        else:
            b_prime = initial.b_prime.clone()
            b_peel = initial.b_peel.clone()
            inv_alpha_b = initial.inv_alpha_b.clone()
            f1_hl = initial.f1_hl.clone()
            f2 = initial.f2.clone()
            seed_b_dev = initial.seed_b_dev.clone()

        dev = b_prime.device
        ctx = SimpleNamespace(
            job=job,
            config=initial.config,
            key_a=bytes(initial.key_a),
            seed_b=anchor.seed_b,
            anchor=anchor,
            b_prime=b_prime,
            b_prime_3d=b_prime.view(self.experts, self.n_e, self.k),
            b_peel=b_peel,
            b_peel_3d=b_peel.view(self.experts, self.n_e, -1),
            inv_alpha_b=inv_alpha_b,
            inv_alpha_b_2d=inv_alpha_b.view(self.experts, self.n_e),
            f1_hl=f1_hl,
            f2=f2,
            key_a_dev=torch.tensor(list(initial.key_a), dtype=torch.uint8, device=dev),
            seed_b_dev=seed_b_dev,
            threshold_dev=initial.threshold_dev.clone(),
        )
        self.bytes_retained = sum(
            getattr(ctx, fn).untyped_storage().nbytes()
            for fn in ("b_prime", "b_peel", "inv_alpha_b", "f1_hl", "f2", "key_a_dev", "seed_b_dev", "threshold_dev")
        )
        self.anchor = anchor
        self.ctx = ctx
        return ctx

    def rebuild_b_planes_cpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Rare winning-hit only: reconstruct (b_codes_cpu, b_scales_cpu) from live w13 weights."""
        from pearl_gemm import pre_quant, pre_quant_output_shapes

        w13 = self.mod.w13_weight
        w13_s = _get_scale_attr(self.mod, "w13")
        dev = w13.device
        # Chunk over 32 experts at a time to keep peak GPU temp small on a rare winning hit.
        cs, ss = pre_quant_output_shapes(self.n_stacked, self.k)
        b_codes_cpu = torch.empty(cs, dtype=torch.int8, device="cpu")
        b_scales_cpu = torch.empty(ss, dtype=torch.bfloat16, device="cpu")
        chunk_e = 32 if self.experts >= 32 else self.experts
        chunk_n = chunk_e * self.n_e
        bf16_tmp = torch.empty((chunk_n, self.k), dtype=torch.bfloat16, device=dev)
        cc_s, sc_s = pre_quant_output_shapes(chunk_n, self.k)
        c_tmp = torch.empty(cc_s, dtype=torch.int8, device=dev)
        s_tmp = torch.empty(sc_s, dtype=torch.bfloat16, device=dev)
        try:
            for e0 in range(0, self.experts, chunk_e):
                e1 = min(e0 + chunk_e, self.experts)
                ne_cur = (e1 - e0) * self.n_e
                r0, r1 = e0 * self.n_e, e1 * self.n_e
                bf_v = bf16_tmp[:ne_cur]
                fast_dequant_w13_to_bf16(w13[e0:e1], w13_s[e0:e1], bf_v)
                pre_quant(bf_v, c_tmp[:ne_cur], s_tmp[:ne_cur])
                b_codes_cpu[r0:r1].copy_(c_tmp[:ne_cur].cpu())
                b_scales_cpu[r0:r1].copy_(s_tmp[:ne_cur].cpu())
        finally:
            del bf16_tmp, c_tmp, s_tmp
            torch.cuda.empty_cache()
        return b_codes_cpu, b_scales_cpu


# =============================================================================
# Manager integrated into _OptAdapter / OptOfficialGates
# =============================================================================

def _mem_available_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def discover_qwen4_moe_layers(model, moe_w13_layers, *, strict: bool = False) -> list[tuple]:
    """Discover up to `moe_w13_layers` DeepGemm-backed FP8 routed MoE expert modules.

    Supports both flat `layers.{i}.mlp.experts` and vLLM 0.35 `MoERunner` wrappers whose
    child `routed_experts` holds `w13_weight` / `w2_weight` / `quant_method`.
    """
    if not moe_w13_layers:
        return []
    if isinstance(moe_w13_layers, int):
        if moe_w13_layers <= 0:
            return []
        max_count = moe_w13_layers
        idx_filter = None
    else:
        idx_filter = set(int(i) for i in moe_w13_layers)
        if not idx_filter:
            return []
        max_count = len(idx_filter)

    from pearl_gemm import supports_grouped_mixed_gemm
    from vllm_miner import state as vm_state
    from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT, is_deep_gemm_supported

    dg_sup = is_deep_gemm_supported()
    dg_fmt = DeepGemmQuantScaleFMT.from_oracle() if dg_sup else None
    if not dg_sup or dg_fmt != DeepGemmQuantScaleFMT.UE8M0:
        if strict:
            raise RuntimeError(f"MoE w13 requires DeepGemm UE8M0, got supported={dg_sup} fmt={dg_fmt}")
        return []

    found = []
    diag = []
    for name, mod in model.named_modules():
        m = MOE_LAYER_RE.search(name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx_filter is not None and idx not in idx_filter:
            continue
        routed = getattr(mod, "routed_experts", mod)
        w13 = getattr(routed, "w13_weight", None)
        w2 = getattr(routed, "w2_weight", None)
        w13_s = _get_scale_attr(routed, "w13")
        w2_s = _get_scale_attr(routed, "w2")
        qm = getattr(routed, "quant_method", None)
        if (
            not isinstance(w13, torch.Tensor)
            or not isinstance(w2, torch.Tensor)
            or w13_s is None
            or w2_s is None
            or qm is None
            or not hasattr(qm, "apply")
        ):
            if len(diag) < 3:
                diag.append(
                    f"{name}({type(mod).__name__}/{type(routed).__name__}): "
                    f"w13={type(w13).__name__} w2={type(w2).__name__} w13_s={w13_s is not None} w2_s={w2_s is not None} qm={type(qm).__name__}"
                )
            continue
        if w13.ndim != 3 or w2.ndim != 3 or w13.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
            if len(diag) < 3:
                diag.append(f"{name}: bad dtype/ndim w13={tuple(w13.shape)}/{w13.dtype} w2={tuple(w2.shape)}/{w2.dtype}")
            continue
        if w2_s.dtype != torch.int32:
            if len(diag) < 3:
                diag.append(f"{name}: w2_s.dtype={w2_s.dtype} shape={tuple(w2_s.shape)} (expected int32 UE8M0)")
            continue
        e, n_e, k = map(int, w13.shape)
        if tuple(w2.shape) != (e, k, n_e // 2) or (n_e // 2) != 512:
            if len(diag) < 3:
                diag.append(f"{name}: unsupported shape w13={tuple(w13.shape)} w2={tuple(w2.shape)}")
            continue
        if getattr(routed, "expert_map", None) is not None or getattr(routed, "apply_router_weight_on_input", False):
            if len(diag) < 3:
                diag.append(f"{name}: expert_map or apply_router_weight_on_input unsupported")
            continue
        if not supports_grouped_mixed_gemm(w13.device) or not vm_state.can_mine_layer(e * n_e, k, w13.device, experts=e):
            if len(diag) < 3:
                diag.append(f"{name}: can_mine_layer returned False for {(e, n_e, k)}")
            continue
        topk = int(getattr(getattr(qm, "moe", None), "experts_per_token", 0) or getattr(routed, "top_k", 8))
        found.append((name, idx, routed, mod, qm, e, topk, n_e, k))

    if not found and strict:
        raise RuntimeError(f"No mineable Qwen4 MoE w13 layers matched; sample diagnostics: {diag}")
    found.sort(key=lambda item: item[1])
    return found[:max_count]


class MoePearlManager:
    """Manages CompactB, pooled Triton/grouped_mixed_gemm execution, accounting & proof building for MoE w13."""

    def __init__(
        self,
        discovered: list[tuple],
        official_gates,
        *,
        min_m: int = 1024,
        reserve_gib: float = 8.0,
        check_finite: bool = True,
        check_fidelity_once: bool = True,
    ):
        from pearl_gemm import HitSignal, HitSignalConfig

        self.official = official_gates
        self.min_m = int(min_m)
        self.reserve_bytes = int(reserve_gib * GIB)
        self.check_finite = bool(check_finite)
        self.check_fidelity_once = bool(check_fidelity_once)

        self.layers: dict[str, MoeCompactLayer] = {}
        self.ordered: list[MoeCompactLayer] = []
        self.qm_by_name: dict[str, object] = {}
        first = discovered[0]
        self.experts, self.topk, self.n_e, self.k = first[5], first[6], first[7], first[8]
        self.h_mid = self.n_e // 2
        self.n_stacked = self.experts * self.n_e
        self.device = first[2].w13_weight.device
        self.e_pad = 1 << (self.experts - 1).bit_length()

        for name, idx, routed, hook_mod, qm, e, topk, n_e, k in discovered:
            if (e, topk, n_e, k) != (self.experts, self.topk, self.n_e, self.k):
                continue
            cl = MoeCompactLayer(name, idx, routed, hook_mod, qm.apply, e, topk, n_e, k)
            self.layers[name] = cl
            self.ordered.append(cl)
            self.qm_by_name[name] = qm

        # Payload-less dedicated HitSignal so MoE winners are never shadowed by dense hits (and vice versa)
        self.signal = HitSignal(HitSignalConfig(max_m=4, max_k=self.k), device=self.device)
        max_slots = max(96, len(self.ordered) * 4)
        self.single_freeze_slot = moe_freeze_slot_enabled()
        self.pool = MoeWorkspacePool(
            self.device,
            self.experts,
            self.topk,
            self.n_e,
            self.k,
            max_slots=max_slots,
            single_freeze_slot=self.single_freeze_slot,
        )
        self.b_prep_backend = detect_b_prep_backend()
        self.circuit_breaker = DeviceCircuitBreaker(cooldown_s=30.0)
        self.win_handover = BackgroundWinHandover(max_workers=2, max_pending=8)
        self._win_lock = (
            getattr(official_gates, "_metrics_lock", None)
            or getattr(official_gates, "_proof_lock", None)
            or threading.RLock()
        )
        self._ping_events: dict[int, list[torch.cuda.Event]] = {}
        self._ping_owners: dict[int, list[dict | None]] = {}
        self._freeze_claimed: set[int] = set()

        # Deduplication ledger: header_bytes -> {row_fingerprint_16B: bitmask_of_moe_layers}
        self.layer_bits = {cl.layer_name: (1 << i) for i, cl in enumerate(self.ordered)}
        self.seen_logical: dict[bytes, dict[bytes, int]] = {}
        self.stats = Counter()
        self.quality: dict[str, dict] = {}
        self.proofs_saved: list[dict] = []
        self._step_slot = 0
        self._step_ring_by_m: dict[int, int] = {}
        self._step_receipts: list[dict] = []
        self._step_ready = False
        self._step_issue = None
        self._step_job = None
        self._last_prep_s = 0.0
        self._new_pack_retry_after = 0.0

    def _prepare_layers_batch(self, targets: list[MoeCompactLayer], job) -> int:
        """Build CompactB for `targets` sharing ONE temporary prep scratch (freed immediately)."""
        if not targets:
            return 0
        from pearl_gemm import pre_quant_output_shapes
        from vllm_miner import state as vm_state

        # Need ~2.6 GiB shared temp scratch (freed in finally) + room for >=1 layer without eroding dense reserve.
        # `self.reserve_bytes` is the steady-state post-prep free-memory floor (keeping dense CompactB above its floor).
        layer_steady_bytes = 560 * 1024 * 1024  # 545.13 MiB CompactB + ~10.1 MiB ring + margin
        peak_floor = min(self.reserve_bytes, max(3 * GIB, self.reserve_bytes - 3 * GIB))
        need_any_new = any(cl.ctx is None for cl in targets)
        all_new = all(cl.ctx is None for cl in targets)
        avail = _mem_available_bytes()
        if avail < peak_floor + int(2.7 * GIB) + (layer_steady_bytes if all_new else 0):
            with self._win_lock:
                self.stats["prep_declined_low_mem"] += 1
            if all_new:
                self._new_pack_retry_after = time.monotonic() + 30.0
            return 0
        if need_any_new and avail < self.reserve_bytes + layer_steady_bytes:
            # Only skip when there are no already-resident layers that need an in-place ancestor rebuild.
            if all_new:
                with self._win_lock:
                    self.stats["prep_declined_low_mem"] += 1
                self._new_pack_retry_after = time.monotonic() + 30.0
                return 0

        t0 = time.monotonic()
        dev = self.device
        avail_pre_scratch = _mem_available_bytes()
        bf16_buf = torch.empty((self.n_stacked, self.k), dtype=torch.bfloat16, device=dev)
        cs, ss = pre_quant_output_shapes(self.n_stacked, self.k)
        b_codes = torch.empty(cs, dtype=torch.int8, device=dev)
        b_scales = torch.empty(ss, dtype=torch.bfloat16, device=dev)
        buffers = vm_state._allocate_buffers(self.n_stacked, self.k, dev)
        torch.cuda.synchronize()
        avail_post_scratch = _mem_available_bytes()
        # Use measured OS MemAvailable drop (clamped to actual tensor byte sum) so allocator retention cannot overshoot reserve.
        seen_tmp: set[int] = set()
        seen_objs: set[int] = set()

        def _sum_tensors(obj, depth: int = 0) -> int:
            if obj is None or depth > 4 or isinstance(obj, (int, float, bool, str, bytes, type)):
                return 0
            if isinstance(obj, torch.Tensor):
                st = obj.untyped_storage()
                nb = st.nbytes()
                ptr = st.data_ptr()
                if nb > 0 and ptr not in seen_tmp:
                    seen_tmp.add(ptr)
                    return nb
                return 0
            oid = id(obj)
            if oid in seen_objs:
                return 0
            seen_objs.add(oid)
            if isinstance(obj, (tuple, list)):
                return sum(_sum_tensors(x, depth + 1) for x in obj)
            if isinstance(obj, dict):
                return sum(_sum_tensors(x, depth + 1) for x in obj.values())
            total_b = 0
            if hasattr(obj, "__dict__"):
                total_b += sum(_sum_tensors(x, depth + 1) for x in vars(obj).values())
            slots_attr = getattr(type(obj), "__slots__", ())
            if isinstance(slots_attr, str):
                slots_attr = (slots_attr,)
            for sl_name in slots_attr:
                if hasattr(obj, sl_name):
                    total_b += _sum_tensors(getattr(obj, sl_name), depth + 1)
            return total_b

        raw_scratch_bytes = _sum_tensors((bf16_buf, b_codes, b_scales, buffers))
        temp_scratch_bytes = min(raw_scratch_bytes, max(0, avail_pre_scratch - avail_post_scratch))
        # Always rebuild already-resident layers first (0 net memory growth) before packing new layers.
        ordered_targets = sorted(targets, key=lambda c: c.ctx is None)
        built = 0
        try:
            for cl in ordered_targets:
                if cl.ctx is None:
                    avail_now = _mem_available_bytes()
                    if (
                        avail_now < peak_floor + layer_steady_bytes
                        or (avail_now + temp_scratch_bytes) < self.reserve_bytes + layer_steady_bytes
                    ):
                        with self._win_lock:
                            self.stats["prep_stopped_low_mem"] += 1
                        self._new_pack_retry_after = time.monotonic() + 30.0
                        break
                cl.build_with_scratch(job, bf16_buf, b_codes, b_scales, buffers)
                built += 1
                with self._win_lock:
                    self.stats["compact_b_preparations"] += 1
            torch.cuda.synchronize()
        finally:
            del bf16_buf, b_codes, b_scales, buffers
            gc.collect()
            torch.cuda.empty_cache()
        self._last_prep_s = time.monotonic() - t0
        return built

    def prewarm_b(self, job, *, warmup_jit: bool = True, jit_ms=(1024, 2048, 4096)) -> dict:
        t0 = time.monotonic()
        reused = 0
        to_build = []
        for cl in self.ordered:
            if cl.needs_rebuild(job):
                to_build.append(cl)
            else:
                if cl.refresh_same_ancestor(job):
                    reused += 1
                    with self._win_lock:
                        self.stats["compact_b_ancestor_reuses"] += 1
        built = self._prepare_layers_batch(to_build, job)

        jit_compiled = []
        if warmup_jit and any(cl.ctx is not None for cl in self.ordered):
            sample = next(cl for cl in self.ordered if cl.ctx is not None)
            from vllm_miner.moe import round_robin_topk_ids

            # Warm largest M first so shared backing slabs are allocated once with zero reallocation.
            for m_tok in sorted(jit_ms, reverse=True):
                if m_tok < self.min_m:
                    continue
                x_d = torch.randn((m_tok, self.k), dtype=torch.bfloat16, device=self.device)
                tids_d = round_robin_topk_ids(m_tok, self.experts, self.topk, self.device).to(torch.int32)
                tw_d = torch.full((m_tok, self.topk), 1.0 / self.topk, dtype=torch.float32, device=self.device)
                out_d = torch.empty((m_tok, self.k), dtype=torch.bfloat16, device=self.device)
                self._run_mined_window(
                    sample, x_d, tw_d, tids_d, out_d,
                    slot_idx=0, ring_idx=0, record_hits=False,
                )
                torch.cuda.synchronize()
                del x_d, tids_d, tw_d, out_d
                jit_compiled.append(m_tok)
            self.pool.reset_step(1)
            torch.cuda.empty_cache()

        return {
            "moe_layers_selected": len(self.ordered),
            "moe_layers_built": built,
            "moe_layers_reused": reused,
            "moe_layers_resident": sum(1 for cl in self.ordered if cl.ctx is not None),
            "moe_compact_b_gib": round(sum(cl.bytes_retained for cl in self.ordered) / GIB, 3),
            "moe_workspace_gib": round(self.pool.bytes_allocated() / GIB, 3),
            "moe_jit_ms": jit_compiled,
            "moe_elapsed_s": round(time.monotonic() - t0, 3),
        }

    def begin_step(self, step_job_tuple):
        self._step_slot = 0
        self._step_ring_by_m.clear()
        self._step_receipts.clear()
        self._step_ready = False
        self._step_issue = None
        self._step_job = None
        for owners in self._ping_owners.values():
            owners[0] = None
            owners[1] = None
        self._freeze_claimed.clear()
        if step_job_tuple is None:
            return
        issue, job = step_job_tuple
        self._step_issue = issue
        self._step_job = job

        # Fast path: reuse ancestor (<0.1 ms total); avoid retrying capped unprepared layers every step.
        now_t = time.monotonic()
        allow_new = now_t >= self._new_pack_retry_after
        need_build = []
        for cl in self.ordered:
            if cl.needs_rebuild(job):
                if cl.ctx is not None or allow_new:
                    need_build.append(cl)
            elif cl.ctx.job != job:
                cl.refresh_same_ancestor(job)
                with self._win_lock:
                    self.stats["compact_b_ancestor_reuses"] += 1

        if need_build:
            # All prior step ops are finished here (called at model forward start)
            self._prepare_layers_batch(need_build, job)

        if any(cl.ctx is not None and cl.ctx.job == job for cl in self.ordered):
            self.pool.reset_step()
            self._step_ready = True

    def _fast_route(self, topk_ids: torch.Tensor, key_a_dev: torch.Tensor, ws: _MoeBucketWS, sl: _RetainedASlot, m_valid_out: torch.Tensor):
        from pearl_gemm import tensor_hash

        cum_m = ws.cum_m
        e = self.experts
        topk = self.topk
        flat = topk_ids.reshape(-1)
        if cum_m < (1 << 20) and e <= 1024:
            keys = (flat.to(torch.int32).clamp(0, e - 1) << 20) | ws.slot_arange
            sk, _ = torch.sort(keys, stable=False)
            exp_sorted = sk >> 20
            slots = sk & 0xFFFFF
            tokens = (slots >> 3) if topk == 8 else torch.div(slots, topk, rounding_mode="floor")
            sl.tok_pad[:cum_m].copy_(tokens)
            torch.searchsorted(exp_sorted, self.pool.expert_arange, side="right", out_int32=True, out=ws.off_pad[:e])
            sl.m_indptr[1:].copy_(ws.off_pad[:e])
        else:
            exp_s64, slots64 = torch.sort(flat.clamp(0, e - 1), stable=True)
            exp_sorted = exp_s64.to(torch.int32)
            slots = slots64.to(torch.int32)
            tokens = torch.div(slots64, topk, rounding_mode="floor").to(torch.int32)
            sl.tok_pad[:cum_m].copy_(tokens)
            torch.searchsorted(exp_sorted, self.pool.expert_arange, side="right", out_int32=True, out=ws.off_pad[:e])
            sl.m_indptr[1:].copy_(ws.off_pad[:e])

        # Single-CTA fused m_valid + aligned_start + total_aligned (eliminates 4 PyTorch launches!)
        _build_aligned_start_kernel[(1,)](
            sl.m_indptr, m_valid_out, ws.aligned_start, ws.total_aligned,
            E=e, E_PAD=self.e_pad, ALIGN=ws.align, num_warps=4,
        )
        tensor_hash(sl.tok_pad.view(torch.uint8), key_a_dev, sl.commitments[:32], ws.r_roots, config=self.pool.th_cfg)
        tensor_hash(ws.off_pad.view(torch.uint8), key_a_dev, sl.commitments[32:], ws.o_roots, config=self.pool.th_cfg)
        return exp_sorted, slots, sl.tok_pad[:cum_m]

    def _run_mined_window(
        self,
        cl: MoeCompactLayer,
        x_w: torch.Tensor,
        tw_w: torch.Tensor,
        tids_w: torch.Tensor,
        out_w: torch.Tensor,
        *,
        slot_idx: int,
        ring_idx: int,
        record_hits: bool,
    ):
        from pearl_gemm import grouped_mixed_gemm, noisy_quant, pre_quant, tensor_hash_plus_stats
        from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_unpermute_and_reduce
        from vllm.utils.deep_gemm import m_grouped_fp8_gemm_nt_contiguous, mk_alignment_scope

        ctx = cl.ctx
        cfg = ctx.config
        m_tok = int(x_w.shape[0])
        pq_c, cm_c, pr_c, gcfg, _tile = self.pool.configs_for(m_tok, cfg.device)
        ws = self.pool.get_bucket(m_tok, cm_c)
        sl = self.pool.get_ring_slot(ws, ring_idx)
        m_valid_row = self.pool.step_m_valid[slot_idx]
        bad_ptr = self.pool.step_any_bad.narrow(0, slot_idx, 1)

        if not x_w.is_contiguous():
            x_w = x_w.contiguous()
        tids_i32 = tids_w if (tids_w.dtype == torch.int32 and tids_w.is_contiguous()) else tids_w.to(torch.int32).contiguous()

        exp_sorted, slots, tokens = self._fast_route(tids_i32, ctx.key_a_dev, ws, sl, m_valid_row)

        pre_quant(x_w, sl.codes, sl.scales, config=pq_c)
        tensor_hash_plus_stats(
            sl.codes,
            sl.scales,
            ctx.key_a_dev,
            ctx.seed_b_dev,
            ws.root_codes,
            ws.root_scales,
            ws.roots,
            ws.a_keys,
            ws.stats,
            p_a=cfg.p_a(m_tok),
            config=cm_c,
            routing_commitments=sl.commitments,
        )
        self.pool.step_pow_keys[slot_idx].copy_(ws.a_keys[64:96])

        noisy_quant(
            sl.codes,
            sl.scales,
            ws.a_keys[32:64],
            ws.stats,
            ctx.f1_hl,
            ctx.f2,
            ws.alpha_a,
            ws.beta_a,
            ws.e1,
            ws.a_prime,
            ws.a_peel,
            config=pr_c,
        )

        _fused_gather_a_checked_kernel[(ws.cum_m,)](
            ws.a_prime.view(torch.int32),
            ws.a_peel.view(torch.int32),
            ws.alpha_a.view(torch.uint16),
            tokens,
            ws.ap_g.view(torch.int32),
            ws.apl_g.view(torch.int32),
            ws.aa_g.view(torch.uint16),
            bad_ptr,
            ws.cum_m,
            K_I32=self.k // 4,
            PEEL_I32=ws.a_peel.shape[1] // 2,
            CHECK_ALPHA=self.check_finite,
            num_warps=4,
        )

        grouped_mixed_gemm(
            ws.ap_g,
            ctx.b_prime_3d,
            ws.apl_g,
            ctx.b_peel_3d,
            ws.aa_g,
            ctx.inv_alpha_b_2d,
            ws.a_keys[64:96],
            ctx.threshold_dev,
            ws.c,
            sl.m_indptr,
            self.signal,
            None,
            None,
            ctx.seed_b_dev,
            m_valid_row,
            config=gcfg,
            layer_id=cl.layer_id,
            record_hits=record_hits,
        )

        # Fill exact live expert blocks + clear only trailing padding blocks with -1 (no full memset!)
        total_blocks = ws.m_sum // ws.align
        _fill_m_indices_exact_kernel[(self.experts + 32,)](
            ws.aligned_start, m_valid_row, ws.total_aligned, ws.m_indices,
            total_blocks, E=self.experts, ALIGN=ws.align, num_warps=4,
        )
        _silu_mul_ue8m0_scatter_checked_kernel[(ws.cum_m,)](
            ws.c, sl.m_indptr, ws.aligned_start, slots, exp_sorted,
            ws.a2q, ws.a2qs_1d, ws.inv_perm.view(-1), bad_ptr,
            ws.cum_m, H=self.h_mid, GROUP_SIZE=128, N_GROUPS=self.h_mid // 128,
            CHECK_FINITE=self.check_finite, num_warps=4,
        )

        w2 = cl.mod.w2_weight
        w2_s = _get_scale_attr(cl.mod, "w2")
        with mk_alignment_scope(ws.align):
            m_grouped_fp8_gemm_nt_contiguous((ws.a2q, ws.a2qs), (w2, w2_s), ws.mm2, ws.m_indices)

        deepgemm_unpermute_and_reduce(
            a=ws.mm2,
            topk_ids=tids_i32,
            topk_weights=tw_w,
            inv_perm=ws.inv_perm,
            expert_map=None,
            output=out_w,
        )
        return sl, ctx

    def _acquire_ring_slot_index(self, m_tok: int) -> int:
        ring_count = self._step_ring_by_m.get(m_tok, 0)
        self._step_ring_by_m[m_tok] = ring_count + 1
        if not self.single_freeze_slot:
            return ring_count
        # Ping-pong 2 active slots + 1 freeze slot (~30.4 MiB vs ~385 MiB on 38L MoE).
        # Wait for the slot launched 2 layers ago (while layer k-1 keeps GPU 100% busy).
        ping_buf = ring_count & 1
        owners = self._ping_owners.get(m_tok)
        if owners is not None and owners[ping_buf] is not None:
            prev_rec = owners[ping_buf]
            self._ping_events[m_tok][ping_buf].synchronize()
            if self.signal.doorbell():
                prev_key = self.pool.step_pow_keys[prev_rec["slot"]].cpu().numpy().tobytes()
                owned_hit = self.signal.take_owned_hit(prev_key)
                if owned_hit is not None:
                    # Record hit ownership BEFORE any GPU allocation so OOM never loses a valid win.
                    prev_rec["captured_hit"] = owned_hit
                    if m_tok not in self._freeze_claimed:
                        try:
                            freeze = self.pool.get_freeze_slot(m_tok, m_tok * self.topk)
                            self.pool.copy_slot_into(prev_rec["retained"], freeze)
                            prev_rec["retained"] = freeze
                            self._freeze_claimed.add(m_tok)
                        except Exception as exc:
                            if is_oom_error(exc):
                                torch.cuda.empty_cache()
                                prev_rec["retained"] = self.pool.clone_slot_cpu(prev_rec["retained"])
                            else:
                                raise
                    else:
                        prev_rec["retained"] = self.pool.clone_slot_cpu(prev_rec["retained"])
                    with self._win_lock:
                        self.stats["freeze_slot_snapshots"] += 1
            owners[ping_buf] = None
        return ping_buf

    def _drain_signal_slots(self, start_slot: int, end_slot: int) -> None:
        if end_slot <= start_slot or not self.signal.doorbell():
            return
        try:
            torch.cuda.current_stream(0).synchronize()
            keys_host = self.pool.step_pow_keys[start_slot:end_slot].cpu().numpy()
            for row in keys_host:
                self.signal.take_owned_hit(row.tobytes())
                if not self.signal.doorbell():
                    break
        except Exception:
            pass

    def _record_ping_owner(self, m_tok: int, ring_idx: int, rec: dict) -> None:
        if not self.single_freeze_slot:
            return
        evs = self._ping_events.get(m_tok)
        if evs is None:
            evs = [torch.cuda.Event(), torch.cuda.Event()]
            self._ping_events[m_tok] = evs
            self._ping_owners[m_tok] = [None, None]
        evs[ring_idx].record()
        self._ping_owners[m_tok][ring_idx] = rec

    def try_apply(self, name: str, layer, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, shared_experts, shared_experts_input, layout, multi_window_cls):
        """Called from wrapped `Fp8MoEMethod.apply`. Returns `(served_y, receipts)` or `None` for native fallback."""
        if (
            not self._step_ready
            or shared_experts is not None
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or getattr(layer, "expert_map", None) is not None
            or getattr(layer, "apply_router_weight_on_input", False)
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream(0) != torch.cuda.default_stream(0)
        ):
            return None
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        if getattr(layer, "activation", None) != MoEActivation.SILU:
            return None

        cl = self.layers.get(name)
        if cl is None or cl.ctx is None or cl.ctx.job != self._step_job:
            with self._win_lock:
                self.stats["declined_unprepared"] += 1
            return None

        m_total = int(x.shape[0])
        if m_total < self.min_m:
            return None

        cb_ok, cb_token = self.circuit_breaker.allow_launch_token()
        if not cb_ok:
            with self._win_lock:
                self.stats["circuit_breaker_fallbacks"] += 1
            return None

        start_slot = self._step_slot
        outcome_recorded = False
        try:
            res = self._try_apply_inner(name, cl, layer, x, topk_weights, topk_ids, layout, multi_window_cls)
            if res is not None:
                self.circuit_breaker.record_success(cb_token)
                outcome_recorded = True
            return res
        except Exception as exc:
            if is_oom_error(exc):
                # Drain any partial-window HitSignal doorbell & clear ping owners created in this aborted call.
                self._drain_signal_slots(start_slot, self._step_slot)
                for owners in self._ping_owners.values():
                    for idx in (0, 1):
                        if owners[idx] is not None and owners[idx].get("slot", -1) >= start_slot:
                            owners[idx] = None
                torch.cuda.empty_cache()
                self.circuit_breaker.record_failure(exc)
                outcome_recorded = True
                with self._win_lock:
                    self.stats["oom_circuit_breaker_trips"] += 1
                return None
            raise
        finally:
            if not outcome_recorded:
                self.circuit_breaker.release_probe(cb_token)

    def _try_apply_inner(self, name: str, cl: MoeCompactLayer, layer, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, layout, multi_window_cls):
        m_total = int(x.shape[0])

        # Single full-matrix window
        if not isinstance(layout, multi_window_cls):
            if m_total != len(layout.slots) or m_total < self.min_m:
                return None
            slot = self._step_slot
            if slot >= self.pool.step_any_bad.shape[0]:
                with self._win_lock:
                    self.stats["declined_slot_limit"] += 1
                return None
            ring_idx = self._acquire_ring_slot_index(m_total)
            self._step_slot = slot + 1
            out = torch.empty((m_total, self.k), dtype=torch.bfloat16, device=x.device)
            sl, ctx = self._run_mined_window(
                cl, x, topk_weights, topk_ids, out,
                slot_idx=slot, ring_idx=ring_idx, record_hits=True,
            )
            if self.check_fidelity_once and name not in self.quality:
                self._record_fidelity_once(cl, layer, x, topk_weights, topk_ids, out)
            rec = {
                "name": name,
                "layer": cl,
                "ctx": ctx,
                "issue": self._step_issue,
                "job": self._step_job,
                "header_bytes": bytes(self._step_job.incomplete_header_bytes),
                "m": m_total,
                "slot": slot,
                "retained": sl,
                "layout": layout,
                "consumed": False,
                "served": out,
            }
            self._record_ping_owner(m_total, ring_idx, rec)
            return out, [rec]

        # Multi-window (e.g. M=4096 prefill + small decode tail)
        mine_wins = [w for w in layout.windows if w.window >= self.min_m]
        if not mine_wins:
            return None
        merged = torch.empty((m_total, self.k), dtype=torch.bfloat16, device=x.device)
        receipts = []
        covered = []
        for w in mine_wins:
            slot = self._step_slot
            if slot >= self.pool.step_any_bad.shape[0]:
                break
            ring_idx = self._acquire_ring_slot_index(w.window)
            self._step_slot = slot + 1
            lo, hi = w.start, w.start + w.window
            out_s = merged.narrow(0, lo, w.window)
            sl, ctx = self._run_mined_window(
                cl,
                x.narrow(0, lo, w.window),
                topk_weights.narrow(0, lo, w.window),
                topk_ids.narrow(0, lo, w.window),
                out_s,
                slot_idx=slot,
                ring_idx=ring_idx,
                record_hits=True,
            )
            if self.check_fidelity_once and name not in self.quality:
                self._record_fidelity_once(
                    cl, layer,
                    x.narrow(0, lo, w.window),
                    topk_weights.narrow(0, lo, w.window),
                    topk_ids.narrow(0, lo, w.window),
                    out_s,
                )
            rec = {
                "name": name,
                "layer": cl,
                "ctx": ctx,
                "issue": self._step_issue,
                "job": self._step_job,
                "header_bytes": bytes(self._step_job.incomplete_header_bytes),
                "m": w.window,
                "slot": slot,
                "retained": sl,
                "layout": w,
                "consumed": False,
                "served": merged,
            }
            self._record_ping_owner(w.window, ring_idx, rec)
            receipts.append(rec)
            covered.append((lo, hi))
        if not receipts:
            return None
        # Native fallback strictly for uncovered tail/gap rows (zero duplicate work!)
        covered.sort()
        cursor = 0
        for lo, hi in covered:
            if cursor < lo:
                tail_y = cl.orig_apply(
                    layer,
                    x.narrow(0, cursor, lo - cursor),
                    topk_weights.narrow(0, cursor, lo - cursor),
                    topk_ids.narrow(0, cursor, lo - cursor),
                    None,
                    None,
                )
                merged.narrow(0, cursor, lo - cursor).copy_(tail_y)
            cursor = hi
        if cursor < m_total:
            tail_y = cl.orig_apply(
                layer,
                x.narrow(0, cursor, m_total - cursor),
                topk_weights.narrow(0, cursor, m_total - cursor),
                topk_ids.narrow(0, cursor, m_total - cursor),
                None,
                None,
            )
            merged.narrow(0, cursor, m_total - cursor).copy_(tail_y)
        return merged, receipts

    def _record_fidelity_once(self, cl: MoeCompactLayer, layer, x_w, tw_w, tids_w, out_w):
        # Compare 128-row sample against native DeepGemm once per layer lifetime (zero steady-state cost)
        with torch.inference_mode():
            n_s = min(128, int(x_w.shape[0]))
            ref = cl.orig_apply(layer, x_w[:n_s], tw_w[:n_s], tids_w[:n_s], None, None)
            a = out_w[:n_s].float().reshape(-1)
            b = ref.float().reshape(-1)
            cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
            rel = float(((a - b).norm() / (b.norm() + 1e-12)).item())
            passed = cos >= 0.98 and torch.isfinite(out_w[:n_s]).all().item()
            self.quality[cl.layer_name] = {
                "cosine_vs_native": round(cos, 6),
                "rel_l2_vs_native": round(rel, 5),
                "passed": bool(passed),
            }

    def finalize_step(self, receipts: list[dict]):
        if not receipts:
            self.end_step()
            return
        max_slot = max(r["slot"] for r in receipts) + 1
        # One single batched D2H sync for all MoE layers in the step!
        bad_host = self.pool.step_any_bad[:max_slot].cpu().tolist()
        m_valid_host = self.pool.step_m_valid[:max_slot].cpu().numpy()
        keys_host = self.pool.step_pow_keys[:max_slot].cpu().numpy()
        has_hit = self.signal.doorbell()

        with self._win_lock:
            fam_meter = self.official.per_family.setdefault(MOE_FAMILY, Counter())

        # Keep logical ledger bounded to the most recent 8 headers
        if len(self.seen_logical) > 8:
            active_hdrs = {r["header_bytes"] for r in receipts}
            for old_h in list(self.seen_logical.keys())[:-6]:
                if old_h not in active_hdrs:
                    self.seen_logical.pop(old_h, None)

        # Group valid receipts by (header_bytes, id(layout)) for 1-pass batched ARM CPU ledger update
        valid_groups: dict[tuple[bytes, int], list[dict]] = {}
        for r in receipts:
            if not r["consumed"]:
                raise ArithmeticError(f"MoE projection {r['name']} was not consumed by downstream op")
            slot = r["slot"]
            if bad_host[slot] != 0:
                with self._win_lock:
                    self.stats["nonfinite_declined"] += 1
                    fam_meter["nonfinite_declined"] += 1
                r.pop("captured_hit", None)
                if has_hit:
                    self.signal.take_owned_hit(keys_host[slot].tobytes())
                    has_hit = self.signal.doorbell()
                continue
            valid_groups.setdefault((r["header_bytes"], id(r["layout"])), []).append(r)

        for (hdr_b, _lid), grp in valid_groups.items():
            lay = grp[0]["layout"]
            fps = lay.fingerprints
            slots = lay.slots
            m = grp[0]["m"]
            used = self.seen_logical.setdefault(hdr_b, {})
            union_bits = 0
            for r in grp:
                union_bits |= self.layer_bits[r["name"]]

            eligible = [False] * m
            prior_vals = [0] * m
            seen_in_win = set()
            all_eligible = True
            prior_union = 0
            for i, (sl_id, fp) in enumerate(zip(slots, fps)):
                if sl_id < 0 or fp is None or fp in seen_in_win:
                    all_eligible = False
                    continue
                seen_in_win.add(fp)
                eligible[i] = True
                pv = used.get(fp, 0) if used else 0
                prior_vals[i] = pv
                prior_union |= pv

            all_fresh_fast = all_eligible and (prior_union & union_bits) == 0
            if all_fresh_fast:
                if prior_union == 0:
                    used.update((fp, union_bits) for fp in fps)
                else:
                    used.update((fp, pv | union_bits) for fp, pv in zip(fps, prior_vals))
            else:
                for i, ok_row in enumerate(eligible):
                    if ok_row:
                        used[fps[i]] = prior_vals[i] | union_bits

            for r in grp:
                slot = r["slot"]
                bit = self.layer_bits[r["name"]]
                if all_fresh_fast:
                    fresh_count = m
                    fresh_flags = None  # all True
                else:
                    fresh_flags = [ok_row and (pv & bit) == 0 for ok_row, pv in zip(eligible, prior_vals)]
                    fresh_count = sum(fresh_flags)

                counts = m_valid_host[slot]
                whole_rows = int(((counts // 4) * 4).sum())
                layer_macs = whole_rows * self.n_e * self.k
                if fresh_count == m:
                    credit_macs = layer_macs
                elif fresh_count == 0:
                    credit_macs = 0
                else:
                    credit_macs = (layer_macs * fresh_count) // m

                with self._win_lock:
                    self.stats["completed_launches"] += 1
                    self.stats[f"completed_m{m}"] += 1
                    self.stats["unique_macs"] += credit_macs
                    self.stats["whole_routed_rows"] += whole_rows
                    self.official.meter["unique_macs"] += credit_macs
                    self.official.meter["completed_matrices"] += 1
                    self.official.meter[f"completed_matrices_m{m}"] += 1
                    fam_meter["unique_macs"] += credit_macs
                    fam_meter["completed_matrices"] += 1
                    fam_meter[f"completed_matrices_m{m}"] += 1

                hit = r.pop("captured_hit", None)
                if hit is None and has_hit:
                    pow_key_b = keys_host[slot].tobytes()
                    hit = self.signal.take_owned_hit(pow_key_b)
                    has_hit = self.signal.doorbell()
                if hit is not None:
                    self._handle_hit(r, hit, fresh_flags, fam_meter)

        self.end_step()

    def _handle_hit(self, r: dict, hit, fresh_flags: list[bool] | None, fam_meter: Counter):
        from miner_base.block_submission import (
            MoEBlockInfo,
            OpenedBlockInfo,
            PrebuiltCommitment,
            commit_planes_for_leaf,
            create_proof,
        )
        from miner_base.commitment_hash import a_keys as derive_a_keys
        from miner_base.mining_config import activation_leaf
        from pearl_forward import save_candidate
        import pearl_mining
        from vllm_miner.mining_config import tile_indices

        cl: MoeCompactLayer = r["layer"]
        ctx = r["ctx"]
        cfg = ctx.config
        sl: _RetainedASlot = r["retained"]
        job = r["job"]
        issue = r["issue"]
        cum_m = r["m"] * self.topk

        # Stale check in live mode
        if self.official.mode == "live":
            try:
                cur_issue, cur_job = self.official.reader.get()
            except Exception:
                with self._win_lock:
                    self.stats["stale_hits"] += 1
                    self.official.meter["stale_hits"] += 1
                return
            if bytes(cur_job.incomplete_header_bytes) != r["header_bytes"] or cur_issue["height"] != issue["height"]:
                with self._win_lock:
                    self.stats["stale_hits"] += 1
                    self.official.meter["stale_hits"] += 1
                return

        a_inner = tuple(tile_indices(cfg.tile_rows, int(hit.tile_row)))
        b_local = tile_indices(cfg.tile_cols, int(hit.tile_column))
        routing_tuple = tuple(sl.tok_pad[:cum_m].cpu().tolist())
        offsets_tuple = tuple(sl.m_indptr[1:].cpu().tolist())
        routing_comm_bytes = bytes(sl.commitments.cpu())
        moe_info = MoEBlockInfo(
            expert_index=int(hit.group_id),
            inner_a_rows=a_inner,
            routing=routing_tuple,
            offsets=offsets_tuple,
        )
        expert_rows = moe_info.expert_rows()
        a_global = tuple(expert_rows[i] for i in a_inner)
        if fresh_flags is not None and not all(fresh_flags[idx] for idx in a_global):
            with self._win_lock:
                self.stats["filtered_duplicate_hits"] += 1
                self.official.meter["filtered_duplicate_or_fallback_hits"] += 1
            return

        with self._win_lock:
            self.stats["original_difficulty_hits"] += 1
            self.official.meter["original_difficulty_hits"] += 1

        b_global = tuple(int(hit.group_id) * self.n_e + c for c in b_local)
        codes_cpu = sl.codes.cpu().clone()
        scales_cpu = sl.scales.cpu().clone()
        # Reconstruct B commitment on CUDA on the calling thread before CPU-only handover.
        b_codes_cpu, b_scales_cpu = cl.rebuild_b_planes_cpu()
        anchor = ctx.anchor
        anc_list = list(job.ancestor_headers)
        try:
            anc_idx = anc_list.index(anchor.ancestor)
        except ValueError:
            with self._win_lock:
                self.stats["stale_ancestor_hits"] += 1
            return
        anc_chain = tuple(anc_list[:anc_idx])
        layer_name = r["name"]
        m_rows = int(r["m"])
        hdr_bytes = bytes(r["header_bytes"])
        key_a = bytes(ctx.key_a)
        seed_b = bytes(ctx.seed_b)
        hit_comm_a = bytes(hit.commitment_hash_A)
        hit_group = int(hit.group_id)
        hit_m = int(hit.m)
        hit_tile_row = int(hit.tile_row)
        hit_tile_col = int(hit.tile_column)

        def _finish_cpu_opening():
            comm_a = commit_planes_for_leaf([codes_cpu, scales_cpu], key_a, activation_leaf(cfg))
            exp_key = derive_a_keys(
                comm_a.digest, seed_b, key_a, cfg.p_a(m_rows), routing_comm_bytes
            ).jackpot_key
            if exp_key != hit_comm_a:
                with self._win_lock:
                    self.stats["key_mismatch_hits"] += 1
                return None

            comm_b = commit_planes_for_leaf([b_codes_cpu, b_scales_cpu], anchor.key_b, anchor.leaf)
            opening = OpenedBlockInfo(
                a_row_indices=a_global,
                b_column_indices=b_global,
                a_codes=codes_cpu,
                a_scales=scales_cpu,
                b_codes=b_codes_cpu,
                b_scales=b_scales_cpu,
                mining_config=cfg,
                b_commitment=PrebuiltCommitment(comm_b, anchor.key_b),
                a_commitment=PrebuiltCommitment(comm_a, key_a),
                moe=moe_info,
                b_ancestor_header=anchor.ancestor,
            )
            inc_hdr = pearl_mining.IncompleteBlockHeader.from_bytes(hdr_bytes)
            plain = create_proof(opening, inc_hdr, anchor.ancestor, ancestor_chain=anc_chain)
            ok, msg = pearl_mining.verify_plain_proof_for_cert_version(4, inc_hdr, plain)
            if not ok:
                with self._win_lock:
                    self.stats["policy_filtered_hits"] += 1
                    self.official.meter["policy_filtered_hits"] += 1
                return None

            raw = bytes(plain.to_bytes())
            meta = {
                "layer": layer_name,
                "family": MOE_FAMILY,
                "is_moe": True,
                "experts": self.experts,
                "expert_index": hit_group,
                "expert_rows": hit_m,
                "shape_mnk": [m_rows, self.n_stacked, self.k],
                "mnk": [m_rows, self.n_stacked, self.k],
                "n_per_expert": self.n_e,
                "tile": [hit_tile_row, hit_tile_col],
                "tile_shape": [int(cfg.tile_rows), int(cfg.tile_cols)],
                "ancestor_depth": anc_idx + 1,
                "verify_message": str(msg),
            }
            saved = save_candidate(self.official.output, raw, meta, issue)
            rec_out = {
                "name": layer_name,
                "family": MOE_FAMILY,
                "is_moe": True,
                "experts": self.experts,
                "expert_index": hit_group,
                "shape_mnk": [m_rows, self.n_stacked, self.k],
                "mnk": [m_rows, self.n_stacked, self.k],
                "path": str(saved),
                "bytes": len(raw),
            }
            with self._win_lock:
                self.stats["verified_openings"] += 1
                self.official.meter["verified_openings"] += 1
                fam_meter["verified_openings"] += 1
                self.proofs_saved.append(rec_out)
                self.official.proofs_saved.append(rec_out)
            return rec_out

        use_async = os.environ.get("PEARL_ASYNC_WIN_HANDOVER", "1").strip().lower() not in ("0", "false", "no", "off")
        if use_async:
            fut = self.win_handover.submit(_finish_cpu_opening)
            if fut is None:
                _finish_cpu_opening()
        else:
            _finish_cpu_opening()

    def end_step(self):
        self._drain_signal_slots(0, self._step_slot)
        self._step_slot = 0
        self._step_ring_by_m.clear()
        self._step_receipts.clear()
        self._step_ready = False
        self._step_issue = None
        self._step_job = None
        for owners in self._ping_owners.values():
            owners[0] = None
            owners[1] = None
        self._freeze_claimed.clear()

    def report(self) -> dict:
        passed = sum(1 for v in self.quality.values() if v.get("passed"))
        min_cos = min((v["cosine_vs_native"] for v in self.quality.values()), default=None)
        max_rel = max((v["rel_l2_vs_native"] for v in self.quality.values()), default=None)
        with self._win_lock:
            counters_snap = dict(self.stats)
            proofs_snap = list(self.proofs_saved)
        return {
            "enabled": True,
            "layers_selected": len(self.ordered),
            "layer_indices": [cl.layer_idx for cl in self.ordered],
            "layers_resident": sum(1 for cl in self.ordered if cl.ctx is not None),
            "shape_enke": [self.experts, self.n_e, self.k, self.topk],
            "min_m": self.min_m,
            "single_freeze_slot": self.single_freeze_slot,
            "b_prep_backend": self.b_prep_backend,
            "reserve_gib": round(self.reserve_bytes / GIB, 2),
            "compact_b_gib": round(sum(cl.bytes_retained for cl in self.ordered) / GIB, 3),
            "workspace_and_ring_gib": round(self.pool.bytes_allocated() / GIB, 3),
            "last_prep_s": round(self._last_prep_s, 3),
            "counters": counters_snap,
            "circuit_breaker": self.circuit_breaker.snapshot(),
            "win_handover": self.win_handover.snapshot(),
            "fidelity": {
                "checked": len(self.quality),
                "passed": passed,
                "min_cosine_vs_native": min_cos,
                "max_rel_l2_vs_native": max_rel,
            },
            "proofs_saved": proofs_snap,
        }

    def close(self):
        self.win_handover.close()
        for cl in self.ordered:
            cl.release()
        self.pool.clear()
        gc.collect()
        torch.cuda.empty_cache()
