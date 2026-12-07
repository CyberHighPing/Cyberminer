"""Fused read-only checks over the original Pearl tensors; no GEMM operand is changed."""

import torch
import triton
import triton.language as tl


@triton.jit
def _flags(
    STATS,
    ALPHA,
    PRIME,
    PEEL,
    SRC,
    C,
    INV,
    OUT,
    K: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    SP0: tl.constexpr,
    SP1: tl.constexpr,
    SL0: tl.constexpr,
    SL1: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SC0: tl.constexpr,
    SC1: tl.constexpr,
    B_SIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # Match the official scalar ascending accumulation of the 512-column chunk
    # sumsq partials. The BF16 L2 grid clears two low BF16 mantissa bits.
    ss = tl.full((), 0, tl.float32)
    for j in tl.static_range(0, K // 512):
        ss = ss + tl.load(STATS + row * (K // 512) * 2 + 2 * j).to(tl.float32)
    rms = tl.sqrt_rn(tl.div_rn(ss, tl.full((), K, tl.float32)))
    bits = rms.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    gr = ((bits.to(tl.uint32) + 2) & 0xFFFC).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    scaled = tl.maximum(gr, 2.0**-32) * tl.load(ALPHA + row).to(tl.float32)
    floor_ok = (ss >= 0) & (ss < float("inf")) & (scaled >= 4.0) & (scaled < float("inf"))
    lane = tl.arange(0, BLOCK)
    bad_noise = tl.full((BLOCK,), 0, tl.int32)
    bad_src = tl.full((BLOCK,), 0, tl.int32)
    for block in range(triton.cdiv(K, BLOCK)):
        col = block * BLOCK + lane
        byte = tl.load(PRIME + row * SP0 + col * SP1, mask=col < K, other=0)
        bad_noise |= ((byte & 0x7F) == 0x7F).to(tl.int32)
        if not B_SIDE:
            sx = tl.load(SRC + row * SX0 + col * SX1, mask=col < K, other=0)
            bad_src |= ((sx & 0x7F80) == 0x7F80).to(tl.int32)
    for block in tl.static_range(0, triton.cdiv(P, BLOCK)):
        col = block * BLOCK + lane
        peel = tl.load(PEEL + row * SL0 + col * SL1, mask=col < P, other=0)
        bad_noise |= ((peel & 0x7F80) == 0x7F80).to(tl.int32)
    if B_SIDE:
        inv = tl.load(INV + row).to(tl.float32)
        other_ok = (inv > 0) & (inv < float("inf"))
    else:
        other_ok = tl.full((), True, tl.int1)
        for block in range(triton.cdiv(N, BLOCK)):
            col = block * BLOCK + lane
            cv = tl.load(C + row * SC0 + col * SC1, mask=col < N, other=0)
            bad_noise |= ((cv & 0x7F80) == 0x7F80).to(tl.int32)
    finite = (tl.sum(bad_noise, axis=0) == 0) & other_ok
    src_ok = tl.sum(bad_src, axis=0) == 0
    flag = floor_ok.to(tl.int32) | (finite.to(tl.int32) << 1) | (src_ok.to(tl.int32) << 2)
    tl.store(OUT + row, flag.to(tl.uint8))


def row_flags(stats, alpha, prime, peel, *, inputs=None, result=None, inv=None):
    is_b = inv is not None
    if (
        (inputs is None) != is_b
        or (result is None) != is_b
        or prime.dtype != torch.float8_e4m3fn
        or peel.dtype != torch.bfloat16
        or alpha.dtype != torch.bfloat16
        or stats.dtype != torch.float32
    ):
        raise ValueError("Wrong operand-role tensors for the compact row check")
    available, k = prime.shape
    p = peel.shape[1]
    rows = available if is_b else inputs.shape[0]
    if (
        k % 512
        or len(alpha) != available
        or peel.shape[0] != available
        or rows > available
        or stats.numel() != 2 * available * (k // 512)
        or not stats.is_contiguous()
        or not alpha.is_contiguous()
    ):
        raise ValueError("Wrong row/commit-stat geometry")
    if is_b:
        if inv.shape != (rows,) or not inv.is_contiguous() or inv.dtype != torch.float32:
            raise ValueError("Expected contiguous B reciprocal scales")
        src = out = peel.view(torch.uint16)
        n = 0
    else:
        if (
            inputs.shape != (rows, k)
            or result.shape[0] < rows
            or inputs.dtype != torch.bfloat16
            or result.dtype != torch.bfloat16
        ):
            raise ValueError("Invalid source activation or serving output")
        src = inputs.view(torch.uint16)
        out = result.view(torch.uint16)
        n = result.shape[1]
        inv = alpha  # compile-time dead for activation checks
    flags = torch.empty(rows, dtype=torch.uint8, device=prime.device)
    _flags[(rows,)](
        stats,
        alpha,
        prime.view(torch.uint8),
        peel.view(torch.uint16),
        src,
        out,
        inv,
        flags,
        k,
        n,
        p,
        *prime.stride(),
        *peel.stride(),
        *src.stride(),
        *out.stride(),
        is_b,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return flags
