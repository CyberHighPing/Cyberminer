"""Zero-allocation workspace pool and fast GB10 4-stage Pearl launch."""

from dataclasses import dataclass
import torch


@dataclass
class _Workspace:
    codes: torch.Tensor
    scales: torch.Tensor
    root_codes: torch.Tensor
    root_scales: torch.Tensor
    roots: torch.Tensor
    a_keys: torch.Tensor
    stats: torch.Tensor
    alpha_a: torch.Tensor
    beta_a: torch.Tensor
    e1: torch.Tensor
    a_prime: torch.Tensor
    a_peel: torch.Tensor
    flags: torch.Tensor
    summary: torch.Tensor
    c_bad_rows: torch.Tensor
    c_any_bad: torch.Tensor


class StageWorkspacePool:
    """Reusable GPU scratch buffers per (m, k, roots_bytes) on single eager stream."""

    def __init__(self, device: torch.device, max_layers_per_step: int = 512):
        self.device = device
        self._pool: dict[tuple[int, int, int], _Workspace] = {}
        self.step_keys = torch.empty((max_layers_per_step, 32), dtype=torch.uint8, device=device)
        self.step_summaries = torch.zeros(max_layers_per_step, dtype=torch.int32, device=device)

    def get(self, m: int, k: int, roots_bytes: int, R: int) -> _Workspace:
        key = (m, k, roots_bytes)
        ws = self._pool.get(key)
        if ws is not None:
            return ws
        from pearl_gemm import pre_quant_output_shapes

        c_shape, s_shape = pre_quant_output_shapes(m, k)
        d = self.device
        ws = _Workspace(
            codes=torch.empty(c_shape, dtype=torch.int8, device=d),
            scales=torch.empty(s_shape, dtype=torch.bfloat16, device=d),
            root_codes=torch.empty(32, dtype=torch.uint8, device=d),
            root_scales=torch.empty(32, dtype=torch.uint8, device=d),
            roots=torch.empty(roots_bytes, dtype=torch.uint8, device=d),
            a_keys=torch.empty(96, dtype=torch.uint8, device=d),
            stats=torch.empty(2 * (m * k // 512), dtype=torch.float32, device=d),
            alpha_a=torch.empty(m, dtype=torch.bfloat16, device=d),
            beta_a=torch.empty(m, dtype=torch.bfloat16, device=d),
            e1=torch.empty((m, R), dtype=torch.float8_e4m3fn, device=d),
            a_prime=torch.empty((m, k), dtype=torch.float8_e4m3fn, device=d),
            a_peel=torch.empty((m, 2 * R), dtype=torch.bfloat16, device=d),
            flags=torch.empty(m, dtype=torch.uint8, device=d),
            summary=torch.zeros(1, dtype=torch.int32, device=d),
            c_bad_rows=torch.zeros(m, dtype=torch.uint8, device=d),
            c_any_bad=torch.zeros(1, dtype=torch.int32, device=d),
        )
        self._pool[key] = ws
        return ws

    def clear(self):
        self._pool.clear()


_CONFIG_CACHE: dict[tuple, tuple] = {}


def _get_stage_configs(device, m: int, n: int, k: int, committed_device):
    key = (m, n, k, committed_device)
    cached = _CONFIG_CACHE.get(key)
    if cached is not None:
        return cached
    from vllm_miner import pipeline
    from vllm_miner.tuning import device_config_name

    cfgs = pipeline._configs(device_config_name(device), m, n, k, device=committed_device)
    _CONFIG_CACHE[key] = cfgs
    return cfgs


def launch_stages_pooled(
    pool: StageWorkspacePool,
    ctx,
    a_launch: torch.Tensor,
    hit_signal,
    *,
    layer_id: int,
    step_slot: int,
    record_hits: bool = True,
    c_out: torch.Tensor | None = None,
):
    """Exact official 4-stage Pearl launch using preallocated reusable workspace and GB10 configs.

    Returns (ws, c_out) where ws holds (stats, alpha_a, a_prime, a_peel, a_keys, flags, summary)
    and pool.step_keys[step_slot] receives the 32-byte pow_key on GPU (zero D2H sync).
    """
    from pearl_gemm import (
        R,
        mixed_gemm,
        noisy_quant,
        pre_quant,
        tensor_hash_plus_stats,
        tensor_hash_workspace_bytes,
    )

    device = a_launch.device
    m, k = a_launch.shape
    n = ctx.b_prime.shape[0]
    prequant_cfg, commit_cfg, prepare_cfg, gemm_cfg = _get_stage_configs(
        device, m, n, k, ctx.config.device
    )
    roots_bytes = tensor_hash_workspace_bytes(m, k, commit_cfg)
    ws = pool.get(m, k, roots_bytes, R)

    pre_quant(a_launch, ws.codes, ws.scales, config=prequant_cfg)
    tensor_hash_plus_stats(
        ws.codes,
        ws.scales,
        ctx.key_a_dev,
        ctx.seed_b_dev,
        ws.root_codes,
        ws.root_scales,
        ws.roots,
        ws.a_keys,
        ws.stats,
        p_a=ctx.config.p_a(m),
        config=commit_cfg,
    )
    noise_key_a = ws.a_keys[32:64]
    pow_key = ws.a_keys[64:96]
    pool.step_keys[step_slot].copy_(pow_key)

    noisy_quant(
        ws.codes,
        ws.scales,
        noise_key_a,
        ws.stats,
        ctx.f1_hl,
        ctx.f2,
        ws.alpha_a,
        ws.beta_a,
        ws.e1,
        ws.a_prime,
        ws.a_peel,
        config=prepare_cfg,
    )

    if c_out is None:
        c_out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    mixed_gemm(
        ws.a_prime,
        ctx.b_prime,
        ws.a_peel,
        ctx.b_peel,
        ws.alpha_a,
        ctx.inv_alpha_b,
        pow_key,
        ctx.threshold_dev,
        c_out,
        hit_signal,
        ws.codes,
        ws.scales,
        ctx.seed_b_dev,
        config=gemm_cfg,
        layer_id=layer_id,
        record_hits=record_hits,
    )
    return ws, c_out
