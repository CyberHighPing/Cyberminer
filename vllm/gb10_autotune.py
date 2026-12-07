"""Measured NVIDIA GB10 (SM121, 48 SMs) autotune configs for pearl_gemm."""

from functools import cache

# Empirically measured on NVIDIA GB10 (cc 12.1, 48 SMs).
# All mixed_gemm winners verified 0.0 max diff vs default 128x128xNone.
GB10_AUTOTUNE_CONFIG = {
    "pre_quant": [
        {"shape": {"m": 1024, "k": 5120}, "threads_per_block": 256, "runtime": 0.0366},
        {"shape": {"m": 2048, "k": 5120}, "threads_per_block": 128, "runtime": 0.1451},
        {"shape": {"m": 4096, "k": 5120}, "threads_per_block": 256, "runtime": 0.3172},
        {"shape": {"m": 1024, "k": 6144}, "threads_per_block": 256, "runtime": 0.0452},
        {"shape": {"m": 2048, "k": 6144}, "threads_per_block": 128, "runtime": 0.1909},
        {"shape": {"m": 4096, "k": 6144}, "threads_per_block": 512, "runtime": 0.3731},
        {"shape": {"m": 1024, "k": 17408}, "threads_per_block": 256, "runtime": 0.264},
        {"shape": {"m": 2048, "k": 17408}, "threads_per_block": 512, "runtime": 0.5242},
        {"shape": {"m": 4096, "k": 17408}, "threads_per_block": 512, "runtime": 1.035},
    ],
    "tensor_hash_plus_stats": [
        # NOTE: sync_loads=True is mandatory on GB10 (SM121) -- sync_loads=False with
        # chunks_per_thread=2 exhibits a non-deterministic async-load Merkle root race.
        {
            "shape": {"m": 1024, "k": 5120},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 128, "chunk_size": 1024, "chunks_per_thread": 1,
            "mad_rot": False, "sync_loads": True, "runtime": 0.084,
        },
        {
            "shape": {"m": 2048, "k": 5120},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 64, "chunk_size": 1024, "chunks_per_thread": 1,
            "mad_rot": False, "sync_loads": True, "runtime": 0.1044,
        },
        {
            "shape": {"m": 4096, "k": 5120},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 64, "chunk_size": 1024, "chunks_per_thread": 1,
            "mad_rot": False, "sync_loads": True, "runtime": 0.1524,
        },
        {
            "shape": {"m": 1024, "k": 6144},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 128, "chunk_size": 1024, "chunks_per_thread": 1,
            "mad_rot": False, "sync_loads": True, "runtime": 0.0883,
        },
        {
            "shape": {"m": 2048, "k": 6144},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 64, "chunk_size": 1024, "chunks_per_thread": 1,
            "mad_rot": False, "sync_loads": True, "runtime": 0.1080,
        },
        {
            "shape": {"m": 4096, "k": 6144},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 64, "chunk_size": 1024, "chunks_per_thread": 2,
            "mad_rot": False, "sync_loads": True, "runtime": 0.1774,
        },
        {
            "shape": {"m": 1024, "k": 17408},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 128, "chunk_size": 1024, "chunks_per_thread": 2,
            "mad_rot": False, "sync_loads": True, "runtime": 0.136,
        },
        {
            "shape": {"m": 2048, "k": 17408},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 128, "chunk_size": 1024, "chunks_per_thread": 2,
            "mad_rot": False, "sync_loads": True, "runtime": 0.2745,
        },
        {
            "shape": {"m": 4096, "k": 17408},
            "threads_per_block": 128, "num_stages": 2, "leaves_per_mt_block": 256,
            "thread_load_size": 128, "chunk_size": 1024, "chunks_per_thread": 2,
            "mad_rot": False, "sync_loads": True, "runtime": 0.55,
        },
    ],
    "noisy_quant": [
        {
            "shape": {"m": 1024, "k": 5120},
            "noise_rows": 64, "noise_bk": 128, "noise_stages": 2,
            "noise_out_stages": 3, "noise_load_mode": "merged", "runtime": 0.0788,
        },
        {
            "shape": {"m": 2048, "k": 5120},
            "noise_rows": 64, "noise_bk": 128, "noise_stages": 2,
            "noise_out_stages": 3, "noise_load_mode": "merged", "runtime": 0.0941,
        },
        {
            "shape": {"m": 4096, "k": 5120},
            "noise_rows": 16, "noise_bk": 256, "noise_stages": 3,
            "noise_out_stages": 2, "noise_load_mode": "ring", "runtime": 0.2489,
        },
        {
            "shape": {"m": 1024, "k": 6144},
            "noise_rows": 32, "noise_bk": 256, "noise_stages": 2,
            "noise_out_stages": 2, "noise_load_mode": "ring", "runtime": 0.0793,
        },
        {
            "shape": {"m": 2048, "k": 6144},
            "noise_rows": 16, "noise_bk": 256, "noise_stages": 3,
            "noise_out_stages": 2, "noise_load_mode": "ring", "runtime": 0.1426,
        },
        {
            "shape": {"m": 4096, "k": 6144},
            "noise_rows": 32, "noise_bk": 256, "noise_stages": 2,
            "noise_out_stages": 2, "noise_load_mode": "ring", "runtime": 0.3065,
        },
        {
            "shape": {"m": 1024, "k": 17408},
            "noise_rows": 16, "noise_bk": 256, "noise_stages": 3,
            "noise_out_stages": 2, "noise_load_mode": "ring", "runtime": 0.21,
        },
        {
            "shape": {"m": 2048, "k": 17408},
            "noise_rows": 16, "noise_bk": 256, "noise_stages": 3,
            "noise_out_stages": 2, "noise_load_mode": "ring", "runtime": 0.4167,
        },
        {
            "shape": {"m": 4096, "k": 17408},
            "noise_rows": 16, "noise_bk": 256, "noise_stages": 3,
            "noise_out_stages": 2, "noise_load_mode": "ring", "runtime": 0.83,
        },
    ],
    "mixed_gemm": [
        {
            "shape": {"m": m, "n": n, "k": k},
            "tile_m": 128, "tile_n": 128,
            **({"tile_k": 128} if m == 4096 else {}),
            "cluster_m": 1, "cluster_n": 1,
            "ltile_rows": 4, "ltile_cols": 64,
            "runtime": 1.0,
        }
        for m in (1024, 2048, 4096)
        for (n, k) in (
            (34816, 5120),
            (5120, 17408),
            (16384, 5120),
            (14336, 5120),
            (5120, 6144),
            (10240, 5120),
            (6144, 5120),
        )
    ],
}


def install_gb10_autotune():
    """Patch vllm_miner.tuning._load_config in memory to serve GB10 tuned records."""
    from vllm_miner import tuning
    from pearl_gemm import autotune as pg_autotune

    orig_vm_load = tuning._load_config
    orig_pg_load = pg_autotune.load_config

    if getattr(tuning, "_gb10_autotune_installed", False):
        return

    @cache
    def patched_vm_load(name: str) -> dict:
        if name == "nvidia_gb10":
            return GB10_AUTOTUNE_CONFIG
        return orig_vm_load(name)

    def patched_pg_load(device_name=None):
        if device_name == "nvidia_gb10":
            return GB10_AUTOTUNE_CONFIG
        if device_name is None:
            import torch
            if torch.cuda.is_available() and "gb10" in torch.cuda.get_device_name(0).lower():
                return GB10_AUTOTUNE_CONFIG
        return orig_pg_load(device_name)

    tuning._load_config = patched_vm_load
    pg_autotune.load_config = patched_pg_load
    tuning._gb10_autotune_installed = True
