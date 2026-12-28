#!/usr/bin/env python3
"""Production OpenAI-compatible vLLM + Pearl V4 Joint-Mining Server for NVIDIA GB10.

Optimized for NVIDIA GB10 (sm_121, 121 GiB unified memory) serving Qwen3.8-27B-FP8:
  - FULL_DECODE_ONLY CUDA Graphs (mode=0, capture sizes 1..8) -> ~+80% decode throughput
  - Prefill batch size 4096 + FlashAttention 2 -> faster prefill & 60+ TH/s SM121 Pearl GEMM
  - Up to all 256 fused FP8 linear projections (= 400 HF projections, 2.13x MAC/token)
  - Startup prewarm of resident Compact B cache + CuTe-DSL/Triton JIT kernels
  - Fast direct FP8->BF16 dequant (14x-42x), pooled zero-alloc workspaces, fused SwiGLU guard
  - Periodic stats snapshot & clean SIGTERM/SIGINT shutdown receipt
"""

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback


DEFAULT_MODEL_ALIAS = "pearl-qwen"
FROZEN_ISSUE = os.environ.get("PEARL_ISSUED_JSON", "/feed/issued.json")

PRESET_DEFAULTS = {
    "gate_up": {"compact_gib": 12, "reserve_gib": 32},
    "mlp": {"compact_gib": 18, "reserve_gib": 32},
    "mlp+gdn": {"compact_gib": 22, "reserve_gib": 24},
    "all": {"compact_gib": 24, "reserve_gib": 24},
}


async def _lifecycle(engine, ns):
    out_dir = Path(ns.state_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "live_stats.json"

    def write_json(path: Path, data: dict):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    activated = False
    t_start = time.monotonic()
    prewarm_info = None
    try:
        if ns.pearl:
            defaults = PRESET_DEFAULTS[ns.families]
            compact_gib = ns.compact_gib if ns.compact_gib is not None else defaults["compact_gib"]
            reserve_gib = ns.reserve_gib if ns.reserve_gib is not None else defaults["reserve_gib"]
            kw = dict(
                mode="joint",
                issued=ns.issued,
                candidate_dir=str(Path(ns.candidate_dir)),
                job_mode=ns.job_mode,
                families=ns.families,
                layers=ns.layers,
                compact_gib=compact_gib,
                reserve_gib=reserve_gib,
                use_fast_dequant=True,
                use_fused_swiglu=True,
                use_gb10_autotune=True,
                use_row_ledger=True,
                use_pipelined_guard=True,
                use_fast_norm=True,
                use_satfinite_guard=True,
                use_split_native=True,
            )
            act = (await engine.collective_rpc("pearl_opt_activate", kwargs=kw, timeout=180))[0]
            activated = True
            print(
                f"[serve_opt_vllm] Pearl V4 activated: families={ns.families} "
                f"projs={act['selected_projection_count']} compact_gib={compact_gib} "
                f"reserve_gib={reserve_gib} job_mode={ns.job_mode}",
                flush=True,
            )
            if not ns.no_prewarm:
                jit_ms = [1024, 2048, 4096] if ns.batch >= 4096 else [1024, 2048]
                prewarm_info = (
                    await engine.collective_rpc(
                        "pearl_opt_prewarm_b",
                        kwargs={"warmup_jit": True, "jit_ms": jit_ms},
                        timeout=420,
                    )
                )[0]
                print(f"[serve_opt_vllm] Prewarm complete: {prewarm_info}", flush=True)
            t_start = time.monotonic()

        write_json(
            stats_path,
            {
                "status": "serving",
                "pearl_enabled": ns.pearl,
                "families": ns.families if ns.pearl else "native",
                "prewarm": prewarm_info,
                "started_unix": time.time(),
            },
        )
        print(
            f"[serve_opt_vllm] Ready on http://{ns.host}:{ns.port}/v1 (model={ns.served_model_name})",
            flush=True,
        )

        while True:
            await asyncio.sleep(ns.stats_interval)
            if activated:
                st = (await engine.collective_rpc("pearl_opt_stats", timeout=60))[0]
                elapsed = max(time.monotonic() - t_start, 1e-6)
                macs = (st.get("official") or {}).get("work", {}).get("unique_macs", 0)
                snap = {
                    "status": "serving",
                    "uptime_s": round(elapsed, 2),
                    "service_th_s": round((macs / elapsed) / 1e12, 4),
                    "unique_macs": macs,
                    "prewarm": prewarm_info,
                    "worker": st,
                }
                write_json(stats_path, snap)
    except asyncio.CancelledError:
        if activated:
            try:
                final = (await engine.collective_rpc("pearl_opt_deactivate", timeout=120))[0]
                elapsed = max(time.monotonic() - t_start, 1e-6)
                macs = (final.get("official") or {}).get("work", {}).get("unique_macs", 0)
                write_json(
                    out_dir / "final_receipt.json",
                    {
                        "status": "stopped",
                        "uptime_s": round(elapsed, 2),
                        "service_th_s": round((macs / elapsed) / 1e12, 4),
                        "unique_macs": macs,
                        "prewarm": prewarm_info,
                        "worker": final,
                    },
                )
                print(
                    f"[serve_opt_vllm] Shutdown receipt saved: unique_macs={macs:,} "
                    f"avg_th_s={(macs / elapsed) / 1e12:.4f}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[serve_opt_vllm] Shutdown deactivate warning: {exc}", flush=True)
        raise
    except Exception as exc:
        print(f"[serve_opt_vllm] FATAL lifecycle error (mining inactive): {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        try:
            write_json(stats_path, {"status": "error", "error": f"{type(exc).__name__}: {exc}", "unix": time.time()})
        except OSError:
            pass
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/model")
    p.add_argument("--served-model-name", default=DEFAULT_MODEL_ALIAS)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8130)
    p.add_argument("--max-len", type=int, default=262144)
    p.add_argument("--max-seqs", type=int, default=6)
    p.add_argument("--batch", type=int, default=4102)
    p.add_argument("--kv-gib", type=int, default=18)
    p.add_argument("--eager", action="store_true", help="Disable FULL_DECODE_ONLY CUDA Graphs")
    p.add_argument("--no-pearl", dest="pearl", action="store_false", default=True)
    p.add_argument("--families", choices=tuple(PRESET_DEFAULTS), default="all")
    p.add_argument("--layers", type=int, default=64)
    p.add_argument("--compact-gib", type=int, default=None)
    p.add_argument("--reserve-gib", type=int, default=None)
    p.add_argument("--job-mode", choices=("frozen", "live"), default="live")
    p.add_argument("--issued", default=FROZEN_ISSUE)
    p.add_argument("--candidate-dir", default="/opt_out/candidates")
    p.add_argument("--state-dir", default="/opt_out")
    p.add_argument("--stats-interval", type=float, default=30.0)
    p.add_argument("--no-prewarm", action="store_true")
    p.add_argument("--tool-call-parser", default="none", help="e.g. qwen3_coder for agentic OpenAI tool calling")
    p.add_argument("--reasoning-parser", default="none", help="e.g. qwen3 for separated reasoning output")
    ns = p.parse_args()

    if ns.compact_gib is not None and not 4 <= ns.compact_gib <= 40:
        p.error("--compact-gib must be an int in [4, 40]")
    if ns.reserve_gib is not None and not 16 <= ns.reserve_gib <= 48:
        p.error("--reserve-gib must be an int in [16, 48]")
    if ns.pearl and not ns.issued:
        p.error("Dual-mining requires --issued PATH (or PEARL_ISSUED_JSON), or --no-pearl")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from runtime_guards import limit_parallel_compiles
    limit_parallel_compiles()

    import uvloop
    from vllm.entrypoints.openai import api_server

    orig_build = api_server.build_async_engine_client

    @asynccontextmanager
    async def wrapped(*args, **kwargs):
        async with orig_build(*args, **kwargs) as engine:
            task = asyncio.create_task(_lifecycle(engine, ns))

            def _on_done(t: asyncio.Task):
                if t.cancelled():
                    return
                exc = t.exception()
                if exc is not None:
                    print(
                        f"[serve_opt_vllm] Lifecycle task exited with {type(exc).__name__}: {exc}; stopping server",
                        file=sys.stderr,
                        flush=True,
                    )
                    os.kill(os.getpid(), signal.SIGTERM)

            task.add_done_callback(_on_done)
            try:
                yield engine
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass

    api_server.build_async_engine_client = wrapped

    capture_sizes = list(range(1, max(ns.max_seqs, 8) + 1))
    args = [
        "--model", ns.model,
        "--tokenizer", ns.model,
        "--served-model-name", ns.served_model_name,
        "--host", ns.host,
        "--port", str(ns.port),
        "--dtype", "bfloat16",
        "--quantization", "fp8",
        "--load-format", "safetensors",
        "--language-model-only",
        "--limit-mm-per-prompt", '{"image":0,"video":0}',
        "--no-async-scheduling",
        "--max-model-len", str(ns.max_len),
        "--max-num-seqs", str(ns.max_seqs),
        "--max-num-batched-tokens", str(ns.batch),
        "--kv-cache-memory-bytes", str(ns.kv_gib * 2**30),
        "--gpu-memory-utilization", "0.50",
        "--attention-backend", "FLASH_ATTN",
        "--block-size", "256",
        "--additional-config", json.dumps({"gdn_prefill_backend": "triton"}),
        "--worker-extension-cls", "worker_opt.OptPearlWorkerExtension",
        "--disable-uvicorn-access-log",
        "--enable-prompt-tokens-details",
        "--uvicorn-log-level", "warning",
    ]
    if ns.reasoning_parser and ns.reasoning_parser.lower() != "none":
        args.extend(["--reasoning-parser", ns.reasoning_parser])
    if ns.tool_call_parser and ns.tool_call_parser.lower() != "none":
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", ns.tool_call_parser])
    if ns.eager:
        args.append("--enforce-eager")
    else:
        cc = json.dumps({
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": capture_sizes,
        })
        args.extend(["--compilation-config", cc])

    api_server.cli_env_setup()
    parser = api_server.make_arg_parser(api_server.FlexibleArgumentParser())
    flags = parser.parse_args(args)
    api_server.validate_parsed_serve_args(flags)
    uvloop.run(api_server.run_server(flags))


if __name__ == "__main__":
    main()
