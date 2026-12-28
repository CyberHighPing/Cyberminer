#!/usr/bin/env python3
"""OpenAI-compatible vLLM + Pearl V4 Joint-Mining Server for Qwen4-35B-A3B-FP8 on NVIDIA GB10 (SM121)."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import ipaddress
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

DEFAULT_MODEL = os.environ.get("QWEN4_MODEL_DIR", "/models/Qwen4-35B-A3B-FP8")
DEFAULT_STATE_DIR = os.environ.get("PEARL_STATE_DIR", "./state/qwen4")
DEFAULT_ALIAS = "pearl-qwen4"

PRESET_DEFAULTS = {
    "gdn": {"compact_gib": 3, "reserve_gib": 16},
    "qsa": {"compact_gib": 2, "reserve_gib": 16},
    "attn": {"compact_gib": 4, "reserve_gib": 16},
    "shared": {"compact_gib": 2, "reserve_gib": 16},
    "ple": {"compact_gib": 2, "reserve_gib": 16},
    "attn+ple": {"compact_gib": 4, "reserve_gib": 16},
    "all": {"compact_gib": 4, "reserve_gib": 16},
}

ALLOWED_ADMIN_ACTIVATE_KEYS = frozenset({
    "mode", "issued", "candidate_dir", "job_mode", "families", "layers",
    "compact_gib", "reserve_gib", "use_fast_dequant", "use_fused_swiglu",
    "use_gb10_autotune", "use_row_ledger", "use_pipelined_guard",
    "use_fast_norm", "use_satfinite_guard", "use_split_native",
    "use_fast_hc_triton", "moe_w13_layers", "moe_min_m", "moe_reserve_gib",
    "reset_ledger",
})
ALLOWED_ADMIN_PREWARM_KEYS = frozenset({"warmup_jit", "jit_ms"})
ALLOWED_ADMIN_PROFILE_KEYS = frozenset({"enable", "min_rows"})


def _is_loopback_host(host: str) -> bool:
    h = host.strip().lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


async def _lifecycle(engine, ns, state_box):
    out_dir = Path(ns.state_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "live_stats.json"
    state_box["engine"] = engine

    def write_json(path: Path, data: dict):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    activated = False
    t_start = time.monotonic()
    prewarm_info = None
    try:
        if ns.pearl and not ns.admin:
            defaults = PRESET_DEFAULTS[ns.families]
            compact_gib = ns.compact_gib if ns.compact_gib is not None else defaults["compact_gib"]
            default_res = 8 if ns.moe_w13_layers > 0 else defaults["reserve_gib"]
            reserve_gib = ns.reserve_gib if ns.reserve_gib is not None else default_res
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
                use_fast_norm=False,
                use_satfinite_guard=True,
                use_split_native=False,
                use_fast_hc_triton=True,
                moe_w13_layers=ns.moe_w13_layers,
                moe_min_m=ns.moe_min_m,
                moe_reserve_gib=(
                    float(reserve_gib) + 4.5
                    if (ns.moe_w13_layers > 0 and ns.moe_reserve_gib is None)
                    else ns.moe_reserve_gib
                ),
            )
            act = (await engine.collective_rpc("pearl_opt_activate", kwargs=kw, timeout=180))[0]
            activated = True
            print(
                f"[serve_qwen4_vllm] Pearl V4 activated: families={ns.families} "
                f"projs={act['selected_projection_count']} moe_w13_layers={ns.moe_w13_layers} "
                f"shapes={act.get('discovered_shapes')} "
                f"compact_gib={compact_gib} reserve_gib={reserve_gib} job_mode={ns.job_mode}",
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
                print(f"[serve_qwen4_vllm] Prewarm complete: {prewarm_info}", flush=True)
            t_start = time.monotonic()

        write_json(
            stats_path,
            {
                "status": "serving",
                "model": ns.served_model_name,
                "pearl_enabled": bool(ns.pearl and not ns.admin),
                "admin_mode": bool(ns.admin),
                "families": ns.families if (ns.pearl and not ns.admin) else "native",
                "moe_w13_layers": ns.moe_w13_layers if (ns.pearl and not ns.admin) else 0,
                "prewarm": prewarm_info,
                "started_unix": time.time(),
            },
        )
        print(
            f"[serve_qwen4_vllm] Ready on http://{ns.host}:{ns.port}/v1 (model={ns.served_model_name}, admin={ns.admin})",
            flush=True,
        )

        while True:
            await asyncio.sleep(ns.stats_interval)
            if activated:
                st = (await engine.collective_rpc("pearl_opt_stats", timeout=60))[0]
                elapsed = max(time.monotonic() - t_start, 1e-6)
                macs = (st.get("official") or {}).get("work", {}).get("unique_macs", 0)
                moe_macs = (st.get("moe") or {}).get("counters", {}).get("unique_macs", 0)
                snap = {
                    "status": "serving",
                    "uptime_s": round(elapsed, 2),
                    "service_th_s": round((macs / elapsed) / 1e12, 4),
                    "unique_macs": macs,
                    "moe_unique_macs": moe_macs,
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
                moe_macs = (final.get("moe") or {}).get("counters", {}).get("unique_macs", 0)
                write_json(
                    out_dir / "final_receipt.json",
                    {
                        "status": "stopped",
                        "uptime_s": round(elapsed, 2),
                        "service_th_s": round((macs / elapsed) / 1e12, 4),
                        "unique_macs": macs,
                        "moe_unique_macs": moe_macs,
                        "prewarm": prewarm_info,
                        "worker": final,
                    },
                )
            except Exception as exc:
                print(f"[serve_qwen4_vllm] Shutdown deactivate warning: {exc}", flush=True)
        raise
    except Exception as exc:
        print(f"[serve_qwen4_vllm] FATAL lifecycle error (mining inactive): {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        try:
            write_json(stats_path, {"status": "error", "error": f"{type(exc).__name__}: {exc}", "unix": time.time()})
        except OSError:
            pass
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--served-model-name", default=DEFAULT_ALIAS)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8131)
    p.add_argument("--max-len", type=int, default=65536)
    p.add_argument("--max-seqs", type=int, default=8)
    p.add_argument("--batch", type=int, default=4232, help="4232 for default 2112 hybrid block_size; use --block-size 4096 --batch 4102 for 1M zero-tail prefill")
    p.add_argument("--block-size", type=int, default=None, help="Set 4096 for exact M=4096 1M-context alignment with prefix caching")
    p.add_argument("--no-prefix-cache", action="store_true")
    p.add_argument("--gpu-mem", type=float, default=0.68)
    p.add_argument(
        "--kv-gib",
        type=float,
        default=None,
        help="Optional explicit KV cache memory cap in GiB (e.g. 6..8 to free RAM for all 40 routed MoE w13 layers)",
    )
    p.add_argument("--eager", action="store_true", help="Disable FULL_DECODE_ONLY CUDA Graphs")
    p.add_argument("--no-pearl", dest="pearl", action="store_false", default=True)
    p.add_argument("--admin", action="store_true", help="Expose loopback-only /pearl/* admin RPC endpoints")
    p.add_argument(
        "--allow-remote-admin",
        action="store_true",
        help="Unsafe: allow --admin with a non-loopback --host (endpoints are unauthenticated)",
    )
    p.add_argument("--families", choices=tuple(PRESET_DEFAULTS), default="attn+ple")
    p.add_argument("--layers", type=int, default=40)
    p.add_argument(
        "--moe-w13-layers",
        type=int,
        default=0,
        help="Max routed MoE w13 layers to mine (0..40, ~545 MiB/layer; auto-capped by --moe-reserve-gib to prevent dense cache thrashing)",
    )
    p.add_argument("--moe-min-m", type=int, choices=(1024, 2048, 4096), default=1024, help="Minimum window M for routed MoE mining")
    p.add_argument(
        "--moe-reserve-gib",
        type=float,
        default=None,
        help="Steady-state post-prep free unified memory floor (GiB) for MoE packing (default: reserve_gib + 4.5)",
    )
    p.add_argument("--compact-gib", type=int, default=None)
    p.add_argument("--reserve-gib", type=int, default=None)
    p.add_argument("--job-mode", choices=("frozen", "live"), default="live")
    p.add_argument("--issued", default=os.environ.get("PEARL_ISSUED_JSON"))
    p.add_argument("--live-local", action="store_true", help="Start local LiveFeedThread against loopback pearld RPC")
    p.add_argument("--candidate-dir", default=None, help="Directory for winning candidates (defaults to PEARL_CANDIDATE_DIR or <state-dir>/candidates)")
    p.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    p.add_argument("--stats-interval", type=float, default=30.0)
    p.add_argument("--no-prewarm", action="store_true")
    p.add_argument("--reasoning-parser", default="none", help="e.g. qwen4")
    p.add_argument("--tool-call-parser", default="none", help="e.g. qwen4 for agentic OpenAI tool calling")
    ns = p.parse_args()

    if not 0 <= ns.moe_w13_layers <= 40:
        p.error("--moe-w13-layers must be between 0 and 40")
    if ns.compact_gib is not None and not 2 <= ns.compact_gib <= 40:
        p.error("--compact-gib must be an int in [2, 40]")
    if ns.reserve_gib is not None and not 8 <= ns.reserve_gib <= 48:
        p.error("--reserve-gib must be an int in [8, 48]")
    if ns.kv_gib is not None and (not math.isfinite(ns.kv_gib) or ns.kv_gib <= 0):
        p.error("--kv-gib must be a finite number > 0")
    if ns.live_local and not ns.pearl:
        p.error("--live-local cannot be combined with --no-pearl")
    if ns.pearl and not ns.admin and not ns.live_local and not ns.issued:
        p.error("Dual-mining requires --live-local, --issued PATH (or PEARL_ISSUED_JSON), or --no-pearl")
    if ns.admin and not _is_loopback_host(ns.host):
        if not ns.allow_remote_admin:
            p.error("--admin exposes unauthenticated control endpoints and requires loopback --host (pass --allow-remote-admin to override)")
        print(
            f"[serve_qwen4_vllm] WARNING: exposing unauthenticated /pearl/* admin endpoints on non-loopback host {ns.host}",
            file=sys.stderr,
            flush=True,
        )
    if ns.candidate_dir is None:
        ns.candidate_dir = os.environ.get("PEARL_CANDIDATE_DIR") or str(Path(ns.state_dir) / "candidates")

    os.environ.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "1800")
    os.environ.setdefault("VLLM_USE_RUST_FRONTEND", "0")
    os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from runtime_guards import limit_parallel_compiles
    limit_parallel_compiles()

    live_feed = None
    if ns.live_local:
        import signal as _sig
        from live_solo_bridge import DEFAULT_MODEL_LABELS, LiveFeedThread

        model_rev = os.environ.get("PEARL_MODEL_REV", "").strip() or DEFAULT_MODEL_LABELS["qwen4"]
        feed_dir = Path(ns.state_dir) / "live_feed"
        feed_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        live_feed = LiveFeedThread(
            feed_dir,
            Path(ns.candidate_dir),
            profile="qwen4",
            model_rev=model_rev,
            auto_submit=True,
            receipt_dir=Path(ns.state_dir),
            on_need_memory=lambda: os.kill(os.getpid(), _sig.SIGTERM),
        )
        live_feed.start()
        ns.issued = str(live_feed.issued_path)
        ns.job_mode = "live"
        print(
            f"[serve_qwen4_vllm] LiveFeedThread ready (height={live_feed.last_height}) -> {live_feed.issued_path}",
            flush=True,
        )

    import uvloop
    from fastapi import HTTPException, Request
    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.common.startup import cli_env_setup
    from vllm.entrypoints.launchers.api_server import entry as api_entry
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    state_box = {"engine": None}
    orig_build = api_entry.build_async_engine_client
    orig_build_app = api_entry.build_app

    @asynccontextmanager
    async def wrapped_build(*args, **kwargs):
        async with orig_build(*args, **kwargs) as engine:
            task = asyncio.create_task(_lifecycle(engine, ns, state_box))

            def _on_done(t: asyncio.Task):
                if t.cancelled():
                    return
                exc = t.exception()
                if exc is not None:
                    print(
                        f"[serve_qwen4_vllm] Lifecycle task exited with {type(exc).__name__}: {exc}; stopping server",
                        file=sys.stderr,
                        flush=True,
                    )
                    import signal as _sig
                    os.kill(os.getpid(), _sig.SIGTERM)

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

    def wrapped_build_app(args, *rest, **kw):
        app = orig_build_app(args, *rest, **kw)
        if ns.admin:
            def _require_engine():
                eng = state_box["engine"]
                if eng is None:
                    raise HTTPException(status_code=503, detail="Engine is still initializing")
                return eng

            def _checked_body(body, allowed: frozenset[str]) -> dict:
                if not isinstance(body, dict):
                    raise HTTPException(status_code=400, detail="JSON body must be an object")
                unknown = sorted(set(body) - allowed)
                if unknown:
                    raise HTTPException(status_code=400, detail=f"Unsupported parameter(s): {unknown}")
                return body

            @app.post("/pearl/activate")
            async def pearl_activate(req: Request):
                body = _checked_body(await req.json(), ALLOWED_ADMIN_ACTIVATE_KEYS)
                return (await _require_engine().collective_rpc("pearl_opt_activate", kwargs=body, timeout=180))[0]

            @app.post("/pearl/prewarm")
            async def pearl_prewarm(req: Request):
                body = _checked_body(await req.json(), ALLOWED_ADMIN_PREWARM_KEYS)
                return (await _require_engine().collective_rpc("pearl_opt_prewarm_b", kwargs=body, timeout=420))[0]

            @app.get("/pearl/stats")
            async def pearl_stats():
                return (await _require_engine().collective_rpc("pearl_opt_stats", timeout=60))[0]

            @app.post("/pearl/deactivate")
            async def pearl_deactivate():
                return (await _require_engine().collective_rpc("pearl_opt_deactivate", timeout=120))[0]

            @app.post("/pearl/reset_prefix_cache")
            async def pearl_reset_prefix_cache():
                await _require_engine().reset_prefix_cache(reset_running_requests=False)
                return {"ok": True}

            @app.post("/pearl/profile")
            async def pearl_profile(req: Request):
                body = _checked_body(await req.json(), ALLOWED_ADMIN_PROFILE_KEYS)
                return (await _require_engine().collective_rpc("pearl_opt_profile", kwargs=body, timeout=120))[0]
        return app

    api_entry.build_async_engine_client = wrapped_build
    api_entry.build_app = wrapped_build_app

    capture_sizes = list(range(1, max(ns.max_seqs, 8) + 1))
    args = [
        "--model", ns.model,
        "--tokenizer", ns.model,
        "--served-model-name", ns.served_model_name,
        "--trust-remote-code",
        "--host", ns.host,
        "--port", str(ns.port),
        "--dtype", "bfloat16",
        "--load-format", "safetensors",
        "--language-model-only",
        "--tensor-parallel-size", "1",
        "--no-async-scheduling",
        *(["--no-enable-prefix-caching"] if ns.no_prefix_cache else ["--enable-prefix-caching"]),
        *(["--block-size", str(ns.block_size)] if ns.block_size is not None else []),
        "--disable-flashinfer-autotune",
        "--additional-config", json.dumps({"gdn_prefill_backend": "triton"}),
        "--kv-cache-dtype", "fp8",
        "--attention-config.indexer_kv_dtype", "fp8",
        "--gpu-memory-utilization", str(ns.gpu_mem),
        *(["--kv-cache-memory-bytes", str(int(ns.kv_gib * (1 << 30)))] if ns.kv_gib is not None else []),
        "--max-model-len", str(ns.max_len),
        "--max-num-seqs", str(ns.max_seqs),
        "--max-num-batched-tokens", str(ns.batch),
        "--worker-extension-cls", "worker_opt_qwen4.OptPearlWorkerExtension",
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

    try:
        cli_env_setup()
        parser = make_arg_parser(FlexibleArgumentParser())
        flags = parser.parse_args(args)
        api_entry.configure_logging_from_args(flags)
        validate_parsed_serve_args(flags)
        uvloop.run(api_entry.run_server(flags))
    finally:
        if live_feed is not None:
            live_feed.stop()


if __name__ == "__main__":
    main()
