#!/usr/bin/env python3
"""Generic sandboxed Docker launcher for GB10 (SM121) Qwen3.8-27B-FP8 vLLM + Pearl V4 (v4).

All host paths and runtime options are configured via CLI flags or environment variables
(see `.env.example`). No host-specific paths, usernames, or credentials are hardcoded.
"""

import argparse
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import time

TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _env_path(name: str, default: str | None = None) -> str | None:
    val = os.environ.get(name, default)
    return str(Path(val).expanduser().resolve()) if val else None


def _acquire_optional_lease(lease_path: Path | None, tag: str, token: str):
    if lease_path is None:
        return None
    if os.path.lexists(lease_path):
        raise RuntimeError(f"Idle lease already exists: {lease_path}")
    lease_dir = Path(f"/run/user/{os.getuid()}/pearl-vllm-leases")
    lease_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = lease_dir / f"{tag}-{token}"
    dest.write_bytes(token.encode())
    try:
        os.symlink(dest, lease_path)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return dest


def _release_optional_lease(lease_path: Path | None, dest: Path | None):
    if lease_path is None or dest is None:
        return
    try:
        if lease_path.is_symlink() and os.readlink(lease_path) == str(dest):
            lease_path.unlink()
    except OSError:
        pass
    try:
        if dest.exists():
            dest.unlink()
    except OSError:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", default=os.environ.get("PEARL_VLLM_IMAGE", "vllm-pearl-gb10:latest"))
    p.add_argument("--python-bin", default=os.environ.get("PEARL_CONTAINER_PYTHON", "python3"))
    p.add_argument("--model-dir", default=_env_path("MODEL_DIR"), required=not os.environ.get("MODEL_DIR"))
    p.add_argument("--pearl-build-dir", default=_env_path("PEARL_BUILD_DIR"), required=not os.environ.get("PEARL_BUILD_DIR"))
    p.add_argument(
        "--vllm-worker-dir",
        default=_env_path("VLLM_WORKER_DIR"),
        required=False,
        help="Optional override directory for worker helper modules (defaults to bundled files in this folder)",
    )
    p.add_argument("--feed-dir", default=_env_path("PEARL_FEED_DIR"), help="Read-only dir containing issued.json (required unless --no-pearl)")
    p.add_argument("--candidate-dir", default=_env_path("PEARL_CANDIDATE_DIR"), help="Optional host dir for winning candidates (defaults to <state-dir>/<tag>-<ts>/candidates)")
    p.add_argument("--native-dir", default=_env_path("PEARL_NATIVE_DIR"), help="Optional host dir containing pearl_mining*.so")
    p.add_argument("--state-dir", default=_env_path("PEARL_STATE_DIR", "./state"))
    p.add_argument("--cache-dir", default=_env_path("PEARL_CACHE_DIR", "./cache"))
    p.add_argument("--idle-lease-file", default=os.environ.get("IDLE_LEASE_FILE"), help="Optional symlink lease path to pause an idle GPU workload")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8130)
    p.add_argument("--families", choices=("gate_up", "mlp", "mlp+gdn", "all"), default="mlp")
    p.add_argument("--max-len", type=int, default=131072)
    p.add_argument("--max-seqs", type=int, default=6)
    p.add_argument("--batch", type=int, default=4102)
    p.add_argument("--kv-gib", type=int, default=16)
    p.add_argument("--compact-gib", type=int, default=None)
    p.add_argument("--reserve-gib", type=int, default=None)
    p.add_argument("--job-mode", choices=("live", "frozen"), default="live")
    p.add_argument("--no-pearl", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--no-prewarm", action="store_true")
    p.add_argument("--stats-interval", type=float, default=30.0)
    p.add_argument("--tool-call-parser", default="none", help="e.g. qwen3_coder")
    p.add_argument("--reasoning-parser", default="none", help="e.g. qwen3")
    p.add_argument("--mem-gb", type=int, default=90)
    p.add_argument("--cpus", type=int, default=12)
    p.add_argument("--tag", default="pearl-vllm-v4")
    ns = p.parse_args()

    if not TAG_RE.fullmatch(ns.tag):
        raise SystemExit("--tag must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    if not ns.no_pearl and not ns.feed_dir:
        raise SystemExit("--feed-dir (or PEARL_FEED_DIR) is required unless --no-pearl is set")

    code_dir = Path(__file__).resolve().parent
    state_dir = Path(ns.state_dir).resolve()
    cache_dir = Path(ns.cache_dir).resolve()
    out_dir = state_dir / f"{ns.tag}-{int(time.time())}"
    cand_dir = Path(ns.candidate_dir).resolve() if ns.candidate_dir else (out_dir / "candidates")
    for d in (out_dir, cand_dir, cache_dir):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)

    token = secrets.token_hex(12)
    cname = f"pearl-vllm-{ns.tag}-{token[:8]}"
    lease_path = Path(ns.idle_lease_file).expanduser() if ns.idle_lease_file else None

    args = [
        "docker", "create", "--pull=never", "--name", cname,
        "--ipc=private", "--shm-size=8g",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--user", f"{os.getuid()}:{os.getgid()}", "--pids-limit=1024",
        f"--cpus={ns.cpus}", f"--memory={ns.mem_gb}g", f"--memory-swap={ns.mem_gb}g",
        "--ulimit", "core=0",
        "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=6g,mode=1777",
        "--workdir", "/opt",
        "--gpus", "device=0",
        "-p", f"{ns.host}:{ns.port}:{ns.port}",
        "-v", f"{code_dir}:/opt:ro",
        *(["-v", f"{Path(ns.vllm_worker_dir).resolve()}:/app:ro"] if ns.vllm_worker_dir else []),
        "-v", f"{Path(ns.pearl_build_dir).resolve()}:/pearl-build:ro",
        *(["-v", f"{Path(ns.native_dir).resolve()}:/native:ro"] if ns.native_dir else []),
        "-v", f"{Path(ns.model_dir).resolve()}:/model:ro",
        "-v", f"{out_dir}:/opt_out:rw",
        "-v", f"{cand_dir}:/candidates:rw",
        "-v", f"{cache_dir}:/cache:rw",
    ]
    if ns.feed_dir:
        args += ["-v", f"{Path(ns.feed_dir).resolve()}:/feed:ro"]

    env = {
        "HOME": "/cache/home",
        "XDG_CACHE_HOME": "/cache/xdg",
        "HF_HOME": "/cache/hf",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_HOST_IP": "127.0.0.1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER": "0",
        "FLASHINFER_NO_DOWNLOAD": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "4",
        "PEARL_BUILD_DIR": "/pearl-build",
        **({"PEARL_NATIVE_DIR": "/native"} if ns.native_dir else {}),
        "PYTHONPATH": "/app:/opt" if ns.vllm_worker_dir else "/opt",
    }
    for opt_key in (
        "PEARL_NETWORK",
        "PEARL_PIN",
        "PEARL_MODEL_REV",
        "PEARL_VERIFIER_SHA256",
        "PEARL_FROZEN_SHA256",
        "PEARL_VLLM_AFTER_HEIGHT",
        "PEARL_ALLOW_SM120",
        "PEARL_ASYNC_WIN_HANDOVER",
        "PEARL_B_PREP_BACKEND",
        "PEARL_RELEASE_ORIG_WEIGHTS",
        "PEARL_MOE_FREEZE_SLOT",
        "MINER_OFFLINE_JOB_ROTATE_S",
        "MAX_JOBS",
        "FLASHINFER_MAX_JOBS",
    ):
        val = os.environ.get(opt_key, "").strip()
        if val:
            env[opt_key] = val
    for k, v in env.items():
        args += ["--env", f"{k}={v}"]

    serve_args = [
        "--host", "0.0.0.0",
        "--port", str(ns.port),
        "--families", ns.families,
        "--max-len", str(ns.max_len),
        "--max-seqs", str(ns.max_seqs),
        "--batch", str(ns.batch),
        "--kv-gib", str(ns.kv_gib),
        "--job-mode", ns.job_mode,
        "--issued", "/feed/issued.json",
        "--candidate-dir", "/candidates",
        "--state-dir", "/opt_out",
        "--stats-interval", str(ns.stats_interval),
        "--tool-call-parser", ns.tool_call_parser,
        "--reasoning-parser", ns.reasoning_parser,
    ]
    if ns.compact_gib is not None:
        serve_args += ["--compact-gib", str(ns.compact_gib)]
    if ns.reserve_gib is not None:
        serve_args += ["--reserve-gib", str(ns.reserve_gib)]
    if ns.no_pearl:
        serve_args.append("--no-pearl")
    if ns.eager:
        serve_args.append("--eager")
    if ns.no_prewarm:
        serve_args.append("--no-prewarm")

    args += ["--entrypoint", ns.python_bin, ns.image, "-s", "-B", "/opt/serve_opt_vllm.py", *serve_args]

    dest = _acquire_optional_lease(lease_path, ns.tag, token)
    cid = None
    try:
        cid = subprocess.check_output(args, text=True).strip()
        print(f"[launch_docker] serving http://{ns.host}:{ns.port}/v1 (families={ns.families}, batch={ns.batch})", flush=True)
        proc = subprocess.Popen(["docker", "start", "-a", cid])

        def _forward_sig(_signum, _frame):
            if cid:
                subprocess.run(["docker", "kill", "-s", "TERM", cid], capture_output=True)

        signal.signal(signal.SIGINT, _forward_sig)
        signal.signal(signal.SIGTERM, _forward_sig)
        return proc.wait()
    finally:
        if cid:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
        _release_optional_lease(lease_path, dest)


if __name__ == "__main__":
    raise SystemExit(main())
