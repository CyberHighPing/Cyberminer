"""Run the desktop GeForce RTX 50-series FP8 scanner, offline or with a local Pearl V4 gateway."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time

from cuda_worker import (CHECKPOINT_SETTING, FAST_GEOMETRY, FAST_STRIP_ROWS, FUSED_STREAM_VARIANT,
                         GEOMETRIES, L2B_STREAM_COLS, RTX_5060_STRIP_ROWS, STREAM_COLS, STREAM_ROWS,
                         WIDE_PRESETS, preset_cols, preset_is_l2b, preset_operand_mode, scanner_session)
from hashrate import RateDisplay
from native_scan import Plan, scan_plan, synthetic_headers
from oc_ctrl import (OverclockError, OverclockSession, add_overclock_arguments,
                     build_overclock_config, query_status as query_oc_status)

BUILD = Path(__file__).resolve().parent / "build"
VERSION = "v0.4.0"


class PublicArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse diagnostics may contain the operator's original input.
        self.exit(2, "error: invalid arguments. Use --help for usage.\n")


def arguments(argv=None):
    parser = PublicArgumentParser(prog="fp8miner.py", description=__doc__)
    parser.add_argument("--version", action="version", version=f"Cyberminer {VERSION}")
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("bench", help="measure complete dense synthetic scans on one visible GPU")
    bench.add_argument("--jobs", type=int, default=2, help="number of measured jobs after one warm-up")
    bench.add_argument("--quick", action="store_true", help="use one small complete window for a smoke test")
    mine = commands.add_parser("mine", help="mine and submit verified proofs via a local V4 gateway")
    mine.add_argument("--socket", required=True, type=Path, help="Unix socket of your configured gateway")
    mine.add_argument("--work-dir", type=Path, default=Path("runs"), help="local directory for verified proofs and receipts")
    mine.add_argument("--native-dir", type=Path, help="directory containing the official pearl_mining extension")
    mine.add_argument("--attempts", type=int, default=0, help="maximum jobs, or zero to continue")
    mine.add_argument("--ancestor-depth", type=int, choices=range(1,5), default=1)
    pool = commands.add_parser("pool", help="mine and submit shares to a Pearl V4 Stratum pool")
    pool.add_argument("--url", required=True, help="pool URL (stratum+tcp://host:port or stratum+ssl://host:port)")
    pool.add_argument("--wallet", required=True, help="payout address or pool username")
    pool.add_argument("--worker", default="w1", help="worker name (default: w1)")
    pool.add_argument("--pass", dest="password", default="x", help="pool password, e.g. x or d=<diff> (default: x)")
    pool.add_argument("--agent", default="", help="optional client agent string sent in mining.authorize")
    pool.add_argument("--proxy", default=None, help="optional http://, socks5://, or socks5h:// proxy URL")
    pool.add_argument("--no-gzip", action="store_true", help="send uncompressed base64 PlainProofV4 instead of gzip")
    pool.add_argument("--work-dir", type=Path, default=None, help="optional directory for temporary per-scan files")
    pool.add_argument("--native-dir", type=Path, help="optional official pearl_mining directory for local pre-check")
    pool.add_argument("--attempts", type=int, default=0, help="maximum scans, or zero to continue")
    pool.add_argument("--max-shares", type=int, default=0, help="stop after N accepted shares, or zero to continue")
    pool.add_argument("--ancestor-depth", type=int, choices=range(1,5), default=1)
    commands.add_parser("oc-status", help="print read-only NVIDIA RM physical clocks, rail mask, and offsets (Linux)")
    for command, default in ((bench, None), (mine, "testnet2"), (pool, None)):
        command.add_argument("--no-status", action="store_true", help="hide the live rate lines on stderr")
        command.add_argument("--preset", choices=GEOMETRIES, default=default,
                             help=f"eco/speed/stock-k6 use 1024000x589824x6144 (16x96); "
                                  f"eco-k4 uses 1536000x589824x4096 (16x96); "
                                  f"eco-k3/eco-810 use 1064960x589824x3072 (16x96, P5 810 MHz tuned); "
                                  f"eco-k2 uses 1474560x589824x2048 (16x96, 3x smaller proofs); "
                                  f"eco-l2b uses 1048576x552960x3072 (16x96, zero-DRAM ~23 MB VRAM, 1.49 TH/W low-power); "
                                  f"testnet2-eco uses 131072x147456x6144 (16x96); "
                                  f"throughput/testnet2 keep legacy 16x32 geometries (default: {default or 'device-selected'})")
        add_overclock_arguments(command)
    parser.set_defaults(fast_profile=True, scanner=BUILD/"pearl-fp8-scan",
                        gpu_prover=BUILD/"pearl-fp8-open", persistent=True, native_dense=True, stream_b=True,
                        defer_filter=True, variant=FUSED_STREAM_VARIANT, k_per_pass=0, hit_capacity=256,
                        rows_per_pass=STREAM_ROWS, cols_per_pass=STREAM_COLS, cpu_reference=False,
                        native_full_reference=False, rpc_timeout=10.0, poll_seconds=2.0)
    args = parser.parse_args(argv)
    if args.command == "oc-status":
        args.overclock = None
        return args
    try:
        args.overclock = build_overclock_config(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.automatic_preset = args.preset is None
    if args.automatic_preset:
        args.preset = "eco" if args.command == "pool" else "throughput"  # resolved against the visible device
    default_checkpoints = "1" if args.command == "pool" or (args.command == "mine" and args.preset in ("testnet2", *WIDE_PRESETS)) else "0"
    args.proof_checkpoints = os.environ.get(CHECKPOINT_SETTING, default_checkpoints)
    if args.proof_checkpoints not in ("0", "1"):
        parser.error("expected 0 or 1 for the Merkle checkpoint setting")
    args.m, args.n, args.k, h, w = GEOMETRIES[args.preset]
    args.cols_per_pass = preset_cols(GEOMETRIES[args.preset], args.preset)
    args.tile = f"{h}x{w}"
    if args.command=="bench" and args.jobs<1:
        parser.error("--jobs must be positive")
    if args.command in ("mine", "pool") and args.attempts<0:
        parser.error("--attempts must be nonnegative")
    if args.command=="pool":
        if args.max_shares<0:
            parser.error("--max-shares must be nonnegative")
        args.rpc_timeout = 20.0
    return args


class UnsupportedPreset(ValueError):
    pass


def resolve_device_preset(args):
    try:
        raw = subprocess.check_output([str(args.scanner), "--device-profile"],
                                      stderr=subprocess.PIPE, text=True, timeout=15)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 78:
            raise UnsupportedPreset("check the RTX 5080 limit (up to 250 W), zero graphics offset and selected clock profile") from exc
        raise
    values = raw.split()
    if len(values) != 2 or values[0] not in GEOMETRIES or not values[1].isascii() or not values[1].isdigit():
        raise ValueError("invalid scanner device profile")
    selected, rows = values[0], int(values[1])
    if not 256 <= rows <= 8192 or rows % 256:
        raise ValueError("invalid scanner strip height")
    args.strip_rows = rows
    if selected == "throughput":
        return
    if args.preset == "testnet2":
        return
    if not args.automatic_preset:
        raise UnsupportedPreset("use --preset testnet2 on the selected GPU in this build")
    args.preset = selected
    args.m, args.n, args.k, h, w = GEOMETRIES[selected]
    args.cols_per_pass = preset_cols(GEOMETRIES[selected], selected)
    args.tile = f"{h}x{w}"


def benchmark(args):
    preset = getattr(args, "preset", "throughput")
    measure = GEOMETRIES[preset]
    warm = (min(16384, measure[0]), L2B_STREAM_COLS, *measure[2:]) if preset_is_l2b(args) else (min(339968, measure[0]), *measure[1:])
    if args.quick:
        measure = warm = (STREAM_ROWS, preset_cols(measure, preset), *measure[2:])
    analytic = preset_operand_mode(args) != "stock"
    # A synthetic compact target only controls the returned hit count.
    base_header, base_chain = synthetic_headers(0x18010000)
    work_per_job = measure[0]*measure[1]*measure[2]
    work = work_per_job*args.jobs
    display = getattr(args, "rate_display", None)
    with scanner_session(args) as worker:
        def scan(dims, nonce=0):
            header, chain = synthetic_headers(0x18010000, nonce=nonce) if nonce else (base_header, base_chain)
            plan = Plan(dims, secrets.token_bytes(32), header, tuple(chain))
            with tempfile.TemporaryDirectory(prefix="fp8-scan-") as directory:
                _, count, _ = scan_plan(plan, args, Path(directory), worker)
            return count
        scan(warm)
        start = time.perf_counter()
        if display is not None:
            display.after_warmup(start)
        hits = 0
        for idx in range(args.jobs):
            if display is not None:
                display.phase("scanning")
            scan_start = time.perf_counter()
            hits += scan(measure, nonce=idx + 1 if analytic else 0)
            end = time.perf_counter()
            if display is not None:
                display.completed(work_per_job, end-scan_start, end)
        elapsed = end-start
        if display is not None:
            display.end_benchmark()
    return dict(mode="offline_full_scan", preset=preset, geometry=measure, jobs=args.jobs, dense_macs=work,
                wall_seconds=elapsed, full_scan_th_s=work/elapsed/1e12, threshold_hits=hits)


def main(argv=None):
    args = arguments(argv)
    if args.command == "oc-status":
        print(json.dumps(query_oc_status(), indent=2), flush=True)
        return 0
    if not args.scanner.is_file():
        raise FileNotFoundError("build/pearl-fp8-scan is missing. Run bash build.sh first.")
    if args.command in ("mine", "pool") and not args.gpu_prover.is_file():
        raise FileNotFoundError("build/pearl-fp8-open is missing. Run bash build.sh first.")
    resolve_device_preset(args)
    oc = OverclockSession(args.overclock) if getattr(args, "overclock", None) and not args.overclock.is_empty() else nullcontext(None)
    status = nullcontext(None) if args.no_status else RateDisplay(benchmark=args.command=="bench")
    with oc, status as args.rate_display:
        if args.command=="bench":
            print(json.dumps(benchmark(args)), flush=True)
            return 0
        if args.command=="pool":
            from stratum_miner import connect as pool_connect
            return pool_connect(args)
        from gateway_miner import connect
        return connect(args)


def cli(argv=None):
    try:
        return main(argv)
    except KeyboardInterrupt:
        return 130
    except UnsupportedPreset as exc:
        message = str(exc)
    except OverclockError as exc:
        message = str(exc)
    except ImportError:
        message = "a Python dependency or the official V4 verifier is missing"
    except FileNotFoundError:
        message = "a build artifact or the configured gateway socket is missing"
    except OSError:
        message = "could not access the local executable, working directory or gateway socket"
    except subprocess.SubprocessError:
        message = "the local GPU scanner or proof constructor failed"
    except (KeyError, TypeError, ValueError, RuntimeError):
        message = "the GPU job, proof or gateway reply failed validation"
    except Exception:
        message = "the local task could not be completed"
    # Exception messages can contain socket paths, ticket indices or gateway text.
    print("error: " + message, file=sys.stderr)
    return 1


if __name__=="__main__":
    raise SystemExit(cli())
