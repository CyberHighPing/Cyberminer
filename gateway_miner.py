"""Mine dense FP8 jobs from a local Pearl V4 gateway (Unix socket or loopback TCP).

Supports both solo mode (network target) and official pearl-gateway pool mode
(share target easier than header nBits, multi-share submission per template,
non-fatal stale/queue-full handling, 0.1 s job polling, mid-scan cancellation,
inner-hash reporting, and deduplicated outage logging).
"""

import argparse
import base64
import hashlib
import ipaddress
import json
import math
import socket
import struct
import sys
import tempfile
import threading
import time
from contextlib import closing, ExitStack
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from cuda_worker import add_worker_options, capacity_arg, scanner_session, scan_options, validate_stream_request
from cuda_worker import add_geometry_options, add_native_options, add_scan_options
from lottery import decode_compact_target_u32


FRAME_LIMIT = 4 * 1024 * 1024  # d797c307 MinerRpcServer.READER_BUFFER_LIMIT
DEFAULT_POLL_SECONDS = 0.1
OUTAGE_LOG_INTERVAL_S = 300.0
_REQUIRED_JOB_FIELDS = frozenset({"incomplete_header_bytes", "target", "cert_version", "ancestor_headers"})


class RpcError(RuntimeError):
    def __init__(self, error):
        self.code = error.get("code")
        super().__init__(f"JSON-RPC {self.code}: {error.get('message', '')}")


class FrameTooLarge(ValueError):
    pass


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_gateway_endpoint(endpoint) -> tuple[str, str, int | None]:
    """Parse a local gateway endpoint into ('unix', path, None) or ('tcp', host, port).

    TCP endpoints are strictly restricted to loopback addresses (127.0.0.1, ::1, localhost).
    """
    text = str(endpoint).strip()
    if not text:
        raise ValueError("gateway endpoint must not be empty")
    if text.startswith("tcp://"):
        parsed = urlsplit(text)
        if not parsed.hostname or parsed.port is None or not 1 <= parsed.port <= 65535:
            raise ValueError("gateway TCP endpoint requires host and port")
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError("gateway TCP endpoint must not include path, query, or fragment")
        if not _is_loopback_host(parsed.hostname):
            raise ValueError("gateway TCP endpoint must be a loopback address")
        return "tcp", parsed.hostname, parsed.port
    # Bare loopback host:port forms: 127.0.0.1:8765, localhost:8765, [::1]:8765
    if text.startswith("[") and "]:" in text:
        host_part, port_part = text[1:].rsplit("]:", 1)
        if port_part.isascii() and port_part.isdigit() and 1 <= int(port_part) <= 65535:
            if not _is_loopback_host(host_part):
                raise ValueError("gateway TCP endpoint must be a loopback address")
            return "tcp", host_part, int(port_part)
    elif text.count(":") == 1:
        host_part, port_part = text.split(":", 1)
        if port_part.isascii() and port_part.isdigit() and 1 <= int(port_part) <= 65535 and _is_loopback_host(host_part):
            return "tcp", host_part, int(port_part)
    return "unix", text, None


class OutageDeduplicator:
    """Rate-limit sustained outage logs to once per interval and emit a recovery summary."""

    def __init__(self, interval_s: float = OUTAGE_LOG_INTERVAL_S):
        self.interval_s = interval_s
        self.active = False
        self.started_at = 0.0
        self.last_logged_at = 0.0
        self.total_errors = 0
        self.suppressed = 0

    def record_error(self, event: str, *, now: float | None = None) -> dict | None:
        ts = time.monotonic() if now is None else now
        self.total_errors += 1
        if not self.active:
            self.active = True
            self.started_at = ts
            self.last_logged_at = ts
            self.suppressed = 0
            return {"event": event, "errors": self.total_errors}
        if ts - self.last_logged_at >= self.interval_s:
            suppressed = self.suppressed
            self.suppressed = 0
            self.last_logged_at = ts
            return {
                "event": event,
                "errors": self.total_errors,
                "suppressed": suppressed,
                "outage_duration_s": round(ts - self.started_at, 1),
            }
        self.suppressed += 1
        return None

    def record_recovery(self, event: str, *, now: float | None = None) -> dict | None:
        if not self.active:
            return None
        ts = time.monotonic() if now is None else now
        summary = {
            "event": event,
            "outage_duration_s": round(ts - self.started_at, 1),
            "total_errors": self.total_errors,
        }
        self.active = False
        self.started_at = 0.0
        self.last_logged_at = 0.0
        self.total_errors = 0
        self.suppressed = 0
        return summary


def classify_submit_rpc_error(error: RpcError) -> str:
    """Distinguish expected transient gateway rejections (-32000/-32001) from fatal RPC errors."""
    if error.code == -32001:
        return "gateway_paused"
    if error.code == -32000:
        msg = str(error).lower()
        if "stale" in msg:
            return "gateway_stale"
        if "queue" in msg and "full" in msg:
            return "gateway_queue_full"
        if "duplicate" in msg:
            return "gateway_duplicate"
    return "gateway_rpc_error"


class Gateway:
    def __init__(self, stream, reader):
        self.stream = stream
        self.reader = reader
        self.sequence = 0

    def call(self, method, params):
        self.sequence += 1
        envelope = {"jsonrpc": "2.0", "id": self.sequence, "method": method, "params": params}
        line = json.dumps(envelope, separators=(",", ":")).encode("ascii") + b"\n"
        if len(line) > FRAME_LIMIT:
            raise FrameTooLarge("request exceeds the official gateway's 4 MiB line limit")
        self.stream.sendall(line)
        reply = self.reader.readline(FRAME_LIMIT + 1)
        if len(reply) > FRAME_LIMIT:
            raise ValueError("oversized gateway reply")
        if not reply.endswith(b"\n"):
            raise ConnectionError("incomplete gateway reply")
        message = json.loads(reply)
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            raise ValueError("gateway returned an invalid JSON-RPC envelope")
        if type(message.get("id")) is not int or message["id"] != self.sequence:
            raise ValueError("gateway reply has the wrong request ID")
        if ("result" in message) == ("error" in message):
            raise ValueError("gateway must return exactly one result or error")
        if "error" in message:
            error = message["error"]
            if not isinstance(error, dict) or type(error.get("code")) is not int or not isinstance(error.get("message"), str):
                raise ValueError("malformed JSON-RPC error")
            raise RpcError(error)
        return message["result"]


class GatewaySession:
    """Reconnect once for a read that lost its response. A submission is only sent once."""
    def __init__(self, path, timeout):
        self.path = path
        self.endpoint = parse_gateway_endpoint(path)
        self.timeout = timeout
        self.resources = ExitStack()
        self.rpc = None
        self._active_sock = None
        self._lock = threading.Lock()
        self._hash_counter_supported = True

    def _open_unlocked(self):
        self._close_unlocked()
        kind, host_or_path, port = self.endpoint
        with ExitStack() as pending:
            if kind == "unix":
                if not hasattr(socket, "AF_UNIX"):
                    raise OSError("Unix domain sockets are unavailable on this platform; use loopback TCP")
                stream = pending.enter_context(closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)))
                stream.settimeout(self.timeout)
                self._active_sock = stream
                stream.connect(host_or_path)
            else:
                stream = pending.enter_context(closing(socket.create_connection((host_or_path, port), timeout=self.timeout)))
                stream.settimeout(self.timeout)
                self._active_sock = stream
                try:
                    stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            reader = pending.enter_context(stream.makefile("rb"))
            self.rpc = Gateway(stream, reader)
            self.resources = pending.pop_all()

    def open(self):
        with self._lock:
            self._open_unlocked()

    def _close_unlocked(self):
        self._active_sock = None
        self.rpc = None
        self.resources.close()

    def abort(self):
        """Force-wake any blocking socket read without waiting for self._lock."""
        sock = self._active_sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def close(self):
        with self._lock:
            self._close_unlocked()

    def call(self, method, params, *, max_attempts: int | None = None):
        attempts = (2 if method in ("getMiningInfo", "incrementInnerHashCounter") else 1) if max_attempts is None else max(1, int(max_attempts))
        with self._lock:
            for attempt in range(attempts):
                try:
                    if self.rpc is None:
                        self._open_unlocked()
                    return self.rpc.call(method, params)
                except FrameTooLarge:
                    raise
                except ValueError:
                    self._close_unlocked()
                    raise
                except (ConnectionError, TimeoutError, FileNotFoundError, OSError):
                    self._close_unlocked()
                    if attempt + 1 == attempts:
                        raise
                    time.sleep(min(0.2, self.timeout))

    def report_inner_hashes(self, amount: int) -> bool:
        """Report completed MACs/inner hashes to gateways that expose incrementInnerHashCounter."""
        if not self._hash_counter_supported or type(amount) is not int or amount <= 0:
            return False
        try:
            self.call("incrementInnerHashCounter", {"amount": amount})
            return True
        except RpcError as error:
            if error.code == -32601:
                self._hash_counter_supported = False
            return False
        except (OSError, TimeoutError, ValueError):
            return False


def decode_header(value, length):
    if not isinstance(value, str):
        raise ValueError("gateway header must be a base64 string")
    raw = base64.b64decode(value, validate=True)
    if len(raw) != length:
        raise ValueError(f"expected a {length}-byte header, received {len(raw)} bytes")
    return raw


@dataclass(frozen=True)
class Job:
    header: bytes
    target: int
    ancestors: tuple

    @property
    def header_target(self) -> int:
        bits = struct.unpack_from("<I", self.header, 72)[0]
        return decode_compact_target_u32(bits)

    @property
    def is_pool_mode(self) -> bool:
        return self.target > self.header_target

    @classmethod
    def fetch(cls, rpc, miner):
        wire = rpc.call("getMiningInfo", {})
        if not isinstance(wire, dict) or type(wire.get("cert_version")) is not int or wire["cert_version"] != 4:
            raise ValueError("the gateway must explicitly advertise certificate version 4")
        if not _REQUIRED_JOB_FIELDS.issubset(wire):
            raise ValueError("missing required V4 mining job fields")
        header = decode_header(wire.get("incomplete_header_bytes"), 76)
        window = wire.get("ancestor_headers")
        if not isinstance(window, list) or not 1 <= len(window) <= 4:
            raise ValueError("V4 requires 1 to 4 complete ancestor headers, parent first")
        ancestors = tuple(decode_header(v, 108) for v in window)
        miner.check_headers(header, ancestors)
        target = wire.get("target")
        bits = struct.unpack_from("<I", header, 72)[0]
        implied = decode_compact_target_u32(bits)
        # Official pearl-gateway solo mode sends target == implied; pool mode sends an easier
        # share target (target > implied) while keeping network nBits inside the 76-byte header.
        if type(target) is not int or not implied <= target < (1 << 256):
            raise ValueError("gateway target must be a valid 256-bit target at least as easy as header nBits")
        return cls(header, target, ancestors)

    def to_wire(self):
        return {"incomplete_header_bytes": base64.b64encode(self.header).decode("ascii"), "target": self.target,
                "cert_version": 4, "ancestor_headers": [base64.b64encode(a).decode("ascii") for a in self.ancestors]}

    def for_host(self, depth):
        if depth > len(self.ancestors):
            raise ValueError(f"requested ancestor depth {depth}, but the job supplies {len(self.ancestors)}")
        info = {"proposed_header_hex": self.header.hex(), "cert_version": 4,
                "ancestor_headers_hex": [a.hex() for a in self.ancestors[:depth]]}
        if self.is_pool_mode:
            info["share_target"] = self.target
        return info


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _start_job_watcher(rpc, miner, job, cancel_path: Path, poll_seconds: float):
    """Background watcher that touches cancel_path if the gateway switches header or pauses."""
    stop_ev = threading.Event()
    triggered = threading.Event()
    cancel_lock = threading.Lock()
    cancel_closed = False
    poll_timeout = min(getattr(rpc, "timeout", 2.0), 2.0)
    poller = GatewaySession(rpc.path, poll_timeout)

    def _touch_cancel():
        with cancel_lock:
            if cancel_closed:
                return
            triggered.set()
            try:
                with open(cancel_path, "ab"):
                    pass
            except OSError:
                pass

    def watch():
        try:
            while not stop_ev.wait(poll_seconds):
                try:
                    wire = poller.call("getMiningInfo", {}, max_attempts=1)
                    if not isinstance(wire, dict) or wire.get("cert_version") != 4:
                        continue
                    header = decode_header(wire.get("incomplete_header_bytes"), 76)
                except RpcError as err:
                    if err.code == -32001:
                        _touch_cancel()
                        return
                    continue
                except (OSError, TimeoutError, ValueError):
                    if stop_ev.is_set():
                        return
                    continue
                if header != job.header:
                    _touch_cancel()
                    return
        finally:
            poller.close()

    def stop_watch():
        nonlocal cancel_closed
        stop_ev.set()
        with cancel_lock:
            cancel_closed = True
        try:
            poller.abort()
        except Exception:
            pass
        thread.join(timeout=2.0)
        try:
            poller.close()
        except Exception:
            pass

    thread = threading.Thread(target=watch, name="gateway-job-watch", daemon=True)
    thread.start()
    return stop_watch, triggered, thread


def mine_once(args, rpc, miner, job, attempt, worker=None):
    validate_stream_request(args)
    params = job.for_host(args.ancestor_depth)
    header_id = hashlib.sha256(job.header).hexdigest()
    with tempfile.TemporaryDirectory(dir=args.work_dir, prefix=".fp8-attempt-") as tmp:
        scratch = Path(tmp)
        header_file = scratch / "header.json"
        write_json(header_file, params)
        candidate = scratch / "candidate"
        # A blank seed asks host_miner to draw new random operands on every attempt.
        prep = argparse.Namespace(
            job=header_file, seed=None, m=args.m, n=args.n, k=args.k, tile=args.tile, progress=False,
            share_target=(job.target if job.is_pool_mode else None),
        )
        if getattr(args, "native_dense", False):
            use_watcher = (isinstance(rpc, GatewaySession)
                           and getattr(args, "fast_profile", False)
                           and getattr(args, "stream_b", False)
                           and getattr(args, "background_poll", True)
                           and getattr(args, "poll_seconds", 0) > 0)
            if use_watcher:
                cancel_path = scratch / ".cancel"
                stop_watch, _triggered, _watcher = _start_job_watcher(
                    rpc, miner, job, cancel_path, float(getattr(args, "poll_seconds", DEFAULT_POLL_SECONDS))
                )
                try:
                    outcome = miner.native_attempt(prep, args, candidate, worker, cancel_file=cancel_path)
                finally:
                    stop_watch()
            else:
                outcome = miner.native_attempt(prep, args, candidate, worker)
        else:
            miner.prepare(prep, candidate)
            miner.scan(candidate, args.scanner, args.cpu_reference, args.rows_per_pass, args.cols_per_pass,
                       **scan_options(args, worker))
            result_file = candidate / ("hits.phits" if getattr(args, "sparse", False) else "folds.bin")
            outcome = miner.finish(candidate, result_file, args.native_dir)
        summary = {"attempt": attempt, "header_sha256": header_id, "ancestor_depth": args.ancestor_depth,
                   "tickets": outcome["tickets"], "hits_checked": outcome["hits_checked"]}
        if job.is_pool_mode:
            summary["pool_mode"] = True
        if getattr(args, "native_dense", False):
            summary.update(native_dense=True, threshold_hits=outcome["threshold_hits"],
                           cpu_recomputed_roots=outcome["cpu_recomputed_roots"])
            if getattr(args, "stream_b", False):
                for key in ("streamed_b", "dense_macs", "covered_windows", "scan_wall_s", "scan_equivalent_th_s"):
                    if key in outcome:
                        summary[key] = outcome[key]
                if "streamed_a" in outcome:
                    summary["streamed_a"] = outcome["streamed_a"]
            if "proof_inputs" in outcome:
                summary["proof_inputs"] = outcome["proof_inputs"]
            if "cpu_verified_source_openings" in outcome:
                summary["cpu_verified_source_openings"] = outcome["cpu_verified_source_openings"]
        if outcome["status"] in ("no_admissible_hit", "no_difficulty_hit", "aborted_new_job"):
            return {**summary, "status": outcome["status"]}
        if outcome["status"] != "plain_verified":
            raise ValueError(f"unsupported verifier result: {outcome['status']}")
        raw = (candidate / outcome["plain"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) != outcome["proof_bytes"] or digest != outcome["proof_sha256"]:
            raise ValueError("serialized proof differs from the bytes verified by host_miner")

        saved = Path(tempfile.mkdtemp(dir=args.work_dir, prefix=f"proof-{digest[:16]}-"))
        (saved / "plain.bin").write_bytes(raw)
        write_json(saved / "mining_job.json", job.to_wire())
        summary.update(proof_sha256=digest, proof_dir=str(saved), node_acceptance="unconfirmed")
        receipt = saved / "receipt.json"
        write_json(receipt, {**summary, "status": "verified_locally"})
        display = getattr(args, "rate_display", None)
        if display is not None:
            display.phase("refreshing work")
        try:
            current = Job.fetch(rpc, miner)
        except (ValueError, OSError, RpcError) as error:
            status = "paused_before_submit" if isinstance(error, RpcError) and error.code == -32001 else "refresh_failed"
            result = {**summary, "status": status, "error": str(error)}
            write_json(receipt, result)
            return result
        if current.header != job.header:
            result = {**summary, "status": "stale_before_submit"}
        else:
            payload = {"plain_proof": base64.b64encode(raw).decode("ascii"), "mining_job": job.to_wire()}
            write_json(receipt, {**summary, "status": "submission_in_progress"})
            if display is not None:
                display.phase("submitting")
            try:
                response = rpc.call("submitPlainProof", payload)
                if response != "submitted":
                    raise ValueError("unrecognized submitPlainProof receipt")
                result = {**summary, "status": "gateway_queued", "gateway_reply": response}
            except RpcError as error:
                status = classify_submit_rpc_error(error)
                result = {**summary, "status": status, "error": str(error)}
            except FrameTooLarge as error:
                result = {**summary, "status": "proof_exceeds_gateway_limit", "error": str(error)}
            except (ValueError, OSError) as error:
                result = {**summary, "status": "submission_unconfirmed", "error": str(error)}
        write_json(receipt, result)
        return result


def run(args, rpc, miner):
    with scanner_session(args) as worker:
        return run_jobs(args, rpc, miner, worker)


def progress(result, fast_profile):
    if not fast_profile:
        return result
    # The user's work directory holds the full submission receipt.
    fields = ("status", "attempt", "tickets", "threshold_hits", "hits_checked", "dense_macs",
              "scan_wall_s", "scan_equivalent_th_s", "stale_proofs")
    return {key: result[key] for key in fields if key in result}


def run_jobs(args, rpc, miner, worker):
    attempt = 0
    queued_header = None
    paused = False
    stale_proofs = 0
    outage = OutageDeduplicator(OUTAGE_LOG_INTERVAL_S)
    display = getattr(args, "rate_display", None)
    while args.attempts == 0 or attempt < args.attempts:
        if display is not None:
            display.phase("waiting for work")
        try:
            job = Job.fetch(rpc, miner)
        except RpcError as error:
            if error.code != -32001 or args.attempts != 0:
                raise
            recovery = outage.record_recovery("gateway_reconnected")
            if recovery is not None:
                print(json.dumps(recovery), file=sys.stderr, flush=True)
            if display is not None:
                display.phase("gateway paused")
            if not paused:
                print(json.dumps(progress({"status": "gateway_paused", "reason": str(error)}, getattr(args, "fast_profile", False))), flush=True)
            paused = True
            time.sleep(args.poll_seconds)
            continue
        except (ConnectionError, TimeoutError, OSError):
            if args.attempts != 0:
                raise
            if display is not None:
                display.phase("reconnecting gateway")
            note = outage.record_error("gateway_disconnected")
            if note is not None:
                print(json.dumps(note), file=sys.stderr, flush=True)
            time.sleep(args.poll_seconds)
            continue
        recovery = outage.record_recovery("gateway_reconnected")
        if recovery is not None:
            print(json.dumps(recovery), file=sys.stderr, flush=True)
        paused = False
        if not job.is_pool_mode and job.header == queued_header:
            if display is not None:
                display.phase("waiting for new template")
            time.sleep(args.poll_seconds)
            continue
        attempt += 1
        result = mine_once(args, rpc, miner, job, attempt, worker)
        if result["status"] in ("gateway_stale", "stale_before_submit"):
            stale_proofs += 1
            result = {**result, "stale_proofs": stale_proofs}
        macs = result.get("dense_macs")
        if isinstance(macs, int) and macs > 0 and hasattr(rpc, "report_inner_hashes"):
            rpc.report_inner_hashes(macs)
        print(json.dumps(progress(result, getattr(args, "fast_profile", False))), flush=True)
        if result["status"] == "gateway_queued":
            if args.attempts:
                return 0
            if not job.is_pool_mode:
                queued_header = job.header
        if result["status"] in ("gateway_rpc_error", "submission_unconfirmed", "proof_exceeds_gateway_limit", "refresh_failed"):
            return 1
    return 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", required=True, help="Unix socket path or loopback TCP endpoint (e.g. 127.0.0.1:8765)")
    p.add_argument("--work-dir", required=True, type=Path, help="scratch space and verified proofs with receipts")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scanner", type=Path, help="compiled pearl-fp8-scan executable")
    mode.add_argument("--cpu-reference", action="store_true", help="use CPU reference calculation for small jobs")
    p.add_argument("--native-dir", type=Path, help="directory of the official V4 pearl_mining extension")
    add_geometry_options(p)
    add_scan_options(p)
    add_native_options(p)
    p.add_argument("--ancestor-depth", type=int, choices=range(1, 5), default=1)
    p.add_argument("--attempts", type=int, default=1, help="maximum fresh matrix pairs; 0 runs until interrupted")
    p.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS, help="gateway polling interval in seconds (default: 0.1)")
    p.add_argument("--rpc-timeout", type=float, default=10)
    args = p.parse_args()
    validate_stream_request(args)
    if args.attempts < 0 or any(not math.isfinite(v) or v <= 0 for v in (args.poll_seconds, args.rpc_timeout)):
        p.error("attempts must be nonnegative and wait times positive and finite")
    if args.sparse and not args.scanner:
        p.error("--sparse requires --scanner")
    if args.native_dense and not args.scanner:
        p.error("--native-dense requires --scanner")
    if args.native_full_reference and not args.native_dense:
        p.error("--native-full-reference requires --native-dense")
    if args.gpu_prover is not None and not args.native_dense:
        p.error("--gpu-prover requires --native-dense")
    if args.scanner and not args.scanner.is_file():
        p.error("scanner file is missing")
    if any(v is not None and v < 1 for v in (args.rows_per_pass, args.cols_per_pass)):
        p.error("CUDA pass dimensions must be positive")
    parse_gateway_endpoint(args.socket)
    return connect(args)


def connect(args):
    """Use the operator's local gateway endpoint after loading the local V4 verifier."""
    import host_miner as miner
    h, w = map(int, args.tile.lower().split("x"))
    miner.geometry(args.m, args.n, args.k, h, w)
    pm = miner.import_verifier(args.native_dir)
    if not hasattr(pm, "verify_plain_proof_for_cert_version") or not hasattr(pm, "PlainProofV4"):
        raise ValueError("the supplied native verifier lacks the V4 interface")
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(GatewaySession(args.socket, args.rpc_timeout)) as session:
        session.open()
        return run(args, session, miner)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
