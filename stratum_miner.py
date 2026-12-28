"""Mine dense Pearl V4 FP8 shares over newline-delimited Stratum JSON-RPC.

Supports Pearl V4 Stratum v1.2 pools (object-param mining.authorize, mining.notify
with share target / share_bits, and mining.submit with optional gzip-compressed
base64 PlainProofV4). Pure standard-library client with optional TLS and HTTP
CONNECT or SOCKS5h proxy tunneling.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import gzip
import hashlib
import inspect
import ipaddress
import json
import math
from pathlib import Path
import queue
import secrets
import socket
import ssl
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import unquote, urlsplit

from cuda_worker import (add_geometry_options, add_native_options, add_scan_options,
                         preset_operand_mode, scanner_environment, scanner_session,
                         validate_stream_request)
from lottery import encode_compact_target_ceil
from native_scan import (CHUNK, MAX_WITNESS, Plan, check_headers, parameters,
                         scan_plan, witness_bytes)
import sparse_tickets as sparse


MAX_INBOUND_LINE = 1 << 20        # 1 MiB cap per pool JSON-RPC line
MAX_PROOF_BYTES = 12 * 1024 * 1024
MAX_SUBMIT_B64 = 16_000_000
MAX_HEADER_BYTES = 8192
MAX_SEEN_SHARES = 4096
DEFAULT_RPC_TIMEOUT = 20.0
DEFAULT_BACKOFF_INITIAL = 1.0
DEFAULT_BACKOFF_MAX = 30.0
_U256 = (1 << 256) - 1


class StratumError(RuntimeError):
    """Protocol, framing, or authorization error on a Stratum connection."""


def _hex_bytes(value: object, expected_len: int, field: str) -> bytes:
    if not isinstance(value, str) or len(value) != 2 * expected_len:
        raise ValueError(f"invalid {field} length")
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError(f"invalid {field} hex") from exc
    if len(raw) != expected_len:
        raise ValueError(f"invalid {field} length")
    return raw


def decode_compact_target(value: str | int) -> int:
    """Decode Bitcoin-style 32-bit compact nBits into a positive 256-bit target."""
    if isinstance(value, str):
        text = value[2:] if value.lower().startswith("0x") else value
        if not text or len(text) > 8:
            raise ValueError("invalid compact share_bits")
        bits = int(text, 16)
    elif type(value) is int:
        bits = value
    else:
        raise ValueError("invalid compact share_bits type")
    if not 0 < bits <= 0xFFFFFFFF:
        raise ValueError("compact share_bits out of range")
    exponent, mantissa = bits >> 24, bits & 0xFFFFFF
    if not 1 <= exponent <= 33 or (mantissa & 0x800000) or not mantissa:
        raise ValueError("non-positive compact share_bits")
    if exponent <= 3:
        target = mantissa >> (8 * (3 - exponent))
    else:
        shift = 8 * (exponent - 3)
        if mantissa.bit_length() + shift > 256:
            raise ValueError("compact share_bits overflow")
        target = mantissa << shift
    if not 0 < target <= _U256:
        raise ValueError("share target out of range")
    return target


def parse_pool_url(url: str) -> tuple[str, int, bool]:
    """Parse stratum+tcp://, stratum+ssl://, stratum+tls://, tcp://, or host:port."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("pool URL is required")
    text = url.strip()
    if "://" not in text:
        text = "stratum+tcp://" + text
    parsed = urlsplit(text)
    scheme = parsed.scheme.lower()
    if scheme in ("stratum+tcp", "tcp", "stratum"):
        use_tls = False
    elif scheme in ("stratum+ssl", "stratum+tls", "ssl", "tls"):
        use_tls = True
    else:
        raise ValueError("unsupported pool URL scheme")
    if not parsed.hostname or parsed.port is None or not 1 <= parsed.port <= 65535:
        raise ValueError("pool URL requires host and port")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("pool URL must not include path, query, or fragment")
    return parsed.hostname, parsed.port, use_tls


def parse_proxy_url(url: str) -> tuple[str, str, int, str | None, str | None]:
    """Parse an http://, socks5://, or socks5h:// proxy URL."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("proxy URL must not be empty")
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "socks5", "socks5h"):
        raise ValueError("proxy scheme must be http, socks5, or socks5h")
    if not parsed.hostname or parsed.port is None or not 1 <= parsed.port <= 65535:
        raise ValueError("proxy URL requires host and port")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("proxy URL must not include path, query, or fragment")
    user = unquote(parsed.username) if parsed.username is not None else None
    password = unquote(parsed.password) if parsed.password is not None else None
    return scheme, parsed.hostname, parsed.port, user, password


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("unexpected EOF during proxy handshake")
        buf.extend(chunk)
    return bytes(buf)


def _open_http_connect(proxy_host: str, proxy_port: int, target_host: str, target_port: int,
                       user: str | None, password: str | None, timeout: float) -> tuple[socket.socket, bytes]:
    if any(c in target_host for c in "\r\n \t"):
        raise ValueError("invalid target hostname")
    host_hdr = f"[{target_host}]:{target_port}" if ":" in target_host else f"{target_host}:{target_port}"
    lines = [f"CONNECT {host_hdr} HTTP/1.1", f"Host: {host_hdr}"]
    if user is not None:
        raw_auth = f"{user}:{'' if password is None else password}".encode("utf-8")
        lines.append("Proxy-Authorization: Basic " + base64.b64encode(raw_auth).decode("ascii"))
    request = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
    sock = socket.create_connection((proxy_host, proxy_port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(request)
        buf = b""
        while b"\r\n\r\n" not in buf:
            if len(buf) >= MAX_HEADER_BYTES:
                raise ConnectionError("oversized HTTP proxy response")
            chunk = sock.recv(1024)
            if not chunk:
                raise ConnectionError("HTTP proxy closed during CONNECT")
            buf += chunk
        head, leftover = buf.split(b"\r\n\r\n", 1)
        status = head.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        parts = status.split(" ", 2)
        if len(parts) < 2 or not parts[0].startswith("HTTP/") or parts[1] != "200":
            raise ConnectionError("HTTP proxy rejected CONNECT")
        return sock, leftover
    except BaseException:
        sock.close()
        raise


def _open_socks5(proxy_host: str, proxy_port: int, target_host: str, target_port: int,
                 user: str | None, password: str | None, timeout: float, remote_dns: bool) -> socket.socket:
    sock = socket.create_connection((proxy_host, proxy_port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        methods = b"\x00\x02" if user is not None else b"\x00"
        sock.sendall(b"\x05" + bytes([len(methods)]) + methods)
        ver, chosen = _recv_exact(sock, 2)
        if ver != 5 or chosen == 0xFF:
            raise ConnectionError("SOCKS5 proxy rejected authentication method")
        if chosen == 0x02:
            if user is None:
                raise ConnectionError("SOCKS5 proxy requires authentication")
            ub = user.encode("utf-8")
            pb = ("" if password is None else password).encode("utf-8")
            if len(ub) > 255 or len(pb) > 255:
                raise ValueError("SOCKS5 credentials exceed 255 bytes")
            sock.sendall(b"\x01" + bytes([len(ub)]) + ub + bytes([len(pb)]) + pb)
            aver, astatus = _recv_exact(sock, 2)
            if aver != 1 or astatus != 0:
                raise ConnectionError("SOCKS5 authentication failed")
        elif chosen != 0x00:
            raise ConnectionError("unsupported SOCKS5 authentication method")

        addr_payload: bytes
        try:
            ip = ipaddress.ip_address(target_host)
        except ValueError:
            if not remote_dns:
                info = socket.getaddrinfo(target_host, target_port, type=socket.SOCK_STREAM)
                ip = ipaddress.ip_address(info[0][4][0])
                addr_payload = (b"\x01" if ip.version == 4 else b"\x04") + ip.packed
            else:
                hb = target_host.encode("idna")
                if not 1 <= len(hb) <= 255:
                    raise ValueError("target hostname length out of range")
                addr_payload = b"\x03" + bytes([len(hb)]) + hb
        else:
            addr_payload = (b"\x01" if ip.version == 4 else b"\x04") + ip.packed

        sock.sendall(b"\x05\x01\x00" + addr_payload + struct.pack("!H", target_port))
        rver, rep, _rsv, atyp = _recv_exact(sock, 4)
        if rver != 5 or rep != 0:
            raise ConnectionError(f"SOCKS5 CONNECT failed (code {rep})")
        if atyp == 1:
            _recv_exact(sock, 6)
        elif atyp == 4:
            _recv_exact(sock, 18)
        elif atyp == 3:
            n = _recv_exact(sock, 1)[0]
            _recv_exact(sock, n + 2)
        else:
            raise ConnectionError("invalid SOCKS5 reply address type")
        return sock
    except BaseException:
        sock.close()
        raise


def _tune_socket(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for name, value in (("TCP_KEEPIDLE", 30), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 3)):
            opt = getattr(socket, name, None)
            if opt is not None:
                sock.setsockopt(socket.IPPROTO_TCP, opt, value)
    except OSError:
        pass


def open_tunnel(host: str, port: int, *, use_tls: bool, proxy_url: str | None,
                timeout: float) -> tuple[socket.socket, bytes]:
    leftover = b""
    if proxy_url:
        scheme, ph, pp, user, pwd = parse_proxy_url(proxy_url)
        if scheme == "http":
            sock, leftover = _open_http_connect(ph, pp, host, port, user, pwd, timeout)
            if use_tls and leftover:
                sock.close()
                raise ConnectionError("unexpected trailing bytes before TLS handshake")
        else:
            sock = _open_socks5(ph, pp, host, port, user, pwd, timeout, remote_dns=(scheme == "socks5h"))
    else:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.settimeout(timeout)
    _tune_socket(sock)
    if use_tls:
        try:
            ctx = ssl.create_default_context()
            sock = ctx.wrap_socket(sock, server_hostname=host)
            sock.settimeout(timeout)
        except BaseException:
            sock.close()
            raise
    return sock, leftover


@dataclass(frozen=True)
class PoolJob:
    job_id: str
    height: int
    header: bytes
    ancestors: tuple[bytes, ...]
    share_target: int
    share_bits: str | None = None
    difficulty: float | None = None
    clean_jobs: bool = False
    clean_epoch: int = 0

    @property
    def prev_hash(self) -> bytes:
        return self.header[4:36]

    def same_tip(self, other: PoolJob | None) -> bool:
        return other is not None and self.height == other.height and self.prev_hash == other.prev_hash

    def is_superseded_by(self, other: PoolJob | None) -> bool:
        """True when a newer notify invalidates in-flight work for this job."""
        if other is None:
            return True
        if not self.same_tip(other):
            return True
        if other.clean_epoch > self.clean_epoch:
            return True
        return bool(other.clean_jobs and other.job_id != self.job_id)

    @classmethod
    def from_notify(cls, params: object) -> PoolJob:
        if not isinstance(params, dict):
            raise ValueError("mining.notify params must be a JSON object")
        cert = params.get("required_cert_version")
        if type(cert) is not int or cert != 4:
            raise ValueError("pool job must require certificate version 4")
        job_id = params.get("job_id")
        if not isinstance(job_id, str) or not 1 <= len(job_id) <= 256:
            raise ValueError("invalid pool job_id")
        height = params.get("height")
        if type(height) is not int or height < 0:
            raise ValueError("invalid pool block height")
        header = _hex_bytes(params.get("header"), 76, "header")
        raw_anc = params.get("ancestor_headers")
        if not isinstance(raw_anc, list) or not 1 <= len(raw_anc) <= 4:
            raise ValueError("V4 pool job requires 1 to 4 ancestor headers")
        ancestors = tuple(_hex_bytes(item, 108, "ancestor_header") for item in raw_anc)
        check_headers(header, ancestors)

        share_bits_raw = params.get("share_bits")
        share_bits_str: str | None = None
        bits_target: int | None = None
        if share_bits_raw is not None:
            bits_target = decode_compact_target(share_bits_raw)
            share_bits_str = share_bits_raw if isinstance(share_bits_raw, str) else f"{share_bits_raw:08x}"

        target_raw = params.get("target")
        if target_raw is not None:
            if not isinstance(target_raw, str) or len(target_raw) != 64:
                raise ValueError("invalid 256-bit share target")
            share_target = int.from_bytes(_hex_bytes(target_raw, 32, "target"), "big")
            if not 0 < share_target <= _U256:
                raise ValueError("share target out of range")
        elif bits_target is not None:
            share_target = bits_target
        else:
            raise ValueError("mining.notify missing both target and share_bits")

        diff_val = params.get("difficulty")
        difficulty: float | None = None
        if type(diff_val) in (int, float) and math.isfinite(diff_val) and diff_val > 0:
            difficulty = float(diff_val)
        clean_jobs = bool(params.get("clean_jobs", False))
        return cls(job_id, height, header, ancestors, share_target, share_bits_str, difficulty, clean_jobs)


def _opening_wire_limit(rows: int, first: int, opened: int, stride: int) -> int:
    first_leaf = first * stride // CHUNK
    end_leaf = ((first + opened) * stride + CHUNK - 1) // CHUNK
    total_leaves = (rows * stride + CHUNK - 1) // CHUNK
    max_siblings = 2 * max(0, total_leaves - 1).bit_length()
    return 72 + (end_leaf - first_leaf) * (CHUNK + 16) + 32 * max_siblings + 8 * opened


def _checked_proof_limit(plan: Plan, tile: int) -> int:
    m, n, k, h, w = plan.dims
    total = (m // h) * (n // w)
    if type(tile) is not int or not 0 <= tile < total:
        raise ValueError("candidate tile is out of range")
    row = (tile // (n // w)) * h
    col = (tile % (n // w)) * w
    if witness_bytes(m, n, k, h, w, row, col) > MAX_WITNESS:
        raise ValueError("candidate exceeds the official witness cap")
    pa, pb = parameters(*plan.dims)
    head = 16 + len(plan.ancestors) * 108 + len(pa) + len(pb) + 1
    body = (_opening_wire_limit(m, row, h, k) + _opening_wire_limit(n, col, w, k)
            + _opening_wire_limit(m, row, h, k // 4) + _opening_wire_limit(n, col, w, k // 4))
    return min(MAX_PROOF_BYTES, head + body)


def open_tile_proof(program: Path, directory: Path, tile: int, out: Path, limit: int, *, env=None,
                    timeout: float = 60.0, device: int | None = None) -> tuple[bytes, str]:
    """Invoke pearl-fp8-open and verify its byte-count and SHA-256 receipt (stdlib-only)."""
    if out.exists():
        raise FileExistsError(out)
    cmd = [str(program.resolve()), "--control", str((directory / "control.bin").resolve()),
           "--roots", str((directory / "roots.bin").resolve()),
           "--tile-index", str(tile), "--out", str(out.resolve())]
    if device is not None:
        cmd.extend(["--device", str(device)])
    reply = subprocess.run(cmd, check=True, text=True, capture_output=True, env=env, timeout=timeout).stdout
    if len(reply) > 65536:
        raise ValueError("oversized prover acknowledgement")
    receipt = json.loads(reply)
    if not isinstance(receipt, dict) or type(receipt.get("tile")) is not int or receipt["tile"] != tile:
        raise ValueError("prover acknowledged the wrong tile")
    declared = receipt.get("proof_bytes")
    if type(declared) is not int or not 0 < declared <= limit:
        raise ValueError("invalid prover proof byte count")
    info = out.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != declared:
        raise ValueError("prover output size differs from its acknowledgement")
    data = out.read_bytes()
    if len(data) != declared:
        raise ValueError("proof changed while being read")
    digest = hashlib.sha256(data).hexdigest()
    if "proof_sha256" in receipt and receipt["proof_sha256"] != digest:
        raise ValueError("prover SHA-256 acknowledgement does not match proof bytes")
    return data, digest


def encode_plain_proof(raw: bytes, *, use_gzip: bool = True) -> str:
    if not raw or len(raw) > MAX_PROOF_BYTES:
        raise ValueError("serialized proof exceeds Stratum size limit")
    payload = gzip.compress(raw, compresslevel=6) if use_gzip else raw
    encoded = base64.b64encode(payload).decode("ascii")
    if len(encoded) > MAX_SUBMIT_B64:
        raise ValueError("encoded proof exceeds Stratum base64 limit")
    return encoded


def classify_submit_reply(reply: object) -> tuple[str, int | None, str]:
    """Classify a mining.submit JSON-RPC reply into status, optional code, and short note."""
    if not isinstance(reply, dict):
        raise StratumError("malformed Stratum reply")
    if reply.get("result") is True and reply.get("error") is None:
        return "accepted", None, ""
    err = reply.get("error")
    code: int | None = None
    message = ""
    detail = ""
    if isinstance(err, dict):
        c = err.get("code")
        if type(c) is int:
            code = c
        if isinstance(err.get("message"), str):
            message = err["message"]
        if err.get("detail") is not None:
            detail = str(err["detail"])
    elif isinstance(err, list) and len(err) >= 2:
        if type(err[0]) is int:
            code = err[0]
        if isinstance(err[1], str):
            message = err[1]
    elif isinstance(err, str):
        message = err
    combined = (message + " " + detail).strip()
    if code == 21:
        return "stale", code, message[:160]
    if code == 22:
        return "duplicate", code, message[:160]
    if code == 23:
        return "low_difficulty", code, message[:160]
    if code == 26 and "admissible" in combined.lower():
        return "inadmissible", code, "jackpot not admissible"
    return "rejected", code, combined[:200]


class StratumClient:
    """Single TCP/TLS Stratum V4 session with background mining.notify tracking."""

    def __init__(self, url: str, wallet: str, *, worker: str = "w1", password: str = "x",
                 agent: str = "", proxy_url: str | None = None, timeout: float = DEFAULT_RPC_TIMEOUT,
                 connector=None):
        if not isinstance(wallet, str) or not wallet.strip():
            raise ValueError("wallet address is required")
        self.host, self.port, self.use_tls = parse_pool_url(url)
        if proxy_url:
            parse_proxy_url(proxy_url)
        self.proxy_url = proxy_url
        self.wallet = wallet.strip()
        self.worker = worker.strip()
        self.password = password
        self.agent = agent
        self.timeout = timeout
        self._connector = open_tunnel if connector is None else connector
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._stop = threading.Event()
        self._job_ready = threading.Event()
        self._closed_err: Exception | None = None
        self._next_id = 0
        self._pending: dict[int, queue.Queue] = {}
        self._latest_job: PoolJob | None = None
        self._pending_target: int | None = None
        self._clean_epoch = 0
        self._tip_callback = None

    def set_tip_callback(self, callback) -> None:
        with self._lock:
            self._tip_callback = callback

    def connect(self) -> None:
        self.close()
        stop_ev = threading.Event()
        with self._lock:
            self._stop = stop_ev
            self._job_ready.clear()
            self._closed_err = None
            self._latest_job = None
            self._pending_target = None
            self._clean_epoch = 0
        sock, leftover = self._connector(
            self.host, self.port, use_tls=self.use_tls, proxy_url=self.proxy_url, timeout=self.timeout
        )
        sock.settimeout(1.0)
        self._sock = sock
        self._reader = threading.Thread(
            target=self._read_loop, args=(leftover, sock, stop_ev), name="stratum-reader", daemon=True
        )
        self._reader.start()
        params = {"wallet": self.wallet, "pass": self.password, "agent": self.agent}
        if self.worker:
            params["worker"] = self.worker
        reply = self.call("mining.authorize", params, timeout=self.timeout)
        if not isinstance(reply, dict) or reply.get("result") is not True or reply.get("error") is not None:
            self.close()
            raise StratumError("pool authorization failed")
        if not self._job_ready.wait(timeout=self.timeout):
            self.close()
            raise TimeoutError("timed out waiting for initial mining.notify")
        with self._lock:
            err = self._closed_err
            has_job = self._latest_job is not None
        if err is not None or not has_job:
            self.close()
            raise ConnectionError("Stratum connection lost before initial mining.notify") from err

    def _fail_pending(self, exc: Exception, stop_ev: threading.Event | None = None) -> None:
        with self._lock:
            if stop_ev is not None and stop_ev is not self._stop:
                return
            self._closed_err = exc
            waiters = list(self._pending.values())
            self._pending.clear()
            cb = self._tip_callback
        for waiter in waiters:
            try:
                waiter.put_nowait(exc)
            except queue.Full:
                pass
        self._job_ready.set()
        if cb is not None:
            try:
                cb(None)
            except Exception:
                pass

    def _handle_line(self, raw_line: bytes) -> None:
        text = raw_line.decode("utf-8", errors="strict").strip()
        if not text:
            return
        msg = json.loads(text)
        if not isinstance(msg, dict):
            raise StratumError("Stratum message must be a JSON object")
        method = msg.get("method")
        if method == "mining.notify":
            job = PoolJob.from_notify(msg.get("params"))
            cb = None
            with self._lock:
                prev = self._latest_job
                if prev is not None and (not prev.same_tip(job) or (job.clean_jobs and job.job_id != prev.job_id)):
                    self._clean_epoch += 1
                target_val = self._pending_target if self._pending_target is not None else job.share_target
                self._pending_target = None
                job = PoolJob(
                    job.job_id, job.height, job.header, job.ancestors,
                    target_val, job.share_bits, job.difficulty, job.clean_jobs,
                    self._clean_epoch,
                )
                self._latest_job = job
                if prev is not None and prev.is_superseded_by(job):
                    cb = self._tip_callback
            self._job_ready.set()
            if cb is not None:
                try:
                    cb(job)
                except Exception:
                    pass
            return
        if method == "mining.set_target":
            params = msg.get("params")
            raw_t = params.get("target") if isinstance(params, dict) else (
                params[0] if isinstance(params, list) and len(params) == 1 else None
            )
            if isinstance(raw_t, str) and len(raw_t) == 64:
                new_target = int.from_bytes(_hex_bytes(raw_t, 32, "target"), "big")
                if 0 < new_target <= _U256:
                    with self._lock:
                        cur = self._latest_job
                        if cur is not None:
                            self._latest_job = PoolJob(
                                cur.job_id, cur.height, cur.header, cur.ancestors,
                                new_target, cur.share_bits, cur.difficulty, cur.clean_jobs,
                                cur.clean_epoch,
                            )
                        else:
                            self._pending_target = new_target
            return
        rid = msg.get("id")
        if type(rid) is int:
            with self._lock:
                waiter = self._pending.pop(rid, None)
            if waiter is not None:
                waiter.put(msg)

    def _read_loop(self, initial: bytes, sock: socket.socket | None, stop_ev: threading.Event) -> None:
        buf = bytearray(initial)
        try:
            while not stop_ev.is_set():
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        if len(buf) > MAX_INBOUND_LINE:
                            raise StratumError("oversized inbound Stratum line")
                        break
                    if nl > MAX_INBOUND_LINE:
                        raise StratumError("oversized inbound Stratum line")
                    line = bytes(buf[:nl])
                    del buf[:nl + 1]
                    self._handle_line(line)
                if sock is None:
                    break
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    raise ConnectionError("Stratum connection closed by pool")
                buf.extend(chunk)
        except Exception as exc:
            if not stop_ev.is_set():
                self._fail_pending(exc, stop_ev=stop_ev)

    def call(self, method: str, params: dict, *, timeout: float | None = None) -> dict:
        sock = self._sock
        if sock is None:
            raise ConnectionError("Stratum session is not connected")
        waiter: queue.Queue = queue.Queue(maxsize=1)
        with self._lock:
            if self._closed_err is not None:
                raise ConnectionError("Stratum session closed") from self._closed_err
            self._next_id += 1
            rid = self._next_id
            self._pending[rid] = waiter
        line = json.dumps({"id": rid, "method": method, "params": params}, separators=(",", ":")).encode("ascii") + b"\n"
        try:
            with self._send_lock:
                sock.sendall(line)
            try:
                item = waiter.get(timeout=self.timeout if timeout is None else timeout)
            except queue.Empty as exc:
                raise TimeoutError("timed out waiting for Stratum reply") from exc
        except BaseException:
            with self._lock:
                self._pending.pop(rid, None)
            raise
        if isinstance(item, BaseException):
            raise ConnectionError("Stratum connection lost") from item
        return item

    def latest_job(self) -> PoolJob:
        with self._lock:
            if self._closed_err is not None:
                raise ConnectionError("Stratum session closed") from self._closed_err
            if self._latest_job is None:
                raise ConnectionError("no active Stratum job")
            return self._latest_job

    def submit(self, job_id: str, raw_proof: bytes, *, use_gzip: bool = True) -> dict:
        encoded = encode_plain_proof(raw_proof, use_gzip=use_gzip)
        return self.call("mining.submit", {"job_id": job_id, "plain_proof": encoded}, timeout=self.timeout)

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        reader = self._reader
        self._reader = None
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=1.5)
        self._fail_pending(ConnectionError("Stratum session closed"))


def _local_verify(pm, header_bytes: bytes, raw: bytes, *,
                  share_target: int | None = None, share_bits: str | None = None) -> tuple[bool, str]:
    header = pm.IncompleteBlockHeader.from_bytes(header_bytes)
    proof = pm.PlainProofV4.from_base64(base64.b64encode(raw).decode("ascii"))
    nbits_override: int | None = None
    if share_target is not None:
        nbits_override = encode_compact_target_ceil(share_target)
    elif share_bits is not None:
        nbits_override = encode_compact_target_ceil(decode_compact_target(share_bits))
    if nbits_override is not None:
        try:
            ok, detail = pm.verify_plain_proof_for_cert_version(4, header, proof, nbits_override=nbits_override)
        except TypeError as exc:
            raise ValueError("the supplied pearl_mining verifier lacks nbits_override support for pool targets") from exc
    else:
        ok, detail = pm.verify_plain_proof_for_cert_version(4, header, proof)
    return bool(ok), str(detail)


def _supports_live_scan(scan_fn) -> bool:
    if scan_fn is scan_plan:
        return True
    try:
        sig = inspect.signature(scan_fn)
    except (TypeError, ValueError):
        return False
    return "cancel_file" in sig.parameters and "on_hit" in sig.parameters


def scan_and_submit_once(args, client: StratumClient, job: PoolJob, attempt: int, worker,
                         *, seen_shares: set[tuple[str, str]], pm=None,
                         scan_fn=scan_plan, open_fn=open_tile_proof) -> dict:
    validate_stream_request(args)
    if args.ancestor_depth > len(job.ancestors):
        raise ValueError(f"requested ancestor depth {args.ancestor_depth}, but pool supplied {len(job.ancestors)}")
    h, w = map(int, args.tile.lower().split("x"))
    dims = (args.m, args.n, args.k, h, w)
    total_tiles = (args.m // h) * (args.n // w)
    plan = Plan(dims, secrets.token_bytes(32), job.header, job.ancestors[:args.ancestor_depth],
                share_target=job.share_target)
    display = getattr(args, "rate_display", None)
    use_gzip = not getattr(args, "no_gzip", False)
    prover_env = scanner_environment(args)
    max_shares = getattr(args, "max_shares", 0)
    work_parent = getattr(args, "work_dir", None)
    if work_parent is not None:
        Path(work_parent).mkdir(mode=0o700, parents=True, exist_ok=True)

    # Stream hits and cancel mid-scan whenever pure-CPU .cut checkpoints are enabled.
    live_stream = (_supports_live_scan(scan_fn)
                   and getattr(args, "proof_checkpoints", "0") == "1"
                   and getattr(args, "fast_profile", False))

    accepted = rejected = stale = duplicate = low_diff = inadmissible = 0
    last_error = ""
    aborted = False
    scanned_tiles = total_tiles

    def submit_one(stage: Path, tile: int) -> str:
        nonlocal accepted, rejected, stale, duplicate, low_diff, inadmissible, last_error
        try:
            cur = client.latest_job()
        except ConnectionError:
            raise
        if job.is_superseded_by(cur):
            stale += 1
            return "stop_stale"
        try:
            proof_limit = _checked_proof_limit(plan, tile)
        except ValueError:
            inadmissible += 1
            return "continue"
        proof_out = stage / f"tile-{tile}.plain.bin"
        try:
            if open_fn is open_tile_proof:
                raw, sha = open_fn(Path(args.gpu_prover), stage, tile, proof_out,
                                   proof_limit, env=prover_env, device=getattr(args, "device", None))
            else:
                raw, sha = open_fn(Path(args.gpu_prover), stage, tile, proof_out,
                                   proof_limit, env=prover_env)
        finally:
            try:
                proof_out.unlink()
            except OSError:
                pass
        key = (job.job_id, sha)
        if key in seen_shares:
            duplicate += 1
            return "continue"
        if pm is not None:
            ok, detail = _local_verify(pm, job.header, raw,
                                       share_target=job.share_target, share_bits=job.share_bits)
            if not ok:
                if detail == "The jackpot is not admissible":
                    inadmissible += 1
                    return "continue"
                rejected += 1
                last_error = detail[:160]
                return "continue"
        if len(seen_shares) >= MAX_SEEN_SHARES:
            seen_shares.clear()
        seen_shares.add(key)
        reply = client.submit(job.job_id, raw, use_gzip=use_gzip)
        status, code, note = classify_submit_reply(reply)
        if status == "accepted":
            accepted += 1
            if max_shares and accepted >= max_shares:
                return "stop_max"
        elif status == "stale":
            stale += 1
            return "stop_stale"
        elif status == "duplicate":
            duplicate += 1
        elif status == "low_difficulty":
            low_diff += 1
        elif status == "inadmissible":
            inadmissible += 1
        else:
            rejected += 1
            last_error = f"code={code} {note}".strip()
        return "continue"

    with tempfile.TemporaryDirectory(dir=work_parent, prefix=".fp8-pool-") as tmp:
        stage = Path(tmp)
        if display is not None:
            display.phase("scanning")
        t0 = time.perf_counter()
        if live_stream:
            cancel_path = stage / ".cancel"
            stop_submit = threading.Event()
            tip_changed = threading.Event()
            hit_queue: queue.Queue = queue.Queue()
            submit_error: list[BaseException] = []
            cancel_lock = threading.Lock()
            cancel_closed = False

            def trigger_cancel(is_tip: bool = False) -> None:
                if is_tip:
                    tip_changed.set()
                with cancel_lock:
                    if cancel_closed:
                        return
                    try:
                        with open(cancel_path, "ab"):
                            pass
                    except OSError:
                        pass

            def on_tip_event(new_job: PoolJob | None) -> None:
                if new_job is None or job.is_superseded_by(new_job):
                    stop_submit.set()
                    trigger_cancel(is_tip=new_job is not None)

            def submit_loop() -> None:
                nonlocal stale
                while True:
                    tile = hit_queue.get()
                    if tile is None:
                        return
                    if stop_submit.is_set():
                        if tip_changed.is_set():
                            stale += 1
                        continue
                    try:
                        action = submit_one(stage, tile)
                    except BaseException as exc:
                        submit_error.append(exc)
                        stop_submit.set()
                        trigger_cancel(is_tip=False)
                        continue
                    if action == "stop_stale":
                        stop_submit.set()
                        trigger_cancel(is_tip=True)
                    elif action == "stop_max":
                        stop_submit.set()
                        trigger_cancel(is_tip=False)

            def on_stream_hit(_roots, tile: int, _fold: bytes, _digest: bytes) -> None:
                hit_queue.put(tile)

            set_cb = getattr(client, "set_tip_callback", None)
            submitter = threading.Thread(target=submit_loop, name="stratum-submit", daemon=True)
            submitter.start()
            try:
                if set_cb is not None:
                    set_cb(on_tip_event)
                # Close the race window if the tip switched before callback registration.
                try:
                    latest = client.latest_job()
                    if job.is_superseded_by(latest):
                        on_tip_event(latest)
                except ConnectionError:
                    stop_submit.set()
                    trigger_cancel(is_tip=False)
                    raise
                if tip_changed.is_set():
                    roots, count, report = None, 0, {
                        "aborted": True, "tiles": 0, "scan_wall_s": 0.0, "scan_equivalent_th_s": 0.0,
                    }
                else:
                    roots, count, report = scan_fn(
                        plan, args, stage, worker, cancel_file=cancel_path, on_hit=on_stream_hit
                    )
            except BaseException:
                stop_submit.set()
                trigger_cancel(is_tip=False)
                raise
            finally:
                if set_cb is not None:
                    set_cb(None)
                with cancel_lock:
                    cancel_closed = True
                hit_queue.put(None)
                while submitter.is_alive():
                    submitter.join(timeout=0.2)

            t1 = time.perf_counter()
            aborted = bool(report.get("aborted", False))
            raw_tiles = report.get("tiles", total_tiles)
            scanned_tiles = raw_tiles if type(raw_tiles) is int and 0 <= raw_tiles <= total_tiles else total_tiles
            if display is not None and scanned_tiles > 0:
                display.completed(scanned_tiles * h * w * args.k, t1 - t0, t1,
                                  "tip switched" if (aborted and tip_changed.is_set()) else "scan complete")
            if submit_error:
                raise submit_error[0]
            if not aborted and count == 0:
                pass
            elif aborted and not tip_changed.is_set() and not (max_shares and accepted >= max_shares):
                # Re-check connection state when cancel was triggered by a disconnect.
                client.latest_job()
        else:
            roots, count, report = scan_fn(plan, args, stage, worker)
            t1 = time.perf_counter()
            if display is not None:
                display.completed(args.m * args.n * args.k, t1 - t0, t1,
                                  "submitting shares" if count else "scan complete")
            meta = plan.meta(roots)
            if count:
                cur = client.latest_job()
                if job.is_superseded_by(cur):
                    stale += count
                else:
                    hits_path = stage / "hits.phits"
                    for tile, _fold, _digest in sparse.verified_records(meta, hits_path):
                        if display is not None:
                            display.phase("submitting")
                        action = submit_one(stage, tile)
                        if action in ("stop_stale", "stop_max"):
                            break

    if accepted:
        status_label = "share_accepted"
    elif aborted and not (rejected or duplicate or low_diff):
        status_label = "aborted_tip_change"
    elif stale and not (rejected or duplicate or low_diff):
        status_label = "stale_before_submit"
    else:
        status_label = "no_share"

    summary = {
        "status": status_label,
        "attempt": attempt,
        "height": job.height,
        "job_id": job.job_id,
        "operand_mode": preset_operand_mode(args),
        "tickets": total_tiles,
        "scanned_tiles": scanned_tiles,
        "aborted": aborted,
        "threshold_hits": count,
        "shares_accepted": accepted,
        "shares_rejected": rejected + duplicate + low_diff,
        "shares_stale": stale,
        "shares_inadmissible": inadmissible,
        "gzip": use_gzip,
        "scan_wall_s": report["scan_wall_s"],
        "scan_equivalent_th_s": report["scan_equivalent_th_s"],
    }
    if last_error:
        summary["last_error"] = last_error
    return summary


def run_pool(args, client: StratumClient, worker, *, pm=None, sleep_fn=time.sleep,
             scan_submit_fn=scan_and_submit_once, worker_factory=None) -> int:
    attempt = 0
    total_accepted = 0
    total_rejected = 0
    total_stale = 0
    seen_shares: set[tuple[str, str]] = set()
    backoff = DEFAULT_BACKOFF_INITIAL
    connected = False
    outage_active = False
    outage_started = 0.0
    outage_last_log = 0.0
    outage_errors = 0
    outage_suppressed = 0
    display = getattr(args, "rate_display", None)
    max_attempts = getattr(args, "attempts", 0)
    max_shares = getattr(args, "max_shares", 0)
    owned_worker = None
    cur_worker = worker

    def _note_outage():
        nonlocal outage_active, outage_started, outage_last_log, outage_errors, outage_suppressed
        now = time.monotonic()
        outage_errors += 1
        if not outage_active:
            outage_active = True
            outage_started = now
            outage_last_log = now
            outage_suppressed = 0
            print(json.dumps({"event": "pool_disconnected", "errors": outage_errors}), file=sys.stderr, flush=True)
        elif now - outage_last_log >= 300.0:
            print(json.dumps({"event": "pool_disconnected", "errors": outage_errors,
                              "suppressed": outage_suppressed,
                              "outage_duration_s": round(now - outage_started, 1)}),
                  file=sys.stderr, flush=True)
            outage_suppressed = 0
            outage_last_log = now
        else:
            outage_suppressed += 1

    def _note_recovery():
        nonlocal outage_active, outage_started, outage_last_log, outage_errors, outage_suppressed
        if not outage_active:
            return
        print(json.dumps({"event": "pool_reconnected",
                          "outage_duration_s": round(time.monotonic() - outage_started, 1),
                          "total_errors": outage_errors}),
              file=sys.stderr, flush=True)
        outage_active = False
        outage_started = 0.0
        outage_last_log = 0.0
        outage_errors = 0
        outage_suppressed = 0

    def ensure_worker():
        nonlocal cur_worker, owned_worker
        if cur_worker is not None and getattr(cur_worker, "closed", False) and worker_factory is not None:
            if owned_worker is not None:
                owned_worker.close(graceful=False)
            owned_worker = worker_factory()
            cur_worker = owned_worker
        return cur_worker

    try:
        while (max_attempts == 0 or attempt < max_attempts) and (max_shares == 0 or total_accepted < max_shares):
            if not connected:
                if display is not None:
                    display.phase("connecting to pool")
                try:
                    client.connect()
                    connected = True
                    backoff = DEFAULT_BACKOFF_INITIAL
                    _note_recovery()
                except StratumError:
                    raise
                except (OSError, TimeoutError, ValueError):
                    if max_attempts == 1:
                        raise
                    if display is not None:
                        display.phase("reconnecting")
                    _note_outage()
                    sleep_fn(backoff)
                    backoff = min(DEFAULT_BACKOFF_MAX, backoff * 2.0)
                    continue
            try:
                job = client.latest_job()
                attempt += 1
                remaining_shares = (max_shares - total_accepted) if max_shares else 0
                prev_cap = getattr(args, "max_shares", 0)
                if max_shares:
                    args.max_shares = remaining_shares
                try:
                    result = scan_submit_fn(args, client, job, attempt, ensure_worker(), seen_shares=seen_shares, pm=pm)
                finally:
                    args.max_shares = prev_cap
            except (ConnectionError, TimeoutError, OSError, StratumError):
                client.close()
                connected = False
                if max_attempts and attempt >= max_attempts:
                    raise
                if display is not None:
                    display.phase("reconnecting")
                _note_outage()
                sleep_fn(backoff)
                backoff = min(DEFAULT_BACKOFF_MAX, backoff * 2.0)
                continue

            total_accepted += result["shares_accepted"]
            total_rejected += result["shares_rejected"]
            total_stale += result["shares_stale"]
            out = {**result, "total_accepted": total_accepted, "total_rejected": total_rejected, "total_stale": total_stale}
            print(json.dumps(out), flush=True)
        return 0 if (max_shares == 0 or total_accepted >= max_shares) else 2
    finally:
        client.close()
        if owned_worker is not None:
            owned_worker.close(graceful=False)


def connect(args) -> int:
    """Connect to the configured Pearl V4 Stratum pool and mine continuously."""
    pm = None
    if getattr(args, "native_dir", None) is not None:
        import host_miner as miner
        pm = miner.import_verifier(args.native_dir)
    client = StratumClient(
        args.url,
        args.wallet,
        worker=args.worker,
        password=args.password,
        agent=args.agent,
        proxy_url=getattr(args, "proxy", None),
        timeout=getattr(args, "rpc_timeout", DEFAULT_RPC_TIMEOUT),
    )
    from cuda_worker import CudaWorker
    def make_worker():
        return CudaWorker(args.scanner, request_timeout=getattr(args, "worker_timeout", None),
                          env=scanner_environment(args))
    with scanner_session(args) as worker:
        return run_pool(args, client, worker, pm=pm,
                        worker_factory=(make_worker if getattr(args, "persistent", False) else None))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True, help="pool URL (stratum+tcp://host:port or stratum+ssl://host:port)")
    p.add_argument("--wallet", required=True, help="payout address or pool username")
    p.add_argument("--worker", default="w1", help="worker name (default: w1)")
    p.add_argument("--pass", dest="password", default="x", help="pool password, e.g. x or d=<diff> (default: x)")
    p.add_argument("--agent", default="", help="optional client agent string sent in mining.authorize")
    p.add_argument("--proxy", default=None, help="optional http://, socks5://, or socks5h:// proxy URL")
    p.add_argument("--no-gzip", action="store_true", help="send raw uncompressed base64 PlainProofV4")
    p.add_argument("--scanner", required=True, type=Path, help="compiled pearl-fp8-scan executable")
    p.add_argument("--gpu-prover", required=True, type=Path, help="compiled pearl-fp8-open executable")
    p.add_argument("--native-dir", type=Path, help="optional official pearl_mining module directory for local pre-check")
    p.add_argument("--work-dir", type=Path, default=None, help="optional temporary directory for per-scan scratch files")
    p.add_argument("--ancestor-depth", type=int, choices=range(1, 5), default=1)
    p.add_argument("--attempts", type=int, default=0, help="maximum scans, or 0 to continue")
    p.add_argument("--max-shares", type=int, default=0, help="stop after N accepted shares, or 0 to continue")
    p.add_argument("--rpc-timeout", type=float, default=DEFAULT_RPC_TIMEOUT)
    add_geometry_options(p)
    add_scan_options(p)
    add_native_options(p)
    args = p.parse_args(argv)
    if args.attempts < 0 or args.max_shares < 0 or not math.isfinite(args.rpc_timeout) or args.rpc_timeout <= 0:
        p.error("invalid numeric limit or timeout")
    parse_pool_url(args.url)
    if args.proxy:
        parse_proxy_url(args.proxy)
    args.native_dense = True
    args.stream_b = True
    args.defer_filter = True
    args.fast_profile = True
    args.proof_checkpoints = "1"
    validate_stream_request(args)
    return connect(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
