#!/usr/bin/env python3
"""Host-side live template feeder & immediate ZK-prover/submitter for Pearl V4.

Talks ONLY to a local loopback `pearld` JSON-RPC node, either:
  1. Directly via the built-in loopback RPC backend (set `PEARL_RPC_JSON`, or
     `PEARL_RPC_URL` + `PEARL_RPC_USER` + `PEARL_RPC_PASSWORD`, plus
     `PEARL_PAYOUT_ADDRESS` or `PEARL_PAYOUT_ADDRESS_FILE`, and `PEARL_BUILD_DIR`), OR
  2. Via user-supplied `operations` / `solo_gateway` / `gateway_host` modules when
     `PEARL_GATEWAY_APP_DIR` is explicitly set.

All paths, credentials, pins, and model labels are supplied via environment variables
or CLI flags -- nothing host-specific or private is hardcoded.

Supported projection geometries (M in {1024, 2048, 4096}, tile 4x64, Device.B200):
  - qwen38 (Qwen/Qwen3.8-27B-FP8): 5 dense FP8 (N, K) shapes (6 projection families)
  - qwen4  (Qwen/Qwen4-35B-A3B-FP8): 5 dense BF16 (N, K) shapes (6 projection families)
    + 1 routed MoE FP8 w13 shape: (N=262144, K=2048, E=256)

Empirically measured Fp8Prover peak RSS on NVIDIA GB10 (12 Rayon threads):
  - K <= 4096  (Qwen4 dense & MoE w13):   9.7 - 13.0 GiB (~15 - 19s)
  - K <= 6144  (Qwen3.8 gate_up / attn): 19.2 - 21.4 GiB (~28 - 29s)
  - K = 17408  (Qwen3.8 mlp.down_proj):  63.6 GiB        (~89s)
"""

import argparse
import base64
from dataclasses import dataclass, replace
import hashlib
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import signal
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

GIB = 1 << 30
ALLOWED_M = {1024, 2048, 4096}
ALLOWED_RPC_METHODS = frozenset({
    "getcurrentnet",
    "getblockchaininfo",
    "getblockhash",
    "getblockheader",
    "getblocktemplate",
    "decoderawtransaction",
    "submitblock",
})
RPC_BODY_LIMIT = 64 * 1024 * 1024
MAX_CERT_PART = 62_000
U32 = struct.Struct("<I")

# Public upstream Pearl V4 consensus constants (commit 11956cb9).
DEFAULT_PIN = "11956cb9c42a1b22ba6301a724b6dace9a1384fd"
TESTNET2_NET_MAGIC = 0x50524C32
TESTNET2_GENESIS = "b0c86d0cd8825f4d72260d2de46f470429eece413811d5d82b5f2e2ea0336f96"
TESTNET2_FP8_HEIGHT = 150283
TESTNET2_FP8_BLOCK = "764f8c01eef28c2df5ee31fe3942b9ed8ac5d5863801fe0bdd40b04310b45b93"
VERIFIER_CACHE_SHA256 = "dc622c18897d980d241c6dfc7a382538bd97af1380befe1738f364b20398fc7d"
VERIFIER_CACHE_BLAKE3_PREFIX = "99c0f7da1c9814e94484f4031a3dfa34"

DEFAULT_MODEL_LABELS = {
    "qwen38": "Qwen/Qwen3.8-27B-FP8",
    "qwen4": "Qwen/Qwen4-35B-A3B-FP8",
    "both": "Qwen/Qwen4-35B-A3B-FP8",
}

QWEN38_SHAPES_NK = {
    (34816, 5120),  # mlp.gate_up_proj
    (5120, 17408),  # mlp.down_proj
    (16384, 5120),  # linear_attn.in_proj_qkvz
    (5120, 6144),   # linear_attn.out_proj / self_attn.o_proj
    (14336, 5120),  # self_attn.qkv_proj
}

QWEN4_SHAPES_NK = {
    (12288, 2048),  # linear_attn.in_proj_qkvz
    (2048, 4096),   # linear_attn.out_proj / self_attn.o_proj
    (9856, 2048),   # self_attn.qkv_proj
    (1024, 2048),   # mlp.shared_expert.gate_up_proj
    (10240, 2048),  # ple.kv_proj
}

QWEN4_MOE_SHAPES_NKE = {
    (262144, 2048, 256),  # mlp.experts w13 (256 experts x 1024 x 2048)
}

PROFILE_SHAPES_NK = {
    "qwen38": QWEN38_SHAPES_NK,
    "qwen4": QWEN4_SHAPES_NK,
    "both": QWEN38_SHAPES_NK | QWEN4_SHAPES_NK,
}

PROFILE_MOE_SHAPES_NKE = {
    "qwen38": set(),
    "qwen4": QWEN4_MOE_SHAPES_NKE,
    "both": QWEN4_MOE_SHAPES_NKE,
}


class NotReady(ValueError):
    """Raised when the local node has no active V4 block template."""


class NodeError(RuntimeError):
    """Raised on loopback pearld RPC errors."""


def sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _dsha(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _blob_hex(value: str, size: int | None = None) -> bytes:
    if not isinstance(value, str) or len(value) % 2:
        raise ValueError("Invalid hexadecimal field")
    raw = bytes.fromhex(value)
    if len(value) != 2 * len(raw) or (size is not None and len(raw) != size):
        raise ValueError("Incorrect hexadecimal field length")
    return raw


def _compact_count(n: int) -> bytes:
    if n < 253:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + U32.pack(n)
    return b"\xff" + struct.pack("<Q", n)


def _merkle_root(ids: list[str]) -> bytes:
    hashes = [_blob_hex(x, 32)[::-1] for x in ids]
    if not hashes:
        raise ValueError("Empty transaction tree")
    while len(hashes) > 1:
        if len(hashes) % 2:
            hashes.append(hashes[-1])
        hashes = [_dsha(hashes[i] + hashes[i + 1]) for i in range(0, len(hashes), 2)]
    return hashes[0]


def private_json(path: Path, value: dict, exclusive: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if os.name == "posix":
            os.chmod(tmp, 0o600)
        if exclusive:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return (int(line.split()[1]) * 1024) / GIB
    return 0.0


def required_prover_gib(k: int) -> float:
    """Measured Fp8Prover peak RSS + 6-10 GiB OS safety margin on GB10."""
    if k <= 4096:
        return 19.0
    if k <= 6144:
        return 29.0
    if k <= 17408:
        return 74.0
    return 92.0


class LoopbackNode:
    """Strict loopback-only pearld JSON-RPC client (no proxies, redirects, or wallet RPCs)."""

    def __init__(self, config: dict, timeout: float = 25.0):
        u = urlsplit(str(config["url"]))
        host = "127.0.0.1" if u.hostname == "localhost" else u.hostname
        if (
            u.scheme not in ("http", "https")
            or not host
            or not ipaddress.ip_address(host).is_loopback
            or u.port is None
            or u.username
            or u.password
            or u.query
            or u.fragment
            or u.path not in ("", "/")
        ):
            raise ValueError("Node RPC URL must be a loopback http(s)://host:port URL with no credentials or path")
        self.host = host
        self.port = int(u.port)
        self.tls = u.scheme == "https"
        self.timeout = float(timeout)
        self.context = ssl.create_default_context(cafile=config.get("ca_file")) if self.tls else None
        creds = f"{config['user']}:{config['password']}".encode("utf-8")
        self.authorization = "Basic " + _b64(creds)

    def call(self, method: str, params=()):
        if method not in ALLOWED_RPC_METHODS:
            raise ValueError(f"Disallowed RPC method: {method}")
        body = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": list(params)},
            separators=(",", ":"),
        )
        conn = (
            http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout, context=self.context)
            if self.tls
            else http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        )
        try:
            conn.request("POST", "/", body, {"Content-Type": "application/json", "Authorization": self.authorization})
            resp = conn.getresponse()
            raw = resp.read(RPC_BODY_LIMIT + 1)
            if len(raw) > RPC_BODY_LIMIT:
                raise NodeError("Oversized local node response")
            if resp.status != 200:
                raise NodeError(f"{method} returned HTTP {resp.status}")
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("id") != 1:
                raise NodeError("Unexpected local node RPC response")
            if data.get("error") is not None:
                err = data["error"]
                code = err.get("code") if isinstance(err, dict) else None
                raise NodeError(f"{method} returned RPC error {code}")
            if "result" not in data:
                raise NodeError("Unexpected local node RPC response (missing result)")
            return data["result"]
        finally:
            conn.close()


@dataclass(frozen=True)
class Template:
    job: dict
    header: bytes
    previous: bytes
    height: int
    longpoll: str
    txs: tuple


def _standalone_chain_info(node: LoopbackNode, network: str) -> tuple[int, bytes]:
    info = node.call("getblockchaininfo")
    chain = info.get("chain")
    height = info.get("blocks")
    if type(height) is not int or height < 0:
        raise ValueError("Invalid blockchain height from local node")
    if network == "testnet2":
        if (
            chain != "testnet2"
            or node.call("getcurrentnet") != TESTNET2_NET_MAGIC
            or node.call("getblockhash", [0]) != TESTNET2_GENESIS
        ):
            raise NotReady("Local node is not on Pearl testnet2 with the expected genesis")
        if height >= TESTNET2_FP8_HEIGHT and node.call("getblockhash", [TESTNET2_FP8_HEIGHT]) != TESTNET2_FP8_BLOCK:
            raise NotReady("Local testnet2 activation block does not match expected hash")
    elif network == "regtest":
        if chain != "regtest":
            raise NotReady(f"Expected regtest node, got chain={chain!r}")
    else:
        raise ValueError(f"Unsupported standalone PEARL_NETWORK={network!r} (supported: testnet2, regtest)")
    return height, _blob_hex(info["bestblockhash"], 32)[::-1]


def _validated_coinbase(node: LoopbackNode, tx: dict, payout: str, network: str, expected_script_hex: str) -> bytes:
    raw = _blob_hex(tx["data"])
    decoded = node.call("decoderawtransaction", [raw.hex()])
    vin = decoded["vin"]
    if decoded["txid"] != tx["hash"] or len(vin) != 1 or not vin[0].get("coinbase"):
        raise ValueError("First template transaction must be its declared coinbase")
    paid = [out for out in decoded["vout"] if out["value"] > 0]
    if not paid:
        raise ValueError("Coinbase has no positive payout output")
    if network == "testnet2" and not payout.startswith("tprl1p"):
        raise ValueError("A testnet2 Taproot payout address (tprl1p...) is required")
    if not payout:
        raise ValueError("Payout address must not be empty")
    expected_script = _blob_hex(expected_script_hex, 34) if expected_script_hex else None
    if expected_script is not None and expected_script[:2] != b"\x51\x20":
        raise ValueError("PEARL_PAYOUT_SCRIPT_HEX must be a 34-byte Taproot scriptPubKey (5120...)")
    for output in paid:
        script = output["scriptPubKey"]
        addresses = script.get("addresses") or ([script["address"]] if script.get("address") else [])
        if addresses != [payout] or script.get("address", payout) != payout:
            raise ValueError("Positive coinbase output does not pay the configured payout address")
        if expected_script is not None and _blob_hex(script["hex"]) != expected_script:
            raise ValueError("Coinbase scriptPubKey does not match PEARL_PAYOUT_SCRIPT_HEX")
    return raw


def _make_standalone_gateway(network: str, expected_script_hex: str):
    def live_template(node: LoopbackNode, payout: str, old: Template | None = None) -> Template:
        height, tip = _standalone_chain_info(node, network)
        if network == "testnet2" and height < TESTNET2_FP8_HEIGHT:
            raise NotReady(f"Local testnet2 is at height {height}, below FP8 activation {TESTNET2_FP8_HEIGHT}")
        t = node.call("getblocktemplate", [{"capabilities": ["coinbasetxn"], "rules": ["segwit"]}])
        bits = int(t["bits"], 16)
        previous = _blob_hex(t["previousblockhash"], 32)[::-1]
        if t.get("requiredcertversion") != 4 or t["height"] != height + 1 or previous != tip:
            raise NotReady("Tip changed or template has not reached certificate V4")
        ancestors = tuple(_blob_hex(h, 108) for h in t["ancestorheaders"])
        if not 1 <= len(ancestors) <= 4 or _dsha(ancestors[0]) != tip:
            raise ValueError("Template does not contain the expected parent ancestor header")
        if any(a[4:36] != _dsha(b) for a, b in zip(ancestors, ancestors[1:])):
            raise ValueError("Disconnected ancestor header window")
        exponent, mantissa = bits >> 24, bits & 0x7FFFFF
        if not 3 <= exponent <= 33 or not mantissa or (bits & 0x800000):
            raise ValueError("Invalid compact target bits")
        target = mantissa << (8 * (exponent - 3))
        if not 0 < target < (1 << 256) or target != int(t["target"], 16):
            raise ValueError("Template target disagrees with nBits")
        cb = t["coinbasetxn"]
        txids = [cb["hash"], *[tx["txid"] for tx in t["transactions"]]]
        prefix = struct.pack("<i", t["version"]) + tip + _merkle_root(txids)
        timestamp = t["curtime"]
        if old and old.longpoll == t["longpollid"] and old.header[:68] == prefix and old.header[72:] == U32.pack(bits):
            old_time = struct.unpack_from("<I", old.header, 68)[0]
            if t["mintime"] <= old_time <= t["maxtime"] and old.job["ancestor_headers"] == [_b64(x) for x in ancestors]:
                return old
        if not t["mintime"] <= timestamp <= t["maxtime"]:
            raise ValueError("Template timestamp outside node bounds")
        coinbase = _validated_coinbase(node, cb, payout, network, expected_script_hex)
        txs = (coinbase, *(_blob_hex(tx["data"]) for tx in t["transactions"]))
        header = prefix + struct.pack("<II", timestamp, bits)
        job = {
            "incomplete_header_bytes": _b64(header),
            "target": target,
            "cert_version": 4,
            "ancestor_headers": [_b64(x) for x in ancestors],
        }
        return Template(job=job, header=header, previous=tip, height=height + 1, longpoll=t["longpollid"], txs=txs)

    def assemble(template: Template, public: bytes, zk: bytes, intermediate: list[bytes]) -> tuple[str, bytes]:
        if not 0 < len(public) <= MAX_CERT_PART or not 0 < len(zk) <= MAX_CERT_PART:
            raise ValueError("Wrapped certificate exceeds V4 component byte limits (62,000 B)")
        if len(intermediate) > 3 or any(len(x) != 108 for x in intermediate):
            raise ValueError("Invalid intermediate ancestor headers")
        version = U32.pack(4)
        complete = template.header + _dsha(version + public)
        h = _dsha(complete)
        cert = (
            version
            + h
            + U32.pack(len(public))
            + public
            + U32.pack(len(zk))
            + zk
            + _compact_count(len(intermediate))
            + b"".join(intermediate)
        )
        wire = cert + complete + _compact_count(len(template.txs)) + b"".join(template.txs)
        return h[::-1].hex(), wire

    def verifier_entry(path: Path, device: int) -> bytes:
        from blake3 import blake3

        raw = Path(path).read_bytes()
        if sha256_hex(raw) != VERIFIER_CACHE_SHA256 or not blake3(raw).hexdigest().startswith(
            VERIFIER_CACHE_BLAKE3_PREFIX
        ):
            raise ValueError("Pinned 11956cb9 v4_cache.bin digest mismatch")
        entries = {}
        pos = 8
        if struct.unpack_from("<Q", raw)[0] != 2:
            raise ValueError("Incomplete v4_cache.bin header")
        for _ in range(2):
            hardware, size = struct.unpack_from("<BQ", raw, pos)
            pos += 9
            if hardware in entries or size > len(raw) - pos:
                raise ValueError("Invalid v4_cache.bin entry framing")
            entries[hardware] = raw[pos : pos + size]
            pos += size
        if pos != len(raw) or set(entries) != {0, 1}:
            raise ValueError("Invalid v4_cache.bin total size or device keys")
        return entries[device]

    return SimpleNamespace(
        b64=_b64,
        private_json=private_json,
        live_template=live_template,
        assemble=assemble,
        verifier_entry=verifier_entry,
    )


def _locate_verifier_so(build_dir: Path | None) -> Path:
    native_env = os.environ.get("PEARL_NATIVE_DIR", "").strip()
    candidates = []
    if native_env:
        candidates.append(Path(native_env).expanduser().resolve(strict=True))
    if build_dir is not None and (build_dir / "python").is_dir():
        candidates.append((build_dir / "python").resolve(strict=True))
    for d in candidates:
        direct = d / "pearl_mining.so"
        if direct.is_file() and not direct.is_symlink():
            return direct
        matches = sorted(p for p in d.glob("pearl_mining*.so") if p.is_file() and not p.is_symlink())
        if len(matches) == 1:
            return matches[0]
    raise FileNotFoundError("Could not locate pearl_mining*.so; set PEARL_NATIVE_DIR or PEARL_BUILD_DIR")


def _locate_v4_cache(build_dir: Path | None) -> Path:
    explicit = os.environ.get("PEARL_V4_CACHE_BIN", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve(strict=True)
    if build_dir is not None:
        for rel in ("source/zk-pow/src/v4/api/v4_cache.bin", "zk-pow/src/v4/api/v4_cache.bin"):
            cand = build_dir / rel
            if cand.is_file():
                return cand.resolve(strict=True)
    raise FileNotFoundError("Could not locate v4_cache.bin; set PEARL_V4_CACHE_BIN or PEARL_BUILD_DIR")


def _import_standalone_verifier(build_dir: Path | None, expected_sha: str):
    mod_path = _locate_verifier_so(build_dir)
    if expected_sha and sha256_file(mod_path).lower() != expected_sha.lower():
        raise ValueError("Unexpected pearl_mining extension SHA-256 digest")
    native_dir = str(mod_path.parent)
    if native_dir not in sys.path:
        sys.path.insert(0, native_dir)
    import pearl_mining

    if not Path(pearl_mining.__file__).samefile(mod_path):
        raise RuntimeError("Imported pearl_mining does not match the verified extension path")
    return pearl_mining


def _load_rpc_config() -> dict:
    rpc_json = os.environ.get("PEARL_RPC_JSON", "").strip()
    if rpc_json:
        cfg = json.loads(Path(rpc_json).expanduser().read_bytes())
        if not all(k in cfg for k in ("url", "user", "password")):
            raise ValueError("PEARL_RPC_JSON must contain 'url', 'user', and 'password'")
        return cfg
    url = os.environ.get("PEARL_RPC_URL", "").strip()
    user = os.environ.get("PEARL_RPC_USER", "").strip()
    password = os.environ.get("PEARL_RPC_PASSWORD", "")
    if not (url and user and password):
        raise RuntimeError(
            "Configure either PEARL_RPC_JSON, or PEARL_RPC_URL + PEARL_RPC_USER + PEARL_RPC_PASSWORD "
            "(or set PEARL_GATEWAY_APP_DIR for an external solo gateway package)"
        )
    cfg = {"url": url, "user": user, "password": password}
    ca = os.environ.get("PEARL_RPC_CA_FILE", "").strip()
    if ca:
        cfg["ca_file"] = str(Path(ca).expanduser().resolve(strict=True))
    return cfg


def _load_payout_address() -> str:
    addr = os.environ.get("PEARL_PAYOUT_ADDRESS", "").strip()
    if addr:
        return addr
    addr_file = os.environ.get("PEARL_PAYOUT_ADDRESS_FILE", "").strip()
    if addr_file:
        return Path(addr_file).expanduser().read_text(encoding="utf-8").strip()
    raise RuntimeError("Set PEARL_PAYOUT_ADDRESS or PEARL_PAYOUT_ADDRESS_FILE to your own payout address")


def load_local_node():
    network = os.environ.get("PEARL_NETWORK", "testnet2").strip() or "testnet2"
    pin = os.environ.get("PEARL_PIN", DEFAULT_PIN).strip() or DEFAULT_PIN
    verifier_sha = os.environ.get("PEARL_VERIFIER_SHA256", "").strip()
    app = os.environ.get("PEARL_GATEWAY_APP_DIR", "").strip()
    if app:
        app_path = Path(app).expanduser().resolve(strict=True)
        if str(app_path) not in sys.path:
            sys.path.insert(0, str(app_path))
        import operations as op
        import solo_gateway as gateway
        from gateway_host import import_verifier

        op.assert_root()
        eff_pin = os.environ.get("PEARL_PIN", "").strip() or getattr(op, "PIN", "")
        if eff_pin and (
            getattr(op, "PIN", eff_pin) != eff_pin
            or (op.BUILD / ".pin").read_text(encoding="utf-8").strip() != eff_pin
        ):
            raise ValueError("Pearl build pin mismatch")
        if verifier_sha and op.sha_file(op.BUILD / "python/pearl_mining.so").lower() != verifier_sha.lower():
            raise ValueError("Unexpected verifier library digest")
        node = gateway.Node(gateway.read_json(op.STATE / "rpc.json"))
        payout = (op.STATE / "payout-address.txt").read_text(encoding="utf-8").strip()
        ctx = SimpleNamespace(
            build_dir=op.BUILD,
            import_pm=lambda: import_verifier(op.BUILD / "python"),
            v4_cache_path=lambda: _locate_v4_cache(op.BUILD),
        )
        return ctx, gateway, node, payout, network, eff_pin

    build_env = os.environ.get("PEARL_BUILD_DIR", "").strip()
    build_dir = Path(build_env).expanduser().resolve(strict=True) if build_env else None
    if build_dir is not None and (build_dir / ".pin").is_file():
        actual_pin = (build_dir / ".pin").read_text(encoding="utf-8").strip()
        if actual_pin != pin:
            raise ValueError("Pearl build .pin does not match PEARL_PIN")
    node = LoopbackNode(_load_rpc_config())
    payout = _load_payout_address()
    script_hex = os.environ.get("PEARL_PAYOUT_SCRIPT_HEX", "").strip()
    gateway = _make_standalone_gateway(network, script_hex)
    ctx = SimpleNamespace(
        build_dir=build_dir,
        import_pm=lambda: _import_standalone_verifier(build_dir, verifier_sha),
        v4_cache_path=lambda: _locate_v4_cache(build_dir),
    )
    return ctx, gateway, node, payout, network, pin


def make_job_record(template, network: str, pin: str, model_rev: str) -> dict:
    return {
        "network": network,
        "pin": pin,
        "model": model_rev,
        "height": template.height,
        "job": template.job,
        "longpoll": template.longpoll,
        "issued_unix": time.time(),
    }


def validate_live_template(issued: dict, gateway, node, payout, network: str, pin: str, expected_model: str | None = None):
    if issued.get("network") != network:
        raise ValueError("Job belongs to a different network")
    if pin and issued.get("pin") != pin:
        raise ValueError("Job belongs to a different build pin")
    if expected_model and issued.get("model") != expected_model:
        raise ValueError("Job model does not match expected model revision")
    job = issued["job"]
    header = base64.b64decode(job["incomplete_header_bytes"], validate=True)
    if len(header) != 76 or job["cert_version"] != 4:
        raise ValueError("Invalid Pearl V4 job header")
    fresh = gateway.live_template(node, payout)
    if fresh.height != issued["height"] or fresh.longpoll != issued["longpoll"]:
        raise ValueError("Stale issued job")
    if fresh.header[:68] != header[:68] or fresh.header[72:] != header[72:]:
        raise ValueError("Stale parent, merkle root, or difficulty")
    if any(fresh.job[k] != job[k] for k in ("cert_version", "target", "ancestor_headers")):
        raise ValueError("Job difficulty or ancestors changed")
    previous = replace(fresh, header=header, job=job)
    checked = gateway.live_template(node, payout, old=previous)
    if checked.job != job or checked.height != issued["height"]:
        raise ValueError("Issued header is outside current node template")
    return checked


def submit_verified_candidate(
    cand_dir: Path,
    receipt_out: Path,
    profile: str = "both",
    on_need_memory=None,
    expected_model: str | None = None,
    rayon_threads: int = 12,
    wait_mem_s: float = 45.0,
) -> dict:
    """Verify PlainProofV4 (dense or routed MoE w13), wrap via Fp8Prover, verify, and submitblock."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ["RAYON_NUM_THREADS"] = str(rayon_threads)
    cand_dir = Path(cand_dir)
    receipt_out = Path(receipt_out)
    receipt_out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    ctx, gateway, node, payout, network, pin = load_local_node()

    issued = json.loads((cand_dir / "issued.json").read_bytes())
    raw = (cand_dir / "winner.plain").read_bytes()
    template = validate_live_template(issued, gateway, node, payout, network, pin, expected_model=expected_model)

    pm = ctx.import_pm()
    header = pm.IncompleteBlockHeader.from_bytes(template.header)
    proof = pm.PlainProofV4.from_bytes(raw)
    m, n, k = int(proof.a.num_rows), int(proof.b.num_rows), int(proof.common.k)
    allowed_nk = PROFILE_SHAPES_NK[profile]
    allowed_moe_nke = PROFILE_MOE_SHAPES_NKE[profile]
    if proof.moe is None:
        shape_ok = (n, k) in allowed_nk
    else:
        shape_ok = (n, k, int(proof.moe.experts)) in allowed_moe_nke
    if (
        m not in ALLOWED_M
        or not shape_ok
        or int(proof.common.device) != int(pm.Device.B200)
        or (proof.a.tile_size, proof.b.tile_size) != (4, 64)
    ):
        moe_e = None if proof.moe is None else int(proof.moe.experts)
        raise ValueError(f"Unsupported candidate geometry {(m, n, k, moe_e)} for profile {profile}")

    chain = list(proof.ancestor_chain)
    linked = [gateway.b64(bytes(x.to_bytes())) for x in (*chain, proof.ancestor_header)]
    if linked != template.job["ancestor_headers"][: len(linked)]:
        raise ValueError("Proof ancestor is outside current template window")

    verified, reason = pm.verify_plain_proof_for_cert_version(4, header, proof)
    req_gib = required_prover_gib(k)
    report = {
        "profile": profile,
        "model": issued.get("model"),
        "network": network,
        "height": template.height,
        "shape_mnk": [m, n, k],
        "is_moe": proof.moe is not None,
        "moe_experts": None if proof.moe is None else int(proof.moe.experts),
        "proof_sha256": sha256_hex(raw),
        "actual_difficulty_verified": bool(verified),
        "verify_reason": str(reason),
        "required_prover_gib": req_gib,
        "mem_avail_before_gib": round(mem_available_gib(), 2),
        "node_submitted": False,
        "node_accepted": False,
        "active_chain_at_check": False,
    }
    if not verified:
        gateway.private_json(receipt_out, {**report, "state": "invalid"})
        return report

    if mem_available_gib() < req_gib and (on_need_memory is not None or wait_mem_s > 0):
        report["memory_release_requested"] = on_need_memory is not None
        gateway.private_json(receipt_out, {**report, "state": "freeing_memory"})
        if on_need_memory is not None:
            on_need_memory()
        deadline = time.monotonic() + max(0.0, float(wait_mem_s))
        while mem_available_gib() < req_gib and time.monotonic() < deadline:
            time.sleep(0.5)
    avail_after = mem_available_gib()
    report["mem_avail_proving_gib"] = round(avail_after, 2)
    if avail_after < req_gib:
        report["state"] = "insufficient_prover_memory"
        gateway.private_json(receipt_out, report)
        return report

    if ctx.build_dir is not None:
        deps = ctx.build_dir / "python-deps"
        if deps.is_dir() and str(deps) not in sys.path:
            sys.path.insert(0, str(deps))
    vbytes = gateway.verifier_entry(ctx.v4_cache_path(), int(proof.common.device))
    verifier = pm.Fp8Verifier.from_bytes(vbytes)

    t_prove = time.monotonic()
    gateway.private_json(receipt_out, {**report, "state": "proving"})
    prover = pm.Fp8Prover.setup(proof.common.device)
    pub, zk = map(bytes, prover.prove(header, proof))
    verifier.verify_block(header, chain, pub, zk)
    report["prove_and_verify_s"] = round(time.monotonic() - t_prove, 2)
    report["pub_bytes"] = len(pub)
    report["zk_bytes"] = len(zk)

    template = validate_live_template(issued, gateway, node, payout, network, pin, expected_model=expected_model)
    block_hash, block = gateway.assemble(template, pub, zk, [bytes(a.to_bytes()) for a in chain])
    report.update(certificate_verified=True, block_hash=block_hash, wire_bytes=len(block), state="submitting")
    gateway.private_json(receipt_out, report)

    reply = node.call("submitblock", [block.hex()])
    report.update(node_submitted=True, node_accepted=(reply is None), submit_reply=reply, state="node_answered")
    if reply is None:
        report["active_chain_at_check"] = node.call("getblockhash", [template.height]) == block_hash
    gateway.private_json(receipt_out, report)
    return report


class OfflineChainFeeder:
    """Offline hash-linked V4 chain generator for rotation/stress benchmarking.

    Produces valid V4 templates with compact nBits=0x01010000 (decoded target=1),
    which matches header nBits exactly while guaranteeing zero false block wins.
    """

    NEVER_WIN_NBITS = 0x01010000  # exponent=1, mantissa=0x010000 -> target=1

    def __init__(self, rotate_s: float = 180.0, *, network: str = "testnet2", pin: str = DEFAULT_PIN, model_rev: str = ""):
        if not math.isfinite(rotate_s) or rotate_s <= 0:
            raise ValueError("rotate_s must be finite and positive")
        self.rotate_s = float(rotate_s)
        self.network = network
        self.pin = pin
        self.model_rev = model_rev or DEFAULT_MODEL_LABELS["qwen4"]
        # Match pearl_forward._IssueReader's testnet2 activation gate (height > TESTNET2_FP8_HEIGHT).
        self._height = TESTNET2_FP8_HEIGHT if network == "testnet2" else 1
        self._ancestors: list[bytes] = [self._make_complete_header(bytes(32), self._height)]
        self._last_rotate = 0.0
        self._current: dict | None = None

    @classmethod
    def _make_complete_header(cls, prev_hash: bytes, height: int) -> bytes:
        mrkl = hashlib.sha256(f"offline-bench-merkle-{height}".encode("ascii")).digest()
        inc = struct.pack("<i", 1) + prev_hash + mrkl + struct.pack("<II", 1700000000 + height, cls.NEVER_WIN_NBITS)
        return inc + hashlib.sha256(f"offline-bench-commit-{height}".encode("ascii")).digest()

    def current_record(self, *, now: float | None = None) -> dict:
        ts = time.monotonic() if now is None else float(now)
        if self._current is None or (ts - self._last_rotate) >= self.rotate_s:
            if self._current is not None:
                self._height += 1
                parent_hash = _dsha(self._ancestors[0])
                self._ancestors.insert(0, self._make_complete_header(parent_hash, self._height))
                self._ancestors = self._ancestors[:4]
            tip_hash = _dsha(self._ancestors[0])
            mrkl = hashlib.sha256(f"offline-bench-prop-{self._height}".encode("ascii")).digest()
            header = struct.pack("<i", 1) + tip_hash + mrkl + struct.pack("<II", 1700000100 + self._height, self.NEVER_WIN_NBITS)
            job = {
                "incomplete_header_bytes": _b64(header),
                "target": 1,
                "cert_version": 4,
                "ancestor_headers": [_b64(a) for a in self._ancestors],
            }
            self._current = {
                "network": self.network,
                "pin": self.pin,
                "model": self.model_rev,
                "height": self._height + 1,
                "job": job,
                "longpoll": f"offline-{self._height}",
                "issued_unix": time.time(),
                "offline_benchmark": True,
            }
            self._last_rotate = ts
        return self._current


def offline_rotate_seconds_from_env() -> float:
    raw = os.environ.get("MINER_OFFLINE_JOB_ROTATE_S", "").strip()
    if not raw:
        return 0.0
    val = float(raw)
    if not math.isfinite(val) or val < 0:
        raise ValueError("MINER_OFFLINE_JOB_ROTATE_S must be finite and nonnegative")
    return val


class LiveFeedThread:
    """Streams live templates to feed_dir/issued.json and spawns an isolated prover on hits."""

    OUTAGE_LOG_INTERVAL_S = 300.0
    HEARTBEAT_WRITE_INTERVAL_S = 1.0
    CANDIDATE_SCAN_INTERVAL_S = 1.0

    def __init__(
        self,
        feed_dir: Path,
        cand_root: Path,
        profile: str = "both",
        model_rev: str | None = None,
        on_hit=None,
        on_need_memory=None,
        auto_submit: bool = True,
        receipt_dir: Path | None = None,
        poll_s: float = 0.1,
        python_bin: str = sys.executable,
        offline_rotate_s: float | None = None,
    ):
        self.feed_dir = Path(feed_dir)
        self.cand_root = Path(cand_root)
        self.profile = profile
        self.on_hit = on_hit
        self.on_need_memory = on_need_memory
        self.auto_submit = bool(auto_submit)
        self.receipt_dir = Path(receipt_dir) if receipt_dir else self.feed_dir.parent
        self.poll_s = float(poll_s)
        if not math.isfinite(self.poll_s) or self.poll_s <= 0:
            raise ValueError("poll_s must be finite and positive")
        self.python_bin = python_bin
        self.stop_evt = threading.Event()
        self.offline_rotate_s = (
            offline_rotate_seconds_from_env() if offline_rotate_s is None else float(offline_rotate_s)
        )
        if not math.isfinite(self.offline_rotate_s) or self.offline_rotate_s < 0:
            raise ValueError("offline_rotate_s must be finite and nonnegative")
        self.model_rev = (
            model_rev
            or os.environ.get("PEARL_MODEL_REV", "").strip()
            or DEFAULT_MODEL_LABELS[profile]
        )
        if self.offline_rotate_s > 0:
            self.network = os.environ.get("PEARL_NETWORK", "testnet2").strip() or "testnet2"
            self.pin = os.environ.get("PEARL_PIN", DEFAULT_PIN).strip() or DEFAULT_PIN
            self.offline_feeder = OfflineChainFeeder(
                self.offline_rotate_s, network=self.network, pin=self.pin, model_rev=self.model_rev
            )
            self.ctx = self.node = None
            self.payout = ""
            self.gateway = SimpleNamespace(private_json=private_json)
            self.auto_submit = False
        else:
            self.offline_feeder = None
            self.ctx, self.gateway, self.node, self.payout, self.network, self.pin = load_local_node()
        self.feed_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cand_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.receipt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.issued_path = self.feed_dir / "issued.json"
        self.hb_path = self.issued_path.with_suffix(".heartbeat.json")
        self.old_template = None
        self.last_height = None
        self.last_target = None
        self.stale_submissions = 0
        self._outage_active = False
        self._outage_started = 0.0
        self._outage_last_log = 0.0
        self._outage_errors = 0
        self._outage_suppressed = 0
        self._last_hb_ts = 0.0
        self._last_hb_state = None
        self._last_cand_scan = 0.0
        self._seen = set()
        self._lock = threading.Lock()
        self._thread = None

    def _spawn_submit(self, cdir: Path, *, allow_need_memory: bool = True):
        self.receipt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        rec_path = self.receipt_dir / f"block_submission_{cdir.name[:16]}.json"
        try:
            meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
            shape = meta.get("shape_mnk") or meta.get("mnk") or [0, 0, 17408]
            k = int(shape[2])
        except Exception:
            k = 17408
        req_gib = required_prover_gib(k)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("RAYON_NUM_THREADS", "12")
        cmd = [
            self.python_bin, "-B", str(Path(__file__).resolve()),
            "submit", str(cdir), str(rec_path),
            "--profile", self.profile,
            "--wait-mem-s", "45",
        ]
        if self.model_rev:
            cmd += ["--expected-model", self.model_rev]
        log_path = rec_path.with_suffix(".log")
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as lf:
            subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        if allow_need_memory and not self.stop_evt.is_set() and mem_available_gib() < req_gib and self.on_need_memory is not None:
            self.on_need_memory()

    def _log_outage(self, exc: Exception) -> None:
        now = time.monotonic()
        self._outage_errors += 1
        if not self._outage_active:
            self._outage_active = True
            self._outage_started = now
            self._outage_last_log = now
            self._outage_suppressed = 0
            print(
                f"[live_solo_bridge] Node poll outage ({type(exc).__name__}); suppressing duplicates for 300s",
                file=sys.stderr,
                flush=True,
            )
        elif now - self._outage_last_log >= self.OUTAGE_LOG_INTERVAL_S:
            print(
                f"[live_solo_bridge] Node poll still failing ({type(exc).__name__}): "
                f"errors={self._outage_errors} suppressed={self._outage_suppressed} "
                f"duration_s={round(now - self._outage_started, 1)}",
                file=sys.stderr,
                flush=True,
            )
            self._outage_suppressed = 0
            self._outage_last_log = now
        else:
            self._outage_suppressed += 1

    def _log_recovery(self) -> None:
        if not self._outage_active:
            return
        dur = round(time.monotonic() - self._outage_started, 1)
        print(
            f"[live_solo_bridge] Node poll recovered after {dur}s ({self._outage_errors} errors)",
            file=sys.stderr,
            flush=True,
        )
        self._outage_active = False
        self._outage_started = 0.0
        self._outage_last_log = 0.0
        self._outage_errors = 0
        self._outage_suppressed = 0

    def _write_heartbeat_throttled(self, payload: dict, state_key: tuple, *, force: bool = False) -> None:
        now = time.monotonic()
        last_ts = getattr(self, "_last_hb_ts", 0.0)
        last_state = getattr(self, "_last_hb_state", None)
        if force or state_key != last_state or (now - last_ts) >= self.HEARTBEAT_WRITE_INTERVAL_S:
            self.gateway.private_json(self.hb_path, payload)
            self._last_hb_ts = now
            self._last_hb_state = state_key

    def _poll_once(self, *, shutting_down: bool = False):
        if getattr(self, "offline_feeder", None) is not None:
            rec = self.offline_feeder.current_record()
            header = base64.b64decode(rec["job"]["incomplete_header_bytes"], validate=True)
            changed = self.old_template != rec["job"]
            if changed:
                self.gateway.private_json(self.issued_path, rec)
                self.old_template = rec["job"]
            hdr_sha = sha256_hex(header)
            self._write_heartbeat_throttled(
                {"ok": True, "height": rec["height"], "header_sha256": hdr_sha, "checked": time.time()},
                (True, rec["height"], hdr_sha),
                force=changed,
            )
            self.last_height = rec["height"]
            self.last_target = int(rec["job"]["target"])
            return

        try:
            fresh = self.gateway.live_template(self.node, self.payout, self.old_template)
            changed = self.old_template is None or fresh.job != self.old_template.job
            if changed:
                self.gateway.private_json(
                    self.issued_path,
                    make_job_record(fresh, self.network, self.pin, self.model_rev),
                )
            hdr_sha = sha256_hex(fresh.header)
            self._write_heartbeat_throttled(
                {"ok": True, "height": fresh.height, "header_sha256": hdr_sha, "checked": time.time()},
                (True, fresh.height, hdr_sha),
                force=changed,
            )
            self.old_template = fresh
            self.last_height = fresh.height
            self.last_target = int(fresh.job["target"])
            if getattr(self, "_outage_active", False):
                self._log_recovery()
        except Exception as exc:
            err_name = type(exc).__name__
            self._write_heartbeat_throttled(
                {"ok": False, "error_type": err_name, "checked": time.time()},
                (False, err_name),
            )
            if hasattr(self, "_outage_errors"):
                self._log_outage(exc)

        now = time.monotonic()
        last_scan = getattr(self, "_last_cand_scan", 0.0)
        if not shutting_down and (now - last_scan) < self.CANDIDATE_SCAN_INTERVAL_S:
            return
        self._last_cand_scan = now

        try:
            for plain in self.cand_root.rglob("winner.plain"):
                cdir = plain.parent
                if cdir.name.startswith(".candidate-"):
                    continue
                if not ((cdir / "issued.json").is_file() and (cdir / "metadata.json").is_file()):
                    continue
                key = str(cdir)
                with self._lock:
                    if key in self._seen:
                        continue
                    self._seen.add(key)
                    if self.on_hit is not None:
                        self.on_hit(cdir)
                    if self.auto_submit:
                        self._spawn_submit(cdir, allow_need_memory=(not shutting_down))
        except Exception as exc:
            print(
                f"[live_solo_bridge] Candidate scan warning: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    def start(self):
        self._poll_once()
        if not self.issued_path.is_file():
            raise RuntimeError("Failed to issue initial live block template from local node")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self.stop_evt.is_set():
            self.stop_evt.wait(self.poll_s)
            if not self.stop_evt.is_set():
                self._poll_once()

    def stop(self):
        self.stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._poll_once(shutting_down=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd")

    ps = sub.add_parser("submit", help="Verify, ZK-wrap, and submit a candidate block directory")
    ps.add_argument("cand_dir")
    ps.add_argument("receipt_out")
    ps.add_argument("--profile", choices=tuple(PROFILE_SHAPES_NK), default="both")
    ps.add_argument("--expected-model", default=None)
    ps.add_argument("--wait-mem-s", type=float, default=0.0)
    ps.add_argument("--threads", type=int, default=12)

    pf = sub.add_parser("feed", help="Run continuous live template feeder & auto-submitter")
    pf.add_argument("--feed-dir", default=os.environ.get("PEARL_FEED_DIR", "./state/live_feed"))
    pf.add_argument("--candidate-dir", default=os.environ.get("PEARL_CANDIDATE_DIR", "./state/candidates"))
    pf.add_argument("--receipt-dir", default=os.environ.get("PEARL_STATE_DIR", "./state"))
    pf.add_argument("--profile", choices=tuple(PROFILE_SHAPES_NK), default="both")
    pf.add_argument("--model-rev", default=None)
    pf.add_argument("--poll-s", type=float, default=0.1)
    pf.add_argument("--offline-rotate-s", type=float, default=None, help="Offline rotating benchmark interval (seconds, target=1)")
    pf.add_argument("--no-auto-submit", action="store_true")

    sub.add_parser("status", help="Query local node live template & difficulty")

    ns = p.parse_args()
    if ns.cmd == "submit":
        rep = submit_verified_candidate(
            Path(ns.cand_dir),
            Path(ns.receipt_out),
            profile=ns.profile,
            expected_model=ns.expected_model,
            rayon_threads=ns.threads,
            wait_mem_s=ns.wait_mem_s,
        )
        print(json.dumps(rep, indent=2), flush=True)
        return 0 if rep.get("node_accepted") else (2 if rep.get("node_submitted") else 1)

    if ns.cmd == "feed":
        done = threading.Event()

        def _stop(_sig, _frame):
            done.set()

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)
        feeder = LiveFeedThread(
            Path(ns.feed_dir),
            Path(ns.candidate_dir),
            profile=ns.profile,
            model_rev=ns.model_rev,
            auto_submit=(not ns.no_auto_submit),
            receipt_dir=Path(ns.receipt_dir),
            poll_s=ns.poll_s,
            offline_rotate_s=ns.offline_rotate_s,
        )
        feeder.start()
        print(
            json.dumps({
                "feed_started": True,
                "network": feeder.network,
                "profile": ns.profile,
                "height": feeder.last_height,
                "issued": str(feeder.issued_path),
                "candidate_dir": str(feeder.cand_root),
                "auto_submit": feeder.auto_submit,
            }),
            flush=True,
        )
        try:
            while not done.is_set():
                done.wait(1.0)
        finally:
            feeder.stop()
        return 0

    _, gw, node, payout, network, _ = load_local_node()
    t = gw.live_template(node, payout)
    exp = (1 << 256) / int(t.job["target"])
    print(
        json.dumps({
            "live_node_ok": True,
            "network": network,
            "height": t.height,
            "cert_version": t.job["cert_version"],
            "expected_th_seconds_per_block": round(exp / 1e12, 1),
            "mem_avail_gib": round(mem_available_gib(), 2),
        })
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
