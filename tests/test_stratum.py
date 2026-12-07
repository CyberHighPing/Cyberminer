"""Offline unit tests for Pearl V4 Stratum pool mining and share_target screening."""

import base64
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fp8miner
from lottery import jackpot_key, ticket_digest
from native_scan import Plan, derive, synthetic_headers
import sparse_tickets as sparse
import stratum_miner as sm


def _make_notify(job_id="job_1", height=100, nonce=1, net_bits=0x18010000,
                 share_bits="1b00ffff", target=None, cert_version=4):
    header, ancestors = synthetic_headers(net_bits, nonce=nonce)
    if target is None:
        target = f"{sm.decode_compact_target(share_bits):064x}"
    return {
        "job_id": job_id,
        "height": height,
        "header": header.hex(),
        "target": target,
        "share_bits": share_bits,
        "difficulty": 1,
        "network_bits": f"{net_bits:08x}",
        "required_cert_version": cert_version,
        "ancestor_headers": [a.hex() for a in ancestors],
    }


def _write_sparse_hits(path: Path, plan: Plan, roots, tiles_and_folds):
    meta = plan.meta(roots)
    head = bytearray(sparse.make_params(meta))
    m, n, _k, h, w = plan.dims
    total = (m // h) * (n // w)
    sparse.COUNTS.pack_into(head, 48, total, len(tiles_and_folds))
    key = jackpot_key(roots[2])
    body = bytearray()
    for tile, fold in tiles_and_folds:
        body += sparse.RECORD.pack(tile, fold, ticket_digest(key, fold))
    path.write_bytes(bytes(head) + bytes(body))


class StratumParsingTests(unittest.TestCase):
    def test_parse_pool_and_proxy_urls(self):
        self.assertEqual(sm.parse_pool_url("stratum+tcp://pool.example:3390"), ("pool.example", 3390, False))
        self.assertEqual(sm.parse_pool_url("stratum+ssl://pool.example:4443"), ("pool.example", 4443, True))
        self.assertEqual(sm.parse_pool_url("stratum+tls://pool.example:4443"), ("pool.example", 4443, True))
        self.assertEqual(sm.parse_pool_url("pool.example:3390"), ("pool.example", 3390, False))
        for bad in ("", "http://pool.example:3390", "stratum+tcp://pool.example",
                    "stratum+tcp://pool.example:3390/extra", "stratum+tcp://pool.example:3390?x=1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sm.parse_pool_url(bad)

        self.assertEqual(sm.parse_proxy_url("http://127.0.0.1:8080"), ("http", "127.0.0.1", 8080, None, None))
        self.assertEqual(sm.parse_proxy_url("socks5h://u:p%3A1@127.0.0.1:1080"),
                         ("socks5h", "127.0.0.1", 1080, "u", "p:1"))
        for bad in ("", "ftp://127.0.0.1:21", "http://127.0.0.1", "socks5://127.0.0.1:1080/path"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sm.parse_proxy_url(bad)

    def test_decode_compact_target_and_pool_job(self):
        self.assertEqual(sm.decode_compact_target("1b00ffff"), 0x00FFFF << (8 * (0x1B - 3)))
        self.assertEqual(sm.decode_compact_target(0x1E010000), 0x010000 << (8 * (0x1E - 3)))
        for bad in ("", "0", "1b800001", "1b000000", "2500ffff", "zzzz"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sm.decode_compact_target(bad)

        notify = _make_notify()
        job = sm.PoolJob.from_notify(notify)
        self.assertEqual((job.job_id, job.height, job.share_bits), ("job_1", 100, "1b00ffff"))
        self.assertEqual(job.share_target, 0x00FFFF << (8 * 24))

        # share_bits-only fallback (no target field)
        no_target = dict(notify)
        del no_target["target"]
        self.assertEqual(sm.PoolJob.from_notify(no_target).share_target, job.share_target)

        # Fractional VarDiff target takes precedence over rounded share_bits
        frac_target = (job.share_target * 2) // 3
        frac_notify = dict(notify, target=f"{frac_target:064x}", difficulty=1.5)
        self.assertEqual(sm.PoolJob.from_notify(frac_notify).share_target, frac_target)

        for field, value in (("required_cert_version", 3), ("job_id", ""), ("height", -1),
                             ("header", "00" * 75), ("ancestor_headers", [])):
            bad = dict(notify, **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                sm.PoolJob.from_notify(bad)

        # Disconnected ancestor header rejected
        bad_anc = dict(notify, ancestor_headers=["00" * 108])
        with self.assertRaises(ValueError):
            sm.PoolJob.from_notify(bad_anc)

    def test_plan_share_target_preserves_header_and_verifies_sparse_file(self):
        header, ancestors = synthetic_headers(0x17010000, nonce=3)
        seed = bytes(range(32))
        dims = (16, 96, 1024, 16, 96)
        solo = Plan(dims, seed, header, tuple(ancestors))
        easy_target = (1 << 255) - 1
        pooled = Plan(dims, seed, header, tuple(ancestors), share_target=easy_target)
        self.assertEqual(pooled.header, solo.header)
        self.assertEqual(pooled.keys, solo.keys)
        self.assertNotIn("share_bound_hex", solo.meta(derive(solo, b"\x01" * 32, b"\x02" * 32)))
        self.assertGreater(pooled.bound, solo.bound)

        roots = derive(pooled, b"\x01" * 32, b"\x02" * 32)
        with tempfile.TemporaryDirectory() as tmp:
            phits = Path(tmp) / "hits.phits"
            _write_sparse_hits(phits, pooled, roots, [(0, b"\x11" * 64)])
            records = list(sparse.verified_records(pooled.meta(roots), phits))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0][0], 0)
            with self.assertRaises(ValueError):
                list(sparse.verified_records(solo.meta(roots), phits))

        with self.assertRaises(ValueError):
            Plan(dims, seed, header, tuple(ancestors), share_target=0)

    def test_encode_plain_proof_and_reply_classification(self):
        periodic = (b"\x04" * 4096) * 16
        gz_b64 = sm.encode_plain_proof(periodic, use_gzip=True)
        raw_b64 = sm.encode_plain_proof(periodic, use_gzip=False)
        self.assertLess(len(gz_b64), len(raw_b64) // 20)
        self.assertEqual(gzip.decompress(base64.b64decode(gz_b64)), periodic)
        self.assertEqual(base64.b64decode(raw_b64), periodic)
        with self.assertRaises(ValueError):
            sm.encode_plain_proof(b"")

        self.assertEqual(sm.classify_submit_reply({"id": 2, "result": True, "error": None})[0], "accepted")
        self.assertEqual(sm.classify_submit_reply({"id": 2, "result": False, "error": {"code": 21, "message": "stale job"}})[0], "stale")
        self.assertEqual(sm.classify_submit_reply({"id": 2, "result": False, "error": {"code": 22, "message": "duplicate share"}})[0], "duplicate")
        self.assertEqual(sm.classify_submit_reply({"id": 2, "result": False, "error": {"code": 23, "message": "low difficulty share"}})[0], "low_difficulty")
        self.assertEqual(
            sm.classify_submit_reply({"id": 2, "result": False, "error": {"code": 26, "message": "invalid proof", "detail": "The jackpot is not admissible"}})[0],
            "inadmissible",
        )
        self.assertEqual(
            sm.classify_submit_reply({"id": 2, "result": False, "error": {"code": 26, "message": "invalid proof", "detail": "bad merkle root"}})[0],
            "rejected",
        )


class StratumNetworkAndLoopTests(unittest.TestCase):
    def _start_server(self, handler):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = srv.getsockname()[1]
        stop = threading.Event()

        def loop():
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=handler, args=(conn,), daemon=True).start()

        th = threading.Thread(target=loop, daemon=True)
        th.start()
        self.addCleanup(lambda: (stop.set(), srv.close(), th.join(timeout=2)))
        return port

    def test_client_authorize_notify_before_ack_and_submit(self):
        received = []
        notify = _make_notify(job_id="j_init", height=75100)

        def handle(conn):
            with conn:
                rf = conn.makefile("rb")
                auth = json.loads(rf.readline().decode("utf-8"))
                received.append(auth)
                conn.sendall((json.dumps({"method": "mining.notify", "params": notify}) + "\n").encode("ascii"))
                conn.sendall((json.dumps({"id": auth["id"], "result": True, "error": None}) + "\n").encode("ascii"))
                for _ in range(2):
                    line = rf.readline()
                    if not line:
                        break
                    req = json.loads(line.decode("utf-8"))
                    received.append(req)
                    conn.sendall((json.dumps({"id": req["id"], "result": True, "error": None}) + "\n").encode("ascii"))

        port = self._start_server(handle)
        client = sm.StratumClient(f"stratum+tcp://127.0.0.1:{port}", "tprl1pexamplewallet",
                                  worker="rig7", password="d=1", agent="", timeout=5.0)
        try:
            client.connect()
            self.assertEqual(client.latest_job().job_id, "j_init")
            payload = b"\x0e" * 2048 + b"\x04" * 4096
            self.assertTrue(client.submit("j_init", payload, use_gzip=True)["result"])
            self.assertTrue(client.submit("j_init", payload, use_gzip=False)["result"])
        finally:
            client.close()

        self.assertEqual(received[0]["method"], "mining.authorize")
        self.assertEqual(received[0]["params"], {"wallet": "tprl1pexamplewallet", "worker": "rig7", "pass": "d=1", "agent": ""})
        self.assertEqual(gzip.decompress(base64.b64decode(received[1]["params"]["plain_proof"])), payload)
        self.assertEqual(base64.b64decode(received[2]["params"]["plain_proof"]), payload)

    def test_client_call_timeout_raises_timeout_error(self):
        notify = _make_notify()
        hold = threading.Event()
        self.addCleanup(hold.set)

        def handle(conn):
            with conn:
                rf = conn.makefile("rb")
                auth = json.loads(rf.readline().decode("utf-8"))
                conn.sendall((json.dumps({"method": "mining.notify", "params": notify}) + "\n").encode("ascii"))
                conn.sendall((json.dumps({"id": auth["id"], "result": True, "error": None}) + "\n").encode("ascii"))
                rf.readline()
                hold.wait(2.0)

        port = self._start_server(handle)
        client = sm.StratumClient(f"stratum+tcp://127.0.0.1:{port}", "tprl1pexamplewallet", timeout=0.25)
        try:
            client.connect()
            with self.assertRaises(TimeoutError):
                client.submit("job_1", b"\x01\x02\x03")
        finally:
            client.close()

    def test_http_connect_and_socks5h_proxy_tunnels(self):
        seen_http = []
        seen_socks = []

        def http_proxy(conn):
            with conn:
                head = conn.recv(4096)
                seen_http.append(head.decode("ascii", errors="replace"))
                conn.sendall(b"HTTP/1.1 200 Connection established\r\n\r\nPING\n")

        def socks_proxy(conn):
            with conn:
                greet = conn.recv(16)
                seen_socks.append(greet)
                conn.sendall(b"\x05\x00")
                req = conn.recv(256)
                seen_socks.append(req)
                conn.sendall(b"\x05\x00\x00\x01\x7f\x00\x00\x01\x0d\x3eOK")

        hp = self._start_server(http_proxy)
        sock, leftover = sm.open_tunnel("pool.example", 3390, use_tls=False,
                                        proxy_url=f"http://127.0.0.1:{hp}", timeout=5.0)
        sock.close()
        self.assertIn("CONNECT pool.example:3390 HTTP/1.1", seen_http[0])
        self.assertEqual(leftover, b"PING\n")

        sp = self._start_server(socks_proxy)
        sock, leftover = sm.open_tunnel("pool.example", 3390, use_tls=False,
                                        proxy_url=f"socks5h://127.0.0.1:{sp}", timeout=5.0)
        try:
            self.assertEqual(leftover, b"")
            self.assertEqual(sock.recv(2), b"OK")
        finally:
            sock.close()
        # ATYP=0x03 remote DNS hostname for socks5h
        self.assertEqual(seen_socks[1][:5], b"\x05\x01\x00\x03\x0c")
        self.assertIn(b"pool.example", seen_socks[1])

    def test_scan_and_submit_multi_share_same_height_and_tip_change(self):
        notify1 = _make_notify(job_id="j_a", height=500, nonce=1)
        notify1_refresh = _make_notify(job_id="j_b", height=500, nonce=1)
        notify2_new_tip = _make_notify(job_id="j_c", height=501, nonce=2)
        job1 = sm.PoolJob.from_notify(notify1)
        job1_ref = sm.PoolJob.from_notify(notify1_refresh)
        job2 = sm.PoolJob.from_notify(notify2_new_tip)

        args = fp8miner.arguments(["pool", "--url", "stratum+tcp://pool.example:3390",
                                   "--wallet", "tprl1pexamplewallet", "--preset", "testnet2-eco"])

        class FakeClient:
            def __init__(self, current, replies):
                self.current = current
                self.replies = list(replies)
                self.submitted = []

            def latest_job(self):
                return self.current

            def submit(self, job_id, raw, *, use_gzip=True):
                self.submitted.append((job_id, hashlib.sha256(raw).hexdigest(), use_gzip))
                return self.replies.pop(0)

        def fake_scan(plan, _args, stage, _worker):
            roots = derive(plan, b"\x03" * 32, b"\x04" * 32)
            _write_sparse_hits(stage / "hits.phits", plan, roots, [(0, b"\x01" * 64), (1, b"\x02" * 64), (2, b"\x03" * 64)])
            return roots, 3, {"scan_wall_s": 1.0, "scan_equivalent_th_s": 100.0}

        def fake_open(_prog, _stage, tile, _out, _limit, env=None):
            raw = bytes([tile + 1]) * 64
            return raw, hashlib.sha256(raw).hexdigest()

        # Same-height job_id refresh does NOT discard in-flight work; inadmissible skipped; 2 accepted
        easy_job = sm.PoolJob(job1.job_id, job1.height, job1.header, job1.ancestors, (1 << 255) - 1)
        easy_ref = sm.PoolJob(job1_ref.job_id, job1_ref.height, job1_ref.header, job1_ref.ancestors, (1 << 255) - 1)
        fc = FakeClient(easy_ref, [
            {"id": 1, "result": True, "error": None},
            {"id": 2, "result": False, "error": {"code": 26, "message": "invalid proof", "detail": "The jackpot is not admissible"}},
            {"id": 3, "result": True, "error": None},
        ])
        seen = set()
        res = sm.scan_and_submit_once(args, fc, easy_job, 1, None, seen_shares=seen,
                                      scan_fn=fake_scan, open_fn=fake_open)
        self.assertEqual((res["shares_accepted"], res["shares_inadmissible"], res["shares_rejected"]), (2, 1, 0))
        self.assertEqual(len(fc.submitted), 3)
        self.assertTrue(all(gz for _, _, gz in fc.submitted))

        # New height discards before opening or submitting
        fc_stale = FakeClient(job2, [])
        res_stale = sm.scan_and_submit_once(args, fc_stale, easy_job, 2, None, seen_shares=set(),
                                            scan_fn=fake_scan, open_fn=fake_open)
        self.assertEqual(res_stale["status"], "stale_before_submit")
        self.assertEqual(fc_stale.submitted, [])

        # Re-seeing the same (job_id, proof_sha256) is suppressed locally without sending duplicate submit
        fc_dup = FakeClient(easy_job, [])
        res_dup = sm.scan_and_submit_once(args, fc_dup, easy_job, 3, None, seen_shares=seen,
                                          scan_fn=fake_scan, open_fn=fake_open)
        self.assertEqual(res_dup["shares_rejected"], 3)
        self.assertEqual(fc_dup.submitted, [])

        # Pool code 21 (stale) halts remaining tiles immediately
        fc_c21 = FakeClient(easy_job, [{"id": 1, "result": False, "error": {"code": 21, "message": "stale job"}}])
        res_c21 = sm.scan_and_submit_once(args, fc_c21, easy_job, 4, None, seen_shares=set(),
                                          scan_fn=fake_scan, open_fn=fake_open)
        self.assertEqual(res_c21["shares_stale"], 1)
        self.assertEqual(len(fc_c21.submitted), 1)

    def test_run_pool_reconnects_with_backoff_and_respects_max_shares(self):
        job = sm.PoolJob.from_notify(_make_notify())
        args = fp8miner.arguments(["pool", "--url", "stratum+tcp://pool.example:3390",
                                   "--wallet", "tprl1pexamplewallet", "--max-shares", "2"])
        connects = []
        sleeps = []

        class FlakyClient:
            def connect(self):
                connects.append(1)
                if len(connects) == 1:
                    raise ConnectionError("transient")

            def latest_job(self):
                return job

            def close(self):
                pass

        calls = []

        def fake_once(_a, _c, _j, attempt, _w, *, seen_shares, pm=None):
            calls.append(attempt)
            if len(calls) == 1:
                raise ConnectionError("dropped mid-submit")
            return {
                "status": "share_accepted", "attempt": attempt, "height": 100, "job_id": "job_1",
                "operand_mode": "eco-k6", "tickets": 10, "threshold_hits": 2,
                "shares_accepted": 2, "shares_rejected": 0, "shares_stale": 0,
                "shares_inadmissible": 0, "gzip": True, "scan_wall_s": 1.0, "scan_equivalent_th_s": 100.0,
            }

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = sm.run_pool(args, FlakyClient(), None, sleep_fn=sleeps.append, scan_submit_fn=fake_once)
        self.assertEqual(rc, 0)
        self.assertEqual(len(connects), 3)
        self.assertEqual(sleeps, [1.0, 1.0])
        line = json.loads(buf.getvalue().strip())
        self.assertEqual(line["total_accepted"], 2)
        self.assertNotIn("tprl1pexamplewallet", buf.getvalue())

    def test_fp8miner_pool_cli_defaults_and_stdlib_import(self):
        args = fp8miner.arguments(["pool", "--url", "stratum+tcp://pool.example:3390",
                                   "--wallet", "tprl1pexamplewallet"])
        self.assertTrue(args.automatic_preset)
        self.assertEqual(args.preset, "eco")
        self.assertEqual(args.proof_checkpoints, "1")
        self.assertFalse(args.no_gzip)
        self.assertEqual(args.worker, "w1")
        self.assertEqual(args.agent, "")

        # Automatic preset picks eco on 5060 Ti and testnet2 on 5060/5080
        with patch.object(fp8miner.subprocess, "check_output", return_value="throughput 1536\n"):
            fp8miner.resolve_device_preset(args)
        self.assertEqual(args.preset, "eco")

        args2 = fp8miner.arguments(["pool", "--url", "stratum+tcp://pool.example:3390",
                                    "--wallet", "tprl1pexamplewallet"])
        with patch.object(fp8miner.subprocess, "check_output", return_value="testnet2 1280\n"):
            fp8miner.resolve_device_preset(args2)
        self.assertEqual(args2.preset, "testnet2")

        # Pure stdlib import works with -S (no site-packages required)
        out = subprocess.check_output(
            [sys.executable, "-S", "-B", "-c", "import stratum_miner, fp8miner; print('OK')"],
            cwd=str(ROOT), text=True,
        )
        self.assertEqual(out.strip(), "OK")

    def test_live_stream_submits_mid_scan_and_cancels_on_tip_change(self):
        """Real PEARL-V4-SCAN/1 fake worker verifies mid-scan submit, tip abort, and worker reuse."""
        from cuda_worker import CudaWorker
        import native_scan as ns

        notify1 = _make_notify(job_id="j_live_1", height=900, nonce=1)
        notify1_ref = _make_notify(job_id="j_live_1b", height=900, nonce=1)
        notify2 = _make_notify(job_id="j_live_2", height=901, nonce=2)
        job1_raw = sm.PoolJob.from_notify(notify1)
        job1_ref = sm.PoolJob.from_notify(notify1_ref)
        job2_raw = sm.PoolJob.from_notify(notify2)
        easy = (1 << 255) - 1
        job1 = sm.PoolJob(job1_raw.job_id, job1_raw.height, job1_raw.header, job1_raw.ancestors, easy)
        job1b = sm.PoolJob(job1_ref.job_id, job1_ref.height, job1_ref.header, job1_ref.ancestors, easy)
        job2 = sm.PoolJob(job2_raw.job_id, job2_raw.height, job2_raw.header, job2_raw.ancestors, easy)

        worker_code = (
            "import json, os, pathlib, struct, sys, time\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "import native_scan as ns, sparse_tickets as sp\n"
            "from lottery import jackpot_key, ticket_digest\n"
            "sys.stdout.buffer.write(b'PEARL-V4-SCAN/1\\n'); sys.stdout.buffer.flush()\n"
            "def rword():\n"
            "    b = sys.stdin.buffer.read(4)\n"
            "    return struct.unpack('<I', b)[0] if len(b) == 4 else 0\n"
            "while True:\n"
            "    n = rword()\n"
            "    if n == 0: break\n"
            "    argv = [sys.stdin.buffer.read(rword()).decode('utf-8') for _ in range(n)]\n"
            "    opts = {}\n"
            "    stream = '--stream-hits' in argv\n"
            "    i = 0\n"
            "    while i < len(argv):\n"
            "        if argv[i] in ('--native-job','--roots-out','--out','--cancel-file','--m','--n','--k','--tile','--variant','--rows-per-pass','--cols-per-pass'):\n"
            "            opts[argv[i]] = argv[i+1]; i += 2\n"
            "        else:\n"
            "            i += 1\n"
            "    raw_ctl = pathlib.Path(opts['--native-job']).read_bytes()\n"
            "    fields = ns.CONTROL.unpack_from(raw_ctl)\n"
            "    dims = fields[1:6]; seed = fields[6]; bound = int.from_bytes(fields[9], 'little')\n"
            "    prefix = raw_ctl[ns.CONTROL.size:]\n"
            "    off = len(ns.TAG_DOMAIN) + len(bytes.fromhex(ns.PIN)) + ns.TAG_PARAMS.size\n"
            "    hdr = prefix[off:off+76]; depth = prefix[off+76]; ch = prefix[off+77:]\n"
            "    ancs = tuple(ch[j:j+108] for j in range(0, len(ch), 108))\n"
            "    plan = ns.Plan(dims, seed, hdr, ancs, share_target=max(1, bound // (dims[2]*dims[3]*dims[4])))\n"
            "    roots = ns.derive(plan, b'\\x05'*32, b'\\x06'*32)\n"
            "    pathlib.Path(opts['--roots-out']).write_bytes(ns.ROOTS.pack(ns.ROOTS_MAGIC, *roots))\n"
            "    key = jackpot_key(roots[2])\n"
            "    m, nn, k, h, w = dims\n"
            "    total = (m//h)*(nn//w)\n"
            "    cancel_p = pathlib.Path(opts['--cancel-file']) if '--cancel-file' in opts else None\n"
            "    fold0 = b'\\x12'*64; dig0 = ticket_digest(key, fold0)\n"
            "    if stream:\n"
            "        ev = {'event':'hit','tile':0,'fold':fold0.hex(),'digest':dig0.hex()}\n"
            "        sys.stdout.write(json.dumps(ev, separators=(',',':')) + '\\n'); sys.stdout.flush()\n"
            "    if os.environ.get('FAKE_WAIT_CANCEL') == '1' and cancel_p is not None:\n"
            "        deadline = time.monotonic() + 3.0\n"
            "        while time.monotonic() < deadline and not cancel_p.exists():\n"
            "            time.sleep(0.01)\n"
            "        if cancel_p.exists():\n"
            "            rep = {'mode':'native_job','m':m,'n':nn,'k':k,'tile_h':h,'tile_w':w,\n"
            "                   'sparse_filter':True,'threshold_hits':1,'tiles':total//4,\n"
            "                   'scan_wall_s':0.2,'gemm_ms':150.0,'kernel_tmac_s':100.0,\n"
            "                   'scan_equivalent_th_s':99.0,'aborted':True}\n"
            "            sys.stdout.write(json.dumps(rep) + '\\n'); sys.stdout.flush(); continue\n"
            "    head = bytearray(sp.make_params(plan.meta(roots)))\n"
            "    sp.COUNTS.pack_into(head, 48, total, 1)\n"
            "    pathlib.Path(opts['--out']).write_bytes(bytes(head) + sp.RECORD.pack(0, fold0, dig0))\n"
            "    strip = min(3584, m); strips = (m + strip - 1) // strip\n"
            "    edge = nn % 192\n"
            "    if edge == 64: edge = 256\n"
            "    fold_b = (strip//h)*(nn//w)*64; body_b = nn*k + strip*k\n"
            "    wins = (m//4096)*(nn//49152)\n"
            "    macs = m*nn*k\n"
            "    rep = {'mode':'native_job','variant':opts['--variant'],'m':m,'n':nn,'k':k,'tile_h':h,'tile_w':w,\n"
            "           'rows_per_pass':4096,'cols_per_pass':49152,'k_per_pass':k,'row_pitch_bytes':k,\n"
            "           'resident_operands':False,'streamed_b':False,'streamed_a':True,'resident_operand':'B',\n"
            "           'sparse_filter':True,'deferred_filter':True,'overlapped_fold':False,'coalesced_fold':False,\n"
            "           'gemm_includes_fold':True,'threshold_hits':1,'tiles':total,'passes':wins,'fused_stream_calls':wins,\n"
            "           'generate_commit_s':0.05,'noise_quantize_s':0.01,'regenerate_b_s':0.0,'ticket_wall_s':0.001,\n"
            "           'gemm_ms':1000.0,'fold_ms':0,'scan_wall_s':1.0,'kernel_tmac_s':macs/1e12,\n"
            "           'scan_equivalent_th_s':macs/1e12,'computed_output_cells':m*nn,'physical_a_strip_rows':strip,\n"
            "           'physical_a_strips':strips,'physical_matrix_kernel_launches':strips*(int(nn>edge)+int(edge>0)),\n"
            "           'B_reuse_grid_N':1,'A_streamed_value_leaves':True,'resident_A_segment':128,'resident_B_segment':256,\n"
            "           'requested_native_fold':'paired','actual_native_fold':'paired','fold_domain_rows':m+nn,\n"
            "           'raw_product_buffer_bytes':0,'cublaslt_calls':0,'cublaslt_attempts':0,'cublaslt_fallback_calls':0,\n"
            "           'cutlass_fallback_calls':0,'native_fallback_calls':0,'cublaslt_workspace_bytes':0,\n"
            "           'fold_buffer_bytes':fold_b,'arena_bytes':body_b+fold_b,'job_scratch_bytes':1024,\n"
            "           'filter_counter_bytes':1024,'explicit_gpu_bytes':body_b+fold_b+2048,'rect_fold_kernel':'fused',\n"
            "           'aborted':False}\n"
            "    sys.stdout.write(json.dumps(rep) + '\\n'); sys.stdout.flush()\n"
        )

        class LiveFakeClient:
            def __init__(self, initial):
                self._lock = threading.Lock()
                self._cur = initial
                self._cb = None
                self.submitted = []
                self.first_submitted = threading.Event()

            def set_tip_callback(self, cb):
                with self._lock:
                    self._cb = cb

            def push_job(self, new_job):
                with self._lock:
                    prev = self._cur
                    self._cur = new_job
                    cb = self._cb if not new_job.same_tip(prev) else None
                if cb is not None:
                    cb(new_job)

            def latest_job(self):
                with self._lock:
                    return self._cur

            def submit(self, job_id, raw, *, use_gzip=True):
                self.submitted.append((job_id, len(raw), use_gzip))
                self.first_submitted.set()
                return {"id": len(self.submitted), "result": True, "error": None}

        def fake_open(_prog, _stage, tile, out, _limit, env=None):
            out.write_bytes(b"\xaa" * 32)
            raw = bytes([tile + 7]) * 48
            return raw, hashlib.sha256(raw).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_worker.py"
            script.write_text(worker_code, encoding="utf-8")
            args = fp8miner.arguments(["pool", "--url", "stratum+tcp://pool.example:3390",
                                       "--wallet", "tprl1pexamplewallet", "--preset", "testnet2-eco"])
            import os
            env = {**os.environ, "FAKE_WAIT_CANCEL": "1"}
            with CudaWorker([sys.executable, "-B", str(script)], env=env) as worker:
                fc = LiveFakeClient(job1)
                def switcher():
                    # Wait until share #0 is ACTUALLY submitted mid-scan!
                    self.assertTrue(fc.first_submitted.wait(timeout=2.5))
                    # Same-height job_id refresh must NOT cancel scan
                    fc.push_job(job1b)
                    # Different height triggers cancel_file immediately
                    fc.push_job(job2)

                t = threading.Thread(target=switcher, daemon=True)
                t.start()
                res1 = sm.scan_and_submit_once(args, fc, job1, 1, worker,
                                               seen_shares=set(), open_fn=fake_open)
                t.join(timeout=3.0)
                self.assertTrue(res1["aborted"])
                self.assertEqual(res1["shares_accepted"], 1)
                self.assertEqual(res1["status"], "share_accepted")
                self.assertLess(res1["scanned_tiles"], res1["tickets"])
                self.assertFalse(worker.closed)
                pid1 = worker.pid

                # Second scan reuses exact same persistent worker and stops immediately via --max-shares 1
                args.max_shares = 1
                fc2 = LiveFakeClient(job2)
                res2 = sm.scan_and_submit_once(args, fc2, job2, 2, worker,
                                               seen_shares=set(), open_fn=fake_open)
                self.assertTrue(res2["aborted"])
                self.assertEqual(res2["shares_accepted"], 1)
                self.assertEqual(worker.pid, pid1)

    def test_stratum_client_tip_callback_set_target_and_tampered_stream_hit(self):
        notify1 = _make_notify(job_id="j1", height=200, nonce=1)
        notify1_same = _make_notify(job_id="j1_ref", height=200, nonce=1)
        notify2 = _make_notify(job_id="j2", height=201, nonce=2)
        new_target_hex = "00000fff" + "00" * 28
        events = []
        done = threading.Event()

        def handle(conn):
            with conn:
                rf = conn.makefile("rb")
                auth = json.loads(rf.readline().decode("utf-8"))
                conn.sendall((json.dumps({"method": "mining.notify", "params": notify1}) + "\n").encode("ascii"))
                conn.sendall((json.dumps({"id": auth["id"], "result": True, "error": None}) + "\n").encode("ascii"))
                done.wait(2.0)
                conn.sendall((json.dumps({"method": "mining.notify", "params": notify1_same}) + "\n").encode("ascii"))
                conn.sendall((json.dumps({"method": "mining.set_target", "params": [new_target_hex]}) + "\n").encode("ascii"))
                conn.sendall((json.dumps({"method": "mining.notify", "params": notify2}) + "\n").encode("ascii"))

        got_tip2 = threading.Event()
        port = self._start_server(handle)
        client = sm.StratumClient(f"stratum+tcp://127.0.0.1:{port}", "tprl1pexamplewallet", timeout=5.0)
        try:
            client.connect()
            def cb(j):
                events.append(None if j is None else j.job_id)
                if j is not None and j.job_id == "j2":
                    got_tip2.set()
            client.set_tip_callback(cb)
            done.set()
            self.assertTrue(got_tip2.wait(timeout=3.0))
            # Only tip change j2 fired callback; same-height j1_ref and set_target did not
            self.assertEqual(events[0], "j2")
        finally:
            client.close()
        self.assertIn(None, events)  # disconnect fires None callback

        # Verify tampered streamed hit digest is rejected by native_scan.scan_plan
        import native_scan as ns
        class BadWorker:
            def __init__(self): self.closed = False
            def request(self, _flags, *, on_event=None):
                stage = Path(_flags[_flags.index("--roots-out") + 1]).parent
                roots = ns.derive(plan, b"\x01"*32, b"\x02"*32)
                (stage / "roots.bin").write_bytes(ns.ROOTS.pack(ns.ROOTS_MAGIC, *roots))
                on_event({"event": "hit", "tile": 0, "fold": "00"*64, "digest": "ff"*32})
                return {}
            def close(self, graceful=False): self.closed = True

        hdr, ancs = synthetic_headers(0x18010000, nonce=9)
        plan = Plan((131072, 147456, 6144, 16, 96), b"\x09"*32, hdr, tuple(ancs), share_target=(1 << 255) - 1)
        args = fp8miner.arguments(["pool", "--url", "stratum+tcp://pool.example:3390",
                                   "--wallet", "tprl1pexamplewallet", "--preset", "testnet2-eco"])
        bw = BadWorker()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            ns.scan_plan(plan, args, Path(tmp), bw, on_hit=lambda *a: None)
        self.assertTrue(bw.closed)


if __name__ == "__main__":
    unittest.main()
