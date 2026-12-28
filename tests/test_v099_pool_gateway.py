"""Unit tests for Cyberminer v0.9.9 pool and gateway compatibility:
official pearl-gateway pool mode, Stratum v1.2 nbits_override + clean_jobs
rotation, loopback TCP, background 0.1s polling + mid-scan cancel,
inner-hash reporting, and outage deduplication.
"""

import base64
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fp8miner
import gateway_miner as gm
import gpu_proof
import lottery
from native_scan import Plan, check_headers, derive, synthetic_headers
import stratum_miner as sm


def _make_gateway_wire(net_bits=0x18010000, target=None, nonce=1):
    header, ancestors = synthetic_headers(net_bits, nonce=nonce)
    implied = lottery.decode_compact_target_u32(net_bits)
    if target is None:
        target = implied
    return {
        "incomplete_header_bytes": base64.b64encode(header).decode("ascii"),
        "target": target,
        "cert_version": 4,
        "ancestor_headers": [base64.b64encode(a).decode("ascii") for a in ancestors],
    }, header, tuple(ancestors), implied


class CompactTargetEncodingTests(unittest.TestCase):
    def test_exact_roundtrip_and_fractional_ceiling(self):
        samples = (
            0x01010000,
            0x02123456,
            0x037FFFFF,
            0x18010000,
            0x1B00FFFF,
            0x1D00FFFF,
            0x1E0FFFFF,
            0x207FFFFF,
        )
        for bits in samples:
            target = lottery.decode_compact_target_u32(bits)
            enc = lottery.encode_compact_target_ceil(target)
            self.assertEqual(lottery.decode_compact_target_u32(enc), target)
        with self.assertRaises(ValueError):
            lottery.decode_compact_target_u32(0x01000001)

        # Fractional VarDiff target must round UP so verifier never falsely rejects valid shares
        base = lottery.decode_compact_target_u32(0x1B00FFFF)
        frac = (base * 2) // 3 + 17
        enc_frac = lottery.encode_compact_target_ceil(frac)
        dec_frac = lottery.decode_compact_target_u32(enc_frac)
        self.assertGreaterEqual(dec_frac, frac)
        self.assertLess(dec_frac - frac, 1 << (8 * (0x1B - 3)))

        # Sign-bit carry boundary: mantissa 0x7fffff + fractional tail -> shifts into next exponent
        edge = (0x7FFFFF << (8 * 20)) + 1
        enc_edge = lottery.encode_compact_target_ceil(edge)
        dec_edge = lottery.decode_compact_target_u32(enc_edge)
        self.assertGreaterEqual(dec_edge, edge)
        self.assertEqual(enc_edge & 0x00800000, 0)

        # 25-bit carry boundary: top 3 bytes == 0xFFFFFF with nonzero tail -> 0x01000000 -> shifts to 0x010000
        for carry_target in (0x00800000, 0xFFFFFF01, (1 << 224) - 1, (1 << 248) - 1):
            enc_c = lottery.encode_compact_target_ceil(carry_target)
            self.assertEqual(enc_c & 0x00800000, 0, f"sign bit set for {carry_target:#x}")
            self.assertNotEqual(enc_c & 0x00FFFFFF, 0, f"zero mantissa for {carry_target:#x}")
            dec_c = lottery.decode_compact_target_u32(enc_c)
            self.assertGreaterEqual(dec_c, carry_target)

        # Exponent 33 compact target decoding parity with difficulty_bound
        self.assertEqual(lottery.decode_compact_target_u32(0x2100FFFF), 0xFFFF << (8 * 30))

        # Above max representable compact target clamps cleanly to 0x207fffff
        self.assertEqual(lottery.encode_compact_target_ceil((1 << 255) - 1), 0x207FFFFF)
        for bad in (0, -1, 1 << 256):
            with self.assertRaises(ValueError):
                lottery.encode_compact_target_ceil(bad)


class GatewayPoolModeTests(unittest.TestCase):
    def test_job_fetch_accepts_pool_target_and_rejects_harder_than_network(self):
        wire_solo, hdr, ancs, implied = _make_gateway_wire(0x18010000)
        rpc_solo = Mock()
        rpc_solo.call.return_value = wire_solo
        miner = types.SimpleNamespace(check_headers=check_headers)
        solo_job = gm.Job.fetch(rpc_solo, miner)
        self.assertFalse(solo_job.is_pool_mode)
        self.assertNotIn("share_target", solo_job.for_host(1))

        # Pool mode: target > implied (easier share target while header keeps network nBits)
        share_target = lottery.decode_compact_target_u32(0x1B00FFFF)
        self.assertGreater(share_target, implied)
        wire_pool, _, _, _ = _make_gateway_wire(0x18010000, target=share_target)
        rpc_pool = Mock()
        rpc_pool.call.return_value = wire_pool
        pool_job = gm.Job.fetch(rpc_pool, miner)
        self.assertTrue(pool_job.is_pool_mode)
        self.assertEqual(pool_job.target, share_target)
        self.assertEqual(pool_job.for_host(1)["share_target"], share_target)

        # Harder-than-network target (< implied) must be rejected
        wire_bad, _, _, _ = _make_gateway_wire(0x18010000, target=implied - 1)
        rpc_bad = Mock()
        rpc_bad.call.return_value = wire_bad
        with self.assertRaises(ValueError):
            gm.Job.fetch(rpc_bad, miner)

    def test_pool_mode_submits_multiple_shares_and_tolerates_stale_and_queue_full(self):
        wire_pool, hdr, ancs, _ = _make_gateway_wire(0x18010000, target=lottery.decode_compact_target_u32(0x1B00FFFF))
        pool_job = gm.Job(hdr, wire_pool["target"], ancs)

        self.assertEqual(gm.classify_submit_rpc_error(gm.RpcError({"code": -32000, "message": "stale job"})), "gateway_stale")
        self.assertEqual(gm.classify_submit_rpc_error(gm.RpcError({"code": -32000, "message": "proof submission queue full"})), "gateway_queue_full")
        self.assertEqual(gm.classify_submit_rpc_error(gm.RpcError({"code": -32000, "message": "submission queue is full"})), "gateway_queue_full")
        self.assertEqual(gm.classify_submit_rpc_error(gm.RpcError({"code": -32000, "message": "duplicate proof"})), "gateway_duplicate")
        self.assertEqual(gm.classify_submit_rpc_error(gm.RpcError({"code": -32001, "message": "gateway paused"})), "gateway_paused")
        self.assertEqual(gm.classify_submit_rpc_error(gm.RpcError({"code": -32602, "message": "invalid params"})), "gateway_rpc_error")

        # Continuous mode in pool mode MUST NOT sleep on queued_header after submitting share 1;
        # and MUST survive -32000 stale/queue-full and -32001 gateway_paused until a fatal error or stop!
        args = fp8miner.arguments(["mine", "--socket", "127.0.0.1:18765", "--preset", "eco", "--attempts", "0"])
        self.assertAlmostEqual(args.poll_seconds, 0.1)

        statuses = ["gateway_queued", "gateway_queued", "gateway_stale", "gateway_queue_full", "gateway_paused", "gateway_rpc_error"]
        seen = []
        reported_macs = []

        class FakeSession:
            def report_inner_hashes(self, amount):
                reported_macs.append(amount)
                return True

        def fake_mine(_a, _rpc, _m, job, attempt, _w):
            seen.append((attempt, job.is_pool_mode))
            return {
                "status": statuses[attempt - 1],
                "attempt": attempt,
                "tickets": 100,
                "hits_checked": 1,
                "dense_macs": 10**12,
            }

        buf = io.StringIO()
        with patch.object(gm.Job, "fetch", return_value=pool_job), \
                patch.object(gm, "mine_once", side_effect=fake_mine), \
                patch.object(gm.time, "sleep") as sleep_mock, \
                redirect_stdout(buf):
            rc = gm.run_jobs(args, FakeSession(), Mock(), None)

        self.assertEqual(rc, 1)  # stopped only on the final fatal gateway_rpc_error
        self.assertEqual(seen, [(1, True), (2, True), (3, True), (4, True), (5, True), (6, True)])
        self.assertEqual(reported_macs, [10**12] * 6)
        sleep_mock.assert_not_called()
        lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
        self.assertEqual([l["status"] for l in lines], statuses)
        self.assertEqual(lines[2]["stale_proofs"], 1)

    def test_loopback_tcp_parsing_hash_counter_and_background_cancel(self):
        self.assertEqual(gm.parse_gateway_endpoint("127.0.0.1:8765"), ("tcp", "127.0.0.1", 8765))
        self.assertEqual(gm.parse_gateway_endpoint("tcp://127.0.0.1:8765"), ("tcp", "127.0.0.1", 8765))
        self.assertEqual(gm.parse_gateway_endpoint("localhost:8765"), ("tcp", "localhost", 8765))
        self.assertEqual(gm.parse_gateway_endpoint("[::1]:8765"), ("tcp", "::1", 8765))
        self.assertEqual(gm.parse_gateway_endpoint("tcp://[::1]:8765"), ("tcp", "::1", 8765))
        self.assertEqual(gm.parse_gateway_endpoint("/run/pearl/gateway.sock"), ("unix", "/run/pearl/gateway.sock", None))
        non_loopback_doc = ".".join(("203", "0", "113", "10"))
        for bad in ("", f"tcp://{non_loopback_doc}:8765", "tcp://0.0.0.0:8765", "tcp://example.com:8765", "tcp://127.0.0.1:8765/path"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gm.parse_gateway_endpoint(bad)

        # Real loopback TCP JSON-RPC server testing getMiningInfo, incrementInnerHashCounter, and live .cancel
        wire1, hdr1, ancs1, _ = _make_gateway_wire(0x18010000, target=lottery.decode_compact_target_u32(0x1B00FFFF), nonce=1)
        wire2, _, _, _ = _make_gateway_wire(0x18010000, target=lottery.decode_compact_target_u32(0x1B00FFFF), nonce=2)
        state = {"wire": wire1, "hash_amounts": [], "allow_counter": True}
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(8)
        port = srv.getsockname()[1]
        stop = threading.Event()

        def handle_client(conn):
            with conn:
                rf = conn.makefile("rb")
                while True:
                    line = rf.readline()
                    if not line:
                        break
                    req = json.loads(line.decode("ascii"))
                    method = req["method"]
                    if method == "getMiningInfo":
                        resp = {"jsonrpc": "2.0", "id": req["id"], "result": state["wire"]}
                    elif method == "incrementInnerHashCounter":
                        if state["allow_counter"]:
                            state["hash_amounts"].append(req["params"]["amount"])
                            resp = {"jsonrpc": "2.0", "id": req["id"], "result": "reported"}
                        else:
                            resp = {"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32601, "message": "Method not found"}}
                    else:
                        resp = {"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32601, "message": "unknown"}}
                    conn.sendall((json.dumps(resp) + "\n").encode("ascii"))

        def accept_loop():
            srv.settimeout(0.1)
            while not stop.is_set():
                try:
                    c, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=handle_client, args=(c,), daemon=True).start()

        th = threading.Thread(target=accept_loop, daemon=True)
        th.start()
        self.addCleanup(lambda: (stop.set(), srv.close(), th.join(timeout=2)))

        session = gm.GatewaySession(f"127.0.0.1:{port}", timeout=3.0)
        self.addCleanup(session.close)
        session.open()
        miner = types.SimpleNamespace(check_headers=check_headers)
        job1 = gm.Job.fetch(session, miner)
        self.assertTrue(job1.is_pool_mode)

        # Inner hash reporting works and gracefully disables on -32601
        self.assertTrue(session.report_inner_hashes(2 * 10**12))
        self.assertEqual(state["hash_amounts"], [2 * 10**12])
        state["allow_counter"] = False
        self.assertFalse(session.report_inner_hashes(10**12))
        self.assertFalse(session._hash_counter_supported)

        # Background watcher touches cancel_file promptly when gateway switches header
        with tempfile.TemporaryDirectory() as tmp:
            args = fp8miner.arguments(["mine", "--socket", f"127.0.0.1:{port}", "--work-dir", tmp,
                                       "--preset", "testnet2-eco", "--poll-seconds", "0.02"])
            cancel_seen = threading.Event()

            def fake_native_attempt(prep, _args, _cand, _worker, *, cancel_file=None):
                self.assertEqual(prep.share_target, job1.target)
                self.assertIsNotNone(cancel_file)
                # Flip gateway template mid-scan
                state["wire"] = wire2
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not cancel_file.exists():
                    time.sleep(0.01)
                if cancel_file.exists():
                    cancel_seen.set()
                return {
                    "status": "aborted_new_job",
                    "tickets": 100,
                    "hits_checked": 0,
                    "threshold_hits": 0,
                    "cpu_recomputed_roots": False,
                    "streamed_b": False,
                    "dense_macs": 10**11,
                    "covered_windows": 0,
                    "scan_wall_s": 0.05,
                    "scan_equivalent_th_s": 2.0,
                }

            miner_with_scan = types.SimpleNamespace(check_headers=check_headers, native_attempt=fake_native_attempt)
            res = gm.mine_once(args, session, miner_with_scan, job1, 1)
            self.assertTrue(cancel_seen.is_set())
            self.assertEqual(res["status"], "aborted_new_job")
            self.assertTrue(res["pool_mode"])

            # Non-right-resident (fast_profile=False, stream_b=False) must NOT spawn cancel watcher or pass cancel_file
            args_non_fast = fp8miner.arguments(["mine", "--socket", f"127.0.0.1:{port}", "--work-dir", tmp,
                                                "--preset", "testnet2-eco", "--poll-seconds", "0.02"])
            args_non_fast.fast_profile = False
            args_non_fast.stream_b = False
            args_non_fast.variant = None
            saw_cancel = []
            def fake_native_no_cancel(prep, _args, _cand, _worker, *, cancel_file=None):
                saw_cancel.append(cancel_file)
                return {
                    "status": "no_admissible_hit",
                    "tickets": 100,
                    "hits_checked": 0,
                    "threshold_hits": 0,
                    "cpu_recomputed_roots": False,
                    "streamed_b": False,
                    "dense_macs": 10**11,
                    "covered_windows": 0,
                    "scan_wall_s": 0.01,
                    "scan_equivalent_th_s": 1.0,
                }
            res_nf = gm.mine_once(args_non_fast, session, types.SimpleNamespace(check_headers=check_headers, native_attempt=fake_native_no_cancel), job1, 1)
            self.assertEqual(saw_cancel, [None])
            self.assertEqual(res_nf["status"], "no_admissible_hit")

    def test_outage_deduplicator_300s_window_and_recovery(self):
        dedup = gm.OutageDeduplicator(interval_s=300.0)
        self.assertIsNone(dedup.record_recovery("gateway_reconnected", now=0.0))
        first = dedup.record_error("gateway_disconnected", now=10.0)
        self.assertEqual(first, {"event": "gateway_disconnected", "errors": 1})
        self.assertIsNone(dedup.record_error("gateway_disconnected", now=100.0))
        self.assertIsNone(dedup.record_error("gateway_disconnected", now=309.9))
        periodic = dedup.record_error("gateway_disconnected", now=310.0)
        self.assertEqual(periodic["errors"], 4)
        self.assertEqual(periodic["suppressed"], 2)
        self.assertEqual(periodic["outage_duration_s"], 300.0)
        rec = dedup.record_recovery("gateway_reconnected", now=325.5)
        self.assertEqual(rec, {"event": "gateway_reconnected", "outage_duration_s": 315.5, "total_errors": 4})
        self.assertIsNone(dedup.record_recovery("gateway_reconnected", now=330.0))

    def test_gateway_session_abort_wakes_blocked_read_promptly(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = srv.getsockname()[1]
        accepted = threading.Event()
        release = threading.Event()

        def hang_server():
            try:
                conn, _ = srv.accept()
                accepted.set()
                release.wait(5.0)
                conn.close()
            except OSError:
                pass

        th = threading.Thread(target=hang_server, daemon=True)
        th.start()
        self.addCleanup(lambda: (release.set(), srv.close(), th.join(timeout=2)))

        sess = gm.GatewaySession(f"127.0.0.1:{port}", timeout=10.0)
        errs = []

        def do_call():
            try:
                sess.call("getMiningInfo", {}, max_attempts=1)
            except Exception as exc:
                errs.append(exc)

        ct = threading.Thread(target=do_call, daemon=True)
        ct.start()
        self.assertTrue(accepted.wait(2.0))
        t0 = time.monotonic()
        sess.abort()
        ct.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        self.assertFalse(ct.is_alive())
        self.assertLess(elapsed, 1.5)
        self.assertTrue(errs)
        sess.close()


class VerifierNbitsOverrideAndCleanJobsTests(unittest.TestCase):
    def test_gpu_proof_and_stratum_local_verify_pass_nbits_override(self):
        calls = []

        class MockProof:
            def __init__(self, raw):
                self._raw = raw
            def to_base64(self):
                return base64.b64encode(self._raw).decode("ascii")

        class MockPm:
            class IncompleteBlockHeader:
                @staticmethod
                def from_bytes(b):
                    return b
            class PlainProofV4:
                @staticmethod
                def from_base64(s):
                    return MockProof(base64.b64decode(s))
            @staticmethod
            def verify_plain_proof_for_cert_version(ver, hdr, proof, **kwargs):
                calls.append((ver, kwargs))
                return True, "ok"

        hdr, ancs = synthetic_headers(0x18010000, nonce=4)
        share_target = lottery.decode_compact_target_u32(0x1B00FFFF)
        expected_bits = lottery.encode_compact_target_ceil(share_target)

        # Stratum _local_verify with share_target passes nbits_override
        ok, detail = sm._local_verify(MockPm, hdr, b"\x01\x02\x03", share_target=share_target, share_bits="1b00ffff")
        self.assertTrue(ok)
        self.assertEqual(calls[-1], (4, {"nbits_override": expected_bits}))

        # Stratum _local_verify with no share_target passes no kwargs (solo compat)
        ok, _ = sm._local_verify(MockPm, hdr, b"\x01\x02\x03")
        self.assertTrue(ok)
        self.assertEqual(calls[-1], (4, {}))

        # gpu_proof.verify_candidate passes nbits_override on BOTH initial and replay verification
        calls.clear()
        plan = Plan((16, 96, 1024, 16, 96), bytes(range(32)), hdr, tuple(ancs), share_target=share_target)
        roots = derive(plan, b"\x01" * 32, b"\x02" * 32)
        with patch.object(gpu_proof, "check_openings", return_value=(None, None)), \
                patch.object(gpu_proof, "check_fold", return_value=None):
            ok = gpu_proof.verify_candidate(
                MockPm, hdr, plan, roots, 0, (0, 0, ()), b"\x00" * 64, b"\x00" * 32, b"raw-proof", {}
            )
        self.assertTrue(ok)
        self.assertEqual(calls, [(4, {"nbits_override": expected_bits}), (4, {"nbits_override": expected_bits})])

    def test_stratum_clean_jobs_true_supersedes_same_tip_while_false_preserves(self):
        hdr, ancs = synthetic_headers(0x18010000, nonce=1)
        base = {
            "job_id": "j1",
            "height": 500,
            "header": hdr.hex(),
            "target": f"{sm.decode_compact_target('1b00ffff'):064x}",
            "share_bits": "1b00ffff",
            "difficulty": 1,
            "required_cert_version": 4,
            "ancestor_headers": [a.hex() for a in ancs],
        }
        j1 = sm.PoolJob.from_notify(base)
        j1_soft = sm.PoolJob.from_notify({**base, "job_id": "j2", "clean_jobs": False})
        j1_clean = sm.PoolJob.from_notify({**base, "job_id": "j3", "clean_jobs": True})

        self.assertFalse(j1.clean_jobs)
        self.assertFalse(j1.is_superseded_by(j1_soft))
        self.assertTrue(j1.is_superseded_by(j1_clean))
        self.assertFalse(j1_clean.is_superseded_by(j1_clean))  # same job_id does not self-supersede

        # Verify StratumClient fires tip_callback on clean_jobs=True same-tip rotation
        # AND preserves clean_epoch so J1 remains superseded even after a subsequent clean_jobs=False J4!
        events = []
        client = sm.StratumClient("stratum+tcp://127.0.0.1:3390", "tprl1pexample")
        client.set_tip_callback(lambda j: events.append(j.job_id if j else None))
        client._handle_line((json.dumps({"method": "mining.notify", "params": base}) + "\n").encode("utf-8"))
        j1_live = client.latest_job()
        client._handle_line((json.dumps({"method": "mining.notify", "params": {**base, "job_id": "j2", "clean_jobs": False}}) + "\n").encode("utf-8"))
        self.assertEqual(events, [])
        client._handle_line((json.dumps({"method": "mining.notify", "params": {**base, "job_id": "j3", "clean_jobs": True}}) + "\n").encode("utf-8"))
        j3_live = client.latest_job()
        self.assertEqual(events, ["j3"])
        client._handle_line((json.dumps({"method": "mining.notify", "params": {**base, "job_id": "j4", "clean_jobs": False}}) + "\n").encode("utf-8"))
        j4_live = client.latest_job()
        self.assertTrue(j1_live.is_superseded_by(j4_live))
        self.assertFalse(j3_live.is_superseded_by(j4_live))

    def test_saturated_share_target_raw_context_check(self):
        import native_job
        hdr, ancs = synthetic_headers(0x18010000, nonce=9)
        huge_target = (1 << 255) - 1
        plan = Plan((16, 96, 1024, 16, 96), bytes(range(32)), hdr, tuple(ancs), share_target=huge_target)
        roots = derive(plan, b"\x03" * 32, b"\x04" * 32)
        meta = plan.meta(roots)
        self.assertEqual(meta["share_bound_hex"], "ff" * 32)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "control.bin").write_bytes(plan.encode())
            (d / "roots.bin").write_bytes(native_job.ROOTS.pack(native_job.ROOTS_MAGIC, *roots))
            (d / "job.params").write_bytes(native_job.params(plan, roots))
            native_job.check_raw_context(d, meta)

    def test_stdlib_import_with_isolated_python(self):
        out = subprocess.check_output(
            [sys.executable, "-S", "-B", "-c", "import gateway_miner, stratum_miner, fp8miner, lottery; print('OK')"],
            cwd=str(ROOT), text=True,
        )
        self.assertEqual(out.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
