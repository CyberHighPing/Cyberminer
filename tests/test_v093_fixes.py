"""Regression unit tests for Cyberminer v0.9.3 P0/P1/P2 stability & correctness fixes."""
import json
from pathlib import Path
import signal
import socket
import struct
import sys
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cuda_worker
import fp8miner
import gateway_miner
from native_scan import Plan, synthetic_headers
import oc_ctrl
import stratum_miner as sm


class V093RegressionTests(unittest.TestCase):
    def test_p0_7_plan_decode_preserves_share_target(self):
        hdr, ancs = synthetic_headers(0x17010000, nonce=11)
        dims = (16, 96, 3840, 16, 96)
        seed = bytes(range(32))
        # Normal solo plan round-trips cleanly
        solo = Plan(dims, seed, hdr, tuple(ancs))
        self.assertEqual(Plan.decode(solo.encode()), solo)
        # Pool share_target (unclamped) round-trips with exact share_target & bound
        st = (1 << 230) + 12345
        pooled = Plan(dims, seed, hdr, tuple(ancs), share_target=st)
        decoded = Plan.decode(pooled.encode())
        self.assertEqual(decoded.share_target, st)
        self.assertEqual(decoded.bound, pooled.bound)
        self.assertEqual(decoded.encode(), pooled.encode())
        # Clamped (1<<256)-1 share_target also round-trips identically
        huge = Plan(dims, seed, hdr, tuple(ancs), share_target=(1 << 255) - 1)
        decoded_huge = Plan.decode(huge.encode())
        self.assertEqual(decoded_huge.bound, huge.bound)
        self.assertEqual(decoded_huge.encode(), huge.encode())

    def test_p0_6_operand_modes_sync_and_diagnostic_guard(self):
        import native_job
        prod_modes = (
            "stock", "eco-k6", "eco-k4", "eco-k38", "eco-k3", "eco-k2",
            "k20-r125-e19", "k30-r133-e19", "k38-r133-e19", "k40-r133-e19",
            "k10-pm-e18", "k15-pm-e18", "k20-pm-e18", "k20-ap-e19", "k30-pm-e19", "k38-pm-e19", "k40-pm-e19",
            "k20-AP-b3-revP2", "k38-saw5-b4-revP3", "k20-BLK148-AP",
        )
        for mode in prod_modes:
            self.assertEqual(cuda_worker.normalize_operand_mode(mode), mode)
        with mock.patch.dict("os.environ", {}, clear=False):
            for diag in ("eco-k38-zero", "eco-k38-allpos"):
                with self.assertRaises(ValueError):
                    cuda_worker.normalize_operand_mode(diag)
        with mock.patch.dict("os.environ", {"PEARL_ENABLE_DIAGNOSTIC_MODES": "1"}):
            for diag in ("eco-k38-zero", "eco-k38-allpos"):
                self.assertEqual(cuda_worker.normalize_operand_mode(diag), diag)
        # Verify 1:1 sync across cuda_worker, native_job._ECO_SPECS, and src/job_generator.cuh
        expected_non_stock = set(prod_modes) - {"stock"} | {"eco-k38-zero", "eco-k38-allpos"}
        self.assertEqual(set(native_job._ECO_SPECS.keys()), expected_non_stock)
        cpp_src = (ROOT / "src" / "job_generator.cuh").read_text(encoding="utf-8")
        for mode in expected_non_stock:
            self.assertIn(f'"{mode}"', cpp_src)

    def test_p1_2_early_set_target_and_disconnect_before_notify(self):
        hdr, ancs = synthetic_headers(0x18010000, nonce=5)
        notify = {
            "job_id": "j_early",
            "height": 500,
            "header": hdr.hex(),
            "target": f"{(1 << 240):064x}",
            "share_bits": "1b00ffff",
            "difficulty": 1,
            "network_bits": "18010000",
            "required_cert_version": 4,
            "ancestor_headers": [a.hex() for a in ancs],
        }
        early_target = (1 << 236) + 77

        def start_srv(handler):
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(4)
            port = srv.getsockname()[1]
            def accept_one():
                try:
                    c, _ = srv.accept()
                    handler(c)
                finally:
                    srv.close()
            threading.Thread(target=accept_one, daemon=True).start()
            return port

        # Case A: mining.set_target arrives BEFORE first mining.notify -> must apply to initial job!
        def h_early_target(conn):
            with conn:
                rf = conn.makefile("rb")
                auth = json.loads(rf.readline().decode("utf-8"))
                conn.sendall((json.dumps({"id": auth["id"], "result": True, "error": None}) + "\n").encode("ascii"))
                conn.sendall((json.dumps({"method": "mining.set_target", "params": [f"{early_target:064x}"]}) + "\n").encode("ascii"))
                conn.sendall((json.dumps({"method": "mining.notify", "params": notify}) + "\n").encode("ascii"))
                rf.readline()

        port_a = start_srv(h_early_target)
        cl_a = sm.StratumClient(f"stratum+tcp://127.0.0.1:{port_a}", "tprl1pexamplewallet", timeout=3.0)
        try:
            cl_a.connect()
            self.assertEqual(cl_a.latest_job().share_target, early_target)
        finally:
            cl_a.close()

        # Case B: pool drops right after authorize, BEFORE initial mining.notify -> must raise ConnectionError!
        def h_drop_early(conn):
            with conn:
                rf = conn.makefile("rb")
                auth = json.loads(rf.readline().decode("utf-8"))
                conn.sendall((json.dumps({"id": auth["id"], "result": True, "error": None}) + "\n").encode("ascii"))

        port_b = start_srv(h_drop_early)
        cl_b = sm.StratumClient(f"stratum+tcp://127.0.0.1:{port_b}", "tprl1pexamplewallet", timeout=3.0)
        with self.assertRaises(ConnectionError):
            cl_b.connect()

    def test_p1_5_oc_ctrl_on_signal_preserves_prev_handler(self):
        sess = oc_ctrl.OverclockSession(oc_ctrl.OverclockConfig())
        called = []
        sess._prev_handlers[signal.SIGINT] = lambda s, f: called.append(s)
        with self.assertRaises(SystemExit) as cm:
            sess._on_signal(signal.SIGINT, None)
        self.assertEqual(called, [signal.SIGINT])
        self.assertEqual(cm.exception.code, 128 + signal.SIGINT)

    def test_p1_7_gateway_compact_target_small_exponent(self):
        bits = 0x02123456  # exponent=2 (<3), mantissa=0x123456 -> implied = 0x123456 >> 8 = 0x1234
        hdr, ancs = synthetic_headers(bits, nonce=3)
        implied = 0x123456 >> 8
        import base64
        class FakeRpc:
            def call(self, method, params):
                return {
                    "incomplete_header_bytes": base64.b64encode(hdr).decode("ascii"),
                    "target": implied,
                    "cert_version": 4,
                    "ancestor_headers": [base64.b64encode(a).decode("ascii") for a in ancs],
                }
        class FakeMiner:
            @staticmethod
            def check_headers(h, a): pass
        job = gateway_miner.Job.fetch(FakeRpc(), FakeMiner())
        self.assertEqual(job.target, implied)

    def test_p0_9_and_p2_4_device_arg_and_non_large_scan_presets(self):
        args = fp8miner.arguments(["bench", "--device", "2", "--preset", "eco-l2b"])
        self.assertEqual(args.device, 2)
        self.assertEqual(args.hit_capacity, 4096)
        seen_cmd = []
        def fake_co(cmd, **kw):
            seen_cmd.append(cmd)
            return "testnet2 1280\n"
        with mock.patch("fp8miner.subprocess.check_output", side_effect=fake_co):
            fp8miner.resolve_device_preset(args)
        self.assertEqual(args.preset, "eco-l2b")
        self.assertIn("--device", seen_cmd[0])
        self.assertIn("2", seen_cmd[0])


if __name__ == "__main__":
    unittest.main()
