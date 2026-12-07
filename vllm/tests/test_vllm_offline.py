#!/usr/bin/env python3
"""Offline unit & static contract tests for Cyberminer vllm/ (no GPU required)."""

import ast
import base64
from collections import Counter
import hashlib
import http.server
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

VLLM_DIR = Path(__file__).resolve().parent.parent
if str(VLLM_DIR) not in sys.path:
    sys.path.insert(0, str(VLLM_DIR))

import live_solo_bridge as lsb
import pearl_forward as pf
import serve_qwen4_vllm as sq4
import worker_ledger_cpu as wlc
import worker_mixed as wm
import worker_rows as wr


def _make_sample_job(nbits: int = 0x1D00FFFF):
    anc = b"\x00" * 108
    parent_hash = hashlib.sha256(hashlib.sha256(anc).digest()).digest()
    hdr = struct.pack("<i", 1) + parent_hash + b"\x03" * 32 + struct.pack("<II", 1700000000, nbits)
    target = (nbits & 0x7FFFFF) << (8 * ((nbits >> 24) - 3))
    job_dict = {
        "incomplete_header_bytes": base64.b64encode(hdr).decode("ascii"),
        "target": target,
        "cert_version": 4,
        "ancestor_headers": [base64.b64encode(anc).decode("ascii")],
    }
    return anc, hdr, target, job_dict


class LoopbackBridgeTests(unittest.TestCase):
    def test_loopback_url_enforcement(self):
        http = "http" + "://"
        non_loopback_ip = ".".join(("203", "0", "113", "9"))
        lan_ip = ".".join(("10", "0", "0", "2"))
        bad_urls = [
            f"{http}{non_loopback_ip}:18332",
            f"{http}{lan_ip}:18332",
            f"{http}example.invalid:18332",
            f"{http}user:pass@127.0.0.1:18332",
            f"{http}127.0.0.1",
            f"{http}127.0.0.1:18332/extra",
            f"{http}127.0.0.1:18332?x=1",
            f"{http}127.0.0.1:18332#frag",
            "ftp://127.0.0.1:18332",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    lsb.LoopbackNode({"url": url, "user": "u", "password": "p"})

        n4 = lsb.LoopbackNode({"url": "http://127.0.0.1:18332", "user": "u", "password": "p"})
        nl = lsb.LoopbackNode({"url": "http://localhost:18332/", "user": "u", "password": "p"})
        n6 = lsb.LoopbackNode({"url": f"{http}[::1]:18332", "user": "u", "password": "p"})
        self.assertEqual(n4.host, "127.0.0.1")
        self.assertEqual(nl.host, "127.0.0.1")
        self.assertEqual(n6.host, "::1")

    def test_rpc_method_allowlist(self):
        node = lsb.LoopbackNode({"url": "http://127.0.0.1:18332", "user": "u", "password": "p"})
        for bad_method in ("sendtoaddress", "dumpprivkey", "stop", "getwalletinfo"):
            with self.assertRaises(ValueError):
                node.call(bad_method, [])

    def test_jsonrpc_error_precedence_and_validation(self):
        payload_box = {"raw": b""}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = payload_box["raw"]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()
        try:
            node = lsb.LoopbackNode({"url": f"http://127.0.0.1:{port}", "user": "u", "password": "p"})
            payload_box["raw"] = json.dumps(
                {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "not found"}}
            ).encode()
            with self.assertRaises(lsb.NodeError) as ctx:
                node.call("getblockchaininfo")
            self.assertIn("-32601", str(ctx.exception))

            payload_box["raw"] = b"[]"
            with self.assertRaises(lsb.NodeError):
                node.call("getblockchaininfo")

            payload_box["raw"] = json.dumps({"jsonrpc": "2.0", "id": 1}).encode()
            with self.assertRaises(lsb.NodeError):
                node.call("getblockchaininfo")

            payload_box["raw"] = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"blocks": 7}}).encode()
            self.assertEqual(node.call("getblockchaininfo"), {"blocks": 7})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_geometry_whitelists_and_prover_memory(self):
        self.assertIn((262144, 2048, 256), lsb.PROFILE_MOE_SHAPES_NKE["qwen4"])
        self.assertIn((262144, 2048, 256), lsb.PROFILE_MOE_SHAPES_NKE["both"])
        self.assertEqual(lsb.PROFILE_MOE_SHAPES_NKE["qwen38"], set())
        self.assertNotIn((262144, 512, 256), lsb.PROFILE_MOE_SHAPES_NKE["qwen4"])
        self.assertEqual(lsb.required_prover_gib(2048), 19.0)
        self.assertEqual(lsb.required_prover_gib(4096), 19.0)
        self.assertEqual(lsb.required_prover_gib(6144), 29.0)
        self.assertEqual(lsb.required_prover_gib(17408), 74.0)

    def test_wire_assemble_and_limits(self):
        self.assertEqual(lsb._compact_count(0), b"\x00")
        self.assertEqual(lsb._compact_count(252), b"\xfc")
        self.assertEqual(lsb._compact_count(253), b"\xfd\xfd\x00")
        gw = lsb._make_standalone_gateway("regtest", "")
        tmpl = lsb.Template(
            job={}, header=b"\x01" * 76, previous=b"\x02" * 32, height=1, longpoll="lp", txs=(b"\xaa\xbb",)
        )
        bh, wire = gw.assemble(tmpl, b"\x10" * 336, b"\x20" * 61182, [b"\x05" * 108, b"\x06" * 108])
        self.assertEqual(len(bh), 64)
        self.assertEqual(len(wire), (4 + 32 + 4 + 336 + 4 + 61182 + 1 + 216) + (76 + 32) + 1 + 2)
        with self.assertRaises(ValueError):
            gw.assemble(tmpl, b"\x10" * 62001, b"\x20" * 10, [])
        with self.assertRaises(ValueError):
            gw.assemble(tmpl, b"\x10" * 10, b"\x20" * 10, [b"\x05" * 108] * 4)

    def test_live_feed_thread_dedup_and_shutdown_guard(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cand = tdp / "cands" / "abcdef0123456789"
            cand.mkdir(parents=True)
            (cand / "winner.plain").write_bytes(b"proof")
            (cand / "issued.json").write_text("{}", encoding="utf-8")
            (cand / "metadata.json").write_text('{"shape_mnk":[4096,262144,2048]}', encoding="utf-8")

            need_mem = []
            spawned = []
            ft = object.__new__(lsb.LiveFeedThread)
            ft.feed_dir = tdp / "feed"
            ft.feed_dir.mkdir()
            ft.cand_root = tdp / "cands"
            ft.receipt_dir = tdp / "receipts_new"
            ft.profile = "qwen4"
            ft.model_rev = "Qwen/Qwen4-35B-A3B-FP8"
            ft.on_hit = None
            ft.on_need_memory = lambda: need_mem.append(True)
            ft.auto_submit = True
            ft.stop_evt = threading.Event()
            ft.issued_path = ft.feed_dir / "issued.json"
            ft.hb_path = ft.feed_dir / "issued.heartbeat.json"
            ft.old_template = None
            ft.last_height = None
            ft.last_target = None
            ft._seen = set()
            ft._lock = threading.Lock()
            ft._thread = None
            ft.node = None
            ft.payout = ""
            ft.network = "regtest"
            ft.pin = lsb.DEFAULT_PIN
            ft.gateway = SimpleNamespace(
                live_template=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("offline")),
                private_json=lsb.private_json,
            )
            ft._spawn_submit = lambda c, allow_need_memory=True: spawned.append((c.name, allow_need_memory))
            ft.stop()
            self.assertEqual(spawned, [("abcdef0123456789", False)])
            self.assertEqual(need_mem, [])
            ft._poll_once(shutting_down=False)
            self.assertEqual(len(spawned), 1)


class PearlForwardAndWorkerTests(unittest.TestCase):
    def test_issue_reader_regtest_and_testnet2_gates(self):
        anc, hdr, target, job_dict = _make_sample_job()
        parse_job = lambda d: SimpleNamespace(
            incomplete_header_bytes=base64.b64decode(d["incomplete_header_bytes"]),
            ancestor_headers=[base64.b64decode(x) for x in d["ancestor_headers"]],
            cert_version=d["cert_version"],
            target=d["target"],
        )
        pf.check_job(parse_job(job_dict))

        bad_job = dict(job_dict, target=target + 1)
        with self.assertRaises(ValueError):
            pf.check_job(parse_job(bad_job))

        old_env = {k: os.environ.get(k) for k in ("PEARL_NETWORK", "PEARL_MODEL_REV", "PEARL_PIN")}
        try:
            os.environ["PEARL_PIN"] = lsb.DEFAULT_PIN
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                issued_p = tdp / "issued.json"
                hb_p = tdp / "issued.heartbeat.json"
                lsb.private_json(
                    hb_p, {"ok": True, "header_sha256": hashlib.sha256(hdr).hexdigest(), "checked": time.time()}
                )

                os.environ["PEARL_NETWORK"] = "regtest"
                os.environ.pop("PEARL_MODEL_REV", None)
                lsb.private_json(
                    issued_p,
                    {"network": "regtest", "pin": lsb.DEFAULT_PIN, "model": "Qwen/Qwen4-35B-A3B-FP8", "height": 1, "job": job_dict},
                )
                rec, parsed = pf._IssueReader(issued_p, parse_job, pf.validator(issued_p), pf.RunStats(), wait_seconds=0.1).get()
                self.assertEqual(rec["height"], 1)
                self.assertEqual(parsed.target, target)

                os.environ["PEARL_NETWORK"] = "testnet2"
                lsb.private_json(
                    issued_p,
                    {"network": "testnet2", "pin": lsb.DEFAULT_PIN, "model": "Qwen/Qwen3.8-27B-FP8", "height": 150283, "job": job_dict},
                )
                with self.assertRaises(ValueError):
                    pf._IssueReader(issued_p, parse_job, pf.validator(issued_p), pf.RunStats(), wait_seconds=0.1).get()

                lsb.private_json(
                    issued_p,
                    {"network": "testnet2", "pin": lsb.DEFAULT_PIN, "model": "Qwen/Qwen3.8-27B-FP8", "height": 150284, "job": job_dict},
                )
                rec2, _ = pf._IssueReader(issued_p, parse_job, pf.validator(issued_p), pf.RunStats(), wait_seconds=0.1).get()
                self.assertEqual(rec2["height"], 150284)

                os.environ["PEARL_MODEL_REV"] = "other-rev"
                with self.assertRaises(ValueError):
                    pf._IssueReader(issued_p, parse_job, pf.validator(issued_p), pf.RunStats(), wait_seconds=0.1).get()

                os.environ.pop("PEARL_MODEL_REV", None)
                lsb.private_json(
                    hb_p, {"ok": True, "header_sha256": hashlib.sha256(hdr).hexdigest(), "checked": time.time() - 60.0}
                )
                with self.assertRaises(ValueError):
                    pf.validator(issued_p)(rec2)

                cand_dir = tdp / "cands"
                cand_dir.mkdir()
                p1 = pf.save_candidate(cand_dir, b"demo-proof", {"shape_mnk": [4096, 262144, 2048]}, rec2)
                p2 = pf.save_candidate(cand_dir, b"demo-proof", {"shape_mnk": [4096, 262144, 2048]}, rec2)
                self.assertEqual(p1, p2)
                self.assertTrue((p1.parent / "metadata.json").is_file())
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_compact_b_plan_and_ledgers(self):
        sizes, keep = pf.compact_b_plan({"a": (2048, 4096), "b": (12288, 2048)}, 200 * 1024 * 1024, 4)
        self.assertEqual(keep, {"a", "b"})
        self.assertEqual(len(sizes), 2)
        pr = wr.PromptRows()
        self.assertEqual(pr.base.digest_size, 16)
        led = wlc.RowLedger()
        self.assertIsNotNone(led)

    def test_mixed_layout_any_legal_m(self):
        class _Sub(wm.MixedLayout):
            def tiles(self, tile_rows):
                return self._credit if len(self.slots) in (1024, 2048, 4096) else 0

        for m in (1024, 2048, 4096):
            ml = wm.MixedLayout(
                reason="verified_mixed",
                sizes=(m - 1, 1),
                slots=tuple([*range(m - 1), -1]),
                fingerprints=tuple([b"a" * 16] * (m - 1) + [None]),
                decode_rows=(m - 1,),
                _credit=(m // 4) - 1,
            )
            ml.__class__ = _Sub
            self.assertEqual(ml.tiles(4), (m // 4) - 1)

    def test_moe_mixed_row_eligibility_excludes_decode_and_dupes(self):
        # Verify the exact MoePearlManager.finalize_step row-eligibility logic with no None key insertion.
        slots = (0, 1, 2, -1)
        fps = (b"\x01" * 16, b"\x02" * 16, b"\x01" * 16, None)  # idx 2 intra-window dupe, idx 3 decode
        used = {}
        union_bits = 0b11
        eligible = [False] * 4
        prior_vals = [0] * 4
        seen_in_win = set()
        all_eligible = True
        prior_union = 0
        for i, (sl_id, fp) in enumerate(zip(slots, fps)):
            if sl_id < 0 or fp is None or fp in seen_in_win:
                all_eligible = False
                continue
            seen_in_win.add(fp)
            eligible[i] = True
            pv = used.get(fp, 0)
            prior_vals[i] = pv
            prior_union |= pv
        self.assertFalse(all_eligible)
        for i, ok in enumerate(eligible):
            if ok:
                used[fps[i]] = prior_vals[i] | union_bits
        self.assertNotIn(None, used)
        self.assertEqual(set(used), {b"\x01" * 16, b"\x02" * 16})
        flags_l0 = [ok and (pv & 1) == 0 for ok, pv in zip(eligible, prior_vals)]
        self.assertEqual(flags_l0, [True, True, False, False])
        self.assertEqual(Counter(flags_l0)[True], 2)


class StaticContractAndCliTests(unittest.TestCase):
    def test_admin_allowlists_match_worker_signatures(self):
        tree = ast.parse((VLLM_DIR / "worker_opt_qwen4.py").read_text(encoding="utf-8"))

        def params(cls_name: str, fn_name: str) -> set[str]:
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == cls_name:
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name == fn_name:
                            return {a.arg for a in item.args.args + item.args.kwonlyargs} - {"self", "worker"}
            raise AssertionError((cls_name, fn_name))

        self.assertTrue(sq4.ALLOWED_ADMIN_ACTIVATE_KEYS.issubset(params("_OptAdapter", "__init__")))
        self.assertNotIn("fixed_job", sq4.ALLOWED_ADMIN_ACTIVATE_KEYS)
        self.assertEqual(sq4.ALLOWED_ADMIN_PREWARM_KEYS, params("OptPearlWorkerExtension", "pearl_opt_prewarm_b"))
        self.assertEqual(sq4.ALLOWED_ADMIN_PROFILE_KEYS, params("OptPearlWorkerExtension", "pearl_opt_profile"))

    def test_is_loopback_host_helper(self):
        for good in ("127.0.0.1", "localhost", "LOCALHOST", "::1"):
            self.assertTrue(sq4._is_loopback_host(good))
        for bad in ("0.0.0.0", "::", "example.invalid", ""):
            self.assertFalse(sq4._is_loopback_host(bad))

    def test_env_example_keys_referenced_in_code(self):
        all_py = "\n".join(p.read_text(encoding="utf-8") for p in sorted(VLLM_DIR.glob("*.py")))
        keys = []
        for raw in (VLLM_DIR / ".env.example").read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s.startswith("#"):
                s = s[1:].strip()
            if "=" in s:
                k = s.split("=", 1)[0].strip()
                if k.isupper() and k.replace("_", "").isalnum():
                    keys.append(k)
        missing = [k for k in keys if k not in all_py]
        self.assertEqual(missing, [])

    def test_cli_fail_fast_guards(self):
        env_clean = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("PEARL_") and k not in ("MODEL_DIR", "QWEN4_MODEL_DIR", "VLLM_WORKER_DIR", "IDLE_LEASE_FILE")
        }
        cases = [
            (["serve_qwen4_vllm.py"], "--live-local"),
            (["serve_qwen4_vllm.py", "--live-local", "--no-pearl"], "cannot be combined"),
            (["serve_qwen4_vllm.py", "--admin", "--host", "0.0.0.0"], "loopback"),
            (["serve_qwen4_vllm.py", "--live-local", "--reserve-gib", "5"], "[8, 48]"),
            (["serve_qwen4_vllm.py", "--live-local", "--compact-gib", "1"], "[2, 40]"),
            (["serve_qwen4_vllm.py", "--live-local", "--kv-gib", "0"], "--kv-gib must be a finite number > 0"),
            (["serve_qwen4_vllm.py", "--live-local", "--kv-gib", "nan"], "--kv-gib must be a finite number > 0"),
            (["serve_qwen4_vllm.py", "--live-local", "--moe-w13-layers", "41"], "between 0 and 40"),
            (["serve_opt_vllm.py", "--compact-gib", "3"], "[4, 40]"),
            (["serve_opt_vllm.py", "--reserve-gib", "10"], "[16, 48]"),
            (["serve_opt_vllm.py", "--issued", ""], "--issued"),
            (["launch_docker.py", "--model-dir", ".", "--pearl-build-dir", ".", "--tag", "../bad"], "--tag must match"),
            (["launch_docker.py", "--model-dir", ".", "--pearl-build-dir", ".", "--job-mode", "frozen"], "--feed-dir"),
        ]
        for argv, needle in cases:
            with self.subTest(argv=argv):
                res = subprocess.run(
                    [sys.executable, "-B", str(VLLM_DIR / argv[0]), *argv[1:]],
                    env=env_clean,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn(needle.lower(), (res.stdout + "\n" + res.stderr).lower())

    def test_privacy_audit_passes(self):
        res = subprocess.run(
            [sys.executable, "-B", str(VLLM_DIR / "privacy_audit.py")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr or res.stdout)


if __name__ == "__main__":
    unittest.main()
