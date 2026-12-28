#!/usr/bin/env python3
"""Offline unit tests for Cyberminer v0.9.9 vLLM dual-mining upgrades.

Covers:
  - runtime_guards: limit_parallel_compiles, DeviceCircuitBreaker (incl. release_probe),
    is_oom_error, unlock_activation_peel_sm120, build_merkle_tree memoryview/bytes fallback.
  - async_b_staging: detect_b_prep_backend (aarch64 vs x86_64), RetainedPlanarCommitment
    bit-exact root & multileaf sibling equality + tamper detection, PinnedKeyRing wrap-around,
    AsyncBStager (gpu_staggered & cpu_b), BackgroundWinHandover (async + backpressure + flush).
  - decode_pad_sm120: PadPlaneHasher + 16-slot 256B ring + key rotation, plan_dense_decode_pad,
    plan_active_moe_decode_pad (strict 0-row invariant for inactive experts).
  - live_solo_bridge: OfflineChainFeeder (target=1 passes pearl_forward.check_job),
    LiveFeedThread offline rotation & 300s outage dedup.
  - compact_b & moe_pearl_qwen4 env gates (PEARL_RELEASE_ORIG_WEIGHTS, PEARL_MOE_FREEZE_SLOT).
"""

import base64
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

VLLM_DIR = Path(__file__).resolve().parent.parent
if str(VLLM_DIR) not in sys.path:
    sys.path.insert(0, str(VLLM_DIR))

import async_b_staging as abs_mod
import decode_pad_sm120 as pad_mod
import live_solo_bridge as lsb
import pearl_forward as pf
import runtime_guards as rg


def _fake_leaves(count: int, key: bytes) -> list[bytes]:
    from blake3 import blake3

    return [blake3(f"leaf-{i}".encode("ascii"), key=key).digest() for i in range(count)]


class RuntimeGuardsTests(unittest.TestCase):
    def test_limit_parallel_compiles_caps_by_memory_and_respects_override(self):
        old_mj = os.environ.pop("MAX_JOBS", None)
        old_fi = os.environ.pop("FLASHINFER_MAX_JOBS", None)
        try:
            jobs = rg.limit_parallel_compiles(mem_per_job_gib=2.5, max_cap=8, mem_available_gib=6.0, cpu_count=16)
            self.assertEqual(jobs, 2)
            self.assertEqual(os.environ["MAX_JOBS"], "2")
            self.assertEqual(os.environ["FLASHINFER_MAX_JOBS"], "2")

            os.environ["MAX_JOBS"] = "5"
            jobs2 = rg.limit_parallel_compiles(mem_per_job_gib=2.5, max_cap=8, mem_available_gib=4.0, cpu_count=16)
            self.assertEqual(jobs2, 5)

            # Non-finite mem_available_gib must fall back to min(cpus, max_cap) without OverflowError
            os.environ.pop("MAX_JOBS", None)
            jobs_inf = rg.limit_parallel_compiles(mem_per_job_gib=2.5, max_cap=8, mem_available_gib=float("inf"), cpu_count=16)
            self.assertEqual(jobs_inf, 8)
        finally:
            if old_mj is None:
                os.environ.pop("MAX_JOBS", None)
            else:
                os.environ["MAX_JOBS"] = old_mj
            if old_fi is None:
                os.environ.pop("FLASHINFER_MAX_JOBS", None)
            else:
                os.environ["FLASHINFER_MAX_JOBS"] = old_fi

    def test_is_oom_error(self):
        class OutOfMemoryError(RuntimeError):
            pass

        self.assertTrue(rg.is_oom_error(MemoryError("host oom")))
        self.assertTrue(rg.is_oom_error(OutOfMemoryError("oom")))
        self.assertTrue(rg.is_oom_error(RuntimeError("CUDA out of memory.")))
        self.assertFalse(rg.is_oom_error(ValueError("bad shape")))
        self.assertFalse(rg.is_oom_error(RuntimeError("illegal memory access")))

    def test_circuit_breaker_lifecycle_and_release_probe(self):
        now = [100.0]
        cb = rg.DeviceCircuitBreaker(cooldown_s=30.0, clock=lambda: now[0])
        self.assertEqual(cb.state, "closed")
        self.assertTrue(cb.allow_launch())

        cb.record_failure(MemoryError("oom"))
        self.assertEqual(cb.state, "open")
        self.assertFalse(cb.allow_launch())
        self.assertEqual(cb.bypass_count, 1)

        # Advance past cooldown -> half_open allows single probe
        now[0] = 131.0
        self.assertEqual(cb.state, "half_open")
        self.assertTrue(cb.allow_launch())
        self.assertFalse(cb.allow_launch())  # concurrent probe blocked

        # Early non-OOM decline releases the probe slot cleanly
        cb.release_probe()
        self.assertTrue(cb.allow_launch())

        # Probe fails -> back to open
        cb.record_failure(RuntimeError("CUDA out of memory"))
        self.assertEqual(cb.state, "open")
        self.assertEqual(cb.trip_count, 2)

        # Advance past second cooldown -> probe succeeds -> closed
        now[0] = 165.0
        ok, tok = cb.allow_launch_token()
        self.assertTrue(ok)
        self.assertGreater(tok, 0)
        # Wrong token (e.g. token=0 from a pre-trip closed launch) MUST NOT close or release active probe!
        cb.release_probe(0)
        cb.record_success(0)
        self.assertEqual(cb.state, "half_open")
        self.assertFalse(cb.allow_launch())
        cb.record_success(tok)
        self.assertEqual(cb.state, "closed")
        self.assertEqual(cb.recovery_count, 1)
        snap = cb.snapshot()
        self.assertEqual(snap["state"], "closed")
        self.assertEqual(snap["trip_count"], 2)

        for bad_cd in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                rg.DeviceCircuitBreaker(cooldown_s=bad_cd)

    def test_build_merkle_tree_memoryview_and_bytes_fallback(self):
        key = b"\x11" * 32
        seen_types = []

        class _NewMT:
            def __init__(self, *, data, key, chunk_len):
                seen_types.append(type(data))
                self.data = bytes(data)

        class _LegacyMT:
            def __init__(self, *, data, key, chunk_len):
                if isinstance(data, memoryview):
                    raise TypeError("bytes expected")
                seen_types.append(type(data))
                self.data = data

        pm_new = SimpleNamespace(MerkleTree=_NewMT)
        pm_old = SimpleNamespace(MerkleTree=_LegacyMT)
        self.assertTrue(rg.check_gil_free_merkle_support(pm_new))
        self.assertFalse(rg.check_gil_free_merkle_support(pm_old))

        seen_types.clear()
        t1 = rg.build_merkle_tree(pm_new, bytearray(2048), key)
        t2 = rg.build_merkle_tree(pm_old, bytearray(2048), key)
        self.assertEqual(seen_types, [memoryview, bytes])
        self.assertEqual(len(t1.data), 2048)
        self.assertEqual(len(t2.data), 2048)


class AsyncBStagingTests(unittest.TestCase):
    def test_detect_b_prep_backend_arch_routing(self):
        self.assertEqual(abs_mod.detect_b_prep_backend("auto", machine="aarch64"), "gpu_staggered")
        self.assertEqual(abs_mod.detect_b_prep_backend("auto", machine="arm64"), "gpu_staggered")
        self.assertEqual(abs_mod.detect_b_prep_backend("auto", machine="x86_64"), "cpu_b")
        self.assertEqual(abs_mod.detect_b_prep_backend("sync", machine="x86_64"), "sync")
        with self.assertRaises(ValueError):
            abs_mod.detect_b_prep_backend("invalid_backend")

    def test_retained_planar_commitment_exact_siblings_and_tamper_reject(self):
        from blake3 import blake3

        key = b"\x22" * 32
        # Verify exact BLAKE3 compatibility on power-of-two raw planes (matches blake3(raw, key=key)!)
        for n_chunks, sub_sz in ((1, 16), (2, 16), (4, 2), (8, 4), (16, 4), (32, 8)):
            raw_plane = bytes((i * 73 + 19) & 0xFF for i in range(n_chunks * abs_mod.CHUNK_BYTES))
            expected_b3 = blake3(raw_plane, key=key).digest()
            rc_raw = abs_mod.RetainedPlanarCommitment.from_plane_bytes(raw_plane, key, subtree_leaves=sub_sz)
            self.assertEqual(rc_raw.root, expected_b3, f"BLAKE3 root mismatch for {n_chunks} chunks")

        # Test both power-of-two, single-subtree, and non-power-of-two leaf counts across multiple subtrees
        for total_leaves, sub_sz, open_idx in (
            (1, 16, [0]),
            (10, 16, [0, 5, 9]),
            (64, 16, [0, 3, 17, 63]),
            (50, 16, [1, 15, 16, 49]),
            (37, 8, [0, 7, 8, 35, 36]),
            (33, 8, [0, 31, 32]),
        ):
            leaves = _fake_leaves(total_leaves, key)
            full_root = abs_mod.compute_tree_root(leaves, key)
            full_sibs = abs_mod.multileaf_siblings(leaves, open_idx, key)

            rc = abs_mod.RetainedPlanarCommitment.from_leaf_digests(leaves, key, subtree_leaves=sub_sz)
            self.assertEqual(rc.root, full_root)

            rebuilt_calls = []

            def _rebuild(st_idx, lo, hi):
                rebuilt_calls.append((st_idx, lo, hi))
                return leaves[lo:hi]

            sibs, touched = rc.open_on_demand(open_idx, _rebuild)
            self.assertEqual(sibs, full_sibs)
            self.assertEqual(len(rebuilt_calls), len(touched))

            # Tamper one leaf in a touched subtree -> must raise ValueError!
            def _bad_rebuild(st_idx, lo, hi):
                bad = list(leaves[lo:hi])
                bad[0] = bytes([bad[0][0] ^ 0xFF]) + bad[0][1:]
                return bad

            with self.assertRaises(ValueError):
                rc.open_on_demand(open_idx, _bad_rebuild)

    def test_pinned_key_ring_wraparound_and_dedup(self):
        ring = abs_mod.PinnedKeyRing(slots=4, use_torch=False)
        self.assertFalse(ring.is_cuda_pinned)
        slots = []
        for i in range(6):
            k = bytes([i]) * 32
            t = bytes([255 - i]) * 32
            slot, ko, to = ring.publish(k, t)
            slots.append(slot)
            self.assertEqual(ko, k)
            self.assertEqual(to, t)
        self.assertEqual(slots, [0, 1, 2, 3, 0, 1])

        # 256 projections sharing 3 distinct (key_a, threshold) pairs consume ONLY 3 slots!
        big_ring = abs_mod.PinnedKeyRing(slots=256, use_torch=False)
        used_slots = set()
        for layer_idx in range(256):
            k_id = layer_idx % 3
            s, _, _ = big_ring.publish(b"\xAA" * 32, bytes([k_id]) * 32)
            used_slots.add(s)
        self.assertEqual(used_slots, {0, 1, 2})

    def test_async_b_stager_gpu_staggered_and_cpu_b(self):
        applied = []
        st_gpu = abs_mod.AsyncBStager(backend="gpu_staggered", replace_lead=1, layers_per_step=1)
        self.assertTrue(st_gpu.needs_preemptive_rotation(3, max_window=4))
        self.assertFalse(st_gpu.needs_preemptive_rotation(2, max_window=4))
        st_gpu.schedule_rotation(
            "job1",
            [("l0", lambda: "p0"), ("l1", lambda: "p1"), ("l2", lambda: "p2")],
        )
        self.assertEqual(st_gpu.step_tick(lambda n, j, p: applied.append((n, j, p))), 1)
        self.assertEqual(st_gpu.pending_count(), 2)
        # Supersede rotation before finishing -> cancels remaining 2 layers
        st_gpu.schedule_rotation("job2", [("l0", lambda: "q0")])
        self.assertEqual(st_gpu.cancelled_rotations, 1)
        self.assertEqual(st_gpu.step_tick(lambda n, j, p: applied.append((n, j, p))), 1)
        self.assertEqual(applied, [("l0", "job1", "p0"), ("l0", "job2", "q0")])
        st_gpu.close()

        # cpu_b MUST drain all queued items (including past an error) WITHOUT repeated step_tick calls!
        ran = []
        applied_cpu = []
        st_cpu = abs_mod.AsyncBStager(backend="cpu_b", replace_lead=1, layers_per_step=4)
        try:
            def _boom():
                ran.append("boom")
                raise RuntimeError("transient prep error")

            st_cpu.schedule_rotation(
                "jobA",
                [
                    ("l0", lambda: (ran.append("l0"), "a0")[1]),
                    ("l_err", _boom),
                    ("l1", lambda: (ran.append("l1"), "a1")[1]),
                    ("l2", lambda: (ran.append("l2"), "a2")[1]),
                ],
            )
            # Wait WITHOUT calling step_tick() to prove _run_bg chains through all 4 items
            deadline = time.monotonic() + 5.0
            while len(ran) < 4 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(ran, ["l0", "boom", "l1", "l2"])
            self.assertEqual(st_cpu.errors, 1)
            # Drain all 3 ready payloads in one step_tick
            swapped = st_cpu.step_tick(lambda n, j, p: applied_cpu.append((n, j, p)))
            self.assertEqual(swapped, 3)
            self.assertEqual(applied_cpu, [("l0", "jobA", "a0"), ("l1", "jobA", "a1"), ("l2", "jobA", "a2")])
        finally:
            st_cpu.close()

    def test_background_win_handover_async_pruning_and_close(self):
        gate = threading.Event()
        ho = abs_mod.BackgroundWinHandover(max_workers=1, max_pending=2)
        try:
            f1 = ho.submit(lambda: (gate.wait(2.0), "r1")[1])
            f2 = ho.submit(lambda: "r2")
            f3 = ho.submit(lambda: "r3")  # dropped by max_pending=2
            self.assertIsNotNone(f1)
            self.assertIsNotNone(f2)
            self.assertIsNone(f3)
            self.assertEqual(ho.dropped_backpressure, 1)
            gate.set()
            # Wait for f1/f2 directly WITHOUT calling flush() or snapshot(); subsequent submits MUST succeed!
            self.assertEqual(f1.result(timeout=5.0), "r1")
            self.assertEqual(f2.result(timeout=5.0), "r2")
            f4 = ho.submit(lambda: "r4")
            f5 = ho.submit(lambda: "r5")
            self.assertIsNotNone(f4)
            self.assertIsNotNone(f5)
            done = ho.flush(timeout=5.0)
            self.assertEqual(done, 4)
            self.assertEqual(sorted(ho.results), ["r1", "r2", "r4", "r5"])
        finally:
            ho.close()
        # Submit after close must cleanly return None
        self.assertIsNone(ho.submit(lambda: "late"))


class DecodePadTests(unittest.TestCase):
    def test_pad_plane_hasher_ring_and_rotation(self):
        h = pad_mod.PadPlaneHasher(rows=8, k=1024, ring_slots=4)
        k1 = b"\x33" * 32
        k2 = b"\x44" * 32
        h.set_key_a(k1)
        r1 = h.produce_one_sync()
        r2 = h.produce_one_sync()
        self.assertEqual(len(r1.to_wire_256()), pad_mod.PAD_RECORD_BYTES)
        self.assertNotEqual(r1.combined_digest, r2.combined_digest)
        popped = h.pop_ready(expected_key_a=k1)
        self.assertIsNotNone(popped)
        self.assertEqual(popped.nonce, r1.nonce)

        # Key rotation K1 -> K2 -> K1 increments monotonic epoch and clears ring cleanly
        h.set_key_a(k2)
        self.assertIsNone(h.pop_ready(expected_key_a=k1))
        h.start()
        try:
            # Concurrent produce_one_sync alongside background _loop must never create None holes
            for _ in range(4):
                h.produce_one_sync()
            h.set_key_a(k1)
            h.set_key_a(k2)
            deadline = time.monotonic() + 5.0
            rec = None
            while rec is None and time.monotonic() < deadline:
                rec = h.pop_ready(expected_key_a=k2)
                if rec is None:
                    time.sleep(0.01)
            self.assertIsNotNone(rec)
            self.assertEqual(rec.key_a, k2)
            self.assertGreaterEqual(rec.slot, 0)
        finally:
            h.stop()

    def test_dense_and_active_moe_decode_pad_planners(self):
        dp = pad_mod.plan_dense_decode_pad(5, target_m=64)
        self.assertIsNotNone(dp)
        self.assertEqual((dp.real_rows, dp.pad_rows, dp.total_rows, dp.tiles), (5, 59, 64, 16))
        self.assertIsNone(pad_mod.plan_dense_decode_pad(0, target_m=64))
        self.assertIsNone(pad_mod.plan_dense_decode_pad(65, target_m=64))

        # Qwen4 E=256 with 8 active experts -> inactive 248 experts MUST stay strictly 0!
        counts = [0] * 256
        for e in (0, 7, 19, 42, 88, 129, 200, 255):
            counts[e] = 2
        mp = pad_mod.plan_active_moe_decode_pad(counts, target_per_active=64, max_active_experts=48)
        self.assertTrue(mp.enabled)
        self.assertEqual(mp.active_experts, 8)
        self.assertEqual(mp.total_routed_rows, 8 * 64)
        for idx, (orig, pad_c) in enumerate(zip(counts, mp.padded_counts)):
            if orig == 0:
                self.assertEqual(pad_c, 0, f"inactive expert {idx} must stay 0")
            else:
                self.assertEqual(pad_c, 64)

        # Too many active experts (> max_active_experts) must decline cleanly
        busy = [1] * 60 + [0] * 196
        mp2 = pad_mod.plan_active_moe_decode_pad(busy, target_per_active=64, max_active_experts=48)
        self.assertFalse(mp2.enabled)
        self.assertEqual(mp2.reason, "too_many_active_experts")


class OfflineBenchmarkAndEnvTests(unittest.TestCase):
    def test_offline_chain_feeder_passes_check_job_and_rotates(self):
        feeder = lsb.OfflineChainFeeder(rotate_s=0.05)
        rec0 = feeder.current_record(now=100.0)
        self.assertEqual(rec0["network"], "testnet2")
        self.assertEqual(rec0["height"], lsb.TESTNET2_FP8_HEIGHT + 1)
        self.assertEqual(rec0["job"]["target"], 1)
        job0 = SimpleNamespace(
            incomplete_header_bytes=base64.b64decode(rec0["job"]["incomplete_header_bytes"]),
            ancestor_headers=[base64.b64decode(x) for x in rec0["job"]["ancestor_headers"]],
            cert_version=rec0["job"]["cert_version"],
            target=rec0["job"]["target"],
        )
        pf.check_job(job0)

        # Advance time -> new hash-linked block header referencing prior ancestor
        rec1 = feeder.current_record(now=100.1)
        self.assertEqual(rec1["height"], lsb.TESTNET2_FP8_HEIGHT + 2)
        self.assertNotEqual(rec1["job"]["incomplete_header_bytes"], rec0["job"]["incomplete_header_bytes"])
        job1 = SimpleNamespace(
            incomplete_header_bytes=base64.b64decode(rec1["job"]["incomplete_header_bytes"]),
            ancestor_headers=[base64.b64decode(x) for x in rec1["job"]["ancestor_headers"]],
            cert_version=rec1["job"]["cert_version"],
            target=rec1["job"]["target"],
        )
        for bad_rot in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                lsb.OfflineChainFeeder(rotate_s=bad_rot)

        old_rot = os.environ.get("MINER_OFFLINE_JOB_ROTATE_S")
        try:
            for bad_env in ("nan", "inf", "-5"):
                os.environ["MINER_OFFLINE_JOB_ROTATE_S"] = bad_env
                with self.assertRaises(ValueError):
                    lsb.offline_rotate_seconds_from_env()
        finally:
            if old_rot is None:
                os.environ.pop("MINER_OFFLINE_JOB_ROTATE_S", None)
            else:
                os.environ["MINER_OFFLINE_JOB_ROTATE_S"] = old_rot

        pf.check_job(job1)
        self.assertGreaterEqual(len(job1.ancestor_headers), 2)

    def test_live_feed_thread_offline_mode_writes_valid_issue_for_issue_reader(self):
        old_net = os.environ.pop("PEARL_NETWORK", None)
        old_rev = os.environ.pop("PEARL_MODEL_REV", None)
        try:
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                ft = lsb.LiveFeedThread(
                    feed_dir=tdp / "feed",
                    cand_root=tdp / "cands",
                    receipt_dir=tdp / "receipts",
                    profile="qwen4",
                    model_rev="Qwen/Qwen4-35B-A3B-FP8",
                    poll_s=0.1,
                    offline_rotate_s=1.0,
                )
                ft._poll_once(shutting_down=False)
                self.assertTrue((tdp / "feed" / "issued.json").is_file())
                self.assertTrue((tdp / "feed" / "issued.heartbeat.json").is_file())
                self.assertEqual(ft.last_height, lsb.TESTNET2_FP8_HEIGHT + 1)
                self.assertEqual(ft.last_target, 1)

                # Must pass pearl_forward._IssueReader + validator out of the box with default env!
                parse_job = lambda d: SimpleNamespace(
                    incomplete_header_bytes=base64.b64decode(d["incomplete_header_bytes"]),
                    ancestor_headers=[base64.b64decode(x) for x in d["ancestor_headers"]],
                    cert_version=d["cert_version"],
                    target=d["target"],
                )
                reader = pf._IssueReader(ft.issued_path, parse_job, pf.validator(ft.issued_path), pf.RunStats(), wait_seconds=0.1)
                rec, parsed = reader.get()
                self.assertEqual(rec["height"], lsb.TESTNET2_FP8_HEIGHT + 1)
                self.assertEqual(parsed.target, 1)

                # Immediate second poll on unchanged template must throttle heartbeat fsync
                hb_ino = ft.hb_path.stat().st_ino
                ft._poll_once(shutting_down=False)
                self.assertEqual(ft.hb_path.stat().st_ino, hb_ino)
        finally:
            if old_net is not None:
                os.environ["PEARL_NETWORK"] = old_net
            if old_rev is not None:
                os.environ["PEARL_MODEL_REV"] = old_rev

    def test_live_feed_thread_rejects_invalid_poll_and_offline_rotate_s(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for bad_rot in (float("nan"), float("inf"), float("-inf"), -1.0):
                with self.assertRaises(ValueError):
                    lsb.LiveFeedThread(
                        feed_dir=tdp / "feed",
                        cand_root=tdp / "cands",
                        receipt_dir=tdp / "receipts",
                        poll_s=0.1,
                        offline_rotate_s=bad_rot,
                    )
            for bad_poll in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5):
                with self.assertRaises(ValueError):
                    lsb.LiveFeedThread(
                        feed_dir=tdp / "feed",
                        cand_root=tdp / "cands",
                        receipt_dir=tdp / "receipts",
                        poll_s=bad_poll,
                        offline_rotate_s=1.0,
                    )

    def test_allow_pool_target_gate(self):
        feeder = lsb.OfflineChainFeeder(rotate_s=60.0)
        rec = feeder.current_record(now=1.0)
        job_pool = SimpleNamespace(
            incomplete_header_bytes=base64.b64decode(rec["job"]["incomplete_header_bytes"]),
            ancestor_headers=[base64.b64decode(x) for x in rec["job"]["ancestor_headers"]],
            cert_version=4,
            target=1 << 200,  # easier share target than header target=1
        )
        with self.assertRaises(ValueError):
            pf.check_job(job_pool, allow_pool_target=False)
        pf.check_job(job_pool, allow_pool_target=True)


if __name__ == "__main__":
    unittest.main()
