import hashlib
import io
import json
import os
from contextlib import nullcontext, redirect_stderr
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import fp8miner
import lottery
from cuda_worker import (ECO_GEOMETRY, ECO_K2_GEOMETRY, ECO_K3_GEOMETRY, ECO_K4_GEOMETRY,
                         ECO_L2B_224_GEOMETRY, ECO_L2B_GEOMETRY, ECO_L2B_K1_GEOMETRY, ECO_L2B_K15_GEOMETRY,
                         ECO_L2B_K2_224_GEOMETRY, ECO_L2B_K2_GEOMETRY,
                         FAST_GEOMETRY, FAST_SETTINGS, L2B_224_STREAM_COLS, L2B_K1_STREAM_COLS,
                         L2B_K2_224_STREAM_COLS, L2B_K2_STREAM_COLS,
                         L2B_STREAM_COLS, STREAM_COLS, STREAM_ROWS, TESTNET2_ECO_GEOMETRY,
                         TESTNET2_GEOMETRY, WIDE_STREAM_COLS, preset_cols, preset_is_l2b,
                         preset_operand_mode, preset_strip, scanner_environment, streamed_variant,
                         validate_stream_request)
from native_scan import Plan, check_headers, check_native_report, synthetic_headers


class FastScanTest(unittest.TestCase):
    def test_visible_device_selects_benchmark_geometry(self):
        ordinary = fp8miner.arguments(["bench"])
        with patch("fp8miner.subprocess.check_output", return_value="testnet2 1280\n"):
            fp8miner.resolve_device_preset(ordinary)
            self.assertEqual(ordinary.strip_rows, fp8miner.RTX_5060_STRIP_ROWS)
            for command in (["bench"], ["mine", "--socket", "unused"]):
                standard = fp8miner.arguments([*command, "--preset", "testnet2"])
                fp8miner.resolve_device_preset(standard)
                self.assertEqual(standard.strip_rows, fp8miner.RTX_5060_STRIP_ROWS)
            self.assertEqual((ordinary.preset, ordinary.m, ordinary.n, ordinary.k),
                             ("testnet2", *TESTNET2_GEOMETRY[:3]))
            for command in (["bench"], ["mine", "--socket", "unused"]):
                for preset in ("throughput", "eco", "speed", "eco-k4", "eco-k3", "eco-k2", "eco-810", "stock-k6"):
                    explicit = fp8miner.arguments([*command, "--preset", preset])
                    with self.assertRaises(fp8miner.UnsupportedPreset):
                        fp8miner.resolve_device_preset(explicit)
                for preset in ("testnet2-eco", "eco-l2b", "eco-l2b-k2", "eco-l2b-k15", "eco-l2b-k1", "eco-l2b-224", "eco-l2b-k2-224"):
                    allowed = fp8miner.arguments([*command, "--preset", preset])
                    fp8miner.resolve_device_preset(allowed)
                    self.assertEqual(allowed.preset, preset)
        ti = fp8miner.arguments(["bench"])
        with patch("fp8miner.subprocess.check_output", return_value="throughput 1536\n"):
            fp8miner.resolve_device_preset(ti)
            self.assertEqual(ti.strip_rows, fp8miner.FAST_STRIP_ROWS)
            for preset in ("eco", "speed", "eco-k4", "eco-k3", "eco-k2", "eco-810", "stock-k6", "testnet2-eco"):
                wide = fp8miner.arguments(["bench", "--preset", preset])
                fp8miner.resolve_device_preset(wide)
                self.assertEqual(wide.preset, preset)
        self.assertEqual((ti.preset, ti.m, ti.n, ti.k), ("throughput", *FAST_GEOMETRY[:3]))

    def test_standard_only_profiles_and_board_cap_diagnostics(self):
        for command in (["bench"], ["mine", "--socket", "unused"]):
            with patch("fp8miner.subprocess.check_output", return_value="testnet2 1536"):
                args = fp8miner.arguments([*command, "--preset", "testnet2"])
                fp8miner.resolve_device_preset(args)
                self.assertEqual((args.preset, args.strip_rows), ("testnet2", 1536))
        for raw in ("", "testnet2", "testnet2 13", "other 1536", "testnet2 16384"):
            with self.subTest(raw=raw), patch("fp8miner.subprocess.check_output", return_value=raw):
                with self.assertRaises(ValueError):
                    fp8miner.resolve_device_preset(fp8miner.arguments(["bench"]))
        failure = subprocess.CalledProcessError(78, ["scanner"])
        with patch("fp8miner.subprocess.check_output", side_effect=failure):
            with self.assertRaisesRegex(fp8miner.UnsupportedPreset, "250 W"):
                fp8miner.resolve_device_preset(fp8miner.arguments(["bench"]))

    def test_public_geometry_and_dense_controls(self):
        for command, flags, shape in (
                    ("bench", [], FAST_GEOMETRY),
                    ("bench", ["--preset", "testnet2"], TESTNET2_GEOMETRY),
                    ("mine", ["--socket", "gateway.sock"], TESTNET2_GEOMETRY),
                    ("mine", ["--socket", "gateway.sock", "--preset", "throughput"], FAST_GEOMETRY)):
            with self.subTest(command=command, flags=flags):
                args = fp8miner.arguments([command, *flags])
                self.assertEqual((args.m, args.n, args.k, *map(int, args.tile.split("x"))), shape)
                validate_stream_request(args)
                self.assertEqual(streamed_variant(args, shape), args.variant)
                header, chain = synthetic_headers(0x18010000)
                plan = Plan(shape, bytes(range(32)), header, tuple(chain))
                self.assertEqual(Plan.decode(plan.encode()), plan)
        self.assertEqual(TESTNET2_GEOMETRY, (131072, 131072, 16384, 16, 32))
        self.assertEqual(FAST_GEOMETRY, (1044480, 540672, 13312, 16, 32))

    def test_benchmark_uses_the_selected_shape_for_work_and_warmup(self):
        for preset, shape in (("throughput", FAST_GEOMETRY), ("testnet2", TESTNET2_GEOMETRY)):
            for quick in (False, True):
                with self.subTest(preset=preset, quick=quick):
                    args = fp8miner.arguments(["bench", "--preset", preset, "--jobs", "1"])
                    args.quick = quick
                    with patch.object(fp8miner.secrets, "token_bytes", side_effect=[bytes(32), bytes(range(32))]), \
                            patch.object(fp8miner, "scanner_session", return_value=nullcontext()), \
                            patch.object(fp8miner, "scan_plan", return_value=(None, 0, None)) as scan:
                        result = fp8miner.benchmark(args)
                    dims = (STREAM_ROWS, STREAM_COLS, *shape[2:]) if quick else shape
                    warm = (min(339968, dims[0]), *dims[1:])
                    self.assertEqual([call.args[0].dims for call in scan.call_args_list], [warm, dims])
                    self.assertNotEqual(scan.call_args_list[0].args[0].seed, scan.call_args_list[1].args[0].seed)
                    self.assertEqual(result["dense_macs"], dims[0]*dims[1]*dims[2])
                    self.assertEqual((result["preset"], result["geometry"]), (preset, dims))

    def test_submission_receipt_requires_the_gateway_ack(self):
        from gateway_miner import Job, mine_once
        header, ancestors = synthetic_headers(0x18010000)
        job = Job(header, 0x10000 << (8*(0x18-3)), tuple(ancestors))
        raw = b"synthetic verified payload for a transport test"
        def candidate(prep, args, directory, worker):
            self.assertEqual((prep.m, prep.n, prep.k, prep.tile), (131072, 131072, 16384, "16x32"))
            directory.mkdir()
            (directory / "proof.bin").write_bytes(raw)
            return dict(status="plain_verified", plain="proof.bin", proof_sha256=hashlib.sha256(raw).hexdigest(),
                        proof_bytes=len(raw), tickets=(prep.m//16)*(prep.n//32), hits_checked=1, threshold_hits=1,
                        cpu_recomputed_roots=False, streamed_b=False, streamed_a=True, covered_windows=256,
                        dense_macs=prep.m*prep.n*prep.k, scan_wall_s=1, scan_equivalent_th_s=0)
        miner = SimpleNamespace(native_attempt=candidate, check_headers=check_headers)
        for reply, status in (("submitted", "gateway_queued"), ("accepted", "submission_unconfirmed"),
                              (None, "submission_unconfirmed")):
            with self.subTest(reply=reply), tempfile.TemporaryDirectory() as stage:
                args = fp8miner.arguments(["mine", "--socket", "unused.sock", "--work-dir", stage])
                rpc = Mock()
                rpc.call.side_effect = (job.to_wire(), reply)
                result = mine_once(args, rpc, miner, job, 1)
                self.assertEqual([call.args[0] for call in rpc.call.call_args_list],
                                 ["getMiningInfo", "submitPlainProof"])
                self.assertEqual(result["status"], status)
                self.assertEqual(result["node_acceptance"], "unconfirmed")
                receipt = json.loads((Path(result["proof_dir"]) / "receipt.json").read_text())
                self.assertEqual(receipt, result)

    def test_fp8_inputs_and_rank32_match_the_independent_cpu_reference_at_both_depths(self):
        import numpy as np
        import fast_prepare
        import host_math
        for side, depth in enumerate((FAST_GEOMETRY[2], TESTNET2_GEOMETRY[2])):
            with self.subTest(depth=depth):
                codes = ((np.arange(2 * depth).reshape(2, depth) * 17) % 255 - 127).astype(np.int8)
                seed_e, seed_b = bytes(range(32)), bytes(reversed(range(32)))
                e = host_math.noise_lines(seed_e, side, 0, range(2))
                f = host_math.noise_lines(seed_b, side, 1, range(depth))
                reference = host_math.b200_mm(e, f)
                actual = fast_prepare.noise_mm(e, f)
                np.testing.assert_array_equal(actual.view(np.uint32), reference.view(np.uint32))
                expected, _, _ = host_math.mix_codes(codes, reference, *host_math.unit_scale_norms(codes))
                np.testing.assert_array_equal(host_math.prepare_operand(codes, side, seed_e, seed_b), expected)

    def test_cli_and_controls_work_without_site_packages(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            "import fp8miner, native_scan; "
            "args=fp8miner.arguments(['bench','--quick']); "
            "h,chain=native_scan.synthetic_headers(0x18010000); "
            "p=native_scan.Plan(fp8miner.FAST_GEOMETRY, bytes(range(32)), h, tuple(chain)); "
            "assert args.fast_profile and native_scan.Plan.decode(p.encode()) == p"
        )
        subprocess.run([sys.executable,"-S","-B","-c",code],cwd=root,check=True)

    def test_short_protocol_hashes_match_independent_blake3(self):
        import blake3
        key = bytes(range(32))
        with patch.object(lottery, "_native_blake3", None):
            for size in (0,1,32,63,64,65,76,83,108,127,128,129,1023,1024):
                data = bytes(i % 251 for i in range(size))
                with self.subTest(size=size):
                    self.assertEqual(lottery.small_digest(data), blake3.blake3(data).digest())
                    self.assertEqual(lottery.small_digest(data,key), blake3.blake3(data,key=key).digest())
            with self.assertRaises(ValueError):
                lottery.small_digest(bytes(1025))

    def test_preset_affects_only_the_child(self):
        args = fp8miner.arguments(["mine","--socket","gateway.sock"])
        with patch.dict(os.environ, {"PEARL_ROW_STRIP":"256"}):
            child = scanner_environment(args)
            self.assertEqual({k:child[k] for k in FAST_SETTINGS}, FAST_SETTINGS)
            self.assertEqual(os.environ["PEARL_ROW_STRIP"], "256")
        self.assertEqual(args.attempts, 0)

    def test_default_console_keeps_job_and_proof_details_local(self):
        from gateway_miner import progress
        receipt = dict(status="gateway_queued",attempt=1,tickets=42,proof_dir="example",
                       header_sha256="header",proof_sha256="proof",error="gateway detail")
        self.assertEqual(progress(receipt,True),dict(status="gateway_queued",attempt=1,tickets=42))
        self.assertEqual(progress(receipt,False),receipt)

    def test_default_errors_do_not_copy_gateway_or_subprocess_details(self):
        from gateway_miner import RpcError
        marker = "private-diagnostic-example"
        errors = (RpcError({"code":-1,"message":marker}),
                  subprocess.CalledProcessError(2,["prover",marker],stderr=marker),
                  FileNotFoundError(marker), RuntimeError(marker), Exception(marker))
        for error in errors:
            with self.subTest(kind=type(error).__name__), patch.object(fp8miner,"main",side_effect=error):
                stream=io.StringIO()
                with redirect_stderr(stream):
                    self.assertEqual(fp8miner.cli([]),1)
                self.assertTrue(stream.getvalue().startswith("error: "))
                self.assertNotIn(marker,stream.getvalue())

    def test_public_parser_hides_invalid_arguments_and_preserves_help(self):
        marker = "synthetic-user-argument"
        error = "error: invalid arguments. Use --help for usage.\n"
        for argv in ([marker], ["bench", "--jobs", marker], ["mine", "--socket", "unused.sock", "--" + marker]):
            with self.subTest(argv=argv):
                stream = io.StringIO()
                with redirect_stderr(stream), self.assertRaises(SystemExit) as failure:
                    fp8miner.cli(argv)
                self.assertEqual(failure.exception.code, 2)
                self.assertEqual(stream.getvalue(), error)
        script = Path(fp8miner.__file__)
        invalid = subprocess.run([sys.executable, "-B", str(script), "bench", "--" + marker],
                                 capture_output=True, text=True)
        self.assertEqual((invalid.returncode, invalid.stdout, invalid.stderr), (2, "", error))
        result = subprocess.run([sys.executable, "-B", str(script), "mine", "--help"], capture_output=True, text=True)
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertIn("--preset {throughput,testnet2,eco,speed,eco-k4,eco-k3,eco-k2,eco-810,eco-l2b,eco-l2b-k2,eco-l2b-k15,eco-l2b-k1,eco-l2b-224,eco-l2b-k2-224,stock-k6,testnet2-eco}", result.stdout)

    def test_right_resident_edge_coverage_and_fold_fallback(self):
        for dims, strips, launches, windows in (
                ((4096, 16384, *FAST_GEOMETRY[2:]), 3, 6, 1),
                (TESTNET2_GEOMETRY, 86, 172, 256),
                (FAST_GEOMETRY, 680, 680, 8415)):
            with self.subTest(dims=dims):
                self.check_right_resident_receipt(dims, strips, launches, windows)

    def test_standard_5060_row_strip_controls(self):
        for strip in (1024, 1536, 2048, 3072, 4096):
            with self.subTest(strip=strip):
                count = (TESTNET2_GEOMETRY[0]+strip-1)//strip
                self.check_right_resident_receipt(TESTNET2_GEOMETRY, count, 2*count, 256, strip)
        for invalid in (0, True, 255, 500, 8448):
            args = fp8miner.arguments(["bench", "--preset", "testnet2"])
            args.strip_rows = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                scanner_environment(args)

    def check_right_resident_receipt(self, dims, strips, launches, windows, strip=1536):
        m,n,k,h,w = dims
        args = fp8miner.arguments(["bench","--quick"])
        header, chain = synthetic_headers(0x18010000)
        plan = Plan((m,n,k,h,w), bytes(range(32)), header, tuple(chain))
        args.strip_rows = strip
        self.assertEqual(scanner_environment(args)["PEARL_ROW_STRIP"], str(strip))
        macs=m*n*k; folds=(strip//h)*(n//w)*16*4
        arena=n*k+strip*k+folds
        row=dict(mode="native_job",m=m,n=n,k=k,tile_h=h,tile_w=w,variant=args.variant,
                 streamed_a=True,streamed_b=False,resident_operands=False,resident_operand="B",
                 sparse_filter=True,tiles=(m//h)*(n//w),threshold_hits=0,deferred_filter=True,
                 rows_per_pass=4096,cols_per_pass=16384,k_per_pass=k,row_pitch_bytes=k,passes=windows,
                 overlapped_fold=False,coalesced_fold=False,gemm_includes_fold=True,
                 scan_wall_s=2.,generate_commit_s=.1,noise_quantize_s=.2,kernel_tmac_s=macs/1e12,
                 scan_equivalent_th_s=macs/2e12,gemm_ms=1000.,fold_ms=0.,regenerate_b_s=0.,ticket_wall_s=.1,
                 computed_output_cells=m*n,physical_a_strip_rows=strip,physical_a_strips=strips,
                 physical_matrix_kernel_launches=launches,B_reuse_grid_N=1,A_streamed_value_leaves=True,
                 resident_A_segment=128,resident_B_segment=256,requested_native_fold="paired",
                 actual_native_fold="canonical",fold_domain_rows=m+n,fused_stream_calls=windows,
                 raw_product_buffer_bytes=0,cublaslt_calls=0,cublaslt_attempts=0,cublaslt_fallback_calls=0,
                 cutlass_fallback_calls=0,native_fallback_calls=0,cublaslt_workspace_bytes=0,
                 fold_buffer_bytes=folds,rect_fold_kernel="fused",arena_bytes=arena,
                 job_scratch_bytes=128,filter_counter_bytes=256,explicit_gpu_bytes=arena+384)
        check_native_report(row,plan,args,0)
        for field,value in (("physical_matrix_kernel_launches",3),("streamed_b",True),
                            ("computed_output_cells",m*n-1),("requested_native_fold","canonical"),
                            ("explicit_gpu_bytes",arena),("threshold_hits",False)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_native_report({**row,field:value},plan,args,0)

    def test_v030_wide_presets_environments_and_reports(self):
        cases = (
            ("eco", ECO_GEOMETRY, "eco-k6", "s3", 3584, 286, 3000),
            ("speed", ECO_GEOMETRY, "eco-k6", "s3-zb", 3584, 286, 3000),
            ("eco-k4", ECO_K4_GEOMETRY, "k40-r133-e19", "s2-zb", 6144, 250, 4500),
            ("eco-k3", ECO_K3_GEOMETRY, "eco-k3", "s3", 8192, 130, 3120),
            ("eco-k2", ECO_K2_GEOMETRY, "eco-k2", "s2", 12288, 120, 4320),
            ("eco-810", ECO_K3_GEOMETRY, "eco-k3", "s3", 8192, 130, 3120),
            ("stock-k6", ECO_GEOMETRY, "stock", "s3", 3584, 286, 3000),
            ("testnet2-eco", TESTNET2_ECO_GEOMETRY, "eco-k6", "s3", 3584, 37, 96),
        )
        header, chain = synthetic_headers(0x18010000)
        for preset, shape, mode, kernel, strip, strips, windows in cases:
            with self.subTest(preset=preset):
                args = fp8miner.arguments(["bench", "--preset", preset])
                self.assertEqual((args.m, args.n, args.k, *map(int, args.tile.split("x"))), shape)
                self.assertEqual(args.cols_per_pass, WIDE_STREAM_COLS)
                self.assertEqual(preset_cols(shape), WIDE_STREAM_COLS)
                self.assertEqual(preset_strip(args, shape), strip)
                self.assertEqual(preset_operand_mode(args), mode)
                validate_stream_request(args)
                env = scanner_environment(args)
                self.assertEqual(env["PEARL_OPERAND_MODE"], mode)
                self.assertEqual(env["PEARL_WIDE_KERNEL"], kernel)
                self.assertEqual(env["PEARL_ROW_STRIP"], str(strip))
                self.assertEqual(env["PEARL_PROOF_CHECKPOINTS"], "0")
                mine_args = fp8miner.arguments(["mine", "--socket", "unused.sock", "--preset", preset])
                self.assertEqual(scanner_environment(mine_args)["PEARL_PROOF_CHECKPOINTS"], "1")
                m, n, k, h, w = shape
                plan = Plan(shape, bytes(range(32)), header, tuple(chain))
                self.assertEqual(Plan.decode(plan.encode()), plan)
                macs = m * n * k
                folds = (strip // h) * (n // w) * 16 * 4
                arena = n * k + strip * k + folds
                row = dict(mode="native_job", m=m, n=n, k=k, tile_h=h, tile_w=w, variant=args.variant,
                           streamed_a=True, streamed_b=False, resident_operands=False, resident_operand="B",
                           sparse_filter=True, tiles=(m // h) * (n // w), threshold_hits=0, deferred_filter=True,
                           rows_per_pass=STREAM_ROWS, cols_per_pass=WIDE_STREAM_COLS, k_per_pass=k,
                           row_pitch_bytes=k, passes=windows, overlapped_fold=False, coalesced_fold=False,
                           gemm_includes_fold=True, scan_wall_s=2., generate_commit_s=.1, noise_quantize_s=.2,
                           kernel_tmac_s=macs / 1e12, scan_equivalent_th_s=macs / 2e12, gemm_ms=1000.,
                           fold_ms=0., regenerate_b_s=0., ticket_wall_s=.1, computed_output_cells=m * n,
                           physical_a_strip_rows=strip, physical_a_strips=strips,
                           physical_matrix_kernel_launches=strips, B_reuse_grid_N=1,
                           A_streamed_value_leaves=True, resident_A_segment=128, resident_B_segment=256,
                           requested_native_fold="paired", actual_native_fold="paired", fold_domain_rows=m + n,
                           fused_stream_calls=windows, raw_product_buffer_bytes=0, cublaslt_calls=0,
                           cublaslt_attempts=0, cublaslt_fallback_calls=0, cutlass_fallback_calls=0,
                           native_fallback_calls=0, cublaslt_workspace_bytes=0, fold_buffer_bytes=folds,
                           rect_fold_kernel="fused", arena_bytes=arena, job_scratch_bytes=128,
                           filter_counter_bytes=256, explicit_gpu_bytes=arena + 384)
                check_native_report(row, plan, args, 0)

    def test_v040_eco_l2b_preset_environment_report_and_quick(self):
        args = fp8miner.arguments(["bench", "--preset", "eco-l2b"])
        m, n, k, h, w = ECO_L2B_GEOMETRY
        self.assertEqual((args.m, args.n, args.k, *map(int, args.tile.split("x"))), ECO_L2B_GEOMETRY)
        self.assertEqual(args.cols_per_pass, L2B_STREAM_COLS)
        self.assertEqual(preset_cols(ECO_L2B_GEOMETRY, "eco-l2b"), L2B_STREAM_COLS)
        self.assertEqual(preset_cols(ECO_L2B_GEOMETRY), L2B_STREAM_COLS)
        self.assertTrue(preset_is_l2b(args))
        self.assertEqual(preset_operand_mode(args), "k38-saw5-b4-revP3")
        validate_stream_request(args)
        env = scanner_environment(args)
        self.assertEqual(env["PEARL_OPERAND_MODE"], "k38-saw5-b4-revP3")
        self.assertEqual(env["PEARL_L2B_GM"], "3")
        self.assertEqual(env["PEARL_L2B_SWZ"], "3")
        self.assertEqual(env["PEARL_WIDE_KERNEL"], "s2-zb")
        self.assertEqual(env["PEARL_L2B_FUSED"], "6912")
        self.assertEqual(env["PEARL_L2B_RING"], "2")
        self.assertEqual(env["PEARL_PROOF_CHECKPOINTS"], "0")
        pool_args = fp8miner.arguments(["pool", "--preset", "eco-l2b", "--url", "stratum+tcp://127.0.0.1:3333", "--wallet", "addr"])
        self.assertEqual(scanner_environment(pool_args)["PEARL_PROOF_CHECKPOINTS"], "1")
        header, chain = synthetic_headers(0x18010000)
        plan = Plan(ECO_L2B_GEOMETRY, bytes(range(32)), header, tuple(chain))
        windows = (m // STREAM_ROWS) * (n // L2B_STREAM_COLS)
        macs = m * n * k
        arena = 6912 * k + 3 * 256 * k
        row = dict(mode="native_job", m=m, n=n, k=k, tile_h=h, tile_w=w, variant=args.variant,
                   streamed_a=True, streamed_b=False, resident_operands=False, resident_operand="B-L2-fused",
                   sparse_filter=True, tiles=(m // h) * (n // w), threshold_hits=0, deferred_filter=True,
                   rows_per_pass=STREAM_ROWS, cols_per_pass=L2B_STREAM_COLS, k_per_pass=k,
                   row_pitch_bytes=k, passes=windows, overlapped_fold=False, coalesced_fold=False,
                   gemm_includes_fold=True, l2b_panel_n=6912, l2b_gm_step=1, l2b_ring_slots=3,
                   l2b_panels=n // 6912, scan_wall_s=2., generate_commit_s=.01, noise_quantize_s=.01,
                   kernel_tmac_s=macs / 1e12, scan_equivalent_th_s=macs / 2e12, gemm_ms=1000.,
                   fold_ms=0., regenerate_b_s=0., ticket_wall_s=.01, computed_output_cells=m * n,
                   physical_matrix_kernel_launches=n // 6912, requested_native_fold="paired",
                   actual_native_fold="paired", fused_stream_calls=windows, raw_product_buffer_bytes=0,
                   cublaslt_calls=0, cublaslt_attempts=0, cublaslt_fallback_calls=0,
                   cutlass_fallback_calls=0, native_fallback_calls=0, cublaslt_workspace_bytes=0,
                   fold_buffer_bytes=0, rect_fold_kernel="fused", arena_bytes=arena,
                   job_scratch_bytes=128, filter_counter_bytes=256, explicit_gpu_bytes=arena + 384)
        check_native_report(row, plan, args, 0)
        for bad_field, bad_val in (("resident_operand", "B"), ("l2b_panels", 1), ("l2b_ring_slots", 5),
                                   ("fold_buffer_bytes", 64), ("arena_bytes", 1024),
                                   ("physical_matrix_kernel_launches", 1)):
            with self.subTest(bad_field=bad_field), self.assertRaises(ValueError):
                check_native_report({**row, bad_field: bad_val}, plan, args, 0)
        # Non-L2B preset must reject a B-L2-fused report.
        non_l2b = fp8miner.arguments(["bench", "--preset", "eco-k3"])
        self.assertFalse(preset_is_l2b(non_l2b))
        with self.assertRaises(ValueError):
            check_native_report(row, plan, non_l2b, 0)
        # Quick benchmark uses single 4096x6912 macro-panel; normal warm uses 16384x6912.
        qargs = fp8miner.arguments(["bench", "--preset", "eco-l2b", "--jobs", "1", "--quick"])
        with patch.object(fp8miner, "scanner_session", return_value=nullcontext()), \
                patch.object(fp8miner, "scan_plan", return_value=(None, 0, None)) as scan:
            fp8miner.benchmark(qargs)
        self.assertEqual([c.args[0].dims for c in scan.call_args_list], [(STREAM_ROWS, L2B_STREAM_COLS, 3840, 16, 96)] * 2)
        with patch.object(fp8miner, "scanner_session", return_value=nullcontext()), \
                patch.object(fp8miner, "scan_plan", return_value=(None, 0, None)) as scan:
            fp8miner.benchmark(fp8miner.arguments(["bench", "--preset", "eco-l2b", "--jobs", "1"]))
        self.assertEqual([c.args[0].dims for c in scan.call_args_list],
                         [(16384, L2B_STREAM_COLS, 3840, 16, 96), ECO_L2B_GEOMETRY])

    def test_v095_l2b_presets_and_perm16_operands(self):
        import numpy as np
        from native_job import analytic_row_bytes, analytic_slice, expected_roots
        header, chain = synthetic_headers(0x18010000, nonce=9)
        for preset, shape, cols, mode, ring in (
                ("eco-l2b-k2", ECO_L2B_K2_GEOMETRY, L2B_K2_STREAM_COLS, "k20-BLK148-AP", 2),
                ("eco-l2b-k15", ECO_L2B_K15_GEOMETRY, L2B_K2_STREAM_COLS, "k15-pm-e18", 3),
                ("eco-l2b-k1", ECO_L2B_K1_GEOMETRY, L2B_K1_STREAM_COLS, "k10-pm-e18", 3)):
            with self.subTest(preset=preset):
                args = fp8miner.arguments(["bench", "--preset", preset])
                self.assertEqual((args.m, args.n, args.k, *map(int, args.tile.split("x"))), shape)
                self.assertEqual(args.cols_per_pass, cols)
                self.assertEqual(preset_cols(shape, preset), cols)
                self.assertEqual(preset_cols(shape), cols)
                self.assertTrue(preset_is_l2b(args))
                self.assertEqual(preset_operand_mode(args), mode)
                validate_stream_request(args)
                env = scanner_environment(args)
                self.assertEqual(env["PEARL_OPERAND_MODE"], mode)
                self.assertEqual(env["PEARL_L2B_FUSED"], str(cols))
                self.assertEqual(env["PEARL_L2B_RING"], str(ring))
                m, n, k, h, w = shape
                plan = Plan(shape, bytes(range(32)), header, tuple(chain))
                windows = (m // STREAM_ROWS) * (n // cols)
                macs = m * n * k
                arena = cols * k + ring * 256 * k
                row = dict(mode="native_job", m=m, n=n, k=k, tile_h=h, tile_w=w, variant=args.variant,
                           streamed_a=True, streamed_b=False, resident_operands=False, resident_operand="B-L2-fused",
                           sparse_filter=True, tiles=(m // h) * (n // w), threshold_hits=0, deferred_filter=True,
                           rows_per_pass=STREAM_ROWS, cols_per_pass=cols, k_per_pass=k, row_pitch_bytes=k,
                           passes=windows, overlapped_fold=False, coalesced_fold=False, gemm_includes_fold=True,
                           l2b_panel_n=cols, l2b_gm_step=1, l2b_ring_slots=ring, l2b_panels=n // cols,
                           scan_wall_s=2., generate_commit_s=.01, noise_quantize_s=.01,
                           kernel_tmac_s=macs / 1e12, scan_equivalent_th_s=macs / 2e12, gemm_ms=1000.,
                           fold_ms=0., regenerate_b_s=0., ticket_wall_s=.01, computed_output_cells=m * n,
                           physical_matrix_kernel_launches=n // cols, requested_native_fold="paired",
                           actual_native_fold="paired", fused_stream_calls=windows, raw_product_buffer_bytes=0,
                           cublaslt_calls=0, cublaslt_attempts=0, cublaslt_fallback_calls=0,
                           cutlass_fallback_calls=0, native_fallback_calls=0, cublaslt_workspace_bytes=0,
                           fold_buffer_bytes=0, rect_fold_kernel="fused", arena_bytes=arena,
                           job_scratch_bytes=128, filter_counter_bytes=256, explicit_gpu_bytes=arena + 384)
                check_native_report(row, plan, args, 0)

        seed_zero = bytes(32)
        seed_a = bytes((i * 53 + 7) & 0xff for i in range(32))
        seed_b = bytes([seed_a[0] ^ 1, *seed_a[1:]])
        for mode, period, spk in (
                ("k10-pm-e18", 1024, 120),
                ("k15-pm-e18", 1536, 123),
                ("k20-pm-e18", 2048, 119),
                ("k20-ap-e19", 2048, 122),
                ("k30-pm-e19", 3072, 123),
                ("k38-pm-e19", 3840, 123),
                ("k40-pm-e19", 4096, 123),
                ("k20-AP-b3-revP2", 2048, 91),
                ("k38-saw5-b4-revP3", 3840, 119)):
            with self.subTest(mode=mode):
                ra0 = analytic_row_bytes(mode, b"A", seed=seed_zero)
                rb0 = analytic_row_bytes(mode, b"B", seed=seed_zero)
                self.assertEqual((len(ra0), len(rb0)), (period, period))
                l2_0 = int(np.sum(ra0.astype(np.int64) ** 2))
                self.assertEqual(int(np.sum(rb0.astype(np.int64) ** 2)), l2_0)
                self.assertEqual(int(np.max(np.abs(ra0.astype(np.int16)))), spk)
                self.assertEqual(int(np.max(np.abs(rb0.astype(np.int16)))), spk)
                for seed in (seed_a, seed_b):
                    ra = analytic_row_bytes(mode, b"A", seed=seed)
                    rb = analytic_row_bytes(mode, b"B", seed=seed)
                    self.assertTrue(np.array_equal(ra[:period - 256], ra0[:period - 256]))
                    self.assertTrue(np.array_equal(rb[:period - 256], rb0[:period - 256]))
                    self.assertEqual(int(np.sum(ra.astype(np.int64) ** 2)), l2_0)
                    self.assertEqual(int(np.sum(rb.astype(np.int64) ** 2)), l2_0)
                    self.assertEqual(int(np.max(np.abs(ra.astype(np.int16)))), spk)
                    self.assertEqual(int(np.max(np.abs(rb.astype(np.int16)))), spk)
                for byte_idx in range(32):
                    for nibble in (0, 1):
                        flipped = bytearray(seed_zero)
                        flipped[byte_idx] = 0x10 if nibble else 0x01
                        seg = period - 256 + (byte_idx * 2 + nibble) * 4
                        ra_f = analytic_row_bytes(mode, b"A", seed=bytes(flipped))
                        rb_f = analytic_row_bytes(mode, b"B", seed=bytes(flipped))
                        self.assertFalse(np.array_equal(ra_f[seg:seg + 4], ra0[seg:seg + 4]))
                        self.assertFalse(np.array_equal(rb_f[seg:seg + 4], rb0[seg:seg + 4]))
                doubled = analytic_row_bytes(mode, b"B", seed=seed_a).tobytes() * 2
                self.assertEqual(analytic_slice(mode, b"B", period - 19, 96, seed=seed_a),
                                 doubled[period - 19:period + 77])
                roots1, _ = expected_roots(Plan((16, 96, period, 16, 96), seed_a, header, tuple(chain)), operand_mode=mode)
                roots2, _ = expected_roots(Plan((16, 96, period, 16, 96), seed_b, header, tuple(chain)), operand_mode=mode)
                for idx in range(4):
                    self.assertNotEqual(roots1[idx], roots2[idx])

    def test_v098_224_presets_environments_and_reports(self):
        header, chain = synthetic_headers(0x18010000, nonce=12)
        for preset, shape, cols, mode, wk, exp_gm in (
                ("eco-l2b-224", ECO_L2B_224_GEOMETRY, L2B_224_STREAM_COLS, "k38-saw5-b4-revP3", "s3-zb", "6"),
                ("eco-l2b-k2-224", ECO_L2B_K2_224_GEOMETRY, L2B_K2_224_STREAM_COLS, "k20-BLK148-AP", "s2-zb", "6")):
            with self.subTest(preset=preset):
                args = fp8miner.arguments(["bench", "--preset", preset])
                self.assertEqual((args.m, args.n, args.k, *map(int, args.tile.split("x"))), shape)
                self.assertEqual(args.cols_per_pass, cols)
                self.assertEqual(preset_cols(shape, preset), cols)
                self.assertTrue(preset_is_l2b(args))
                self.assertEqual(preset_operand_mode(args), mode)
                validate_stream_request(args)
                env = scanner_environment(args)
                self.assertEqual(env["PEARL_OPERAND_MODE"], mode)
                self.assertEqual(env["PEARL_WIDE_KERNEL"], wk)
                self.assertEqual(env["PEARL_L2B_FUSED"], str(cols))
                self.assertEqual(env["PEARL_L2B_GM"], exp_gm)
                self.assertEqual(env["PEARL_L2B_RING"], "1")
                self.assertEqual(env["PEARL_L2B_SWZ"], "4")
                m, n, k, h, w = shape
                plan = Plan(shape, bytes(range(32)), header, tuple(chain))
                self.assertEqual(Plan.decode(plan.encode()), plan)
                qargs = fp8miner.arguments(["bench", "--preset", preset, "--jobs", "1", "--quick"])
                with patch.object(fp8miner, "scanner_session", return_value=nullcontext()), \
                        patch.object(fp8miner, "scan_plan", return_value=(None, 0, None)) as scan:
                    fp8miner.benchmark(qargs)
                self.assertEqual([c.args[0].dims for c in scan.call_args_list], [(12288, cols, k, 16, 112)] * 2)

    def test_analytic_benchmark_uses_distinct_headers_and_wide_quick(self):
        args = fp8miner.arguments(["bench", "--preset", "eco", "--jobs", "2", "--quick"])
        with patch.object(fp8miner, "scanner_session", return_value=nullcontext()), \
                patch.object(fp8miner, "scan_plan", return_value=(None, 0, None)) as scan:
            result = fp8miner.benchmark(args)
        plans = [call.args[0] for call in scan.call_args_list]
        self.assertEqual([p.dims for p in plans], [(STREAM_ROWS, WIDE_STREAM_COLS, 6144, 16, 96)] * 3)
        self.assertEqual(len({p.header for p in plans}), 3)
        self.assertEqual(result["dense_macs"], 2 * STREAM_ROWS * WIDE_STREAM_COLS * 6144)

    def test_analytic_row_bytes_and_cross_row_slice(self):
        import numpy as np
        from native_job import analytic_row_bytes, analytic_slice, expected_roots
        header, chain = synthetic_headers(0x18010000, nonce=7)
        seed_zero = bytes(32)
        seed_a = bytes((i * 37 + 11) & 0xff for i in range(32))
        seed_b = bytes([seed_a[0] ^ 1, *seed_a[1:]])
        for mode, period, n_pos, hi_blocks in (
                ("eco-k6", 6144, 6, 21),
                ("eco-k4", 4096, 6, 13),
                ("eco-k3", 3072, 5, 9),
                ("eco-k2", 2048, 5, 5)):
            pos_end = n_pos * 32
            ra0 = analytic_row_bytes(mode, b"A")
            rb0 = analytic_row_bytes(mode, b"B")
            self.assertTrue(np.array_equal(ra0, analytic_row_bytes(mode, b"A", seed=seed_zero)))
            self.assertTrue(np.array_equal(rb0, analytic_row_bytes(mode, b"B", seed=seed_zero)))
            self.assertEqual((len(ra0), len(rb0)), (period, period))
            self.assertEqual((int(ra0[0]), int(rb0[0]), int(ra0[32]), int(rb0[32])), (122, 14, 14, 122))
            self.assertTrue(np.all(ra0[1:pos_end] == 14))
            self.assertEqual(int(np.sum(rb0[pos_end:].astype(np.int32))), 0)
            expected_l2 = 122 * 122 + (hi_blocks * 32 - 1) * 14 * 14 + (period - hi_blocks * 32) * 4 * 4
            for seed in (seed_zero, seed_a, seed_b):
                ra = analytic_row_bytes(mode, b"A", seed=seed)
                rb = analytic_row_bytes(mode, b"B", seed=seed)
                self.assertTrue(np.array_equal(ra[:192], ra0[:192]))
                self.assertTrue(np.array_equal(rb[:192], rb0[:192]))
                self.assertTrue(np.array_equal(ra[448:], ra0[448:]))
                self.assertTrue(np.array_equal(rb[448:], rb0[448:]))
                self.assertEqual(int(np.sum(ra.astype(np.int64) ** 2)), expected_l2)
                self.assertEqual(int(np.sum(rb.astype(np.int64) ** 2)), expected_l2)
                self.assertEqual(int(np.max(np.abs(ra.astype(np.int16)))), 122)
                self.assertEqual(int(np.max(np.abs(rb.astype(np.int16)))), 122)
                self.assertTrue(np.array_equal(ra[192:].astype(np.int16) * rb[192:].astype(np.int16),
                                               ra0[192:].astype(np.int16) * rb0[192:].astype(np.int16)))
            for byte_idx in range(32):
                flipped = bytearray(seed_zero)
                flipped[byte_idx] = 0x80 if (byte_idx & 1) else 0x01
                col = 192 + byte_idx * 8 + (7 if (byte_idx & 1) else 0)
                self.assertEqual(int(analytic_row_bytes(mode, b"A", seed=bytes(flipped))[col]), -int(ra0[col]))
                self.assertEqual(int(analytic_row_bytes(mode, b"B", seed=bytes(flipped))[col]), -int(rb0[col]))
            with self.assertRaises(ValueError):
                analytic_row_bytes(mode, b"A", seed=b"\x01" * 31)
            doubled = analytic_row_bytes(mode, b"B", seed=seed_a).tobytes() * 2
            self.assertEqual(analytic_slice(mode, b"B", period - 17, 100, seed=seed_a), doubled[period - 17:period + 83])
            self.assertEqual(analytic_slice(mode, b"A", 190, 260, seed=seed_a),
                             analytic_row_bytes(mode, b"A", seed=seed_a).tobytes()[190:450])
            roots1, _ = expected_roots(Plan((16, 96, period, 16, 96), seed_a, header, tuple(chain)), operand_mode=mode)
            roots2, _ = expected_roots(Plan((16, 96, period, 16, 96), seed_b, header, tuple(chain)), operand_mode=mode)
            for idx in range(4):
                self.assertNotEqual(roots1[idx], roots2[idx])

    def test_analytic_gateway_mines_fresh_attempts_on_same_header(self):
        import gateway_miner
        h1, a1 = synthetic_headers(0x18010000, nonce=1)
        h2, a2 = synthetic_headers(0x18010000, nonce=2)
        target = 0x10000 << (8 * (0x18 - 3))
        j1 = gateway_miner.Job(h1, target, tuple(a1))
        j2 = gateway_miner.Job(h2, target, tuple(a2))
        args = fp8miner.arguments(["mine", "--socket", "unused.sock", "--preset", "eco", "--attempts", "3"])
        args.poll_seconds = 0.01
        seen = []
        def fake_mine(a, rpc, miner, job, attempt, worker):
            seen.append((attempt, job.header))
            return {"status": "no_difficulty_hit", "attempt": attempt, "tickets": 1, "hits_checked": 0}
        with patch.object(gateway_miner.Job, "fetch", side_effect=[j1, j1, j1]), \
                patch.object(gateway_miner, "mine_once", side_effect=fake_mine), \
                patch.object(gateway_miner.time, "sleep") as sleep_mock:
            rc = gateway_miner.run_jobs(args, Mock(), Mock(), None)
        self.assertEqual(rc, 2)
        self.assertEqual(seen, [(1, h1), (2, h1), (3, h1)])
        sleep_mock.assert_not_called()

        # Once a solution is queued for a header, continuous mode still waits for a new header.
        args_cont = fp8miner.arguments(["mine", "--socket", "unused.sock", "--preset", "eco", "--attempts", "0"])
        args_cont.poll_seconds = 0.01
        seen_cont = []
        def fake_mine_cont(a, rpc, miner, job, attempt, worker):
            seen_cont.append((attempt, job.header))
            return {"status": "gateway_queued" if attempt == 1 else "gateway_rpc_error",
                    "attempt": attempt, "tickets": 1, "hits_checked": 1}
        with patch.object(gateway_miner.Job, "fetch", side_effect=[j1, j1, j2]), \
                patch.object(gateway_miner, "mine_once", side_effect=fake_mine_cont), \
                patch.object(gateway_miner.time, "sleep") as sleep_mock:
            rc = gateway_miner.run_jobs(args_cont, Mock(), Mock(), None)
        self.assertEqual(rc, 1)
        self.assertEqual(seen_cont, [(1, h1), (2, h2)])
        sleep_mock.assert_called_once_with(0.01)


if __name__=="__main__":
    unittest.main()
