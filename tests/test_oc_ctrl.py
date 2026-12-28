"""Unit tests for opt-in NVIDIA RM clock/voltage controller (oc_ctrl.py)."""
from io import StringIO
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import fp8miner
import oc_ctrl


def _make_dinfo_dctrl(domains):
    """Build synthetic CLK_DOMAINS GET_INFO / GET_CONTROL blobs matching R610/R615 layout."""
    dinfo = bytearray(oc_ctrl._DINFO_SIZE)
    dctrl = bytearray(oc_ctrl._DCTRL_SIZE)
    mask = 0
    for idx, did, rmin, rmax in domains:
        mask |= 1 << idx
        bi = oc_ctrl._DINFO_HDR + idx * oc_ctrl._DINFO_STRIDE
        dinfo[bi] = oc_ctrl._CLK_DOMAIN_TYPE_35
        struct.pack_into("<I", dinfo, bi + 4, 1 << did)
        struct.pack_into("<h", dinfo, bi + 0x26, rmin)
        struct.pack_into("<i", dinfo, bi + 0x28, rmax)
        bc = oc_ctrl._DCTRL_HDR + idx * oc_ctrl._DCTRL_STRIDE
        struct.pack_into("<I", dctrl, bc, 0x1010)
    struct.pack_into("<II", dinfo, 0, 0xFF, mask)
    struct.pack_into("<II", dctrl, 0, 0xFF, mask)
    return bytes(dinfo), bytes(dctrl)


def _make_rinfo_rctrl(rel_type, raw_ratio=0xE660):
    rinfo = bytearray(oc_ctrl._RINFO_SIZE)
    rctrl = bytearray(oc_ctrl._RCTRL_SIZE)
    struct.pack_into("<II", rinfo, 0, 0xFF, 0x1)
    rinfo[oc_ctrl._RINFO_BASE] = rel_type
    rinfo[oc_ctrl._RINFO_BASE + 2] = 0  # GPC
    rinfo[oc_ctrl._RINFO_BASE + 3] = 1  # XBAR
    rinfo[oc_ctrl._RINFO_BASE + 4] = 1  # bidir
    rctrl[:oc_ctrl._RINFO_HDR] = rinfo[:oc_ctrl._RINFO_HDR]
    struct.pack_into("<I", rctrl, oc_ctrl._RCTRL_BASE + 8, raw_ratio)
    return bytes(rinfo), bytes(rctrl)


class _FakeRm:
    def __init__(self, *, dual_rail=False, rel_type=5):
        self.rail_mask = 0x3 if dual_rail else 0x1
        self.dinfo, self.dctrl = _make_dinfo_dctrl([
            (0, 0, -1000, 1000),  # GPC
            (1, 1, -1000, 1000),  # XBAR
            (2, 4, -1000, 3000),  # MCLK
            (3, 2, -1000, 1000),  # SYS
            (4, 20, -1000, 1000), # AUX20
            (5, 19, 0, 0),        # RO
        ])
        self.orig_dctrl = self.dctrl
        self.rinfo, self.rctrl = _make_rinfo_rctrl(rel_type)
        self.orig_rctrl = self.rctrl
        self.closed = False
        self.set_calls = 0

    def get_volt_rail_mask(self):
        return self.rail_mask

    def get_domains_info(self):
        return self.dinfo

    def get_domains_control(self, dom_mask):
        return self.dctrl

    def set_domains_control(self, payload):
        assert len(payload) == oc_ctrl._DCTRL_SIZE
        self.dctrl = bytes(payload)
        self.set_calls += 1

    def get_prop_rels(self):
        return self.rinfo, self.rctrl

    def set_prop_rels_control(self, payload):
        assert len(payload) == oc_ctrl._RCTRL_SIZE
        self.rctrl = bytes(payload)

    def close(self):
        self.closed = True


class OverclockValidationTests(unittest.TestCase):
    def test_xbar_ratio_bounds_and_precision(self):
        self.assertEqual(oc_ctrl.parse_xbar_ratio("0.05"), 0.05)
        self.assertEqual(oc_ctrl.parse_xbar_ratio("1.0000"), 1.0)
        self.assertEqual(oc_ctrl.parse_xbar_ratio("0.6255"), 0.6255)
        self.assertEqual(oc_ctrl.encode_u16_16(0.5), 32768)
        for bad in ("", "0.0499", "1.0001", "-0.5", "0.12345", "nan", "inf", "abc"):
            with self.assertRaises(ValueError):
                oc_ctrl.parse_xbar_ratio(bad)

    def test_integer_field_bounds(self):
        cfg = oc_ctrl.OverclockConfig(
            xbar_ratio=0.75,
            msvdd_vmin_mv=-500,
            xbar_clock_offset_mhz=-1500,
            vcore_offset_mv=-200,
            domain_volt_offset_mv=-250,
            sys_clock_offset_mhz=-1000,
            aux_clock_offset_mhz=-1000,
        )
        self.assertFalse(cfg.is_empty())
        self.assertTrue(oc_ctrl.OverclockConfig().is_empty())
        bad_cases = [
            dict(msvdd_vmin_mv=-501),
            dict(msvdd_vmin_mv=1),
            dict(xbar_clock_offset_mhz=-1501),
            dict(xbar_clock_offset_mhz=50),
            dict(vcore_offset_mv=-201),
            dict(vcore_offset_mv=5),
            dict(domain_volt_offset_mv=-251),
            dict(domain_volt_offset_mv=10),
            dict(vcore_offset_mv=True),
        ]
        for kw in bad_cases:
            with self.assertRaises(ValueError):
                oc_ctrl.OverclockConfig(**kw)

    def test_toml_loading_and_cli_override(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "oc.toml"
            p.write_text(
                "[overclock]\n"
                "xbar_ratio = 0.65\n"
                "msvdd_vmin_mv = -100\n"
                "xbar_clock_offset_mhz = -800\n"
                "vcore_offset_mv = -10\n"
                "domain_volt_offset_mv = -50\n",
                encoding="utf-8",
            )
            args = fp8miner.arguments([
                "bench", "--oc-config", str(p), "--xbar-clock-offset-mhz", "-600",
            ])
            self.assertEqual(args.overclock.xbar_ratio, 0.65)
            self.assertEqual(args.overclock.msvdd_vmin_mv, -100)
            self.assertEqual(args.overclock.xbar_clock_offset_mhz, -600)
            self.assertEqual(args.overclock.vcore_offset_mv, -10)
            self.assertEqual(args.overclock.domain_volt_offset_mv, -50)

            bad = Path(td) / "bad.toml"
            bad.write_text("[overclock]\nunknown_key = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                oc_ctrl.load_toml_overclock(bad)

    def test_oc_status_subcommand_parses(self):
        args = fp8miner.arguments(["oc-status"])
        self.assertEqual(args.command, "oc-status")

    def test_single_rail_apply_and_exact_restore(self):
        fake = _FakeRm(dual_rail=False, rel_type=5)
        log = StringIO()
        cfg = oc_ctrl.OverclockConfig(
            xbar_ratio=0.6,
            msvdd_vmin_mv=-50,
            xbar_clock_offset_mhz=-800,
            sys_clock_offset_mhz=-1000,
            aux_clock_offset_mhz=-1000,
            vcore_offset_mv=-10,
        )
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2400, "mem_mhz": 810, "gpc_vf_offset_mhz": 0}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake):
            with oc_ctrl.OverclockSession(cfg, log_stream=log):
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 16)[0], -10000)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 0x40 + 12)[0], -800000)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 12)[0], -1000000)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 4 * 0x40 + 12)[0], -1000000)
                self.assertEqual(fake.rctrl, fake.orig_rctrl)
        self.assertEqual(fake.dctrl, fake.orig_dctrl)
        self.assertTrue(fake.closed)
        text = log.getvalue()
        self.assertIn("--msvdd-vmin-mv skipped", text)
        self.assertIn("--xbar-ratio skipped", text)
        self.assertIn("restored original clock/voltage control block", text)

    def test_dual_rail_ratio_and_msvdd_domain_offset(self):
        fake = _FakeRm(dual_rail=True, rel_type=3)
        log = StringIO()
        cfg = oc_ctrl.OverclockConfig(xbar_ratio=0.625, domain_volt_offset_mv=-75)
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2745, "mem_mhz": 810, "gpc_vf_offset_mhz": 0}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 1, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake):
            with oc_ctrl.OverclockSession(cfg, log_stream=log):
                raw = struct.unpack_from("<I", fake.rctrl, oc_ctrl._RCTRL_BASE + 8)[0]
                self.assertEqual(raw, round(0.625 * 65536))
                # Dual rail writes rail index 1 (MSVDD) at +20 on non-GPC domains
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 0x40 + 20)[0], -75000)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 20)[0], 0)
        self.assertEqual(fake.rctrl, fake.orig_rctrl)
        self.assertEqual(fake.dctrl, fake.orig_dctrl)

    def test_out_of_driver_range_rejected_without_write(self):
        fake = _FakeRm(dual_rail=False, rel_type=5)
        cfg = oc_ctrl.OverclockConfig(xbar_clock_offset_mhz=-1200)
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value=None), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake):
            with self.assertRaises(oc_ctrl.OverclockError):
                with oc_ctrl.OverclockSession(cfg, log_stream=StringIO()):
                    pass
        self.assertEqual(fake.dctrl, fake.orig_dctrl)
        self.assertTrue(fake.closed)

    def test_fractional_mv_parsing_and_exact_uv_write(self):
        self.assertEqual(oc_ctrl.mv_to_uv(-7.5), -7500)
        self.assertEqual(oc_ctrl.mv_to_uv(-12.25), -12250)
        self.assertEqual(oc_ctrl.format_mv(-7.5), "-7.5mV")
        self.assertEqual(oc_ctrl.format_mv(-5.0), "-5mV")
        for bad in ("-7.1234", "-200.1", "0.5", "nan", "inf", ""):
            with self.assertRaises(ValueError):
                oc_ctrl.parse_mv_offset(bad, "vcore_offset_mv", -200, 0)
        args = fp8miner.arguments(["bench", "--vcore-offset-mv", "-7.5", "--domain-volt-offset-mv", "-12.25"])
        self.assertEqual(args.overclock.vcore_offset_mv, -7.5)
        self.assertEqual(args.overclock.domain_volt_offset_mv, -12.25)

        fake = _FakeRm(dual_rail=False, rel_type=5)
        log = StringIO()
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value=None), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake):
            with oc_ctrl.OverclockSession(args.overclock, log_stream=log):
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 16)[0], -7500)
        self.assertIn("vcore=-7.5mV", log.getvalue())
        self.assertEqual(fake.dctrl, fake.orig_dctrl)

    def test_driver_branch_policy_and_595_hang_guard(self):
        cases = [
            ("580.95.01", "unsupported", False, False),
            ("595.45.04", "unsafe_hang", False, False),
            ("610.50.00", "conservative", True, False),
            ("615.71.09", "full", True, True),
            ("620.12.01", "conservative", True, False),
            ("630.01.00", "unverified", False, False),
        ]
        for ver, status, allow_rm, allow_full in cases:
            pol = oc_ctrl.classify_driver_branch(oc_ctrl.parse_driver_version(f"NVRM version: NVIDIA {ver} Release"))
            self.assertEqual((pol.status, pol.allows_rm_write, pol.allows_full_undervolt), (status, allow_rm, allow_full))

        args_eco = fp8miner.arguments(["bench", "--eco-level", "sweet"])
        self.assertEqual(args_eco.preset, "eco-l2b-k2")
        log = StringIO()
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("595.45.04", (595, 45, 4))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value=None), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", side_effect=AssertionError("must not touch RM on 595.x")):
            with oc_ctrl.OverclockSession(args_eco.overclock, log_stream=log):
                pass
        self.assertIn("risks GPU hang", log.getvalue())

        args_raw = fp8miner.arguments(["bench", "--vcore-offset-mv", "-5"])
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("595.45.04", (595, 45, 4))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value=None), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", side_effect=AssertionError("must not touch RM on 595.x")):
            with self.assertRaises(oc_ctrl.OverclockError):
                with oc_ctrl.OverclockSession(args_raw.overclock, log_stream=StringIO()):
                    pass

    def test_eco_level_610_conservative_downgrade_and_615_guardrails(self):
        args = fp8miner.arguments(["bench", "--eco-level", "2"])
        self.assertEqual(args.overclock.eco_level, "sweet")
        self.assertEqual(args.preset, "eco-l2b-k2")
        fake = _FakeRm(dual_rail=False, rel_type=5)
        log = StringIO()
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("610.50.00", (610, 50, 0))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2400, "mem_mhz": 810, "gpc_vf_offset_mhz": 0}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake):
            with oc_ctrl.OverclockSession(args.overclock, log_stream=log):
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 16)[0], 0)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 0x40 + 12)[0], -600000)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 12)[0], -600000)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 16)[0], 0)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 4 * 0x40 + 12)[0], 0)
        self.assertIn("downgrades --eco-level sweet -> 1/mild", log.getvalue())

        args_crown = fp8miner.arguments(["bench", "--eco-level", "crown"])
        self.assertEqual(args_crown.preset, "eco-l2b")
        fake2 = _FakeRm(dual_rail=False, rel_type=5)
        log2 = StringIO()
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2745, "mem_mhz": 810, "gpc_vf_offset_mhz": 520}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake2):
            with oc_ctrl.OverclockSession(args_crown.overclock, log_stream=log2):
                self.assertEqual(struct.unpack_from("<i", fake2.dctrl, oc_ctrl._DCTRL_HDR + 16)[0], 0)
                self.assertEqual(struct.unpack_from("<i", fake2.dctrl, oc_ctrl._DCTRL_HDR + 0x40 + 12)[0], -870000)
                self.assertEqual(struct.unpack_from("<i", fake2.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 12)[0], -1000000)
                self.assertEqual(struct.unpack_from("<i", fake2.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 16)[0], 40000)
                self.assertEqual(struct.unpack_from("<i", fake2.dctrl, oc_ctrl._DCTRL_HDR + 4 * 0x40 + 12)[0], 0)
        self.assertIn("downgrading to 2/sweet", log2.getvalue())

        args_deep = fp8miner.arguments(["bench", "--eco-level", "deep", "--apply-clocks"])
        self.assertEqual(args_deep.preset, "eco-l2b-k2")
        self.assertEqual(args_deep.overclock.lock_core_mhz, 2580)
        self.assertEqual(args_deep.overclock.core_offset_mhz, 555)
        fake_deep = _FakeRm(dual_rail=False, rel_type=5)
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2580, "mem_mhz": 810, "gpc_vf_offset_mhz": 555}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake_deep):
            deep_rm_only = fp8miner.arguments(["bench", "--eco-level", "deep"]).overclock
            with oc_ctrl.OverclockSession(deep_rm_only, log_stream=StringIO()):
                self.assertEqual(struct.unpack_from("<i", fake_deep.dctrl, oc_ctrl._DCTRL_HDR + 16)[0], -2500)
                self.assertEqual(struct.unpack_from("<i", fake_deep.dctrl, oc_ctrl._DCTRL_HDR + 0x40 + 12)[0], -800000)
                self.assertEqual(struct.unpack_from("<i", fake_deep.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 12)[0], -1000000)
                self.assertEqual(struct.unpack_from("<i", fake_deep.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 16)[0], 25000)

        args_ext = fp8miner.arguments(["bench", "--eco-level", "5"])
        fake3 = _FakeRm(dual_rail=False, rel_type=5)
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 1725, "mem_mhz": 810, "gpc_vf_offset_mhz": 660}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake3):
            with oc_ctrl.OverclockSession(args_ext.overclock, log_stream=StringIO()):
                self.assertEqual(struct.unpack_from("<i", fake3.dctrl, oc_ctrl._DCTRL_HDR + 16)[0], -25000)
                self.assertEqual(struct.unpack_from("<i", fake3.dctrl, oc_ctrl._DCTRL_HDR + 0x40 + 12)[0], -295000)
                self.assertEqual(struct.unpack_from("<i", fake3.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 12)[0], -495000)
                self.assertEqual(struct.unpack_from("<i", fake3.dctrl, oc_ctrl._DCTRL_HDR + 4 * 0x40 + 12)[0], 0)

    def test_sys_volt_and_aux_volt_offsets_and_bounds(self):
        for bad in (dict(sys_volt_offset_mv=-1), dict(sys_volt_offset_mv=100.5),
                    dict(aux_volt_offset_mv=-0.5), dict(aux_volt_offset_mv=101)):
            with self.assertRaises(ValueError):
                oc_ctrl.OverclockConfig(**bad)
        args = fp8miner.arguments(["bench", "--sys-volt-offset-mv", "50", "--aux-volt-offset-mv", "25.5"])
        self.assertEqual(args.overclock.sys_volt_offset_mv, 50.0)
        self.assertEqual(args.overclock.aux_volt_offset_mv, 25.5)
        fake = _FakeRm(dual_rail=False, rel_type=5)
        log = StringIO()
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value=None), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake):
            with oc_ctrl.OverclockSession(args.overclock, log_stream=log):
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 3 * 0x40 + 16)[0], 50000)
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 4 * 0x40 + 16)[0], 25500)
        self.assertEqual(fake.dctrl, fake.orig_dctrl)
        self.assertIn("SYS.r0=+50mV", log.getvalue())
        self.assertIn("AUX20.r0=+25.5mV", log.getvalue())

    def test_eco_level_apply_clocks_order_override_and_device_arg(self):
        args = fp8miner.arguments([
            "pool", "--url", "stratum+tcp://127.0.0.1:3333", "--wallet", "w",
            "--device", "2", "--preset", "eco-k4", "--eco-level", "sweet",
            "--apply-clocks", "--vcore-offset-mv", "-7.5", "--core-offset-mhz", "500",
        ])
        self.assertEqual(args.device, 2)
        self.assertEqual(args.preset, "eco-k4")
        self.assertEqual(args.overclock.vcore_offset_mv, -7.5)
        self.assertEqual(args.overclock.core_offset_mhz, 500)
        self.assertEqual(args.overclock.lock_core_mhz, 2745)
        self.assertEqual(args.overclock.lock_mem_mhz, 810)

        events = []
        class _FakeNvml:
            def __init__(self, pci): events.append(("open", pci))
            def get_clocks_and_offset(self): return {"gpc_mhz": 2400, "mem_mhz": 810, "gpc_vf_offset_mhz": 100}
            def set_vf_offset(self, m): events.append(("vf", m))
            def reset_locked_gpu_clock(self): events.append(("rgc",))
            def set_locked_mem_clock(self, m): events.append(("lmc", m))
            def set_locked_gpu_clock(self, m): events.append(("lgc", m))
            def reset_locked_mem_clock(self): events.append(("rmc",))
            def close(self): events.append(("close",))

        fake_rm = _FakeRm(dual_rail=False, rel_type=5)
        orig_set_dctrl = fake_rm.set_domains_control
        def _tracked_set_dctrl(data):
            events.append(("rm_dctrl",))
            return orig_set_dctrl(data)
        fake_rm.set_domains_control = _tracked_set_dctrl
        log_buf = StringIO()
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2400, "mem_mhz": 810, "gpc_vf_offset_mhz": 100}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 5, 0), 2, "Mock")) as rmock, \
             mock.patch.object(oc_ctrl, "NvmlDevice", _FakeNvml), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake_rm), \
             mock.patch.object(oc_ctrl.time, "sleep", return_value=None):
            with oc_ctrl.OverclockSession(args.overclock, device=args.device, log_stream=log_buf):
                self.assertEqual(struct.unpack_from("<i", fake_rm.dctrl, oc_ctrl._DCTRL_HDR + 16)[0], -7500)
            rmock.assert_called_once_with(device=2)
        self.assertEqual(events[1:5], [("vf", 0), ("rgc",), ("lmc", 810), ("lgc", 2745)])
        # Safe restore order: zero VF offset BEFORE RM restore, then unlock clocks,
        # and NEVER reapply positive prior VF offset onto an unlocked GPU clock!
        self.assertEqual(events[-5:], [("vf", 0), ("rm_dctrl",), ("rgc",), ("rmc",), ("close",)])
        self.assertIn("kept GPC VF offset at 0 MHz (prior +100 MHz)", log_buf.getvalue())

    def test_restore_never_reapplies_vf_offset_after_mid_apply_clock_unlock(self):
        args = fp8miner.arguments(["bench", "--eco-level", "deep", "--apply-clocks"])
        events = []

        class _FailingNvml:
            def __init__(self, pci): events.append(("open", pci))
            def get_clocks_and_offset(self): return {"gpc_mhz": 2580, "mem_mhz": 810, "gpc_vf_offset_mhz": 480}
            def set_vf_offset(self, m): events.append(("vf", m))
            def reset_locked_gpu_clock(self): events.append(("rgc",))
            def set_locked_mem_clock(self, m): events.append(("lmc", m))
            def set_locked_gpu_clock(self, m):
                events.append(("lgc_fail", m))
                raise oc_ctrl.OverclockError("simulated lgc failure after clock unlock")
            def reset_locked_mem_clock(self): events.append(("rmc",))
            def close(self): events.append(("close",))

        fake_rm = _FakeRm(dual_rail=False, rel_type=5)
        log_buf = StringIO()
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2580, "mem_mhz": 810, "gpc_vf_offset_mhz": 480}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 0, "Mock")), \
             mock.patch.object(oc_ctrl, "NvmlDevice", _FailingNvml), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake_rm), \
             mock.patch.object(oc_ctrl.time, "sleep", return_value=None):
            with self.assertRaises(oc_ctrl.OverclockError):
                with oc_ctrl.OverclockSession(args.overclock, log_stream=log_buf):
                    pass
        self.assertNotIn(("vf", 480), events)
        self.assertEqual(fake_rm.dctrl, fake_rm.orig_dctrl)
        self.assertIn("kept GPC VF offset at 0 MHz (prior +480 MHz)", log_buf.getvalue())

    def test_raw_vcore_high_clock_pmu_vmin_guard(self):
        fake = _FakeRm(dual_rail=False, rel_type=5)
        cfg_bad = oc_ctrl.OverclockConfig(vcore_offset_mv=-12.25)
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2797, "mem_mhz": 810, "gpc_vf_offset_mhz": 499}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 2, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", side_effect=AssertionError("must block before RM write")):
            with self.assertRaises(oc_ctrl.OverclockError):
                with oc_ctrl.OverclockSession(cfg_bad, log_stream=StringIO()):
                    pass

        # Explicit vcore override on --eco-level is also guarded!
        args_bad = fp8miner.arguments(["bench", "--eco-level", "sweet", "--vcore-offset-mv", "-12.25"])
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2797, "mem_mhz": 810, "gpc_vf_offset_mhz": 499}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 2, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", side_effect=AssertionError("must block before RM write")):
            with self.assertRaises(oc_ctrl.OverclockError):
                with oc_ctrl.OverclockSession(args_bad.overclock, log_stream=StringIO()):
                    pass

        cfg_ok = oc_ctrl.OverclockConfig(vcore_offset_mv=-7.5)
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch.object(oc_ctrl.os, "geteuid", return_value=0, create=True), \
             mock.patch.object(oc_ctrl, "detect_driver_version", return_value=("615.71.09", (615, 71, 9))), \
             mock.patch.object(oc_ctrl, "query_nvml_state", return_value={"gpc_mhz": 2797, "mem_mhz": 810, "gpc_vf_offset_mhz": 499}), \
             mock.patch.object(oc_ctrl, "resolve_visible_gpu_proc", return_value=((0, 2, 0), 2, "Mock")), \
             mock.patch.object(oc_ctrl, "RmDevice", return_value=fake):
            with oc_ctrl.OverclockSession(cfg_ok, log_stream=StringIO()):
                self.assertEqual(struct.unpack_from("<i", fake.dctrl, oc_ctrl._DCTRL_HDR + 16)[0], -7500)


if __name__ == "__main__":
    unittest.main()
