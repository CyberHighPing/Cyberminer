"""Unit tests for non-root GPU telemetry (NVML + NVAPI GDDR7 T_mem + RM Vcore) and RateDisplay formatting."""
import io
import json
import struct
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import fp8miner
from gpu_telemetry import (
    TelemetrySnapshot,
    decode_throttle_reasons,
    format_status_suffix,
    parse_nvapi_therm_channels,
    parse_nvapi_therm_status,
)
from hashrate import RateDisplay


def _make_nvapi_info_buf(entries):
    buf = bytearray(0x0AB0)
    mask = 0
    for ch, target, rel, flags in entries:
        mask |= (1 << ch)
        off = 0x28 + ch * 0x54
        struct.pack_into("<I", buf, off, target)
        struct.pack_into("<I", buf, off + 4, rel)
        struct.pack_into("<I", buf, off + 0x20, flags)
    struct.pack_into("<II", buf, 0, (2 << 16) | 0x0AB0, mask)
    return bytes(buf)


def _make_nvapi_status_buf(temps_c):
    buf = bytearray(0x00A8)
    mask = 0
    for ch, val_c in temps_c.items():
        mask |= (1 << ch)
        struct.pack_into("<i", buf, 0x28 + ch * 4, int(round(val_c * 256.0)))
    struct.pack_into("<II", buf, 0, (2 << 16) | 0x00A8, mask)
    return bytes(buf)


class _FakeTelemetry:
    def __init__(self, snap):
        self.snap = snap
        self.calls = 0

    def sample(self):
        self.calls += 1
        return self.snap


class GpuTelemetryTest(unittest.TestCase):
    def test_parse_nvapi_blackwell_r615_channels_and_sentinel_filter(self):
        info = _make_nvapi_info_buf([
            (0, 2, 0x1, 0x0001),  # Blackwell masked hotspot
            (1, 2, 0x0, 0xC001),  # GPU core
            (2, 4, 0x3, 0xC001),  # GDDR7 VRAM junction
            (3, 2, 0x10, 0x0001),
        ])
        ch = parse_nvapi_therm_channels(info)
        self.assertEqual(ch, {"hotspot": 0, "gpu": 1, "mem": 2})

        # Blackwell firmware masks hotspot to 255.0C (0xFF00); must become None
        stat = _make_nvapi_status_buf({0: 255.0, 1: 44.38, 2: 58.0})
        tg, tm, th = parse_nvapi_therm_status(stat, ch)
        self.assertAlmostEqual(tg, 44.38, places=2)
        self.assertAlmostEqual(tm, 58.0, places=2)
        self.assertIsNone(th)

        # On cards exposing real hotspot (<150C), hotspot is preserved
        stat_hot = _make_nvapi_status_buf({0: 54.25, 1: 44.5, 2: 60.0})
        tg2, tm2, th2 = parse_nvapi_therm_status(stat_hot, ch)
        self.assertAlmostEqual(tg2, 44.5, places=2)
        self.assertAlmostEqual(tm2, 60.0, places=2)
        self.assertAlmostEqual(th2, 54.25, places=2)

    def test_decode_throttle_reasons_ignores_idle_and_app_clocks(self):
        self.assertEqual(decode_throttle_reasons(0x00000003), ())
        self.assertEqual(decode_throttle_reasons(0x00000024), ("sw_power_cap", "sw_thermal"))
        self.assertEqual(decode_throttle_reasons(0x00000040), ("hw_thermal",))

    def test_format_status_suffix_ascii_and_graceful_omission(self):
        full = TelemetrySnapshot(
            power_w=86.8,
            gpu_temp_c=44.4,
            mem_temp_c=58.0,
            hotspot_temp_c=52.1,
            fan_pct=35,
            sm_mhz=2580,
            mem_mhz=810,
            pstate=5,
            vcore_mv=815.0,
        )
        s = format_status_suffix(full, rate_th_s=92.7)
        s.encode("ascii")  # must be pure ASCII for _status_writer
        self.assertEqual(s, "86.8W 1.07 TH/W | gpu 44C mem 58C hot 52C | fan 35% | 2580/810MHz P5 | 815mV")

        # Blackwell partial snapshot (no hotspot, no throttle)
        bw = TelemetrySnapshot(power_w=31.0, gpu_temp_c=39.2, mem_temp_c=46.0, fan_pct=0, sm_mhz=1560, mem_mhz=810, pstate=5, vcore_mv=640.0)
        s_bw = format_status_suffix(bw, rate_th_s=55.5)
        self.assertEqual(s_bw, "31.0W 1.79 TH/W | gpu 39C mem 46C | fan 0% | 1560/810MHz P5 | 640mV")

        # Empty / None snapshot produces empty string
        self.assertEqual(format_status_suffix(None, rate_th_s=90.0), "")
        self.assertEqual(format_status_suffix(TelemetrySnapshot()), "")

    def test_rate_display_appends_telemetry_without_breaking_base_fields(self):
        snap = TelemetrySnapshot(power_w=87.0, gpu_temp_c=43.0, mem_temp_c=56.0, fan_pct=35, sm_mhz=2580, mem_mhz=810, pstate=5, vcore_mv=820.0)
        fake = _FakeTelemetry(snap)
        buf = io.StringIO()
        now = [0.0]
        with RateDisplay(stream=buf, clock=lambda: now[0], telemetry=fake, telemetry_min_interval=0.0) as disp:
            now[0] = 2.0
            disp.completed(185 * 10**12, 2.0, now[0])
        lines = buf.getvalue().splitlines()
        self.assertGreaterEqual(len(lines), 2)
        self.assertIn("last scan 92.50 TH/s | session avg 92.50 TH/s | scans 1 | elapsed 2.0s", lines[1])
        self.assertIn("87.0W 1.06 TH/W | gpu 43C mem 56C | fan 35% | 2580/810MHz P5 | 820mV", lines[1])
        self.assertGreaterEqual(fake.calls, 1)

    def test_cli_telemetry_subcommand_and_no_telemetry_flag(self):
        args = fp8miner.arguments(["bench", "--preset", "eco-l2b", "--no-telemetry"])
        self.assertTrue(args.no_telemetry)
        out = io.StringIO()
        sample_payload = {"available": True, "gpu_temp_c": 42.0, "mem_temp_c": 54.0, "vcore_mv": 640.0}
        with patch.object(fp8miner, "query_telemetry", return_value=sample_payload), redirect_stdout(out):
            rc = fp8miner.main(["telemetry"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["mem_temp_c"], 54.0)


if __name__ == "__main__":
    unittest.main()
