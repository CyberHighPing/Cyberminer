"""Opt-in Linux NVIDIA RM clock-domain, voltage-offset, and --eco-level controller.

Targets a single visible GPU by PCI bus identity (resolving RM device/subdevice
instances via NV0000 queries rather than assuming /dev/nvidiaN minor == deviceId),
validates the installed Linux NVIDIA driver ABI before any RM write, snapshots the
full binary control preimage, requires exact readback, and restores the exact saved
preimage (and any opt-in NVML clock locks) on exit or signal.

Supported CLI / TOML [overclock] options:
  - eco_level                : 0/off, 1/mild, 2/sweet, 3/deep, 4/crown, 5/extreme
  - apply_clocks             : bool (opt-in NVML core/mem lock + VF offset for eco_level)
  - lock_core_mhz            : optional NVML locked graphics clock (MHz)
  - lock_mem_mhz             : optional NVML locked memory clock (MHz)
  - core_offset_mhz          : optional NVML GPC VF clock offset (-500..900 MHz)
  - xbar_ratio               : 0.05..1.00 (up to 4 decimal places; U16.16)
  - msvdd_vmin_mv            : -500..0 mV (supports fractional mV, up to 3 decimals)
  - xbar_clock_offset_mhz    : -1500..0 MHz (validated against live domain info range)
  - vcore_offset_mv          : -200..0 mV (GPC NVVDD offset; fractional mV -> exact uV)
  - domain_volt_offset_mv    : -250..0 mV (non-GPC domain rail offset; fractional mV)
  - sys_clock_offset_mhz     : -1500..0 MHz (optional SYS domain offset)
  - sys_volt_offset_mv       : 0..100 mV (optional SYS positive voltage offset; lowers SYS clock at same NVVDD)
  - aux_clock_offset_mhz     : -1500..0 MHz (optional remaining adjustable domain offset, e.g. AUX20)
  - aux_volt_offset_mv       : 0..100 mV (optional auxiliary domain positive voltage offset)
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import os
from pathlib import Path
import re
import signal
import struct
import sys
import time
import tomllib

# NVIDIA Linux /dev/nvidiactl escape constants (from MIT-licensed nv-ioctl-numbers.h)
_NV_IOCTL_MAGIC = ord("F")
_NV_ESC_REGISTER_FD = 201
_NV_ESC_RM_FREE = 0x29
_NV_ESC_RM_CONTROL = 0x2A
_NV_ESC_RM_ALLOC = 0x2B

# Public root/device/subdevice classes and NV0000 GPU lookup commands
_NV01_ROOT = 0x00000000
_NV01_DEVICE_0 = 0x00000080
_NV20_SUBDEVICE_0 = 0x00002080
_NV0000_GET_ATTACHED_IDS = 0x00000201
_NV0000_GET_ID_INFO_V2 = 0x00000205
_NV0000_GET_PCI_INFO = 0x0000021B

# Branch-verified (R615 Blackwell; conservative R610/R620) RM clock/voltage control commands
_CLK_MEASURE_FREQ = 0x20809006
_CLK_DOMAINS_GET_INFO = 0x20809019
_CLK_DOMAINS_GET_CONTROL = 0x2080901B
_CLK_DOMAINS_SET_CONTROL = 0x2080D01C
_CLK_PROP_TOP_RELS_GET_INFO = 0x20809081
_CLK_PROP_TOP_RELS_GET_CONTROL = 0x20809083
_CLK_PROP_TOP_RELS_SET_CONTROL = 0x2080D084
_VOLT_RAILS_GET_INFO = 0x2080B201
_VOLT_RAILS_GET_STATUS = 0x2080B202

_DINFO_SIZE = 0x3030
_DINFO_HDR = 0x30
_DINFO_STRIDE = 0x180
_DCTRL_SIZE = 0x083C
_DCTRL_HDR = 0x3C
_DCTRL_STRIDE = 0x40
_CLK_DOMAIN_COUNT = 32
_CLK_DOMAIN_TYPE_35 = 0x10
_CLK_DOMAIN_TYPE_3X = 0x0B

_RINFO_SIZE = 0x1518
_RINFO_HDR = 0x24
_RINFO_BASE = 0x128
_RINFO_STRIDE = 0x14
_RCTRL_SIZE = 0x0C18
_RCTRL_BASE = 0x24
_RCTRL_STRIDE = 0x0C
_REL_TYPE_1X_RATIO = 3

_VINFO_SIZE = 0x098C
_VSTAT_SIZE = 0x0D20

_DOMAIN_GPC = 0
_DOMAIN_XBAR = 1
_DOMAIN_SYS = 2
_DOMAIN_MCLK = 4

_DOMAIN_NAMES = {
    0: "GPC",
    1: "XBAR",
    2: "SYS",
    3: "HUB",
    4: "MCLK",
    5: "HOST",
    6: "DISP",
    7: "PCLK0",
    14: "NVD",
    15: "PWR",
    18: "PCIEGEN",
    20: "AUX20",
}

_ALLOWED_TOML_KEYS = frozenset({
    "eco_level",
    "apply_clocks",
    "lock_core_mhz",
    "lock_mem_mhz",
    "core_offset_mhz",
    "xbar_ratio",
    "msvdd_vmin_mv",
    "xbar_clock_offset_mhz",
    "vcore_offset_mv",
    "domain_volt_offset_mv",
    "sys_clock_offset_mhz",
    "sys_volt_offset_mv",
    "aux_clock_offset_mhz",
    "aux_volt_offset_mv",
})

_RM_OVERRIDE_KEYS = frozenset({
    "xbar_ratio",
    "msvdd_vmin_mv",
    "xbar_clock_offset_mhz",
    "vcore_offset_mv",
    "domain_volt_offset_mv",
    "sys_clock_offset_mhz",
    "sys_volt_offset_mv",
    "aux_clock_offset_mhz",
    "aux_volt_offset_mv",
})


@dataclass(frozen=True)
class DriverPolicy:
    status: str         # "full", "conservative", "unsafe_hang", "unsupported", "unverified", "unknown"
    major: int | None
    version_str: str
    reason: str

    @property
    def allows_rm_write(self) -> bool:
        return self.status in ("full", "conservative")

    @property
    def allows_full_undervolt(self) -> bool:
        return self.status == "full"


@dataclass(frozen=True)
class EcoLevelSpec:
    level: int
    name: str
    summary: str
    recommended_preset: str
    xbar_clock_offset_mhz: int
    sys_clock_offset_mhz: int
    aux_clock_offset_mhz: int
    vcore_offset_mv: float
    sys_volt_offset_mv: float
    max_safe_gpc_mhz: int
    max_safe_vf_offset_mhz: int
    lock_mem_mhz: int
    lock_core_mhz: int
    core_offset_mhz: int


# Cyberminer v0.9.9 RTX 5060 Ti silicon-verified built-in power-save tiers (R615.71.09).
ECO_LEVELS: dict[str, EcoLevelSpec] = {
    "mild": EcoLevelSpec(
        level=1,
        name="mild",
        summary="Universal safe eco (no core undervolt; safe on R610/R615/R620)",
        recommended_preset="eco-l2b-k2",
        xbar_clock_offset_mhz=-600,
        sys_clock_offset_mhz=-600,
        aux_clock_offset_mhz=0,
        vcore_offset_mv=0.0,
        sys_volt_offset_mv=0.0,
        max_safe_gpc_mhz=3050,
        max_safe_vf_offset_mhz=750,
        lock_mem_mhz=810,
        lock_core_mhz=2520,
        core_offset_mhz=500,
    ),
    "sweet": EcoLevelSpec(
        level=2,
        name="sweet",
        summary="101 W 24/7 vc=0 sweet spot (98.2 TH/s @ 100.5-101.5 W = 0.968-0.977 TH/W; or eco-l2b-k2-224: 90.4 TH/s @ 93.3 W)",
        recommended_preset="eco-l2b-k2",
        xbar_clock_offset_mhz=-870,
        sys_clock_offset_mhz=-1000,
        aux_clock_offset_mhz=0,
        vcore_offset_mv=0.0,
        sys_volt_offset_mv=40.0,
        max_safe_gpc_mhz=3010,
        max_safe_vf_offset_mhz=560,
        lock_mem_mhz=810,
        lock_core_mhz=2745,
        core_offset_mhz=510,
    ),
    "deep": EcoLevelSpec(
        level=3,
        name="deep",
        summary="89.3 W warm-verified sub-90 W eco (92.0 TH/s @ 89.3 W = 1.031 TH/W, XBAR -800, SYS -1000/+25mV, 2580/+555, vcore -2.5mV; or eco-l2b-k2-224 @ 82.7 W)",
        recommended_preset="eco-l2b-k2",
        xbar_clock_offset_mhz=-800,
        sys_clock_offset_mhz=-1000,
        aux_clock_offset_mhz=0,
        vcore_offset_mv=-2.5,
        sys_volt_offset_mv=25.0,
        max_safe_gpc_mhz=2650,
        max_safe_vf_offset_mhz=570,
        lock_mem_mhz=810,
        lock_core_mhz=2580,
        core_offset_mhz=555,
    ),
    "crown": EcoLevelSpec(
        level=4,
        name="crown",
        summary="650 mV 0-RPM efficiency crown (62.2 TH/s @ 37.4 W = 1.662 TH/W, XBAR -295, SYS -495, 1740/+675, vcore -20mV)",
        recommended_preset="eco-l2b",
        xbar_clock_offset_mhz=-295,
        sys_clock_offset_mhz=-495,
        aux_clock_offset_mhz=0,
        vcore_offset_mv=-20.0,
        sys_volt_offset_mv=0.0,
        max_safe_gpc_mhz=1800,
        max_safe_vf_offset_mhz=720,
        lock_mem_mhz=810,
        lock_core_mhz=1740,
        core_offset_mhz=675,
    ),
    "extreme": EcoLevelSpec(
        level=5,
        name="extreme",
        summary="645 mV 0-RPM deep undervolt crown (XBAR -295, SYS -495, 1725/+660, vcore -25mV)",
        recommended_preset="eco-l2b",
        xbar_clock_offset_mhz=-295,
        sys_clock_offset_mhz=-495,
        aux_clock_offset_mhz=0,
        vcore_offset_mv=-25.0,
        sys_volt_offset_mv=0.0,
        max_safe_gpc_mhz=1750,
        max_safe_vf_offset_mhz=705,
        lock_mem_mhz=810,
        lock_core_mhz=1725,
        core_offset_mhz=660,
    ),
}

_ECO_LEVEL_ALIASES: dict[str, str | None] = {
    "0": None,
    "off": None,
    "none": None,
    "1": "mild",
    "mild": "mild",
    "safe": "mild",
    "2": "sweet",
    "sweet": "sweet",
    "balanced": "sweet",
    "100w": "sweet",
    "3": "deep",
    "deep": "deep",
    "mid": "deep",
    "4": "crown",
    "crown": "crown",
    "ultra": "crown",
    "650mv": "crown",
    "5": "extreme",
    "extreme": "extreme",
    "max": "extreme",
}

ECO_LEVEL_CHOICES = ("off", "0", "1", "mild", "2", "sweet", "3", "deep", "4", "crown", "5", "extreme")


class OverclockError(RuntimeError):
    """Raised when overclock arguments are invalid or an RM/NVML control fails."""


def _iowr(magic: int, nr: int, size: int) -> int:
    # Standard Linux x86_64/arm64 _IOWR encoding: dir=3 (RW) at bits 30..31.
    return (3 << 30) | (size << 16) | (magic << 8) | nr


def parse_eco_level(raw: str | int | None) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("eco_level must be one of: off/0, 1/mild, 2/sweet, 3/deep, 4/crown, 5/extreme")
    text = str(raw).strip().lower()
    if text not in _ECO_LEVEL_ALIASES:
        raise ValueError("eco_level must be one of: off/0, 1/mild, 2/sweet, 3/deep, 4/crown, 5/extreme")
    return _ECO_LEVEL_ALIASES[text]


def eco_level_recommended_preset(eco_level: str | None) -> str | None:
    resolved = parse_eco_level(eco_level)
    if resolved is None:
        return None
    return ECO_LEVELS[resolved].recommended_preset


def parse_driver_version(text: str) -> tuple[str, tuple[int, int, int]] | None:
    m = re.search(r"\b(\d{3})\.(\d{1,3})(?:\.(\d{1,3}))?\b", text)
    if not m:
        return None
    maj, min_, pat = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    ver_str = m.group(0)
    return ver_str, (maj, min_, pat)


def detect_driver_version() -> tuple[str, tuple[int, int, int]] | None:
    p = Path("/proc/driver/nvidia/version")
    if p.is_file():
        parsed = parse_driver_version(p.read_text(encoding="utf-8", errors="ignore"))
        if parsed is not None:
            return parsed
    return None


def classify_driver_branch(detected: tuple[str, tuple[int, int, int]] | None) -> DriverPolicy:
    if detected is None:
        return DriverPolicy(
            status="unknown",
            major=None,
            version_str="unknown",
            reason="could not read /proc/driver/nvidia/version; refusing unverified RM writes",
        )
    ver_str, (maj, _min, _pat) = detected
    if maj == 595:
        return DriverPolicy(
            status="unsafe_hang",
            major=maj,
            version_str=ver_str,
            reason=f"driver {ver_str} (R595) RM CLK_DOMAINS ABI differs and risks GPU hang; RM writes blocked",
        )
    if maj < 610:
        return DriverPolicy(
            status="unsupported",
            major=maj,
            version_str=ver_str,
            reason=f"driver {ver_str} (<R610, e.g. R580) does not support Blackwell RM undervolt controls",
        )
    if maj == 615:
        return DriverPolicy(
            status="full",
            major=maj,
            version_str=ver_str,
            reason=f"driver {ver_str} (R615) supports full Cyberminer --eco-level 1..5 and fractional mV undervolt",
        )
    if maj in (610, 620):
        return DriverPolicy(
            status="conservative",
            major=maj,
            version_str=ver_str,
            reason=f"driver {ver_str} (R{maj}) uses conservative mode: --eco-level 2..5 downgrades to 1/mild (XBAR -600, SYS -600, vcore 0mV)",
        )
    return DriverPolicy(
        status="unverified",
        major=maj,
        version_str=ver_str,
        reason=f"driver {ver_str} (R{maj}) RM control layout is unverified; skipping automatic RM writes",
    )


def parse_xbar_ratio(raw: str | float | int) -> float:
    if isinstance(raw, bool):
        raise ValueError("xbar_ratio must be a decimal number in 0.05..1.00")
    text = str(raw).strip()
    if not text:
        raise ValueError("xbar_ratio must not be empty")
    try:
        dec = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("xbar_ratio must be a decimal number in 0.05..1.00") from exc
    if not dec.is_finite():
        raise ValueError("xbar_ratio must be finite")
    if dec < Decimal("0.05") or dec > Decimal("1.00"):
        raise ValueError("xbar_ratio must be within 0.05..1.00")
    exp = dec.normalize().as_tuple().exponent
    if isinstance(exp, int) and exp < -4:
        raise ValueError("xbar_ratio supports at most 4 decimal places")
    return float(dec)


def parse_mv_offset(raw: str | float | int, name: str, lo: float, hi: float) -> float:
    """Parse an integer or fractional mV value (up to 3 decimal places = 1 uV resolution)."""
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be a number in {lo:g}..{hi:g} mV")
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{name} must not be empty")
    try:
        dec = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a number in {lo:g}..{hi:g} mV") from exc
    if not dec.is_finite():
        raise ValueError(f"{name} must be finite")
    if dec < Decimal(str(lo)) or dec > Decimal(str(hi)):
        raise ValueError(f"{name} must be within {lo:g}..{hi:g} mV")
    exp = dec.normalize().as_tuple().exponent
    if isinstance(exp, int) and exp < -3:
        raise ValueError(f"{name} supports at most 3 decimal places (1 uV resolution)")
    val = float(dec)
    return 0.0 if val == 0.0 else val


def mv_to_uv(mv: float) -> int:
    return int(round(mv * 1000.0))


def format_mv(mv: float) -> str:
    uv = mv_to_uv(mv)
    if uv % 1000 == 0:
        return f"{uv // 1000:+d}mV"
    return f"{mv:+.3f}".rstrip("0").rstrip(".") + "mV"


def encode_u16_16(ratio: float) -> int:
    if not math.isfinite(ratio) or not (0.05 <= ratio <= 1.0):
        raise ValueError("xbar_ratio must be within 0.05..1.00")
    return int(round(ratio * 65536.0))


def _check_int_range(name: str, value: object, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer in {lo}..{hi}")
    if not (lo <= value <= hi):
        raise ValueError(f"{name} must be within {lo}..{hi}")
    return value


@dataclass(frozen=True)
class OverclockConfig:
    eco_level: str | None = None
    apply_clocks: bool = False
    lock_core_mhz: int | None = None
    lock_mem_mhz: int | None = None
    core_offset_mhz: int | None = None
    xbar_ratio: float | None = None
    msvdd_vmin_mv: float | None = None
    xbar_clock_offset_mhz: int | None = None
    vcore_offset_mv: float | None = None
    domain_volt_offset_mv: float | None = None
    sys_clock_offset_mhz: int | None = None
    sys_volt_offset_mv: float | None = None
    aux_clock_offset_mhz: int | None = None
    aux_volt_offset_mv: float | None = None
    explicit_fields: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.eco_level is not None:
            object.__setattr__(self, "eco_level", parse_eco_level(self.eco_level))
        if not isinstance(self.apply_clocks, bool):
            raise ValueError("apply_clocks must be a boolean")
        if self.lock_core_mhz is not None:
            _check_int_range("lock_core_mhz", self.lock_core_mhz, 210, 3500)
        if self.lock_mem_mhz is not None:
            _check_int_range("lock_mem_mhz", self.lock_mem_mhz, 405, 20000)
        if self.core_offset_mhz is not None:
            _check_int_range("core_offset_mhz", self.core_offset_mhz, -500, 900)
        if self.xbar_ratio is not None:
            object.__setattr__(self, "xbar_ratio", parse_xbar_ratio(self.xbar_ratio))
        if self.msvdd_vmin_mv is not None:
            object.__setattr__(self, "msvdd_vmin_mv", parse_mv_offset(self.msvdd_vmin_mv, "msvdd_vmin_mv", -500, 0))
        if self.xbar_clock_offset_mhz is not None:
            _check_int_range("xbar_clock_offset_mhz", self.xbar_clock_offset_mhz, -1500, 0)
        if self.vcore_offset_mv is not None:
            object.__setattr__(self, "vcore_offset_mv", parse_mv_offset(self.vcore_offset_mv, "vcore_offset_mv", -200, 0))
        if self.domain_volt_offset_mv is not None:
            object.__setattr__(
                self,
                "domain_volt_offset_mv",
                parse_mv_offset(self.domain_volt_offset_mv, "domain_volt_offset_mv", -250, 0),
            )
        if self.sys_clock_offset_mhz is not None:
            _check_int_range("sys_clock_offset_mhz", self.sys_clock_offset_mhz, -1500, 0)
        if self.sys_volt_offset_mv is not None:
            object.__setattr__(self, "sys_volt_offset_mv", parse_mv_offset(self.sys_volt_offset_mv, "sys_volt_offset_mv", 0, 100))
        if self.aux_clock_offset_mhz is not None:
            _check_int_range("aux_clock_offset_mhz", self.aux_clock_offset_mhz, -1500, 0)
        if self.aux_volt_offset_mv is not None:
            object.__setattr__(self, "aux_volt_offset_mv", parse_mv_offset(self.aux_volt_offset_mv, "aux_volt_offset_mv", 0, 100))
        if not isinstance(self.explicit_fields, frozenset):
            object.__setattr__(self, "explicit_fields", frozenset(self.explicit_fields))

    def has_rm_controls(self) -> bool:
        return self.eco_level is not None or any(
            getattr(self, k) is not None for k in _RM_OVERRIDE_KEYS
        )

    def has_explicit_rm_controls(self) -> bool:
        if self.explicit_fields:
            return any(k in self.explicit_fields and getattr(self, k) is not None for k in _RM_OVERRIDE_KEYS)
        return self.eco_level is None and any(getattr(self, k) is not None for k in _RM_OVERRIDE_KEYS)

    def has_nvml_clocks(self) -> bool:
        return (
            (self.apply_clocks and self.eco_level is not None)
            or self.lock_core_mhz is not None
            or self.lock_mem_mhz is not None
            or self.core_offset_mhz is not None
        )

    def is_empty(self) -> bool:
        return not (self.has_rm_controls() or self.has_nvml_clocks())


def load_toml_overclock(path: Path) -> dict[str, object]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    section = raw.get("overclock", {})
    if not isinstance(section, dict):
        raise ValueError("[overclock] section must be a TOML table")
    unknown = sorted(set(section) - _ALLOWED_TOML_KEYS)
    if unknown:
        raise ValueError(f"unknown [overclock] keys: {', '.join(unknown)}")
    return dict(section)


def build_overclock_config(args) -> OverclockConfig:
    merged: dict[str, object] = {}
    explicit: set[str] = set()
    cfg_path = getattr(args, "oc_config", None)
    if cfg_path is not None:
        toml_data = load_toml_overclock(Path(cfg_path))
        merged.update(toml_data)
        explicit.update(k for k in toml_data if k not in ("eco_level", "apply_clocks"))
    for key in _ALLOWED_TOML_KEYS:
        val = getattr(args, key, None)
        if key == "apply_clocks":
            if val is True:
                merged[key] = True
            continue
        if val is not None:
            merged[key] = val
            if key != "eco_level":
                explicit.add(key)
    eco = parse_eco_level(merged.get("eco_level"))
    merged["eco_level"] = eco
    if eco is not None:
        spec = ECO_LEVELS[eco]
        # Fill RM defaults from the selected eco tier where user did not explicitly override
        merged.setdefault("xbar_clock_offset_mhz", spec.xbar_clock_offset_mhz)
        merged.setdefault("sys_clock_offset_mhz", spec.sys_clock_offset_mhz)
        merged.setdefault("aux_clock_offset_mhz", spec.aux_clock_offset_mhz)
        if "vcore_offset_mv" not in merged and spec.vcore_offset_mv != 0.0:
            merged["vcore_offset_mv"] = spec.vcore_offset_mv
        if "sys_volt_offset_mv" not in merged and spec.sys_volt_offset_mv != 0.0:
            merged["sys_volt_offset_mv"] = spec.sys_volt_offset_mv
        if merged.get("apply_clocks", False):
            merged.setdefault("lock_mem_mhz", spec.lock_mem_mhz)
            merged.setdefault("lock_core_mhz", spec.lock_core_mhz)
            merged.setdefault("core_offset_mhz", spec.core_offset_mhz)
    merged["explicit_fields"] = frozenset(explicit)
    return OverclockConfig(**merged)


def _arg_mv(name: str, lo: float, hi: float):
    def _parse(text: str) -> float:
        return parse_mv_offset(text, name, lo, hi)
    return _parse


def add_overclock_arguments(parser) -> None:
    group = parser.add_argument_group("overclock (opt-in Linux root NVIDIA RM/NVML controls; restored on exit)")
    group.add_argument(
        "--eco-level",
        default=None,
        type=parse_eco_level,
        metavar="{off,1/mild,2/sweet,3/deep,4/crown,5/extreme}",
        help="Cyberminer driver-aware built-in power-save tier (1/mild: XBAR/SYS -600; "
             "2/sweet: XBAR -870 SYS -1000 SYS.r0 +40mV vcore 0mV; 3/deep: -800/-1000/+25mV/-2.5mV; "
             "4/crown: 650mV -295/-495/-20mV; 5/extreme: 645mV -295/-495/-25mV; "
             "full undervolt verified on R615, auto-safe on R610/R620, blocked on R580/R595)",
    )
    group.add_argument(
        "--apply-clocks",
        action="store_true",
        default=False,
        help="opt-in: also apply the selected --eco-level's verified NVML core/mem clock locks & VF offset (restored on exit)",
    )
    group.add_argument("--lock-core-mhz", type=int, default=None,
                       help="opt-in NVML locked GPU graphics clock in 210..3500 MHz (restored on exit)")
    group.add_argument("--lock-mem-mhz", type=int, default=None,
                       help="opt-in NVML locked GPU memory clock in 405..20000 MHz (restored on exit)")
    group.add_argument("--core-offset-mhz", type=int, default=None,
                       help="opt-in NVML GPC VF clock offset in -500..900 MHz (ramped & restored on exit)")
    group.add_argument("--oc-config", type=Path, default=None,
                       help="optional TOML file containing an [overclock] table")
    group.add_argument("--xbar-ratio", type=parse_xbar_ratio, default=None,
                       help="GPC->XBAR propagation ratio in 0.05..1.00 (max 4 decimals; ratio-coupled GPUs)")
    group.add_argument("--msvdd-vmin-mv", type=_arg_mv("msvdd_vmin_mv", -500, 0), default=None,
                       help="MSVDD minimum voltage offset in -500..0 mV (supports fractional mV; dual-rail GPUs only)")
    group.add_argument("--xbar-clock-offset-mhz", type=int, default=None,
                       help="XBAR clock V/F offset in -1500..0 MHz (validated against driver range)")
    group.add_argument("--vcore-offset-mv", type=_arg_mv("vcore_offset_mv", -200, 0), default=None,
                       help="core (GPC NVVDD) voltage offset in -200..0 mV (supports fractional mV, e.g. -7.5)")
    group.add_argument("--domain-volt-offset-mv", type=_arg_mv("domain_volt_offset_mv", -250, 0), default=None,
                       help="other clock-domain voltage offset in -250..0 mV (supports fractional mV)")
    group.add_argument("--sys-clock-offset-mhz", type=int, default=None,
                       help="optional SYS clock V/F offset in -1500..0 MHz")
    group.add_argument("--sys-volt-offset-mv", type=_arg_mv("sys_volt_offset_mv", 0, 100), default=None,
                       help="optional SYS voltage offset in 0..100 mV (supports fractional mV)")
    group.add_argument("--aux-clock-offset-mhz", type=int, default=None,
                       help="optional auxiliary adjustable domain clock offset in -1500..0 MHz")
    group.add_argument("--aux-volt-offset-mv", type=_arg_mv("aux_volt_offset_mv", 0, 100), default=None,
                       help="optional auxiliary domain positive voltage offset in 0..100 mV (supports fractional mV)")


def _parse_pci_bdf(text: str) -> tuple[int, int, int]:
    parts = text.strip().split(":")
    if len(parts) != 3:
        raise OverclockError("invalid PCI bus location")
    dom = int(parts[0], 16)
    bus = int(parts[1], 16)
    slot_func = parts[2].split(".")
    slot = int(slot_func[0], 16)
    func = int(slot_func[1], 16) if len(slot_func) > 1 else 0
    if func != 0:
        raise OverclockError("RM GPU lookup requires PCI function zero")
    return dom, bus, slot


def _format_pci_bdf(pci: tuple[int, int, int]) -> str:
    dom, bus, slot = pci
    return f"{dom:04x}:{bus:02x}:{slot:02x}.0"


def resolve_visible_gpu_proc(device: int | None = None) -> tuple[tuple[int, int, int], int, str]:
    """Identify (domain, bus, slot), Linux /dev/nvidia<minor>, and model for the active GPU."""
    gpu_root = Path("/proc/driver/nvidia/gpus")
    if not gpu_root.is_dir():
        raise OverclockError("Linux NVIDIA procfs (/proc/driver/nvidia/gpus) not found")
    entries: list[tuple[tuple[int, int, int], int, str, str]] = []
    for sub in sorted(gpu_root.iterdir()):
        info = sub / "information"
        if not info.is_file():
            continue
        minor = -1
        uuid = ""
        model = ""
        bdf = sub.name
        for line in info.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Device Minor:"):
                minor = int(line.split(":", 1)[1].strip())
            elif line.startswith("GPU UUID:"):
                uuid = line.split(":", 1)[1].strip()
            elif line.startswith("Model:"):
                model = line.split(":", 1)[1].strip()
            elif line.startswith("Bus Location:"):
                bdf = line.split(":", 1)[1].strip()
        if minor >= 0:
            entries.append((_parse_pci_bdf(bdf), minor, uuid, model))
    if not entries:
        raise OverclockError("no NVIDIA GPUs found under /proc/driver/nvidia/gpus")
    entries.sort(key=lambda item: item[1])

    dev_idx = 0 if device is None else int(device)
    if dev_idx < 0:
        raise OverclockError("CUDA device index must be non-negative")

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not vis:
        if dev_idx >= len(entries):
            raise OverclockError(f"CUDA device {dev_idx} out of range (found {len(entries)} local NVIDIA GPUs)")
        pci, minor, _, model = entries[dev_idx]
        return pci, minor, model

    tokens = [t.strip() for t in vis.split(",") if t.strip()]
    if dev_idx >= len(tokens):
        raise OverclockError(f"CUDA device {dev_idx} out of range for CUDA_VISIBLE_DEVICES")
    chosen = tokens[dev_idx]
    if chosen.startswith("GPU-"):
        for pci, minor, uuid, model in entries:
            if uuid == chosen or uuid.startswith(chosen):
                return pci, minor, model
        raise OverclockError("CUDA_VISIBLE_DEVICES UUID did not match any local NVIDIA GPU")
    if chosen.isdigit():
        idx = int(chosen)
        if 0 <= idx < len(entries):
            pci, minor, _, model = entries[idx]
            return pci, minor, model
    raise OverclockError("could not resolve selected CUDA_VISIBLE_DEVICES entry to a local GPU")


class NvmlDevice:
    """Thin libnvidia-ml.so.1 wrapper bound strictly to one PCI bus ID."""

    def __init__(self, pci: tuple[int, int, int]):
        self.pci = pci
        self._lib = None
        self._dev = ctypes.c_void_p()
        self._inited = False
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            raise OverclockError("nvmlInit_v2 failed")
        self._lib = lib
        self._inited = True
        bdf = _format_pci_bdf(pci).encode("ascii")
        rc = lib.nvmlDeviceGetHandleByPciBusId_v2(bdf, ctypes.byref(self._dev))
        if rc != 0:
            self.close()
            raise OverclockError(f"nvmlDeviceGetHandleByPciBusId_v2({bdf.decode()}) failed (rc={rc})")

    def close(self) -> None:
        if self._inited and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
        self._inited = False
        self._lib = None

    def get_clocks_and_offset(self) -> dict[str, int | None]:
        assert self._lib is not None
        gpc = ctypes.c_uint(0)
        mem = ctypes.c_uint(0)
        off = ctypes.c_int(0)
        gpc_val = int(gpc.value) if self._lib.nvmlDeviceGetClockInfo(self._dev, 0, ctypes.byref(gpc)) == 0 else None
        mem_val = int(mem.value) if self._lib.nvmlDeviceGetClockInfo(self._dev, 2, ctypes.byref(mem)) == 0 else None
        off_val = None
        if hasattr(self._lib, "nvmlDeviceGetGpcClkVfOffset"):
            if self._lib.nvmlDeviceGetGpcClkVfOffset(self._dev, ctypes.byref(off)) == 0:
                off_val = int(off.value)
        return {"gpc_mhz": gpc_val, "mem_mhz": mem_val, "gpc_vf_offset_mhz": off_val}

    def set_vf_offset(self, mhz: int) -> None:
        assert self._lib is not None
        rc = self._lib.nvmlDeviceSetGpcClkVfOffset(self._dev, ctypes.c_int(int(mhz)))
        if rc != 0:
            raise OverclockError(f"nvmlDeviceSetGpcClkVfOffset({mhz}) failed (rc={rc})")

    def set_locked_gpu_clock(self, mhz: int) -> None:
        assert self._lib is not None
        rc = self._lib.nvmlDeviceSetGpuLockedClocks(self._dev, ctypes.c_uint(int(mhz)), ctypes.c_uint(int(mhz)))
        if rc != 0:
            raise OverclockError(f"nvmlDeviceSetGpuLockedClocks({mhz}) failed (rc={rc})")

    def reset_locked_gpu_clock(self) -> None:
        assert self._lib is not None
        rc = self._lib.nvmlDeviceResetGpuLockedClocks(self._dev)
        if rc != 0:
            raise OverclockError(f"nvmlDeviceResetGpuLockedClocks failed (rc={rc})")

    def set_locked_mem_clock(self, mhz: int) -> None:
        assert self._lib is not None
        rc = self._lib.nvmlDeviceSetMemoryLockedClocks(self._dev, ctypes.c_uint(int(mhz)), ctypes.c_uint(int(mhz)))
        if rc != 0:
            raise OverclockError(f"nvmlDeviceSetMemoryLockedClocks({mhz}) failed (rc={rc})")

    def reset_locked_mem_clock(self) -> None:
        assert self._lib is not None
        rc = self._lib.nvmlDeviceResetMemoryLockedClocks(self._dev)
        if rc != 0:
            raise OverclockError(f"nvmlDeviceResetMemoryLockedClocks failed (rc={rc})")


def query_nvml_state(pci: tuple[int, int, int]) -> dict[str, int | None] | None:
    try:
        nv = NvmlDevice(pci)
    except Exception:
        return None
    try:
        return nv.get_clocks_and_offset()
    except Exception:
        return None
    finally:
        nv.close()


def parse_domain_info_range(entry: bytes) -> tuple[int, int] | None:
    obj_type = entry[0]
    if obj_type == _CLK_DOMAIN_TYPE_35:
        off = 0x26
    elif obj_type == _CLK_DOMAIN_TYPE_3X:
        off = 0x22
    else:
        return None
    rmin = struct.unpack_from("<h", entry, off)[0]
    rmax = struct.unpack_from("<i", entry, off + 2)[0]
    return (int(rmin), int(rmax)) if rmax > 0 else None


def find_xbar_ratio_relation(rinfo: bytes) -> tuple[int, int] | None:
    """Return (rel_index, rel_type) for the GPC(0)->XBAR(1) propagation relation."""
    rel_mask = struct.unpack_from("<I", rinfo, 4)[0]
    for i in range(32):
        if not (rel_mask & (1 << i)):
            continue
        base = _RINFO_BASE + i * _RINFO_STRIDE
        rtype = rinfo[base]
        src = rinfo[base + 2]
        dst = rinfo[base + 3]
        if src == _DOMAIN_GPC and dst == _DOMAIN_XBAR:
            return i, int(rtype)
    return None


class _NVOS00(ctypes.Structure):
    _fields_ = [
        ("hRoot", ctypes.c_uint32),
        ("hObjectParent", ctypes.c_uint32),
        ("hObjectOld", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


class _NVOS21(ctypes.Structure):
    _fields_ = [
        ("hRoot", ctypes.c_uint32),
        ("hObjectParent", ctypes.c_uint32),
        ("hObjectNew", ctypes.c_uint32),
        ("hClass", ctypes.c_uint32),
        ("pAllocParms", ctypes.c_uint64),
        ("paramsSize", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


class _NVOS54(ctypes.Structure):
    _fields_ = [
        ("hClient", ctypes.c_uint32),
        ("hObject", ctypes.c_uint32),
        ("cmd", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("params", ctypes.c_uint64),
        ("paramsSize", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


class _NV0080Alloc(ctypes.Structure):
    _fields_ = [
        ("deviceId", ctypes.c_uint32),
        ("hClientShare", ctypes.c_uint32),
        ("hTargetClient", ctypes.c_uint32),
        ("hTargetDevice", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("vaSpaceSize", ctypes.c_uint64),
        ("vaStartInternal", ctypes.c_uint64),
        ("vaLimitInternal", ctypes.c_uint64),
        ("vaMode", ctypes.c_uint32),
        ("pad1", ctypes.c_uint32),
    ]


class _NV2080Alloc(ctypes.Structure):
    _fields_ = [("subDeviceId", ctypes.c_uint32)]


assert ctypes.sizeof(_NVOS00) == 16
assert ctypes.sizeof(_NVOS21) == 32
assert ctypes.sizeof(_NVOS54) == 32
assert ctypes.sizeof(_NV0080Alloc) == 56


class RmDevice:
    """Thin POSIX ioctl session bound to one PCI-verified NVIDIA GPU."""

    def __init__(self, pci: tuple[int, int, int], minor: int):
        if sys.platform != "linux":
            raise OverclockError("NVIDIA RM overclock controls require Linux")
        import fcntl
        self._fcntl = fcntl
        self.pci = pci
        self.minor = minor
        self._ctl = -1
        self._dfd = -1
        self._cli = 0
        self._dev = 0xCA5E0001
        self._sub = 0xCA5E0002
        self._open()

    def _ioctl_struct(self, fd: int, nr: int, obj: ctypes.Structure) -> None:
        buf = bytearray(obj)
        self._fcntl.ioctl(fd, _iowr(_NV_IOCTL_MAGIC, nr, ctypes.sizeof(obj)), buf, True)
        ctypes.memmove(ctypes.addressof(obj), (ctypes.c_char * len(buf)).from_buffer(buf), len(buf))

    def control(self, obj: int, cmd: int, buf: ctypes.Array) -> int:
        req = _NVOS54(
            hClient=self._cli,
            hObject=obj,
            cmd=cmd,
            flags=0,
            params=ctypes.addressof(buf),
            paramsSize=ctypes.sizeof(buf),
            status=0,
        )
        self._ioctl_struct(self._ctl, _NV_ESC_RM_CONTROL, req)
        return int(req.status)

    def _open(self) -> None:
        try:
            self._ctl = os.open("/dev/nvidiactl", os.O_RDWR)
            ap = _NVOS21(hClass=_NV01_ROOT)
            self._ioctl_struct(self._ctl, _NV_ESC_RM_ALLOC, ap)
            if ap.status != 0:
                raise OverclockError(f"RM root allocation failed (status=0x{ap.status:08x})")
            self._cli = int(ap.hObjectNew)

            gids = (ctypes.c_uint32 * 32)(*([0xFFFFFFFF] * 32))
            st = self.control(self._cli, _NV0000_GET_ATTACHED_IDS, gids)
            if st != 0:
                raise OverclockError(f"RM GET_ATTACHED_IDS failed (status=0x{st:08x})")

            dev_inst = sub_inst = None
            for gid in gids:
                if gid == 0xFFFFFFFF:
                    continue
                loc = (ctypes.c_ubyte * 12)()
                struct.pack_into("<I", loc, 0, gid)
                if self.control(self._cli, _NV0000_GET_PCI_INFO, loc) != 0:
                    continue
                dom = struct.unpack_from("<I", loc, 4)[0]
                bus = struct.unpack_from("<H", loc, 8)[0]
                slot = struct.unpack_from("<H", loc, 10)[0]
                if (dom, bus, slot) == self.pci:
                    idinfo = (ctypes.c_ubyte * 32)()
                    struct.pack_into("<I", idinfo, 0, gid)
                    st = self.control(self._cli, _NV0000_GET_ID_INFO_V2, idinfo)
                    if st != 0:
                        raise OverclockError(f"RM GET_ID_INFO_V2 failed (status=0x{st:08x})")
                    dev_inst = struct.unpack_from("<I", idinfo, 8)[0]
                    sub_inst = struct.unpack_from("<I", idinfo, 12)[0]
                    break
            if dev_inst is None:
                raise OverclockError("target GPU PCI slot not found in NVIDIA RM")

            self._dfd = os.open(f"/dev/nvidia{self.minor}", os.O_RDWR)
            reg = bytearray(struct.pack("<i", self._ctl))
            self._fcntl.ioctl(self._dfd, _iowr(_NV_IOCTL_MAGIC, _NV_ESC_REGISTER_FD, 4), reg, True)

            dp = _NV0080Alloc(deviceId=dev_inst)
            ap = _NVOS21(hRoot=self._cli, hObjectParent=self._cli, hObjectNew=self._dev,
                         hClass=_NV01_DEVICE_0, pAllocParms=ctypes.addressof(dp),
                         paramsSize=ctypes.sizeof(dp))
            self._ioctl_struct(self._ctl, _NV_ESC_RM_ALLOC, ap)
            if ap.status != 0:
                raise OverclockError(f"RM device allocation failed (status=0x{ap.status:08x})")

            sp = _NV2080Alloc(subDeviceId=sub_inst)
            ap = _NVOS21(hRoot=self._cli, hObjectParent=self._dev, hObjectNew=self._sub,
                         hClass=_NV20_SUBDEVICE_0, pAllocParms=ctypes.addressof(sp),
                         paramsSize=ctypes.sizeof(sp))
            self._ioctl_struct(self._ctl, _NV_ESC_RM_ALLOC, ap)
            if ap.status != 0:
                raise OverclockError(f"RM subdevice allocation failed (status=0x{ap.status:08x})")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._dfd >= 0:
            try:
                os.close(self._dfd)
            except OSError:
                pass
            self._dfd = -1
        if self._ctl >= 0:
            if self._cli:
                try:
                    fp = _NVOS00(hRoot=self._cli, hObjectParent=self._cli, hObjectOld=self._cli)
                    self._ioctl_struct(self._ctl, _NV_ESC_RM_FREE, fp)
                except OSError:
                    pass
                self._cli = 0
            try:
                os.close(self._ctl)
            except OSError:
                pass
            self._ctl = -1

    def get_domains_info(self) -> bytes:
        buf = (ctypes.c_ubyte * _DINFO_SIZE)()
        st = self.control(self._sub, _CLK_DOMAINS_GET_INFO, buf)
        if st != 0:
            raise OverclockError(f"CLK_DOMAINS_GET_INFO failed (status=0x{st:08x}); driver ABI may differ")
        return bytes(buf)

    def get_domains_control(self, dom_mask: int) -> bytes:
        buf = (ctypes.c_ubyte * _DCTRL_SIZE)()
        struct.pack_into("<I", buf, 4, dom_mask)
        st = self.control(self._sub, _CLK_DOMAINS_GET_CONTROL, buf)
        if st != 0:
            raise OverclockError(f"CLK_DOMAINS_GET_CONTROL failed (status=0x{st:08x})")
        return bytes(buf)

    def set_domains_control(self, payload: bytes) -> None:
        if len(payload) != _DCTRL_SIZE:
            raise OverclockError("invalid CLK_DOMAINS control block size")
        buf = (ctypes.c_ubyte * _DCTRL_SIZE).from_buffer_copy(payload)
        st = self.control(self._sub, _CLK_DOMAINS_SET_CONTROL, buf)
        if st != 0:
            raise OverclockError(f"CLK_DOMAINS_SET_CONTROL failed (status=0x{st:08x}; root required)")

    def get_prop_rels(self) -> tuple[bytes, bytes] | None:
        rinfo = (ctypes.c_ubyte * _RINFO_SIZE)()
        if self.control(self._sub, _CLK_PROP_TOP_RELS_GET_INFO, rinfo) != 0:
            return None
        rctrl = (ctypes.c_ubyte * _RCTRL_SIZE)()
        ctypes.memmove(rctrl, rinfo, _RINFO_HDR)
        if self.control(self._sub, _CLK_PROP_TOP_RELS_GET_CONTROL, rctrl) != 0:
            return None
        return bytes(rinfo), bytes(rctrl)

    def set_prop_rels_control(self, payload: bytes) -> None:
        buf = (ctypes.c_ubyte * _RCTRL_SIZE).from_buffer_copy(payload)
        st = self.control(self._sub, _CLK_PROP_TOP_RELS_SET_CONTROL, buf)
        if st != 0:
            raise OverclockError(f"CLK_PROP_TOP_RELS_SET_CONTROL failed (status=0x{st:08x})")

    def get_volt_rail_mask(self) -> int:
        buf = (ctypes.c_ubyte * _VINFO_SIZE)()
        if self.control(self._sub, _VOLT_RAILS_GET_INFO, buf) != 0:
            return 0
        return int(struct.unpack_from("<I", buf, 4)[0])

    def get_nvvdd_status_mv(self) -> tuple[float, float, float] | None:
        buf = (ctypes.c_ubyte * _VSTAT_SIZE)()
        struct.pack_into("<II", buf, 0, 0xFF, 1)
        if self.control(self._sub, _VOLT_RAILS_GET_STATUS, buf) != 0:
            return None
        curr = struct.unpack_from("<I", buf, 0x24)[0] / 1000.0
        sensed = struct.unpack_from("<I", buf, 0x28)[0] / 1000.0
        vmin = struct.unpack_from("<I", buf, 0x3C)[0] / 1000.0
        return curr, sensed, vmin

    def measure_freq_mhz(self, domain_bit: int) -> float | None:
        buf = (ctypes.c_uint32 * 2)(domain_bit, 0)
        if self.control(self._sub, _CLK_MEASURE_FREQ, buf) != 0:
            return None
        return buf[1] / 1000.0


def _eco_level_status_table(policy: DriverPolicy) -> list[dict[str, object]]:
    out = []
    for spec in sorted(ECO_LEVELS.values(), key=lambda s: s.level):
        if policy.allows_full_undervolt:
            sv_s = f", SYS.r0 {format_mv(spec.sys_volt_offset_mv)}" if spec.sys_volt_offset_mv else ""
            eff = f"full (XBAR {spec.xbar_clock_offset_mhz:+d}MHz, SYS {spec.sys_clock_offset_mhz:+d}MHz{sv_s}, AUX {spec.aux_clock_offset_mhz:+d}MHz, vcore {format_mv(spec.vcore_offset_mv)})"
        elif policy.status == "conservative":
            if spec.level == 1:
                eff = "full (XBAR -600MHz, SYS -600MHz, vcore 0mV)"
            else:
                eff = "auto-downgrade -> 1/mild (XBAR -600MHz, SYS -600MHz, vcore 0mV)"
        else:
            eff = f"software preset only (RM blocked: {policy.status})"
        out.append({
            "level": spec.level,
            "name": spec.name,
            "recommended_preset": spec.recommended_preset,
            "effective_on_this_driver": eff,
            "opt_in_clocks": {
                "lock_mem_mhz": spec.lock_mem_mhz,
                "lock_core_mhz": spec.lock_core_mhz,
                "core_offset_mhz": spec.core_offset_mhz,
            },
            "summary": spec.summary,
        })
    return out


def query_status(device: int | None = None) -> dict[str, object]:
    """Read-only snapshot of visible GPU driver ABI policy, NVML clocks, rail mask, and RM offsets."""
    pci, minor, model = resolve_visible_gpu_proc(device=device)
    policy = classify_driver_branch(detect_driver_version())
    nvml_state = query_nvml_state(pci)
    result: dict[str, object] = {
        "model": model,
        "pci_bus_id": _format_pci_bdf(pci),
        "driver_version": policy.version_str,
        "driver_policy": {"status": policy.status, "reason": policy.reason},
        "nvml": nvml_state,
        "eco_levels": _eco_level_status_table(policy),
    }
    if not policy.allows_rm_write:
        result.update({
            "rail_mask": None,
            "dual_rail_msvdd": None,
            "nvvdd_mv": None,
            "gpc_xbar_relation": None,
            "domains": [],
        })
        return result

    rm = RmDevice(pci, minor)
    try:
        dinfo = rm.get_domains_info()
        dom_mask = struct.unpack_from("<I", dinfo, 4)[0]
        dctrl = rm.get_domains_control(dom_mask)
        rail_mask = rm.get_volt_rail_mask()
        nvvdd = rm.get_nvvdd_status_mv()
        domains = []
        for idx in range(_CLK_DOMAIN_COUNT):
            if not (dom_mask & (1 << idx)):
                continue
            ei = dinfo[_DINFO_HDR + idx * _DINFO_STRIDE : _DINFO_HDR + (idx + 1) * _DINFO_STRIDE]
            ec = dctrl[_DCTRL_HDR + idx * _DCTRL_STRIDE : _DCTRL_HDR + (idx + 1) * _DCTRL_STRIDE]
            dbit = struct.unpack_from("<I", ei, 4)[0]
            did = (dbit & -dbit).bit_length() - 1 if dbit and (dbit & (dbit - 1)) == 0 else -1
            rng = parse_domain_info_range(ei)
            domains.append({
                "index": idx,
                "id": did,
                "name": _DOMAIN_NAMES.get(did, f"DOM{did}"),
                "adjustable": rng is not None,
                "range_mhz": list(rng) if rng is not None else [0, 0],
                "freq_offset_mhz": struct.unpack_from("<i", ec, 12)[0] / 1000.0,
                "volt_offset_mv": [struct.unpack_from("<i", ec, 16 + 4 * r)[0] / 1000.0 for r in range(2)],
                "measured_mhz": round(rm.measure_freq_mhz(dbit) or 0.0, 1),
            })
        rel_info: dict[str, object] | None = None
        rels = rm.get_prop_rels()
        if rels is not None:
            rinfo, rctrl = rels
            found = find_xbar_ratio_relation(rinfo)
            if found is not None:
                ridx, rtype = found
                raw = struct.unpack_from("<I", rctrl, _RCTRL_BASE + ridx * _RCTRL_STRIDE + 8)[0]
                rel_info = {
                    "index": ridx,
                    "type": rtype,
                    "ratio_writable": rtype == _REL_TYPE_1X_RATIO,
                    "ratio": round(raw / 65536.0, 6) if rtype == _REL_TYPE_1X_RATIO else None,
                }
        result.update({
            "rail_mask": f"0x{rail_mask:x}",
            "dual_rail_msvdd": bool(rail_mask & 0x2),
            "nvvdd_mv": {"current": nvvdd[0], "sensed": nvvdd[1], "vmin": nvvdd[2]} if nvvdd else None,
            "gpc_xbar_relation": rel_info,
            "domains": domains,
        })
        return result
    finally:
        rm.close()


def resolve_effective_rm_config(
    cfg: OverclockConfig,
    policy: DriverPolicy,
    nvml_state: dict[str, int | None] | None,
) -> tuple[OverclockConfig | None, list[str]]:
    """Apply driver ABI gate and live clock-regime guardrails before any RM write."""
    notes: list[str] = []
    if not cfg.has_rm_controls():
        return None, notes

    explicit_rm = cfg.has_explicit_rm_controls()
    if not policy.allows_rm_write:
        if explicit_rm:
            raise OverclockError(policy.reason)
        notes.append(
            f"warning: {policy.reason}; --eco-level {cfg.eco_level} running with software preset only"
        )
        return None, notes

    eff_gpc = cfg.lock_core_mhz if cfg.lock_core_mhz is not None else (nvml_state or {}).get("gpc_mhz")
    eff_vfo = cfg.core_offset_mhz if cfg.core_offset_mhz is not None else (nvml_state or {}).get("gpc_vf_offset_mhz")
    if cfg.vcore_offset_mv is not None and eff_gpc is not None and (cfg.eco_level is None or "vcore_offset_mv" in cfg.explicit_fields):
        if eff_gpc > 1800 and cfg.vcore_offset_mv < -15.0:
            raise OverclockError(
                f"refusing deep vcore={format_mv(cfg.vcore_offset_mv)} while GPU clock is {eff_gpc}MHz (>1800MHz); "
                "lock core <=1800MHz first to prevent PMU Vmin halt"
            )
        if eff_gpc > 2650 and eff_vfo is not None and eff_vfo >= 450 and cfg.vcore_offset_mv < -7.5:
            raise OverclockError(
                f"refusing vcore={format_mv(cfg.vcore_offset_mv)} at {eff_gpc}MHz with +{eff_vfo}MHz VF offset "
                "(PMU Vmin risk); lower clock/offset first or keep vcore >= -7.5mV"
            )
        if eff_gpc > 2650 and cfg.vcore_offset_mv < -10.0:
            raise OverclockError(
                f"refusing vcore={format_mv(cfg.vcore_offset_mv)} at {eff_gpc}MHz (>2650MHz); "
                "lower clock first or keep vcore >= -10mV"
            )

    if cfg.eco_level is None:
        return cfg, notes

    spec = ECO_LEVELS[cfg.eco_level]
    eff_xbar = cfg.xbar_clock_offset_mhz
    eff_sys = cfg.sys_clock_offset_mhz
    eff_aux = cfg.aux_clock_offset_mhz
    eff_vcore = cfg.vcore_offset_mv
    eff_sys_volt = cfg.sys_volt_offset_mv

    if policy.status == "conservative":
        # R610 / R620: downgrade automatic eco-level tiers 2..5 to 1/mild (0 mV vcore)
        # and enforce conservative clock/offset check (gpc <= 2700 MHz, vf_off <= 0)
        gpc = (nvml_state or {}).get("gpc_mhz")
        vfo = (nvml_state or {}).get("gpc_vf_offset_mhz")
        if spec.level > 1:
            notes.append(
                f"warning: driver {policy.version_str} (R{policy.major}) downgrades --eco-level {spec.name} -> 1/mild "
                "(XBAR -600MHz, SYS -600MHz, vcore 0mV; full undervolt verified on R615)"
            )
            mild = ECO_LEVELS["mild"]
            if "xbar_clock_offset_mhz" not in cfg.explicit_fields:
                eff_xbar = mild.xbar_clock_offset_mhz
            if "sys_clock_offset_mhz" not in cfg.explicit_fields:
                eff_sys = mild.sys_clock_offset_mhz
            if "aux_clock_offset_mhz" not in cfg.explicit_fields:
                eff_aux = mild.aux_clock_offset_mhz
            if "vcore_offset_mv" not in cfg.explicit_fields:
                eff_vcore = None
            if "sys_volt_offset_mv" not in cfg.explicit_fields:
                eff_sys_volt = None
        if not explicit_rm and ((gpc is not None and gpc > 2700) or (vfo is not None and vfo > 0)):
            notes.append(
                f"warning: driver R{policy.major} clock safety guard (live gpc={gpc}MHz, vf_off={vfo}MHz exceeds <=2700MHz / <=0MHz); "
                "skipping automatic RM writes"
            )
            return None, notes
    else:
        # Full R615 branch: live clock/VF-offset safety guardrails for automatic --eco-level tiers
        gpc = cfg.lock_core_mhz if cfg.lock_core_mhz is not None else (nvml_state or {}).get("gpc_mhz")
        vfo = cfg.core_offset_mhz if cfg.core_offset_mhz is not None else (nvml_state or {}).get("gpc_vf_offset_mhz")
        if spec.level in (4, 5) and gpc is not None and gpc > spec.max_safe_gpc_mhz and "vcore_offset_mv" not in cfg.explicit_fields:
            sweet = ECO_LEVELS["sweet"]
            notes.append(
                f"warning: --eco-level {spec.name} ({format_mv(spec.vcore_offset_mv)}) is for <= {spec.max_safe_gpc_mhz}MHz "
                f"low-voltage clocks (live gpc={gpc}MHz); downgrading to 2/sweet (XBAR -870, SYS -1000/+40mV, vcore 0mV)"
            )
            if "xbar_clock_offset_mhz" not in cfg.explicit_fields:
                eff_xbar = sweet.xbar_clock_offset_mhz
            if "sys_clock_offset_mhz" not in cfg.explicit_fields:
                eff_sys = sweet.sys_clock_offset_mhz
            if "aux_clock_offset_mhz" not in cfg.explicit_fields:
                eff_aux = sweet.aux_clock_offset_mhz
            if "sys_volt_offset_mv" not in cfg.explicit_fields:
                eff_sys_volt = sweet.sys_volt_offset_mv
            eff_vcore = sweet.vcore_offset_mv
        elif spec.level == 3 and gpc is not None and gpc > spec.max_safe_gpc_mhz and "vcore_offset_mv" not in cfg.explicit_fields:
            notes.append(
                f"warning: --eco-level deep ({format_mv(spec.vcore_offset_mv)}) live gpc={gpc}MHz > {spec.max_safe_gpc_mhz}MHz; disabling automatic vcore undervolt"
            )
            eff_vcore = None
        elif spec.level in (4, 5) and not cfg.apply_clocks and cfg.lock_core_mhz is None and gpc is not None and gpc < 500:
            notes.append(
                f"note: --eco-level {spec.name} ({format_mv(spec.vcore_offset_mv)}) targets <= {spec.max_safe_gpc_mhz}MHz "
                "(645mV floor); lock clocks or pass --apply-clocks for optimal stability"
            )
        if vfo is not None and vfo > spec.max_safe_vf_offset_mhz and "vcore_offset_mv" not in cfg.explicit_fields and eff_vcore is not None:
            notes.append(
                f"warning: live VF offset +{vfo}MHz exceeds {spec.name} guardrail +{spec.max_safe_vf_offset_mhz}MHz; "
                "disabling automatic vcore undervolt"
            )
            eff_vcore = None
        if gpc is not None and gpc > 3010 and "vcore_offset_mv" not in cfg.explicit_fields and eff_vcore is not None:
            notes.append(
                f"warning: live gpc={gpc}MHz > 3010MHz guardrail; disabling automatic vcore undervolt"
            )
            eff_vcore = None

    eff_cfg = OverclockConfig(
        eco_level=cfg.eco_level,
        apply_clocks=cfg.apply_clocks,
        lock_core_mhz=cfg.lock_core_mhz,
        lock_mem_mhz=cfg.lock_mem_mhz,
        core_offset_mhz=cfg.core_offset_mhz,
        xbar_ratio=cfg.xbar_ratio,
        msvdd_vmin_mv=cfg.msvdd_vmin_mv,
        xbar_clock_offset_mhz=eff_xbar,
        vcore_offset_mv=eff_vcore,
        domain_volt_offset_mv=cfg.domain_volt_offset_mv,
        sys_clock_offset_mhz=eff_sys,
        sys_volt_offset_mv=eff_sys_volt,
        aux_clock_offset_mhz=eff_aux,
        aux_volt_offset_mv=cfg.aux_volt_offset_mv,
        explicit_fields=cfg.explicit_fields,
    )
    return eff_cfg, notes


class OverclockSession:
    """Context manager that applies requested RM/NVML settings and restores exact preimages."""

    def __init__(self, config: OverclockConfig, *, device: int | None = None, log_stream=None):
        self.config = config
        self.device = device
        self._log = log_stream if log_stream is not None else sys.stderr
        self._rm: RmDevice | None = None
        self._nvml: NvmlDevice | None = None
        self._clocks_applied = False
        self._mem_locked = False
        self._core_locked = False
        self._core_clock_unlocked = False
        self._orig_vf_offset: int | None = None
        self._dom_mask = 0
        self._orig_dctrl: bytes | None = None
        self._orig_rctrl: bytes | None = None
        self._restored = False
        self._prev_handlers: dict[int, object] = {}

    def _emit(self, msg: str) -> None:
        if self._log is not None:
            print(f"[overclock] {msg}", file=self._log, flush=True)

    def __enter__(self) -> "OverclockSession":
        if self.config.is_empty():
            return self
        if sys.platform != "linux":
            raise OverclockError("RM/NVML overclock flags are supported on Linux only")
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            raise OverclockError("RM/NVML overclock flags require root privileges (sudo)")

        pci, minor, _ = resolve_visible_gpu_proc(device=self.device)
        policy = classify_driver_branch(detect_driver_version())
        nvml_state = query_nvml_state(pci)
        eff_rm_cfg, notes = resolve_effective_rm_config(self.config, policy, nvml_state)
        for line in notes:
            self._emit(line)

        try:
            atexit.register(self.restore)
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    prev = signal.getsignal(sig)
                    self._prev_handlers[sig] = prev
                    signal.signal(sig, self._on_signal)
                except (OSError, ValueError):
                    pass

            if self.config.has_nvml_clocks():
                self._apply_nvml_clocks(pci)
            if eff_rm_cfg is not None:
                self._rm = RmDevice(pci, minor)
                self._apply_rm(eff_rm_cfg)
        except BaseException:
            self.restore()
            raise
        return self

    def _on_signal(self, signum: int, frame) -> None:
        prev = self._prev_handlers.get(signum)
        self.restore()
        if callable(prev):
            prev(signum, frame)
        raise SystemExit(128 + signum)

    def _apply_nvml_clocks(self, pci: tuple[int, int, int]) -> None:
        cfg = self.config
        self._nvml = NvmlDevice(pci)
        snap = self._nvml.get_clocks_and_offset()
        self._orig_vf_offset = snap.get("gpc_vf_offset_mhz")
        applied: list[str] = []
        # Strict safe order: zero VF offset -> unlock core -> lock mem -> lock core -> ramp VF offset
        if cfg.core_offset_mhz is not None or cfg.lock_core_mhz is not None or cfg.lock_mem_mhz is not None:
            self._clocks_applied = True
            if self._orig_vf_offset not in (None, 0):
                self._nvml.set_vf_offset(0)
                time.sleep(0.08)
        if cfg.lock_core_mhz is not None:
            self._core_clock_unlocked = True
            self._nvml.reset_locked_gpu_clock()
            time.sleep(0.05)
        if cfg.lock_mem_mhz is not None:
            self._nvml.set_locked_mem_clock(cfg.lock_mem_mhz)
            self._mem_locked = True
            applied.append(f"mem={cfg.lock_mem_mhz}MHz")
            time.sleep(0.05)
        if cfg.lock_core_mhz is not None:
            self._nvml.set_locked_gpu_clock(cfg.lock_core_mhz)
            self._core_locked = True
            applied.append(f"core={cfg.lock_core_mhz}MHz")
            time.sleep(0.05)
        if cfg.core_offset_mhz is not None:
            target = cfg.core_offset_mhz
            if target > 150:
                for step in range(150, target, 80):
                    self._nvml.set_vf_offset(step)
                    time.sleep(0.03)
            self._nvml.set_vf_offset(target)
            applied.append(f"vf_offset={target:+d}MHz")
        if applied:
            self._emit("applied clocks " + " ".join(applied))

    def _apply_rm(self, cfg: OverclockConfig) -> None:
        assert self._rm is not None
        rail_mask = self._rm.get_volt_rail_mask()
        dual_rail = bool(rail_mask & 0x2)
        auto_clamp = cfg.eco_level is not None

        if cfg.msvdd_vmin_mv is not None:
            if not dual_rail:
                self._emit("warning: --msvdd-vmin-mv skipped (single NVVDD rail GPU; no separate MSVDD rail)")
            else:
                self._emit("warning: --msvdd-vmin-mv skipped (rail VMIN SET layout is unverified on this driver)")

        if cfg.xbar_ratio is not None:
            rels = self._rm.get_prop_rels()
            if rels is None:
                self._emit("warning: --xbar-ratio skipped (CLK_PROP_TOP_RELS unavailable on this driver)")
            else:
                rinfo, rctrl = rels
                found = find_xbar_ratio_relation(rinfo)
                if found is None or found[1] != _REL_TYPE_1X_RATIO:
                    rtype = found[1] if found else -1
                    self._emit(
                        f"warning: --xbar-ratio skipped (GPU uses topology type={rtype}, "
                        "not writable ratio type=3; use --xbar-clock-offset-mhz instead)"
                    )
                else:
                    ridx, _ = found
                    self._orig_rctrl = rctrl
                    patched = bytearray(rctrl)
                    raw = encode_u16_16(cfg.xbar_ratio)
                    struct.pack_into("<I", patched, _RCTRL_BASE + ridx * _RCTRL_STRIDE + 8, raw)
                    self._rm.set_prop_rels_control(bytes(patched))
                    rb = self._rm.get_prop_rels()
                    if rb is None or rb[1] != bytes(patched):
                        raise OverclockError("XBAR ratio readback mismatch after SET_CONTROL")
                    self._emit(f"applied xbar_ratio={cfg.xbar_ratio:.4f} (raw=0x{raw:08x}, rel={ridx})")

        want_dom = any(
            v is not None
            for v in (
                cfg.xbar_clock_offset_mhz,
                cfg.vcore_offset_mv,
                cfg.domain_volt_offset_mv,
                cfg.sys_clock_offset_mhz,
                cfg.sys_volt_offset_mv,
                cfg.aux_clock_offset_mhz,
                cfg.aux_volt_offset_mv,
            )
        )
        if not want_dom:
            return

        dinfo = self._rm.get_domains_info()
        self._dom_mask = struct.unpack_from("<I", dinfo, 4)[0]
        orig = self._rm.get_domains_control(self._dom_mask)
        self._orig_dctrl = orig
        patched = bytearray(orig)
        applied_notes: list[str] = []

        if cfg.domain_volt_offset_mv is not None and not dual_rail:
            self._emit(
                "warning: single-rail GPU detected (shared NVVDD); negative --domain-volt-offset-mv "
                "raises non-GPC frequencies at the same NVVDD instead of lowering voltage"
            )

        for idx in range(_CLK_DOMAIN_COUNT):
            if not (self._dom_mask & (1 << idx)):
                continue
            ei = dinfo[_DINFO_HDR + idx * _DINFO_STRIDE : _DINFO_HDR + (idx + 1) * _DINFO_STRIDE]
            rng = parse_domain_info_range(ei)
            if rng is None:
                continue
            dbit = struct.unpack_from("<I", ei, 4)[0]
            if not dbit or (dbit & (dbit - 1)) != 0:
                continue
            did = (dbit & -dbit).bit_length() - 1
            base = _DCTRL_HDR + idx * _DCTRL_STRIDE
            rmin, rmax = rng

            if did == _DOMAIN_GPC:
                if cfg.vcore_offset_mv is not None and mv_to_uv(cfg.vcore_offset_mv) != 0:
                    struct.pack_into("<i", patched, base + 16, mv_to_uv(cfg.vcore_offset_mv))
                    applied_notes.append(f"vcore={format_mv(cfg.vcore_offset_mv)}")
                continue

            req_mhz = None
            field_name = ""
            if did == _DOMAIN_XBAR and cfg.xbar_clock_offset_mhz is not None:
                req_mhz = cfg.xbar_clock_offset_mhz
                field_name = "xbar_clock_offset_mhz"
            elif did == _DOMAIN_SYS and cfg.sys_clock_offset_mhz is not None:
                req_mhz = cfg.sys_clock_offset_mhz
                field_name = "sys_clock_offset_mhz"
            elif did not in (_DOMAIN_XBAR, _DOMAIN_SYS, _DOMAIN_MCLK) and cfg.aux_clock_offset_mhz is not None:
                req_mhz = cfg.aux_clock_offset_mhz
                field_name = "aux_clock_offset_mhz"

            if req_mhz is not None:
                if not (rmin <= req_mhz <= rmax):
                    if auto_clamp and field_name not in cfg.explicit_fields:
                        clamped = max(rmin, min(rmax, req_mhz))
                        self._emit(
                            f"note: clamping --eco-level {_DOMAIN_NAMES.get(did, did)} offset "
                            f"{req_mhz}MHz -> {clamped}MHz (driver range [{rmin}..{rmax}]MHz)"
                        )
                        req_mhz = clamped
                    else:
                        raise OverclockError(
                            f"domain {_DOMAIN_NAMES.get(did, did)} offset {req_mhz} MHz "
                            f"outside driver-reported range [{rmin}..{rmax}] MHz"
                        )
                patched[base + 8] = 0
                struct.pack_into("<i", patched, base + 12, req_mhz * 1000)
                applied_notes.append(f"{_DOMAIN_NAMES.get(did, f'd{did}')}={req_mhz:+d}MHz")

            if did == _DOMAIN_SYS and cfg.sys_volt_offset_mv is not None:
                rail_idx = 1 if dual_rail else 0
                struct.pack_into("<i", patched, base + 16 + 4 * rail_idx, mv_to_uv(cfg.sys_volt_offset_mv))
                applied_notes.append(f"SYS.r{rail_idx}={format_mv(cfg.sys_volt_offset_mv)}")
            elif did not in (_DOMAIN_XBAR, _DOMAIN_SYS, _DOMAIN_MCLK) and cfg.aux_volt_offset_mv is not None:
                rail_idx = 1 if dual_rail else 0
                struct.pack_into("<i", patched, base + 16 + 4 * rail_idx, mv_to_uv(cfg.aux_volt_offset_mv))
                applied_notes.append(
                    f"{_DOMAIN_NAMES.get(did, f'd{did}')}.r{rail_idx}={format_mv(cfg.aux_volt_offset_mv)}"
                )
            elif cfg.domain_volt_offset_mv is not None:
                rail_idx = 1 if dual_rail else 0
                struct.pack_into("<i", patched, base + 16 + 4 * rail_idx, mv_to_uv(cfg.domain_volt_offset_mv))
                applied_notes.append(
                    f"{_DOMAIN_NAMES.get(did, f'd{did}')}.r{rail_idx}={format_mv(cfg.domain_volt_offset_mv)}"
                )

        if bytes(patched) != orig:
            self._rm.set_domains_control(bytes(patched))
            rb = self._rm.get_domains_control(self._dom_mask)
            if rb != bytes(patched):
                raise OverclockError("CLK_DOMAINS readback mismatch after SET_CONTROL")
            tag = f"(eco-level={cfg.eco_level}) " if cfg.eco_level else ""
            self._emit(f"applied {tag}" + " ".join(applied_notes))

    def restore(self) -> None:
        if self._restored:
            return
        self._restored = True
        try:
            atexit.unregister(self.restore)
        except Exception:
            pass
        saved_handlers = dict(self._prev_handlers)
        self._prev_handlers.clear()
        # Shield hardware preimage restoration from a second Ctrl+C/SIGTERM so RM/NVML state is never left dirty.
        for sig in saved_handlers:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except (OSError, ValueError):
                pass
        try:
            # Always drop NVML VF offset to 0 BEFORE restoring RM clock/voltage domains so a high
            # session VF offset never collides with prior aggressive XBAR/SYS offsets.
            if self._nvml is not None and self._clocks_applied:
                try:
                    self._nvml.set_vf_offset(0)
                    if self._rm is not None:
                        time.sleep(0.05)
                except Exception as exc:
                    self._emit(f"warning: failed to zero VF offset on restore: {exc}")
            if self._rm is not None:
                try:
                    if self._orig_dctrl is not None:
                        try:
                            self._rm.set_domains_control(self._orig_dctrl)
                            rb = self._rm.get_domains_control(self._dom_mask)
                            if rb != self._orig_dctrl:
                                self._emit("warning: CLK_DOMAINS restore readback differed from preimage")
                            else:
                                self._emit("restored original clock/voltage control block")
                        except Exception as exc:
                            self._emit(f"warning: failed to restore CLK_DOMAINS: {exc}")
                    if self._orig_rctrl is not None:
                        try:
                            self._rm.set_prop_rels_control(self._orig_rctrl)
                            rb = self._rm.get_prop_rels()
                            if rb is None or rb[1] != self._orig_rctrl:
                                self._emit("warning: XBAR ratio restore readback differed from preimage")
                            else:
                                self._emit("restored original XBAR propagation ratio")
                        except Exception as exc:
                            self._emit(f"warning: failed to restore XBAR ratio: {exc}")
                finally:
                    self._rm.close()
                    self._rm = None
            if self._nvml is not None:
                try:
                    if self._clocks_applied:
                        if self._core_locked:
                            self._core_clock_unlocked = True
                            try:
                                self._nvml.reset_locked_gpu_clock()
                            except Exception as exc:
                                self._emit(f"warning: failed to reset locked GPU clock: {exc}")
                        if self._mem_locked:
                            try:
                                self._nvml.reset_locked_mem_clock()
                            except Exception as exc:
                                self._emit(f"warning: failed to reset locked mem clock: {exc}")
                        if self._orig_vf_offset not in (None, 0):
                            if (self._core_locked or self._core_clock_unlocked) and self._orig_vf_offset > 0:
                                # Never reapply a positive VF offset after unlocking core clock:
                                # an unlocked P0 boost + high prior VF offset risks PMU halt (Xid 62).
                                self._emit(
                                    f"note: kept GPC VF offset at 0 MHz (prior {self._orig_vf_offset:+d} MHz) "
                                    "because locked core clock was reset; re-lock core clock before reapplying positive VF offset"
                                )
                            else:
                                try:
                                    self._nvml.set_vf_offset(self._orig_vf_offset)
                                except Exception as exc:
                                    self._emit(f"warning: failed to restore prior VF offset: {exc}")
                        self._emit("restored NVML GPU/memory clock locks and VF offset")
                finally:
                    self._nvml.close()
                    self._nvml = None
        finally:
            for sig, prev in saved_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (OSError, ValueError):
                    pass

    def __exit__(self, kind, value, traceback) -> None:
        self.restore()
