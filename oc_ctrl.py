"""Opt-in Linux NVIDIA RM clock-domain and voltage-offset controller.

Targets a single visible GPU by PCI bus identity (resolving RM device/subdevice
instances via NV0000 queries rather than assuming /dev/nvidiaN minor == deviceId),
snapshots the full binary control preimage before any write, requires exact
readback, and restores the exact saved preimage on exit or signal.

Supported CLI / TOML [overclock] options:
  - xbar_ratio               : 0.05..1.00 (up to 4 decimal places; U16.16)
  - msvdd_vmin_mv            : -500..0 mV (dual-rail GPUs with verified rail control)
  - xbar_clock_offset_mhz    : -1500..0 MHz (validated against live domain info range)
  - vcore_offset_mv          : -200..0 mV (GPC NVVDD offset)
  - domain_volt_offset_mv    : -250..0 mV (non-GPC domain rail offset)
  - sys_clock_offset_mhz     : -1500..0 MHz (optional SYS domain offset)
  - aux_clock_offset_mhz     : -1500..0 MHz (optional remaining adjustable domain offset)
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import os
from pathlib import Path
import signal
import struct
import sys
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

# Branch-verified (R610/R615 Blackwell) RM clock/voltage control commands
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
    "xbar_ratio",
    "msvdd_vmin_mv",
    "xbar_clock_offset_mhz",
    "vcore_offset_mv",
    "domain_volt_offset_mv",
    "sys_clock_offset_mhz",
    "aux_clock_offset_mhz",
})


class OverclockError(RuntimeError):
    """Raised when overclock arguments are invalid or an RM control fails."""


def _iowr(magic: int, nr: int, size: int) -> int:
    # Standard Linux x86_64/arm64 _IOWR encoding: dir=3 (RW) at bits 30..31.
    return (3 << 30) | (size << 16) | (magic << 8) | nr


def parse_xbar_ratio(raw: str | float | int) -> float:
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
    xbar_ratio: float | None = None
    msvdd_vmin_mv: int | None = None
    xbar_clock_offset_mhz: int | None = None
    vcore_offset_mv: int | None = None
    domain_volt_offset_mv: int | None = None
    sys_clock_offset_mhz: int | None = None
    aux_clock_offset_mhz: int | None = None

    def __post_init__(self) -> None:
        if self.xbar_ratio is not None:
            object.__setattr__(self, "xbar_ratio", parse_xbar_ratio(self.xbar_ratio))
        if self.msvdd_vmin_mv is not None:
            _check_int_range("msvdd_vmin_mv", self.msvdd_vmin_mv, -500, 0)
        if self.xbar_clock_offset_mhz is not None:
            _check_int_range("xbar_clock_offset_mhz", self.xbar_clock_offset_mhz, -1500, 0)
        if self.vcore_offset_mv is not None:
            _check_int_range("vcore_offset_mv", self.vcore_offset_mv, -200, 0)
        if self.domain_volt_offset_mv is not None:
            _check_int_range("domain_volt_offset_mv", self.domain_volt_offset_mv, -250, 0)
        if self.sys_clock_offset_mhz is not None:
            _check_int_range("sys_clock_offset_mhz", self.sys_clock_offset_mhz, -1500, 0)
        if self.aux_clock_offset_mhz is not None:
            _check_int_range("aux_clock_offset_mhz", self.aux_clock_offset_mhz, -1500, 0)

    def is_empty(self) -> bool:
        return all(
            v is None
            for v in (
                self.xbar_ratio,
                self.msvdd_vmin_mv,
                self.xbar_clock_offset_mhz,
                self.vcore_offset_mv,
                self.domain_volt_offset_mv,
                self.sys_clock_offset_mhz,
                self.aux_clock_offset_mhz,
            )
        )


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
    cfg_path = getattr(args, "oc_config", None)
    if cfg_path is not None:
        merged.update(load_toml_overclock(Path(cfg_path)))
    for key in _ALLOWED_TOML_KEYS:
        val = getattr(args, key, None)
        if val is not None:
            merged[key] = val
    return OverclockConfig(**merged)


def add_overclock_arguments(parser) -> None:
    group = parser.add_argument_group("overclock (opt-in Linux root NVIDIA RM controls; restored on exit)")
    group.add_argument("--oc-config", type=Path, default=None,
                       help="optional TOML file containing an [overclock] table")
    group.add_argument("--xbar-ratio", type=parse_xbar_ratio, default=None,
                       help="GPC->XBAR propagation ratio in 0.05..1.00 (max 4 decimals; ratio-coupled GPUs)")
    group.add_argument("--msvdd-vmin-mv", type=int, default=None,
                       help="MSVDD minimum voltage offset in -500..0 mV (dual-rail GPUs only)")
    group.add_argument("--xbar-clock-offset-mhz", type=int, default=None,
                       help="XBAR clock V/F offset in -1500..0 MHz (clamped to driver range)")
    group.add_argument("--vcore-offset-mv", type=int, default=None,
                       help="core (GPC NVVDD) voltage offset in -200..0 mV")
    group.add_argument("--domain-volt-offset-mv", type=int, default=None,
                       help="other clock-domain voltage offset in -250..0 mV")
    group.add_argument("--sys-clock-offset-mhz", type=int, default=None,
                       help="optional SYS clock V/F offset in -1500..0 MHz")
    group.add_argument("--aux-clock-offset-mhz", type=int, default=None,
                       help="optional auxiliary adjustable domain clock offset in -1500..0 MHz")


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


def resolve_visible_gpu_proc() -> tuple[tuple[int, int, int], int, str]:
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

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not vis:
        pci, minor, _, model = entries[0]
        return pci, minor, model
    first = vis.split(",", 1)[0].strip()
    if first.startswith("GPU-"):
        for pci, minor, uuid, model in entries:
            if uuid == first or uuid.startswith(first):
                return pci, minor, model
        raise OverclockError("CUDA_VISIBLE_DEVICES UUID did not match any local NVIDIA GPU")
    if first.isdigit():
        idx = int(first)
        if 0 <= idx < len(entries):
            pci, minor, _, model = entries[idx]
            return pci, minor, model
    raise OverclockError("could not resolve first CUDA_VISIBLE_DEVICES entry to a local GPU")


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


def query_status() -> dict[str, object]:
    """Read-only snapshot of visible GPU physical clocks, rail mask, and RM offsets."""
    pci, minor, model = resolve_visible_gpu_proc()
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
        return {
            "model": model,
            "rail_mask": f"0x{rail_mask:x}",
            "dual_rail_msvdd": bool(rail_mask & 0x2),
            "nvvdd_mv": {"current": nvvdd[0], "sensed": nvvdd[1], "vmin": nvvdd[2]} if nvvdd else None,
            "gpc_xbar_relation": rel_info,
            "domains": domains,
        }
    finally:
        rm.close()


class OverclockSession:
    """Context manager that applies requested RM offsets and restores the exact preimage."""

    def __init__(self, config: OverclockConfig, *, log_stream=None):
        self.config = config
        self._log = log_stream if log_stream is not None else sys.stderr
        self._rm: RmDevice | None = None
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
            raise OverclockError("RM overclock flags are supported on Linux only")
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            raise OverclockError("RM overclock flags require root privileges (sudo)")

        pci, minor, _ = resolve_visible_gpu_proc()
        self._rm = RmDevice(pci, minor)
        try:
            self._apply()
            atexit.register(self.restore)
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    prev = signal.getsignal(sig)
                    self._prev_handlers[sig] = prev
                    signal.signal(sig, self._on_signal)
                except (OSError, ValueError):
                    pass
        except Exception:
            self.restore()
            raise
        return self

    def _on_signal(self, signum: int, frame) -> None:
        self.restore()
        prev = self._prev_handlers.get(signum)
        if callable(prev):
            prev(signum, frame)
        raise SystemExit(128 + signum)

    def _apply(self) -> None:
        assert self._rm is not None
        cfg = self.config
        rail_mask = self._rm.get_volt_rail_mask()
        dual_rail = bool(rail_mask & 0x2)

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
                cfg.aux_clock_offset_mhz,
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
                if cfg.vcore_offset_mv is not None:
                    struct.pack_into("<i", patched, base + 16, cfg.vcore_offset_mv * 1000)
                    applied_notes.append(f"vcore={cfg.vcore_offset_mv:+d}mV")
                continue

            req_mhz = None
            if did == _DOMAIN_XBAR and cfg.xbar_clock_offset_mhz is not None:
                req_mhz = cfg.xbar_clock_offset_mhz
            elif did == _DOMAIN_SYS and cfg.sys_clock_offset_mhz is not None:
                req_mhz = cfg.sys_clock_offset_mhz
            elif did not in (_DOMAIN_XBAR, _DOMAIN_SYS, _DOMAIN_MCLK) and cfg.aux_clock_offset_mhz is not None:
                req_mhz = cfg.aux_clock_offset_mhz

            if req_mhz is not None:
                if not (rmin <= req_mhz <= rmax):
                    raise OverclockError(
                        f"domain {_DOMAIN_NAMES.get(did, did)} offset {req_mhz} MHz "
                        f"outside driver-reported range [{rmin}..{rmax}] MHz"
                    )
                patched[base + 8] = 0
                struct.pack_into("<i", patched, base + 12, req_mhz * 1000)
                applied_notes.append(f"{_DOMAIN_NAMES.get(did, f'd{did}')}={req_mhz:+d}MHz")

            if cfg.domain_volt_offset_mv is not None:
                rail_idx = 1 if dual_rail else 0
                struct.pack_into("<i", patched, base + 16 + 4 * rail_idx, cfg.domain_volt_offset_mv * 1000)
                applied_notes.append(
                    f"{_DOMAIN_NAMES.get(did, f'd{did}')}.r{rail_idx}={cfg.domain_volt_offset_mv:+d}mV"
                )

        if bytes(patched) != orig:
            self._rm.set_domains_control(bytes(patched))
            rb = self._rm.get_domains_control(self._dom_mask)
            if rb != bytes(patched):
                raise OverclockError("CLK_DOMAINS readback mismatch after SET_CONTROL")
            self._emit("applied " + " ".join(applied_notes))

    def restore(self) -> None:
        if self._restored:
            return
        self._restored = True
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):
                pass
        self._prev_handlers.clear()
        if self._rm is None:
            return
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

    def __exit__(self, kind, value, traceback) -> None:
        self.restore()
