"""Non-root real-time GPU hardware telemetry (Power, Core/VRAM/Hotspot Temp, Fan, Clocks, P-State, Vcore).

Pure Python standard library + ctypes bindings:
  1. NVML (`libnvidia-ml.so.1` on Linux, `nvml.dll` on Windows): board power,
     GPU core temperature, fan speed, SM/memory clocks, P-state, VRAM usage,
     and active hardware/thermal throttle flags.
  2. Linux NVAPI (`libnvidia-api.so.1`, non-root): dynamic thermal channel discovery
     via `NvAPI_GPU_ThermChannelGetInfo` v2 (0x0BC8163D / 0x00020AB0) and status
     via `NvAPI_GPU_ThermalGetSensors` (0x65FE3AAD / 0x000200A8) for GDDR7/GDDR6X
     VRAM junction temperature (`mem_temp_c`), high-precision GPU core temperature,
     and hotspot temperature when exposed by firmware.
  3. Linux NVIDIA RM read-only ioctl (non-root via `/dev/nvidiactl`, reusing
     `oc_ctrl.RmDevice`): live NVVDD core voltage (`vcore_mv`, `vcore_sensed_mv`,
     `vcore_vmin_mv`) and measured `XBAR`/`SYS` uncore clocks.

All probes are strictly read-only, bound to the single visible PCI-verified GPU,
and degrade gracefully to `None` when a sensor or library is unavailable.
"""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass
import os
import struct
import sys

# NVML constants
_NVML_TEMP_GPU = 0
_NVML_CLOCK_GRAPHICS = 0
_NVML_CLOCK_MEM = 2

# Non-idle NVML throttle reason bitmask (excludes GpuIdle=0x1, ApplicationsClocksSetting=0x2)
_THROTTLE_FLAGS = (
    (0x0000000000000004, "sw_power_cap"),
    (0x0000000000000008, "hw_slowdown"),
    (0x0000000000000010, "sync_boost"),
    (0x0000000000000020, "sw_thermal"),
    (0x0000000000000040, "hw_thermal"),
    (0x0000000000000080, "hw_power_brake"),
)

# Linux NVAPI interface IDs (read-only thermal telemetry)
_NVAPI_INITIALIZE = 0x0150E828
_NVAPI_ENUM_PHYSICAL_GPUS = 0xE5AC921F
_NVAPI_GPU_GET_BUS_ID = 0x1BE0B8E5
_NVAPI_GPU_GET_BUS_SLOT_ID = 0x2A0A350F
_NVAPI_GPU_THERM_CHANNEL_GET_INFO = 0x0BC8163D
_NVAPI_GPU_THERM_GET_SENSORS = 0x65FE3AAD

_NVAPI_THERM_INFO_V2_SIZE = 0x0AB0
_NVAPI_THERM_INFO_V2_VER = (2 << 16) | _NVAPI_THERM_INFO_V2_SIZE
_NVAPI_THERM_INFO_HDR = 0x28
_NVAPI_THERM_INFO_STRIDE = 0x54

_NVAPI_THERM_STATUS_V2_SIZE = 0x00A8
_NVAPI_THERM_STATUS_V2_VER = (2 << 16) | _NVAPI_THERM_STATUS_V2_SIZE
_NVAPI_THERM_STATUS_TEMPS_OFF = 0x28

_THERM_TARGET_GPU = 2
_THERM_TARGET_MEMORY = 4
_THERM_REL_GPU_CORE = 0x0
_THERM_REL_GPU_HOTSPOT = 0x1
_THERM_ACTIVE_FLAG_MASK = 0xC000


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


@dataclass(frozen=True)
class TelemetrySnapshot:
    power_w: float | None = None
    gpu_temp_c: float | None = None
    mem_temp_c: float | None = None
    hotspot_temp_c: float | None = None
    fan_pct: int | None = None
    sm_mhz: int | None = None
    mem_mhz: int | None = None
    pstate: int | None = None
    vcore_mv: float | None = None
    vcore_sensed_mv: float | None = None
    vcore_vmin_mv: float | None = None
    xbar_mhz: float | None = None
    sys_mhz: float | None = None
    vram_used_mib: int | None = None
    vram_total_mib: int | None = None
    throttle_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["throttle_reasons"] = list(self.throttle_reasons)
        return data


def _valid_temp(temp_c: float | None) -> float | None:
    if temp_c is None:
        return None
    # Filter unpopulated/firmware-masked sentinel values (e.g. 255.0C / 0xFF00 on Blackwell)
    if not (-40.0 <= temp_c <= 150.0):
        return None
    return round(float(temp_c), 2)


def decode_throttle_reasons(mask: int) -> tuple[str, ...]:
    if not mask:
        return ()
    return tuple(name for bit, name in _THROTTLE_FLAGS if mask & bit)


def parse_nvapi_therm_channels(info_buf: bytes) -> dict[str, int]:
    """Parse NvAPI_GPU_ThermChannelGetInfo v2 buffer into logical channel indices."""
    if len(info_buf) < _NVAPI_THERM_INFO_V2_SIZE:
        return {}
    mask = struct.unpack_from("<I", info_buf, 4)[0]
    channels: dict[str, int] = {}
    gpu_fallback: int | None = None
    mem_fallback: int | None = None
    for ch in range(32):
        if not (mask & (1 << ch)):
            continue
        off = _NVAPI_THERM_INFO_HDR + ch * _NVAPI_THERM_INFO_STRIDE
        if off + 0x24 > len(info_buf):
            break
        target = struct.unpack_from("<I", info_buf, off)[0]
        rel = struct.unpack_from("<I", info_buf, off + 4)[0]
        flags = struct.unpack_from("<I", info_buf, off + 0x20)[0]
        is_active = bool(flags & _THERM_ACTIVE_FLAG_MASK)
        if target == _THERM_TARGET_GPU:
            if rel == _THERM_REL_GPU_CORE and is_active and "gpu" not in channels:
                channels["gpu"] = ch
            elif rel == _THERM_REL_GPU_HOTSPOT and "hotspot" not in channels:
                channels["hotspot"] = ch
            elif is_active and gpu_fallback is None:
                gpu_fallback = ch
        elif target == _THERM_TARGET_MEMORY:
            if is_active and "mem" not in channels:
                channels["mem"] = ch
            elif mem_fallback is None:
                mem_fallback = ch
    if "gpu" not in channels and gpu_fallback is not None:
        channels["gpu"] = gpu_fallback
    if "mem" not in channels and mem_fallback is not None:
        channels["mem"] = mem_fallback
    return channels


def parse_nvapi_therm_status(status_buf: bytes, channels: dict[str, int]) -> tuple[float | None, float | None, float | None]:
    """Decode (gpu_temp_c, mem_temp_c, hotspot_temp_c) from Q24.8 NvAPI thermal status buffer."""
    if len(status_buf) < _NVAPI_THERM_STATUS_V2_SIZE:
        return None, None, None

    def _read_ch(key: str) -> float | None:
        ch = channels.get(key)
        if ch is None or not (0 <= ch < 32):
            return None
        raw = struct.unpack_from("<i", status_buf, _NVAPI_THERM_STATUS_TEMPS_OFF + ch * 4)[0]
        if raw == 0:
            return None
        return _valid_temp(raw / 256.0)

    return _read_ch("gpu"), _read_ch("mem"), _read_ch("hotspot")


def format_status_suffix(snap: TelemetrySnapshot | None, rate_th_s: float | None = None) -> str:
    """Format an ASCII-only status suffix for RateDisplay, omitting unavailable sensors."""
    if snap is None:
        return ""
    segments: list[str] = []

    if snap.power_w is not None and snap.power_w > 0.0:
        if rate_th_s is not None and rate_th_s > 0.0:
            segments.append(f"{snap.power_w:.1f}W {rate_th_s / snap.power_w:.2f} TH/W")
        else:
            segments.append(f"{snap.power_w:.1f}W")

    temps: list[str] = []
    if snap.gpu_temp_c is not None:
        temps.append(f"gpu {round(snap.gpu_temp_c):d}C")
    if snap.mem_temp_c is not None:
        temps.append(f"mem {round(snap.mem_temp_c):d}C")
    if snap.hotspot_temp_c is not None:
        temps.append(f"hot {round(snap.hotspot_temp_c):d}C")
    if temps:
        segments.append(" ".join(temps))

    if snap.fan_pct is not None:
        segments.append(f"fan {snap.fan_pct:d}%")

    if snap.sm_mhz is not None and snap.mem_mhz is not None:
        p_txt = f" P{snap.pstate:d}" if snap.pstate is not None else ""
        segments.append(f"{snap.sm_mhz:d}/{snap.mem_mhz:d}MHz{p_txt}")
    elif snap.sm_mhz is not None:
        segments.append(f"{snap.sm_mhz:d}MHz")

    if snap.vcore_mv is not None and snap.vcore_mv > 0.0:
        segments.append(f"{round(snap.vcore_mv):d}mV")

    if snap.throttle_reasons:
        segments.append("thr:" + ",".join(snap.throttle_reasons))

    return " | ".join(segments)


def _load_nvml_library():
    candidates = ("libnvidia-ml.so.1", "libnvidia-ml.so") if sys.platform != "win32" else ("nvml.dll",)
    for name in candidates:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _load_nvapi_library():
    if sys.platform != "linux":
        return None
    for name in ("libnvidia-api.so.1", "/usr/lib/x86_64-linux-gnu/libnvidia-api.so.1", "/usr/lib64/libnvidia-api.so.1"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


class _NvapiThermalReader:
    """Non-root Linux libnvidia-api.so.1 thermal channel reader bound by PCI bus/slot."""

    def __init__(self, pci: tuple[int, int, int]):
        self._handle = None
        self._tstat = None
        self._mask = 0
        self._channels: dict[str, int] = {}
        lib = _load_nvapi_library()
        if lib is None or not hasattr(lib, "nvapi_QueryInterface"):
            return
        try:
            qi = lib.nvapi_QueryInterface
            qi.argtypes = [ctypes.c_uint32]
            qi.restype = ctypes.c_void_p

            def _fn(fid, restype, argtypes):
                ptr = qi(fid)
                return ctypes.CFUNCTYPE(restype, *argtypes)(ptr) if ptr else None

            fn_init = _fn(_NVAPI_INITIALIZE, ctypes.c_int, [])
            fn_enum = _fn(_NVAPI_ENUM_PHYSICAL_GPUS, ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)])
            fn_bus = _fn(_NVAPI_GPU_GET_BUS_ID, ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)])
            fn_slot = _fn(_NVAPI_GPU_GET_BUS_SLOT_ID, ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)])
            fn_tinfo = _fn(_NVAPI_GPU_THERM_CHANNEL_GET_INFO, ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p])
            fn_tstat = _fn(_NVAPI_GPU_THERM_GET_SENSORS, ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p])
            if not (fn_init and fn_enum and fn_bus and fn_tinfo and fn_tstat):
                return
            if fn_init() != 0:
                return
            handles = (ctypes.c_void_p * 64)()
            count = ctypes.c_uint32(0)
            if fn_enum(handles, ctypes.byref(count)) != 0:
                return
            _, target_bus, target_slot = pci
            chosen = None
            for i in range(int(count.value)):
                bus = ctypes.c_uint32(0)
                if fn_bus(handles[i], ctypes.byref(bus)) != 0:
                    continue
                if int(bus.value) != target_bus:
                    continue
                if fn_slot is not None:
                    slot = ctypes.c_uint32(0)
                    if fn_slot(handles[i], ctypes.byref(slot)) == 0 and int(slot.value) != target_slot:
                        continue
                chosen = handles[i]
                break
            if chosen is None:
                return
            info_buf = (ctypes.c_ubyte * _NVAPI_THERM_INFO_V2_SIZE)()
            struct.pack_into("<I", info_buf, 0, _NVAPI_THERM_INFO_V2_VER)
            if fn_tinfo(chosen, info_buf) != 0:
                return
            raw_info = bytes(info_buf)
            mask = struct.unpack_from("<I", raw_info, 4)[0]
            channels = parse_nvapi_therm_channels(raw_info)
            if not mask or not channels:
                return
            self._lib = lib  # keep shared object referenced
            self._handle = chosen
            self._tstat = fn_tstat
            self._mask = mask
            self._channels = channels
        except Exception:
            self._handle = None
            self._tstat = None

    @property
    def available(self) -> bool:
        return self._handle is not None and self._tstat is not None

    def read_temps(self) -> tuple[float | None, float | None, float | None]:
        if not self.available:
            return None, None, None
        try:
            buf = (ctypes.c_ubyte * _NVAPI_THERM_STATUS_V2_SIZE)()
            struct.pack_into("<II", buf, 0, _NVAPI_THERM_STATUS_V2_VER, self._mask)
            if self._tstat(self._handle, buf) != 0:
                return None, None, None
            return parse_nvapi_therm_status(bytes(buf), self._channels)
        except Exception:
            return None, None, None


class GpuTelemetry:
    """Read-only multi-source telemetry sampler bound to one visible NVIDIA GPU."""

    def __init__(self, *, device: int | None = None, include_uncore: bool = False):
        self.device = device
        self.include_uncore = include_uncore
        self._nvml = None
        self._nvml_dev = ctypes.c_void_p()
        self._nvml_inited = False
        self._nvapi: _NvapiThermalReader | None = None
        self._rm = None
        self._pci: tuple[int, int, int] | None = None
        self._opened = False

    def open(self) -> bool:
        if self._opened:
            return self.available
        self._opened = True

        minor: int | None = None
        if sys.platform == "linux":
            try:
                import oc_ctrl
                self._pci, minor, _ = oc_ctrl.resolve_visible_gpu_proc(device=self.device)
            except Exception:
                self._pci = None

        # 1. NVML (Linux PCI-bound or Windows ordinal/UUID-bound)
        lib = _load_nvml_library()
        if lib is not None:
            try:
                if lib.nvmlInit_v2() == 0:
                    self._nvml = lib
                    self._nvml_inited = True
                    dev = ctypes.c_void_p()
                    rc = -1
                    if self._pci is not None:
                        bdf = f"{self._pci[0]:04x}:{self._pci[1]:02x}:{self._pci[2]:02x}.0".encode("ascii")
                        rc = lib.nvmlDeviceGetHandleByPciBusId_v2(bdf, ctypes.byref(dev))
                    else:
                        rc = self._resolve_nvml_fallback(lib, dev)
                    if rc == 0:
                        self._nvml_dev = dev
                    else:
                        self._close_nvml()
            except Exception:
                self._close_nvml()

        # 2. Linux NVAPI (non-root GDDR7/GDDR6X VRAM temp + high-res GPU temp + hotspot)
        if self._pci is not None:
            try:
                reader = _NvapiThermalReader(self._pci)
                if reader.available:
                    self._nvapi = reader
            except Exception:
                self._nvapi = None

        # 3. Linux RM read-only handle (non-root Vcore mV + optional XBAR/SYS MHz)
        if sys.platform == "linux" and self._pci is not None and minor is not None:
            try:
                import oc_ctrl
                policy = oc_ctrl.classify_driver_branch(oc_ctrl.detect_driver_version())
                if policy.allows_rm_write:
                    self._rm = oc_ctrl.RmDevice(self._pci, minor)
            except Exception:
                self._rm = None

        return self.available

    def _resolve_nvml_fallback(self, lib, dev_out: ctypes.c_void_p) -> int:
        idx = 0 if self.device is None else int(self.device)
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            tokens = [t.strip() for t in vis.split(",") if t.strip()]
            if idx >= len(tokens):
                return -1
            chosen = tokens[idx]
            if chosen.startswith("GPU-"):
                return int(lib.nvmlDeviceGetHandleByUUID(chosen.encode("ascii"), ctypes.byref(dev_out)))
            if chosen.isdigit():
                idx = int(chosen)
            else:
                return -1
        return int(lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(dev_out)))

    def _close_nvml(self) -> None:
        if self._nvml_inited and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        self._nvml_inited = False
        self._nvml = None
        self._nvml_dev = ctypes.c_void_p()

    def close(self) -> None:
        if self._rm is not None:
            try:
                self._rm.close()
            except Exception:
                pass
            self._rm = None
        self._nvapi = None
        self._close_nvml()

    def __enter__(self) -> "GpuTelemetry":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def available(self) -> bool:
        return bool(self._nvml_inited or (self._nvapi and self._nvapi.available) or self._rm is not None)

    def sample(self) -> TelemetrySnapshot | None:
        if not self._opened:
            self.open()
        if not self.available:
            return None

        power_w: float | None = None
        gpu_temp_c: float | None = None
        mem_temp_c: float | None = None
        hotspot_temp_c: float | None = None
        fan_pct: int | None = None
        sm_mhz: int | None = None
        mem_mhz: int | None = None
        pstate: int | None = None
        vram_used_mib: int | None = None
        vram_total_mib: int | None = None
        throttle_reasons: tuple[str, ...] = ()

        if self._nvml_inited and self._nvml is not None:
            lib, dev = self._nvml, self._nvml_dev
            u32 = ctypes.c_uint(0)
            if lib.nvmlDeviceGetPowerUsage(dev, ctypes.byref(u32)) == 0:
                power_w = round(u32.value / 1000.0, 2)
            if lib.nvmlDeviceGetTemperature(dev, _NVML_TEMP_GPU, ctypes.byref(u32)) == 0:
                gpu_temp_c = _valid_temp(float(u32.value))
            if lib.nvmlDeviceGetFanSpeed(dev, ctypes.byref(u32)) == 0:
                fan_pct = int(u32.value)
            if lib.nvmlDeviceGetClockInfo(dev, _NVML_CLOCK_GRAPHICS, ctypes.byref(u32)) == 0:
                sm_mhz = int(u32.value)
            if lib.nvmlDeviceGetClockInfo(dev, _NVML_CLOCK_MEM, ctypes.byref(u32)) == 0:
                mem_mhz = int(u32.value)
            if hasattr(lib, "nvmlDeviceGetPerformanceState"):
                if lib.nvmlDeviceGetPerformanceState(dev, ctypes.byref(u32)) == 0 and u32.value <= 15:
                    pstate = int(u32.value)
            if hasattr(lib, "nvmlDeviceGetMemoryInfo"):
                mem = _NvmlMemory()
                if lib.nvmlDeviceGetMemoryInfo(dev, ctypes.byref(mem)) == 0:
                    vram_used_mib = int(mem.used // (1024 * 1024))
                    vram_total_mib = int(mem.total // (1024 * 1024))
            if hasattr(lib, "nvmlDeviceGetCurrentClocksThrottleReasons"):
                u64 = ctypes.c_ulonglong(0)
                if lib.nvmlDeviceGetCurrentClocksThrottleReasons(dev, ctypes.byref(u64)) == 0:
                    throttle_reasons = decode_throttle_reasons(int(u64.value))

        if self._nvapi is not None:
            nv_gpu, nv_mem, nv_hot = self._nvapi.read_temps()
            if nv_gpu is not None:
                gpu_temp_c = nv_gpu
            if nv_mem is not None:
                mem_temp_c = nv_mem
            if nv_hot is not None:
                hotspot_temp_c = nv_hot

        vcore_mv = vcore_sensed_mv = vcore_vmin_mv = None
        xbar_mhz = sys_mhz = None
        if self._rm is not None:
            try:
                nv = self._rm.get_nvvdd_status_mv()
                if nv is not None:
                    vcore_mv = round(nv[0], 2)
                    vcore_sensed_mv = round(nv[1], 2)
                    vcore_vmin_mv = round(nv[2], 2)
                if self.include_uncore:
                    xb = self._rm.measure_freq_mhz(1 << 1)
                    sy = self._rm.measure_freq_mhz(1 << 2)
                    xbar_mhz = round(xb, 1) if xb is not None else None
                    sys_mhz = round(sy, 1) if sy is not None else None
            except Exception:
                pass

        return TelemetrySnapshot(
            power_w=power_w,
            gpu_temp_c=gpu_temp_c,
            mem_temp_c=mem_temp_c,
            hotspot_temp_c=hotspot_temp_c,
            fan_pct=fan_pct,
            sm_mhz=sm_mhz,
            mem_mhz=mem_mhz,
            pstate=pstate,
            vcore_mv=vcore_mv,
            vcore_sensed_mv=vcore_sensed_mv,
            vcore_vmin_mv=vcore_vmin_mv,
            xbar_mhz=xbar_mhz,
            sys_mhz=sys_mhz,
            vram_used_mib=vram_used_mib,
            vram_total_mib=vram_total_mib,
            throttle_reasons=throttle_reasons,
        )


def query_telemetry(device: int | None = None) -> dict[str, object]:
    """Return a JSON-serializable read-only snapshot of live GPU telemetry."""
    with GpuTelemetry(device=device, include_uncore=True) as tel:
        snap = tel.sample()
    if snap is None:
        return {"available": False}
    out = snap.to_dict()
    out["available"] = True
    out["status_line"] = format_status_suffix(snap)
    return out
