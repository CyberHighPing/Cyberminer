"""Run selected Qwen text MLP projections through Pearl's official testnet2 CUDA forward.

This eager, single-stream adapter consumes a privately issued live job and returns
the mined GEMM's BF16 output to the HF model. A genuine proof is saved privately
for the separate testnet2 submitter. This module makes no gateway submissions.
"""

import base64
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile
import time

DEFAULT_PEARL_COMMIT = "11956cb9c42a1b22ba6301a724b6dace9a1384fd"
PEARL_COMMIT = os.environ.get("PEARL_PIN", DEFAULT_PEARL_COMMIT).strip() or DEFAULT_PEARL_COMMIT
PEARL_NETWORK = os.environ.get("PEARL_NETWORK", "testnet2").strip() or "testnet2"
MODEL = os.environ.get("PEARL_MODEL_REV", "").strip()
FP8_HEIGHT = 150283


def available_bytes():
    with open("/proc/meminfo", encoding="ascii") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))


class _StateCache:
    """Only holds prepared states. Evicted owners are fenced before release."""

    def __init__(self, limit, drain, stats, reclaim=None):
        self.limit = limit
        self.drain = drain
        self.stats = stats
        self.reclaim = reclaim
        self.states = OrderedDict()

    def evict(self, name=None):
        self.drain(True)
        if name is None:
            self.states.popitem(last=False)
        else:
            del self.states[name]
        self.stats.state_evictions += 1

    def make_room(self, required, reserve, protected=None):
        if not reserve or available_bytes() >= reserve + required:
            return
        if self.reclaim is not None:
            self.reclaim()
        while available_bytes() < reserve + required:
            victim = next((name for name in self.states if name != protected), None)
            if victim is None:
                raise MemoryError("A new B state would encroach on the unified-memory reserve")
            self.evict(victim)
            if self.reclaim is not None:
                self.reclaim()

    def acquire(self, name, create, required=0, reserve=0):
        if name in self.states:
            self.states.move_to_end(name)
            return self.states[name]
        if len(self.states) == self.limit:
            self.evict()
        self.make_room(required, reserve)
        start = time.monotonic()
        value = create()
        self.stats.state_build_seconds += time.monotonic() - start
        self.states[name] = value
        self.stats.state_builds += 1
        self.stats.peak_resident_states = max(self.stats.peak_resident_states, len(self.states))
        return value


class BudgetHeadroomError(MemoryError):
    """The byte-budget preflight rejected a projection before its GPU launch."""

    def __init__(self, detail):
        self.detail = detail
        super().__init__("Unified-memory headroom precheck: " + json.dumps(detail, sort_keys=True))


def native_projection_bytes(m, n, k, contiguous):
    """Estimate live scratch for a dense FP8 fallback GEMM plus allocator headroom."""
    codes = m*k
    row_scales = 4*m*((k+127)//128)
    output = 2*m*n
    contiguous_input = 0 if contiguous else 2*m*k
    return codes + row_scales + output + contiguous_input + 64*2**20


def compact_b_storage_bytes(n, k):
    """Retained tensor storage in the fixed dense rank-32 compact B layout (11956cb)."""
    return n*k + 132*n + 64*k + 96


def _decoder_group(name):
    prefix, marker, rest = name.partition(".layers.")
    return prefix + marker + rest.split(".", 1)[0] if marker else name


def compact_b_plan(shapes, byte_limit, count_limit, policy="fewest_rebuilds"):
    """Select fixed resident owners, reserving one slot for the largest streamed projection."""
    if policy not in ("fewest_rebuilds", "work_per_byte", "grouped_layers"):
        raise ValueError("Unknown compact B residency policy")
    sizes = {name: compact_b_storage_bytes(n, k) for name,(n,k) in shapes.items()}
    largest = max(sizes.values())
    if byte_limit < largest:
        raise ValueError(f"Compact B budget must fit the largest single state ({largest} bytes)")
    if len(sizes) <= count_limit and sum(sizes.values()) <= byte_limit:
        return sizes, set(sizes)
    space = byte_limit - largest
    slots = count_limit - 1
    if policy == "grouped_layers":
        # Budget even for a block whose permanent operands were demoted under pressure.
        groups = {}
        for name, size in sizes.items():
            groups.setdefault(_decoder_group(name), []).append(size)
        space = byte_limit - max(map(sum, groups.values()))
        slots = count_limit - max(map(len, groups.values()))
        if space < 0 or slots < 0:
            raise ValueError("The grouped cache must accommodate at least one complete decoder block")
    keep = set()
    # Every miss launches the full B preparation. Smallest first retains the most
    # owners, while work_per_byte prioritizes reusing matrix work per retained byte.
    # Both break ties in the declared projection order rather than runtime LRU order.
    order = (sorted(sizes, key=sizes.get) if policy in ("fewest_rebuilds", "grouped_layers")
             else sorted(sizes, key=lambda x: -(math.prod(shapes[x]) / sizes[x])))
    for name in order:
        if len(keep) < slots and sizes[name] <= space:
            keep.add(name)
            space -= sizes[name]
    return sizes, keep


class _ByteBoundCompactCache(_StateCache):
    def __init__(self, shapes, byte_limit, count_limit, drain, stats, reclaim, pending_for,
                 free_bytes=available_bytes, *, policy="fewest_rebuilds", settle_seconds=0.35,
                 clock=time.monotonic, sleep=time.sleep, allocator_stats=None):
        super().__init__(count_limit, drain, stats, reclaim)
        self.byte_limit = byte_limit
        self.sizes, self.keep = compact_b_plan(shapes, byte_limit, count_limit, policy)
        self.working = {}
        self.decoder_names = {n:_decoder_group(n) for n in shapes} if policy == "grouped_layers" else {}
        self.active_decoder = None
        self.prepared_names = set()
        self.pending_for = pending_for
        self.free_bytes = free_bytes
        self.clock, self.sleep = clock, sleep
        self.settle_seconds = settle_seconds
        self.retry_after = 0.
        self.allocator_stats = allocator_stats
        self.report = {"strategy":policy, "limit_bytes": byte_limit, "planned_retained_layers": len(self.keep),
                       "planned_streamed_layers":len(self.sizes)-len(self.keep),
                       "planned_retained_bytes": sum(self.sizes[n] for n in self.keep),
                       "largest_state_bytes": max(self.sizes.values()), "resident_hits": 0,
                       "temporary_builds": 0, "temporary_releases": 0, "pressure_demotions": 0,
                       "pressure_reclaims": 0, "pressure_waits":0, "pressure_wait_seconds":0.,
                       "pressure_precheck_failures":0, "last_failed_precheck":None,
                       "soft_target_misses":0, "peak_retained_bytes": 0, "peak_total_bytes": 0,
                       "resident_b_preparations":0, "streaming_b_preparations":0,
                       "resident_b_rebuilds_after_first":0, "streaming_b_rebuilds_after_first":0}
        stats.compact_b_budget = self.report

    @property
    def transient(self):
        return next(iter(self.working), None)

    def _drop(self, name):
        owner = self.states[name]
        event = self.pending_for(owner)
        if event is not None:
            # All launches use one enforced stream. The last event for this owner
            # completes its earlier work too. Consume its proof/hit before release.
            if not event.query():
                event.synchronize()
            self.drain(False)
            if self.pending_for(owner) is not None:
                raise RuntimeError("A B owner is still needed by the proof queue")
        del self.states[name]
        # End CUDA ownership even if a caller still holds the inexpensive layer shell.
        # All launches that referenced this B and their proof openings completed above.
        owner.ctx = owner.anchor = None
        owner.bytes_retained = 0
        if name in self.working:
            del self.working[name]
            self.report["temporary_releases"] += 1
        else:
            # A pressure-demoted layer stays on the streaming path for this request.
            self.keep.remove(name)
            self.report["pressure_demotions"] += 1
        self.stats.state_evictions += 1

    def release_ready(self, *, final=False):
        if self.decoder_names and not final:
            return
        for name in tuple(self.working):
            if self.pending_for(self.states[name]) is None:
                self._drop(name)

    def discard_unprepared(self, name):
        owner = self.states.get(name)
        if owner is None or owner.ctx is not None:
            return
        if owner.bytes_retained or self.pending_for(owner) is not None:
            raise RuntimeError("An unprepared B shell has live GPU ownership")
        del self.states[name]
        if name in self.working:
            del self.working[name]
            self.report["temporary_releases"] += 1
        self.stats.state_evictions += 1

    def make_room(self, required, reserve, protected=None, *, soft=False):
        if required < 0 or reserve < 0:
            raise ValueError("Memory headroom must be nonnegative")
        if not reserve:
            return True
        minimum = reserve + required
        available = self.free_bytes()
        if available >= minimum:
            return True
        can_settle = self.clock() >= self.retry_after
        if can_settle or any(name != protected for name in self.states):
            self.reclaim()
            self.report["pressure_reclaims"] += 1
            available = self.free_bytes()
        while available < minimum:
            # Release the temporary owner first, then the latest resident owners.
            names = list(self.working) + [name for name in reversed(self.states) if name not in self.working]
            freed = 0
            candidates = [name for name in names if name != protected]
            if not candidates:
                break
            for name in candidates:
                freed += self.states[name].bytes_retained
                self._drop(name)
                if freed >= minimum - available:
                    break
            self.reclaim()
            self.report["pressure_reclaims"] += 1
            available = self.free_bytes()
        if available < minimum and soft:
            self.report["soft_target_misses"] += 1
            return False
        if available < minimum and can_settle and self.settle_seconds:
            # Allocator blocks, Python cycles and the unified-memory counters can
            # retire after the last owner fence. Do this only at real exhaustion.
            import gc
            started = self.clock()
            self.drain(True)
            gc.collect()
            self.reclaim()
            self.report["pressure_reclaims"] += 1
            available = self.free_bytes()
            deadline = started + self.settle_seconds
            while available < minimum and self.clock() < deadline:
                self.sleep(min(0.05, max(0., deadline-self.clock())))
                available = self.free_bytes()
            self.report["pressure_waits"] += 1
            self.report["pressure_wait_seconds"] += self.clock()-started
            self.retry_after = self.clock()+1.0
        if available < minimum:
            info = dict(available_bytes=available, reserve_bytes=reserve, required_bytes=required,
                        shortfall_bytes=minimum-available, remaining_layers=len(self.states),
                        retained_bytes=sum(owner.bytes_retained for owner in self.states.values()))
            if self.allocator_stats is not None:
                info.update(self.allocator_stats())
            self.report["pressure_precheck_failures"] += 1
            self.report["last_failed_precheck"] = info
            raise BudgetHeadroomError(info)
        return True

    def acquire(self, name, create, required=0, reserve=0):
        # A temporary projection never displaces a resident merely by being visited.
        # Unrelated resident hits need not wait for an outstanding temporary launch.
        if self.decoder_names:
            decoder = self.decoder_names[name]
            if decoder != self.active_decoder:
                for old in tuple(self.working):
                    self._drop(old)
                self.active_decoder = decoder
        else:
            self.release_ready()
            if name not in self.keep and self.transient is not None:
                self._drop(self.transient)
        self.make_room(required, reserve, protected=name)
        if name in self.states:
            self.report["resident_hits"] += 1
            return self.states[name]
        started = time.monotonic()
        owner = create()
        self.stats.state_build_seconds += time.monotonic() - started
        self.states[name] = owner
        if name not in self.keep:
            self.working[name] = None
            self.report["temporary_builds"] += 1
        self.stats.state_builds += 1
        self.stats.peak_resident_states = max(self.stats.peak_resident_states, len(self.states))
        return owner

    def checked_context(self, name, owner, preparations=0):
        if self.states.get(name) is not owner or owner.bytes_retained != self.sizes[name]:
            raise RuntimeError("Observed compact B tensor storage differs from the pinned budget plan")
        total = sum(x.bytes_retained for x in self.states.values())
        if total > self.byte_limit or len(self.states) > self.limit:
            raise RuntimeError("Compact B resident or streaming state exceeded its budget")
        if preparations not in (0, 1):
            raise RuntimeError("Unexpected number of official B preparations for one projection")
        if preparations:
            route = "streaming" if name in self.working else "resident"
            self.report[route + "_b_preparations"] += 1
            if name in self.prepared_names:
                self.report[route + "_b_rebuilds_after_first"] += 1
            self.prepared_names.add(name)
        streamed = sum(self.states[n].bytes_retained for n in self.working)
        self.report["peak_total_bytes"] = max(self.report["peak_total_bytes"], total)
        self.report["peak_retained_bytes"] = max(self.report["peak_retained_bytes"], total - streamed)
        return total


PACKAGES = ("miner-base", "miner-utils", "pearl-gateway", "pearl-gemm", "vllm-miner")
GPU_DEPS = (
    "torch",
    "nvidia-cutlass-dsl",
    "quack-kernels",
    "apache-tvm-ffi",
    "cuda-python",
    "blake3",
    "pydantic",
    "pydantic-settings",
    "loguru",
    "PyYAML",
)


def _find_verifier_so(build: Path) -> Path:
    native_env = os.environ.get("PEARL_NATIVE_DIR", "").strip()
    search_dirs = []
    if native_env:
        search_dirs.append(Path(native_env).expanduser().resolve(strict=True))
    py_dir = build / "python"
    if py_dir.is_dir():
        search_dirs.append(py_dir.resolve(strict=True))
    for d in search_dirs:
        direct = d / "pearl_mining.so"
        if direct.is_file() and not direct.is_symlink():
            return direct
        matches = sorted(p for p in d.glob("pearl_mining*.so") if p.is_file() and not p.is_symlink())
        if len(matches) == 1:
            return matches[0]
    raise FileNotFoundError(
        "Could not locate official pearl_mining*.so; set PEARL_NATIVE_DIR or place it under PEARL_BUILD_DIR/python/"
    )


def build_paths(build):
    build = Path(build).expanduser().resolve(strict=True)
    expected_pin = os.environ.get("PEARL_PIN", PEARL_COMMIT).strip() or PEARL_COMMIT
    pin_file = build / ".pin"
    if pin_file.is_file() and pin_file.read_text(encoding="utf-8").strip() != expected_pin:
        raise ValueError("Pearl build does not match the pinned revision")
    src = build / "source" / "miner"
    if not src.is_dir():
        src = build / "miner"
    roots = [(src / package / "src").resolve(strict=True) for package in PACKAGES]
    extension = _find_verifier_so(build)
    expected = os.environ.get("PEARL_VERIFIER_SHA256", "").strip().lower()
    att_file = build / "state" / "source-inputs.json"
    if not expected and att_file.is_file():
        attestation = json.loads(att_file.read_bytes())
        expected = attestation["artifacts"]["official_python_module"]["sha256"].strip().lower()
    if expected:
        with extension.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest().lower() != expected:
                raise ValueError("Official verifier differs from the pinned build digest")
    return roots, extension


def check_build(build):
    roots, extension = build_paths(build)
    versions = {}
    for name in GPU_DEPS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "commit": os.environ.get("PEARL_PIN", PEARL_COMMIT).strip() or PEARL_COMMIT,
        "source_packages": len(roots),
        "verifier_sha256_checked": extension.is_file(),
        "distributions": versions,
        "gpu_launched": False,
    }


def check_job(job, *, allow_pool_target: bool = False):
    """Verify the issued header window and the target encoded by its actual nBits."""
    header = bytes(job.incomplete_header_bytes)
    ancestors = [bytes(part) for part in job.ancestor_headers]
    if int(job.cert_version) != 4 or len(header) != 76 or not 1 <= len(ancestors) <= 4:
        raise ValueError("Invalid V4 job or ancestor window")
    parent = header[4:36]
    for ancestor in ancestors:
        if len(ancestor) != 108 or hashlib.sha256(hashlib.sha256(ancestor).digest()).digest() != parent:
            raise ValueError("Unlinked V4 ancestors")
        parent = ancestor[4:36]
    bits = int.from_bytes(header[72:76], "little")
    size, mantissa = bits >> 24, bits & 0x7FFFFF
    target = mantissa << (8 * (size - 3)) if size >= 3 else mantissa >> (8 * (3 - size))
    if bits & 0x800000 or not 0 < target < (1 << 256):
        raise ValueError("Job target differs from its header or is invalid")
    if allow_pool_target:
        if type(job.target) is not int or not target <= job.target < (1 << 256):
            raise ValueError("Pool job target must be at least as easy as header nBits")
    elif job.target != target:
        raise ValueError("Job target differs from its header or is invalid")


def _stamp(item):
    return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns


class _IssueReader:
    """Validate atomically replaced issue/heartbeat files as one observed pair."""

    def __init__(self, path, parse, validate, stats, wait_seconds=4.0, poll=0.05, revalidate_cap_s=0.10):
        self.path = path
        self.heartbeat = path.with_suffix(".heartbeat.json")
        self.parse, self.validate, self.stats = parse, validate, stats
        self.wait_seconds, self.poll = wait_seconds, poll
        self.revalidate_cap_s = float(revalidate_cap_s)
        self.stamp = self.value = None
        self.revalidate_at = 0.0

    def _pair(self):
        issue_stamp = _stamp(self.path.stat())
        try:
            pulse = _stamp(self.heartbeat.stat())
        except FileNotFoundError:
            pulse = None  # Frozen/offline validators have no adjacent heartbeat.
        return issue_stamp, pulse

    def get(self):
        start = time.monotonic()
        deadline = start + self.wait_seconds
        waiting = False
        while True:
            try:
                stamp = self._pair()
                if not waiting and stamp == self.stamp and (
                    stamp[1] is None or time.monotonic() < self.revalidate_at
                ):
                    return self.value
                with self.path.open("rb") as f:
                    file_stamp = _stamp(os.fstat(f.fileno()))
                    new = json.load(f)
                expected_net = os.environ.get("PEARL_NETWORK", PEARL_NETWORK).strip() or PEARL_NETWORK
                expected_pin = os.environ.get("PEARL_PIN", PEARL_COMMIT).strip() or PEARL_COMMIT
                expected_model = os.environ.get("PEARL_MODEL_REV", MODEL).strip()
                net_ok = new.get("network") == expected_net
                pin_ok = new.get("pin") == expected_pin
                model_val = new.get("model")
                model_ok = (model_val == expected_model) if expected_model else (isinstance(model_val, str) and bool(model_val))
                height = new.get("height")
                height_ok = (
                    type(height) is int
                    and (height > FP8_HEIGHT if expected_net == "testnet2" else height >= 1)
                )
                if not (net_ok and pin_ok and model_ok and height_ok):
                    raise ValueError("Unexpected chain, build, model or height in issue")
                next_job = self.parse(new["job"])
                check_job(next_job)
                # Only these explicit liveness failures may be retried.
                try:
                    valid_for = self.validate(new)
                except ValueError as exc:
                    if str(exc) not in ("stale or unconfirmed testnet2 job", "stale issued job"):
                        raise
                    raise _PendingIssue(str(exc)) from exc
                after = self._pair()
                if after != stamp or file_stamp != after[0]:
                    raise _PendingIssue("testnet2 issue changed during validation")
            except (FileNotFoundError, _PendingIssue) as exc:
                if isinstance(exc, FileNotFoundError) and exc.filename not in (str(self.path),str(self.heartbeat)):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError("stale or unconfirmed testnet2 job") from exc
                waiting = True
                time.sleep(min(self.poll, remaining))
                continue
            self.stamp, self.value = after, (new, next_job)
            cap = self.revalidate_cap_s
            interval = min(cap, max(0.0, valid_for)) if type(valid_for) in (float, int) else cap
            self.revalidate_at = start + interval
            if waiting:
                self.stats.issue_sync_recoveries += 1
                self.stats.issue_wait_seconds += time.monotonic() - start
            if new["height"] not in self.stats.template_heights:
                self.stats.template_heights.append(new["height"])
            return self.value


class _PendingIssue(Exception):
    pass


class _TileLedgerOwner:
    def __init__(self, ledger):
        self.ledger, self.aborted = ledger, False

    def completed(self, *args, **kwargs):
        if self.aborted:
            return
        if self.ledger._owner is not self:
            raise RuntimeError("Late diagnostic completion from a different forward")
        self.ledger.completed(*args, **kwargs)


class ForwardTileLedger:
    """Capture each explicitly scoped forward in its own dictionary."""

    def __init__(self, projections=None):
        self.names = None
        if projections is not None:
            self.bind(projections)
        self.rows = {}
        self._pending = set()
        self._owner = None

    def bind(self, projections):
        names = frozenset(projections)
        if not names or (self.names is not None and self.names != names):
            raise ValueError("Diagnostic projection set differs from the bound model")
        self.names = names

    @contextmanager
    def forward(self):
        if self._owner is not None or self.names is None:
            raise RuntimeError("Bind the ledger to the adapter and use nonoverlapping forward scopes")
        self.rows = {}
        self._pending = set()
        self._owner = _TileLedgerOwner(self)
        try:
            yield self
            if self._pending or set(self.rows) != self.names:
                raise RuntimeError("Incomplete diagnostic forward; flush the outstanding model launches")
        except BaseException:
            self._owner.aborted = True
            self.rows.clear()
            self._pending.clear()
            raise
        finally:
            self._owner = None

    def begin(self, name):
        if self._owner is None:
            return None
        if name not in self.names or name in self._pending or name in self.rows:
            raise RuntimeError(f"Unexpected or duplicate diagnostic projection {name}")
        self._pending.add(name)
        return self._owner

    def completed(self, name, *, actual_rows, bucket, tile_rows, tile_cols, n, k,
                  used_mask, new_mask, valid_key, native_rows, reason, header=None, pow_key=None):
        if self._owner is None or name not in self._pending:
            raise RuntimeError("Completion did not belong to the diagnostic forward")
        if (actual_rows > bucket or not 0 <= native_rows <= actual_rows
                or min(tile_rows, tile_cols, n, k) < 1 or n % tile_cols):
            raise ValueError("Invalid ledger geometry")
        real_mask = (1 << (actual_rows // tile_rows)) - 1
        eligible = used_mask if valid_key else 0
        if (min(used_mask, new_mask) < 0 or used_mask & ~real_mask or new_mask & ~eligible
                or used_mask.bit_count() * tile_rows > actual_rows - native_rows):
            raise ValueError("Diagnostic mask would include a padded, native or uncredited row group")
        if native_rows == actual_rows:
            disposition = "native_whole"
        elif not used_mask:
            disposition = "no_complete_tiles"
        elif not valid_key:
            disposition = "invalid_key"
        elif native_rows:
            disposition = "partial"
        else:
            disposition = "mined"
        self.rows[name] = {"used_mask": used_mask, "eligible_mask": eligible, "new_mask": new_mask,
                           "valid_key": bool(valid_key), "actual_rows": actual_rows, "bucket": bucket,
                           "tile_rows": tile_rows, "tile_cols": tile_cols, "n": n, "k": k,
                           "native_rows": native_rows, "disposition": disposition, "reason": reason,
                           "header_sha256": (None if header is None else hashlib.sha256(header).hexdigest()),
                           "pow_key_sha256": (None if pow_key is None else hashlib.sha256(pow_key).hexdigest())}
        self._pending.remove(name)


def select_bucket(tokens, min_tokens, buckets):
    if tokens < min_tokens:
        return None
    for bucket in buckets:
        if tokens <= bucket:
            return bucket
    raise ValueError(f"{tokens} tokens exceeds the largest configured bucket")


@dataclass
class RunStats:
    mined_forwards: int = 0
    native_small_forwards: int = 0
    real_macs: int = 0
    completed_padded_macs: int = 0
    unique_completed_work: int = 0
    expected_difficulty_hits: float = 0.0
    repeated_forwards: int = 0
    difficulty_hits: int = 0
    policy_filtered: int = 0
    template_current_at_end: bool | None = None
    forwards_by_layer: dict = field(default_factory=dict)
    real_macs_by_layer: dict = field(default_factory=dict)
    completed_macs_by_layer: dict = field(default_factory=dict)
    unique_macs_by_layer: dict = field(default_factory=dict)
    unique_expected_hits_by_layer: dict = field(default_factory=dict)
    key_diagnostic_report: dict = field(default_factory=dict)
    numeric_guard_report: dict = field(default_factory=dict)
    row_guard_report: dict = field(default_factory=dict)
    attempted_row_guard_macs_by_layer: dict = field(default_factory=dict)
    native_guard_forwards: int = 0
    native_guard_macs_by_layer: dict = field(default_factory=dict)
    discarded_mined_forwards: int = 0
    discarded_padded_macs: int = 0
    discarded_candidate_hits: int = 0
    template_heights: list = field(default_factory=list)
    launch_counts_by_height: dict = field(default_factory=dict)
    verified_candidates: list = field(default_factory=list)
    state_builds: int = 0
    state_evictions: int = 0
    peak_resident_states: int = 0
    state_build_seconds: float = 0.0
    compact_b_preparations: int = 0
    compact_b_ancestor_reuses: int = 0
    peak_compact_b_bytes: int = 0
    compact_validated_shapes: list = field(default_factory=list)
    issue_sync_recoveries: int = 0
    issue_wait_seconds: float = 0.0
    batch_native_decode_report: dict = field(default_factory=dict)

    def observed_hits(self):
        return {"on_eligible_rows": self.difficulty_hits, "discarded_row_hits": self.discarded_candidate_hits,
                "filtered_by_official_proof_policy": self.policy_filtered,
                "original_difficulty_openings": len(self.verified_candidates)}


def save_candidate(directory, raw, meta, issued):
    """Make the proof and the exact issue visible together; no overwrite on retry."""
    digest = hashlib.sha256(raw).hexdigest()
    dest = directory / digest
    if dest.exists():
        if (dest / "winner.plain").read_bytes() != raw:
            raise ValueError("Existing proof conflicts with its content fingerprint")
        return dest / "winner.plain"
    tmp = Path(tempfile.mkdtemp(prefix=".candidate-", dir=directory))
    try:
        payloads = {
            "winner.plain": raw,
            "metadata.json": json.dumps({**meta, "proof_sha256": digest}).encode(),
            "issued.json": json.dumps(issued).encode(),
        }
        for name, payload in payloads.items():
            with os.fdopen(os.open(tmp / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(payload)
        tmp.rename(dest)
    finally:
        if tmp.exists():
            for f in tmp.iterdir():
                f.unlink()
            tmp.rmdir()
    return dest / "winner.plain"


def b_opening_planes(layer, ctx):
    if hasattr(layer, "proof_planes"):
        return layer.proof_planes(ctx)
    return layer.weight_cpu, layer.weight_scale_cpu, ctx.b_proof.prebuilt_commitment()


def open_winner(hit, layer, ctx, issued, key, real_rows, directory):
    from miner_base.block_submission import (
        OpenedBlockInfo,
        PrebuiltCommitment,
        commit_planes_for_leaf,
        submit_opened_block,
    )
    from miner_base.commitment_hash import a_keys
    from miner_base.mining_config import activation_leaf
    from vllm_miner.mining_config import threshold_bytes_for, tile_indices

    cfg = ctx.config
    if (
        not hit.valid
        or hit.layer_id != layer.layer_id
        or (hit.n, hit.k) != (layer.n, layer.k)
        or (hit.ltile_rows, hit.ltile_cols) != (cfg.tile_rows, cfg.tile_cols)
        or hit.codes is None
        or hit.scales is None
        or hit.commitment_hash_B != ctx.seed_b
        or hit.target != threshold_bytes_for(ctx.job, layer.k, layer.n, device=cfg.device)
    ):
        raise ValueError("GPU hit does not belong to the selected job, layer and geometry")
    comm = commit_planes_for_leaf([hit.codes, hit.scales], ctx.key_a, activation_leaf(cfg))
    if (
        a_keys(comm.digest, ctx.seed_b, ctx.key_a, cfg.p_a(hit.m)).jackpot_key != key
        or hit.commitment_hash_A != key
    ):
        raise ValueError("CPU opening disagrees with the CUDA launch commitment")
    b_codes, b_scales, b_commitment = b_opening_planes(layer, ctx)
    anchor = ctx.anchor.ancestor if hasattr(ctx, "anchor") else ctx.b_proof.ancestor_header
    opening = OpenedBlockInfo(
        a_row_indices=tile_indices(cfg.tile_rows, hit.tile_row),
        b_column_indices=tile_indices(cfg.tile_cols, hit.tile_column),
        a_codes=hit.codes,
        a_scales=hit.scales,
        b_codes=b_codes,
        b_scales=b_scales,
        mining_config=cfg,
        a_commitment=PrebuiltCommitment(comm, ctx.key_a),
        b_commitment=b_commitment,
        b_ancestor_header=anchor,
    )

    class Capture:
        path = None

        def submit_plain_proof(self, proof, job):
            if job != ctx.job:
                raise ValueError("Publication attempted with a different job")
            info = {
                "height": issued["height"],
                "model": issued.get("model", MODEL),
                "pin": issued.get("pin", PEARL_COMMIT),
                "projection": layer.layer_name,
                "input_rows": real_rows,
                "shape_mnk": [hit.m, hit.n, hit.k],
                "tile": [hit.tile_row, hit.tile_column],
                "header_sha256": hashlib.sha256(job.incomplete_header_bytes).hexdigest(),
                "pow_key": key.hex(),
                "original_nbits_verified": True,
                "node_submitted": False,
            }
            self.path = save_candidate(
                directory, base64.b64decode(proof.to_base64(), validate=True), info, issued
            )

    capture = Capture()
    proof = submit_opened_block(opening, ctx.job, capture)
    if (proof is None) != (capture.path is None):
        raise RuntimeError("Official proof gate and saved receipt disagree")
    return None if capture.path is None else str(capture.path)


def validator(path, max_age_s=18.0):
    """Validate that an issued job matches a fresh adjacent heartbeat file."""
    path = Path(path)

    def validate(job):
        check = json.loads(path.with_suffix(".heartbeat.json").read_bytes())
        header = base64.b64decode(job["job"]["incomplete_header_bytes"], validate=True)
        age = time.time() - check["checked"]
        if (
            not check.get("ok")
            or not 0 <= age < max_age_s
            or check.get("header_sha256") != hashlib.sha256(header).hexdigest()
        ):
            raise ValueError("stale or unconfirmed testnet2 job")
        return max_age_s - age

    return validate
