"""Optional finite and projection-error checks for experimental Qwen/Pearl serving."""

import math


class InvalidServingInput(FloatingPointError):
    """Restart with clean inputs and KV/DeltaNet state; this projection cannot repair its input."""


class FiniteGuard:
    """Check only requested projection names, or all when no names are supplied.

    Recompute the whole projection through its original FP8 operator on a
    failed mined output. Future calls to that operator use the same native
    route during this worker context. Optional comparison uses real token rows.
    """

    def __init__(self, names=None, *, sample_rows=0, max_relative_l2=None):
        if type(sample_rows) is not int or sample_rows < 0:
            raise ValueError("sample_rows must be a nonnegative integer")
        if (max_relative_l2 is None) != (sample_rows == 0):
            raise ValueError("Provide both sample_rows and max_relative_l2")
        if max_relative_l2 is not None and (not math.isfinite(max_relative_l2) or max_relative_l2 < 0):
            raise ValueError("Invalid projection error tolerance")
        self.names = None if names is None else frozenset(names)
        self.sample_rows = sample_rows
        self.limit = max_relative_l2
        self.disabled = set()
        self.report = {
            "examined": 0,
            "nonfinite_input": {},
            "fallbacks": {},
            "native_rechecks": 0,
            "skipped_after_failure": {},
            "nonfinite_native": {},
        }

    @staticmethod
    def increment(table, name):
        table[name] = table.get(name, 0) + 1

    @staticmethod
    def finite(x):
        import torch

        if not x.numel():
            return True
        lo, hi = torch.aminmax(x.detach())
        return bool(torch.isfinite(torch.stack((lo, hi))).all().item())

    def selected(self, name):
        return self.names is None or name in self.names

    def check_input(self, name, x):
        if not self.selected(name):
            return
        if not self.finite(x):
            self.increment(self.report["nonfinite_input"], name)
            raise InvalidServingInput(
                f"{name}: input is already nonfinite; replay the request with clean state"
            )

    def try_disabled(self, name, x, native):
        if name not in self.disabled:
            return None
        y = native(x)
        self.increment(self.report["skipped_after_failure"], name)
        if not self.finite(y):
            self.increment(self.report["nonfinite_native"], name)
            raise InvalidServingInput(f"{name}: native projection also produced nonfinite output")
        return y

    def choose(self, name, x, mined, native):
        if not self.selected(name):
            return mined, True
        import torch

        self.report["examined"] += 1
        reason = None
        if not self.finite(mined):
            reason = "nonfinite_mined_output"
        elif self.sample_rows:
            flat = x.reshape(-1, x.size(-1))
            rows = min(self.sample_rows, len(flat))
            which = torch.linspace(0, len(flat) - 1, rows, device=flat.device).long()
            src = native(flat.index_select(0, which)).float()
            got = mined.reshape(-1, mined.size(-1)).index_select(0, which).float()
            self.report["native_rechecks"] += 1
            if not self.finite(src):
                self.increment(self.report["nonfinite_native"], name)
                raise InvalidServingInput(f"{name}: reference projection is nonfinite on finite inputs")
            delta = (got - src).norm() / src.norm().clamp_min(1e-12)
            if delta.item() > self.limit:
                reason = "sample_exceeds_reference_error"
        if reason is None:
            return mined, True
        y = native(x)
        if not self.finite(y):
            self.increment(self.report["nonfinite_native"], name)
            raise InvalidServingInput(f"{name}: native replacement is nonfinite")
        self.disabled.add(name)
        self.increment(self.report["fallbacks"].setdefault(reason, {}), name)
        return y, False
