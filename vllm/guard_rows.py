"""Serve real Qwen rows through native FP8 if an official V4 row cannot be used."""

from unittest.mock import patch

import torch


def scaled_rms_valid(stats, alpha, width):
    """Mimic 11956cb noisy_quant::_row_scales and the Rust scaled-RMS >= 4 gate."""
    count = alpha.numel()
    if width <= 0 or width % 512 or stats.shape != (2 * count * (width // 512),):
        raise ValueError("Unexpected per-512 statistics geometry")
    partials = stats.reshape(count, width // 512, 2)[:, :, 0]
    # The official CUDA kernel accumulates chunks in ascending order in FP32.
    total = torch.zeros(count, dtype=torch.float32, device=alpha.device)
    for part in partials.unbind(1):
        total.add_(part)
    rms = (total / width).sqrt().to(torch.bfloat16)
    grid = ((rms.view(torch.int16) + 2) & -4).view(torch.bfloat16).float().clamp_min(2.0**-32)
    scaled = alpha.float() * grid
    return torch.isfinite(total) & (total >= 0) & torch.isfinite(scaled) & (scaled >= 4.0)


def finite_rows(x):
    if x.ndim != 2:
        raise ValueError("Expected a matrix for row checking")
    if x.dtype == torch.float8_e4m3fn:
        # Float8 reduction availability varies with torch builds; 0x7f and
        # 0xff are the only nonfinite encodings in E4M3FN.
        data = x.view(torch.uint8)
        result = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        for slab in data.split(1024, dim=1):
            result &= ((slab & 127) != 127).all(dim=1)
        return result
    lo, hi = torch.aminmax(x, dim=1)
    return torch.isfinite(lo) & torch.isfinite(hi)


def row_tile_mask(kept, tile_rows):
    """Bit i represents legal real A rows [i*h,(i+1)*h) in the original commit."""
    who = kept.detach().cpu().tolist() if isinstance(kept, torch.Tensor) else list(kept)
    if type(tile_rows) is not int or tile_rows <= 0:
        raise ValueError("Invalid tile")
    bits = 0
    for start in range(0, len(who) - tile_rows + 1, tile_rows):
        if all(who[start : start + tile_rows]):
            bits |= 1 << (start // tile_rows)
    return bits


def _fast_host_admission(flags, actual, tile_rows, name):
    """Consume the synchronized original uint8 flags. Bit order matches row_tile_mask."""
    from finite_guard import InvalidServingInput

    if (flags.device.type != "cpu" or flags.dtype != torch.uint8 or flags.shape != (actual,)
            or type(tile_rows) is not int or tile_rows <= 0):
        raise ValueError("Invalid synchronized row flags or tile geometry")
    array = flags.contiguous().numpy()
    tile_count = actual // tile_rows
    if array.tobytes().count(7) == actual:
        return None, (1 << tile_count) - 1, 0, 0

    import numpy as np

    if not np.all(array & 4):
        raise InvalidServingInput(
            f"{name}: nonfinite model input cannot be repaired by this projection"
        )
    kept = array == 7
    bad = torch.from_numpy(np.flatnonzero(~kept).astype(np.int64, copy=False))
    full = kept[:tile_count * tile_rows].reshape(tile_count, tile_rows).all(axis=1)
    bits = int.from_bytes(np.packbits(full, bitorder="little").tobytes(), "little")
    below_floor = actual - int(np.count_nonzero(array & 1))
    nonfinite = actual - int(np.count_nonzero(array & 2))
    return bad, bits, below_floor, nonfinite


class _AInput:
    def __init__(self, original):
        self.original = original
        self.saved = None

    def __call__(self, *args, **kwargs):
        if self.saved is not None or len(args) < 11:
            raise RuntimeError("Unexpected 11956cb A preparation ABI")
        ret = self.original(*args, **kwargs)
        # A commit stats, alphaA, A prime and A peel are actual kernel outputs.
        self.saved = (args[3], args[6], args[9], args[10])
        return ret


class RowGuard:
    def __init__(self, fused=False, fast_host=False):
        self.latest_b = {}
        self.fused = fused or fast_host
        self.fast_host = fast_host
        self.checked = set()
        self.report = {
            "native_rows_by_layer": {},
            "eligible_rows_by_layer": {},
            "real_mined_rows_outside_complete_tiles": {},
            "B_invalid_rows_by_layer": {},
            "A_below_floor_rows_by_layer": {},
            "nonfinite_Pearl_rows_by_layer": {},
            "B_checked_ancestors": 0,
            "bad_B_forwards": 0,
            "implementation": "fused_fast_host" if fast_host else ("fused" if fused else "reference"),
            "checked_fused_shapes": [],
        }

    def _flags(self, role, stats, alpha, prime, peel, *, inputs=None, result=None, inv=None, tile_rows=4):
        k = prime.shape[1]
        count = len(inv) if role == "B" else len(inputs)
        n = prime.shape[0] if role == "B" else result.shape[1]
        shape = (role, n, k, count, len(alpha))
        if self.fused:
            from guard_rows_kernel import row_flags

            actual = row_flags(stats, alpha, prime, peel, inputs=inputs, result=result, inv=inv)
            if shape in self.checked:
                return actual
        floor = scaled_rms_valid(stats, alpha, k)[:count]
        finite = finite_rows(prime[:count]) & finite_rows(peel[:count])
        if role == "B":
            finite &= torch.isfinite(inv) & (inv > 0)
            src = torch.ones_like(floor)
        else:
            finite &= finite_rows(result[:count])
            src = finite_rows(inputs)
        ref = floor.to(torch.uint8) | (finite.to(torch.uint8) << 1) | (src.to(torch.uint8) << 2)
        if not self.fused:
            return ref
        mismatches = int((actual != ref).sum().item())
        if mismatches or (
            role == "A" and row_tile_mask(actual == 7, tile_rows) != row_tile_mask(ref == 7, tile_rows)
        ):
            raise ArithmeticError(f"Fused {role} admission differs from reference on {mismatches} rows")
        self.checked.add(shape)
        self.report["checked_fused_shapes"].append(
            {
                "role": role,
                "n": n,
                "k": k,
                "actual_rows": count,
                "bucket_rows": len(alpha),
                "row_mismatches": 0,
                "tile_mismatches": 0,
            }
        )
        return actual

    @staticmethod
    def inc(table, name, count):
        table[name] = table.get(name, 0) + count

    def allow_b(self, layer, ctx):
        # For a compact layer the check ran while the complete upstream
        # temporary B stats were still resident.
        if hasattr(ctx, "row_guard_b"):
            return ctx.row_guard_b
        return self.check_b(ctx, layer)

    def check_b(self, ctx, layer):
        name = layer.layer_name
        anchor = bytes(ctx.b_proof.ancestor_header)
        cached = self.latest_b.get(name)
        if cached is not None and cached[0] == anchor:
            return cached[1]
        flags = self._flags(
            "B",
            layer.buffers.commit_stats,
            layer.buffers.alpha_b,
            ctx.b_prime,
            ctx.b_peel,
            inv=ctx.inv_alpha_b,
        )
        invalid = int((flags != 7).sum().item())
        self.report["B_checked_ancestors"] += 1
        self.report["B_invalid_rows_by_layer"][name] = max(
            invalid, self.report["B_invalid_rows_by_layer"].get(name, 0)
        )
        self.latest_b[name] = (anchor, invalid == 0)
        return invalid == 0

    def tap(self, pearl_gemm):
        call = _AInput(pearl_gemm.noisy_quant)
        return call, patch.object(pearl_gemm, "noisy_quant", call)

    def native_all(self, name, x, native):
        from finite_guard import InvalidServingInput

        flat = x.reshape(-1, x.shape[-1])
        if not bool(finite_rows(flat).all().item()):
            raise InvalidServingInput(f"{name}: nonfinite incoming request. Replay with clean state")
        out = native(x)
        if not bool(finite_rows(out.reshape(-1, out.shape[-1])).all().item()):
            raise InvalidServingInput(f"{name}: original native B fallback returned a nonfinite row")
        self.report["bad_B_forwards"] += 1
        self.inc(self.report["native_rows_by_layer"], name, flat.shape[0])
        return out

    def choose(self, name, x, flat, mined, native, tap, tile_rows):
        from finite_guard import InvalidServingInput

        if tap.saved is None:
            raise RuntimeError("The actual A noising stage was not observed")
        stats, alpha, a_prime, a_peel = tap.saved
        actual = flat.shape[0]
        flags = self._flags(
            "A", stats, alpha, a_prime, a_peel, inputs=flat, result=mined, tile_rows=tile_rows
        ).cpu()
        if self.fast_host:
            bad, bits, below_floor, nonfinite = _fast_host_admission(flags, actual, tile_rows, name)
        else:
            if not bool(((flags & 4) != 0).all().item()):
                raise InvalidServingInput(
                    f"{name}: nonfinite model input cannot be repaired by this projection"
                )
            row_ok_h, finite_h, kept_h = (flags & 1) != 0, (flags & 2) != 0, flags == 7
            bad = (~kept_h).nonzero(as_tuple=True)[0]
            bits = row_tile_mask(kept_h, tile_rows)
            below_floor, nonfinite = int((~row_ok_h).sum()), int((~finite_h).sum())
        # A trailing partial tile can still serve its finite rows but earns no complete-tile work.
        num_bad = 0 if bad is None else bad.numel()
        retained = actual - num_bad
        eligible = bits.bit_count() * tile_rows
        self.inc(self.report["A_below_floor_rows_by_layer"], name, below_floor)
        self.inc(self.report["nonfinite_Pearl_rows_by_layer"], name, nonfinite)
        self.inc(self.report["eligible_rows_by_layer"], name, eligible)
        self.inc(
            self.report["real_mined_rows_outside_complete_tiles"],
            name,
            retained - eligible,
        )
        self.inc(self.report["native_rows_by_layer"], name, num_bad)
        good_out = mined[:actual]
        if num_bad == actual:
            replacement = native(x).reshape(actual, -1)
            if not bool(finite_rows(replacement).all().item()):
                raise InvalidServingInput(f"{name}: nonfinite native replacement")
            good_out = replacement
        elif num_bad:
            idx = bad.to(flat.device)
            replacement = native(flat.index_select(0, idx))
            if not bool(finite_rows(replacement).all().item()):
                raise InvalidServingInput(f"{name}: nonfinite native replacement")
            good_out = good_out.clone()
            good_out.index_copy_(0, idx, replacement)
        return good_out.reshape(*x.shape[:-1], mined.shape[-1]), bits, num_bad
