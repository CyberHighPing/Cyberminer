"""Optional write-through CPU accounting for a single audited eager worker thread."""

from itertools import repeat
from threading import get_ident


class _RowKeys:
    """Owned by the real layout, so these salted row keys expire with its receipts."""

    def __init__(self, fingerprints):
        self.fingerprints = fingerprints
        self.mask = None
        self.keys = None
        self.reference_bits = 0
        self.supported = all(key is None or (type(key) is bytes and len(key) == 16) for key in fingerprints)

    def select(self, mask):
        if self.mask != mask:
            rows = self.fingerprints
            if mask.bit_count() * 4 == len(rows):
                keys = dict.fromkeys(rows)
            else:
                keys = {}
                bits = mask
                while bits:
                    flag = bits & -bits
                    start = (flag.bit_length() - 1) * 4
                    keys.update(dict.fromkeys(rows[start:start + 4]))
                    bits ^= flag
            self.mask, self.keys = mask, keys
        return self.keys


class RowLedger:
    """Cache only immutable row identities. Fetch current ledger values on every receipt."""

    def __init__(self):
        self.thread = None

    def try_claim(self, gates, ident, name, layout, physical_new, physical_after):
        thread = get_ident()
        if self.thread is None:
            self.thread = thread
        elif self.thread != thread:
            raise RuntimeError("The eager worker's CPU ledger changed caller threads")
        rows = layout.fingerprints
        if type(rows) is not tuple or len(rows) != len(layout.slots):
            return None
        header = ident[0]
        used = gates.logical.get(header)
        if (used is not None and type(used) is not dict) or type(gates.seen) is not dict or type(gates.logical) is not dict:
            return None
        layer_bit = gates.layer_bits[name]
        if not physical_new:
            gates.seen[ident] = physical_after
            gates.logical.setdefault(header, {})
            return 0
        plan = getattr(layout, "_write_through_row_keys", None)
        if plan is None or plan.fingerprints is not rows:
            plan = _RowKeys(rows)
            layout._write_through_row_keys = plan
        if not plan.supported or plan.reference_bits & layer_bit:
            return None
        keys = plan.select(physical_new)
        # Real ledger keys are immutable salted bytes and values are layer-bit integers.
        # Distinct previous values are necessary when a different layer repaired some rows.
        if used:
            values = list(map(used.get, keys, repeat(0)))
            distinct = set(values)
            if any(type(value) is not int or value < 0 for value in distinct):
                return None
        else:
            values = ()
            distinct = {0}
        already = [value for value in distinct if value & layer_bit]
        if already and len(already) != len(distinct):
            # Some rows were seen, so whole four-row tiles may be ineligible.
            # Future layers with likewise nonuniform prior bits can immediately use the
            # authoritative path. This hint can only skip the optimization, never grant credit.
            union, intersection = 0, next(iter(distinct))
            for value in distinct:
                union |= value
                intersection &= value
            plan.reference_bits |= union ^ intersection
            return None
        if already:
            newly = 0
            updates = None
        else:
            newly = physical_new
            if len(distinct) == 1:
                updates = dict.fromkeys(keys, next(iter(distinct)) | layer_bit)
            else:
                next_value = {value: value | layer_bit for value in distinct}
                updates = dict(zip(keys, map(next_value.__getitem__, values)))
        # Keep the real public-ledger data structure coherent after each consumed projection;
        # later quality, proof and stale-header callbacks always see the committed result.
        gates.seen[ident] = physical_after
        used = gates.logical.setdefault(header, {})
        if updates is not None:
            used.update(updates)
        return newly
