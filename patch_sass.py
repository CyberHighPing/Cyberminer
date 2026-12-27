"""v0.9.8 SM120a Native-Legal SASS Binary Patcher (CUTLASS-matched Rb.reuse + Generalized Safe-Span + optional BRA 0xea).
Upgrades over v0.8.3:
  1. Lookahead window extended from 7 -> 16 instructions to cover loop-entry & overlapped-epilogue Rb spans.
  2. Expanded SM120a safe-intervening opcode whitelist (proven native-legal by NVIDIA ptxas CUTLASS cubin):
     - Pure uniform / non-GPR-writing ops (NOP, SYNCS, ELECT, STS/STS.64, ULOP3, UIADD3, ULEA, UMOV, USHF, UISETP, S2UR, LDCU).
     - Single-GPR-writing ops (IMAD, SHF, LOP3, IADD3, SEL, SHFL) verified not to write rb or rb+1 and bit59==0.
     - 2-GPR-conservative ops (MOV/MOV.64) verified not to overlap [rb, rb+1] and bit59==0.
     - 4-GPR-writing ops (LDS.128, LDSM) verified not to overlap [rb, rb+1] and bit59==0.
  3. Generalized stall-deficit transfer across any st > 11 instruction inside an Rb.reuse span:
     keeps EVERY instruction in [i .. next_q-1] strictly st <= 11 with NO_YIELD (ny=1) and exact cycle sum!
  4. Safety guard: skips Pass 2 on any function with hot-loop STL; never patches non-QMMA bit59 collisions.
"""
import pathlib, struct, sys

# Pure uniform / store / barrier / elect ops that NEVER write any vector GPR:
SAFE_NO_GPR = frozenset({
    0x918,  # NOP
    0x9a7,  # SYNCS.ARRIVE
    0x5a7,  # SYNCS.PHASECHK
    0x82f,  # ELECT
    0x388,  # STS.64
    0x988,  # STS
    0x292, 0x892,  # ULOP3
    0x290, 0x890,  # UIADD3
    0x291,         # ULEA
    0x882, 0xc82,  # UMOV
    0x899,         # USHF
    0x28c, 0x88c,  # UISETP
    0x9c3,         # S2UR
    0x7ac,         # LDCU
})

# Single vector GPR dst = (lo >> 16) & 0xff (note: IMAD.WIDE 0x825/0xc25 intentionally excluded):
SAFE_GPR1 = frozenset({
    0x224, 0x824, 0xc24, 0xe24,  # IMAD
    0x219, 0x819,                # SHF
    0x212, 0x812, 0xc12,         # LOP3
    0x210, 0x810, 0xc10,         # IADD3
    0x207, 0x807,                # SEL
    0x389, 0x589, 0xf89,         # SHFL
})

# Conservative 2-GPR write (MOV / MOV.64 share opcode family):
SAFE_GPR2 = frozenset({0x202, 0x802, 0xc02})

# 4-GPR write (LDS.128, LDSM):
SAFE_GPR4 = frozenset({0x984, 0x83b})

def parse_cubins(buf: bytes):
    cubins = []
    pos = 0
    magic = b"\x7fELF\x02\x01\x01"
    while True:
        idx = buf.find(magic, pos)
        if idx < 0:
            break
        if idx + 64 <= len(buf) and struct.unpack_from("<H", buf, idx + 18)[0] == 190:
            e_shoff = struct.unpack_from("<Q", buf, idx + 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, idx + 58)
            if e_shentsize == 64 and 0 < e_shnum < 10000 and e_shstrndx < e_shnum:
                end = idx + e_shoff + e_shnum * e_shentsize
                if end <= len(buf):
                    cubins.append((idx, e_shoff, e_shnum, e_shstrndx))
                    pos = end
                    continue
        pos = idx + 8
    return cubins

def _can_skip_between(nlo: int, nhi: int, rb: int) -> bool:
    nop = nlo & 0xfff
    if nop in SAFE_NO_GPR:
        return True
    # Any vector instruction setting slot-1 reuse bit 59 could overwrite the Rb reuse cache slot!
    if (nhi >> 59) & 1:
        return False
    dst = (nlo >> 16) & 0xff
    if nop in SAFE_GPR1:
        return dst != rb and dst != (rb + 1)
    if nop in SAFE_GPR2:
        return not (dst <= rb + 1 and dst + 1 >= rb)
    if nop in SAFE_GPR4:
        return not (dst <= rb + 1 and dst + 3 >= rb)
    return False

def _transfer_stalls_legal(insts, i: int, next_q: int):
    """Ensure every instruction in [i .. next_q-1] has st <= 11 while preserving exact cycle sum.
    Returns list of new (st) values for k in range(i, next_q), or None if not safely legalizable.
    Only shifts deficit to an adjacent instruction that does not alter barrier/scoreboard ordering.
    """
    n = next_q - i
    sts = [((insts[i + k][1] >> 40) >> 1) & 0xf for k in range(n)]
    b5s = [(insts[i + k][1] >> 40) & 0xff for k in range(n)]
    # Producer QMMA must have standard control nibble (no write/read barrier bits 0,6,7 cleared unexpectedly)
    if (b5s[0] & 0xc1) != 0xc0:
        return None
    # Pass A: if producer QMMA itself has st > 11, push deficit forward into k=1 if k=1 is NOP or pure SAFE_GPR1 ALU
    # with standard control nibble and zero wait-barrier mask (delays k=1 issue by deficit <= 4c, preserving exact cycle sum).
    if sts[0] > 11:
        if n < 2:
            return None
        op1 = insts[i + 1][0] & 0xfff
        wait1 = (insts[i + 1][1] >> 54) & 0x3f
        if (op1 != 0x918 and op1 not in SAFE_GPR1) or (b5s[1] & 0xc1) != 0xc0 or wait1 != 0:
            return None
        # Ensure k=1 does NOT read producer QMMA's destination accum registers [rd0 .. rd0+3]!
        if op1 in SAFE_GPR1:
            rd0 = (insts[i][0] >> 16) & 0xff
            s1_a = (insts[i + 1][0] >> 24) & 0xff
            s1_b = (insts[i + 1][0] >> 32) & 0xff
            s1_c = (insts[i + 1][1] >> 0) & 0xff
            if any(rd0 <= sr <= rd0 + 3 for sr in (s1_a, s1_b, s1_c)):
                return None
        deficit = sts[0] - 11
        if sts[1] + deficit > 11:
            return None
        sts[0] = 11
        sts[1] += deficit
    # Pass B: if any intervening instruction k >= 1 has st > 11, push deficit backward onto k-1 if k-1 has headroom
    # (safe because delaying k-1 by +deficit and shortening k by -deficit keeps total time from k-1..next_q identical,
    #  provided k does not start a read-barrier wait on something produced AFTER k-1; for k-1 being QMMA or NOP or pure ALU,
    #  if k writes a barrier (e.g. LDS.128) shifting time before k simply issues k later, preserving or increasing wait safety!).
    for k in range(1, n):
        if sts[k] > 11:
            deficit = sts[k] - 11
            # Do not shift stall BEFORE a barrier-producing load if k-1 itself sets a wait mask on k;
            # specifically check that k's wait-barrier mask (bits 46..51 of hi, i.e. top bits of b5 + low bits of b6) is 0
            # or k-1 is QMMA/NOP/non-barrier-writer.
            prev_op = insts[i + k - 1][0] & 0xfff
            if prev_op in (0x47a, 0x918) or ((b5s[k - 1] & 0xc1) == 0xc0):
                if sts[k - 1] + deficit <= 11:
                    sts[k - 1] += deficit
                    sts[k] = 11
                else:
                    return None
            else:
                return None
    if any(st > 11 for st in sts):
        return None
    return sts

def patch_binary(in_path: pathlib.Path, out_path: pathlib.Path, mode: str):
    assert mode in ("reuse", "turbo")
    data = bytearray(in_path.read_bytes())
    cubins = parse_cubins(bytes(data))
    print(f"[{mode}] Found {len(cubins)} embedded SM120a ELF cubin(s) in {in_path.name}")
    assert len(cubins) >= 1, "No uncompressed cubin found (--compress-mode=none required)"

    tot_qmma = tot_reuse = tot_fix = tot_bra_fix = 0
    per_func = []

    for base, e_shoff, e_shnum, e_shstrndx in cubins:
        sh_str_off = base + e_shoff + e_shstrndx * 64
        strtab_off = base + struct.unpack_from("<Q", data, sh_str_off + 24)[0]
        strtab_sz = struct.unpack_from("<Q", data, sh_str_off + 32)[0]
        strtab = bytes(data[strtab_off : strtab_off + strtab_sz])

        for s in range(e_shnum):
            sh = base + e_shoff + s * 64
            sh_name = struct.unpack_from("<I", data, sh)[0]
            sh_offset = struct.unpack_from("<Q", data, sh + 24)[0]
            sh_size = struct.unpack_from("<Q", data, sh + 32)[0]
            end_z = strtab.find(b"\x00", sh_name)
            name = strtab[sh_name:end_z].decode("utf-8", errors="replace")
            if not name.startswith(".text."):
                continue
            if not any(k in name for k in ("scan_wide_tickets_", "scan_wide_l2b_")):
                continue

            sec_start = base + sh_offset
            n_inst = sh_size // 16
            insts = [list(struct.unpack_from("<QQ", data, sec_start + i * 16)) for i in range(n_inst)]
            fn_qmma = fn_reuse = fn_fix = fn_bra = 0
            qmma_pcs = [qi for qi, (qlo, _) in enumerate(insts) if (qlo & 0xfff) == 0x47a]
            q_min = qmma_pcs[0] if qmma_pcs else -1
            q_max = qmma_pcs[-1] if qmma_pcs else -1
            has_stl = any((insts[si][0] & 0xfff) == 0x387 for si in range(max(0, q_min), q_max + 1)) if q_min >= 0 else False

            # Pass 1: Generalized Native-Legal SM120a Rb.reuse (all ops in span strictly st<=11, ny=1!)
            for i in range(n_inst):
                lo, hi = insts[i]
                if (lo & 0xfff) != 0x47a:
                    continue
                fn_qmma += 1
                rb = (lo >> 32) & 0xff
                if rb == 0xff:
                    continue
                next_q = -1
                for j in range(i + 1, min(n_inst, i + 16)):
                    nlo, nhi = insts[j]
                    nop = nlo & 0xfff
                    if nop == 0x47a:
                        if ((nlo >> 32) & 0xff) == rb:
                            next_q = j
                        break
                    if not _can_skip_between(nlo, nhi, rb):
                        break
                if next_q < 0:
                    continue

                new_sts = _transfer_stalls_legal(insts, i, next_q)
                if new_sts is None:
                    continue

                # Apply Rb.reuse (bit 59) on producer QMMA + legal st<=11 & ny=1 (0x20) across span [i .. next_q-1]
                for k, st in enumerate(new_sts):
                    idx = i + k
                    khi = insts[idx][1]
                    kb5 = (khi >> 40) & 0xff
                    new_kb5 = (kb5 & ~0x1e) | (st << 1) | 0x20
                    if k == 0:
                        insts[idx][1] = (khi & ~(0xff << 40)) | (new_kb5 << 40) | (1 << 59)
                    else:
                        if new_kb5 != kb5:
                            insts[idx][1] = (khi & ~(0xff << 40)) | (new_kb5 << 40)
                            fn_fix += 1
                fn_reuse += 1

            # Pass 2 (turbo): Native-legal BRA/BRA.U st=5, ny=1 (0xea) + exact QMMA-to-QMMA 16-cycle stall reclaim
            if mode == "turbo" and not has_stl:
                for i in range(2, n_inst):
                    lo, hi = insts[i]
                    op = lo & 0xfff
                    if op not in (0x947, 0x547):
                        continue
                    b5 = (hi >> 40) & 0xff
                    st = (b5 >> 1) & 0xf
                    if st != 15:
                        continue
                    plo, phi = insts[i - 1]
                    if (plo & 0xfff) != 0x918:
                        continue
                    pb5 = (phi >> 40) & 0xff
                    pst = (pb5 >> 1) & 0xf
                    has_hot = any((insts[k][0] & 0xfff) in (0x47a, 0x984, 0x83b) for k in range(max(0, i - 5), i - 1))
                    if not has_hot:
                        continue
                    # Compute exact cycle count from preceding QMMA to next QMMA on fallthrough AND taken paths
                    prev_q = next((k for k in range(i - 1, max(-1, i - 6), -1) if (insts[k][0] & 0xfff) == 0x47a), -1)
                    next_q = next((k for k in range(i + 1, min(n_inst, i + 6)) if (insts[k][0] & 0xfff) == 0x47a), -1)
                    # Decode exact SM120a BRA/BRA.U PC-relative target index
                    hi_s32 = (lo >> 32) & 0xffffffff
                    if hi_s32 >= 0x80000000:
                        hi_s32 -= 0x100000000
                    # SM120a BRA / BRA.U exact signed byte offset: lo[63:34] concatenated with lo[23:16], times 4 bytes
                    diff_b = (((hi_s32 >> 2) << 8) | ((lo >> 16) & 0xff)) << 2
                    tgt_i = i + 1 + (diff_b // 16) if (diff_b % 16) == 0 else -1
                    tgt_q = next((k for k in range(tgt_i, min(n_inst, tgt_i + 6)) if (insts[k][0] & 0xfff) == 0x47a), -1) if 0 <= tgt_i < n_inst else -1

                    def _safe_post(a, b):
                        return all(
                            ((insts[k][0] & 0xfff) in SAFE_NO_GPR or (insts[k][0] & 0xfff) in SAFE_GPR1 or (insts[k][0] & 0xfff) in SAFE_GPR2 or (insts[k][0] & 0xfff) in SAFE_GPR4)
                            and ((insts[k][0] & 0xfff) not in (0x9a7, 0x5a7))
                            for k in range(a, b)
                        )

                    reclaim = 3
                    if prev_q >= 0:
                        pre_st = sum((((insts[k][1] >> 40) >> 1) & 0xf) for k in range(prev_q, i - 1))
                        # Unconditional BRA.U (0x547) only follows taken path; conditional BRA (0x947) checks min(fallthrough, taken)
                        # or taken-only when fallthrough is the cold SYNCS.TRYWAIT (0x5a7) slow path.
                        cand_post = []
                        if op == 0x547:
                            if tgt_q >= 0 and _safe_post(tgt_i, tgt_q):
                                cand_post.append(sum((((insts[k][1] >> 40) >> 1) & 0xf) for k in range(tgt_i, tgt_q)))
                        else:
                            ft_has_trywait = next_q >= 0 and any((insts[k][0] & 0xfff) == 0x5a7 for k in range(i + 1, next_q))
                            if tgt_q >= 0 and _safe_post(tgt_i, tgt_q) and ft_has_trywait:
                                cand_post.append(sum((((insts[k][1] >> 40) >> 1) & 0xf) for k in range(tgt_i, tgt_q)))
                            elif next_q >= 0 and _safe_post(i + 1, next_q):
                                ft_st = sum((((insts[k][1] >> 40) >> 1) & 0xf) for k in range(i + 1, next_q))
                                if tgt_q >= 0 and _safe_post(tgt_i, tgt_q):
                                    tk_st = sum((((insts[k][1] >> 40) >> 1) & 0xf) for k in range(tgt_i, tgt_q))
                                    cand_post.append(min(ft_st, tk_st))
                                else:
                                    cand_post.append(ft_st)
                        if cand_post:
                            excess = (pre_st + pst + 5 + cand_post[0]) - 16
                            if excess > reclaim:
                                reclaim = min(excess, pst - 1)
                    if pst >= reclaim + 1 and (pst >= 8 or (pst >= 4 and (insts[i - 2][0] & 0xfff) == 0x918)):
                        new_pst = pst - reclaim
                        new_pb5 = (pb5 & ~0x1e) | (new_pst << 1)
                        if new_pst <= 11:
                            new_pb5 |= 0x20
                        new_b5 = (b5 & ~0x1e) | (5 << 1) | 0x20
                        insts[i - 1][1] = (phi & ~(0xff << 40)) | (new_pb5 << 40)
                        insts[i][1] = (hi & ~(0xff << 40)) | (new_b5 << 40)
                        fn_bra += 1

            for i, (lo, hi) in enumerate(insts):
                struct.pack_into("<QQ", data, sec_start + i * 16, lo, hi)

            tot_qmma += fn_qmma
            tot_reuse += fn_reuse
            tot_fix += fn_fix
            tot_bra_fix += fn_bra
            if fn_qmma > 0:
                per_func.append((name[6:], fn_qmma, fn_reuse, fn_fix, fn_bra, has_stl))

    out_path.write_bytes(data)
    print(f"[{mode}] Patched QMMA.Rb.reuse={tot_reuse}/{tot_qmma} ({100.0*tot_reuse/max(1,tot_qmma):.1f}%), "
          f"SPAN_FIX={tot_fix}, BRA_0xea={tot_bra_fix} -> {out_path.name}")
    for nm, q, r, fx, br, hstl in per_func:
        if "ILi48" not in nm and ("lds128" in nm or "w8_224" in nm):
            print(f"  {nm[:66]:66s} Q={q:4d} Rb={r:4d}({100.0*r/max(1,q):4.1f}%) FIX={fx:3d} BRA={br:2d} stl={int(hstl)}")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: patch_sass.py <in_bin> <out_reuse> <out_turbo>", file=sys.stderr)
        sys.exit(2)
    inp = pathlib.Path(sys.argv[1])
    patch_binary(inp, pathlib.Path(sys.argv[2]), "reuse")
    patch_binary(inp, pathlib.Path(sys.argv[3]), "turbo")
