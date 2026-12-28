"""CPU planner, independent commitment checker and replay for native dense V4 jobs."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import secrets
import tempfile
import time

import numpy as np
from blake3 import blake3
from cuda_worker import (STREAM_VARIANTS, abort_on_error, add_geometry_options,
                         normalize_operand_mode, preset_operand_mode, scanner_environment, streamed_variant)

import host_miner as host
from host_math import prepare_operand
import sparse_tickets as sparse


from native_scan import (PIN, GENERATOR, XOF_DOMAIN, ROLE, TAG_DOMAIN, CONTROL_MAGIC, ROOTS_MAGIC, CONTROL,
                         ROOTS, TAG_PARAMS, ROLE_A, ROLE_B, Plan, read_control, derive, load_roots, params,
                         parse_hits, check_native_report, scan_plan)
BLOCK_CELLS = 1 << 20
ONES = b"\x80\x3f" * (1 << 19)


def pretty(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2); out.write("\n")


def source_chunk(xof,start,count):
    if start<0 or count<0: raise ValueError("negative operand slice")
    bits=np.frombuffer(xof.digest(length=2*count,seek=2*start),dtype=np.uint8).reshape(-1,2)
    return ((bits[:,0]&127).astype(np.int16)+(bits[:,1]&127)-127).astype(np.int8)


_ECO_SPECS = {
    # mode_name: (k, n_pos, bulk_end, spk, bulk, hi, pat) — 1:1 bit-exact parity with src/job_generator.cuh
    "eco-k6": (6144, 6, 177, 122, 4, 14, 0),
    "eco-k4": (4096, 6, 121, 122, 4, 14, 0),
    "eco-k38": (3840, 6, 114, 122, 4, 14, 0),
    "eco-k3": (3072, 5, 92, 122, 4, 14, 0),
    "eco-k2": (2048, 5, 64, 122, 4, 14, 0),
    "eco-k38-zero": (3840, 0, 0, 0, 0, 0, 9),
    "eco-k38-allpos": (3840, 0, 108, 122, 4, 14, 8),
    "k20-r125-e19": (2048, 8, 64, 110, 4, 13, 23),
    "k30-r133-e19": (3072, 8, 96, 120, 4, 14, 23),
    "k38-r133-e19": (3840, 11, 120, 120, 4, 14, 23),
    "k40-r133-e19": (4096, 12, 128, 120, 4, 14, 23),
    # v0.9.5 zero-sign-flip PERM16 tail-seed champions (bulk_end holds base p0 = 3 or 4)
    "k10-pm-e18": (1024, 1, 3, 120, 4, 12, 26),
    "k15-pm-e18": (1536, 2, 4, 123, 4, 15, 26),
    "k20-pm-e18": (2048, 4, 3, 119, 4, 15, 25),
    "k30-pm-e19": (3072, 7, 4, 123, 4, 15, 25),
    "k38-pm-e19": (3840, 11, 4, 123, 4, 14, 25),
    "k40-pm-e19": (4096, 12, 4, 123, 4, 14, 25),
    "k20-ap-e19": (2048, 6, 4, 122, 4, 14, 26),
    # v0.9.6/v0.9.7 silicon-verified Pareto champions (revB tail-seed + c=0 spike / e19 sawtooth / contiguous ALLPOS)
    "k20-AP-b3-revP2": (2048, 5, 2, 91, 3, 10, 42),
    "k38-saw5-b4-revP3": (3840, 6, 3, 119, 4, 14, 44),
    "k20-BLK148-AP": (2048, 148, 3, 119, 4, 14, 54),
}

_PERM16 = np.array([
    [0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1],
    [0, 3, 1, 2], [0, 3, 2, 1], [1, 0, 2, 3], [1, 0, 3, 2],
    [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0],
    [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0],
], dtype=np.int16)


def analytic_row_bytes(mode, side, seed=None):
    """One period of a verified low-power periodic operand row (bit-exact with src/job_generator.cuh)."""
    resolved = normalize_operand_mode(mode)
    spec = _ECO_SPECS.get(resolved)
    if spec is None:
        raise ValueError(f"operand mode {resolved} is not periodic")
    period, n_pos, bulk_end, spk, bulk, hi, pat = spec
    is_a = side in (b"A", "A", 0)
    if not is_a and side not in (b"B", "B", 1):
        raise ValueError(f"unknown operand side: {side!r}")
    if seed is not None:
        raw_seed = bytes(seed)
        if len(raw_seed) != 32:
            raise ValueError("analytic operand seed must be 32 bytes")
    else:
        raw_seed = bytes(32)

    cols = np.arange(period, dtype=np.int32)
    blks = cols >> 5

    if pat in (42, 44, 54):
        sb = np.frombuffer(raw_seed, dtype=np.uint8)
        nibs = np.empty(64, dtype=np.int32)
        nibs[0::2] = sb & 0xF
        nibs[1::2] = (sb >> 4) & 0xF
        offs = _PERM16[nibs].reshape(256)
        if not is_a:
            offs = 3 - offs
        if pat == 42:
            row = np.where(blks < n_pos, hi, bulk).astype(np.int8)
            row[period - 256 : period] = (bulk_end + offs).astype(np.int8)
        elif pat == 54:
            row = np.where(cols < n_pos, hi, bulk).astype(np.int8)
            row[period - 256 : period] = (bulk_end + offs).astype(np.int8)
        else:
            is_hi = (blks < n_pos) | ((blks >= 60) & (blks <= 64))
            mag = np.where(is_hi, hi, bulk).astype(np.int16)
            mag[period - 256 : period] = bulk_end + offs
            neg = (not is_a) & (blks >= 60) & (blks <= 64)
            row = np.where(neg, -mag, mag).astype(np.int8)
        if spk != 0:
            row[0] = spk
        return row

    if pat in (25, 26):
        sb = np.frombuffer(raw_seed, dtype=np.uint8)
        nibs = np.empty(64, dtype=np.int32)
        nibs[0::2] = sb & 0xF
        nibs[1::2] = (sb >> 4) & 0xF
        mag = np.where(blks < n_pos, hi, bulk).astype(np.int16)
        mag[period - 256 : period] = (bulk_end + _PERM16[nibs]).reshape(256)
        neg = np.zeros(period, dtype=bool)
        if pat == 25 and not is_a:
            m = blks >= n_pos
            neg[m] = (cols[m] & 1) != 0
        row = np.where(neg, -mag, mag).astype(np.int8)
        if spk != 0:
            row[0 if is_a else (32 if n_pos >= 2 else 1)] = spk
        return row

    if pat == 9:
        return np.zeros(period, dtype=np.int8)

    flips = np.unpackbits(np.frombuffer(raw_seed, dtype=np.uint8), bitorder="little").astype(bool)
    mag = np.where(blks < n_pos, hi, np.where(blks < bulk_end, bulk, hi)).astype(np.int16)
    neg = np.zeros(period, dtype=bool)
    if pat in (0, 23) and not is_a:
        m = blks >= n_pos
        neg[m] = (cols[m] & 1) != 0
    sf = np.zeros(period, dtype=bool)
    sf[192:448] = flips
    flip = sf & (mag != 0) if pat == 23 else (blks >= n_pos) & sf
    row = np.where(mag == 0, 0, np.where(neg ^ flip, -mag, mag)).astype(np.int8)
    if spk != 0:
        row[0 if is_a else 32] = spk
    return row


def analytic_slice(mode, side, start, count, seed=None):
    if start < 0 or count < 0:
        raise ValueError("negative operand slice")
    if count == 0:
        return b""
    period = analytic_row_bytes(mode, side, seed=seed).tobytes()
    p = len(period)
    off = start % p
    head = period[off:min(p, off + count)]
    rem = count - len(head)
    if rem == 0:
        return head
    reps, tail = divmod(rem, p)
    return head + period * reps + period[:tail]


def pad_hash(hasher,size):
    hasher.update(bytes(-size%1024));return hasher.digest()


def operand(seed,side,rows,k,key,save=None,raw_sha=None,*,operand_mode="stock"):
    mode=normalize_operand_mode(operand_mode)
    cells=rows*k
    xs=blake3(XOF_DOMAIN+side,key=seed) if mode=="stock" else None
    vals=blake3(key=key); scales=blake3(key=key)
    with (save.open("xb") if save is not None else nullcontext(None)) as out:
        for i in range(0,cells,BLOCK_CELLS):
            n=min(BLOCK_CELLS,cells-i)
            codes=source_chunk(xs,i,n) if xs is not None else analytic_slice(mode,side,i,n,seed=seed)
            vals.update(codes)
            if out is not None:out.write(codes)
            if raw_sha is not None:raw_sha.update(codes)
    scale_size=cells//4
    for i in range(0,scale_size,len(ONES)):scales.update(ONES[:min(len(ONES),scale_size-i)])
    vr,sr=pad_hash(vals,cells),pad_hash(scales,scale_size)
    return blake3(vr+sr,key=key).digest(),vr,sr


def expected_roots(plan, save=None, hashes=None, *, operand_mode="stock"):
    m,n,k,h,w=plan.dims
    pieces={}
    for side,rows,key in zip((b"A",b"B"),(m,n),plan.keys,strict=True):
        who=side.decode("ascii")
        raw_sha = hashlib.sha256() if hashes is not None else None
        parts=operand(plan.seed,side,rows,k,key,(save/(who+".i8")) if save is not None else None,raw_sha,operand_mode=operand_mode)
        if raw_sha is not None:
            hashes[who+".i8"] = raw_sha.hexdigest()
        pieces[who]=dict(zip(("commitment","value_root","scale_root"),(x.hex() for x in parts),strict=True))
    roots=derive(plan,bytes.fromhex(pieces["A"]["commitment"]),bytes.fromhex(pieces["B"]["commitment"]))
    return roots,pieces


def publish(directory, create):
    directory=directory.resolve()
    if directory.exists():raise FileExistsError(directory)
    directory.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-job-",dir=directory.parent) as tmp:
        stage=Path(tmp)/"new";stage.mkdir()
        result=create(stage)
        stage.rename(directory)
    return result


def check_raw_context(directory, meta):
    """Require the on-disk proof job to encode the original control and root receipt."""
    plan = read_control(directory)
    roots = load_roots(plan, directory / "roots.bin")
    expected = plan.meta(roots)
    for name, value in expected.items():
        if meta.get(name) == value:
            continue
        if (
            name == "share_target_hex"
            and expected.get("share_bound_hex") == "ff" * 32
            and meta.get("share_bound_hex") == "ff" * 32
            and isinstance(meta.get(name), str)
            and len(meta[name]) == 64
        ):
            _, _, k, h, w = plan.dims
            scale = min((1 << 32) - 1, h * w * k)
            if int(meta[name], 16) * scale >= (1 << 256) - 1:
                continue
        raise ValueError("raw-row proof metadata differs from the committed GPU job")
    return plan


def candidate_panels(directory, meta, row, col):
    """Encode only opened rows, retaining their original global noise addresses."""
    k = meta["k"]
    seed_a = bytes.fromhex(meta["seed_a"])
    seed_b = bytes.fromhex(meta["seed_b"])
    panels = []
    for side, name, rows, first, count, e_seed in (
        (0, "A", meta["m"], row, meta["h"], seed_a),
        (1, "B", meta["n"], col, meta["w"], seed_b),
    ):
        if not 0 <= first <= rows - count:
            raise ValueError("opened rows exceed their committed operand")
        codes = np.memmap(directory / f"{name}.i8", mode="r", dtype=np.int8,
                          offset=first*k, shape=(count, k))
        try:
            panels.append(encode_global_rows(codes,side,first,e_seed,seed_b))
        finally:
            del codes
    return panels


def encode_global_rows(codes, side, first, e_seed, seed_b):
    from fast_prepare import Rank32Product
    from host_math import noise_lines, row_parameters, unit_scale_norms

    count,k=codes.shape
    product=Rank32Product(noise_lines(seed_b,side,1,range(k)))
    encoded=np.empty((count,k),dtype=np.uint8)
    for start in range(0,count,32):
        stop=min(count,start+32)
        block=codes[start:stop]
        e=noise_lines(e_seed,side,0,range(first+start,first+stop))
        product.write_mixed(e,block,*row_parameters(*unit_scale_norms(block)),encoded[start:stop])
    return encoded


def proof_for_output(plan, roots, hits, directory, native_dir, *, checked_count, full_reference=False, gpu_prover=None, env=None, prover_env=None, operand_mode="stock", device=None):
    """Skip host operand generation until a checked, witness-eligible record exists."""
    mode = normalize_operand_mode(operand_mode)
    meta = plan.meta(roots)
    total = (meta["m"]//meta["h"])*(meta["n"]//meta["w"])
    first = next(host.ticket_records(directory, meta, hits), None) if checked_count else None
    if first is None:
        # verified_records exhaustively checks the complete sparse file before
        # yielding, including when every returned record exceeds the witness cap.
        pretty(directory / "job.json", meta)
        status = "no_admissible_hit" if checked_count else "no_difficulty_hit"
        return {"status":status, "tickets":total, "hits_checked":0,
                "cpu_recomputed_roots":False}
    if full_reference:
        build(plan, roots, directory, True, operand_mode=mode)
    if gpu_prover is not None:
        from gpu_proof import prove_candidates
        if not full_reference:pretty(directory/"job.json",dict(meta,proof_inputs="gpu_prover"))
        return prove_candidates(plan,roots,hits,directory,Path(gpu_prover),native_dir,
                                full_reference=full_reference,env=env if env is not None else prover_env,operand_mode=mode,device=device)
    if not full_reference:
        hashes = {}
        regenerated, pieces = expected_roots(plan, directory, hashes, operand_mode=mode)
        if regenerated != roots:
            raise ValueError("GPU roots differ from independently regenerated source operands")
        meta.update(proof_inputs="candidate_rows", sha256=hashes)
        pretty(directory / "commitments.json", pieces)
        pretty(directory / "job.json", meta)
    verified = host.finish(directory, hits, native_dir)
    verified.update(cpu_recomputed_roots=True, proof_inputs="full_planes" if full_reference else "candidate_rows")
    return verified


def attempt(prep, args, directory, worker=None, *, cancel_file=None):
    """Prepare a job, scan it and open eligible tickets using the same checked outputs."""
    if not args.scanner or getattr(args, "cpu_reference", False):
        raise ValueError("--native-dense requires a GPU scanner")
    header, ancestors, _ = host.headers(prep)
    share_target = getattr(prep, "share_target", None)
    if share_target is None and getattr(prep, "job", None):
        try:
            ext = json.loads(Path(prep.job).read_text(encoding="utf-8"))
            if isinstance(ext, dict) and type(ext.get("share_target")) is int:
                share_target = ext["share_target"]
        except (OSError, ValueError):
            pass
    h, w = map(int, prep.tile.lower().split("x"))
    plan = Plan((prep.m, prep.n, prep.k, h, w), bytes.fromhex(prep.seed) if prep.seed else secrets.token_bytes(32),
                header, tuple(ancestors), share_target=share_target)

    def launch(stage):
        display = getattr(args, "rate_display", None)
        if display is not None:
            display.phase("scanning")
            scan_start = time.perf_counter()
        if cancel_file is not None:
            roots, count, report = scan_plan(plan, args, stage, worker, cancel_file=cancel_file)
        else:
            roots, count, report = scan_plan(plan, args, stage, worker)
        total_tiles = (prep.m // h) * (prep.n // w)
        if isinstance(report, dict) and report.get("aborted") is True:
            raw_tiles = report.get("tiles", 0)
            scanned_tiles = raw_tiles if type(raw_tiles) is int and 0 <= raw_tiles <= total_tiles else 0
            scanned_macs = scanned_tiles * h * w * prep.k
            if display is not None and scanned_tiles > 0:
                end = time.perf_counter()
                display.completed(scanned_macs, end - scan_start, end, "job changed")
            outcome = {
                "status": "aborted_new_job",
                "aborted": True,
                "tickets": total_tiles,
                "scanned_tiles": scanned_tiles,
                "hits_checked": 0,
                "threshold_hits": 0,
                "cpu_recomputed_roots": False,
            }
            if getattr(args, "stream_b", False):
                outcome.update(
                    streamed_b=False,
                    dense_macs=scanned_macs,
                    covered_windows=0,
                    scan_wall_s=report.get("scan_wall_s", 0.0),
                    scan_equivalent_th_s=report.get("scan_equivalent_th_s", 0.0),
                )
                if getattr(args, "fast_profile", False):
                    outcome["streamed_a"] = True
            return outcome
        if display is not None:
            end = time.perf_counter()
            display.completed(prep.m*prep.n*prep.k, end-scan_start, end,
                              "opening / verifying" if count else "scan complete")
        with abort_on_error(worker):
            (stage / "job.params").write_bytes(params(plan, roots))
            pretty(stage / "scan-report.json", report)
        if not getattr(args, "fast_profile", False):
            print(json.dumps(report), flush=True)
        outcome = proof_for_output(plan, roots, stage/"hits.phits", stage, args.native_dir, checked_count=count,
                                   full_reference=getattr(args,"native_full_reference",False),gpu_prover=getattr(args,"gpu_prover",None),
                                   env=scanner_environment(args),operand_mode=preset_operand_mode(args),
                                   device=getattr(args, "device", None))
        outcome["threshold_hits"] = count
        if getattr(args,"stream_b",False):
            outcome.update(streamed_b=report["streamed_b"],dense_macs=prep.m*prep.n*prep.k,covered_windows=report["passes"],
                           scan_wall_s=report["scan_wall_s"],scan_equivalent_th_s=report["scan_equivalent_th_s"])
            if getattr(args, "fast_profile", False):
                outcome["streamed_a"] = True
        return outcome

    return publish(directory, launch)


def build(plan, reported, stage, materialize, *, operand_mode="stock"):
    roots,pieces=expected_roots(plan,stage if materialize else None,operand_mode=operand_mode)
    if reported is not None and roots!=reported: raise ValueError("GPU commitment differs from independently regenerated source operands")
    meta=plan.meta(roots)
    (stage/"control.bin").write_bytes(plan.encode());(stage/"roots.bin").write_bytes(ROOTS.pack(ROOTS_MAGIC,*roots))
    (stage/"job.params").write_bytes(params(plan,roots))
    pretty(stage/"commitments.json",pieces)
    if materialize:
        m,n,k,h,w=plan.dims
        for side,who,rows in ((0,"A",m),(1,"B",n)):
            raw=np.memmap(stage/(who+".i8"),mode="r",shape=(rows,k),dtype=np.int8)
            out=np.memmap(stage/(who+".e4m3"),mode="w+",shape=(rows,k),dtype=np.uint8)
            try:
                prepare_operand(raw,side,roots[2+side],roots[3],out=out);out.flush()
            finally:
                del raw,out
        np.arange(h*w,dtype="<u2").tofile(stage/"lanes.u16le")
        meta["sha256"]={n:host._stream_sha(stage/n) for n in ("A.i8","B.i8","A.e4m3","B.e4m3","lanes.u16le")}
    pretty(stage/"job.json",meta)
    return {"status":"materialized" if materialize else "roots_cpu_verified", "cpu_recomputed_roots":True,
            "hash_a":roots[0].hex(),"hash_b":roots[1].hex(),"tag":params(plan,roots)[128:].hex()}


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("plan",help="create a one-request GPU control with no source-matrix generation")
    a.add_argument("directory",type=Path);a.add_argument("--job",type=Path,help="V4 header+ancestor JSON; absent means a synthetic offline job")
    a.add_argument("--bits",default="1e0fffff");a.add_argument("--seed",help="32-byte hex seed (default fresh random bytes)")
    add_geometry_options(a)
    a.add_argument("--stream-b",action="store_true",help="check that the unchanged native control geometry supports streamed B")
    for mode in ("inspect","reference","verify","materialize","prove"):
        a=sub.add_parser(mode);a.add_argument("control",type=Path)
        if mode!="reference":a.add_argument("roots",type=Path,help="device roots.bin")
        if mode in ("inspect","prove"):a.add_argument("hits",type=Path,help="device .phits")
        if mode!="inspect":a.add_argument("directory",type=Path,help="new output directory")
        if mode=="reference":a.add_argument("--materialize",action="store_true")
        if mode=="inspect":
            a.add_argument("--scan-report",type=Path,help="also verify the scanner JSON against this control, the full coverage and the sparse file")
            a.add_argument("--stream-b",action="store_true",help="require a matching streamed-B scan report")
            a.add_argument("--variant",choices=STREAM_VARIANTS,help="require this kernel variant in the scan report")
        if mode=="prove":
            a.add_argument("--native-dir",type=Path,help="local pinned official pearl_mining module directory")
            a.add_argument("--full-reference",action="store_true",help="materialize complete CPU reference FP8 planes")
            a.add_argument("--gpu-prover",type=Path,help="external dense V4 Merkle proof constructor executable")
            a.add_argument("--operand-mode",choices=("stock",*_ECO_SPECS),help="dense operand generator mode")
    a=sub.add_parser("check-proof",help="verify an existing dense proof against a specific returned sparse ticket; reads files only")
    a.add_argument("control",type=Path);a.add_argument("roots",type=Path);a.add_argument("hits",type=Path)
    a.add_argument("tile",type=int,help="global decimal tile index");a.add_argument("proof",type=Path,help="raw V4 proof from the remote GPU")
    a.add_argument("--native-dir",type=Path,help="directory containing the pinned official pearl_mining verifier")
    a.add_argument("--operand-mode",choices=("stock",*_ECO_SPECS),help="dense operand generator mode")
    return p.parse_args()


def main():
    a=arguments()
    if a.command=="check-proof":
        from gpu_proof import check_existing_proof
        result=check_existing_proof(a.control,a.roots,a.hits,a.tile,a.proof,a.native_dir,operand_mode=a.operand_mode)
    elif a.command=="plan":
        header,ancestors,source=host.headers(a);h,w=map(int,a.tile.lower().split("x"))
        plan=Plan((a.m,a.n,a.k,h,w),bytes.fromhex(a.seed) if a.seed is not None else secrets.token_bytes(32),header,tuple(ancestors))
        if a.stream_b: streamed_variant(a,plan.dims)
        def create(d):
            encoded=plan.encode();(d/"control.bin").write_bytes(encoded)
            summary={"status":"planned","source":source,"generator":GENERATOR,"pin":PIN,"dimensions":plan.dims,
                     "source_seed_hex":plan.seed.hex(),"bytes":len(encoded),"sha256":hashlib.sha256(encoded).hexdigest()}
            if a.stream_b: summary["stream_b_compatible"]=True
            pretty(d/"plan.json",summary);return summary
        result=publish(a.directory,create)
    else:
        plan=read_control(a.control)
        roots=load_roots(plan,a.roots) if a.command!="reference" else None
        if a.command in ("reference","verify","materialize"):
            result=publish(a.directory,lambda d:build(plan,roots,d,a.command=="materialize" or getattr(a,"materialize",False)))
        else:
            count=parse_hits(plan,roots,a.hits)
            result={"status":"device_record_consistent" if count else "no_reported_difficulty_hit",
                    "cpu_recomputed_roots":False,"checked_digest_records":count,"tag":params(plan,roots)[128:].hex()}
            if a.command=="inspect":
                if (a.stream_b or a.variant) and not a.scan_report:
                    raise ValueError("--stream-b or --variant requires --scan-report when inspecting a job")
                if a.scan_report:
                    report=json.loads(a.scan_report.read_bytes())
                    if a.stream_b and a.variant is None and isinstance(report,dict): a.variant=report.get("variant")
                    check_native_report(report,plan,a,count)
                    result.update(scan_report_verified=True,streamed_b=a.stream_b,covered_tickets=report["tiles"])
                    if a.stream_b:
                        m,n,k,_,_=plan.dims
                        result.update(dense_macs=m*n*k,covered_windows=report["passes"])
            if a.command=="prove" and count:
                mode=normalize_operand_mode(a.operand_mode if a.operand_mode is not None else (os.environ.get("PEARL_OPERAND_MODE") or os.environ.get("PEARL_ABLATION_MODE")))
                child_env={**os.environ,"PEARL_OPERAND_MODE":mode} if a.operand_mode is not None else None
                def prove(stage):
                    (stage/"control.bin").write_bytes(plan.encode())
                    (stage/"roots.bin").write_bytes(ROOTS.pack(ROOTS_MAGIC,*roots))
                    (stage/"job.params").write_bytes(params(plan,roots))
                    return proof_for_output(plan,roots,a.hits,stage,a.native_dir,checked_count=count,
                                            full_reference=a.full_reference,gpu_prover=a.gpu_prover,
                                            env=child_env,operand_mode=mode)
                result=publish(a.directory,prove)
                result["checked_digest_records"]=count
    print(json.dumps(result,indent=2));return 0


if __name__=="__main__":
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError,ImportError) as error:raise SystemExit(f"error: {error}")
