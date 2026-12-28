#!/usr/bin/env python3
"""Generic zero-leak privacy & AST audit for Cyberminer vllm/.

Scans every tracked file in this directory for:
  - Non-loopback IPv4 addresses (LAN, CGNAT, fake-IP, public IPs)
  - Windows drive paths and Linux/macOS user home paths
  - Dated temporary build directories (/var/tmp/*-YYYYMMDD)
  - Email addresses and unexpected URLs
  - API keys, tokens, SSH/TLS private keys, bech32 wallet addresses
  - Hardcoded ISO dates (YYYY-MM-DD)
  - Long hex digests (40+ chars) outside the documented public Pearl V4 allowlist
  - Non-ASCII bytes in source/config files (bilingual UTF-8 allowed only in README.md)
  - Stray local files (.env, *.log, *.bak*, *.zip, *.safetensors, __pycache__, etc.)
  - Optional local-only regex denylist via --extra-patterns-file (never commit!)

Exits non-zero on ANY finding.
"""

import argparse
import ast
import hashlib
from pathlib import Path
import re
import sys

# Documented public upstream Pearl V4 consensus & commit digests (never personal data).
ALLOWED_PUBLIC_HEX = frozenset({
    "11956cb9c42a1b22ba6301a724b6dace9a1384fd",  # pearl-research-labs/pearl commit
    "b0c86d0cd8825f4d72260d2de46f470429eece413811d5d82b5f2e2ea0336f96",  # testnet2 genesis
    "764f8c01eef28c2df5ee31fe3942b9ed8ac5d5863801fe0bdd40b04310b45b93",  # testnet2 block 150283
    "dc622c18897d980d241c6dfc7a382538bd97af1380befe1738f364b20398fc7d",  # v4_cache.bin sha256
})

GENERIC_DENY_PATTERNS = [
    ("non_loopback_ipv4", re.compile(r"\b(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("windows_drive_path", re.compile(r"\b[A-Za-z]:\\")),
    ("user_home_path", re.compile(r"/(?:home|Users)/[a-zA-Z0-9._-]+/")),
    ("dated_tmp_dir", re.compile(r"/var/tmp/[a-zA-Z0-9._-]+-[0-9]{6,}")),
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("api_key_or_token", re.compile(r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("private_key_header", re.compile(r"BEGIN (?:OPENSSH|RSA|EC|DSA|PRIVATE) KEY")),
    ("bech32_wallet", re.compile(r"\b(?:prl1|tprl1|rprl1|bc1|tb1)[a-z0-9]{20,}\b", re.I)),
    ("iso_date", re.compile(r"\b202[0-9]-\d{2}-\d{2}\b")),
    ("long_hex_digest", re.compile(r"\b[0-9a-f]{40,}\b", re.I)),
    ("non_ascii", re.compile(r"[^\x00-\x7f]")),
]

URL_RE = re.compile(r"https?://[^\s'\"`)>]+", re.I)
ALLOWED_CODE_URL_PREFIXES = (
    "http://127.0.0.1",
    "https://127.0.0.1",
    "http://[::1]",
    "https://[::1]",
    "http://localhost",
    "http://{ns.host}",
)
ALLOWED_DOC_URL_PREFIXES = (
    *ALLOWED_CODE_URL_PREFIXES,
    "https://github.com/pearl-research-labs/pearl",
    "https://github.com/vllm-project/vllm",
    "https://huggingface.co/Qwen/",
    "https://blockbook.testnet2.pearlnetwork.net/",
)

FORBIDDEN_DIR_ENTRIES = {".env", ".git", "__pycache__", "state", "cache", "candidates", "feed", "live_feed"}
FORBIDDEN_SUFFIXES = (".log", ".zip", ".safetensors", ".pt", ".pth", ".bin", ".whl", ".so", ".dll", ".plain", ".pyc")

RELEASE_FILES = [
    ".env.example",
    "README.md",
    "async_b_staging.py",
    "compact_b.py",
    "decode_pad_sm120.py",
    "fast_guard.py",
    "fast_pipeline.py",
    "finite_guard.py",
    "gb10_autotune.py",
    "gb10_autotune_qwen4.py",
    "guard_rows.py",
    "guard_rows_kernel.py",
    "launch_docker.py",
    "live_solo_bridge.py",
    "moe_pearl_qwen4.py",
    "pearl_forward.py",
    "privacy_audit.py",
    "requirements.txt",
    "runtime_guards.py",
    "serve_opt_vllm.py",
    "serve_qwen4_vllm.py",
    "tests/test_v099_vllm_upgrades.py",
    "tests/test_vllm_offline.py",
    "worker_common.py",
    "worker_ledger_cpu.py",
    "worker_mixed.py",
    "worker_opt.py",
    "worker_opt_qwen4.py",
    "worker_rows.py",
]


def _is_valid_ipv4(token: str) -> bool:
    parts = token.split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--extra-patterns-file",
        default=None,
        help="Optional local-only newline-delimited regex file (never commit)",
    )
    p.add_argument("--print-sha256", action="store_true", help="Print SHA-256 digests of all release files")
    ns = p.parse_args()

    extra_patterns = []
    if ns.extra_patterns_file:
        for i, raw in enumerate(Path(ns.extra_patterns_file).read_text(encoding="utf-8-sig").splitlines(), 1):
            raw = raw.strip()
            if raw and not raw.startswith("#"):
                extra_patterns.append((f"extra_{i}", re.compile(raw, re.I)))

    root = Path(__file__).resolve().parent
    findings = []

    allowed_entries = set(RELEASE_FILES)
    allowed_dirs = {
        Path(rel).parents[i].as_posix()
        for rel in RELEASE_FILES
        for i in range(len(Path(rel).parents) - 1)
    }
    for entry in sorted(root.rglob("*")):
        rel = entry.relative_to(root).as_posix()
        if any(part in FORBIDDEN_DIR_ENTRIES for part in entry.relative_to(root).parts):
            findings.append((rel, 0, "forbidden_entry", rel))
            continue
        if entry.is_dir():
            if rel not in allowed_dirs:
                findings.append((rel, 0, "unexpected_dir", rel))
            continue
        if entry.name.endswith(FORBIDDEN_SUFFIXES) or ".bak" in entry.name:
            findings.append((rel, 0, "forbidden_entry", rel))
        elif rel not in allowed_entries:
            findings.append((rel, 0, "unexpected_file", rel))

    for fname in RELEASE_FILES:
        fpath = root / fname
        if not fpath.exists():
            findings.append((fname, 0, "missing_file", fname))
            continue
        raw_bytes = fpath.read_bytes()
        if b"\r\n" in raw_bytes:
            findings.append((fname, 0, "crlf_line_ending", "expected LF line endings"))
        raw_text = raw_bytes.decode("utf-8")
        if fname.endswith(".py"):
            try:
                ast.parse(raw_text, filename=fname)
            except SyntaxError as exc:
                findings.append((fname, exc.lineno or 0, "syntax_error", str(exc)))

        url_prefixes = ALLOWED_DOC_URL_PREFIXES if fname == "README.md" else ALLOWED_CODE_URL_PREFIXES
        for lineno, line in enumerate(raw_text.splitlines(), 1):
            if fname != "privacy_audit.py":
                for label, pat in GENERIC_DENY_PATTERNS:
                    if label == "non_ascii" and fname == "README.md":
                        continue
                    for m in pat.finditer(line):
                        tok = m.group(0)
                        if label == "non_loopback_ipv4" and not _is_valid_ipv4(tok):
                            continue
                        if label == "long_hex_digest" and tok.lower() in ALLOWED_PUBLIC_HEX:
                            continue
                        findings.append((fname, lineno, label, line.strip()[:140]))
                        break
                for m in URL_RE.finditer(line):
                    u = m.group(0).rstrip(".,;:")
                    if not u.startswith(url_prefixes):
                        findings.append((fname, lineno, "unexpected_url", u[:120]))
            else:
                for label in ("non_ascii", "iso_date", "email_address"):
                    pat = dict(GENERIC_DENY_PATTERNS)[label]
                    if pat.search(line):
                        findings.append((fname, lineno, label, line.strip()[:140]))
                for m in dict(GENERIC_DENY_PATTERNS)["long_hex_digest"].finditer(line):
                    if m.group(0).lower() not in ALLOWED_PUBLIC_HEX:
                        findings.append((fname, lineno, "long_hex_digest", line.strip()[:140]))

            for label, pat in extra_patterns:
                if pat.search(line):
                    findings.append((fname, lineno, label, line.strip()[:140]))

    if findings:
        print(f"PRIVACY AUDIT FAILED: {len(findings)} finding(s):", file=sys.stderr)
        for fn, ln, lbl, txt in findings:
            print(f"  {fn}:{ln} [{lbl}] {txt}", file=sys.stderr)
        return 1

    print(f"PRIVACY AUDIT PASSED: 0 leaks across {len(RELEASE_FILES)} files; AST OK; LF OK")
    if ns.print_sha256:
        for fname in sorted(RELEASE_FILES):
            h = hashlib.sha256((root / fname).read_bytes()).hexdigest()
            print(f"{h}  {fname}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
