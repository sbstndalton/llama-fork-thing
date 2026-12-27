#!/usr/bin/env python3
"""Check that a llama-server models.ini Qwen4 section carries every parity setting
required so Qwen4 keeps expected parity settings after the 2026-12-25 upstream sync
(llama.cpp 525dba565).

Usage:
  python3 tools/check-qwen4-settings.py <path/to/models.ini> [--section <exact-name>]
  python3 tools/check-qwen4-settings.py --self-test

Exit codes:
  0  all checked Qwen4 section(s) have every required setting with an accepted value
  1  missing/wrong setting or no matching Qwen4 section found
  2  usage / file error
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


TRUTHY = {"1", "true", "on", "yes"}
FALSEY = {"0", "false", "off", "no"}


@dataclass(frozen=True)
class Requirement:
    key: str
    expected_display: str
    upstream_pr: str
    reason: str
    accepted: Tuple[str, ...]
    negated_key: Optional[str] = None


REQUIRED: List[Requirement] = [
    Requirement(
        key="env.GGML_SYCL_DENSE_ESIMD_MAX_COLS",
        expected_display="0",
        upstream_pr="#32750",
        reason="disable dense ESIMD GEMM on Qwen4 M*K>=16.78M dense projections (81..256-token chunks / pre-reorder 9..256)",
        accepted=("0",),
    ),
    Requirement(
        key="prompt-hints",
        expected_display="off",
        upstream_pr="#33394",
        reason="disable default-on tool-choice prompt hint injection that alters tokens and prefix cache keys",
        accepted=("off", "false", "0"),
    ),
    Requirement(
        key="kv-unified-preempt",
        expected_display="false",
        upstream_pr="#33562",
        reason="explicitly disable unified KV preemption on Qwen4 (also auto-off when kv-pool-protect-slot is set)",
        accepted=("false", "off", "0"),
        negated_key="no-kv-unified-preempt",
    ),
]

# Switches kept off by default in code: fail if a preset accidentally turns any of them on.
MUST_STAY_OFF: List[Tuple[str, str]] = [
    ("env.GGML_SYCL_FA_KV_ROWS", "#33487 (must stay 0 so #73 sparse prefill stays active)"),
    ("env.GGML_SYCL_FA_DPAS_F16_KV", "#32486 (must stay 0; separate from fork GGML_SYCL_FA_DPAS_F16)"),
    ("env.GGML_SYCL_FA_DPAS_Q8_0_RETILE", "#32486 (must stay 0)"),
]


def parse_llama_ini(text: str) -> Tuple[Dict[str, str], Dict[str, Dict[str, str]]]:
    """Parse llama.cpp models.ini (supports global [*] section, #/; comments, backslash line continuations)."""
    global_opts: Dict[str, str] = {}
    sections: Dict[str, Dict[str, str]] = {}
    current_name: Optional[str] = None
    current: Dict[str, str] = global_opts

    raw_lines = text.splitlines()
    logical_lines: List[str] = []
    buf = ""
    for line in raw_lines:
        stripped = line.rstrip("\r\n")
        if buf:
            buf += "\n" + stripped.lstrip()
        else:
            buf = stripped
        if buf.endswith("\\"):
            buf = buf[:-1]
            continue
        logical_lines.append(buf)
        buf = ""
    if buf:
        logical_lines.append(buf)

    for line in logical_lines:
        s = line.strip()
        if not s or s.startswith("#") or s.startswith(";"):
            continue
        m = re.match(r"^\[(.+)\]$", s)
        if m:
            name = m.group(1).strip()
            if name == "*":
                current_name = "*"
                current = global_opts
            else:
                current_name = name
                current = sections.setdefault(name, {})
            continue
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip()
        # strip inline comment if unquoted (conservative: only whitespace + # or ;)
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("\"", "\x27"):
            v = v[1:-1]
        else:
            v = re.split(r"\s+[#;]", v, maxsplit=1)[0].strip()
        current[k] = v

    return global_opts, sections


def check_section(name: str, merged: Dict[str, str]) -> List[str]:
    errors: List[str] = []
    for req in REQUIRED:
        if req.key in merged:
            val = merged[req.key].strip().lower()
            if val not in req.accepted:
                errors.append(
                    f"[{name}] {req.key} = {merged[req.key]!r} (expected {req.expected_display!r}; {req.upstream_pr}: {req.reason})"
                )
        elif req.negated_key and req.negated_key in merged:
            val = merged[req.negated_key].strip().lower()
            if val not in TRUTHY:
                errors.append(
                    f"[{name}] {req.negated_key} = {merged[req.negated_key]!r} (expected true, or set {req.key} = {req.expected_display}; {req.upstream_pr})"
                )
        else:
            errors.append(
                f"[{name}] MISSING {req.key} = {req.expected_display} ({req.upstream_pr}: {req.reason})"
            )

    for env_key, note in MUST_STAY_OFF:
        if env_key in merged:
            val = merged[env_key].strip().lower()
            if val not in ("0", "false", "off", ""):
                errors.append(f"[{name}] {env_key} = {merged[env_key]!r} must stay 0 ({note})")

    return errors


def check_ini_file(path: str, section_filter: Optional[str] = None) -> Tuple[int, List[str], List[str]]:
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    global_opts, sections = parse_llama_ini(text)

    if section_filter:
        if section_filter not in sections:
            return 1, [], [f"section [{section_filter}] not found in {path}"]
        targets = [section_filter]
    else:
        targets = [s for s in sections if "qwen4" in s.lower()]
        if not targets:
            return 1, [], [f"no Qwen4 section (matching *qwen4*) found in {path}"]

    all_errors: List[str] = []
    for name in targets:
        merged = dict(global_opts)
        merged.update(sections[name])
        all_errors.extend(check_section(name, merged))

    return (0 if not all_errors else 1), targets, all_errors


def run_self_test() -> int:
    def check_str(content: str, section: Optional[str] = None) -> Tuple[int, List[str]]:
        with tempfile.NamedTemporaryFile("w", suffix=".ini", delete=False) as tf:
            tf.write(content)
            tmp = tf.name
        try:
            rc, _, errs = check_ini_file(tmp, section)
            return rc, errs
        finally:
            os.unlink(tmp)

    valid = """
[*]
kv-unified = true

[Qwen4-35B-A3B-Unbound-v1.4-Q4_K_M]
kv-pool-protect-slot = 0
kv-unified-preempt = false
prompt-hints = off
env.GGML_SYCL_DENSE_ESIMD_MAX_COLS = 0
"""
    rc, errs = check_str(valid)
    assert rc == 0 and not errs, f"valid INI failed: {errs}"

    # Missing each required key individually must fail
    for drop in ("env.GGML_SYCL_DENSE_ESIMD_MAX_COLS", "prompt-hints", "kv-unified-preempt"):
        broken = "\n".join(l for l in valid.splitlines() if not l.startswith(drop))
        rc, errs = check_str(broken)
        assert rc == 1 and any(drop in e for e in errs), f"missing {drop} was not caught: rc={rc} errs={errs}"

    # Wrong value must fail
    wrong = valid.replace("prompt-hints = off", "prompt-hints = on")
    rc, errs = check_str(wrong)
    assert rc == 1 and any("prompt-hints" in e for e in errs), f"wrong prompt-hints not caught: {errs}"

    # Turning on an off-by-default SYCL gate must fail
    bad_gate = valid + "env.GGML_SYCL_FA_KV_ROWS = 1\n"
    rc, errs = check_str(bad_gate)
    assert rc == 1 and any("GGML_SYCL_FA_KV_ROWS" in e for e in errs), f"enabled FA_KV_ROWS not caught: {errs}"

    # Negated key no-kv-unified-preempt = true accepted
    neg = valid.replace("kv-unified-preempt = false", "no-kv-unified-preempt = true")
    rc, errs = check_str(neg)
    assert rc == 0 and not errs, f"no-kv-unified-preempt failed: {errs}"

    # Global [*] inheritance works, and section override still checked
    glob_ok = """
[*]
prompt-hints = off
kv-unified-preempt = false
env.GGML_SYCL_DENSE_ESIMD_MAX_COLS = 0

[Qwen4-Test]
kv-pool-protect-slot = 0
"""
    rc, errs = check_str(glob_ok)
    assert rc == 0 and not errs, f"global inheritance failed: {errs}"

    # Missing Qwen4 section must fail
    rc, errs = check_str("[Llama3-8B]\nprompt-hints = off\n")
    assert rc == 1, "missing Qwen4 section was not caught"

    print("check-qwen4-settings.py --self-test: ALL PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Qwen4 models.ini parity settings.")
    ap.add_argument("ini_path", nargs="?", help="Path to models.ini")
    ap.add_argument("--section", default=None, help="Exact INI section name (default: all sections containing qwen4)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.ini_path:
        ap.print_usage(sys.stderr)
        return 2
    if not os.path.isfile(args.ini_path):
        print(f"error: file not found: {args.ini_path}", file=sys.stderr)
        return 2

    rc, targets, errs = check_ini_file(args.ini_path, args.section)
    if rc == 0:
        joined = ", ".join(targets)
        print(f"OK: {len(targets)} Qwen4 section(s) verified ({joined})")
    else:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
