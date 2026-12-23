#!/usr/bin/env python3
"""Check r65-final libggml-cpu.asm for TLS calls and vector spills in hot kernels."""
import json
import re
import sys
from pathlib import Path

asm_path = Path(sys.argv[1])
asm = asm_path.read_text(encoding="utf-8", errors="replace")

# Preferred labels: exact substring match on the demangled symbol, @plt entries excluded.
KEYS = [
    ("rvv::quantize_a_4row_i8(", "hot"),
    ("rvv::quantize_a_4row_i8k(", "hot"),
    ("rvv::quantize_a_4row_i8_hp(", "info"),
    ("ime1::quantize_a_4row_i8(", "hot"),
    ("spine_k1_ssm_conv_cpu(", "hot"),
    ("ggml_compute_forward_ssm_conv", "hot"),
    ("rvv::forward_rms_norm_f32(", "hot"),
    ("ggml_compute_forward_rms_norm_mul_fused", "hot"),
    ("ggml_compute_forward_add_rms_norm_mul_fused", "info"),
    ("ggml_compute_forward_rms_norm", "hot"),
    ("ggml_compute_forward_rope", "hot"),
    ("spine_k1_gdn_prefill128(", "hot"),
    ("ggml_gdn_decode_step_rvv(", "hot"),
    ("ggml_gdn_decode_step_rvv_generic(", "info"),
]

header_re = re.compile(r"^([0-9a-f]+) <([^>]+)>:$", re.M)
blocks = {}
order = []
for m in header_re.finditer(asm):
    sym = m.group(2)
    start = m.end()
    nxt = asm.find("\n\n", start)
    body = asm[start:nxt if nxt != -1 else len(asm)]
    blocks.setdefault(sym, body)
    order.append(sym)

result = []
for key, level in KEYS:
    matches = [s for s in order if key in s and "@plt" not in s]
    if not matches:
        print(f"{key:46s} NOT_FOUND")
        result.append({"key": key, "level": level, "found": False})
        continue
    sym = matches[0]
    body = blocks[sym]
    insns = len([ln for ln in body.splitlines() if re.match(r"^\s+[0-9a-f]+:", ln)])
    tls = len(re.findall(r"__tls_get_addr", body))
    spills = len(re.findall(r"\b(vs[1248]r\.v|vl[1248]r\.v)\b", body))
    pref = len(re.findall(r"\bprefetch\.r\b", body))
    result.append({"key": key, "level": level, "found": True, "symbol": sym,
                   "insns": insns, "tls": tls, "spills": spills, "prefetch": pref})
    print(f"{key:46s} insns={insns:4d} tls={tls} spills={spills} prefetch={pref} ({sym[:60]})")

Path("static-audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
hot_bad = [r for r in result if r.get("level") == "hot" and r.get("found") and (r["tls"] or r["spills"])]
missing = [r for r in result if not r.get("found")]
if hot_bad:
    print("STATIC_AUDIT_HOT_ISSUES: " + ", ".join(f"{r['key']} tls={r['tls']} spills={r['spills']}" for r in hot_bad))
if missing:
    print("STATIC_AUDIT_MISSING: " + ", ".join(r["key"] for r in missing))
print("STATIC_AUDIT_RECORDED")
