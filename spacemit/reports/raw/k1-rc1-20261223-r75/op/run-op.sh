#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
B=/home/moyamryia/Projects/riscv-accl-bench-2026-09-27
BIN="$(cd ../main && pwd)/build/bin"
R64="/home/moyamryia/Projects/riscv-accl-bench-2026-09-27/k1-cache-20261222-r64"
echo "=== test-gdn default ==="
LD_LIBRARY_PATH="$BIN" "$BIN/test-gdn" 2>&1 | tail -n 1 | tee gate-gdn.log
grep -q "PASS: 158 cases" gate-gdn.log
echo "=== test-prefill default ==="
LD_LIBRARY_PATH="$BIN" "$R64/test-prefill" 2>&1 | tail -n 1 | tee gate-prefill-default.log
grep -q "errors=0" gate-prefill-default.log
echo "=== test-prefill m4=0 ==="
LD_LIBRARY_PATH="$BIN" SPINE_K1_IME_DIRECT_M4=0 "$R64/test-prefill" 2>&1 | tail -n 1 | tee gate-prefill-m40.log
grep -q "errors=0" gate-prefill-m40.log
echo "=== test-head d8/d9 ==="
: > gate-head.log
for d in 8 9; do
  out=$(LD_LIBRARY_PATH="$BIN" SPINE_K1_SPLIT_DECODE=$d "$R64/test-head" 2>&1 | tail -n 1)
  echo "head d=$d: $out" | tee -a gate-head.log
  echo "$out" | grep -q "errors=0"
done
echo GATES_OK
