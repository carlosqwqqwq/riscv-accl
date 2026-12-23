#!/usr/bin/env bash
set -euo pipefail
b=/home/moyamryia/Projects/riscv-accl-bench-2026-09-27
r64="$b/k1-cache-20261222-r64/main/build/bin"
r65="$b/k1-leftover-20261223-r66/main/build/bin"
spert=/home/moyamryia/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib
tcm=/home/moyamryia/Projects/llm-bench/.toolchain/spine-tcm
m2b="$b/k1-mtp-20261222-r61/models/2B-orig-d2t64k.gguf"
m4b="$b/k1-mtp-20261222-r60/models/4B-orig-d2t64k.gguf"
for tag in r64 r65; do
  if [ "$tag" = r64 ]; then lib=$r64; else lib=$r65; fi
  for spec in "2B:$m2b" "4B:$m4b"; do
    name=${spec%%:*}
    mp=${spec#*:}
    echo "=== $tag $name tg16 ==="
    LD_LIBRARY_PATH="$lib:$tcm:$spert" perf stat \
      -e cycles:u,instructions:u,L1-dcache-loads:u,L1-dcache-load-misses:u \
      "$lib/llama-bench" -m "$mp" -p 0 -n 16 -t 8 -r 1 2>&1 | tail -n 16
  done
done
echo PERF_STAT_DONE
