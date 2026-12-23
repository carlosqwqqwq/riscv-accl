#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
new="$(cd ../main && pwd)"
python3 -B static_audit.py "$new/../libggml-cpu.asm" | tee static-audit.log
python3 -B decode_abba.py | tee decode-abba.log
bash perf_stat.sh | tee perf-stat.log
