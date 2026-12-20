#!/bin/bash
set -eu
s="$PWD/patched-src/ggml"
vendor="$HOME/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2/lib"
"$HOME/Projects/llm-bench/.toolchain/gcc14/usr/bin/g++-14" -O3 -std=gnu++17 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d -I"$s/include" -I"$s/src" -I"$s/src/ggml-cpu" -I../../k1-final-20261128-r1/source/ggml/src test-prefill.cpp -o test-prefill -Lbuild/bin -lggml-cpu -lggml-base -Wl,-rpath-link,"$vendor"
sudo -n env -i LD_LIBRARY_PATH="$PWD/build/bin:$vendor:$HOME/Projects/llm-bench/.toolchain/spine-tcm" SPINE_K1_SPLIT_FFN=2 SPINE_K1_SPLIT_PREFILL=3 SPINE_K1_SPLIT_PACK=1 SPINE_K1_TRIM_DECODE=1 timeout 120 ./test-prefill
