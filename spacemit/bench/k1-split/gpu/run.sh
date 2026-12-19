#!/bin/bash
set -euo pipefail
set -C
cd "$(dirname "$0")"
test ! -e trial
mkdir trial
exec > trial/log 2>&1
export LD_LIBRARY_PATH="$(realpath ../build/bin)"
model="$HOME/Projects/spacemit-llama/models/Qwen3.5-2B-MTP-Q4_0-embQ4_0-dv64k.gguf"
set -x
glslc -O dot.comp -o dot.spv
g++ -std=c++17 -O1 -I../../k1-final-20261128-r1/source/ggml/include dot.cpp -L"$LD_LIBRARY_PATH" -lggml-base -lvulkan -o dot
timeout 90 ./dot "$model"
