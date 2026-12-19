#!/usr/bin/env bash
# Use the merged build from finals-candidates/verify_local.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
merged=$(realpath "${1:?Give the merged build directory.}")
tc="$repo/lab/toolchain/toolchain/riscv"
work=$(mktemp -d)
echo "$work"
cpu=ggml/src/ggml-cpu
src="$merged/source"
mkdir -p "$work/$cpu/spacemit"
cp "$src/$cpu/ggml-cpu.c" "$work/$cpu/"
cp "$src/$cpu/spacemit/"ime.{h,cpp} "$work/$cpu/spacemit/"
for patch in dual-cluster-split-all k1-prefill; do
    patch -d "$work" --batch -p1 < "$repo/spacemit/experiments/2026-12-19-$patch.patch"
done
# Keep the vendor quantizers. The mock replaces the two matrix kernels.
sed '/^namespace {$/,$d' "$src/$cpu/spacemit/ime1_kernels.cpp" > "$work/quant.cpp"
echo '}' >> "$work/quant.cpp"
lib="$merged/build-rvv/bin"
"$tc/bin/riscv64-unknown-linux-gnu-g++" -std=gnu++17 -O3 -DNDEBUG -fPIC -pthread \
    -march=rv64gcv_zfh_zvfh_zicbop_zihintpause_zba -mabi=lp64d \
    -DGGML_USE_CPU_RISCV64_SPACEMIT -DRISCV64_SPACEMIT_IME1 \
    -I"$work/$cpu" -I"$src/ggml/include" -I"$src/ggml/src" -I"$src/$cpu/spacemit" \
    -I"$src/$cpu" -I"$merged/mock-spert/include" \
    "$work/$cpu/spacemit/ime.cpp" "$src/$cpu/spacemit/repack.cpp" "$work/quant.cpp" \
    "$here/prefill-mock.cpp" "$here/test-prefill.cpp" "$merged/rvv_kernels.cpp.o" \
    -L"$lib" -lggml-cpu -lggml-base -o "$work/test-prefill"
export SPINE_K1_SPLIT_FFN=2 SPINE_K1_SPLIT_PACK=1 SPINE_K1_SPLIT_PREFILL=3
timeout 120 qemu-riscv64 -L "$tc/sysroot" -E LD_LIBRARY_PATH="$lib" \
    -cpu rv64,v=true,vlen=256,elen=64,zfh=true,zvfh=true "$work/test-prefill"
