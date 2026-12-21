#!/usr/bin/env bash
# Use the merged build from finals-candidates/verify_local.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
merged=$(realpath "${1:?Give the merged build directory.}")
case "$#,${2-}" in
    1,) patches=(19-k1-prefill) ;;
    2,--four)
        patches=(19-k1-prefill-defaults 20-k1-duo 20-k1-combo-defaults
                 21-k1-four-rows 21-k1-four-default)
        ;;
    *) echo "Usage: $0 MERGED_BUILD [--four]" >&2; exit 2 ;;
esac
tc="$repo/lab/toolchain/toolchain/riscv"
work=$(mktemp -d)
echo "$work"
cpu=ggml/src/ggml-cpu
src="$merged/source"
mkdir -p "$work/$cpu/spacemit"
cp "$src/$cpu/ggml-cpu.c" "$work/$cpu/"
cp "$src/$cpu/spacemit/"ime.{h,cpp} "$work/$cpu/spacemit/"
if [[ ${2-} == --four ]]; then
    mkdir -p "$work/ggml/include"
    cp "$src/ggml/include/spine-k1-defaults.h" "$work/ggml/include/"
    unset SPINE_K1_SPLIT_FFN SPINE_K1_SPLIT_PACK SPINE_K1_SPLIT_PREFILL SPINE_K1_SPLIT_DUO SPINE_K1_SPLIT_FOUR
else
    export SPINE_K1_SPLIT_FFN=2 SPINE_K1_SPLIT_PACK=1 SPINE_K1_SPLIT_PREFILL=3
fi
for patch in 19-dual-cluster-split-all "${patches[@]}"; do
    patch -d "$work" --batch --forward -F0 -p1 < "$repo/spacemit/experiments/2026-12-$patch.patch"
done
# Keep the vendor quantizers. The mock replaces the two matrix kernels.
sed '/^namespace {$/,$d' "$src/$cpu/spacemit/ime1_kernels.cpp" > "$work/quant.cpp"
echo '}' >> "$work/quant.cpp"
lib="$merged/build-rvv/bin"
"$tc/bin/riscv64-unknown-linux-gnu-g++" -std=gnu++17 -O3 -DNDEBUG -fPIC -pthread \
    -march=rv64gcv_zfh_zvfh_zicbop_zihintpause_zba -mabi=lp64d \
    -DGGML_USE_CPU_RISCV64_SPACEMIT -DRISCV64_SPACEMIT_IME1 \
    -I"$work/$cpu" -I"$work/ggml/include" -I"$src/ggml/include" -I"$src/ggml/src" -I"$src/$cpu/spacemit" \
    -I"$src/$cpu" -I"$merged/mock-spert/include" \
    "$work/$cpu/spacemit/ime.cpp" "$src/$cpu/spacemit/repack.cpp" "$work/quant.cpp" \
    "$here/prefill-mock.cpp" "$here/test-prefill.cpp" "$merged/rvv_kernels.cpp.o" \
    -L"$lib" -lggml-cpu -lggml-base -o "$work/test-prefill"
timeout 120 qemu-riscv64 -L "$tc/sysroot" -E LD_LIBRARY_PATH="$lib" \
    -cpu rv64,v=true,vlen=256,elen=64,zfh=true,zvfh=true "$work/test-prefill" 2>&1 | tee "$work/test.log"
if [[ ${2-} == --four ]]; then
    grep -Fxq 'split-four active' "$work/test.log"
fi
