#!/usr/bin/env bash
set -euo pipefail
base=../../k1-prefill-20261219
r=../../finals-merge-20261218-tcm
tool=../../toolchain/toolchain/riscv
bench=../../../spacemit/bench/k1-split
patch -o trim.cpp ../../k1-balance-20261219-r10/src/ime.cpp < ../trim.patch
patch -o one.cpp "$bench"/test-prefill.cpp < ../one-row.patch
sed '/return traits(op)->compute_forward/i\    if (params->ith == 0) { fprintf(stderr, "ime-width %s %ld\\n", op->src[0]->name, (long) op->src[0]->ne[1]); }' "$bench/prefill-mock.cpp" > mock.cpp
sed 's/n >= 2 \* w->ne\[0\]/n > 2 * w->ne[0]/' trim.cpp > missing.cpp
cat > half.expected <<'EOF'
ime-width blk.3.attn_q.weight 2048
ime-width blk.0.ffn_up.weight 3072
ime-width blk.3.attn_q.weight 4096
ime-width blk.0.ffn_up.weight 4608
EOF
cat > trim.expected <<'EOF'
ime-width blk.3.attn_q.weight 2304
ime-width blk.0.ffn_up.weight 3328
ime-width blk.3.attn_q.weight 4352
ime-width blk.0.ffn_up.weight 4864
EOF
for name in one mock trim missing; do
    (cd "$base" && bash cross.sh "$OLDPWD/$name.cpp" "$OLDPWD/$name.o")
done
for version in trim missing; do
    "$tool/bin/riscv64-unknown-linux-gnu-g++" -o "$version" "$version.o" mock.o one.o "$base"/{repack,quant}.o "$r/rvv_kernels.cpp.o" -L"$r/build-rvv/bin" -lggml-cpu -lggml-base -pthread
done
export SPINE_K1_SPLIT_FFN=2 SPINE_K1_SPLIT_PACK=1 SPINE_K1_SPLIT_PREFILL=3
for arm in half trim missing; do
    case $arm in
        half) version=trim; export SPINE_K1_TRIM_DECODE=0 ;;
        trim) version=trim; export SPINE_K1_TRIM_DECODE=1 ;;
        missing) version=missing; export SPINE_K1_TRIM_DECODE=1 ;;
    esac
    timeout 120 qemu-riscv64 -L "$tool/sysroot" -E LD_LIBRARY_PATH="$r/build-rvv/bin" -cpu rv64,v=true,vlen=256,elen=64,zfh=true,zvfh=true "./$version" > "$arm.log" 2> "$arm.err"
    diff -u ../expected.txt "$arm.log"
    grep '^ime-width ' "$arm.err" > "$arm.width"
    if [[ "$arm" == missing ]]; then
        diff -u trim.expected missing.width > rejected.diff && exit 1 || test "$?" -eq 1
    else
        diff -u "$arm.expected" "$arm.width"
    fi
done
