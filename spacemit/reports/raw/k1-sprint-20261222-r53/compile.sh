#!/usr/bin/env bash
set -euo pipefail
b=/home/moyamryia/Projects/riscv-accl-bench-2026-09-27
r53=$b/k1-sprint-20261222-r53
r1=$b/k1-final-20261128-r1
vendor=/home/moyamryia/Projects/spacemit-llama/spert/spine-runtime.riscv64.0.6.2
cxx=/home/moyamryia/Projects/llm-bench/.toolchain/gcc14/usr/bin/g++-14
cd "$r1/build"

common_flags=(-DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_SCHED_MAX_COPIES=4 -DGGML_SHARED \
    -DGGML_USE_CPU_RISCV64_SPACEMIT -DGGML_USE_LLAMAFILE -DRISCV64_SPACEMIT_IME1 \
    -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -Dggml_cpu_EXPORTS \
    -I"$r53/main/patched-src/ggml/include" \
    -I"$r1/source/ggml/src/.." \
    -I"$r1/source/ggml/src/." \
    -I"$r53/main/patched-src/ggml/src/ggml-cpu" \
    -I"$vendor/include" \
    -O3 -DNDEBUG -std=gnu++17 -fPIC -Wmissing-declarations -Wmissing-noreturn \
    -Wall -Wextra -Wpedantic -Wcast-qual -Wno-unused-function -Wno-array-bounds -Wextra-semi \
    -march=rv64gcv_zfh_zvfh_zicbop_zihintpause_zba -mabi=lp64d)

"$cxx" "${common_flags[@]}" -o "$r53/main/obj/ops.cpp.o" -c "$r53/main/patched-src/ggml/src/ggml-cpu/ops.cpp"
"$cxx" "${common_flags[@]}" -o "$r53/main/obj/ime.cpp.o" -c "$r53/main/patched-src/ggml/src/ggml-cpu/spacemit/ime.cpp"
"$cxx" "${common_flags[@]}" -o "$r53/main/obj/rvv_kernels.cpp.o" -c "$r53/main/patched-src/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"
"$cxx" "${common_flags[@]}" -o "$r53/main/obj/spacemit_spert_adapter.cpp.o" -c "$r53/main/patched-src/ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp"

"$cxx" -fPIC -O3 -DNDEBUG -Wl,-rpath-link,"$vendor/lib" -shared -Wl,-soname,libggml-cpu.so.0 \
    -o "$r53/main/build/bin/libggml-cpu.so.0.16.0" \
    "$r53/main/obj/ggml-cpu.c.o" \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/repack.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/hbm.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/quants.c.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/traits.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/amx/amx.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/amx/mmq.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/binary-ops.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/unary-ops.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/vec.cpp.o \
    "$r53/main/obj/ops.cpp.o" \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/llamafile/sgemm.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/arch/riscv/quants.c.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/arch/riscv/repack.cpp.o \
    "$r53/main/obj/spacemit_spert_adapter.cpp.o" \
    "$r53/main/obj/ime.cpp.o" \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/spacemit/spine_mem_pool.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/spacemit/repack.cpp.o \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/spacemit/ime_env.cpp.o \
    "$r53/main/obj/rvv_kernels.cpp.o" \
    ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/spacemit/ime1_kernels.cpp.o \
    -L"$vendor/lib" -Wl,-rpath,"$vendor/lib:\$ORIGIN:" \
    bin/libggml-base.so.0.16.0 "$vendor/lib/libspert.so" -ldl

ls -la "$r53/main/build/bin/libggml-cpu.so"*
