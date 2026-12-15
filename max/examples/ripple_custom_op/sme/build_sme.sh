#!/usr/bin/env bash
# Cross-compiles the Ripple SME f32 and int8 matmuls from ripple-test-suite,
# plus the wrappers in c/, into build/libripple_sme.so for aarch64 Linux.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
RIPPLE_BIN="${RIPPLE_BIN:?set RIPPLE_BIN to the bin directory of a Ripple clang}"
# ripple_sme_veclib.h isn't installed with the toolchain yet.
RIPPLE_SME_INC="${RIPPLE_SME_INC:-$RIPPLE_BIN/../../compiler-rt/lib/ripple/aarch64/header}"
RTS="${RTS:-$here/build/ripple-test-suite}"
RTS_REV="${RTS_REV:-main}"

if [[ ! -d $RTS ]]; then
  git clone -q https://github.com/qualcomm/ripple-test-suite.git "$RTS"
  git -C "$RTS" checkout -q "$RTS_REV"
fi
kdir="$RTS/mini_apps/perf/aarch64"

mkdir -p "$here/build"
# The activation packing runs on the core's non-streaming vector unit (128-bit
# SVE on the CPUs we tested), not on SME.
"$RIPPLE_BIN/clang" --target=aarch64-linux-gnu \
  -fenable-ripple -march=armv9.2-a+sve2 -msve-vector-bits=128 -O3 -fPIC \
  -c "$here/c/ripple_pack_lhs.c" -o "$here/build/ripple_pack_lhs.o"
# Same flags as mini_apps/perf/aarch64/CMakeLists.txt, plus PIC.
# --target=aarch64-linux-gnu finds the Ubuntu cross toolchain in
# /usr/lib/gcc-cross (g++-aarch64-linux-gnu); GCC 14+ libgcc_s has the SME
# ABI routines (__arm_tpidr2_save) that __arm_new("za") calls.
"$RIPPLE_BIN/clang++" --target=aarch64-linux-gnu \
  -fenable-ripple -march=armv9.2-a+sve2+sme -msve-streaming-vector-bits=512 \
  -O3 -fPIC -shared -I"$RIPPLE_SME_INC" -I"$kdir" \
  "$kdir/ripple_matmul_f32_f32p_f32p_sme_mopa.cpp" \
  "$kdir/ripple_matmul_i8_i8p_i8p_sme_mopa.cpp" \
  "$here/c/sme_f32_wrapper.cpp" "$here/c/sme_i8_wrapper.cpp" \
  "$here/build/ripple_pack_lhs.o" \
  -o "$here/build/libripple_sme.so"
file "$here/build/libripple_sme.so"

# Optional: LD_PRELOAD shim that makes MAX compile for a known CPU on boards
# whose CPU part LLVM doesn't recognize (see c/cpuinfo_shim.c).
"$RIPPLE_BIN/clang" --target=aarch64-linux-gnu -O2 -fPIC -shared \
  "$here/c/cpuinfo_shim.c" -ldl -o "$here/build/cpuinfo_shim.so"
