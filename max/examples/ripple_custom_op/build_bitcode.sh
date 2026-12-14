#!/usr/bin/env bash
# Compiles the Ripple C kernels for the host (x86_64): LLVM bitcode to embed
# in a Mojo package, and a shared library to load into the process.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
RIPPLE_BIN="${RIPPLE_BIN:?set RIPPLE_BIN to the bin directory of a Ripple clang}"
flags=(--target=x86_64-unknown-linux-gnu -march=native -fenable-ripple -O2)
mkdir -p "$here/build"
"$RIPPLE_BIN/clang" "${flags[@]}" -c -emit-llvm \
  "$here/c/ripple_kernels.c" -o "$here/build/ripple_kernels.bc"
"$RIPPLE_BIN/clang" "${flags[@]}" -fPIC -shared \
  "$here/c/ripple_kernels.c" -o "$here/build/libripple_kernels.so"
ls "$here/build"
