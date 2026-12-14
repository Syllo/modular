#!/usr/bin/env bash
# Runs the aarch64 venv's Python under qemu-aarch64 with SME at a 512-bit
# streaming vector length, the length the Ripple kernel assumes.
#
# Usage: run_qemu.sh script.py [args...]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
env_dir="${ENV_DIR:-$here/build/aarch64-env}"
export QEMU_LD_PREFIX="${QEMU_LD_PREFIX:-/usr/aarch64-linux-gnu}"
# sme-default-vector-length is in bytes. QEMU's default is shorter, so the
# kernel's vector-length check would fail without it.
export QEMU_CPU="${QEMU_CPU:-max,sme-default-vector-length=64}"
# `mojo build` (run when max.nn imports its Mojo extension modules) links with
# `cc` from PATH. The host's cc is x86_64, so shadow it with the aarch64 cross
# compiler, which runs natively.
shim="$here/build/aarch64-cc"
mkdir -p "$shim"
for name in cc gcc; do
  ln -sf "$(command -v aarch64-linux-gnu-gcc)" "$shim/$name"
done
export PATH="$shim:$PATH"
exec "$env_dir/venv/bin/python" "$@"
