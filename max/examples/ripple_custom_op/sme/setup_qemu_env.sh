#!/usr/bin/env bash
# Creates an aarch64 Python venv with the MAX nightly, to run under
# qemu-aarch64 user mode (through binfmt_misc) on an x86_64 host.
#
# Usage: setup_qemu_env.sh [ENV_DIR]   (default: build/aarch64-env)
# Then run commands through run_qemu.sh.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
env_dir="${1:-$here/build/aarch64-env}"
MAX_VERSION="${MAX_VERSION:-27.1.0.dev2026121205}"
export QEMU_LD_PREFIX="${QEMU_LD_PREFIX:-/usr/aarch64-linux-gnu}"

mkdir -p "$env_dir"
uv python install cpython-3.12-linux-aarch64-gnu --install-dir "$env_dir/py"
pythons=("$env_dir"/py/cpython-3.12.*-linux-aarch64-gnu)
py="${pythons[0]}/bin/python3.12"
uv venv -q --python "$py" "$env_dir/venv"
uv pip install --python "$env_dir/venv/bin/python" --prerelease allow \
  --index-strategy unsafe-best-match \
  --extra-index-url https://whl.modular.com/nightly/simple/ \
  "max==$MAX_VERSION" "numpy<2.6"
echo "venv: $env_dir/venv"
