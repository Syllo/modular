# Reproduce the Ripple MAX/Mojo examples

These steps cover the x86 examples in the parent directory and findings
1–13 in `FINDINGS.md`. Run build commands on the x86_64 Linux host and
performance commands on the SME board. QEMU is for correctness and preparing
Python extensions; its timings are not hardware measurements.

## Build Ripple clang

The compiler is built from
[qualcomm/ripple](https://github.com/qualcomm/ripple). Run the following on an
x86_64 or aarch64 Linux build host, starting in the Modular repository root.
These commands create a new sibling checkout; skip this section if you
already have the matching source and compiler.

```sh
sudo apt-get install build-essential cmake ninja-build python3 git
RIPPLE_SRC=$PWD/../ripple
git clone --filter=blob:none https://github.com/qualcomm/ripple.git "$RIPPLE_SRC"
git -C "$RIPPLE_SRC" checkout e368bcfecddebf116ded068614af8ea2a8d98d27
cmake -S "$RIPPLE_SRC/llvm" -B "$RIPPLE_SRC/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_PROJECTS=clang \
  -DLLVM_TARGETS_TO_BUILD="AArch64;X86;Hexagon" \
  -DLLVM_INCLUDE_TESTS=OFF
cmake --build "$RIPPLE_SRC/build" --target clang llvm-config \
  --parallel "${JOBS:-8}"
export RIPPLE_BIN=$(realpath "$RIPPLE_SRC/build/bin")
export RIPPLE_SME_INC=$(realpath "$RIPPLE_SRC/compiler-rt/lib/ripple/aarch64/header")
git -C "$RIPPLE_SRC" rev-parse HEAD
"$RIPPLE_BIN/clang" --version
"$RIPPLE_BIN/clang" --print-targets
"$RIPPLE_BIN/llvm-config" --targets-built
test -x "$RIPPLE_BIN/clang++"
test -f "$RIPPLE_SME_INC/ripple_sme_veclib.h"
```

`LLVM_ENABLE_PROJECTS=clang` builds Clang and its LLVM dependencies, including
the Ripple passes. The backend names are case-sensitive: `AArch64`, `X86`
and `Hexagon`; `X86` includes x86_64. This builds a native compiler that can
generate code for those targets. The later kernel commands select their
target explicitly with `--target`; no cross compilation of Clang itself is
needed. `clang++` is created as a symlink when the `clang` target is built,
and `llvm-config` is included here to check the enabled backends.

For these CPU examples, Clang with `AArch64` and `X86` is sufficient;
`Hexagon` also enables DSP code generation. The examples use the system
linker, C/C++ libraries and ARM cross toolchain, so they do not require
building LLD, ELD, Polly, MLIR or LLVM runtimes. Linking and running a Hexagon
program would additionally require the appropriate DSP linker, SDK and
target runtimes. The SME helper header is inline source code and remains in
`compiler-rt/lib/ripple/aarch64/header`; it is not necessary to build
compiler-rt for these examples. Keep the source tree and `RIPPLE_SME_INC`
available when building the SME library.

The pinned revision needs CMake 3.20+, Python 3.8+, Ninja and a host C/C++
toolchain supporting C++17. The configuration above was checked with CMake
3.28.3, Ninja 1.11.1 and GCC 13. Release makes the compiler faster to run; the
recorded benchmark compiler was built with `CMAKE_BUILD_TYPE=Debug` and
assertions enabled. Set the build type to `Debug` if reproducing that compiler
configuration, and reduce `JOBS` if necessary for the build host. Use a separate
build directory when preserving an existing compiler.

## 1. Record the checkout and toolchain on the build host

Start in the repository root. Use absolute paths so commands remain valid
after changing directories.

```sh
ROOT=$PWD
F=$ROOT/max/examples/ripple_custom_op/sme
WORK=/tmp/ripple-max-repro-20261217
TARGET=user@your-sme-host
REMOTE=/tmp/ripple-sme-repro
export RIPPLE_BIN=/path/to/ripple/build/bin     # see "Build Ripple clang"
export RTS=/path/to/ripple-test-suite           # or clone it as shown below
export RIPPLE_SME_INC=$(realpath "$RIPPLE_BIN/../../compiler-rt/lib/ripple/aarch64/header")
mkdir -p "$WORK/logs"
git rev-parse HEAD
git status --short
git -C "$RTS" rev-parse HEAD
"$RIPPLE_BIN/clang" --version
qemu-aarch64 --version
aarch64-linux-gnu-g++ --version
readelf -Ws /usr/aarch64-linux-gnu/lib/libgcc_s.so.1 | rg '__arm_tpidr2_save'
```

The original measurements used repository commit `f8f1861c9f5`, Ripple
clang `e368bcfecddebf116ded068614af8ea2a8d98d27`, and test-suite commit
`632741bdd829628ffa61bc0a8c406c2b1b37410d`. The December 17 audit used
test-suite commit `bf69378a1ec36233aafc8af58c4476b929549b8e`, whose two
matmul `.cpp` files are identical to the original sources.

For a fresh copy of the original suite, use:

```sh
git clone https://github.com/qualcomm/ripple-test-suite.git "$WORK/ripple-test-suite"
git -C "$WORK/ripple-test-suite" checkout 632741bdd829628ffa61bc0a8c406c2b1b37410d
export RTS=$WORK/ripple-test-suite
```

`build_sme.sh` defaults to cloning `main`. Set `RTS_REV` before a fresh
clone, or use the checked-out `RTS` above. `RTS_REV` has no effect on an
existing checkout. Keep the revision and local changes with the logs.
GCC's headers and runtime are separate requirements: GCC 13 headers work
with a GCC 14+ `libgcc_s` that exports the SME ABI routine above.

The Ubuntu build host has `g++-aarch64-linux-gnu` 4:13.2.0-7ubuntu1,
`gcc-13-aarch64-linux-gnu` 13.3.0-6ubuntu2~24.04.1cross1,
`libgcc-s1-arm64-cross` 14.2.0-4ubuntu2~24.04.1cross1, and
`qemu-user` / `qemu-user-binfmt` 1:8.2.2+ds-0ubuntu1.18. On another
Ubuntu host, install the cross toolchain and QEMU packages, then verify
the SME runtime symbol and binfmt registration:

```sh
sudo apt-get install g++-aarch64-linux-gnu libgcc-s1-arm64-cross \
  qemu-user qemu-user-binfmt
```

The commands also require `uv`, `curl`, `git`, `tar`, `ssh`, `scp`, and
`rg` on the build host. The board needs neither `uv` nor a compiler when
using the prepared environment below.

## 2. Verify the x86 examples

Follow the parent `README.md` for the standalone Mojo program, both source
custom-op packages, the wheel's shared-library op, and the Bazel regression
test. This branch contains the host-bitcode fix; the pinned wheel does not.

For wheel commands, first clear the development shell's configuration:

```sh
unset MODULAR_PATH MODULAR_DERIVED_PATH
```

Use a separate `MODULAR_CACHE_DIR` for each runtime and CPU target. Use a
new directory after rebuilding a `.bc`, `.mojoc` or shared library at the
same path. Keep `.mojoc` stems valid Mojo identifiers (`ripple_ops`, for
example); a hyphen causes a generated-import error.

## 3. Build the SME library and both standalone benchmarks

```sh
"$F/build_sme.sh" > "$WORK/logs/build-sme.log" 2>&1

KDIR=$RTS/mini_apps/perf/aarch64
flags=(--target=aarch64-linux-gnu -fenable-ripple
       -march=armv9.2-a+sve2+sme -msve-streaming-vector-bits=512
       -O3 -pthread -I"$RIPPLE_SME_INC" -I"$KDIR")
"$RIPPLE_BIN/clang++" "${flags[@]}" \
  "$KDIR/ripple_matmul_f32_f32p_f32p_sme_mopa.cpp" \
  "$F/c/sme_units_bench.cpp" -o "$F/build/sme_units_bench"
"$RIPPLE_BIN/clang++" "${flags[@]}" \
  "$KDIR/ripple_matmul_f32_f32p_f32p_sme_mopa.cpp" \
  "$KDIR/ripple_matmul_i8_i8p_i8p_sme_mopa.cpp" \
  "$F/c/sme_layers_bench.cpp" -o "$F/build/sme_layers_bench"
file "$F/build/libripple_sme.so" "$F/build/cpuinfo_shim.so" \
  "$F/build/sme_units_bench" "$F/build/sme_layers_bench"
"$RIPPLE_BIN/clang" --target=aarch64-linux-gnu -O3 "$F/c/pack_bench.c" \
  -L"$F/build" -lripple_sme -Wl,-rpath,'$ORIGIN' -o "$F/build/pack_bench"
```

The layer benchmark references both matmul functions even when run in fp32
mode, so both sources must be linked. The library build also builds the
activation packer and `cpuinfo_shim.so`; no separate shim build is needed.

## 4. Create the host environment and model artifacts

```sh
uv venv --python 3.12 "$WORK/host-env"
uv pip install --python "$WORK/host-env/bin/python" \
  "numpy==2.5.5" "onnx==1.24.0rc2"
HPY=$WORK/host-env/bin/python
mkdir -p "$WORK/mnist"
for name in train-images-idx3-ubyte train-labels-idx1-ubyte \
    t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -fsSL -o "$WORK/mnist/$name.gz" \
    "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz"
done
OPENBLAS_NUM_THREADS=1 "$HPY" -u "$F/mnist_train.py" \
  "$WORK/mnist" "$F/build/mnist_mlp.npz" > "$WORK/logs/train.log" 2>&1
OPENBLAS_NUM_THREADS=1 "$HPY" -u "$F/mnist_int8.py" quantize \
  "$WORK/mnist" "$F/build/mnist_mlp.npz" "$F/build/mnist_mlp_i8.npz" \
  > "$WORK/logs/quantize.log" 2>&1
"$HPY" "$F/bench_onnxruntime.py" export \
  "$F/build/mnist_mlp_i8.npz" "$F/build/mnist_mlp_i8.onnx"
sha256sum "$F/build/mnist_mlp.npz" "$F/build/mnist_mlp_i8.npz"
```

Training uses five epochs and seed 0. NumPy/BLAS differences can change
the trained weights and accuracy slightly; the audit got 96.76% from a
fresh training run. Reusing the original weights reproduced 96.78% fp32
and 96.77% int8; quantizing the freshly trained model reached 96.74%.
For comparisons with the old tables, preserve those
artifacts before training and use the same weights for every backend.

The original fp32 `.npz` SHA-256 is
`13372cab06d23733601c8b416209f2ad1c6197692fd49e0abb149ec5bdebcafb`;
the original int8 `.npz` SHA-256 is
`37b7e7eff8e377853fb358f7cc30d1eb863f7d39cc35e87e889e2542b798b985`.
New `.npz` archives can have different hashes even with identical arrays.
Recalibrating the preserved model also produced roughly `1e-9` differences
in some scales and changed packed bytes while preserving accuracy. Compare
array values as well as archive hashes when checking regenerated artifacts.

## 5. Prepare an aarch64 Python environment

For a native board with `cc`, run this alternative on the board:

```sh
uv python install 3.12
uv venv --python 3.12 env
uv pip install --python env/bin/python --prerelease allow \
  --index-strategy unsafe-best-match \
  --extra-index-url https://whl.modular.com/nightly/simple/ \
  "max==27.1.0.dev2026121205" "numpy==2.5.5" \
  "onnx==1.24.0rc2" "onnxruntime==1.32.0"
unset MODULAR_PATH MODULAR_DERIVED_PATH
env/bin/python -c 'import max.nn; print("max.nn import PASS")'
```

Use this venv's Python in place of the copied environment's `PY` below.

The board used here has no `cc`. On the build host, prepare the whole
environment under QEMU at an absolute path that also works on the target:

```sh
unset MODULAR_PATH MODULAR_DERIVED_PATH
"$F/setup_qemu_env.sh" "$WORK/qemu-env"
export ENV_DIR=$WORK/qemu-env
export MODULAR_CACHE_DIR=$WORK/qemu-cache
"$F/run_qemu.sh" -c 'import max.nn; print("max.nn import PASS")' \
  > "$WORK/logs/qemu-nn.log" 2>&1
"$F/run_qemu.sh" "$F/mlp_graph.py" "$F/build/libripple_sme.so" \
  > "$WORK/logs/qemu-mlp.log" 2>&1
```

`qemu-aarch64` must be enabled in binfmt_misc, because Python starts the
aarch64 Mojo executable as a subprocess. Check
`cat /proc/sys/fs/binfmt_misc/qemu-aarch64`. The wrapper sets the loader
prefix, streaming vector length and cross-linker named `cc`.
`ENV_DIR` must match a custom setup path; passing a directory to setup does
not change the runner's default.

`max.nn` caches include the absolute installed package root, and the
extensions refer to the runtime at that path. Copy both `py/` and `venv/`
to the same absolute location, including `__mojocache__`. Copying only an
old cache from a different path still makes the board try to compile.

Prepare the ONNX dependencies separately on the host for the board:

```sh
uv pip install --target "$WORK/arm-extra" --python-version 3.12 \
  --python-platform aarch64-manylinux_2_40 \
  "numpy==2.5.5" "onnx==1.24.0rc2" "onnxruntime==1.32.0"
tar -czf "$WORK/python-env.tar.gz" -C "$WORK" qemu-env arm-extra
```

Use `aarch64-manylinux_2_40` with the tested uv 0.13.13; it has no
`aarch64-manylinux_2_41` option. These wheels run on the board's glibc 2.41.

## 6. Transfer and verify the board setup

```sh
tar -czf "$WORK/sme.tar.gz" --exclude='./build/ripple-test-suite' \
  --exclude='./build/aarch64-env' --exclude='./__pycache__' -C "$F" .
scp "$WORK/sme.tar.gz" "$WORK/python-env.tar.gz" "$TARGET:/tmp/"
ssh "$TARGET" "mkdir -p '$REMOTE' '$WORK'; \
  tar -xzf /tmp/sme.tar.gz -C '$REMOTE'; \
  tar -xzf /tmp/python-env.tar.gz -C '$WORK'"
```

On the board, use the following variables for every command below:

```sh
cd /tmp/ripple-sme-repro
WORK=/tmp/ripple-max-repro-20261217
PY=$WORK/qemu-env/venv/bin/python
export PYTHONPATH=$WORK/arm-extra
unset MODULAR_PATH MODULAR_DERIVED_PATH LD_PRELOAD FAKE_CPUINFO
export MODULAR_CACHE_DIR=$PWD/cache-generic
mkdir -p logs
uname -a
cat /etc/os-release
cat /proc/sys/abi/sme_default_vector_length
cat /sys/devices/system/cpu/cpu{0,6,12}/topology/cluster_id
ldd build/libripple_sme.so
"$PY" -c 'import sys, numpy, onnx, onnxruntime, max.nn; print(sys.version); print(numpy.__version__, onnx.__version__, onnxruntime.__version__)'
sha256sum build/mnist_mlp.npz build/mnist_mlp_i8.npz
```

The vector length must be `64` bytes, and the three cluster IDs on this
board are `0`, `1`, `2`. The pinned kernels assume this measured topology;
recheck it on another board. The environment import must succeed before
running graphs that import `max.nn`.
The board also needs the C++ runtime, `libstdc++.so.6`, and a GCC 14+
`libgcc_s.so.1` with SME ABI support. `ldd` should resolve every dependency;
on Debian these runtimes are supplied by `libstdc++6` and `libgcc-s1`.

## 7. Check correctness before timing

```sh
"$PY" -u mlp_graph.py build/libripple_sme.so > logs/mlp.log 2>&1
"$PY" -u mnist_graph.py build/libripple_sme.so build/mnist_mlp.npz \
  > logs/mnist-f32.log 2>&1
"$PY" -u mnist_int8.py run build/libripple_sme.so build/mnist_mlp_i8.npz \
  > logs/mnist-i8-generic.log 2>&1
```

All print `PASS`. `mnist_int8.py run ... sme` or `... max` runs one of the
two int8 graphs alone and prints its time. The mixed graph tests partial
tiles (40 rows). MNIST
checks fp32 logits with `rtol=atol=1e-3`; 100% prediction agreement is not
an assertion of bitwise identical logits. The int8 runner allows one
quantization step of error and reports accuracy for both SME and MAX.

## 8. Run findings 4–10 on the board

Run performance commands sequentially, with no competing benchmark process.
Each script warms up before reporting median execution time; graph
compilation, model export and training are separate costs.

```sh
build/sme_units_bench 0 6 6,7 6,7,8 6-11 0-5 6,12 0,6,12 \
  0,1,6,7,12,13 0-17 > logs/units.log 2>&1
taskset -c 6 build/pack_bench > logs/pack-only.log 2>&1
build/sme_layers_bench 10000 0.18 0.3333 0 > logs/floor-f32-10000.log
build/sme_layers_bench 1024 0.18 0.3333 0 > logs/floor-f32-1024.log
build/sme_layers_bench --i8 10000 0.18 0.3333 0 > logs/floor-i8-10000.log
build/sme_layers_bench --i8 1024 0.18 0.3333 0 > logs/floor-i8-1024.log
BENCH_WORKERS=1,2,3,4,6,9,12,18 "$PY" -u bench_mnist.py \
  build/libripple_sme.so build/mnist_mlp.npz 1 16 128 1024 10000 \
  > logs/mnist-workers.log 2>&1
BENCH_WORKERS=3,12 BENCH_PIN_SHARES=0.3333,0.18 \
  BENCH_TWO_PHASE=scalar:18,ripple:18,ripple:6 "$PY" -u bench_mnist.py \
  build/libripple_sme.so build/mnist_mlp.npz 1 16 128 1024 10000 \
  > logs/mnist-packing.log 2>&1
"$PY" -u bench_layers_max.py build/mnist_mlp.npz 10000 1024 \
  > logs/max-layers.log 2>&1
BENCH_WORKERS=12 BENCH_I8=build/mnist_mlp_i8.npz "$PY" -u bench_mnist.py \
  build/libripple_sme.so build/mnist_mlp.npz 1 16 128 1024 2048 4096 10000 \
  > logs/mnist-i8-bench-generic.log 2>&1
```

The pack-call counter should increase during fresh compilation of constant
graphs and stay zero while timing `sme_const`. With cached compiled graphs,
the compile-time count may already be zero. These counters, correctness
checks, and the unit benchmark support the performance interpretation.
The packing-only benchmark, `c/pack_bench.c`, checks that both packers agree,
including partial tiles, and reports the minimum of 20 runs, rather than
the median used by the graph benchmarks.

## 9. Run the I8MM and ONNX baselines (finding 11)

```sh
sed 's/^CPU part\t: 0x002/CPU part\t: 0x001/' /proc/cpuinfo > build/cpuinfo_oryon1
grep 'CPU part' build/cpuinfo_oryon1 | sort -u
shim=(env LD_PRELOAD="$PWD/build/cpuinfo_shim.so"
      FAKE_CPUINFO="$PWD/build/cpuinfo_oryon1"
      MODULAR_CACHE_DIR="$PWD/cache-oryon1")
"$PY" target_info.py > logs/target-generic.log 2>&1
"${shim[@]}" "$PY" target_info.py > logs/target-oryon1.log 2>&1
"${shim[@]}" "$PY" -u mnist_int8.py run \
  build/libripple_sme.so build/mnist_mlp_i8.npz > logs/mnist-i8-oryon1.log 2>&1
"${shim[@]}" BENCH_WORKERS=12 BENCH_I8=build/mnist_mlp_i8.npz \
  "$PY" -u bench_mnist.py build/libripple_sme.so build/mnist_mlp.npz \
  1 16 128 1024 2048 4096 10000 > logs/mnist-i8-bench-oryon1.log 2>&1
"$PY" -u bench_onnxruntime.py run build/mnist_mlp_i8.npz \
  build/mnist_mlp_i8.onnx 1 16 128 1024 2048 4096 10000 \
  > logs/mnist-ort.log 2>&1
```

The shim is an experiment for part `0x002` on this wheel; it changes what
the process sees in `/proc/cpuinfo`. Keep its cache separate, and run ONNX
Runtime without the shim. `max_target_info` in `kernels/max_i8mm_ops.mojo`
reports the actual MAX compile target and I8MM/dot-product support through
`target_info.py`: this board reports `generic` and `[0 0]` normally,
`oryon-1` and `[1 1]` with the shim.
The ONNX runner writes `.optimized.onnx`; inspect it to confirm three
`QGemm` nodes. Its current runner reports accuracy but does not fail on
wrong logits; check those lines and the optimized operators explicitly.

## 10. Core offsets and larger sizes (findings 12–13)

```sh
for offset in 0 1 2 3; do
  "${shim[@]}" RIPPLE_SME_CORE_OFFSET=$offset BENCH_WORKERS=12 \
    BENCH_PIN_SHARES=0.18 BENCH_I8=build/mnist_mlp_i8.npz \
    "$PY" -u bench_mnist.py build/libripple_sme.so build/mnist_mlp.npz \
    1024 10000 > "logs/mnist-core-$offset.log" 2>&1
done
shapes=()
for m in 1024 4096 16384; do
  for kn in 256 1024 2048 4096; do
    shapes+=("${m}x${kn}x${kn}")
  done
done
"${shim[@]}" "$PY" -u bench_sizes.py max build/libripple_sme.so \
  logs/sizes-max.jsonl "${shapes[@]}" > logs/sizes-max.log 2>&1
"$PY" -u bench_sizes.py ort logs/sizes-ort.jsonl "${shapes[@]}" \
  > logs/sizes-ort.log 2>&1
"${shim[@]}" BENCH_WORKERS=12 BENCH_PIN_SHARES=0.18 \
  BENCH_I8=build/mnist_mlp_i8.npz "$PY" -u bench_mnist.py \
  build/libripple_sme.so build/mnist_mlp.npz 10000 20000 50000 100000 \
  > logs/mnist-large.log 2>&1
"$PY" -u bench_onnxruntime.py run build/mnist_mlp_i8.npz \
  build/mnist_mlp_i8.onnx 10000 20000 50000 100000 \
  > logs/mnist-large-ort.log 2>&1
```

The shapes above enumerate the original table; literal `...` is not valid
input. JSONL outputs append, so choose fresh filenames for each run.
`bench_sizes.py` checks int8 results on the first 256 rows; it currently
does not check fp32 results. Keep full correctness runs from step 7 too.

## 11. Check and collect evidence

The native NumPy reference emitted floating-point warnings despite matching
the graph. The audit checked both full outputs for finiteness explicitly:

```sh
RIPPLE_SME_SO="$PWD/build/libripple_sme.so" "$PY" - <<'PY'
from pathlib import Path
import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType
from mnist_graph import MnistMlp, reference_logits

data = np.load("build/mnist_mlp.npz")
model = MnistMlp()
model.load_state_dict({k: data[k] for k in data.files if k.startswith("fc")})
graph = Graph("finite_mnist", model,
              input_types=[TensorType(DType.float32, ["batch", 784], DeviceRef.CPU())],
              custom_extensions=[Path("kernels").resolve()])
compiled = InferenceSession(devices=[CPU()]).load(graph, weights_registry=model.state_dict())
out = compiled.execute(Buffer.from_numpy(data["x_test"]))[0].to_numpy()
expected = reference_logits(data, data["x_test"])
assert np.isfinite(out).all() and np.isfinite(expected).all()
np.testing.assert_allclose(out, expected, rtol=1e-3, atol=1e-3, equal_nan=False)
print("Full MNIST finite/reference check: PASS")
PY
```

Before interpreting a successful ONNX runner exit as a correctness check,
explicitly check its optimized operators and full test-set logits:

```sh
"$PY" - <<'PY'
import numpy as np
import onnx
import onnxruntime as ort
from mnist_int8 import reference

model = onnx.load("build/mnist_mlp_i8.onnx.optimized.onnx")
assert sum(node.op_type == "QGemm" for node in model.graph.node) == 3
d = dict(np.load("build/mnist_mlp_i8.npz"))
session = ort.InferenceSession("build/mnist_mlp_i8.onnx", providers=["CPUExecutionProvider"])
out = session.run(None, {"x": d["x_test"]})[0]
scale, zp = float(d["fc2.out_scale"]), float(d["fc2.out_zp"])
expected = (reference(d, d["x_test"]).astype(np.float32) - zp) * scale
assert np.isfinite(out).all() and np.isfinite(expected).all()
assert (np.abs(out - expected) / scale).max() <= 1.5
print("ONNX full-test-set check: PASS")
PY
```

The audit also checked the largest fp32 layer separately, because the
size-timing script only checks int8. This compares the first 256 rows and
checks finiteness of every output element:

```sh
"${shim[@]}" RIPPLE_SME_SO="$PWD/build/libripple_sme.so" "$PY" - <<'PY'
import numpy as np
from max.driver import CPU, Buffer
from max.engine import InferenceSession
from bench_sizes import max_graphs, problem

m, k, n = 16384, 4096, 4096
p = problem(m, k, n)
expected = p["x"][:256] @ p["w"] + p["b"]
assert np.isfinite(expected).all()
session = InferenceSession(devices=[CPU()])
x = Buffer.from_numpy(p["x"])
for name, graph in max_graphs(p, m, k, n).items():
    if "f32" not in name:
        continue
    out = session.load(graph).execute(x)[0].to_numpy()
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:256], expected, rtol=1e-3, atol=1e-3, equal_nan=False)
    print(name, "largest-layer check: PASS")
PY
```

From the build host:

```sh
scp -r "$TARGET:$REMOTE/logs" "$WORK/board-logs"
uv pip freeze --python "$WORK/host-env/bin/python" > "$WORK/logs/host-requirements.txt"
ENV_DIR="$WORK/qemu-env" "$F/run_qemu.sh" -c \
  'import importlib.metadata as m; print("\n".join(sorted("{}=={}".format(d.metadata["Name"], d.version) for d in m.distributions())))' \
  > "$WORK/logs/aarch64-requirements.txt"
```

Retain the git revisions, compiler version, CPU topology, SME vector
length, model hashes, environment requirements, process exit statuses,
correctness output and individual timing runs. Compare ratios and trends
with `FINDINGS.md`; it already records substantial timing variability.
Its larger-batch ONNX table selected the best of several runs, so report
your individual runs rather than silently repeating until they match.
