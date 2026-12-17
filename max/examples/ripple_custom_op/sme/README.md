# Ripple ARM SME matmul in a MAX graph (aarch64, run under QEMU)

A small MAX graph whose first layer is a custom op that runs the Ripple SME
FMOPA matmul, `ripple_matmul_f32_f32p_f32p_sme_mopa`, from
[ripple-test-suite](https://github.com/qualcomm/ripple-test-suite/tree/main/mini_apps/perf/aarch64):

```text
h = ripple_sme_linear(x, w1, b1)   # custom op: SME matmul + bias, fused ReLU
y = h @ w2 + b2                    # MAX's own CPU ops
```

On an x86_64 host, the aarch64 Python and MAX nightly run under `qemu-aarch64`
user mode, with SME at a 512-bit streaming vector length, the length the
kernel assumes.

Files marked **Ripple** contain Ripple code; the others are plain C, Mojo or
Python around the Ripple kernels (layout transforms, pinning, graphs).

| Path                        | Content                                                                              |
|-----------------------------|--------------------------------------------------------------------------------------|
| `c/sme_f32_wrapper.cpp`     | Packs row-major operands into the f32 kernel's layout and calls it                   |
| `c/sme_i8_wrapper.cpp`      | Quantizes and packs activations for the int8 kernel and calls it                     |
| `c/ripple_pack_lhs.c`       | **Ripple**: activation packer for the f32 kernel                                     |
| `build_sme.sh`              | Cross-compiles the **Ripple** kernels and the wrappers into `build/libripple_sme.so` |
| `kernels/sme_ops.mojo`      | The MAX custom ops; load the library with `OwnedDLHandle`                            |
| `kernels/max_i8mm_ops.mojo` | int8 baseline op calling MAX's own matmul (I8MM), and a target debug op              |
| `mlp_graph.py`              | Builds and runs the graph, checks it against numpy                                   |
| `mnist_train.py`            | Trains an MNIST MLP with numpy on the host                                           |
| `mnist_graph.py`            | Runs that MLP with every layer on SME, reports test accuracy                         |
| `mnist_int8.py`             | Quantizes the MLP to int8 (host), runs it on the int8 kernel (SME)                   |
| `bench_mnist.py`            | Times the MLP with SME custom ops against MAX's own matmul                           |
| `bench_layers_max.py`       | Times MAX's own matmul on each layer's shapes                                        |
| `bench_onnxruntime.py`      | int8 baseline: the quantized MLP in ONNX Runtime                                     |
| `bench_sizes.py`            | Times one layer at large sizes: SME, MAX and ONNX Runtime, fp32 and int8             |
| `c/cpuinfo_shim.c`          | `LD_PRELOAD` shim so MAX compiles for a CPU it knows (see `FINDINGS.md`)             |
| `c/sme_units_bench.cpp`     | Kernel-only benchmark, one pinned thread per core, counts SME units                  |
| `c/sme_layers_bench.cpp`    | Kernel-only benchmark on the MLP's layer shapes, one thread per cluster              |
| `c/pack_bench.c`            | Activation packing benchmark, checks scalar/Ripple agreement                         |
| `target_info.py`            | Prints MAX's actual compile target and I8MM/dot-product support                      |
| `FINDINGS.md`               | Findings, measurements, and how to reproduce them                                    |
| `slides/`                   | HTML slides summarizing the findings                                                 |
| `setup_qemu_env.sh`         | Creates an aarch64 venv with the MAX nightly                                         |
| `run_qemu.sh`               | Runs the venv's Python under QEMU with SME VL = 512 bits                             |

The Ripple matmul kernels themselves (`ripple_matmul_f32_f32p_f32p_sme_mopa`,
`ripple_matmul_i8_i8p_i8p_sme_mopa`) come unchanged from
[ripple-test-suite](https://github.com/qualcomm/ripple-test-suite/tree/main/mini_apps/perf/aarch64);
`build_sme.sh` clones it.

See `FINDINGS.md` for results on SME hardware.
See [REPRODUCE.md](REPRODUCE.md) for the complete sequence, including builds
for both kernel-only benchmarks, dependency versions, transfers to a board
without a compiler, all benchmark shapes, and collecting logs.
[AUDIT-2026-12-17.md](AUDIT-2026-12-17.md) records the December 17, 2026 audit.

## Requirements

On the build host (x86_64 or aarch64 Linux):

- A Ripple clang: see [Build Ripple clang](REPRODUCE.md#build-ripple-clang)
  for cloning, configuring and compiling it with the required backends.
  Set `RIPPLE_BIN` to its `bin` directory. `build_sme.sh`
  also needs `ripple_sme_veclib.h`, which isn't installed with the toolchain;
  by default it's found in the Ripple source tree next to `RIPPLE_BIN`, or set
  `RIPPLE_SME_INC` to its directory (`compiler-rt/lib/ripple/aarch64/header`).
- Ubuntu's aarch64 cross toolchain (`g++-aarch64-linux-gnu`, GCC 14+ runtime
  libraries in `/usr/aarch64-linux-gnu`), for the C++ headers and for
  `__arm_tpidr2_save` in `libgcc_s`.
- `uv`, and on x86_64, `qemu-aarch64` 8.2+ registered with binfmt_misc.

For running the graphs:

- **The exact MAX nightly we tested, `max==27.1.0.dev2026121205`.** The
  custom ops in `kernels/` use Mojo syntax from the nightlies (closure capture
  lists, `thin abi(.c)` function pointers, the `extensibility` API), so the
  stable `max` from PyPI, or another nightly, may fail to compile them.
  Install it from Modular's nightly index with prereleases allowed (what
  `setup_qemu_env.sh` does):

    ```sh
    uv pip install --prerelease allow --index-strategy unsafe-best-match \
      --extra-index-url https://whl.modular.com/nightly/simple/ \
      "max==27.1.0.dev2026121205" "numpy<2.6"
    ```

  The examples use this wheel, not a Bazel or Pixi build of this repository.
  In a development shell, unset `MODULAR_PATH` and `MODULAR_DERIVED_PATH`
  before running the wheel, including under QEMU, to avoid loading the
  source build's compiler runtime.
- **A C compiler named `cc` on `PATH`** for the scripts that import `max.nn`
  (`mnist_graph.py`, `bench_mnist.py`): on first import, MAX builds Mojo
  Python extensions with `mojo build`, which links with `cc`. `run_qemu.sh`
  maps `cc` to the aarch64 cross compiler. On a target without a compiler,
  see [On SME hardware](#on-sme-hardware).
- An SME streaming vector length of 512 bits: real hardware with
  `/proc/sys/abi/sme_default_vector_length` = 64, or QEMU with
  `QEMU_CPU=max,sme-default-vector-length=64` (`run_qemu.sh` sets it).

## Run it

```sh
F=$PWD/max/examples/ripple_custom_op/sme
export RIPPLE_BIN=<ripple-clang>/bin   # needed by build_sme.sh
export RTS_REV=632741bdd829628ffa61bc0a8c406c2b1b37410d
unset MODULAR_PATH MODULAR_DERIVED_PATH
$F/setup_qemu_env.sh                 # once
$F/build_sme.sh                      # clones ripple-test-suite into build/
$F/run_qemu.sh $F/mlp_graph.py $F/build/libripple_sme.so
```

It prints the first rows of the result and `PASS`. Under QEMU the run takes a
few minutes, mostly compiling the graph and the Mojo package.

To use an existing test-suite checkout, set `RTS` to its absolute path.
`RTS_REV` only selects a revision when the build script clones a new tree;
it does not check out or verify an existing tree. Record `git -C "$RTS"
rev-parse HEAD` and verify its kernel sources against the recorded revision
before comparing measurements.

## MNIST classifier

`mnist_graph.py` is a fuller example: an MNIST MLP (784 → 256 → 128 → 10)
built from `max.nn` modules, where every layer is a `RippleSmeLinear` that
calls the SME op instead of MAX's matmul. Train it natively on the host with
numpy (about 20 s, about 97% test accuracy), then run the 10,000 test images
under QEMU:

```sh
mkdir -p /tmp/mnist && for f in train-images-idx3-ubyte train-labels-idx1-ubyte \
    t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -fsSL -o /tmp/mnist/$f.gz https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz
done
uv run --no-project --with numpy python $F/mnist_train.py /tmp/mnist $F/build/mnist_mlp.npz
$F/run_qemu.sh $F/mnist_graph.py $F/build/libripple_sme.so $F/build/mnist_mlp.npz
```

It checks the logits against numpy, then prints the test accuracy. Pass a
third argument to classify fewer images.

## On SME hardware

On an aarch64 Linux machine with SME, run the scripts with a native venv
instead of `run_qemu.sh`:

```sh
uv python install 3.12
uv venv --python 3.12 env
uv pip install --python env/bin/python --prerelease allow \
  --index-strategy unsafe-best-match \
  --extra-index-url https://whl.modular.com/nightly/simple/ \
  "max==27.1.0.dev2026121205" "numpy<2.6"
env/bin/python $F/mlp_graph.py $F/build/libripple_sme.so
```

Build `build/libripple_sme.so` on the build host and copy it over, with
`build/mnist_mlp.npz` for the MNIST scripts. `kernels/` must stay next to the
scripts: MAX compiles it when a graph loads.

If the machine has no C compiler, the `max.nn` scripts fail on first import.
Build the extensions once in a venv at the **same absolute path** on another
aarch64 machine (or under QEMU through `run_qemu.sh`, which provides `cc`),
by running `python -c "import max.nn"`, then copy the venv's
`site-packages/max/**/__mojocache__` directories over. Mojo's cache key
includes the absolute path, so a venv at another path rebuilds them.

`FINDINGS.md` lists the benchmarks and the machine we ran them on.

## Notes

- The kernel hard-codes a 512-bit streaming vector length. `run_qemu.sh` sets
  `QEMU_CPU=max,sme-default-vector-length=64` (bytes). The wrapper checks
  `svcntsb()` and the op raises if it doesn't match, instead of computing
  wrong results.
- The op loads a shared library because the MAX nightly doesn't link a
  package's embedded bitcode into CPU kernels (see `../HANDOFF.md`). The
  bitcode path would also need the bitcode built for Mojo's exact host
  triple, `aarch64-unknown-linux-gnu`.
- The wrapper packs both operands on every call (bias is packed with the RHS).
  This describes `ripple_sme_linear`, used by the introductory graph and
  `mnist_graph.py`. The benchmark's `sme_const`, `sme_mt`, pinned and
  two-phase variants already pack constant weights once during graph
  compilation; see finding 3 in `FINDINGS.md`.
