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
| `c/cpuinfo_shim.c`          | `LD_PRELOAD` shim so MAX compiles for a CPU it knows (see `FINDINGS.md`)             |
| `c/sme_units_bench.cpp`     | Kernel-only benchmark, one pinned thread per core, counts SME units                  |
| `c/sme_layers_bench.cpp`    | Kernel-only benchmark on the MLP's layer shapes, one thread per cluster              |
| `FINDINGS.md`               | Findings, measurements, and how to reproduce them                                    |
| `setup_qemu_env.sh`         | Creates an aarch64 venv with the MAX nightly                                         |
| `run_qemu.sh`               | Runs the venv's Python under QEMU with SME VL = 512 bits                             |

The Ripple matmul kernels themselves (`ripple_matmul_f32_f32p_f32p_sme_mopa`,
`ripple_matmul_i8_i8p_i8p_sme_mopa`) come unchanged from
[ripple-test-suite](https://github.com/qualcomm/ripple-test-suite/tree/main/mini_apps/perf/aarch64);
`build_sme.sh` clones it.

See `FINDINGS.md` for results on SME hardware.

## Requirements

- A Ripple clang (`RIPPLE_BIN`), and its source tree for `ripple_sme_veclib.h`
  (`RIPPLE_SME_INC`).
- Ubuntu's aarch64 cross toolchain (`g++-aarch64-linux-gnu`, GCC 14+ runtime
  libraries in `/usr/aarch64-linux-gnu`), for the C++ headers and for
  `__arm_tpidr2_save` in `libgcc_s`.
- `qemu-aarch64` 8.2+ registered with binfmt_misc, and `uv`.

## Run it

```sh
F=$PWD/max/examples/ripple_custom_op/sme
$F/setup_qemu_env.sh                 # once
$F/build_sme.sh                      # clones ripple-test-suite into build/
$F/run_qemu.sh $F/mlp_graph.py $F/build/libripple_sme.so
```

It prints the first rows of the result and `PASS`. Under QEMU the run takes a
few minutes, mostly compiling the graph and the Mojo package.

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
  For constant weights, packing once would be the obvious next step.
