# Ripple SME kernels as MAX custom ops: findings

A working document. It records what we learned running a Ripple-vectorized
ARM SME matmul as a MAX custom op, first under QEMU and then on Snapdragon
X2 Elite hardware, with the measurements and how to reproduce them. Every
number comes from our own runs; see [Reproduce](#reproduce).

## Summary

- A Ripple C++ kernel using SME runs as a MAX CPU custom op, inside a MAX
  graph, both under `qemu-aarch64` and on real SME hardware. Results match
  numpy exactly (MNIST MLP: 96.78% test accuracy, 100% agreement).
- MAX can't be told which layout a custom op wants. Embedding the weights as
  graph constants and packing them with a separate custom op works instead:
  the graph compiler's constant folder runs the pack op once at compile time.
- The test CPU has 18 cores in 3 clusters, and **one SME unit per cluster**,
  shared by the cluster's cores. One thread nearly saturates a unit.
- With weights packed once and work split over MAX's thread pool, the SME
  layers beat MAX's own CPU matmul by 4x to 10x at batch sizes 16 to 1024,
  and by 1.25x at 10,000. MAX stays faster at batch 1.
- Pinning one task per cluster, with less work for the slower cluster, beats
  the same number of unpinned tasks; moving activation packing into its own op
  doesn't beat 12 unpinned tasks.
- At batch 10,000, the kernel alone needs 4.4 ms on the MLP's layer shapes
  with pinned, balanced threads, against 4.5 ms for the best MAX graph. The
  MAX integration costs little there; the kernel runs at about half its
  small-problem throughput on these shapes.

## Test system

| Item                  | Value                                                                                                                                                                       |
|-----------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SoC                   | Snapdragon X2 Elite (upstream Linux name: Glymur), compute reference design board                                                                                           |
| CPU                   | 18 cores, implementer `0x51`, part `0x002`, variant `0x2` (`/proc/cpuinfo`)                                                                                                 |
| Clusters              | 3 of 6 cores, each sharing an L2: cores 0-5 up to 3.42 GHz, 6-11 and 12-17 up to 4.03 GHz                                                                                   |
| SME                   | `sme smei8i32 smef16f32 smeb16f32 smef32f32`; streaming vector length 512 bits (`/proc/sys/abi/sme_default_vector_length` = 64)                                             |
| OS                    | Debian GNU/Linux 13 (trixie), kernel 7.2.0-rc3, glibc 2.41                                                                                                                  |
| Python                | CPython 3.12.16 (uv's aarch64 build), numpy 2.5.5                                                                                                                           |
| MAX                   | `max` 27.1.0.dev2026121205 nightly wheel, `mojo-compiler` 1.4.0.dev2026121205                                                                                               |
| Kernel                | `ripple_matmul_f32_f32p_f32p_sme_mopa` from [ripple-test-suite](https://github.com/qualcomm/ripple-test-suite) `632741bdd829` (2026-12-07), `mini_apps/perf/aarch64/`       |
| Compiler              | Ripple clang 24.0.0 ([qualcomm/ripple](https://github.com/qualcomm/ripple) `e368bcfecdde`), `-fenable-ripple -march=armv9.2-a+sve2+sme -msve-streaming-vector-bits=512 -O3` |
| QEMU (emulation runs) | `qemu-aarch64` 8.2.2 user mode on an x86_64 host, `-cpu max,sme-default-vector-length=64`                                                                                   |

## Findings

### 1. Linking a custom op's C kernel

A CPU custom op can reach C code two ways:

- **Shared library**, loaded at run time with `OwnedDLHandle`. Works with the
  MAX nightly; all measurements here use it.
- **Embedded LLVM bitcode** (`mojo precompile --bitcode-libs`) called through
  `@extern`. The graph compiler doesn't pass a package's bitcode to the host
  object compiler, so this fails with `Symbols not found`. Reported as
  [modular/modular#8020](https://github.com/modular/modular/issues/8020); a
  fix is on the `gc-host-bitcode-libs` branch. The bitcode's target triple must
  match Mojo's host triple exactly, or it's dropped without a diagnostic.

### 2. Running under QEMU

An aarch64 Python with the aarch64 MAX wheel runs under `qemu-aarch64` user
mode on an x86_64 host, which is enough to check correctness:

- Set the SME streaming vector length to the kernel's 512 bits:
  `QEMU_CPU=max,sme-default-vector-length=64`. At QEMU's default length the
  kernel would compute wrong results; the wrapper checks `svcntsb()` and
  refuses to run.
- Importing `max.nn` builds Mojo Python extensions with `mojo build`, which
  links with `cc` from `PATH`. Under emulation that is the host's x86 `cc`;
  put `aarch64-linux-gnu-gcc` first on `PATH` as `cc` (`run_qemu.sh` does).
- Graph compilation is slow under emulation (about 100 s for the MNIST
  graph, against 3.6 s natively), and timings mean nothing.

### 3. Weight layout and constant folding

The Ripple kernel reads weights in a blocked layout (32-column blocks, bias
first). MAX's own CPU matmul has a weight layout too (`KNkni`), applied by a
graph rewrite that is specific to `mo.matmul`. A custom op can't request a
layout: `@extensibility.register` takes only a name and a device condition,
and the Python `TensorType` has no layout field.

What works instead:

1. A custom op, `ripple_sme_pack_rhs(w, bias) -> packed`, does the packing.
2. The weights are graph constants (`ops.constant`), not weights-registry
   entries.

The graph compiler's constant folder then runs `ripple_sme_pack_rhs` at
compile time and stores the packed weights in the compiled model. A call
counter in the C code shows one call per layer while compiling and none while
running. Weights from the registry (`Weight` with `weights_registry=`) aren't
folded, for MAX's own matmul either.

Trade-offs of constants: changing weights needs a recompile, compiling takes
longer, and it doesn't suit large models.

### 4. SME units per cluster

`c/sme_units_bench.cpp` runs the kernel alone (operands packed once,
256x256x512 fp32), one pinned thread per listed core, for 1 s:

| Cores         | Threads | Total GFLOP/s | Per thread    |
|---------------|--------:|--------------:|---------------|
| 6             |       1 |       803-882 |               |
| 6,7           |       2 |           940 | 470 each      |
| 6,7,8         |       3 |           939 | 313 each      |
| 6-11          |       6 |           938 | 156 each      |
| 0             |       1 |           371 |               |
| 0-5           |       6 |           380 | 63 each       |
| 6,12          |       2 |          1707 | 827, 880      |
| 0,6,12        |       3 |          2095 | 349, 871, 875 |
| 0,1,6,7,12,13 |       6 |          2236 |               |
| 0-17          |      18 |          2255 |               |

- Threads in one cluster share a fixed throughput: each cluster has one SME
  unit.
- Units in different clusters add up; one thread per cluster reaches about
  2.1 TFLOP/s, nearly all of what 18 threads get.
- Cluster 0's unit is about 2.3x slower than the others, more than its 15%
  lower clock.

### 5. Performance in a MAX graph

MNIST MLP, 784 -> 256 -> 128 -> 10 with ReLU, fp32, median ms per `execute`
call (inputs already on the device; at least 1 s of runs after warmup).
Variants, all with the same weights:

| Variant     | Linear layers                                                         | Weights                           |
|-------------|-----------------------------------------------------------------------|-----------------------------------|
| `max`       | MAX `x @ w + b`, `ops.relu`                                           | registry                          |
| `max_const` | MAX `x @ w + b`, `ops.relu`                                           | graph constants (MAX can prepack) |
| `sme`       | `ripple_sme_linear`: packs `w` on every call                          | registry                          |
| `sme_const` | `ripple_sme_pack_rhs` (folded) + `ripple_sme_linear_packed`, 1 thread | graph constants                   |
| `sme_mt<W>` | as `sme_const`, with `ripple_sme_linear_packed_mt` on W tasks         | graph constants                   |

| Batch | `max` | `max_const` |  `sme` | `sme_const` | best `sme_mt` (W) | `sme_mt` vs `max_const` |
|------:|------:|------------:|-------:|------------:|------------------:|------------------------:|
|     1 | 0.041 |       0.025 |  0.521 |       0.066 |  0.040 (3, 9, 12) |                    0.6x |
|    16 | 0.457 |       0.469 |  0.440 |       0.078 |        0.047 (12) |                     10x |
|   128 | 0.729 |       0.729 |  0.295 |       0.354 |         0.098 (4) |                    7.4x |
|  1024 | 1.523 |       1.429 |  1.453 |       2.955 |        0.331 (12) |                    4.3x |
| 10000 | 6.528 |       5.630 | 13.043 |      13.314 |        4.522 (18) |                   1.25x |

Notes:

- Packing the weights on every call costs about 0.3 ms; constant folding
  removes it (`sme` against `sme_const` at batch 1 and 16).
- At batch 10,000, `sme_mt` reaches about 1.0 TFLOP/s against 0.83 for
  `max_const`. The kernel reaches 2.1 TFLOP/s on a small problem (finding 4),
  but only about 1.1 TFLOP/s on these layer shapes (finding 8).
- `sme_mt` makes one task per 32-row block, or per 32-column block for small
  batches, so batch 128 can't use more than 4 tasks.
- Run-to-run noise is up to 2x for a single entry (for example `sme_mt1`
  should equal `sme_const`). Trends are consistent across runs.
- Pinned to one core (`taskset -c 0`), MAX's matmul tops out at about 100k
  images/s and the single-threaded SME op at about 435k, 4.4x faster at batch
  10,000. Core 0 is in the slower cluster.

### 6. Pinning one task per cluster

`ripple_sme_linear_packed_pinned` runs one task per cluster. Each task pins
its MAX pool thread to its cluster's cores for the call
(`pthread_setaffinity_np`), then restores the thread's affinity, so the rest
of the graph is unaffected. Cluster 0 takes `share0` of the 32-row (or
32-column) blocks; the other clusters split the rest. Clusters come from
`/sys/devices/system/cpu/cpu*/topology/cluster_id`.

| Batch | `max_const` | `sme_mt3` (unpinned) | `sme_mt12` (unpinned) | pinned, `share0` 1/3 | pinned, `share0` 0.18 |
|------:|------------:|---------------------:|----------------------:|---------------------:|----------------------:|
|     1 |       0.024 |                0.052 |                 0.050 |                0.070 |                 0.055 |
|    16 |       0.463 |                0.052 |                 0.060 |                0.076 |                 0.072 |
|   128 |       0.732 |                0.116 |                 0.146 |                0.126 |                 0.127 |
|  1024 |       1.446 |                0.597 |                 0.356 |                0.824 |                 0.531 |
| 10000 |       5.618 |                6.322 |                 4.469 |                9.843 |                 5.506 |

- An even split is held up by the slower cluster (9.8 against 5.5 ms at
  10,000). 0.18 matches cluster 0's share of the measured SME throughput.
- Pinned with 0.18 beats 3 unpinned tasks at large batches (5.5 against
  6.3 ms at 10,000), so unpinned tasks sometimes share an SME unit.
- 12 unpinned tasks still do better, because each task also packs its
  activations, which scales with cores, not SME units.
- Pinning costs about 0.02 ms per call at batch 1.

### 7. Activation packing as its own op

Activations change on every call, so they're packed per call. Two-phase
layers split that from the matmul: `ripple_sme_pack_lhs` packs `x` into
32-row panels on T tasks, with output shape `[(batch + 31) // 32 * 32, K]`;
`ripple_sme_matmul_prepacked_pinned` then runs one pinned task per cluster
with `share0` 0.18. The pack op has two implementations:

- **scalar**: plain C, compiled at `-O3`. clang doesn't vectorize it: one
  scalar load and one scalar store per element.
- **Ripple**: `c/ripple_pack_lhs.c`, a 2D block of 4 k values by 32 rows,
  compiled for 128-bit non-streaming SVE (`-msve-vector-bits=128`). It uses
  128-bit loads and some 128-bit stores, but moves lanes through the stack:
  no `zip`, `uzp`, `trn`, or `tbl` shuffles. A first version with masking in
  the block produced a branch per lane; the edges now take a scalar path.

Single thread, one large-cluster core, packing only:

| Shape (M x K) |  Scalar |  Ripple |
|---------------|--------:|--------:|
| 10000 x 784   | 4.19 ms | 3.47 ms |
| 10000 x 256   | 0.77 ms | 1.10 ms |
| 1000 x 784    | 0.34 ms | 0.33 ms |

In the MAX graph (`sme_2p_<packer><tasks>`):

| Batch | `max_const` | `sme_mt12` | pinned 0.18 | 2-phase scalar, 18 tasks | 2-phase Ripple, 18 tasks | 2-phase Ripple, 6 tasks |
|------:|------------:|-----------:|------------:|-------------------------:|-------------------------:|------------------------:|
|     1 |       0.026 |      0.041 |       0.055 |                    0.087 |                    0.087 |                   0.086 |
|    16 |       0.463 |      0.049 |       0.073 |                    0.089 |                    0.088 |                   0.088 |
|   128 |       0.735 |      0.139 |       0.123 |                    0.160 |                    0.165 |                   0.162 |
|  1024 |       1.440 |      0.327 |       0.466 |                    1.465 |                    1.467 |                   0.527 |
| 10000 |       5.596 |      4.511 |       5.810 |                    4.780 |                    4.870 |                   5.352 |

- A second op per layer costs about 0.03 to 0.04 ms at small batches.
- 18 pack tasks are slow at batch 1024 (1.47 against 0.53 ms with 6 tasks);
  possibly MAX's pool can't run 18 tasks at once while the caller waits. Not
  verified.
- Scalar and Ripple packing perform the same in the graph.

### 8. SME floor on the MLP's layers

`c/sme_layers_bench.cpp` runs the kernel on each layer's shapes with
operands packed once, one pinned thread per cluster, rows split by `share0`
as in finding 6. Median of 30 repetitions; packing isn't timed.

Batch 10,000, `share0` 0.18:

| Layer      | Wall ms | GFLOP/s, useful | GFLOP/s, padded to 32 columns | Per cluster ms (0, 1, 2) |
|------------|--------:|----------------:|------------------------------:|--------------------------|
| 784 -> 256 |   3.532 |            1136 |                          1138 | 2.84, 3.21, 3.29         |
| 256 -> 128 |   0.737 |             889 |                           890 | 0.34, 0.48, 0.69         |
| 128 -> 10  |   0.115 |             222 |                           711 | 0.06, 0.11, 0.07         |
| Total      |   4.385 |                 |                               |                          |

|           `share0` | Total, batch 10,000 | Total, batch 1024 |
|-------------------:|--------------------:|------------------:|
|               0.18 |            4.385 ms |          0.727 ms |
|                1/3 |            5.070 ms |          0.921 ms |
| 0 (cluster 0 idle) |            5.798 ms |          0.738 ms |

- The best MAX graph takes 4.5 ms at batch 10,000, so the MAX integration
  and activation packing add little; the kernel is the limit on these shapes.
- On the first layer a large cluster does about 510 GFLOP/s, against 850 to
  880 on the 256x256x512 problem of finding 4, and cluster 0 about 250
  against 370. The arithmetic intensity per tile is the same; the difference
  is open (the first layer streams a 31 MB activation matrix).
- The last layer computes 32 columns for 10 outputs, wasting two thirds of
  its work (0.1 ms).
- At batch 1024 there are only 32 row panels; with 0.18, cluster 0's 6 panels
  make it the slowest. Smaller batches need a smaller share, or no cluster 0.

## Reproduce

Needs an aarch64 Linux system with SME at a 512-bit streaming vector length
(check `/proc/sys/abi/sme_default_vector_length` is 64), or QEMU 8.2+ for
correctness only. Build on an x86_64 or aarch64 Linux host with a Ripple clang
and the aarch64 cross toolchain; see `README.md` for prerequisites.

1. Build the kernel library, `build/libripple_sme.so` (clones
   ripple-test-suite into `build/`; pin it with `RTS_REV=632741bdd829`):

    ```sh
    ./build_sme.sh
    ```

2. Create the Python environment, on the target or under QEMU:

    ```sh
    ./setup_qemu_env.sh build/aarch64-env   # MAX 27.1.0.dev2026121205, numpy<2.6
    PY=build/aarch64-env/venv/bin/python    # on QEMU hosts, use ./run_qemu.sh
    ```

   `max.nn` needs a C compiler on the target (`cc`). Without one, build the
   `max._kv_cache_ops` extension elsewhere in a venv at the same absolute path,
   and copy its `__mojocache__` directory over.

3. Train the MNIST weights (any host with numpy; downloads MNIST first, see
   `README.md`):

    ```sh
    python mnist_train.py <mnist_dir> build/mnist_mlp.npz
    ```

4. Check correctness and run the benchmarks on the target:

    ```sh
    $PY mnist_graph.py build/libripple_sme.so build/mnist_mlp.npz
    BENCH_WORKERS=1,2,3,4,6,9,12,18 \
      $PY bench_mnist.py build/libripple_sme.so build/mnist_mlp.npz 1 16 128 1024 10000
    # Findings 6 and 7: pinned and two-phase variants.
    BENCH_WORKERS=3,12 BENCH_PIN_SHARES=0.3333,0.18 \
      BENCH_TWO_PHASE=scalar:18,ripple:18,ripple:6 \
      $PY bench_mnist.py build/libripple_sme.so build/mnist_mlp.npz 1 16 128 1024 10000
    ```

5. Count SME units with the kernel-only benchmark. Build it with the same flags
   as the kernel, plus `-pthread`, then pass core lists:

    ```sh
    clang++ --target=aarch64-linux-gnu -fenable-ripple \
      -march=armv9.2-a+sve2+sme -msve-streaming-vector-bits=512 -O3 -pthread \
      -I<ripple_sme_veclib.h dir> -I<ripple-test-suite>/mini_apps/perf/aarch64 \
      <ripple-test-suite>/mini_apps/perf/aarch64/ripple_matmul_f32_f32p_f32p_sme_mopa.cpp \
      c/sme_units_bench.cpp -o build/sme_units_bench
    build/sme_units_bench 0 6 6,7 6-11 6,12 0,6,12 0-17
    ```

6. Measure the SME floor on the layer shapes: build `c/sme_layers_bench.cpp`
   the same way, then pass a batch size and `share0` values:

    ```sh
    build/sme_layers_bench 10000 0.18 0.3333 0
    build/sme_layers_bench 1024 0.18 0.3333 0
    ```

## Open items

- Find why the kernel runs at about half its small-problem throughput on the
  784 -> 256 layer (finding 8): tile loop order, reuse of a 32-row panel
  across column blocks, prefetching.
- Get the Ripple activation packer to transpose in registers (`zip`/`trn`)
  instead of through the stack.
- Choose `share0` and the task count from the batch size: small batches
  have too few panels for a fixed 0.18 split.
- Explain the slow 18-task pack at batch 1024.
- Try the int8 SME kernel (`ripple_matmul_i8_i8p_i8p_sme_mopa`).
- Switch to the embedded-bitcode path once #8020 is fixed, and drop the
  per-call `dlopen`.
- Port the `max.nn.legacy` modules to `max.nn` (deprecated in MAX 27.1).
