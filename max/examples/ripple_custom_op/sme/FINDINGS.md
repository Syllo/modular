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
- In fp32, 3 SME units are only 1.2x faster than MAX's NEON matmul on all 18
  cores at batch 10,000 (layer by layer, finding 9).
- An int8 version (the suite's `ripple_matmul_i8_i8p_i8p_sme_mopa`, weights
  quantized after training) keeps the accuracy (96.77% against 96.78%) and
  runs the MLP in 1.6 ms at batch 10,000. The kernel alone needs 1.4 ms, 3.1x
  less than fp32.
- Against a fair int8 baseline, the same quantized model in ONNX Runtime
  (NEON dot product and I8MM, 18 cores), SME int8 only wins at batch 10,000
  (about 1.2x); it's about even at 2048 to 4096 and slower below, mostly
  because of our per-op overhead.
- MAX compiles for CPU `generic` on this board, because LLVM doesn't know its
  CPU part number, so MAX's own int8 matmul can't use I8MM. With an
  `LD_PRELOAD` shim that reports a known Oryon part, it does, and SME int8 is
  3x faster than MAX's own int8 MLP at batch 10,000 (finding 11).
- On single layers up to 16384 x 4096 x 4096, SME's lead holds as the
  matrices grow: 1.4x to 1.9x over MAX and 1.1x to 1.7x over ONNX Runtime in
  fp32; 1.3x to 2.5x over ONNX Runtime in int8 from K = N = 1024, peaking at
  7.1 TOP/s. MAX's I8MM catches up at K = N = 4096 and is 5% faster on the
  largest layer; ONNX Runtime wins in int8 at K = N = 256. On the MNIST MLP,
  SME int8 is 2x faster than ONNX Runtime at batch 100,000 (finding 13).

## Test system

| Item                  | Value                                                                                                                                                                                                         |
|-----------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SoC                   | Snapdragon X2 Elite (upstream Linux name: Glymur), compute reference design board                                                                                                                             |
| CPU                   | 18 cores, implementer `0x51`, part `0x002`, revision 1; variant `0x2` on cores 0-5, `0x1` on cores 6-17 (`/proc/cpuinfo`, MIDR `0x512f0021` / `0x511f0021`)                                                   |
| Clusters              | 3 of 6 cores, each sharing an L2: cores 0-5 up to 3.42 GHz, 6-11 and 12-17 up to 4.03 GHz                                                                                                                     |
| SME                   | `sme smei8i32 smef16f32 smeb16f32 smef32f32`; streaming vector length 512 bits (`/proc/sys/abi/sme_default_vector_length` = 64)                                                                               |
| OS                    | Debian GNU/Linux 13 (trixie), kernel 7.2.0-rc3, glibc 2.41                                                                                                                                                    |
| Python                | CPython 3.12.16 (uv's aarch64 build), numpy 2.5.5                                                                                                                                                             |
| MAX                   | `max` 27.1.0.dev2026121205 nightly wheel, `mojo-compiler` 1.4.0.dev2026121205                                                                                                                                 |
| Kernels               | `ripple_matmul_f32_f32p_f32p_sme_mopa` and `ripple_matmul_i8_i8p_i8p_sme_mopa` from [ripple-test-suite](https://github.com/qualcomm/ripple-test-suite) `632741bdd829` (2026-12-07), `mini_apps/perf/aarch64/` |
| Compiler              | Ripple clang 24.0.0 ([qualcomm/ripple](https://github.com/qualcomm/ripple) `e368bcfecdde`), `-fenable-ripple -march=armv9.2-a+sve2+sme -msve-streaming-vector-bits=512 -O3`                                   |
| MAX compile target    | CPU `generic`: LLVM doesn't know part `0x002` (finding 11)                                                                                                                                                    |
| ONNX Runtime          | `onnxruntime` 1.32.0 (aarch64 wheel), CPU execution provider, default threads                                                                                                                                 |
| QEMU (emulation runs) | `qemu-aarch64` 8.2.2 user mode on an x86_64 host, `-cpu max,sme-default-vector-length=64`                                                                                                                     |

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

### 9. MAX's own matmul on the layer shapes

`bench_layers_max.py` times each layer as its own MAX graph, `x @ w + b`
(+ ReLU) with constant weights, like `max_const`. MAX's thread pool uses all
18 cores (NEON, no SME). Against the SME floor of finding 8 (`share0` 0.18):

| Layer      |      MAX, batch 10,000 |       SME, batch 10,000 | MAX, batch 1024 | SME, batch 1024 |
|------------|-----------------------:|------------------------:|----------------:|----------------:|
| 784 -> 256 | 4.328 ms (928 GFLOP/s) | 3.532 ms (1136 GFLOP/s) |        0.641 ms |        0.396 ms |
| 256 -> 128 | 0.860 ms (762 GFLOP/s) |  0.737 ms (889 GFLOP/s) |        0.296 ms |        0.051 ms |
| 128 -> 10  |  0.267 ms (96 GFLOP/s) |                0.115 ms |        0.231 ms |        0.022 ms |
| Total      |               5.455 ms |                4.385 ms |        1.168 ms |        0.469 ms |

- In fp32, 18 NEON cores nearly match 3 SME units at batch 10,000 (1.2x).
- MAX does poorly on the narrow last layer and at batch 1024.
- The SME batch-1024 numbers come from a later run than finding 8's
  (0.469 against 0.727 ms total): the board is noisy at this size.

### 10. int8 on SME

The suite's int8 kernel, `ripple_matmul_i8_i8p_i8p_sme_mopa`, accumulates
int8 x int8 products into int32 ZA tiles with SMOPA (4 k values per step, 4x
the multiply-adds of FMOPA in fp32), then requantizes each output to int8:
`clamp(roundeven(float(acc) * scale[n] + zero_point))`. It expects 32-row
input panels with 4 consecutive k values together, and per 32-column weight
block: 32 int32 biases, the weights in groups of 4 k values, 32 float scales.

- **Quantization** (`mnist_int8.py quantize`, numpy, after training):
  symmetric int8 weights with one scale per output column; int8 activations
  with one scale and zero point per layer, from the 0.01 and 99.99
  percentiles over 10,000 training images. The input zero point is folded
  into the bias, since the kernel doesn't subtract it. ReLU is the clamp at
  the output zero point. The weights are packed in numpy and embedded as
  graph constants.
- **Graph** (`mnist_int8.py`, `build_graph`): `ripple_sme_quant_pack_lhs`
  (quantize and pack the fp32 input), then per layer
  `ripple_sme_i8_matmul_pinned` (one pinned task per cluster, `share0`
  0.18), with `ripple_sme_i8_pack_lhs` between layers, and the logits
  dequantized with MAX ops. All of this except the kernel is plain C
  (`c/sme_i8_wrapper.cpp`) and Mojo (`kernels/sme_ops.mojo`).
- **Accuracy:** 96.77% (fp32: 96.78%). The graph matches a numpy model of
  the kernel: 7 of 100,000 logits differ by one int8 step (rounding), none by
  more.

Kernel only (`sme_layers_bench --i8`, same method as finding 8):

| Layer      |    int8, batch 10,000 | fp32, batch 10,000 | int8, batch 1024 | fp32, batch 1024 |
|------------|----------------------:|-------------------:|-----------------:|-----------------:|
| 784 -> 256 | 1.093 ms (3674 GOP/s) |           3.532 ms |         0.256 ms |         0.396 ms |
| 256 -> 128 | 0.219 ms (2988 GOP/s) |           0.737 ms |         0.028 ms |         0.051 ms |
| 128 -> 10  |              0.096 ms |           0.115 ms |         0.011 ms |         0.022 ms |
| Total      |              1.408 ms |           4.385 ms |         0.295 ms |         0.469 ms |

At batch 1024, leaving cluster 0 idle (`share0` 0) is faster in int8:
0.221 ms.

The packing ops first moved one byte at a time and cost as much as the
matmuls. Each group of 4 k values is contiguous in both layouts, so packing
is a transpose of 32-bit words; rewriting the packers that way made them 2x
to 9x faster (batch 10,000, one task: quantize and pack 784 columns
3.44 -> 1.54 ms, int8 pack of 256 columns 1.66 -> 0.74 ms).

MNIST MLP, median ms per call (`bench_mnist.py` with `BENCH_I8`):

| Batch | `max_const` (fp32) | `sme_mt12` (fp32) | `sme_i8` |
|------:|-------------------:|------------------:|---------:|
|     1 |              0.028 |             0.046 |    0.071 |
|    16 |              0.465 |             0.049 |    0.071 |
|   128 |              0.727 |             0.142 |    0.105 |
|  1024 |              1.396 |             0.332 |    0.241 |
|  2048 |              1.790 |             0.666 |    0.401 |
|  4096 |              2.809 |             1.409 |    0.687 |
| 10000 |              5.627 |             4.599 |    1.607 |

- At batch 10,000 the graph is within 0.2 ms of the kernel-only time.
- Below batch 128 int8 is slower than fp32 SME: the graph has 7 custom ops,
  each with a per-call `dlopen`, thread pinning and a pool wait.

### 11. int8 baselines

Comparing int8 SME with fp32 MAX mixes two effects, so we looked for an int8
baseline without SME.

**MAX's graph API can't express it.** `ops.matmul` on int8 inputs returns
int8 and wraps around (results are only right modulo 256); casting to int32
first is exact but runs an int32 x int32 matmul. MAX's CPU matmul does have
an int8 x int8 -> int32 kernel (I8MM, `linalg/matmul/cpu/i8mm.mojo`), but
`use_i8mm_fn` only selects it for 8-bit inputs and an int32 output, which a
graph matmul can't have. `kernels/max_i8mm_ops.mojo` adds a custom op,
`max_i8mm_matmul`, that calls MAX's `matmul` with an int32 output; the rest
of `build_max_graph` (bias, requantization, clamps) is MAX graph ops with
the same math as our kernel, and matches the numpy model the same way.

**MAX compiles for `generic` here.** LLVM maps the `CPU part` of
`/proc/cpuinfo` to a CPU name; for Qualcomm it knows only `0x001`
(`oryon-1`), in MAX's LLVM and in upstream LLVM `main` (`Host.cpp`), and the
upstream Linux kernel lists only `0x001` too. On part `0x002` MAX falls back
to CPU `generic`: the debug op `max_target_info` reports no SVE, no dot
product and no I8MM, though `/proc/cpuinfo` lists all three. Upstream LLVM's
Linux feature detection reads SVE and SME from `/proc/cpuinfo`, but not dot
product or I8MM, and MAX doesn't appear to use it. Other boards or later
silicon may report other IDs.

**Workaround:** `c/cpuinfo_shim.c`, an `LD_PRELOAD` library that serves a
copy of `/proc/cpuinfo` with part `0x001`. MAX then compiles for `oryon-1`
(I8MM and dot product, no SVE). Use a fresh `MODULAR_CACHE_DIR`. On the
first layer, batch 10,000, `max_i8mm_matmul` goes from 10.42 ms (`generic`)
to 3.00 ms (`oryon-1`), against 1.09 ms for the SME int8 kernel.

The workaround is probably not needed on a released machine, whose CPU ID
LLVM should know. Check first: if `max_target_info` reports I8MM, run
without the shim.

**ONNX Runtime:** `bench_onnxruntime.py` exports the same quantized model
(same weights, scales and zero points) in QDQ form; ONNX Runtime fuses it
into three int8 `QGemm` ops on all cores. It matches the numpy model of our
kernel to one step (8 of 100,000 logits), with the same accuracy.

The same int8 MLP, median ms per call:

| Batch | MAX int8, `generic` | MAX int8, `oryon-1` (shim) | ONNX Runtime int8 | SME int8 |
|------:|--------------------:|---------------------------:|------------------:|---------:|
|     1 |               0.047 |                      0.118 |             0.006 |    0.071 |
|    16 |               0.497 |                      0.917 |             0.018 |    0.071 |
|   128 |               0.872 |                      1.495 |             0.064 |    0.105 |
|  1024 |               2.870 |                      3.139 |             0.204 |    0.241 |
|  2048 |               4.178 |                      3.294 |             0.377 |    0.401 |
|  4096 |               6.915 |                      3.673 |             0.697 |    0.687 |
| 10000 |              13.820 |                      4.770 |       1.886-4.613 |    1.607 |

- Against MAX itself with I8MM, SME int8 is 3x faster at batch 10,000.
- MAX's I8MM path has a large fixed cost at small batches (0.9 ms at batch
  16, where ONNX Runtime needs 0.02 ms). Not investigated; the custom op
  doesn't pass pre-packed weights, and MAX's source notes that the I8MM
  partitioning isn't tuned yet.
- ONNX Runtime is the strong NEON int8 reference: SME int8 is only faster at
  batch 10,000, and about even at 2048 to 4096. Its batch-10,000 time varied
  between 1.9 and 4.6 ms over three runs; the other sizes were stable.

### 12. Pinning to one core

`RIPPLE_SME_CORE_OFFSET=<i>` pins each cluster's SME thread to the cluster's
i-th core instead of the whole cluster. Median ms:

| Pinned to         | fp32 pinned 0.18, batch 1024 | fp32 pinned 0.18, batch 10,000 | int8, batch 1024 | int8, batch 10,000 |
|-------------------|-----------------------------:|-------------------------------:|-----------------:|-------------------:|
| whole cluster     |                        0.498 |                          4.663 |            0.243 |              1.599 |
| core +0           |                        0.478 |                          4.961 |            0.232 |              1.709 |
| core +1           |                        0.496 |                          4.873 |            0.240 |              1.676 |
| core +2           |                        0.504 |                          5.070 |            0.241 |              1.583 |
| core +3           |                        0.485 |                          4.825 |            0.241 |              1.621 |

No offset wins consistently; the differences are within run-to-run noise.
The SME unit belongs to the cluster, so any of its cores reaches it equally.

### 13. Larger matrices

`bench_sizes.py` times one layer, `out[M, N] = x[M, K] @ w[K, N]` with
`K = N`, random constant weights and fp32 input, at M = 1024, 4096 and 16384
and K = N = 256 to 4096. Each variant is a whole MAX graph or ONNX Runtime
session (see its docstring); the int8 variants quantize the input and output
int8 with the same scales, and match the numpy model of the kernel to one
step. MAX runs through the cpuinfo shim. fp32 SME is
`ripple_sme_linear_packed_mt` with 12 tasks, which beat the pinned variant
here at every size but one. Median GFLOP/s (fp32) and GOP/s (int8):

|     M | K = N | MAX fp32 | ONNX Runtime fp32 | SME fp32 | MAX int8 | ONNX Runtime int8 | SME int8 |
|------:|------:|---------:|------------------:|---------:|---------:|------------------:|---------:|
|  1024 |   256 |      609 |               996 |     1098 |      165 |              1738 |      592 |
|  1024 |  1024 |      909 |              1207 |     1513 |     1099 |              3416 |     4536 |
|  1024 |  2048 |      955 |               989 |     1584 |     1752 |              3814 |     5893 |
|  1024 |  4096 |      925 |              1379 |     1758 |     3086 |              3715 |     5734 |
|  4096 |   256 |      740 |              1038 |     1362 |      348 |              2012 |     1536 |
|  4096 |  1024 |     1020 |              1048 |     1674 |     1905 |              3557 |     4915 |
|  4096 |  2048 |     1070 |              1258 |     1686 |     3328 |              3629 |     6503 |
|  4096 |  4096 |      927 |              1362 |     1713 |     5006 |              3618 |     5502 |
| 16384 |   256 |      901 |               848 |     1453 |     1035 |              2178 |     2312 |
| 16384 |  1024 |     1159 |              1075 |     1573 |     3481 |              2092 |     5329 |
| 16384 |  2048 |     1118 |              1236 |     1704 |     4785 |              2812 |     7140 |
| 16384 |  4096 |      949 |              1318 |     1568 |     5570 |              2869 |     5313 |

- fp32: SME is ahead everywhere, at 1.5 to 1.8 TFLOP/s from K = N = 1024;
  MAX stays near 1 TFLOP/s.
- int8: SME is 1.3x to 2.5x faster than ONNX Runtime from K = N = 1024. At
  K = N = 256 the per-call quantize and pack cost dominates and ONNX Runtime
  wins until M = 16384.
- MAX's I8MM improves with K and N, and passes SME on the largest layer.
  SME int8 drops from 7.1 to 5.3 TOP/s going from K = N = 2048 to 4096,
  likely the same large-shape inefficiency as in finding 8.

The MNIST MLP at larger batches, median ms (SME int8 and MAX int8 with the
shim, from `bench_mnist.py`; ONNX Runtime from `bench_onnxruntime.py`):

|   Batch | MAX int8 | ONNX Runtime int8 | SME int8 |
|--------:|---------:|------------------:|---------:|
|  10,000 |    4.810 |             1.879 |    1.594 |
|  20,000 |    6.721 |             4.400 |    3.214 |
|  50,000 |   17.459 |            12.833 |    8.174 |
| 100,000 |   45.096 |            32.014 |   15.632 |

ONNX Runtime's times jump between levels from run to run (4.4 or 8.0 ms at
20,000, 12.8 or 16.0 ms at 50,000); the table has the best of 3 to 5 runs.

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

   Add `ripple_matmul_i8_i8p_i8p_sme_mopa.cpp` to the build to get the int8
   kernel, and pass `--i8` first to time it.

7. Finding 9, MAX's matmul on each layer:

    ```sh
    $PY bench_layers_max.py build/mnist_mlp.npz 10000 1024
    ```

8. Finding 10, int8: quantize on any host with numpy (needs the MNIST training
   images), then check and time on the target:

    ```sh
    python mnist_int8.py quantize <mnist_dir> build/mnist_mlp.npz build/mnist_mlp_i8.npz
    $PY mnist_int8.py run build/libripple_sme.so build/mnist_mlp_i8.npz
    BENCH_WORKERS=12 BENCH_I8=build/mnist_mlp_i8.npz \
      $PY bench_mnist.py build/libripple_sme.so build/mnist_mlp.npz 1 16 128 1024 2048 4096 10000
    ```

   `mnist_int8.py run` checks both int8 graphs, SME and MAX only.

9. Finding 11, MAX's int8 with I8MM: rerun step 8 through the shim, which
   `build_sme.sh` builds:

    ```sh
    sed 's/^CPU part\t: 0x002/CPU part\t: 0x001/' /proc/cpuinfo > build/cpuinfo_oryon1
    LD_PRELOAD=$PWD/build/cpuinfo_shim.so FAKE_CPUINFO=$PWD/build/cpuinfo_oryon1 \
      MODULAR_CACHE_DIR=/tmp/max_cache_oryon1 BENCH_I8=build/mnist_mlp_i8.npz \
      $PY bench_mnist.py build/libripple_sme.so build/mnist_mlp.npz 1 16 128 1024 2048 4096 10000
    ```

   `max_target_info` in `kernels/max_i8mm_ops.mojo` prints the CPU MAX compiles
   for.

10. Finding 11, ONNX Runtime: export on a host with numpy and `onnx`, run on the
    target with `onnxruntime` installed:

    ```sh
    python bench_onnxruntime.py export build/mnist_mlp_i8.npz build/mnist_mlp_i8.onnx
    $PY bench_onnxruntime.py run build/mnist_mlp_i8.npz build/mnist_mlp_i8.onnx 1 16 128 1024 2048 4096 10000
    ```

11. Finding 12: `RIPPLE_SME_CORE_OFFSET=<i>` with the `BENCH_PIN_SHARES=0.18`
    and `BENCH_I8` runs above.

12. Finding 13, larger matrices. `mnist_int8.py run ... sme` or `... max` runs
    one graph and prints its time:

    ```sh
    SHAPES="1024x256x256 1024x1024x1024 ... 16384x4096x4096"
    LD_PRELOAD=$PWD/build/cpuinfo_shim.so FAKE_CPUINFO=$PWD/build/cpuinfo_oryon1 \
      MODULAR_CACHE_DIR=/tmp/max_cache_oryon1 \
      $PY bench_sizes.py max build/libripple_sme.so sizes.jsonl $SHAPES
    $PY bench_sizes.py ort sizes.jsonl $SHAPES
    ```

    The MNIST rows: steps 9 and 10 with batches 10000 20000 50000 100000, adding
    `BENCH_WORKERS=12 BENCH_PIN_SHARES=0.18` to step 9.

## Open items

- Find why the kernel runs at about half its small-problem throughput on the
  784 -> 256 layer (finding 8): tile loop order, reuse of a 32-row panel
  across column blocks, prefetching.
- Get the Ripple activation packer to transpose in registers (`zip`/`trn`)
  instead of through the stack.
- Choose `share0` and the task count from the batch size: small batches
  have too few panels for a fixed 0.18 split.
- Explain the slow 18-task pack at batch 1024.
- Cut the int8 graph's per-call cost at small batches: fewer ops (the
  matmul writing the next layer's packed layout directly; a strided scatter
  store isn't legal in streaming mode without FA64), and no per-call `dlopen`.
- Find why SME int8 slows down at K = N = 4096 (finding 13).
- Run SME on 3 threads and NEON on the other 15 cores together.
- Find MAX's I8MM fixed cost at small batches (pre-packed weights?).
- Recheck the CPU part number and MAX's compile target on final silicon.
- Try the int8 GEMV from ripple-test-suite PR #30 for batch 1.
- Switch to the embedded-bitcode path once #8020 is fixed, and drop the
  per-call `dlopen`.
- Port the `max.nn.legacy` modules to `max.nn` (deprecated in MAX 27.1).
