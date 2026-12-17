# Ripple C kernels in a MAX custom op (x86_64 prototype)

This prototype calls a C kernel vectorized by Ripple (`-fenable-ripple`) from
Mojo, and from a MAX custom op, on the host CPU.

| Path                   | Content                                                           |
|------------------------|-------------------------------------------------------------------|
| `c/ripple_kernels.c`   | The Ripple kernel, `ripple_add_one`                               |
| `build_bitcode.sh`     | Builds `build/ripple_kernels.bc` and `build/libripple_kernels.so` |
| `standalone_call.mojo` | A Mojo program that calls the kernel through `@extern`            |
| `kernels/`             | Custom op `ripple_add_one`, linked from embedded bitcode          |
| `kernels_dl/`          | Custom op `ripple_add_one_dl`, loaded with `OwnedDLHandle`        |
| `run_ripple_op.py`     | Declares and runs one of the two ops on the CPU                   |

To build the compiler, follow
[Build Ripple clang](sme/REPRODUCE.md#build-ripple-clang). It includes the
clone, pinned source revision, CMake configuration and build commands for
Clang with the `AArch64`, `X86` and `Hexagon` backends.

## Run it with the MAX wheel

This needs no source build: a venv with the MAX nightly we tested (see
`sme/README.md` for why the exact version matters) and a Ripple clang.

```sh
F=$PWD/max/examples/ripple_custom_op
uv venv --python 3.12 env
uv pip install --python env/bin/python --prerelease allow \
  --index-strategy unsafe-best-match \
  --extra-index-url https://whl.modular.com/nightly/simple/ \
  "max==27.1.0.dev2026121205" "numpy<2.6"
export RIPPLE_BIN=<ripple-clang>/bin
$F/build_bitcode.sh

# In a Modular development shell, keep the wheel from loading the source
# build's compiler runtime and import paths:
unset MODULAR_PATH MODULAR_DERIVED_PATH

# The kernel from plain Mojo, through @extern and the embedded bitcode:
env/bin/mojo run --bitcode-libs=$F/build/ripple_kernels.bc $F/standalone_call.mojo

# The custom op that loads the shared library; MAX compiles kernels_dl/
# when the graph loads, so no precompile step is needed:
env/bin/python $F/run_ripple_op.py $F/kernels_dl $F/build/libripple_kernels.so
```

Both print `PASS`. The bitcode op (`kernels/`) fails with the wheel, with
`Symbols not found: [ ripple_add_one ]`, until the graph compiler fix is
released (see [Known limitations](#known-limitations)).

## Run it from a source build

To try the bitcode op with the graph compiler fix, build MAX from this
branch with Bazel. These steps assume a Modular development checkout, where
`.derived/build/bin` holds the built Mojo packages (`extensibility`,
`layout`, and so on) that `mojo precompile -I` reads.

Run these commands from the repository root, with `F` set to this directory:

```sh
F=$PWD/max/examples/ripple_custom_op
```

1. Build the kernel. Set `RIPPLE_BIN` to the `bin` directory of a Ripple clang:

    ```sh
    $F/build_bitcode.sh
    ```

2. Call the kernel from plain Mojo:

    ```sh
    ./bazelw run //Mojo:mojo -- run \
      --bitcode-libs=$F/build/ripple_kernels.bc $F/standalone_call.mojo
    ```

3. Build both op packages:

    ```sh
    ./bazelw run //Mojo:mojo -- precompile -I $PWD/.derived/build/bin \
      $F/kernels --bitcode-libs=$F/build/ripple_kernels.bc \
      -o $F/build/ripple_ops.mojoc
    ./bazelw run //Mojo:mojo -- precompile -I $PWD/.derived/build/bin \
      $F/kernels_dl -o $F/build/ripple_ops_dl.mojoc
    ```

4. Run the op that loads the shared library:

    ```sh
    ./bazelw run //max/examples/ripple_custom_op:run_ripple_op -- \
      $F/build/ripple_ops_dl.mojoc $F/build/libripple_kernels.so
    ```

5. Run the bitcode op with this branch's graph compiler fix:

    ```sh
    ./bazelw run //max/examples/ripple_custom_op:run_ripple_op -- \
      $F/build/ripple_ops.mojoc
    ```

    This prints `PASS` with commit `9431c03d12f` applied. A source build
    without that fix fails with `Symbols not found: [ ripple_add_one ]`.

6. Run the regression test for the fix:

    ```sh
    ./bazelw test --nocache_test_results \
      //GraphCompiler/test/integration/cpu:E2E/custom-op-bitcode.mlir.test
    ```

See [sme/REPRODUCE.md](sme/REPRODUCE.md) for the complete SME build,
environment, transfer, correctness and benchmark instructions, and
[sme/AUDIT-2026-12-17.md](sme/AUDIT-2026-12-17.md) for the December 17, 2026
audit.

## Known limitations

- On `main`, the graph compiler doesn't link a package's embedded bitcode into
  CPU kernels. `JitCompileKernels.cpp` puts the libraries on the module, but
  only the offload path (`KGENCompiler.cpp`) reads them. The local patch to
  `JitCompileKernels.cpp` gives them to the host object compiler, as
  `mojo run` and `mojo build` do; with it, the bitcode op passes.
- The JIT compiles every op in a package, so one op with an unresolved
  extern makes all ops in that package fail to load. Keep the two variants in
  separate packages.
- Use a valid Mojo module name for a precompiled package's filename, such as
  `ripple_ops.mojoc`. A hyphen in the stem produces an invalid generated
  `import` and fails before testing bitcode linking.
- `MODULAR_PATH` and `MODULAR_DERIVED_PATH` from a development shell can
  make the wheel load a source build's incompatible compiler runtime.
  Unset both for wheel commands; Bazel supplies its own configuration.
- The compile caches don't detect a changed `.bc` or `.mojoc` at the same
  path. After a rebuild, clear them (`utils/clear-cache.sh` is part of the
  development checkout):

    ```sh
    PATH=$PWD/.derived/build/bin:$PATH ./utils/clear-cache.sh .max_cache
    PATH=$PWD/.derived/build/bin:$PATH ./utils/clear-cache.sh .mojo_cache
    ```

- `ripple_parallel_full` assumes the trip count is a multiple of the block
  size. Use `ripple_parallel` to mask the last partial block.
