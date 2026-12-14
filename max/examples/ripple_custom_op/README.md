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

## Run it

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

    Without the second argument, the script runs the bitcode op, which fails
    with `Symbols not found: [ ripple_add_one ]` (see the next section).

## Known limitations

- On `main`, the graph compiler doesn't link a package's embedded bitcode into
  CPU kernels. `JitCompileKernels.cpp` puts the libraries on the module, but
  only the offload path (`KGENCompiler.cpp`) reads them. The local patch to
  `JitCompileKernels.cpp` gives them to the host object compiler, as
  `mojo run` and `mojo build` do; with it, the bitcode op passes.
- The JIT compiles every op in a package, so one op with an unresolved
  extern makes all ops in that package fail to load. Keep the two variants in
  separate packages.
- The compile caches don't detect a changed `.bc` or `.mojoc` at the same
  path. After a rebuild, clear them:

    ```sh
    PATH=$PWD/.derived/build/bin:$PATH ./utils/clear-cache.sh .max_cache
    PATH=$PWD/.derived/build/bin:$PATH ./utils/clear-cache.sh .mojo_cache
    ```

- `ripple_parallel_full` assumes the trip count is a multiple of the block
  size. Use `ripple_parallel` to mask the last partial block.
