# Handoff: Ripple C kernels in MAX custom ops

## Where this stands

A MAX custom op can call a C kernel vectorized by Ripple (`-fenable-ripple`)
on the host CPU, in either of two ways:

- **Embedded bitcode (`kernels/`).** The kernel's LLVM bitcode is embedded in
  the op package with `mojo precompile --bitcode-libs`, and the op calls it
  through `@extern`. This is the clean path, and it **needs a graph compiler
  fix** that is not on `main` yet.
- **Shared library (`kernels_dl/`).** The op loads `libripple_kernels.so` at
  run time with `OwnedDLHandle`. This works on `main` today, as a
  workaround.

## Why the fix is needed

Without the fix, the bitcode op fails at load time:

```text
JIT session error: Symbols not found: [ ripple_add_one ]
```

`JitCompileKernels` collects each package's bitcode libraries onto the kernel
module, but only the offload (GPU) compilation reads them. The host object
compiler never receives them, so a CPU kernel can't resolve an extern that
lives in the embedded bitcode. `mojo run` and `mojo build` don't have this
problem, so `standalone_call.mojo` works either way.

The fix is a five-line change to
`GraphCompiler/lib/MOGGDialect/Transforms/JitCompileKernels.cpp`. It passes
the libraries to the host object compiler with the same
`LLVMBitcodeLibArrayAttr::externalize` call that the Mojo driver uses. A lit
test comes with it:
`GraphCompiler/test/integration/cpu/E2E/custom-op-bitcode.mlir`.

| What         | Where                                                                                                      |
|--------------|------------------------------------------------------------------------------------------------------------|
| Bug report   | <https://github.com/modular/modular/issues/8020> (open, waiting for a maintainer to approve a PR)          |
| Fix branch   | `gc-host-bitcode-libs` on the fork, `Syllo/modular`; commit `9431c03d12f`                                  |
| Compare view | <https://github.com/modular/modular/compare/main...Syllo:modular:gc-host-bitcode-libs>                     |
| PR           | Not opened. A body is drafted in `/tmp/pr-body-gc-host-bitcode-libs.md`; open it as a draft once approved. |

The upstream policy asks for an approved issue before a PR touching
`GraphCompiler/`. Wait for a maintainer's go-ahead on #8020.

Until the fix merges, get it by checking out the branch, or by cherry-picking
the commit onto `main`:

```sh
git fetch fork gc-host-bitcode-libs
git cherry-pick 9431c03d12f
```

## How to run the Ripple custom op

Run these commands from the repository root, with the fix applied for step 3.
They were last checked on commit `9431c03d12f`, where the bitcode op prints
`PASS`.

```sh
F=$PWD/max/examples/ripple_custom_op

# 1. Build the Ripple kernel: build/ripple_kernels.bc and libripple_kernels.so.
#    Set RIPPLE_BIN to the bin directory of a Ripple-enabled clang.
$F/build_bitcode.sh

# 2. Build the op package with the bitcode embedded.
./bazelw run //Mojo:mojo -- precompile -I $PWD/.derived/build/bin \
  $F/kernels --bitcode-libs=$F/build/ripple_kernels.bc \
  -o $F/build/ripple_ops.mojoc

# 3. Run the bitcode op on the CPU (needs the fix).
./bazelw run //max/examples/ripple_custom_op:run_ripple_op -- \
  $F/build/ripple_ops.mojoc
```

Without the fix, use the shared-library variant:

```sh
./bazelw run //Mojo:mojo -- precompile -I $PWD/.derived/build/bin \
  $F/kernels_dl -o $F/build/ripple_ops_dl.mojoc
./bazelw run //max/examples/ripple_custom_op:run_ripple_op -- \
  $F/build/ripple_ops_dl.mojoc $F/build/libripple_kernels.so
```

`README.md` covers the files, the plain-Mojo call (`standalone_call.mojo`),
and the limitations in more detail.

## Gotchas

- **The bitcode's target triple must match Mojo's host triple exactly**
  (`x86_64-unknown-linux-gnu`). A library with any other triple is dropped
  without a diagnostic, and the op fails with the same `Symbols not found`
  error as without the fix. The Hexagon clang targets Hexagon by default, so
  `build_bitcode.sh` passes `--target=x86_64-unknown-linux-gnu`; keep it.
- **Clear the caches after rebuilding a `.bc` or `.mojoc` at the same
  path.** The cache keys don't cover the file contents:

    ```sh
    PATH=$PWD/.derived/build/bin:$PATH ./utils/clear-cache.sh .max_cache
    PATH=$PWD/.derived/build/bin:$PATH ./utils/clear-cache.sh .mojo_cache
    ```

- **Keep the two variants in separate packages.** The JIT compiles every op
  in a package, so one unresolved extern makes the whole package fail to load.
- **`ripple_parallel_full` assumes the trip count is a multiple of the block
  size.** The kernel uses `ripple_parallel`, which masks the last partial
  block. The runner's 5 x 7 input exercises that case.
- **This example is for sharing, not upstream.** It lives on the
  `ripple-sme-examples` branch, on top of the fix commit. `sme/` has the ARM
  SME examples, run under QEMU; see `sme/README.md`.

## Open questions on the fix

- With the fix, every graph that loads the standard kernels also hands the
  NVSHMEM and rocSHMEM device bitcode (about 50 MB) to the host compiler. The
  host compiler parses it lazily and then skips it on the triple mismatch.
  The cost is unmeasured. Reading the triple first with
  `llvm::getBitcodeTargetTriple` would avoid the parse.
- The kernel cache key doesn't cover bitcode contents (the cache gotcha
  above). That is a separate bug and isn't reported yet.
