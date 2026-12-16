# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
from std.ffi import OwnedDLHandle
from std.math import ceildiv
from std.os import getenv

import extensibility

from max.algorithm import sync_parallelize
from max.gpu.host import DeviceContext

from extensibility import Input, Output, Tensor, TileTensorable


# out = clamp(x @ w + bias, clamp_min, clamp_max), computed by the Ripple SME
# matmul in libripple_sme.so (see ../c/sme_f32_wrapper.cpp). The library is
# loaded at run time from RIPPLE_SME_SO, because the MAX nightly doesn't link
# a package's embedded bitcode into CPU kernels yet.
@extensibility.register("ripple_sme_linear")
struct RippleSmeLinear:
    @staticmethod
    def execute[
        clamp_min: Float32,
        clamp_max: Float32,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        w: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(w), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the SME kernel is host-only"
        comptime assert type_of(output).dtype == .float32
        var out_tile = output.to_tile_tensor[.float32]()
        var x_tile = x.to_tile_tensor[.float32]().as_imm()
        var w_tile = w.to_tile_tensor[.float32]().as_imm()
        var b_tile = bias.to_tile_tensor[.float32]().as_imm()
        var m = Int(x_tile.dim[0]())
        var k = Int(x_tile.dim[1]())
        var n = Int(w_tile.dim[1]())
        if Int(w_tile.dim[0]()) != k or Int(b_tile.dim[0]()) != n:
            raise Error("ripple_sme_linear: shape mismatch")

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var kernel = lib.get_function[Int32]("ripple_sme_linear")
        var rc = kernel(
            out_tile.unsafe_ptr(),
            x_tile.unsafe_ptr(),
            w_tile.unsafe_ptr(),
            b_tile.unsafe_ptr(),
            m,
            n,
            k,
            clamp_min,
            clamp_max,
        )
        if rc == 1:
            raise Error(
                "ripple_sme_linear: no SME, or the streaming vector length"
                " isn't 512 bits"
            )
        if rc != 0:
            raise Error("ripple_sme_linear: kernel failed, code ", rc)


# packed = the [w; bias] operand of ripple_sme_linear_packed, in the layout
# the SME kernel reads. Its inputs are usually constants, so the graph
# compiler can fold this op and run it once at compile time.
@extensibility.register("ripple_sme_pack_rhs")
struct RippleSmePackRhs:
    @staticmethod
    def execute(
        packed: Some[Output & Tensor],
        w: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(packed), TileTensorable)
        comptime assert conforms_to(type_of(w), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the SME kernel is host-only"
        var packed_tile = packed.to_tile_tensor[.float32]()
        var w_tile = w.to_tile_tensor[.float32]().as_imm()
        var b_tile = bias.to_tile_tensor[.float32]().as_imm()
        var k = Int(w_tile.dim[0]())
        var n = Int(w_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var size = lib.get_function[Int]("ripple_sme_pack_rhs_size")(n, k)
        if Int(packed_tile.num_elements()) != size or Int(b_tile.dim[0]()) != n:
            raise Error("ripple_sme_pack_rhs: shape mismatch")
        lib.get_function("ripple_sme_pack_rhs")(
            packed_tile.unsafe_ptr(),
            w_tile.unsafe_ptr(),
            b_tile.unsafe_ptr(),
            n,
            k,
        )


# out = clamp(x @ w + bias, clamp_min, clamp_max), with w and bias packed by
# ripple_sme_pack_rhs. N comes from the output shape.
@extensibility.register("ripple_sme_linear_packed")
struct RippleSmeLinearPacked:
    @staticmethod
    def execute[
        clamp_min: Float32,
        clamp_max: Float32,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        rhs_packed: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(rhs_packed), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the SME kernel is host-only"
        var out_tile = output.to_tile_tensor[.float32]()
        var x_tile = x.to_tile_tensor[.float32]().as_imm()
        var rhs_tile = rhs_packed.to_tile_tensor[.float32]().as_imm()
        var m = Int(x_tile.dim[0]())
        var k = Int(x_tile.dim[1]())
        var n = Int(out_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var size = lib.get_function[Int]("ripple_sme_pack_rhs_size")(n, k)
        if Int(rhs_tile.num_elements()) != size:
            raise Error("ripple_sme_linear_packed: shape mismatch")
        var rc = lib.get_function[Int32]("ripple_sme_linear_packed")(
            out_tile.unsafe_ptr(),
            x_tile.unsafe_ptr(),
            rhs_tile.unsafe_ptr(),
            m,
            n,
            k,
            clamp_min,
            clamp_max,
        )
        if rc == 1:
            raise Error(
                "ripple_sme_linear_packed: no SME, or the streaming vector"
                " length isn't 512 bits"
            )
        if rc != 0:
            raise Error("ripple_sme_linear_packed: kernel failed, code ", rc)


# C signature of ripple_sme_linear_packed_ld; pointers are passed as
# addresses so worker closures can capture them by value.
comptime LinearPackedLdFn = def(
    Int, Int, Int, Int, Int, Int, Int, Float32, Float32
) thin abi(.c) -> Int32


# ripple_sme_linear_packed split across `workers` tasks on MAX's CPU thread
# pool. Tasks take contiguous ranges of 32-row blocks of x; when there are
# fewer row blocks than workers (small batches), they take 32-column blocks
# of the output instead.
@extensibility.register("ripple_sme_linear_packed_mt")
struct RippleSmeLinearPackedMT:
    @staticmethod
    def execute[
        clamp_min: Float32,
        clamp_max: Float32,
        workers: Int,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        rhs_packed: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(rhs_packed), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the SME kernel is host-only"
        comptime assert workers >= 1, "workers must be at least 1"
        var out_tile = output.to_tile_tensor[.float32]()
        var x_tile = x.to_tile_tensor[.float32]().as_imm()
        var rhs_tile = rhs_packed.to_tile_tensor[.float32]().as_imm()
        var m = Int(x_tile.dim[0]())
        var k = Int(x_tile.dim[1]())
        var n = Int(out_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var size = lib.get_function[Int]("ripple_sme_pack_rhs_size")(n, k)
        if Int(rhs_tile.num_elements()) != size:
            raise Error("ripple_sme_linear_packed_mt: shape mismatch")
        var kernel = lib.borrow().get_function[LinearPackedLdFn](
            "ripple_sme_linear_packed_ld"
        )

        var out_addr = Int(out_tile.unsafe_ptr())
        var x_addr = Int(x_tile.unsafe_ptr())
        var rhs_addr = Int(rhs_tile.unsafe_ptr())
        comptime f32_bytes = 4
        comptime block = 32
        var m_blocks = ceildiv(m, block)
        var n_blocks = ceildiv(n, block)
        var split_rows = m_blocks >= workers or m_blocks >= n_blocks
        var work = m_blocks if split_rows else n_blocks
        var tasks = min(workers, work)
        # Each task writes its first failure code here; 0 means success.
        var codes = List[Int32](length=tasks, fill=0)
        var codes_ptr = codes.unsafe_ptr()

        def task(
            t: Int,
        ) {
            var kernel,
            var out_addr,
            var x_addr,
            var rhs_addr,
            var m,
            var n,
            var k,
            var work,
            var tasks,
            var split_rows,
            var codes_ptr,
            imm,
        }:
            var first = t * work // tasks
            var last = (t + 1) * work // tasks
            var rc: Int32
            if split_rows:
                var m0 = first * block
                var rows = min(last * block, m) - m0
                rc = kernel(
                    out_addr + m0 * n * f32_bytes,
                    n,
                    x_addr + m0 * k * f32_bytes,
                    rhs_addr,
                    rows,
                    n,
                    k,
                    clamp_min,
                    clamp_max,
                )
            else:
                var n0 = first * block
                var cols = min(last * block, n) - n0
                rc = kernel(
                    out_addr + n0 * f32_bytes,
                    n,
                    x_addr,
                    rhs_addr + n0 * (k + 1) * f32_bytes,
                    m,
                    cols,
                    k,
                    clamp_min,
                    clamp_max,
                )
            codes_ptr[unsafe_offset=t] = rc

        sync_parallelize(task, tasks)
        _ = lib^
        for i in range(tasks):
            if codes[i] == 1:
                raise Error(
                    "ripple_sme_linear_packed_mt: no SME, or the streaming"
                    " vector length isn't 512 bits"
                )
            if codes[i] != 0:
                raise Error(
                    "ripple_sme_linear_packed_mt: kernel failed, code ",
                    codes[i],
                )


# First work item of cluster c when cluster 0 takes `share0` of `work` items
# and the other clusters split the rest evenly; cluster `clusters` starts at
# `work`.
def _cluster_start(c: Int, clusters: Int, work: Int, share0: Float64) -> Int:
    if c <= 0:
        return 0
    if c >= clusters:
        return work
    var rest = (1 - share0) / Float64(clusters - 1)
    var frac = share0 + Float64(c - 1) * rest
    return min(work, Int(frac * Float64(work) + 0.5))


# C signature of ripple_sme_linear_packed_ld_on_cluster; pointers are passed
# as addresses so task closures can capture them by value.
comptime LinearPackedOnClusterFn = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Float32, Float32
) thin abi(.c) -> Int32


# ripple_sme_linear_packed with one task per CPU cluster, each pinned to its
# cluster for the call, so each task gets its own SME unit. Cluster 0 takes
# `share0` of the work, the others split the rest evenly; set share0 below
# 1 / clusters when cluster 0's SME unit is slower.
@extensibility.register("ripple_sme_linear_packed_pinned")
struct RippleSmeLinearPackedPinned:
    @staticmethod
    def execute[
        clamp_min: Float32,
        clamp_max: Float32,
        share0: Float32,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        rhs_packed: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(rhs_packed), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the SME kernel is host-only"
        comptime assert share0 >= 0 and share0 <= 1, "share0 is a fraction"
        var out_tile = output.to_tile_tensor[.float32]()
        var x_tile = x.to_tile_tensor[.float32]().as_imm()
        var rhs_tile = rhs_packed.to_tile_tensor[.float32]().as_imm()
        var m = Int(x_tile.dim[0]())
        var k = Int(x_tile.dim[1]())
        var n = Int(out_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var size = lib.get_function[Int]("ripple_sme_pack_rhs_size")(n, k)
        if Int(rhs_tile.num_elements()) != size:
            raise Error("ripple_sme_linear_packed_pinned: shape mismatch")
        var clusters = lib.get_function[Int]("ripple_sme_num_clusters")()
        if clusters < 1:
            raise Error("ripple_sme_linear_packed_pinned: no CPU clusters")
        var kernel = lib.borrow().get_function[LinearPackedOnClusterFn](
            "ripple_sme_linear_packed_ld_on_cluster"
        )

        var out_addr = Int(out_tile.unsafe_ptr())
        var x_addr = Int(x_tile.unsafe_ptr())
        var rhs_addr = Int(rhs_tile.unsafe_ptr())
        comptime f32_bytes = 4
        comptime block = 32
        var m_blocks = ceildiv(m, block)
        var n_blocks = ceildiv(n, block)
        var split_rows = m_blocks >= clusters or m_blocks >= n_blocks
        var work = m_blocks if split_rows else n_blocks
        var codes = List[Int32](length=clusters, fill=0)
        var codes_ptr = codes.unsafe_ptr()

        def task(
            c: Int,
        ) {
            var kernel,
            var out_addr,
            var x_addr,
            var rhs_addr,
            var m,
            var n,
            var k,
            var work,
            var clusters,
            var split_rows,
            var codes_ptr,
            imm,
        }:
            var first = _cluster_start(c, clusters, work, Float64(share0))
            var last = _cluster_start(c + 1, clusters, work, Float64(share0))
            if last <= first:
                return
            var rc: Int32
            if split_rows:
                var m0 = first * block
                var rows = min(last * block, m) - m0
                rc = kernel(
                    c,
                    out_addr + m0 * n * f32_bytes,
                    n,
                    x_addr + m0 * k * f32_bytes,
                    rhs_addr,
                    rows,
                    n,
                    k,
                    clamp_min,
                    clamp_max,
                )
            else:
                var n0 = first * block
                var cols = min(last * block, n) - n0
                rc = kernel(
                    c,
                    out_addr + n0 * f32_bytes,
                    n,
                    x_addr,
                    rhs_addr + n0 * (k + 1) * f32_bytes,
                    m,
                    cols,
                    k,
                    clamp_min,
                    clamp_max,
                )
            codes_ptr[unsafe_offset=c] = rc

        sync_parallelize(task, clusters)
        _ = lib^
        for i in range(clusters):
            if codes[i] == 1:
                raise Error(
                    "ripple_sme_linear_packed_pinned: no SME, or the"
                    " streaming vector length isn't 512 bits"
                )
            if codes[i] == 3:
                raise Error(
                    "ripple_sme_linear_packed_pinned: can't pin to cluster ", i
                )
            if codes[i] != 0:
                raise Error(
                    "ripple_sme_linear_packed_pinned: kernel failed, code ",
                    codes[i],
                )


# C signature of the panel-range activation packers.
comptime PackLhsFn = def(Int, Int, Int, Int, Int, Int) thin abi(.c) -> None


# packed = x [M, K] in the SME kernel's 32-row panels, shape
# [ceildiv(M, 32) * 32, K], with zeros for padding rows. `impl` selects the
# packer: 0 for scalar C, 1 for Ripple. Panels are split over `tasks` tasks
# on MAX's CPU thread pool.
@extensibility.register("ripple_sme_pack_lhs")
struct RippleSmePackLhs:
    @staticmethod
    def execute[
        impl: Int,
        tasks: Int,
    ](
        packed: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(packed), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the packer is host-only"
        comptime assert (
            impl == 0 or impl == 1
        ), "impl is 0 (scalar) or 1 (Ripple)"
        comptime assert tasks >= 1, "tasks must be at least 1"
        var packed_tile = packed.to_tile_tensor[.float32]()
        var x_tile = x.to_tile_tensor[.float32]().as_imm()
        var m = Int(x_tile.dim[0]())
        var k = Int(x_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var size = lib.get_function[Int]("ripple_sme_pack_lhs_size")(m, k)
        if Int(packed_tile.num_elements()) != size:
            raise Error("ripple_sme_pack_lhs: shape mismatch")
        comptime name = (
            "ripple_sme_pack_lhs_scalar" if impl
            == 0 else "ripple_sme_pack_lhs_ripple"
        )
        var pack = lib.borrow().get_function[PackLhsFn](name)

        var dst_addr = Int(packed_tile.unsafe_ptr())
        var x_addr = Int(x_tile.unsafe_ptr())
        var panels = ceildiv(m, 32)
        var n_tasks = min(tasks, panels)

        def task(
            t: Int,
        ) {
            var pack,
            var dst_addr,
            var x_addr,
            var m,
            var k,
            var panels,
            var n_tasks,
            imm,
        }:
            var first = t * panels // n_tasks
            var last = (t + 1) * panels // n_tasks
            if last > first:
                pack(dst_addr, x_addr, m, k, first, last)

        sync_parallelize(task, n_tasks)
        _ = lib^


# C signature of ripple_sme_matmul_prepacked_ld_on_cluster.
comptime MatmulPrepackedOnClusterFn = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Float32, Float32
) thin abi(.c) -> Int32


# out [M, N] = clamp(lhs @ w + bias) from activations packed by
# ripple_sme_pack_lhs and weights packed by ripple_sme_pack_rhs. One task per
# CPU cluster, pinned to it; cluster 0 takes `share0` of the work.
@extensibility.register("ripple_sme_matmul_prepacked_pinned")
struct RippleSmeMatmulPrepackedPinned:
    @staticmethod
    def execute[
        clamp_min: Float32,
        clamp_max: Float32,
        share0: Float32,
    ](
        output: Some[Output & Tensor],
        lhs_packed: Some[Input & Tensor],
        rhs_packed: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(lhs_packed), TileTensorable)
        comptime assert conforms_to(type_of(rhs_packed), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the SME kernel is host-only"
        comptime assert share0 >= 0 and share0 <= 1, "share0 is a fraction"
        var out_tile = output.to_tile_tensor[.float32]()
        var lhs_tile = lhs_packed.to_tile_tensor[.float32]().as_imm()
        var rhs_tile = rhs_packed.to_tile_tensor[.float32]().as_imm()
        var m = Int(out_tile.dim[0]())
        var n = Int(out_tile.dim[1]())
        var k = Int(lhs_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var lhs_size = lib.get_function[Int]("ripple_sme_pack_lhs_size")(m, k)
        var rhs_size = lib.get_function[Int]("ripple_sme_pack_rhs_size")(n, k)
        if (
            Int(lhs_tile.num_elements()) != lhs_size
            or Int(rhs_tile.num_elements()) != rhs_size
        ):
            raise Error("ripple_sme_matmul_prepacked_pinned: shape mismatch")
        var clusters = lib.get_function[Int]("ripple_sme_num_clusters")()
        if clusters < 1:
            raise Error("ripple_sme_matmul_prepacked_pinned: no CPU clusters")
        var kernel = lib.borrow().get_function[MatmulPrepackedOnClusterFn](
            "ripple_sme_matmul_prepacked_ld_on_cluster"
        )

        var out_addr = Int(out_tile.unsafe_ptr())
        var lhs_addr = Int(lhs_tile.unsafe_ptr())
        var rhs_addr = Int(rhs_tile.unsafe_ptr())
        comptime f32_bytes = 4
        comptime block = 32
        var m_blocks = ceildiv(m, block)
        var n_blocks = ceildiv(n, block)
        var split_rows = m_blocks >= clusters or m_blocks >= n_blocks
        var work = m_blocks if split_rows else n_blocks
        var codes = List[Int32](length=clusters, fill=0)
        var codes_ptr = codes.unsafe_ptr()

        def task(
            c: Int,
        ) {
            var kernel,
            var out_addr,
            var lhs_addr,
            var rhs_addr,
            var m,
            var n,
            var k,
            var work,
            var clusters,
            var split_rows,
            var codes_ptr,
            imm,
        }:
            var first = _cluster_start(c, clusters, work, Float64(share0))
            var last = _cluster_start(c + 1, clusters, work, Float64(share0))
            if last <= first:
                return
            var rc: Int32
            if split_rows:
                var m0 = first * block
                var rows = min(last * block, m) - m0
                rc = kernel(
                    c,
                    out_addr + m0 * n * f32_bytes,
                    n,
                    lhs_addr + m0 * k * f32_bytes,
                    rhs_addr,
                    rows,
                    n,
                    k,
                    clamp_min,
                    clamp_max,
                )
            else:
                var n0 = first * block
                var cols = min(last * block, n) - n0
                rc = kernel(
                    c,
                    out_addr + n0 * f32_bytes,
                    n,
                    lhs_addr,
                    rhs_addr + n0 * (k + 1) * f32_bytes,
                    m,
                    cols,
                    k,
                    clamp_min,
                    clamp_max,
                )
            codes_ptr[unsafe_offset=c] = rc

        sync_parallelize(task, clusters)
        _ = lib^
        for i in range(clusters):
            if codes[i] == 1:
                raise Error(
                    "ripple_sme_matmul_prepacked_pinned: no SME, or the"
                    " streaming vector length isn't 512 bits"
                )
            if codes[i] == 3:
                raise Error(
                    "ripple_sme_matmul_prepacked_pinned: can't pin to cluster ",
                    i,
                )
            if codes[i] != 0:
                raise Error(
                    "ripple_sme_matmul_prepacked_pinned: kernel failed, code ",
                    codes[i],
                )


# ===----------------------------------------------------------------------=== #
# int8 path, around ripple_matmul_i8_i8p_i8p_sme_mopa (../c/sme_i8_wrapper.cpp).
# ===----------------------------------------------------------------------=== #


# C signatures of ripple_sme_quant_pack_lhs and ripple_sme_i8_pack_lhs.
comptime QuantPackLhsFn = def(
    Int, Int, Int, Int, Float32, Int32, Int, Int
) thin abi(.c) -> None
comptime I8PackLhsFn = def(Int, Int, Int, Int, Int, Int) thin abi(.c) -> None


# packed [(M + 31) // 32 * 32, K] int8 = x [M, K] float32 quantized to
# round(x * inv_scale) + zero_point and packed into 32-row panels, split
# over `tasks` tasks.
@extensibility.register("ripple_sme_quant_pack_lhs")
struct RippleSmeQuantPackLhs:
    @staticmethod
    def execute[
        inv_scale: Float32,
        zero_point: Int,
        tasks: Int,
    ](
        packed: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(packed), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the packer is host-only"
        comptime assert tasks >= 1, "tasks must be at least 1"
        var packed_tile = packed.to_tile_tensor[.int8]()
        var x_tile = x.to_tile_tensor[.float32]().as_imm()
        var m = Int(x_tile.dim[0]())
        var k = Int(x_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var size = lib.get_function[Int]("ripple_sme_i8_pack_lhs_size")(m, k)
        if Int(packed_tile.num_elements()) != size:
            raise Error("ripple_sme_quant_pack_lhs: shape mismatch")
        var pack = lib.borrow().get_function[QuantPackLhsFn](
            "ripple_sme_quant_pack_lhs"
        )
        var dst_addr = Int(packed_tile.unsafe_ptr())
        var x_addr = Int(x_tile.unsafe_ptr())
        var panels = ceildiv(m, 32)
        var n_tasks = min(tasks, panels)

        def task(
            t: Int,
        ) {
            var pack,
            var dst_addr,
            var x_addr,
            var m,
            var k,
            var panels,
            var n_tasks,
            imm,
        }:
            var first = t * panels // n_tasks
            var last = (t + 1) * panels // n_tasks
            if last > first:
                pack(
                    dst_addr,
                    x_addr,
                    m,
                    k,
                    inv_scale,
                    Int32(zero_point),
                    first,
                    last,
                )

        sync_parallelize(task, n_tasks)
        _ = lib^


# packed [(M + 31) // 32 * 32, K] int8 = x [M, K] int8 packed into 32-row
# panels, split over `tasks` tasks.
@extensibility.register("ripple_sme_i8_pack_lhs")
struct RippleSmeI8PackLhs:
    @staticmethod
    def execute[
        tasks: Int,
    ](
        packed: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(packed), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the packer is host-only"
        comptime assert tasks >= 1, "tasks must be at least 1"
        var packed_tile = packed.to_tile_tensor[.int8]()
        var x_tile = x.to_tile_tensor[.int8]().as_imm()
        var m = Int(x_tile.dim[0]())
        var k = Int(x_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var size = lib.get_function[Int]("ripple_sme_i8_pack_lhs_size")(m, k)
        if Int(packed_tile.num_elements()) != size:
            raise Error("ripple_sme_i8_pack_lhs: shape mismatch")
        var pack = lib.borrow().get_function[I8PackLhsFn](
            "ripple_sme_i8_pack_lhs"
        )
        var dst_addr = Int(packed_tile.unsafe_ptr())
        var x_addr = Int(x_tile.unsafe_ptr())
        var panels = ceildiv(m, 32)
        var n_tasks = min(tasks, panels)

        def task(
            t: Int,
        ) {
            var pack,
            var dst_addr,
            var x_addr,
            var m,
            var k,
            var panels,
            var n_tasks,
            imm,
        }:
            var first = t * panels // n_tasks
            var last = (t + 1) * panels // n_tasks
            if last > first:
                pack(dst_addr, x_addr, m, k, first, last)

        sync_parallelize(task, n_tasks)
        _ = lib^


# C signature of ripple_sme_i8_matmul_on_cluster.
comptime I8MatmulOnClusterFn = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int32, Int32, Int32
) thin abi(.c) -> Int32


# out [M, N] int8 = requantized lhs @ rhs, from activations packed by one of
# the int8 pack ops and weights packed offline (mnist_int8.py pack_rhs). One
# task per CPU cluster, pinned to it; cluster 0 takes `share0` of the work.
@extensibility.register("ripple_sme_i8_matmul_pinned")
struct RippleSmeI8MatmulPinned:
    @staticmethod
    def execute[
        clamp_min: Int,
        clamp_max: Int,
        zero_point: Int,
        share0: Float32,
    ](
        output: Some[Output & Tensor],
        lhs_packed: Some[Input & Tensor],
        rhs_packed: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(lhs_packed), TileTensorable)
        comptime assert conforms_to(type_of(rhs_packed), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the SME kernel is host-only"
        comptime assert share0 >= 0 and share0 <= 1, "share0 is a fraction"
        var out_tile = output.to_tile_tensor[.int8]()
        var lhs_tile = lhs_packed.to_tile_tensor[.int8]().as_imm()
        var rhs_tile = rhs_packed.to_tile_tensor[.int8]().as_imm()
        var m = Int(out_tile.dim[0]())
        var n = Int(out_tile.dim[1]())
        var k = Int(lhs_tile.dim[1]())

        var lib = OwnedDLHandle(path=getenv("RIPPLE_SME_SO"))
        var lhs_size = lib.get_function[Int]("ripple_sme_i8_pack_lhs_size")(
            m, k
        )
        var rhs_size_fn = lib.borrow().get_function[
            def(Int, Int) thin abi(.c) -> Int
        ]("ripple_sme_i8_pack_rhs_size")
        if Int(lhs_tile.num_elements()) != lhs_size or Int(
            rhs_tile.num_elements()
        ) != rhs_size_fn(n, k):
            raise Error("ripple_sme_i8_matmul_pinned: shape mismatch")
        var clusters = lib.get_function[Int]("ripple_sme_num_clusters")()
        if clusters < 1:
            raise Error("ripple_sme_i8_matmul_pinned: no CPU clusters")
        var kernel = lib.borrow().get_function[I8MatmulOnClusterFn](
            "ripple_sme_i8_matmul_on_cluster"
        )

        var out_addr = Int(out_tile.unsafe_ptr())
        var lhs_addr = Int(lhs_tile.unsafe_ptr())
        var rhs_addr = Int(rhs_tile.unsafe_ptr())
        comptime block = 32
        var m_blocks = ceildiv(m, block)
        var n_blocks = ceildiv(n, block)
        var split_rows = m_blocks >= clusters or m_blocks >= n_blocks
        var work = m_blocks if split_rows else n_blocks
        var codes = List[Int32](length=clusters, fill=0)
        var codes_ptr = codes.unsafe_ptr()

        def task(
            c: Int,
        ) {
            var kernel,
            var rhs_size_fn,
            var out_addr,
            var lhs_addr,
            var rhs_addr,
            var m,
            var n,
            var k,
            var work,
            var clusters,
            var split_rows,
            var codes_ptr,
            imm,
        }:
            var first = _cluster_start(c, clusters, work, Float64(share0))
            var last = _cluster_start(c + 1, clusters, work, Float64(share0))
            if last <= first:
                return
            var rc: Int32
            if split_rows:
                var m0 = first * block
                var rows = min(last * block, m) - m0
                rc = kernel(
                    c,
                    out_addr + m0 * n,
                    n,
                    lhs_addr + m0 * k,
                    rhs_addr,
                    rows,
                    n,
                    k,
                    Int32(clamp_min),
                    Int32(clamp_max),
                    Int32(zero_point),
                )
            else:
                var n0 = first * block
                var cols = min(last * block, n) - n0
                rc = kernel(
                    c,
                    out_addr + n0,
                    n,
                    lhs_addr,
                    rhs_addr + rhs_size_fn(n0, k),
                    m,
                    cols,
                    k,
                    Int32(clamp_min),
                    Int32(clamp_max),
                    Int32(zero_point),
                )
            codes_ptr[unsafe_offset=c] = rc

        sync_parallelize(task, clusters)
        _ = lib^
        for i in range(clusters):
            if codes[i] == 1:
                raise Error(
                    "ripple_sme_i8_matmul_pinned: no SME, or the streaming"
                    " vector length isn't 512 bits"
                )
            if codes[i] == 3:
                raise Error(
                    "ripple_sme_i8_matmul_pinned: can't pin to cluster ", i
                )
            if codes[i] != 0:
                raise Error(
                    "ripple_sme_i8_matmul_pinned: kernel failed, code ",
                    codes[i],
                )
