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
# matmul in libripple_sme.so (see ../c/ripple_sme_linear.cpp). The library is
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
            codes_ptr[t] = rc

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
