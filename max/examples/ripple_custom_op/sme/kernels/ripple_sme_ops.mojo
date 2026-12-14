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
from std.os import getenv

import extensibility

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
