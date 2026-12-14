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


# Resolves the Ripple kernel at run time from the shared library that
# RIPPLE_KERNELS_SO names, because CPU custom ops don't link a package's
# embedded bitcode yet. See ../kernels for the bitcode version.
@extensibility.register("ripple_add_one_dl")
struct RippleAddOneDL:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert ctx.target.is_cpu(), "the Ripple kernel is host-only"
        comptime assert type_of(output).dtype == .float32
        var lib = OwnedDLHandle(path=getenv("RIPPLE_KERNELS_SO"))
        var kernel = lib.get_function("ripple_add_one")
        var out_tile = output.to_tile_tensor[.float32]()
        var x_tile = x.to_tile_tensor[.float32]().as_imm()
        kernel(
            out_tile.unsafe_ptr(),
            x_tile.unsafe_ptr(),
            out_tile.num_elements(),
        )
