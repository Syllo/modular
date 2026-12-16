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
"""Int8 baseline in MAX itself, no SME.

MAX's CPU matmul has an int8 x int8 -> int32 kernel (I8MM on Arm), but the
graph API can't reach it: a graph matmul's output dtype is its inputs'. This
op calls MAX's own `matmul` with an int32 output, which selects that kernel
(`use_i8mm_fn` in linalg/utils.mojo).
"""

import extensibility

from std.sys.info import CompilationTarget

from max.gpu.host import DeviceContext
from linalg.matmul import matmul

from extensibility import Input, Output, Tensor, TileTensorable


# out [M, N] int32 = x [M, K] int8 @ w [K, N] int8, with MAX's CPU matmul.
@extensibility.register("max_i8mm_matmul")
struct MaxI8mmMatmul:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        w: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(w), TileTensorable)
        comptime assert ctx.target.is_cpu(), "CPU baseline"
        var c = output.to_tile_tensor[.int32]()
        var a = x.to_tile_tensor[.int8]().as_imm()
        var b = w.to_tile_tensor[.int8]().as_imm()
        matmul(c, a, b, ctx)


# Debug: out[0] = 1 if the custom op's compile target has I8MM, out[1] = 1 if
# it has NEON dot product.
@extensibility.register("max_target_info")
struct MaxTargetInfo:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        var out = output.to_tile_tensor[.int32]()
        var ptr = out.unsafe_ptr()
        ptr[
            unsafe_offset=0
        ] = 1 if CompilationTarget.has_neon_int8_matmul() else 0
        ptr[
            unsafe_offset=1
        ] = 1 if CompilationTarget.has_neon_int8_dotprod() else 0
        print(
            "custom op compile target cpu:",
            CompilationTarget._arch(),
            "sve:",
            CompilationTarget._has_feature["sve"](),
            "neon:",
            CompilationTarget.has_neon(),
        )
