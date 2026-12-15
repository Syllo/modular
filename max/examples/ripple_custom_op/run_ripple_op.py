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

"""Calls a Ripple C kernel through a MAX custom op on the CPU."""

import os
import sys
from pathlib import Path

import numpy as np
from max.driver import CPU
from max.dtype import DType
from max.functional import custom_op
from max.tensor import Tensor

# The op package: a source directory (kernels/ or kernels_dl/), which MAX
# compiles when the graph loads, or a .mojoc from `mojo precompile`.
package = Path(sys.argv[1]).resolve()

# The graph compiler doesn't link a package's bitcode into CPU kernels yet.
# With a shared library, call the op variant that loads it at run time.
op_name = "ripple_add_one"
if len(sys.argv) > 2:
    os.environ["RIPPLE_KERNELS_SO"] = str(Path(sys.argv[2]).resolve())
    op_name = "ripple_add_one_dl"

rows, columns = custom_op.Symbols("rows", "columns")
ripple_add_one = custom_op.declare(
    op_name,
    inputs={"x": custom_op.TemplateType(DType.float32, [rows, columns])},
    outputs=[custom_op.TemplateType(DType.float32, [rows, columns])],
    custom_extensions=[package],
)

if __name__ == "__main__":
    # 5 x 7 = 35 elements, so the last 8-lane block is partial.
    x_values = np.random.uniform(size=(5, 7)).astype(np.float32)
    result = ripple_add_one(Tensor.from_dlpack(x_values).to(CPU()))
    assert isinstance(result, Tensor)
    np.testing.assert_allclose(result.to_numpy(), x_values + 1, rtol=1e-6)
    print(result.to_numpy())
    print("PASS")
