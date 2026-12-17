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

"""Prints MAX's CPU compile target and its I8MM/dot-product support.

Usage: python target_info.py
Run once normally and once through the cpuinfo shim; see REPRODUCE.md.
"""

from pathlib import Path

import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops


def main() -> None:
    cpu = DeviceRef.CPU()
    with Graph(
        "probe_target",
        input_types=[TensorType(DType.int32, [1], cpu)],
        custom_extensions=[Path(__file__).parent / "kernels"],
    ) as graph:
        result = ops.custom(
            name="max_target_info",
            device=cpu,
            values=[graph.inputs[0].tensor],
            out_types=[TensorType(DType.int32, [2], cpu)],
        )[0].tensor
        graph.output(result)
    model = InferenceSession(devices=[CPU()]).load(graph)
    out = model.execute(Buffer.from_numpy(np.zeros(1, dtype=np.int32)))[0]
    print("I8MM, dot product:", out.to_numpy())


if __name__ == "__main__":
    main()
