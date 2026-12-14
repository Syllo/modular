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

"""Runs a two-layer MLP graph whose first layer is a Ripple ARM SME custom op.

    h = ripple_sme_linear(x, w1, b1)   # SME FMOPA matmul, fused ReLU (custom op)
    y = h @ w2 + b2                    # MAX's own CPU matmul and add

Usage: mlp_graph.py <libripple_sme.so>. Needs an aarch64 CPU with SME and a
512-bit streaming vector length, for example QEMU with
QEMU_CPU=max,sme-default-vector-length=64. See README.md.
"""

import os
import sys
from pathlib import Path

import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

FLT_MAX = float(np.finfo(np.float32).max)

# M is not a multiple of the 32 x 32 SME tile, so the partial tiles are covered.
M, K, H, N = 40, 64, 96, 10


def build_graph(kernels: Path) -> Graph:
    dev = DeviceRef.CPU()
    f32 = DType.float32
    with Graph(
        "ripple_sme_mlp",
        input_types=[
            TensorType(f32, [M, K], dev),
            TensorType(f32, [K, H], dev),
            TensorType(f32, [H], dev),
            TensorType(f32, [H, N], dev),
            TensorType(f32, [N], dev),
        ],
        custom_extensions=[kernels],
    ) as graph:
        x, w1, b1, w2, b2 = (v.tensor for v in graph.inputs)
        h = ops.custom(
            name="ripple_sme_linear",
            device=dev,
            values=[x, w1, b1],
            out_types=[TensorType(f32, [M, H], dev)],
            # The kernel clamps its output; [0, FLT_MAX] is a ReLU.
            parameters={"clamp_min": 0.0, "clamp_max": FLT_MAX},
        )[0].tensor
        graph.output(h @ w2 + b2)
    return graph


def main() -> None:
    os.environ["RIPPLE_SME_SO"] = str(Path(sys.argv[1]).resolve())
    kernels = Path(__file__).parent / "kernels"

    session = InferenceSession(devices=[CPU()])
    model = session.load(build_graph(kernels))

    rng = np.random.default_rng(0)
    inputs = [
        rng.standard_normal(shape).astype(np.float32)
        for shape in [(M, K), (K, H), (H,), (H, N), (N,)]
    ]
    result = model.execute(*(Buffer.from_numpy(a) for a in inputs))[0]
    assert isinstance(result, Buffer)

    x, w1, b1, w2, b2 = inputs
    expected = np.maximum(x @ w1 + b1, 0) @ w2 + b2
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-4, atol=1e-4
    )
    print(result.to_numpy()[:3])
    print("PASS")


if __name__ == "__main__":
    main()
