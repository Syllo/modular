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

"""Times MAX's own matmul on each MNIST MLP layer, one graph per layer.

The MAX counterpart of c/sme_layers_bench.cpp: each graph is
x @ w + b (+ ReLU) with w and b as graph constants, like `max_const` in
bench_mnist.py, so MAX can prepack w.

Usage: bench_layers_max.py <mnist_mlp.npz> <batch>...
"""

import statistics
import sys
import time

import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

LAYERS = [784, 256, 128, 10]


def main() -> None:
    data = np.load(sys.argv[1])
    batches = [int(b) for b in sys.argv[2:]] or [10000]
    cpu = DeviceRef.CPU()
    session = InferenceSession(devices=[CPU()])
    rng = np.random.default_rng(0)
    for i in range(len(LAYERS) - 1):
        k, n = LAYERS[i], LAYERS[i + 1]
        relu = i + 2 < len(LAYERS)
        with Graph(
            f"layer{i}",
            input_types=[TensorType(DType.float32, ["batch", k], cpu)],
        ) as graph:
            w = ops.constant(data[f"fc{i}.weight"], DType.float32, cpu)
            b = ops.constant(data[f"fc{i}.bias"], DType.float32, cpu)
            y = graph.inputs[0].tensor @ w + b
            graph.output(ops.relu(y) if relu else y)
        model = session.load(graph)
        for batch in batches:
            x = Buffer.from_numpy(rng.random((batch, k), dtype=np.float32))
            for _ in range(3):
                model.execute(x)
            samples = []
            deadline = time.perf_counter() + 1.0
            while len(samples) < 30 or time.perf_counter() < deadline:
                start = time.perf_counter()
                model.execute(x)
                samples.append(time.perf_counter() - start)
            ms = 1e3 * statistics.median(samples)
            gflops = 2 * batch * k * n / ms / 1e6
            print(
                f"{k:4d} -> {n:3d}  batch {batch:6d}: {ms:7.3f} ms"
                f"  {gflops:7.1f} GFLOP/s"
            )


if __name__ == "__main__":
    main()
