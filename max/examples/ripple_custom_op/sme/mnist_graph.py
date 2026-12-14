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

"""Classifies MNIST digits with an MLP whose layers are Ripple ARM SME ops.

Every layer is a RippleSmeLinear, a `max.nn` module that calls the
`ripple_sme_linear` custom op instead of MAX's matmul:

    x [batch, 784] -> 256 (ReLU) -> 128 (ReLU) -> 10 logits -> argmax

Usage: mnist_graph.py <libripple_sme.so> <mnist_mlp.npz> [num_images]

Train the weights with mnist_train.py first. Needs an aarch64 CPU with SME at
a 512-bit streaming vector length, for example QEMU through run_qemu.sh.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, Weight, ops
from max.nn import legacy as nn

FLT_MAX = float(np.finfo(np.float32).max)
LAYERS = [784, 256, 128, 10]
BATCH = 500


class RippleSmeLinear(nn.Module):
    """y = x @ weight + bias on SME, optionally with a fused ReLU.

    Unlike nn.Linear, `weight` is stored [in_dim, out_dim], the layout the
    kernel reads.
    """

    def __init__(self, in_dim: int, out_dim: int, relu: bool) -> None:
        super().__init__()
        cpu = DeviceRef.CPU()
        self.weight = Weight("weight", DType.float32, [in_dim, out_dim], cpu)
        self.bias = Weight("bias", DType.float32, [out_dim], cpu)
        self.out_dim = out_dim
        self.relu = relu

    def __call__(self, x: TensorValue) -> TensorValue:
        cpu = DeviceRef.CPU()
        return ops.custom(
            name="ripple_sme_linear",
            device=cpu,
            values=[x, TensorValue(self.weight), TensorValue(self.bias)],
            out_types=[
                TensorType(DType.float32, [x.shape[0], self.out_dim], cpu)
            ],
            # The kernel clamps its output; [0, FLT_MAX] is a ReLU.
            parameters={
                "clamp_min": 0.0 if self.relu else -FLT_MAX,
                "clamp_max": FLT_MAX,
            },
        )[0].tensor


class MnistMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        n = len(LAYERS) - 1
        self.fc0, self.fc1, self.fc2 = (
            RippleSmeLinear(LAYERS[i], LAYERS[i + 1], relu=i + 1 < n)
            for i in range(n)
        )

    def __call__(self, x: TensorValue) -> TensorValue:
        return self.fc2(self.fc1(self.fc0(x)))


def reference_logits(data: np.lib.npyio.NpzFile, x: np.ndarray) -> np.ndarray:
    for i in range(len(LAYERS) - 1):
        x = x @ data[f"fc{i}.weight"] + data[f"fc{i}.bias"]
        if i + 2 < len(LAYERS):
            x = np.maximum(x, 0)
    return x


def main() -> None:
    os.environ["RIPPLE_SME_SO"] = str(Path(sys.argv[1]).resolve())
    data = np.load(sys.argv[2])
    num_images = int(sys.argv[3]) if len(sys.argv) > 3 else len(data["y_test"])
    kernels = Path(__file__).parent / "kernels"

    model = MnistMlp()
    model.load_state_dict(
        {k: data[k] for k in data.files if k.startswith("fc")}
    )
    graph = Graph(
        "ripple_sme_mnist",
        model,
        input_types=[
            TensorType(DType.float32, ["batch", LAYERS[0]], DeviceRef.CPU())
        ],
        custom_extensions=[kernels],
    )

    session = InferenceSession(devices=[CPU()])
    start = time.perf_counter()
    compiled = session.load(graph, weights_registry=model.state_dict())
    print(f"compiled in {time.perf_counter() - start:.1f} s")

    x_test = data["x_test"][:num_images]
    y_test = data["y_test"][:num_images]
    start = time.perf_counter()
    logits = np.concatenate(
        [
            compiled.execute(Buffer.from_numpy(x_test[i : i + BATCH]))[
                0
            ].to_numpy()
            for i in range(0, num_images, BATCH)
        ]
    )
    print(f"ran {num_images} images in {time.perf_counter() - start:.1f} s")

    expected = reference_logits(data, x_test)
    np.testing.assert_allclose(logits, expected, rtol=1e-3, atol=1e-3)
    predictions = logits.argmax(axis=1)
    agree = (predictions == expected.argmax(axis=1)).mean()
    accuracy = (predictions == y_test).mean()
    print(f"predictions matching numpy: {agree:.2%}")
    print(f"test accuracy: {accuracy:.2%}")
    print("first labels:     ", y_test[:16])
    print("first predictions:", predictions[:16])
    print("PASS")


if __name__ == "__main__":
    main()
