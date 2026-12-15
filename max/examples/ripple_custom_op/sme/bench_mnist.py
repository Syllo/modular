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

"""Times the MNIST MLP with SME custom op layers against MAX's own matmul.

Usage: bench_mnist.py <libripple_sme.so> <mnist_mlp.npz> [batch sizes...]

All graphs use the same weights and inputs; only the linear layers differ:
  sme:       ripple_sme_linear custom op, registry weights, packs w every call
  max:       MAX's `x @ w + b` and ops.relu, registry weights
  sme_const: weights embedded as graph constants; ripple_sme_pack_rhs packs
             them, ripple_sme_linear_packed runs the layer. The pack op only
             has constant inputs, so the graph compiler may fold it.
  max_const: MAX's `x @ w + b` with constant weights, which MAX can prepack.
  sme_mt<W>: sme_const with ripple_sme_linear_packed_mt on W worker tasks,
             for each W in the comma-separated BENCH_WORKERS variable.
Run it natively on SME hardware; timings under QEMU mean nothing.
"""

import ctypes
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    Weight,
    ops,
)
from max.nn import legacy as nn
from mnist_graph import LAYERS, MnistMlp

DEFAULT_BATCHES = [1, 16, 128, 1024, 10000]


class MaxLinear(nn.Module):
    """x @ weight + bias with MAX's matmul; weight is [in_dim, out_dim]."""

    def __init__(self, in_dim: int, out_dim: int, relu: bool) -> None:
        super().__init__()
        cpu = DeviceRef.CPU()
        self.weight = Weight("weight", DType.float32, [in_dim, out_dim], cpu)
        self.bias = Weight("bias", DType.float32, [out_dim], cpu)
        self.relu = relu

    def __call__(self, x: TensorValue) -> TensorValue:
        y = x @ self.weight + self.bias
        return ops.relu(y) if self.relu else y


class MaxMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        n = len(LAYERS) - 1
        self.fc0, self.fc1, self.fc2 = (
            MaxLinear(LAYERS[i], LAYERS[i + 1], relu=i + 1 < n)
            for i in range(n)
        )

    def __call__(self, x: TensorValue) -> TensorValue:
        return self.fc2(self.fc1(self.fc0(x)))


FLT_MAX = float(np.finfo(np.float32).max)


def packed_size(n: int, k: int) -> int:
    return -(-n // 32) * 32 * (k + 1)


class ConstMlp(nn.Module):
    """The MLP with weights embedded as constants: SME or MAX layers."""

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        sme: bool,
        workers: int | None = None,
    ) -> None:
        super().__init__()
        self.weights = weights
        self.sme = sme
        self.workers = workers

    def __call__(self, x: TensorValue) -> TensorValue:
        cpu = DeviceRef.CPU()
        n_layers = len(LAYERS) - 1
        for i in range(n_layers):
            relu = i + 1 < n_layers
            w = ops.constant(self.weights[f"fc{i}.weight"], DType.float32, cpu)
            b = ops.constant(self.weights[f"fc{i}.bias"], DType.float32, cpu)
            if not self.sme:
                x = x @ w + b
                x = ops.relu(x) if relu else x
                continue
            k, n = LAYERS[i], LAYERS[i + 1]
            packed = ops.custom(
                name="ripple_sme_pack_rhs",
                device=cpu,
                values=[w, b],
                out_types=[TensorType(DType.float32, [packed_size(n, k)], cpu)],
            )[0].tensor
            params: dict[str, bool | int | float | str | DType] = {
                "clamp_min": 0.0 if relu else -FLT_MAX,
                "clamp_max": FLT_MAX,
            }
            name = "ripple_sme_linear_packed"
            if self.workers is not None:
                name += "_mt"
                params["workers"] = self.workers
            x = ops.custom(
                name=name,
                device=cpu,
                values=[x, packed],
                out_types=[TensorType(DType.float32, [x.shape[0], n], cpu)],
                parameters=params,
            )[0].tensor
        return x


def load(
    session: InferenceSession,
    name: str,
    module: nn.Module,
    weights: dict[str, np.ndarray],
) -> Model:
    if not isinstance(module, ConstMlp):
        module.load_state_dict(weights)
    graph = Graph(
        name,
        module,
        input_types=[
            TensorType(DType.float32, ["batch", LAYERS[0]], DeviceRef.CPU())
        ],
        custom_extensions=[Path(__file__).parent / "kernels"],
    )
    start = time.perf_counter()
    model = session.load(graph, weights_registry=module.state_dict())
    print(f"{name}: compiled in {time.perf_counter() - start:.1f} s")
    return model


def time_ms(model: Model, x: Buffer, min_seconds: float = 1.0) -> float:
    """Median wall time of one execute call, in milliseconds."""
    for _ in range(3):
        model.execute(x)
    samples: list[float] = []
    deadline = time.perf_counter() + min_seconds
    while len(samples) < 5 or time.perf_counter() < deadline:
        start = time.perf_counter()
        model.execute(x)
        samples.append(time.perf_counter() - start)
    return 1e3 * statistics.median(samples)


def main() -> None:
    so_path = str(Path(sys.argv[1]).resolve())
    os.environ["RIPPLE_SME_SO"] = so_path
    # Keep the library loaded, so the ops' per-call dlopen is a refcount bump
    # rather than a reload. This handle also reads the pack counter.
    lib = ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
    lib.ripple_sme_pack_rhs_calls.restype = ctypes.c_size_t
    data = np.load(sys.argv[2])
    batches = [int(b) for b in sys.argv[3:]] or DEFAULT_BATCHES
    weights = {k: data[k] for k in data.files if k.startswith("fc")}
    x_test = data["x_test"]

    session = InferenceSession(devices=[CPU()])
    models = {
        "sme": load(session, "sme", MnistMlp(), weights),
        "max": load(session, "max", MaxMlp(), weights),
    }
    before = lib.ripple_sme_pack_rhs_calls()
    models["sme_const"] = load(
        session, "sme_const", ConstMlp(weights, sme=True), weights
    )
    models["max_const"] = load(
        session, "max_const", ConstMlp(weights, sme=False), weights
    )
    workers = os.environ.get("BENCH_WORKERS", "")
    for w in (int(v) for v in workers.split(",") if v):
        models[f"sme_mt{w}"] = load(
            session,
            f"sme_mt{w}",
            ConstMlp(weights, sme=True, workers=w),
            weights,
        )
    print(
        "ripple_sme_pack_rhs calls while compiling the constant graphs:",
        lib.ripple_sme_pack_rhs_calls() - before,
    )

    # Same results from every graph before timing them.
    x = Buffer.from_numpy(np.ascontiguousarray(x_test[:1000]))
    outputs = {name: m.execute(x)[0].to_numpy() for name, m in models.items()}
    for out in outputs.values():
        np.testing.assert_allclose(out, outputs["max"], rtol=1e-3, atol=1e-3)
    print("all outputs match\n")

    names = list(models)
    print(f"{'batch':>6}" + "".join(f" {n + ' ms':>13}" for n in names))
    sme_const_calls = 0
    for batch in batches:
        reps = -(-batch // len(x_test))
        xb = np.ascontiguousarray(np.tile(x_test, (reps, 1))[:batch])
        xbuf = Buffer.from_numpy(xb)
        times = []
        for name in names:
            start_calls = lib.ripple_sme_pack_rhs_calls()
            times.append(time_ms(models[name], xbuf))
            if name == "sme_const":
                sme_const_calls += lib.ripple_sme_pack_rhs_calls() - start_calls
        print(f"{batch:>6}" + "".join(f" {t:>13.3f}" for t in times))
    print(
        "\nripple_sme_pack_rhs calls while timing sme_const:", sme_const_calls
    )


if __name__ == "__main__":
    main()
