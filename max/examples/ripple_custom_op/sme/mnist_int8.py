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

"""Runs the MNIST MLP in int8 on the Ripple SME int8 matmul.

Two steps:

    mnist_int8.py quantize <mnist_dir> <mnist_mlp.npz> <mnist_mlp_i8.npz>
        On any host with numpy. Quantizes the fp32 MLP from mnist_train.py
        after training (no retraining): int8 weights with one scale per
        output column, int8 activations with one scale and zero point per
        layer, set from 10,000 training images. Packs the weights into the
        kernel's layout and checks accuracy with a numpy model of the kernel.

    mnist_int8.py run <libripple_sme.so> <mnist_mlp_i8.npz> [sme|max]
        On SME hardware. Builds the int8 graph on the Ripple SME kernel and
        the MAX-only int8 graph (or just the one named), checks each against
        the numpy model and prints its test accuracy and its time for the
        10,000 test images.

The graph: quantize and pack x -> [int8 matmul -> pack] x 2 -> int8 matmul
-> dequantize. Each matmul requantizes its int32 result to int8 for the
next layer; ReLU is the clamp at the output zero point.
"""

import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from max.graph import Graph, TensorValue

LAYERS = [784, 256, 128, 10]
BLOCK = 32
GROUP = 4
CALIBRATION_IMAGES = 10000
# Percentile of each activation that maps to the top of the int8 range.
CALIBRATION_PERCENTILE = 99.99


def round_up(v: int, to: int) -> int:
    return -(-v // to) * to


def quant_params(lo: float, hi: float) -> tuple[float, int]:
    """Scale and zero point mapping [lo, hi] (which must hold 0) to int8."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = (hi - lo) / 255.0
    return scale, int(np.clip(np.rint(-128 - lo / scale), -128, 127))


def quantize(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    # Same float32 arithmetic as ripple_sme_quant_pack_lhs.
    q = np.rint(x.astype(np.float32) * np.float32(1 / scale)) + np.float32(zp)
    return np.clip(q, -128, 127).astype(np.int8)


def pack_rhs(qw: np.ndarray, bias: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Packs int8 qw [K, N], int32 bias [N], float32 scale [N] into the
    layout of ripple_matmul_i8_i8p_i8p_sme_mopa (see c/sme_i8_wrapper.cpp)."""
    k, n = qw.shape
    kp, np_ = round_up(k, GROUP), round_up(n, BLOCK)
    w = np.zeros((kp, np_), np.int8)
    w[:k, :n] = qw
    b = np.zeros(np_, np.int32)
    b[:n] = bias
    s = np.zeros(np_, np.float32)
    s[:n] = scale
    blocks = []
    for j in range(0, np_, BLOCK):
        wb = w[:, j : j + BLOCK].reshape(kp // GROUP, GROUP, BLOCK)
        blocks += [
            b[j : j + BLOCK].view(np.int8),
            wb.transpose(0, 2, 1).reshape(-1),
            s[j : j + BLOCK].view(np.int8),
        ]
    return np.concatenate(blocks)


def kernel_model(
    q: np.ndarray,
    qw: np.ndarray,
    bias: np.ndarray,
    scale: np.ndarray,
    zp: int,
    clamp_min: int,
) -> np.ndarray:
    """What the kernel computes, in numpy."""
    acc = q.astype(np.int32) @ qw.astype(np.int32) + bias
    out = np.rint(acc.astype(np.float32) * scale + np.float32(zp))
    return np.clip(out, clamp_min, 127).astype(np.int8)


def reference(d: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """int8 logits of the quantized MLP, computed with numpy."""
    q = quantize(x, float(d["in.scale"]), int(d["in.zp"]))
    for i in range(len(LAYERS) - 1):
        q = kernel_model(
            q,
            d[f"fc{i}.qweight"],
            d[f"fc{i}.qbias"],
            d[f"fc{i}.qscale"],
            int(d[f"fc{i}.out_zp"]),
            int(d[f"fc{i}.clamp_min"]),
        )
    return q


def cmd_quantize(mnist_dir: str, fp32_path: str, out_path: str) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from mnist_train import forward, load_split

    fp32 = np.load(fp32_path)
    params = [
        fp32[f"fc{i}.{p}"]
        for i in range(len(LAYERS) - 1)
        for p in ("weight", "bias")
    ]
    x_train, _ = load_split(Path(mnist_dir), "train")
    acts = forward(params, x_train[:CALIBRATION_IMAGES])

    out: dict[str, np.ndarray] = {}
    in_scale, in_zp = quant_params(0.0, 1.0)
    out["in.scale"], out["in.zp"] = np.float32(in_scale), np.int32(in_zp)
    for i in range(len(LAYERS) - 1):
        w, b = params[2 * i], params[2 * i + 1]
        a = acts[i + 1]
        lo = float(np.percentile(a, 100 - CALIBRATION_PERCENTILE))
        hi = float(np.percentile(a, CALIBRATION_PERCENTILE))
        out_scale, out_zp = quant_params(lo, hi)
        relu = i + 2 < len(LAYERS)
        w_scale = np.abs(w).max(axis=0) / 127.0
        qw = np.clip(np.rint(w / w_scale), -127, 127).astype(np.int8)
        acc_scale = in_scale * w_scale
        # The kernel doesn't subtract the input zero point; fold it in.
        qbias = np.rint(b / acc_scale).astype(np.int64)
        qbias -= in_zp * qw.astype(np.int64).sum(axis=0)
        out[f"fc{i}.qweight"] = qw
        out[f"fc{i}.qbias"] = qbias.astype(np.int32)
        out[f"fc{i}.qscale"] = (acc_scale / out_scale).astype(np.float32)
        out[f"fc{i}.out_scale"] = np.float32(out_scale)
        out[f"fc{i}.out_zp"] = np.int32(out_zp)
        out[f"fc{i}.clamp_min"] = np.int32(out_zp if relu else -128)
        out[f"fc{i}.rhs"] = pack_rhs(
            qw, out[f"fc{i}.qbias"], out[f"fc{i}.qscale"]
        )
        in_scale, in_zp = out_scale, out_zp

    x_test, y_test = fp32["x_test"], fp32["y_test"]
    fp32_acc = (forward(params, x_test)[-1].argmax(axis=1) == y_test).mean()
    i8_acc = (reference(out, x_test).argmax(axis=1) == y_test).mean()
    print(f"fp32 test accuracy: {fp32_acc:.2%}")
    print(f"int8 test accuracy (numpy model of the kernel): {i8_acc:.2%}")
    np.savez(out_path, **out, x_test=x_test, y_test=y_test)
    print("wrote", out_path)


def cmd_run(lib: str, path: str, which: str = "both") -> None:
    os.environ["RIPPLE_SME_SO"] = str(Path(lib).resolve())
    from max.driver import CPU, Buffer
    from max.engine import InferenceSession

    d = dict(np.load(path))
    session = InferenceSession(devices=[CPU()])
    x_test, y_test = d["x_test"], d["y_test"]
    s, zp = float(d["fc2.out_scale"]), int(d["fc2.out_zp"])
    expected = (reference(d, x_test).astype(np.float32) - zp) * s
    failed = False
    graphs = {
        "sme": ("SME (Ripple kernel)", build_graph),
        "max": ("MAX only (I8MM matmul)", build_max_graph),
    }
    for key, (name, build) in graphs.items():
        if which not in ("both", key):
            continue
        start = time.perf_counter()
        model = session.load(build(d))
        print(f"{name}: compiled in {time.perf_counter() - start:.1f} s")
        x = Buffer.from_numpy(x_test)
        logits = model.execute(x)[0].to_numpy()
        # Same timing as bench_mnist.py: warm up, then sample for 1 s.
        for _ in range(3):
            model.execute(x)
        times: list[float] = []
        deadline = time.perf_counter() + 1.0
        while len(times) < 5 or time.perf_counter() < deadline:
            start = time.perf_counter()
            model.execute(x)
            times.append(time.perf_counter() - start)
        print(
            f"  {len(x_test)} images in {np.median(times) * 1e3:.2f} ms"
            f" (median of {len(times)} runs)"
        )
        diff = np.abs(logits - expected) / s
        accuracy = (logits.argmax(axis=1) == y_test).mean()
        print(
            f"  logits off by one int8 step: {(diff > 0.5).mean():.4%},"
            f" max {diff.max():.0f} steps; test accuracy {accuracy:.2%}"
        )
        failed |= bool(diff.max() > 1.5)
    if failed:
        raise SystemExit("FAIL: a graph doesn't match the numpy model")
    print("PASS")


def build_max_graph(
    d: dict[str, np.ndarray], name: str = "max_mnist_i8"
) -> "Graph":
    """The same int8 MLP without SME: MAX's I8MM matmul (custom op
    max_i8mm_matmul, int32 output) plus MAX graph ops for the rest, with
    the same quantization math as kernel_model."""
    from max.dtype import DType
    from max.graph import DeviceRef, Graph, TensorType, ops

    cpu = DeviceRef.CPU()
    kernels = Path(__file__).parent / "kernels"
    with Graph(
        name,
        input_types=[TensorType(DType.float32, ["batch", LAYERS[0]], cpu)],
        custom_extensions=[kernels],
    ) as graph:
        x = graph.inputs[0].tensor
        batch = x.shape[0]

        def to_int8(v: "TensorValue", lo: int) -> "TensorValue":
            v = ops.min(ops.max(ops.round(v), float(lo)), 127.0)
            return ops.cast(v, DType.int8)

        q = to_int8(x * float(1 / d["in.scale"]) + float(d["in.zp"]), -128)
        for i in range(len(LAYERS) - 1):
            n = LAYERS[i + 1]
            w = ops.constant(d[f"fc{i}.qweight"], DType.int8, cpu)
            acc = ops.custom(
                name="max_i8mm_matmul",
                device=cpu,
                values=[q, w],
                out_types=[TensorType(DType.int32, [batch, n], cpu)],
            )[0].tensor
            acc = acc + ops.constant(d[f"fc{i}.qbias"], DType.int32, cpu)
            scale = ops.constant(d[f"fc{i}.qscale"], DType.float32, cpu)
            y = ops.cast(acc, DType.float32) * scale + float(d[f"fc{i}.out_zp"])
            q = to_int8(y, int(d[f"fc{i}.clamp_min"]))
        logits = (ops.cast(q, DType.float32) - float(d["fc2.out_zp"])) * float(
            d["fc2.out_scale"]
        )
        graph.output(logits)
    return graph


def build_graph(
    d: dict[str, np.ndarray],
    share0: float = 0.18,
    pack_tasks: int = 6,
    name: str = "ripple_sme_mnist_i8",
) -> "Graph":
    """The int8 MLP as a MAX graph with float32 input and logits."""
    from max.dtype import DType
    from max.graph import DeviceRef, Graph, TensorType, ops

    cpu = DeviceRef.CPU()
    kernels = Path(__file__).parent / "kernels"
    with Graph(
        name,
        input_types=[TensorType(DType.float32, ["batch", LAYERS[0]], cpu)],
        custom_extensions=[kernels],
    ) as graph:
        x = graph.inputs[0].tensor
        batch = x.shape[0]
        padded = (batch + BLOCK - 1) // BLOCK * BLOCK

        def packed(k: int) -> TensorType:
            return TensorType(DType.int8, [padded, round_up(k, GROUP)], cpu)

        lhs = ops.custom(
            name="ripple_sme_quant_pack_lhs",
            device=cpu,
            values=[x],
            out_types=[packed(LAYERS[0])],
            parameters={
                "inv_scale": float(1 / d["in.scale"]),
                "zero_point": int(d["in.zp"]),
                "tasks": pack_tasks,
            },
        )[0].tensor
        for i in range(len(LAYERS) - 1):
            n = LAYERS[i + 1]
            rhs = ops.constant(d[f"fc{i}.rhs"], DType.int8, cpu)
            y = ops.custom(
                name="ripple_sme_i8_matmul_pinned",
                device=cpu,
                values=[lhs, rhs],
                out_types=[TensorType(DType.int8, [batch, n], cpu)],
                parameters={
                    "clamp_min": int(d[f"fc{i}.clamp_min"]),
                    "clamp_max": 127,
                    "zero_point": int(d[f"fc{i}.out_zp"]),
                    "share0": share0,
                },
            )[0].tensor
            if i + 2 < len(LAYERS):
                lhs = ops.custom(
                    name="ripple_sme_i8_pack_lhs",
                    device=cpu,
                    values=[y],
                    out_types=[packed(n)],
                    parameters={"tasks": pack_tasks},
                )[0].tensor
        zp = float(d["fc2.out_zp"])
        s = float(d["fc2.out_scale"])
        logits = (ops.cast(y, DType.float32) - zp) * s
        graph.output(logits)
    return graph


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "quantize":
        cmd_quantize(*sys.argv[2:])
    elif (
        len(sys.argv) in (4, 5)
        and sys.argv[1] == "run"
        and (len(sys.argv) == 4 or sys.argv[4] in ("sme", "max"))
    ):
        cmd_run(*sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
