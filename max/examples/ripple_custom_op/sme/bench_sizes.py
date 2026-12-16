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

"""Times one linear layer, out [M, N] = x [M, K] @ w [K, N], at many sizes.

The MNIST layers are small; this checks whether SME's lead at large
matrices holds as they grow. Each variant is one MAX graph (or ONNX
Runtime session) with constant weights, timed with fp32 input:

    max_f32      MAX's matmul, x @ w + b
    sme_f32_mt   ripple_sme_linear_packed_mt, 12 tasks
    sme_f32_pin  ripple_sme_linear_packed_pinned, one task per cluster
    sme_i8       quantize and pack, then ripple_sme_i8_matmul_pinned
    max_i8       MAX ops to quantize, max_i8mm_matmul, MAX ops to requantize
    ort_f32      ONNX Runtime Gemm
    ort_i8       ONNX Runtime QDQ Gemm (fused into int8 QGemm)

The int8 variants output int8 with the same scales. Weights are random.

Usage:
    bench_sizes.py max <libripple_sme.so> <out.jsonl> <M>x<K>x<N>...
    bench_sizes.py ort <out.jsonl> <M>x<K>x<N>...

Run `max` through the cpuinfo shim (c/cpuinfo_shim.c) so MAX's int8 matmul
can use I8MM on CPUs LLVM doesn't know; run `ort` without it.
"""

import json
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mnist_int8 import kernel_model, pack_rhs, quantize, round_up

if TYPE_CHECKING:
    from max.graph import TensorValue

    Body = Callable[[TensorValue], TensorValue]

FLT_MAX = float(np.finfo(np.float32).max)
IN_SCALE, IN_ZP = 1 / 255, -128


def problem(m: int, k: int, n: int) -> dict[str, np.ndarray | float | int]:
    """Random fp32 and int8 operands for one size, the same in every run."""
    rng = np.random.default_rng(m * 1_000_003 + k * 1009 + n)
    w = (rng.standard_normal((k, n), dtype=np.float32) / np.sqrt(k)).astype(
        np.float32
    )
    b = (rng.standard_normal(n, dtype=np.float32) * 0.1).astype(np.float32)
    w_scale = np.abs(w).max(axis=0) / 127.0
    qw = np.clip(np.rint(w / w_scale), -127, 127).astype(np.int8)
    # Output scale from the expected spread of x @ w, x uniform in [0, 1).
    out_scale = float(np.sqrt(k) * np.abs(w).mean() * 0.6 / 64)
    acc_scale = IN_SCALE * w_scale
    qbias = np.rint(b / acc_scale).astype(np.int64)
    qbias -= IN_ZP * qw.astype(np.int64).sum(axis=0)
    return {
        "x": rng.random((m, k), dtype=np.float32),
        "w": w,
        "b": b,
        "qw": qw,
        "qbias": qbias.astype(np.int32),
        "qscale": (acc_scale / out_scale).astype(np.float32),
        "w_scale": w_scale.astype(np.float32),
        "out_scale": out_scale,
        "out_zp": 0,
    }


def time_ms(run: Callable[[], Any], min_seconds: float = 1.0) -> float:
    """Median wall time of `run()`, in milliseconds."""
    for _ in range(2):
        run()
    samples: list[float] = []
    deadline = time.perf_counter() + min_seconds
    while len(samples) < 10 or time.perf_counter() < deadline:
        start = time.perf_counter()
        run()
        samples.append(time.perf_counter() - start)
    return 1e3 * statistics.median(samples)


def max_graphs(p: dict, m: int, k: int, n: int) -> dict:
    from max.dtype import DType
    from max.graph import DeviceRef, Graph, TensorType, ops

    cpu = DeviceRef.CPU()
    kernels = Path(__file__).parent / "kernels"
    packed_f32 = round_up(n, 32) * (k + 1)

    def graph(name: str, body: "Body") -> Graph:
        with Graph(
            name,
            input_types=[TensorType(DType.float32, ["m", k], cpu)],
            custom_extensions=[kernels],
        ) as g:
            g.output(body(g.inputs[0].tensor))
        return g

    def f32_const() -> tuple:
        return (
            ops.constant(p["w"], DType.float32, cpu),
            ops.constant(p["b"], DType.float32, cpu),
        )

    def max_f32(x: "TensorValue") -> "TensorValue":
        w, b = f32_const()
        return x @ w + b

    def sme_f32(name: str, params: dict) -> "Body":
        def body(x: "TensorValue") -> "TensorValue":
            w, b = f32_const()
            packed = ops.custom(
                name="ripple_sme_pack_rhs",
                device=cpu,
                values=[w, b],
                out_types=[TensorType(DType.float32, [packed_f32], cpu)],
            )[0].tensor
            return ops.custom(
                name=name,
                device=cpu,
                values=[x, packed],
                out_types=[TensorType(DType.float32, [x.shape[0], n], cpu)],
                parameters={
                    "clamp_min": -FLT_MAX,
                    "clamp_max": FLT_MAX,
                    **params,
                },
            )[0].tensor

        return body

    def sme_i8(x: "TensorValue") -> "TensorValue":
        padded = (x.shape[0] + 31) // 32 * 32
        lhs = ops.custom(
            name="ripple_sme_quant_pack_lhs",
            device=cpu,
            values=[x],
            out_types=[TensorType(DType.int8, [padded, round_up(k, 4)], cpu)],
            parameters={
                "inv_scale": 1 / IN_SCALE,
                "zero_point": IN_ZP,
                "tasks": 6,
            },
        )[0].tensor
        rhs = pack_rhs(p["qw"], p["qbias"], p["qscale"])
        return ops.custom(
            name="ripple_sme_i8_matmul_pinned",
            device=cpu,
            values=[lhs, ops.constant(rhs, DType.int8, cpu)],
            out_types=[TensorType(DType.int8, [x.shape[0], n], cpu)],
            parameters={
                "clamp_min": -128,
                "clamp_max": 127,
                "zero_point": p["out_zp"],
                "share0": 0.18,
            },
        )[0].tensor

    def to_int8(v: "TensorValue") -> "TensorValue":
        return ops.cast(
            ops.min(ops.max(ops.round(v), -128.0), 127.0), DType.int8
        )

    def max_i8(x: "TensorValue") -> "TensorValue":
        q = to_int8(x * (1 / IN_SCALE) + float(IN_ZP))
        acc = ops.custom(
            name="max_i8mm_matmul",
            device=cpu,
            values=[q, ops.constant(p["qw"], DType.int8, cpu)],
            out_types=[TensorType(DType.int32, [x.shape[0], n], cpu)],
        )[0].tensor
        acc = acc + ops.constant(p["qbias"], DType.int32, cpu)
        scale = ops.constant(p["qscale"], DType.float32, cpu)
        return to_int8(
            ops.cast(acc, DType.float32) * scale + float(p["out_zp"])
        )

    tag = f"{m}x{k}x{n}"
    return {
        "max_f32": graph(f"max_f32_{tag}", max_f32),
        "sme_f32_mt": graph(
            f"sme_f32_mt_{tag}",
            sme_f32("ripple_sme_linear_packed_mt", {"workers": 12}),
        ),
        "sme_f32_pin": graph(
            f"sme_f32_pin_{tag}",
            sme_f32("ripple_sme_linear_packed_pinned", {"share0": 0.18}),
        ),
        "sme_i8": graph(f"sme_i8_{tag}", sme_i8),
        "max_i8": graph(f"max_i8_{tag}", max_i8),
    }


def ort_sessions(p: dict, k: int, n: int) -> dict:
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    def session(
        nodes: list[Any], inits: list[Any], out_type: int
    ) -> "ort.InferenceSession":
        g = helper.make_graph(
            nodes,
            "layer",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["m", k])],
            [helper.make_tensor_value_info("y", out_type, ["m", n])],
            [numpy_helper.from_array(v, name) for name, v in inits.items()],
        )
        model = helper.make_model(
            g, opset_imports=[helper.make_opsetid("", 13)]
        )
        opts = ort.SessionOptions()
        return ort.InferenceSession(
            model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
        )

    f32 = session(
        [helper.make_node("Gemm", ["x", "w", "b"], ["y"])],
        {"w": p["w"], "b": p["b"]},
        TensorProto.FLOAT,
    )
    acc_scale = (p["qscale"] * p["out_scale"]).astype(np.float32)
    qbias = p["qbias"].astype(np.int64) + IN_ZP * p["qw"].astype(np.int64).sum(
        axis=0
    )
    i8 = session(
        [
            helper.make_node("QuantizeLinear", ["x", "s_in", "z_in"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "s_in", "z_in"], ["h"]),
            helper.make_node(
                "DequantizeLinear", ["qw", "s_w", "z_w"], ["w"], axis=1
            ),
            helper.make_node(
                "DequantizeLinear", ["qb", "s_b", "z_b"], ["b"], axis=0
            ),
            helper.make_node("Gemm", ["h", "w", "b"], ["g"]),
            helper.make_node("QuantizeLinear", ["g", "s_out", "z_out"], ["y"]),
        ],
        {
            "s_in": np.float32(IN_SCALE),
            "z_in": np.int8(IN_ZP),
            "qw": p["qw"],
            "s_w": (acc_scale / np.float32(IN_SCALE)).astype(np.float32),
            "z_w": np.zeros(n, np.int8),
            "qb": qbias.astype(np.int32),
            "s_b": acc_scale,
            "z_b": np.zeros(n, np.int32),
            "s_out": np.float32(p["out_scale"]),
            "z_out": np.int8(p["out_zp"]),
        },
        TensorProto.INT8,
    )
    return {"ort_f32": f32, "ort_i8": i8}


def check_i8(name: str, out: np.ndarray, p: dict, rows: int) -> str:
    q = quantize(p["x"][:rows], IN_SCALE, IN_ZP)
    ref = kernel_model(q, p["qw"], p["qbias"], p["qscale"], p["out_zp"], -128)
    diff = np.abs(out[:rows].astype(np.int32) - ref.astype(np.int32))
    if diff.max() > 1:
        raise SystemExit(
            f"FAIL: {name} differs from the numpy model by {diff.max()}"
        )
    return f"{(diff > 0).mean():.3%} off by one"


def main() -> None:
    mode = sys.argv[1]
    if mode == "max":
        os.environ["RIPPLE_SME_SO"] = str(Path(sys.argv[2]).resolve())
        out_path, shapes = sys.argv[3], sys.argv[4:]
    elif mode == "ort":
        out_path, shapes = sys.argv[2], sys.argv[3:]
    else:
        sys.exit(__doc__)
    if mode == "max":
        from max.driver import CPU, Buffer
        from max.engine import InferenceSession

        session = InferenceSession(devices=[CPU()])
    with open(out_path, "a") as out:
        for shape in shapes:
            m, k, n = (int(v) for v in shape.split("x"))
            p = problem(m, k, n)
            if mode == "max":
                xbuf = Buffer.from_numpy(p["x"])
                runs = {}
                for name, g in max_graphs(p, m, k, n).items():
                    model = session.load(g)
                    runs[name] = lambda model=model, xbuf=xbuf: model.execute(
                        xbuf
                    )[0]
            else:
                runs = {
                    name: lambda s=s, x=p["x"]: s.run(None, {"x": x})[0]
                    for name, s in ort_sessions(p, k, n).items()
                }
            for name, run in runs.items():
                note = ""
                if name.endswith("i8"):
                    result = run()
                    result = (
                        result
                        if isinstance(result, np.ndarray)
                        else result.to_numpy()
                    )
                    note = check_i8(name, result, p, min(m, 256))
                ms = time_ms(run)
                gops = 2 * m * k * n / ms / 1e6
                print(
                    f"{shape:>16} {name:>12}: {ms:9.3f} ms {gops:7.0f} G(FL)OP/s"
                    f"  {note}",
                    flush=True,
                )
                out.write(
                    json.dumps(
                        {
                            "m": m,
                            "k": k,
                            "n": n,
                            "variant": name,
                            "ms": ms,
                            "gops": gops,
                        }
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
