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

"""int8 baseline: the quantized MNIST MLP from mnist_int8.py in ONNX Runtime.

MAX has no int8 x int8 -> int32 matmul in its graph API, so this runs the
same quantized model, with the same scales and zero points, in ONNX
Runtime, whose CPU int8 kernels use the Arm dot-product and I8MM
instructions on all cores.

    bench_onnxruntime.py export <mnist_mlp_i8.npz> <mnist_mlp_i8.onnx>
        On any host with numpy and onnx. Writes the model in QDQ form:
        QuantizeLinear / DequantizeLinear around each Gemm, which ONNX
        Runtime fuses into int8 matmuls.

    bench_onnxruntime.py run <mnist_mlp_i8.npz> <mnist_mlp_i8.onnx> <batch>...
        Where onnxruntime is installed. Checks predictions and accuracy
        against the numpy model of the SME kernel, then times one run per
        batch size.
"""

import statistics
import sys
import time

import numpy as np

LAYERS = [784, 256, 128, 10]


def cmd_export(npz: str, out: str) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    d = np.load(npz)
    inits = []

    def const(name: str, value: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(value, name))
        return name

    nodes = []
    s_in, zp_in = float(d["in.scale"]), int(d["in.zp"])
    const("in.scale", np.float32(s_in))
    const("in.zp", np.int8(zp_in))
    nodes += [
        helper.make_node("QuantizeLinear", ["x", "in.scale", "in.zp"], ["q0"]),
        helper.make_node(
            "DequantizeLinear", ["q0", "in.scale", "in.zp"], ["h0"]
        ),
    ]
    for i in range(len(LAYERS) - 1):
        qw = d[f"fc{i}.qweight"]
        # mnist_int8.py folds the input zero point into the bias; undo it.
        qbias = d[f"fc{i}.qbias"].astype(np.int64) + zp_in * qw.astype(
            np.int64
        ).sum(axis=0)
        s_out = float(d[f"fc{i}.out_scale"])
        acc_scale = d[f"fc{i}.qscale"].astype(np.float64) * s_out
        w_scale = (acc_scale / s_in).astype(np.float32)
        const(f"fc{i}.w", qw)
        const(f"fc{i}.w_scale", w_scale)
        const(f"fc{i}.w_zp", np.zeros(qw.shape[1], np.int8))
        const(f"fc{i}.b", qbias.astype(np.int32))
        const(f"fc{i}.b_scale", acc_scale.astype(np.float32))
        const(f"fc{i}.b_zp", np.zeros(qw.shape[1], np.int32))
        const(f"fc{i}.y_scale", np.float32(s_out))
        const(f"fc{i}.y_zp", np.int8(int(d[f"fc{i}.out_zp"])))
        relu = i + 2 < len(LAYERS)
        gemm_out = f"g{i}" if relu else f"r{i}"
        nodes += [
            helper.make_node(
                "DequantizeLinear",
                [f"fc{i}.w", f"fc{i}.w_scale", f"fc{i}.w_zp"],
                [f"w{i}"],
                axis=1,
            ),
            helper.make_node(
                "DequantizeLinear",
                [f"fc{i}.b", f"fc{i}.b_scale", f"fc{i}.b_zp"],
                [f"b{i}"],
                axis=0,
            ),
            helper.make_node("Gemm", [f"h{i}", f"w{i}", f"b{i}"], [gemm_out]),
        ]
        if relu:
            nodes.append(helper.make_node("Relu", [gemm_out], [f"r{i}"]))
        nodes += [
            helper.make_node(
                "QuantizeLinear",
                [f"r{i}", f"fc{i}.y_scale", f"fc{i}.y_zp"],
                [f"q{i + 1}"],
            ),
            helper.make_node(
                "DequantizeLinear",
                [f"q{i + 1}", f"fc{i}.y_scale", f"fc{i}.y_zp"],
                ["logits" if i + 2 == len(LAYERS) else f"h{i + 1}"],
            ),
        ]
        s_in, zp_in = s_out, int(d[f"fc{i}.out_zp"])
    graph = helper.make_graph(
        nodes,
        "mnist_mlp_i8",
        [
            helper.make_tensor_value_info(
                "x", TensorProto.FLOAT, ["batch", LAYERS[0]]
            )
        ],
        [
            helper.make_tensor_value_info(
                "logits", TensorProto.FLOAT, ["batch", LAYERS[-1]]
            )
        ],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)]
    )
    onnx.checker.check_model(model)
    onnx.save(model, out)
    print("wrote", out)


def cmd_run(npz: str, path: str, batches: list[int]) -> None:
    import onnxruntime as ort

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from mnist_int8 import reference

    d = dict(np.load(npz))
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.optimized_model_filepath = path + ".optimized.onnx"
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    print("optimized model written to", opts.optimized_model_filepath)

    x_test, y_test = d["x_test"], d["y_test"]
    logits = sess.run(None, {"x": x_test})[0]
    s, zp = float(d["fc2.out_scale"]), int(d["fc2.out_zp"])
    expected = (reference(d, x_test).astype(np.float32) - zp) * s
    steps = np.abs(logits - expected) / s
    agree = (logits.argmax(1) == expected.argmax(1)).mean()
    print(
        f"logits vs numpy model of the SME kernel: {(steps > 0.5).mean():.3%}"
        f" off, max {steps.max():.0f} steps; predictions agree {agree:.2%}"
    )
    print(f"test accuracy: {(logits.argmax(1) == y_test).mean():.2%}")
    for batch in batches:
        reps = -(-batch // len(x_test))
        xb = np.ascontiguousarray(np.tile(x_test, (reps, 1))[:batch])
        for _ in range(3):
            sess.run(None, {"x": xb})
        samples = []
        deadline = time.perf_counter() + 1.0
        while len(samples) < 30 or time.perf_counter() < deadline:
            start = time.perf_counter()
            sess.run(None, {"x": xb})
            samples.append(time.perf_counter() - start)
        print(f"batch {batch:6d}: {1e3 * statistics.median(samples):.3f} ms")


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "export":
        cmd_export(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 4 and sys.argv[1] == "run":
        cmd_run(
            sys.argv[2],
            sys.argv[3],
            [int(b) for b in sys.argv[4:]] or [1, 16, 128, 1024, 10000],
        )
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
