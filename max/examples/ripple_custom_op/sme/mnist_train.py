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

"""Trains a small MNIST MLP with numpy, for mnist_graph.py to run on SME.

Usage: mnist_train.py <mnist_dir> <out.npz>

<mnist_dir> holds the four standard gzipped IDX files
(train-images-idx3-ubyte.gz, ...). Run this natively on the host; it doesn't
need MAX. The output holds the weights, stored [in, out] as the SME op takes
them, and the test set.
"""

import gzip
import itertools
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt

LAYERS = [784, 256, 128, 10]


def load_idx(path: Path) -> npt.NDArray[np.uint8]:
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [
        int.from_bytes(data[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)
    ]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_split(root: Path, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    images = load_idx(root / f"{prefix}-images-idx3-ubyte.gz")
    labels = load_idx(root / f"{prefix}-labels-idx1-ubyte.gz")
    return images.reshape(len(images), -1).astype(np.float32) / 255.0, labels


def forward(params: list[np.ndarray], x: np.ndarray) -> list[np.ndarray]:
    """Returns the activations of every layer; the last one is the logits."""
    acts = [x]
    for i in range(0, len(params), 2):
        z = acts[-1] @ params[i] + params[i + 1]
        acts.append(np.maximum(z, 0) if i + 2 < len(params) else z)
    return acts


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    x_train, y_train = load_split(root, "train")
    x_test, y_test = load_split(root, "t10k")

    rng = np.random.default_rng(0)
    params: list[np.ndarray] = []
    for fan_in, fan_out in itertools.pairwise(LAYERS):
        params.append(
            rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out)).astype(
                np.float32
            )
        )
        params.append(np.zeros(fan_out, np.float32))

    lr, batch = 0.1, 128
    for epoch in range(5):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            acts = forward(params, x_train[idx])
            # Softmax cross-entropy gradient.
            p = np.exp(acts[-1] - acts[-1].max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            p[np.arange(len(idx)), y_train[idx]] -= 1
            grad = p / len(idx)
            for layer in reversed(range(len(params) // 2)):
                grad_w = acts[layer].T @ grad
                grad_b = grad.sum(axis=0)
                if layer:
                    # Propagate through the weights before updating them.
                    grad = (grad @ params[2 * layer].T) * (acts[layer] > 0)
                params[2 * layer] -= lr * grad_w
                params[2 * layer + 1] -= lr * grad_b
        logits = forward(params, x_test)[-1]
        acc = (logits.argmax(axis=1) == y_test).mean()
        print(f"epoch {epoch}: test accuracy {acc:.4f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        **{f"fc{i // 2}.weight": params[i] for i in range(0, len(params), 2)},
        **{f"fc{i // 2}.bias": params[i + 1] for i in range(0, len(params), 2)},
        x_test=x_test,
        y_test=y_test,
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
