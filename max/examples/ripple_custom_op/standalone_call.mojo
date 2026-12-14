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


@extern("ripple_add_one")
def ripple_add_one(
    out_ptr: MutPointer[Float32, _],
    in_ptr: ImmPointer[Float32, _],
    n: Int,
) abi(.c):
    ...


def main():
    comptime n = 37
    var a = List[Float32](length=n, fill_with=lambda i: Float32(i))
    var b = List[Float32](length=n, fill=0)
    ripple_add_one(b.unsafe_ptr(), a.unsafe_ptr(), n)
    var ok = True
    for i in range(n):
        if b[i] != a[i] + 1:
            ok = False
    print("b[0..3] =", b[0], b[1], b[2], b[3], " b[36] =", b[36])
    print("PASS" if ok else "FAIL")
