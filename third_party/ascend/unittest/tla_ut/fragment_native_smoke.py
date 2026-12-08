# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Real-IR smoke checks for the shared test builder."""
import triton.language as tl
from triton.language.extra import tla
from utils.fragment_test_utils import NativeFrontend


def test_native_simd_boundary():
    f = NativeFrontend(tla.vector_type(64, tl.float32), simd=True)
    result = tla.simd.vadd(f[0], f[0], _semantic=f.semantic)
    assert result.dtype == tl.float32
    assert "ave.hir.vadd" in f.text()


def test_native_cube_boundary():
    f = NativeFrontend(tla.buffer_type((32, 64), tl.float16, "l1"), tla.buffer_type((64, 128), tl.float16, "l1"),
                       tla.buffer_type((32, 128), tl.float32, "l0c"), core="cube")
    tla.cube.mmad(*f.values, clear_accum=True, _semantic=f.semantic)
    assert "hivm.hir.mmadL1" in f.text()
