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
"""MX format, scale-layout, transpose and bias contracts in real fragments."""
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.fragment_test_utils import NativeFrontend


def nz(rows, cols):
    return cols // 16, rows // 16, 16, 16


def zz(rows, groups):
    return rows // 16, (groups + 1) // 2, 16, 2


def specifications(k=64, ta=False, tb=False, fractal=False, scale4d=True, dtype=tl.float8e5, acc=(32, 128)):
    a = (k, 32) if ta else (32, k)
    b = (128, k) if tb else (k, 128)
    shape = lambda t: nz(*t) if fractal else t
    groups = max(1, k // 32)
    return [
        tla.buffer_type(shape(a), dtype, "l1"),
        tla.buffer_type(shape(b), dtype, "l1"),
        tla.buffer_type(zz(32, groups) if scale4d else (32, groups), tl.uint8, "l1"),
        tla.buffer_type(zz(128, groups) if scale4d else (128, groups), tl.uint8, "l1"),
        tla.buffer_type(shape(acc), tl.float32, "l0c")
    ]


def emit(f, **kwargs):
    return tla.cube.mmad_mx(*f.values[:5], _semantic=f.semantic, **kwargs)


@pytest.mark.parametrize("ta,tb", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("fractal,scale4d", [(False, False), (False, True), (True, True)])
def test_fp8_shapes_transposes_and_inferred_formats(ta, tb, fractal, scale4d):
    f = NativeFrontend(*specifications(ta=ta, tb=tb, fractal=fractal, scale4d=scale4d), core="cube")
    emit(f, transpose_a=ta, transpose_b=tb, clear_accum=True)
    text = f.text()
    line = next(line for line in text.splitlines() if "hivm.hir.mmadmxL1" in line)
    assert "lhsFormat" not in line and "rhsFormat" not in line
    assert ("a_transpose" in line) == ta and ("b_transpose" in line) == tb
    for extent in (32, 64, 128):
        assert f"arith.constant {extent} : index" in text


@pytest.mark.parametrize("fmt", [tla.MxFormat.E5M2, tla.MxFormat.E4M3, tla.MxFormat.E2M1])
def test_integer_format_and_stored_k(fmt):
    stored = 32 if fmt == tla.MxFormat.E2M1 else 64
    specs = specifications(dtype=tl.int8)
    specs[0] = tla.buffer_type((32, stored), tl.int8, "l1")
    specs[1] = tla.buffer_type((stored, 128), tl.int8, "l1")
    f = NativeFrontend(*specs, core="cube")
    emit(f, format_a=fmt, format_b=fmt)
    text = f.text()
    assert "lhsFormat" in text and "rhsFormat" in text
    assert f"arith.constant {stored} : index" in text


@pytest.mark.parametrize("format,dtype,message", [(None, tl.int8, "explicit format"),
                                                  (tla.MxFormat.E4M3, tl.float8e5, "match"),
                                                  ("e5m2", tl.float8e5, "format")])
def test_invalid_format_is_rejected(format, dtype, message):
    f = NativeFrontend(*specifications(dtype=dtype), core="cube")
    before = str(f.module)
    with pytest.raises((TypeError, ValueError), match=message):
        emit(f, format_a=format, format_b=format)
    assert str(f.module) == before


def test_mixed_fp8_fp4_is_rejected():
    specs = specifications()
    specs[1] = tla.buffer_type((32, 128), tl.int8, "l1")
    f = NativeFrontend(*specs, core="cube")
    with pytest.raises(ValueError, match="mixed FP8/FP4"):
        emit(f, format_b=tla.MxFormat.E2M1)


@pytest.mark.parametrize("index", [2, 3])
@pytest.mark.parametrize("fault", ["dtype", "space", "shape"])
def test_scale_contracts(index, fault):
    specs = specifications()
    t = specs[index]
    specs[index] = tla.buffer_type((3, 1, 16, 2) if fault == "shape" else t.shape,
                                   tl.float32 if fault == "dtype" else t.element_ty,
                                   "ub" if fault == "space" else t.space)
    f = NativeFrontend(*specs, core="cube")
    before = str(f.module)
    with pytest.raises(ValueError):
        emit(f)
    assert str(f.module) == before


def test_odd_group_padding_is_only_for_fractal_scales():
    f = NativeFrontend(*specifications(k=96), core="cube")
    emit(f)
    assert "arith.constant 96 : index" in f.text()
    specs = specifications(k=96, scale4d=False)
    specs[2] = tla.buffer_type((32, 4), tl.uint8, "l1")
    f = NativeFrontend(*specs, core="cube")
    with pytest.raises(ValueError, match="scale"):
        emit(f)


@pytest.mark.parametrize("k", [16, 48])
def test_mx_reduction_group_is_required(k):
    f = NativeFrontend(*specifications(k=k), core="cube")
    with pytest.raises(ValueError, match="multiple of 32"):
        emit(f)


def test_bias_remains_an_l1_operand():
    f = NativeFrontend(*specifications(), tla.buffer_type((1, 128), tl.float32, "l1"), core="cube")
    emit(f, bias=f[5])
    ops = []
    f.module.walk(lambda op: ops.append(op) if op.get_name() == "hivm.hir.mmadmxL1" else None)
    assert len(ops) == 1 and any(ops[0].get_operand(i).id() == f[5].handle.id() for i in range(10))
    f.text()


@pytest.mark.parametrize("dtype,space", [(tl.float16, "l1"), (tl.float32, "ub")])
def test_invalid_bias_is_rejected(dtype, space):
    f = NativeFrontend(*specifications(), tla.buffer_type((1, 128), dtype, space), core="cube")
    with pytest.raises(ValueError):
        emit(f, bias=f[5])


def test_scales_cover_the_full_tile_when_accumulator_is_smaller():
    f = NativeFrontend(*specifications(acc=(16, 64)), core="cube")
    emit(f, real_m=16, real_n=64)
    assert "arith.constant 16 : index" in f.text()


@pytest.mark.parametrize("axis,bound", [("real_m", 32), ("real_k", 64), ("real_n", 128)])
def test_invalid_real_extent(axis, bound):
    f = NativeFrontend(*specifications(), core="cube")
    with pytest.raises(ValueError, match=axis):
        emit(f, **{axis: bound + 16})
