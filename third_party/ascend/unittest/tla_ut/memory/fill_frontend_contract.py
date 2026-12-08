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
import pytest

pytest.importorskip("triton")
import triton.language as tl

import importlib
from triton.language.extra.tla import core
from utils.fragment_test_utils import NativeFrontend

fill_mod = importlib.import_module("triton.language.extra.tla.fill")


def frontend(shape=(16, ), dtype=tl.float32, space="ub", strides=None, offset=0, *values):
    return NativeFrontend(core.buffer_type(shape, dtype, space, strides, offset), *values)


@pytest.mark.parametrize("dtype,value", [
    (tl.float32, 1),
    (tl.bfloat16, 1),
    (tl.int32, 1),
    (tl.float32, 1.5),
    (tl.float32, -3),
])
def test_fill_constant_type_and_single_broadcast(dtype, value):
    f = frontend(dtype=dtype)
    assert fill_mod.fill(f[0], value, _semantic=f.semantic) is None
    ops = []
    f.module.walk(lambda op: ops.append(op) if op.get_name() == "hivm.hir.vbrc" else None)
    assert len(ops) == 1
    assert any(ops[0].get_operand(i).id() == f[0].handle.id() for i in range(2))
    assert ops[0].get_operand(0).get_type() == dtype.to_ir(f.builder)
    text = f.text()
    assert "arith.constant" in text


def test_reshape_result_is_accepted():
    from triton.language.extra import tla
    f = NativeFrontend(core.buffer_type((16, ), tl.float32, "ub"))
    dst = tla.reshape(f[0], (4, 4), _semantic=f.semantic)
    fill_mod.fill(dst, 0.0, _semantic=f.semantic)
    text = f.text()
    assert "memref.expand_shape" in text and text.count("hivm.hir.vbrc") == 1


def test_non_buffer_destination_is_rejected():
    f = frontend()
    with pytest.raises(TypeError, match="tla.buffer"):
        fill_mod.fill(object(), 1, _semantic=f.semantic)


@pytest.mark.parametrize("space", ["gm", "l1", "l0a", "l0b", "l0c", "bt", "fb"])
def test_non_ub_spaces_are_rejected(space):
    f = frontend(space=space)
    with pytest.raises(ValueError, match="only UB buffers"):
        fill_mod.fill(f[0], 1, _semantic=f.semantic)


@pytest.mark.parametrize("shape,strides,offset", [
    ((4, 4), (1, 4), 0),
    ((4, 4), (8, 1), 0),
    ((16, ), None, 3),
    ((16, ), None, None),
])
def test_offset_and_pitch_are_rejected(shape, strides, offset):
    f = frontend(shape, strides=strides, offset=offset)
    with pytest.raises(ValueError, match="contiguous row-major buffer at offset 0"):
        fill_mod.fill(f[0], 1, _semantic=f.semantic)


def test_i1_has_a_dedicated_message():
    f = frontend(dtype=tl.int1)
    with pytest.raises(ValueError, match="does not support i1"):
        fill_mod.fill(f[0], 0, _semantic=f.semantic)


@pytest.mark.parametrize("dtype", [tl.float16, tl.int8, tl.uint32, tl.float64])
def test_unverified_dtypes_are_rejected(dtype):
    f = frontend(dtype=dtype)
    with pytest.raises(ValueError, match="does not support element type"):
        fill_mod.fill(f[0], 1, _semantic=f.semantic)


@pytest.mark.parametrize("value,exc,match", [
    (True, TypeError, "got bool"),
    (2**31, ValueError, "does not fit"),
    (-(2**31) - 1, ValueError, "does not fit"),
    ("1", TypeError, "scalar number"),
    (None, TypeError, "scalar number"),
])
def test_invalid_scalars_are_rejected(value, exc, match):
    f = frontend()
    with pytest.raises(exc, match=match):
        fill_mod.fill(f[0], value, _semantic=f.semantic)


@pytest.mark.parametrize("dtype", [tl.int32, tl.bfloat16])
def test_float_value_for_non_fp32_destination_is_rejected(dtype):
    f = frontend(dtype=dtype)
    with pytest.raises(TypeError, match="pass an int instead"):
        fill_mod.fill(f[0], 1.5, _semantic=f.semantic)


def test_tensor_value_is_rejected():
    f = frontend((16, ), tl.float32, "ub", None, 0, tl.float32)
    with pytest.raises(TypeError, match="Python scalar number"):
        fill_mod.fill(f[0], f[1], _semantic=f.semantic)


def test_block_tensor_value_is_rejected():
    f = frontend((16, ), tl.float32, "ub", None, 0, tl.block_type(tl.float32, [4]))
    with pytest.raises(TypeError, match="require scalar tensors"):
        fill_mod.fill(f[0], f[1], _semantic=f.semantic)
