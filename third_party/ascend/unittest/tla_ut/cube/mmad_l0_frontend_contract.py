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
"""L0 MMAD contracts using real operands and native IR verification."""
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.fragment_test_utils import NativeFrontend


def types(m=32, n=64, k=48):
    return [
        tla.buffer_type((k // 16, m // 16, 16, 16), tl.float16, "l0a"),
        tla.buffer_type((k // 16, n // 16, 16, 16), tl.float16, "l0b"),
        tla.buffer_type((n // 16, m // 16, 16, 16), tl.float32, "l0c")
    ]


def call(f, **kwargs):
    return tla.cube.mmad_l0(*f.values[:3], m=32, n=64, k=48, _semantic=f.semantic, **kwargs)


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("unit", [None, 0, tla.UnitFlagMode.DISABLED])
def test_defaults_and_disabled_unit_flag(clear, unit):
    f = NativeFrontend(*types(), core="cube")
    assert call(f, clear_accum=tl.constexpr(clear), unit_flag_ctrl=unit) is None
    text = f.text()
    assert text.count("hivm.hir.mmadL0 ") == 1 and "disable_gemv = false" not in text
    assert ("unit_flag_mode" in text) == (unit is not None)


def test_runtime_i1_survives_without_python_bool_conversion():
    f = NativeFrontend(*types(), tl.int1, core="cube")
    call(f, clear_accum=f[3])
    ops = []
    f.module.walk(lambda op: ops.append(op) if op.get_name() == "hivm.hir.mmadL0" else None)
    assert len(ops) == 1 and ops[0].get_operand(8).id() == f[3].handle.id()
    f.text()


@pytest.mark.parametrize("axis", ["m", "n", "k"])
@pytest.mark.parametrize("extent", [0, -16, 17, 2064, True, 32.0, "32", None])
def test_invalid_extent_is_rejected(axis, extent):
    f = NativeFrontend(*types(), core="cube")
    dims = dict(m=32, n=64, k=48)
    dims[axis] = extent
    before = str(f.module)
    with pytest.raises(ValueError, match=axis):
        tla.cube.mmad_l0(*f.values, **dims, _semantic=f.semantic)
    assert str(f.module) == before


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("fault", ["space", "shape", "stride", "offset"])
def test_buffer_contracts_are_checked(index, fault):
    specs = types()
    original = specs[index]
    shape = original.shape
    strides = original.strides
    offset = 0
    space = original.space
    if fault == "space": space = "l1"
    elif fault == "shape":
        shape = (shape[0] * 2, ) + shape[1:]
        strides = None
    elif fault == "stride":
        strides = (strides[0] * 2, ) + strides[1:]
    else:
        offset = 1
    specs[index] = tla.buffer_type(shape, original.element_ty, space, strides, offset)
    f = NativeFrontend(*specs, core="cube")
    before = str(f.module)
    with pytest.raises((TypeError, ValueError)):
        call(f)
    assert str(f.module) == before


@pytest.mark.parametrize("index,offset", [(0, 256), (1, 512), (2, 256), (0, None), (1, None), (2, None)])
def test_aligned_and_dynamic_offset_preserve_original_operand(index, offset):
    specs = types()
    t = specs[index]
    specs[index] = tla.buffer_type(t.shape, t.element_ty, t.space, t.strides, offset)
    f = NativeFrontend(*specs, core="cube")
    call(f)
    ops = []
    f.module.walk(lambda op: ops.append(op) if op.get_name() == "hivm.hir.mmadL0" else None)
    position = [0, 1, 5][index]
    assert ops[0].get_operand(position).id() == f[index].handle.id()
    f.text()


@pytest.mark.parametrize("m,n,k", [(2048, 16, 32), (16, 2048, 32), (512, 256, 16)])
def test_capacity_is_checked(m, n, k):
    f = NativeFrontend(*types(m, n, k), core="cube")
    with pytest.raises(ValueError, match="capacity"):
        tla.cube.mmad_l0(*f.values, m=m, n=n, k=k, _semantic=f.semantic)


@pytest.mark.parametrize("clear", [0, 1, None, "false"])
def test_clear_requires_bool_or_scalar_i1(clear):
    f = NativeFrontend(*types(), core="cube")
    with pytest.raises(TypeError):
        call(f, clear_accum=clear)


@pytest.mark.parametrize("unit", [1, 2, 3, -1, True])
def test_unsupported_unit_flag_is_rejected(unit):
    f = NativeFrontend(*types(), core="cube")
    with pytest.raises(ValueError, match="unit flags"):
        call(f, unit_flag_ctrl=unit)


@pytest.mark.parametrize("disable", [False, 0, None])
def test_gemv_must_be_disabled(disable):
    f = NativeFrontend(*types(), core="cube")
    with pytest.raises((TypeError, ValueError), match="disable_gemv"):
        call(f, disable_gemv=disable)
