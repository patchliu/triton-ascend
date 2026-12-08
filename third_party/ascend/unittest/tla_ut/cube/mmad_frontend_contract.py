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
"""L1 MMAD layout, transpose, extent and synchronization contracts in real IR."""
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.fragment_test_utils import NativeFrontend


def nz(rows, cols):
    return cols // 16, rows // 16, 16, 16


def frontend(ta=False, tb=False, layouts=(False, False, False), dtype=tl.bfloat16, acc_shape=(32, 128), k2=64,
             extra=()):
    shapes = [(64, 32) if ta else (32, 64), (128, k2) if tb else (k2, 128), acc_shape]
    types = [
        tla.buffer_type(nz(*shape) if layout else shape, tl.float32 if i == 2 else dtype, "l0c" if i == 2 else "l1")
        for i, (shape, layout) in enumerate(zip(shapes, layouts))
    ]
    return NativeFrontend(*types, *extra, core="cube")


@pytest.mark.parametrize("ta,tb", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("layouts", [(False, False, False), (True, True, True), (True, False, True),
                                     (False, True, False)])
@pytest.mark.parametrize("dtype", [tl.float16, tl.bfloat16])
def test_transpose_and_mixed_physical_layouts(ta, tb, layouts, dtype):
    f = frontend(ta, tb, layouts, dtype)
    assert tla.cube.mmad(*f.values, transpose_a=ta, transpose_b=tb, clear_accum=True, _semantic=f.semantic) is None
    ops = []
    f.module.walk(lambda op: ops.append(op) if op.get_name() == "hivm.hir.mmadL1" else None)
    assert len(ops) == 1
    assert ops[0].get_operand(0).id() == f[0].handle.id()
    assert ops[0].get_operand(1).id() == f[1].handle.id()
    assert ops[0].get_operand(6).id() == f[2].handle.id()
    text = f.text()
    line = next(line for line in text.splitlines() if "hivm.hir.mmadL1" in line)
    assert ("a_transpose" in line) == ta and ("b_transpose" in line) == tb
    for extent in (32, 64, 128):
        assert f"arith.constant {extent} : index" in text


def test_positional_unit_flag_and_compact_extents():
    f = frontend(ta=True, acc_shape=(16, 64))
    tla.cube.mmad(*f.values, True, False, True, tla.UnitFlagMode.ENABLED_WITHOUT_UPDATE, unit_flag_group_id=3,
                  real_m=16, real_k=32, real_n=64, _semantic=f.semantic)
    text = f.text()
    assert "ENABLED_WITHOUT_UPDATE" in text and "unit_flag_group_id = 3 : i64" in text
    assert "arith.constant 16 : index" in text and "arith.constant 32 : index" in text


@pytest.mark.parametrize("axis", ["real_m", "real_k", "real_n"])
@pytest.mark.parametrize("invalid", [0, -16, 17, True, 16.0, "16", 2048])
def test_invalid_extent_is_rejected_atomically(axis, invalid):
    f = frontend()
    before = str(f.module)
    with pytest.raises(ValueError, match=axis):
        tla.cube.mmad(*f.values, **{axis: invalid}, _semantic=f.semantic)
    assert str(f.module) == before


def test_runtime_extent_is_rejected():
    f = frontend(extra=(tl.int32, ))
    with pytest.raises(ValueError, match="real_k"):
        tla.cube.mmad(*f.values[:3], real_k=f[3], _semantic=f.semantic)


@pytest.mark.parametrize("ta,tb", [(False, False), (True, False), (False, True), (True, True)])
def test_reduction_mismatch_cannot_be_hidden_by_real_k(ta, tb):
    f = frontend(ta, tb, k2=96)
    with pytest.raises(ValueError, match="reduction"):
        tla.cube.mmad(*f.values, transpose_a=ta, transpose_b=tb, real_k=16, _semantic=f.semantic)


@pytest.mark.parametrize("extent", [dict(real_m=16), dict(real_n=64)])
def test_accumulator_must_match_actual_extents(extent):
    f = frontend()
    with pytest.raises(ValueError, match="accumulator shape"):
        tla.cube.mmad(*f.values, **extent, _semantic=f.semantic)


@pytest.mark.parametrize("m", [16, 32, 64])
def test_dsa_split_reduction_reuses_the_accumulator(m):
    f = NativeFrontend(tla.buffer_type(nz(m, 512), tl.bfloat16, "l1"), tla.buffer_type(nz(128, 512), tl.bfloat16, "l1"),
                       tla.buffer_type(nz(m, 64), tl.bfloat16, "l1"), tla.buffer_type(nz(128, 64), tl.bfloat16, "l1"),
                       tla.buffer_type(nz(m, 128), tl.float32, "l0c"), core="cube")
    for a, b, clear in [(f[0], f[1], True), (f[2], f[3], False)]:
        tla.cube.mmad(a, b, f[4], transpose_b=True, clear_accum=clear, _semantic=f.semantic)
    ops = []
    f.module.walk(lambda op: ops.append(op) if op.get_name() == "hivm.hir.mmadL1" else None)
    assert len(ops) == 2
    assert all(op.get_operand(6).id() == f[4].handle.id() for op in ops)
    assert ops[0].get_operand(2).id() != ops[1].get_operand(2).id()
    f.text()
