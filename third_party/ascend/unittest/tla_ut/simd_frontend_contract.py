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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""SIMD contracts across the real typed-fragment boundary.

These checks assert native operations and values. Per-operation test_ir and
numerical tests provide broader instruction and device coverage.
"""
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.fragment_test_utils import NativeFrontend

S = tla.simd

BINARY = ("vadd", "vsub", "vmul", "vdiv", "vmax", "vmin", "vabsdif", "vexpdif")
UNARY = ("vexp", "vabs", "vneg", "vrelu", "vsqrt", "vln")


@pytest.mark.parametrize("name", BINARY)
@pytest.mark.parametrize("mode", [S.MODE.ZEROING, S.MODE.MERGING])
def test_binary_operation_and_mask(name, mode):
    f = NativeFrontend(tla.vector_type(64, tl.float32), tla.vector_type(64, tl.float32), tla.vector_type(64, tl.int1),
                       simd=True)
    result = getattr(S, name)(f[0], f[1], mask=f[2], mode=mode, _semantic=f.semantic)
    assert result.type == f[0].type
    text = f.text()
    spelling = "vabs_diff" if name == "vabsdif" else name
    assert f"ave.hir.{spelling}" in text
    # A caller predicate must remain an input, not be replaced by all-true.
    assert "ave.hir.pge" not in text
    if mode == S.MODE.MERGING:
        assert "ave.hir.vsel" in text


@pytest.mark.parametrize("name", UNARY)
@pytest.mark.parametrize("mode", [S.MODE.ZEROING, S.MODE.MERGING])
def test_unary_operation(name, mode):
    f = NativeFrontend(tla.vector_type(64, tl.float32), simd=True)
    result = getattr(S, name)(f[0], mode=mode, _semantic=f.semantic)
    assert result.type == f[0].type
    assert f"ave.hir.{name}" in f.text()


@pytest.mark.parametrize("name", ["vand", "vor", "vxor", "vshl", "vshr"])
@pytest.mark.parametrize("dtype", [tl.int32, tl.uint32])
def test_integer_operation_preserves_signedness(name, dtype):
    f = NativeFrontend(tla.vector_type(64, dtype), tla.vector_type(64, dtype), simd=True)
    result = getattr(S, name)(f[0], f[1], _semantic=f.semantic)
    assert result.dtype == dtype
    assert f"ave.hir.{name}" in f.text()


@pytest.mark.parametrize("name", ["vmula", "vmadd", "vaxpy"])
def test_accumulating_merging_keeps_the_first_operand(name):
    f = NativeFrontend(tla.vector_type(64, tl.float32),
                       tla.vector_type(64,
                                       tl.float32), tl.float32 if name == "vaxpy" else tla.vector_type(64, tl.float32),
                       tla.vector_type(64, tl.int1), simd=True)
    result = getattr(S, name)(*f.values[:3], mask=f[3], mode=S.MODE.MERGING, _semantic=f.semantic)
    selects = []
    f.module.walk(lambda op: selects.append(op) if op.get_name() == "ave.hir.vsel" else None)
    assert len(selects) == 1
    assert selects[0].get_operand(0).id() == f[3].handle.id()
    assert selects[0].get_operand(2).id() == f[0].handle.id()
    assert result.type == f[0].type
    f.text()


@pytest.mark.parametrize("name", ["vadds", "vmuls", "vmaxs", "vmins", "vlrelu"])
def test_scalar_operation(name):
    f = NativeFrontend(tla.vector_type(64, tl.float32), simd=True)
    result = getattr(S, name)(f[0], 1.5, _semantic=f.semantic)
    assert result.dtype == tl.float32
    assert f"ave.hir.{name}" in f.text()


@pytest.mark.parametrize("alias,dtype", [("f32", tl.float32), ("fp32", tl.float32), ("float32", tl.float32),
                                         ("i8", tl.int8), ("int16", tl.int16), ("u32", tl.uint32),
                                         ("bf16", tl.bfloat16)])
def test_dtype_aliases_produce_the_declared_logical_type(alias, dtype):
    f = NativeFrontend(simd=True)
    result = S.vdup(1, alias, _semantic=f.semantic)
    assert result.dtype == dtype
    assert result.shape == (256 // dtype.primitive_bitwidth * 8, )
    assert "ave.hir.broadcast" in f.text()


@pytest.mark.parametrize("name", ["vdup", "vdups"])
def test_masked_broadcast_preserves_the_supplied_mask(name):
    f = NativeFrontend(tla.vector_type(64, tl.int1), simd=True)
    result = getattr(S, name)(1.5, tl.float32, mask=f[0], _semantic=f.semantic)
    operations = []
    f.module.walk(lambda op: operations.append(op) if op.get_name() == "ave.hir.broadcast" else None)
    assert len(operations) == 1
    assert any(operations[0].get_operand(i).id() == f[0].handle.id() for i in range(2))
    assert result.shape == (64, )
    assert "ave.hir.scalar_broadcast" not in f.text()


@pytest.mark.parametrize("dtype,value,bits", [(tl.int64, 2**53 + 1, "9007199254740993"), (tl.uint64, 2**64 - 1, "-1")])
def test_exact_64bit_scalar_never_rounds_through_double(dtype, value, bits):
    f = NativeFrontend(tla.vector_type(64, dtype), simd=True)
    result = S.vmaxs(f[0], value, _semantic=f.semantic)
    assert result.dtype == dtype
    assert f"arith.constant {bits} : i64" in f.text()


def test_precision_selects_the_precise_divide():
    f = NativeFrontend(tla.vector_type(64, tl.float32), tla.vector_type(64, tl.float32), simd=True)
    S.vdiv(*f.values, precision=S.PRECISION.EXACT, _semantic=f.semantic)
    assert "ave.hir.vdivfhp" in f.text()


@pytest.mark.parametrize("dtype", [tl.float16, tl.bfloat16, tl.int32])
def test_precise_division_rejects_non_f32(dtype):
    lanes = 2048 // dtype.primitive_bitwidth
    f = NativeFrontend(tla.vector_type(lanes, dtype), tla.vector_type(lanes, dtype), simd=True)
    before = str(f.module)
    with pytest.raises((TypeError, ValueError), match="f32|float32|dtype"):
        S.vdiv(*f.values, precision=S.PRECISION.EXACT, _semantic=f.semantic)
    assert str(f.module) == before


@pytest.mark.parametrize("kwargs", [dict(precision="EXACT"), dict(mode="bad")])
def test_invalid_enum_is_rejected_without_insertion(kwargs):
    f = NativeFrontend(tla.vector_type(64, tl.float32), tla.vector_type(64, tl.float32), simd=True)
    before = str(f.module)
    with pytest.raises((TypeError, ValueError)):
        S.vdiv(*f.values, _semantic=f.semantic, **kwargs)
    assert str(f.module) == before


@pytest.mark.parametrize("type_", [tl.int32, tla.buffer_type((64, ), tl.float32), tl.block_type(tl.float32, [64])])
def test_invalid_vector_operand_is_rejected(type_):
    f = NativeFrontend(type_, simd=True)
    before = str(f.module)
    with pytest.raises((TypeError, ValueError)):
        S.vadd(f[0], f[0], _semantic=f.semantic)
    assert str(f.module) == before


def test_mask_dtype_and_operand_dtype_must_match():
    f = NativeFrontend(tla.vector_type(64, tl.float32), tla.vector_type(64, tl.int32), simd=True)
    with pytest.raises((TypeError, ValueError)):
        S.vadd(f[0], f[1], _semantic=f.semantic)
    with pytest.raises((TypeError, ValueError)):
        S.vadd(f[0], f[0], mask=f[1], _semantic=f.semantic)


@pytest.mark.parametrize("dtype", [tl.int64, tl.uint64, tl.int1, "invalid"])
def test_scalar_broadcast_rejects_unsupported_types(dtype):
    f = NativeFrontend(simd=True)
    with pytest.raises((TypeError, ValueError)):
        S.vdup(1, dtype, _semantic=f.semantic)
