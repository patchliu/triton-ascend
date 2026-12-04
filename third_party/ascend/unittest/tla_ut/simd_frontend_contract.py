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
"""Exercise the NPU-IR bridge with real IR; scalar/math mocks stay independent.

The operation suites under simd/ cover every SIMD family through lowering.
These tests pin API forwarding, signedness, mode/precision, masks, literals,
return tuples, cache identity and error recovery at the mixed-library boundary.
"""
import importlib
import inspect
import pathlib
import sys
import types
import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla import core as tla_core, simd
from triton.language.extra.tla import math as math_src, aux_ops as aux_src
from triton.language.extra.tla._simd_bridge import api_hash
from utils.tla_test_utils import compile_offline, lower_offline

_TLA_DIR = pathlib.Path(tla.__file__).parent


def _vec(lanes, dtype):
    return tla_core.vector(_Handle("vec"), tla_core.vector_type(lanes, dtype))


def _triton_is_builtin(fn):
    """Call triton's own ``is_builtin`` on whichever module actually has it.

    The helper lives in ``triton.language.core`` upstream but must not be
    hard-coded, since the Ascend build can move/alias it.
    """
    for mod_name in ("triton.language.core", "triton.language"):
        probe = getattr(importlib.import_module(mod_name), "is_builtin", None)
        if callable(probe):
            return probe(fn)
    raise AssertionError("triton exposes no is_builtin(); cannot verify @builtin")


class _Handle:

    def __init__(self, ty):
        self.ty = ty


class _ScalarHandle:

    def __init__(self, op, value):
        self.op, self.value = op, value

    def __repr__(self):
        return f"{self.op}({self.value!r})"


class _ScalarBuilder:
    """Recording builder good enough for the real ``TritonSemantic``."""

    def __init__(self):
        self.calls = []

    def _make(self, op, value):
        self.calls.append((op, value))
        return _ScalarHandle(op, value)

    def get_int1(self, value):
        return self._make("get_int1", value)

    def get_int32(self, value):
        return self._make("get_int32", value)

    def get_uint32(self, value):
        return self._make("get_uint32", value)

    def get_int64(self, value):
        return self._make("get_int64", value)

    def get_fp32(self, value):
        return self._make("get_fp32", value)

    def get_float_ty(self):
        return self._make("get_float_ty", None)

    def get_fp64(self, value):
        return self._make("get_fp64", value)

    def create_sqrt(self, value):
        return self._make("create_sqrt", value)

    def get_null_value(self, _ty):
        return self._make("get_null_value", None)

    def get_int8(self, value):
        return self._make("get_int8", value)

    def create_srem(self, lhs, rhs):
        return self._make("srem", (lhs, rhs))

    def create_assume(self, cond):
        self.calls.append(("create_assume", (cond, )))

    def create_urem(self, lhs, rhs):
        return self._make("urem", (lhs, rhs))


def _scalar_semantic():
    from triton.language.semantic import TritonSemantic

    builder = _ScalarBuilder()
    return TritonSemantic(builder), builder


class _NoBuilder:
    """Invalid inputs must fail before any builder operation is reached."""

    @property
    def builder(self):
        raise AssertionError("invalid input reached the builder")


def _last(sem):
    assert sem.builder.calls, "no builder call recorded"
    return sem.builder.calls[-1]


def test_truncmod_export_and_builtin():
    assert "truncmod" in math_src.__all__
    assert _triton_is_builtin(math_src.truncmod)
    with pytest.raises(ValueError, match="Did you forget to add @triton.jit"):
        math_src.truncmod(7, 3)
    name = "tla_truncmod_export"
    spec = importlib.util.spec_from_file_location(name, _TLA_DIR / "__init__.py",
                                                  submodule_search_locations=[str(_TLA_DIR)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    try:
        spec.loader.exec_module(pkg)
        assert "truncmod" in pkg.__all__
        assert pkg.truncmod is pkg.math.truncmod
    finally:
        for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[mod]


@pytest.mark.parametrize("a,b", [(7, 3), (-7, 3), (7, -3), (-7, -3)])
def test_truncmod_literals_emit_signed_remainder(a, b):
    for args in ((a, b), (tl.constexpr(a), tl.constexpr(b))):
        sem, _ = _scalar_semantic()
        result = math_src.truncmod(*args, _semantic=sem)
        assert isinstance(result, tl.tensor) and result.type == tl.int32
        name, (lhs, rhs) = _last(sem)
        assert name == "srem"
        assert (lhs.op, lhs.value) == ("get_int32", a)
        assert (rhs.op, rhs.value) == ("get_int32", b)


@pytest.mark.parametrize("dtype,op", [(tl.int8, "srem"), (tl.int32, "srem"), (tl.int64, "srem"), (tl.uint32, "urem"),
                                      (tl.uint64, "urem")])
def test_truncmod_tensor_signedness(dtype, op):
    sem, _ = _scalar_semantic()
    a = tl.tensor(_ScalarHandle("arg", "a"), dtype)
    b = tl.tensor(_ScalarHandle("arg", "b"), dtype)
    result = math_src.truncmod(a, b, _semantic=sem)
    assert result.type == dtype
    assert _last(sem) == (op, (a.handle, b.handle))


@pytest.mark.parametrize("dtype,op,constant", [(tl.int8, "srem", "get_int8"), (tl.uint32, "urem", "get_uint32")])
def test_truncmod_literal_preserves_tensor_type(dtype, op, constant):
    sem, _ = _scalar_semantic()
    a = tl.tensor(_ScalarHandle("arg", "a"), dtype)
    result = math_src.truncmod(a, 3, _semantic=sem)
    assert result.type == dtype
    name, (lhs, rhs) = _last(sem)
    assert name == op and lhs is a.handle
    assert (rhs.op, rhs.value) == (constant, 3)


def test_truncmod_rejects_mixed_signedness():
    for lhs_ty, rhs_ty in ((tl.int32, tl.uint32), (tl.uint64, tl.int64)):
        sem, builder = _scalar_semantic()
        a = tl.tensor(_ScalarHandle("arg", "a"), lhs_ty)
        b = tl.tensor(_ScalarHandle("arg", "b"), rhs_ty)
        with pytest.raises(TypeError, match="different signedness"):
            math_src.truncmod(a, b, _semantic=sem)
        assert not builder.calls


@pytest.mark.parametrize("divisor", [0, tl.constexpr(0)])
def test_truncmod_rejects_literal_zero(divisor):
    with pytest.raises(ValueError, match="divisor must be nonzero"):
        math_src.truncmod(7, divisor, _semantic=_NoBuilder())


def test_truncmod_invalid_operands():
    values = [
        True, 1.5,
        tl.constexpr(True),
        tl.constexpr(1.0),
        tl.tensor("block", tl.block_type(tl.int32, [64])),
        tl.tensor(_ScalarHandle("arg", "i1"), tl.int1),
        tl.tensor(_ScalarHandle("arg", "f32"), tl.float32),
        _vec(64, tl.int32),
        tla_core.buffer("buf", tla_core.buffer_type((64, ), tl.int32, "ub"))
    ]
    for value in values:
        with pytest.raises(TypeError, match="truncmod a"):
            math_src.truncmod(value, 2, _semantic=_NoBuilder())
        with pytest.raises(TypeError, match="truncmod b"):
            math_src.truncmod(2, value, _semantic=_NoBuilder())


def test_sqrt_export_and_builtin():
    assert "sqrt" in math_src.__all__
    assert _triton_is_builtin(math_src.sqrt)
    with pytest.raises(ValueError, match="Did you forget to add @triton.jit"):
        math_src.sqrt(4.0)
    name = "tla_sqrt_export"
    spec = importlib.util.spec_from_file_location(name, _TLA_DIR / "__init__.py",
                                                  submodule_search_locations=[str(_TLA_DIR)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    try:
        spec.loader.exec_module(pkg)
        assert "sqrt" in pkg.__all__
        assert pkg.sqrt is pkg.math.sqrt
    finally:
        for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[mod]


@pytest.mark.parametrize("value", [4.0, tl.constexpr(4.0), -1.0, 0.0, float("inf"), float("nan")])
def test_sqrt_scalar_emits_expression(value):
    sem, builder = _scalar_semantic()
    result = math_src.sqrt(value, _semantic=sem)
    assert isinstance(result, tl.tensor) and result.type == tl.float32
    assert builder.calls[-1][0] == "create_sqrt"


def test_sqrt_runtime_scalar_and_large_literal():
    sem, builder = _scalar_semantic()
    value = tl.tensor(_ScalarHandle("arg", "x"), tl.float32)
    result = math_src.sqrt(value, _semantic=sem)
    assert result.type == value.type
    assert builder.calls[-1] == ("create_sqrt", value.handle)
    sem, builder = _scalar_semantic()
    with pytest.raises(TypeError, match="float32 scalars"):
        math_src.sqrt(1e300, _semantic=sem)
    assert not any(call[0] == "create_sqrt" for call in builder.calls)


def test_sqrt_rejects_invalid_inputs_before_builder():
    values = [
        1, True, 1 + 2j,
        tl.constexpr(1),
        tl.constexpr(True),
        tl.tensor("block", tl.block_type(tl.float32, [64])),
        tla_core.buffer("buf", tla_core.buffer_type((64, ), tl.float32, "ub"))
    ]
    values += [
        tl.tensor(_ScalarHandle("arg", "x"), dtype)
        for dtype in (tl.float16, tl.bfloat16, tl.float64, tl.int32, tl.int1)
    ]
    values += [_vec(64, dtype) for dtype in (tl.int32, tl.uint32, tl.bfloat16, tl.float64, tl.int1)]
    for value in values:
        with pytest.raises(TypeError, match="sqrt"):
            math_src.sqrt(value, _semantic=_NoBuilder())


def test_assume_export_and_builtin():
    assert "assume" in aux_src.__all__
    assert _triton_is_builtin(aux_src.assume)
    with pytest.raises(ValueError, match="Did you forget to add @triton.jit"):
        aux_src.assume(True)
    name = "tla_assume_export"
    spec = importlib.util.spec_from_file_location(name, _TLA_DIR / "__init__.py",
                                                  submodule_search_locations=[str(_TLA_DIR)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    try:
        spec.loader.exec_module(pkg)
        assert "assume" in pkg.__all__
        assert pkg.assume is pkg.aux_ops.assume
    finally:
        for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[mod]


@pytest.mark.parametrize("cond,value", [(True, True), (False, False), (tl.constexpr(True), True),
                                        (tl.constexpr(False), False)])
def test_assume_constants_emit(cond, value):
    sem, builder = _scalar_semantic()
    assert aux_src.assume(cond, _semantic=sem) is None
    assert builder.calls[0] == ("get_int1", value)
    assert len(builder.calls) == 2
    name, (handle, ) = builder.calls[-1]
    assert name == "create_assume"
    assert (handle.op, handle.value) == ("get_int1", value)


def test_assume_runtime_condition_emits_with_debug_disabled():
    sem, builder = _scalar_semantic()
    builder.options = types.SimpleNamespace(debug=False)
    cond = tl.tensor(_ScalarHandle("arg", "cond"), tl.int1)
    assert aux_src.assume(cond, _semantic=sem) is None
    assert builder.calls == [("create_assume", (cond.handle, ))]


def test_assume_invalid_inputs_never_reach_builder():
    values = [
        1, 0, 1.0, None,
        tl.constexpr(1),
        tl.constexpr(1.0),
        tl.tensor("block", tl.block_type(tl.int1, [64])),
        tl.tensor("integer", tl.int32),
        tl.tensor("float", tl.float32),
        _vec(64, tl.int1),
        tla_core.buffer("buf", tla_core.buffer_type((64, ), tl.float32, "ub"))
    ]
    for cond in values:
        with pytest.raises(TypeError, match="assume requires"):
            aux_src.assume(cond, _semantic=_NoBuilder())


@tl.core.builtin
def _invoke(case, a, b, mask, buf, _semantic=None):
    return tl.core._unwrap_if_constexpr(case)(a, b, mask, buf, _semantic)


@tla.jit
def _contract(CASE: tl.constexpr, DTYPE: tl.constexpr):
    buf = tla.alloc((512, ), DTYPE, space="ub")
    with tla.scope.simd():
        a = tla.simd.vlds(buf[0])
        b = tla.simd.vlds(buf[256])
        mask = tla.simd.pset(2048 // a.shape[0], "VL32")
        _invoke(CASE, a, b, mask, buf)


def emit(case, dtype=tl.float32):
    module, context = compile_offline(_contract, {}, {"CASE": case, "DTYPE": dtype})
    assert module.verify()
    return str(module), module, context


def test_all_exports_are_forwarded_with_signatures():
    from bishengir.tla import simd as npuir
    assert simd.__all__ == npuir.__all__
    assert set(dir(simd)) == set(simd.__all__)
    for name in simd.__all__:
        expected, actual = getattr(npuir, name), getattr(simd, name)
        if inspect.isfunction(expected):
            assert _triton_is_builtin(actual)
            parameters = inspect.signature(actual).parameters
            assert list(parameters) == [*inspect.signature(expected).parameters, "_semantic"]
            with pytest.raises(ValueError, match="Did you forget"):
                actual()
        else:
            assert actual is expected
    assert len(api_hash()) == 64


@pytest.mark.parametrize("op", ["vadd", "vsub", "vmul", "vdiv", "vmax", "vmin", "vabsdif"])
@pytest.mark.parametrize("dtype", [tl.float32, tl.int32, tl.uint32])
@pytest.mark.parametrize("mode", [simd.MODE.ZEROING, simd.MODE.MERGING])
def test_binary_mode_dtype_and_mask(op, dtype, mode):

    def case(a, b, mask, buf, sem):
        result = getattr(simd, op)(a, b, mask, mode, _semantic=sem)
        assert result.type == a.type
        simd.vsts(buf[0], result, _semantic=sem)

    if op == "vabsdif" and dtype != tl.float32:
        from triton.compiler.errors import CompilationError
        with pytest.raises(CompilationError, match="does not support"):
            emit(case, dtype)
        return
    text, _, _ = emit(case, dtype)
    assert "ave.hir.vsel" in text if mode == simd.MODE.MERGING else "ave.hir.masked_store" in text
    if dtype == tl.uint32 and op in ("vdiv", "vmax", "vmin"):
        assert {"vdiv": "cast_unsigned", "vmax": "vumax", "vmin": "vumin"}[op] in text


@pytest.mark.parametrize("dtype", [tl.int64, tl.uint64])
@pytest.mark.parametrize("value", [0, (1 << 53) + 3])
def test_exact_integer_scalar_and_zeroing(dtype, value):

    def case(a, b, mask, buf, sem):
        result = simd.vmaxs(a, value, mask=mask, _semantic=sem)
        assert result.dtype == dtype
        simd.vsts(buf[0], result, _semantic=sem)

    text, _, _ = emit(case, dtype)
    assert f"{value} : i64" in text
    assert "ave.hir.vsel" in text


@pytest.mark.parametrize("op,precision", [("vdiv", simd.PRECISION.EXACT), ("vexp", simd.PRECISION.FTZ_TRUE)])
def test_precision(op, precision):

    def case(a, b, mask, buf, sem):
        kwargs = dict(mask=mask, precision=precision, _semantic=sem)
        result = getattr(simd, op)(a, b, **kwargs) if op == "vdiv" else getattr(simd, op)(a, **kwargs)
        simd.vsts(buf[0], result, _semantic=sem)

    text, _, _ = emit(case)
    assert "vdivfhp" in text if op == "vdiv" else "vexp" in text


def test_tuple_results_dtype_and_store_compatibility():

    def case(a, b, mask, buf, sem):
        signed = simd.vbitcast(a, tl.int32, _semantic=sem)
        result, carry = simd.vaddc(signed, signed, mask, _semantic=sem)
        assert result.dtype == tl.int32 and carry.dtype == tl.int1
        assert isinstance(result, tla_core.vector)
        # Preserve Triton's same-width integer store; NPU API itself stays strict.
        simd.vsts(buf[0], result, _semantic=sem)
        simd.vaddcs(signed, signed, carry, _semantic=sem)

    _, module, context = emit(case, tl.uint32)
    lower_offline(module, context)


def test_vcvt_result_width_and_rounding():

    def case(a, b, mask, buf, sem):
        result = simd.vcvt(a, tl.float16, mask=mask, round=simd.ROUND.R, _semantic=sem)
        assert result.dtype == tl.float16 and result.shape == (128, )
        simd.vsts(buf[0], simd.vextf(result, tl.float32, _semantic=sem), _semantic=sem)

    text, _, _ = emit(case)
    assert "vector<128xf16>" in text and "ave.hir.vtruncf" in text and "<rint>" in text


@pytest.mark.parametrize("invalid", ["mask", "dtype", "mode", "precision", "scalar", "store", "unpack", "gather"])
def test_invalid_inputs_and_context_recovery(invalid):

    def case(a, b, mask, buf, sem):
        if invalid == "mask":
            simd.vadd(a, b, mask=a, _semantic=sem)
        elif invalid == "dtype":
            simd.vadd(a, simd.vbitcast(b, tl.int32, _semantic=sem), _semantic=sem)
        elif invalid == "mode":
            simd.vadd(a, b, mode="bad", _semantic=sem)
        elif invalid == "precision":
            simd.vdiv(a, b, precision="bad", _semantic=sem)
        elif invalid == "scalar":
            simd.vadds(a, True, _semantic=sem)
        elif invalid == "store":
            simd.vsts(buf[0], simd.vcvt(a, tl.float16, _semantic=sem), _semantic=sem)
        elif invalid == "unpack":
            simd.vunpack(a, tl.int32, _semantic=sem)
        else:
            simd.vgather(buf, a, _semantic=sem)

    from triton.compiler.errors import CompilationError
    with pytest.raises(CompilationError):
        emit(case)
    # A failed fragment must leave no stale insertion point or dtype context.
    emit(lambda a, b, mask, buf, sem: simd.vadd(a, b, _semantic=sem))


@pytest.mark.parametrize("op", ["vdup", "vdups"])
def test_vdup_alias_and_sqrt_math_helper(op):

    def case(a, b, mask, buf, sem):
        result = getattr(simd, op)(1.5, tl.float32, mask=mask, _semantic=sem)
        assert result.type == a.type
        root = math_src.sqrt(result, _semantic=sem)
        assert root.type == result.type
        simd.vsts(buf[0], root, _semantic=sem)

    text, _, _ = emit(case)
    assert "ave.hir.vsqrt" in text
