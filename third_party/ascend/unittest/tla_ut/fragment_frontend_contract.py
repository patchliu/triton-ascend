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
"""Contracts at the TLA/NPU-IR fragment boundary, using real native values."""
import ast
import importlib
import inspect
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path

import pytest
import triton.language as tl
from triton._C.libtriton import ir
from triton._C.libtriton.ascend import ir as ascend_ir
from triton.language.extra import tla
from triton.language.extra.tla import _npuir as bridge
from triton.language.extra.tla.builder import setup_unified_builder as setup_tla
from triton.language.extra.cann.extension.builder import setup_unified_builder as setup_cann
from triton.language.semantic import TritonSemantic
from utils.tla_test_utils import make_context, Options

MODULES = ("alloc", "aux_ops", "cube", "debug", "dma", "fill", "math", "scalar", "simd", "sync", "view")


def declarations():
    for name in MODULES:
        module = importlib.import_module(f"triton.language.extra.tla.{name}")
        for node in ast.parse(Path(module.__file__).read_text()).body:
            if isinstance(node, ast.FunctionDef) and any(
                    isinstance(d, ast.Name) and d.id == "npuir" for d in node.decorator_list):
                yield module, node, getattr(module, node.name)


DECLARATIONS = list(declarations())
FRONTEND_ADAPTERS = ("store_scalar", "select", "abs", "maximum", "minimum", "cast", "clamp", "math.truncmod",
                     "math.sqrt")


def normalized(value):
    if isinstance(value, tl.dtype):
        api, _, _ = bridge._interface("alloc")
        return api.dtype(value.name).name
    if isinstance(value, (Enum, tl.PropagateNan)):
        return value.name
    return value


@pytest.mark.parametrize("module,node,declaration", DECLARATIONS, ids=[n.name for _, n, _ in DECLARATIONS])
def test_declaration_contract(module, node, declaration):
    body = node.body[1:] if ast.get_docstring(node) else node.body
    assert len(body) == 1 and isinstance(body[0], ast.Expr) and body[0].value.value is Ellipsis
    assert ast.get_docstring(node)
    _, _, target = bridge._interface(declaration._npuir_path)
    check_signature(declaration, target)


@pytest.mark.parametrize("path", FRONTEND_ADAPTERS)
def test_frontend_adapter_signature(path):
    declaration = tla
    for name in path.split("."):
        declaration = getattr(declaration, name)
    _, _, target = bridge._interface(path)
    check_signature(declaration, target)


def check_signature(declaration, target):
    actual = [
        p for p in inspect.signature(declaration).parameters.values() if p.name not in ("_semantic", "_generator")
    ]
    expected = list(inspect.signature(target).parameters.values())
    assert [(p.name, p.kind, normalized(p.default)) for p in actual] == [(p.name, p.kind, normalized(p.default))
                                                                         for p in expected]


@pytest.mark.parametrize("name", [
    "CopyL1ToL0Params", "CopyL12BTParams", "FixpipeL0C2GMParams", "FixpipeL0C2UBParams", "FixpipeL0C2L1Params",
    "LoadGM2UBParams", "LoadGM2L1Params"
])
def test_parameter_contract(name):
    api, _, _ = bridge._interface("alloc")
    a, b = getattr(tla, name), getattr(api, name)
    assert is_dataclass(a) and is_dataclass(b)
    assert [(f.name, normalized(f.default)) for f in fields(a)] == [(f.name, normalized(f.default)) for f in fields(b)]


def test_result_tree_layout_signedness_and_input_aliasing():
    api, _, _ = bridge._interface("alloc")
    ctx = make_context()
    builder = ir.builder(ctx)
    builder.options = Options()
    native = ascend_ir.tla_builder(ctx, Options.arch)
    setup_cann(builder, native)
    setup_tla(builder, native)
    scalar_ty = tl.uint64
    buffer_ty = tla.buffer_type((8, 4), tl.uint32, "ub", (16, 2), 7)
    module = builder.create_module()
    fn = builder.get_or_insert_function(
        module, "contract",
        builder.get_function_ty([scalar_ty.to_ir(builder), buffer_ty.to_ir(builder)], []), "public", False)
    module.push_back(fn)
    builder.set_insertion_point_to_start(fn.add_entry_block())
    scalar = tl.tensor(fn.args(0), scalar_ty)
    tile = buffer_ty._unflatten_ir([fn.args(1)], 0)[0]

    def echo(x, y, again):
        assert x.handle == again.handle
        return x, y, (again, None, 7)

    x, y, nested = bridge._fragment(echo, (scalar, tile, scalar), {}, TritonSemantic(builder))
    assert x.dtype == tl.uint64 and x.handle.id() == scalar.handle.id()
    assert y.type == buffer_ty and y.handle.id() == tile.handle.id()
    assert nested[0].handle.id() == scalar.handle.id()
    assert nested[1].value is None and nested[2].value == 7
    builder.ret([])
    assert module.verify()


@pytest.mark.parametrize("text,operands,message", [
    ('module {}', [], "single IR fragment block"),
    ('"scf.execute_region"() ({ ^bb0(%x: i32): "scf.yield"() : () -> () }) : () -> ()', [], "signature"),
    ('"scf.execute_region"() ({ "unknown.operation"() : () -> () "scf.yield"() : () -> () }) : () -> ()', [],
     "Unregistered|parse"),
])
def test_importer_rejects_invalid_envelopes(text, operands, message):
    ctx = make_context()
    with pytest.raises(ValueError, match=message):
        ascend_ir.insert_ir_fragment(ascend_ir.tla_builder(ctx), text, operands)


@pytest.mark.parametrize("dtype", [tl.pointer_type(tl.float32), tl.block_type(tl.float32, [1])])
@pytest.mark.parametrize("operation", [tla.max_value, tla.infinity])
def test_dtype_arguments_reject_pointer_and_block(operation, dtype):
    from utils.fragment_test_utils import NativeFrontend
    f = NativeFrontend()
    with pytest.raises(TypeError, match="require scalar dtypes"):
        operation(dtype, _semantic=f.semantic)


def test_alloc_rejects_empty_space():
    from utils.fragment_test_utils import NativeFrontend
    f = NativeFrontend()
    with pytest.raises(ValueError):
        tla.alloc((16, ), tl.float32, space="", _semantic=f.semantic)


def test_truncmod_preserves_scalar_address_expressions_in_simd():
    from utils.fragment_test_utils import NativeFrontend
    f = NativeFrontend(tl.int32, simd=True)
    result = tla.math.truncmod(f[0], 3, _semantic=f.semantic)
    assert result.dtype == tl.int32
    assert "arith.remsi" in f.text()
