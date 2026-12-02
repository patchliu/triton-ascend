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
"""NPU-IR API integration across Triton's AST and independent MLIR contexts."""
import importlib
import inspect
import pickle
import subprocess
import sys
import textwrap

import pytest
import triton.language as tl
from triton.language.extra import tla
from triton.language.extra.tla.alloc import alloc as _alloc
from triton.language.extra.tla.simd import vmuls as _vmuls

from utils.tla_test_utils import compile_offline, lower_offline


@pytest.mark.parametrize("module", ["alloc", "aux_ops", "cube", "debug", "dma", "fill", "math", "simd", "sync", "view"])
def test_api_uses_npuir(module):
    api = importlib.import_module(f"triton.language.extra.tla.{module}")
    for name in api.__all__:
        function = getattr(api, name)
        if inspect.isfunction(function) and name not in ("assume", "truncmod", "sqrt"):
            assert tl.core.is_builtin(function)
            assert inspect.unwrap(function)._npuir_function.__module__.startswith("bishengir.tla.")
            assert "_semantic" in inspect.signature(function).parameters


@pytest.mark.parametrize("module,name", [("alloc", "alloc"), ("view", "reshape"), ("simd", "vmuls"),
                                        ("dma", "load_gm_to_l1"), ("cube", "mmad"), ("sync", "set_flag")])
def test_api_import_identity(module, name):
    api = importlib.import_module(f"triton.language.extra.tla.{module}")
    function = getattr(api, name)
    public = getattr(tla, name) if module in ("alloc", "view", "dma") else getattr(getattr(tla, module), name)
    assert public is function
    assert pickle.loads(pickle.dumps(function)) is function


@tla.jit
def _twice(value):
    return tla.abs(value) * 2


@tla.jit
def _window(buffer, offset):
    return tla.subview(buffer, (offset, ), (64, ))


@tla.jit
def _nested_kernel(X, Y, offset, n):
    with tla.scope.vector():
        storage = _alloc((128, ), tl.float32)
        window = _window(storage, offset)
        tla.load_gm_to_ub(tla.view(X, (64, )), window)
        scale = tla.cast(_twice(n), tl.float32)
        with tla.scope.simd():
            value = tla.simd.vlds(window[0])
            for _ in range(n):
                value = _vmuls(value, scale)
            tla.simd.vsts(window[0], value)
        tla.store_ub_to_gm(window, tla.view(Y, (64, )))


def test_ir_nested_helpers_and_dynamic_layout():
    module, context = compile_offline(_nested_kernel, dict(X="*fp32", Y="*fp32", offset="i32", n="i32"), {})
    text = str(lower_offline(module, context))
    assert "memref.subview" in text
    assert "scf.for" in text
    assert "ave.hir.vmuls" in text
    assert "tt.call" not in text
    assert "__tla_api_" not in text
    assert module.verify()


@tla.jit
def _unsigned_kernel(X, Y):
    with tla.scope.vector():
        buf = tla.alloc((64, ), tl.uint32)
        tla.load_gm_to_ub(tla.view(X, (64, )), buf)
        with tla.scope.simd():
            value = tla.simd.vlds(buf[0])
            shifted = tla.simd.vshrs(value, 3)
            tla.simd.vsts(buf[0], shifted)
        tla.store_ub_to_gm(buf, tla.view(Y, (64, )))


def test_ir_unsigned_buffer_roundtrip():
    module, context = compile_offline(_unsigned_kernel, dict(X="*u32", Y="*u32"), {})
    text = str(lower_offline(module, context))
    assert "ave.hir.vshrs" in text
    assert "memref<64xi32" in text
    assert "ui32" not in text
    assert module.verify()


def test_npuir_dependency_is_lazy():
    program = textwrap.dedent("""
        import importlib.abc
        import sys

        class MissingNpuir(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "bishengir":
                    raise ModuleNotFoundError("NPU-IR intentionally unavailable", name=fullname)

        sys.meta_path.insert(0, MissingNpuir())
        import triton
        import triton.language
        assert "bishengir" not in sys.modules
        try:
            from triton.language.extra import tla
            tla.alloc
        except ModuleNotFoundError as error:
            assert error.name == "bishengir"
        else:
            raise AssertionError("TLA unexpectedly loaded without its Python dependency")
    """)
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
