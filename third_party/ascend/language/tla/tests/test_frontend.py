# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the MIT License.
"""Whole-kernel selection and the Triton launcher contract; no device needed."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from triton.language.extra import tla
from triton.language.extra.tla._npuir import Unsupported, frontend
from triton.language.extra.tla.jit import TLASTSource


def test_whole_kernel_fallback():
    source = TLASTSource.__new__(TLASTSource)
    source.fn = SimpleNamespace(arg_names=[])
    source.constants, source.signature, source.attrs = {}, {}, {}
    with patch('triton.language.extra.tla.compiler.ast_to_ttir', return_value='native') as native:
        with patch('triton.language.extra.tla._npuir.frontend', return_value=None):
            assert source.make_ir(None, None, None, None, None) == 'native'
        adapter = SimpleNamespace(build_module=lambda *args: (_ for _ in ()).throw(Unsupported()))
        with patch('triton.language.extra.tla._npuir.frontend', return_value=adapter):
            assert source.make_ir(None, None, None, None, None) == 'native'
        assert native.call_count == 2
        native.reset_mock()
        for error in (TypeError('dtype'), ValueError('verifier'), RuntimeError('compiler')):
            adapter.build_module = lambda *args: (_ for _ in ()).throw(error)
            with patch('triton.language.extra.tla._npuir.frontend', return_value=adapter):
                with pytest.raises(type(error), match=str(error)):
                    source.make_ir(None, None, None, None, None)
        native.assert_not_called()


@tla.jit
def _scalar_store(X, value):
    with tla.scope.vector():
        dst = tla.view(X, (1, ))
        tla.store_scalar(dst, tla.select(value, 3.5, 1.5))


def test_shared_ast_preserves_abi_and_scalar_conversions():
    adapter = frontend()
    if adapter is None:
        pytest.skip('NPU-IR shared frontend is not installed')
    from npuir import ir
    from npuir.tla import _frontend as shared

    assert issubclass(adapter._Body, shared._Body)
    assert 'expression' not in adapter._Body.__dict__
    assert 'induction' not in adapter._Body.__dict__
    assert 'module' not in adapter._Kernel.__dict__
    assert '_bind' not in adapter._Kernel.__dict__
    module = adapter.build_module(_scalar_store, {'X': '*fp16', 'value': 'i32'}, {},
                                  SimpleNamespace(arch='Ascend950', npuir_extra_options=()))
    with module.context:
        entry = next(iter(module.body.operations))
        assert len(entry.arguments) == 10  # workspace x2, runtime x2, grid x6
        assert ir.IntegerAttr(entry.attributes['SyncBlockLockArgIdx']).value == 0
        assert ir.IntegerAttr(entry.attributes['WorkspaceArgIdx']).value == 1
        assert module.operation.verify()
    text = str(module)
    assert 'arith.cmpi' in text and 'arith.truncf' in text
    assert 'tla_frontend' not in text


@tla.jit
def _loop_dtype(count):
    with tla.scope.vector():
        for i in tla.range(count):
            assert i.dtype == tla.int32
            with tla.scope.simd():
                tla.simd.vci(i)


def test_range_uses_bound_integer_dtype():
    adapter = frontend()
    if adapter is None:
        pytest.skip('NPU-IR shared frontend is not installed')
    module = adapter.build_module(_loop_dtype, {'count': 'i32'}, {},
                                  SimpleNamespace(arch='Ascend950', npuir_extra_options=()))
    with module.context:
        assert module.operation.verify()
