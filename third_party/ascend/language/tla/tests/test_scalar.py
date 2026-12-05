# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the MIT License.
"""Device coverage for Triton's scalar conversion before a shared NPU-IR op."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
from triton.language.extra import tla


@tla.jit
def store_cast(Out, value):
    with tla.scope.vector():
        tla.store_scalar(tla.view(Out, (1, )), value)


@pytest.mark.parametrize("value,dtype", [(7, torch.float32), (2.75, torch.int32), (-7, torch.int16)])
def test_store_conversion(value, dtype):
    out = torch.empty((1, ), dtype=dtype, device="npu")
    store_cast[(1, )](out, value)
    torch.testing.assert_close(out.cpu(), torch.tensor([value], dtype=dtype), rtol=0, atol=0)


@tla.jit
def same_dtype_copy(src, dst):
    with tla.scope.vector():
        value = tla.load_scalar(tla.view(src, (1, )))
        assert value.shape == ()
        tla.store_scalar(tla.view(dst, (1, )), value)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_store_conversion_same_dtype(dtype):
    src = torch.tensor([3.5], dtype=dtype, device='npu')
    dst = torch.empty_like(src)
    same_dtype_copy[(1, )](src, dst)
    torch.testing.assert_close(dst.cpu(), src.cpu(), rtol=0, atol=0)


import triton.language as tl


@tla.jit
def masked_scalar_load(src, dst, mask, offset):
    with tla.scope.vector():
        value = tl.load(src + offset, mask=mask, other=7)
        tla.store_scalar(tla.view(dst, (1, )), value)


@pytest.mark.parametrize('mask', [False, True])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_run_masked_load(mask, dtype):
    # The masked-off branch deliberately points beyond an empty allocation.
    src = torch.tensor([19] if mask else [], dtype=dtype, device='npu')
    dst = torch.empty((1, ), dtype=dtype, device='npu')
    masked_scalar_load[(1, )](src, dst, mask, 0 if mask else 4096)
    torch.testing.assert_close(dst.cpu(), torch.tensor([19 if mask else 7], dtype=dtype), rtol=0, atol=0)
