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
        tla.store_scalar(tla.view(Out, (1,)), value)


@pytest.mark.parametrize("value,dtype", [(7, torch.float32), (2.75, torch.int32), (-7, torch.int16)])
def test_store_conversion(value, dtype):
    out = torch.empty((1,), dtype=dtype, device="npu")
    store_cast[(1,)](out, value)
    torch.testing.assert_close(out.cpu(), torch.tensor([value], dtype=dtype), rtol=0, atol=0)
