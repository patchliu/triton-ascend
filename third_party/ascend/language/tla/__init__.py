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
"""NPU-IR TLA operations with Triton's cache and launcher."""
from importlib import import_module
import sys
from types import ModuleType
from triton.language.core import (
    bfloat16,
    dtype,
    float16,
    float32,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
    constexpr,
    program_id,
    range,
    static_assert,
    static_range,
)
from ._decorator import experimental
from .jit import TLAJITFunction


def _module(name):
    module = ModuleType(f"{__name__}.{name}")

    def resolve(attribute):
        value = getattr(import_module("npuir.tla." + ("_scope" if name == "scope" else name)), attribute)
        setattr(module, attribute, value)
        return value

    module.__getattr__ = resolve
    return module


# Keep NPU-IR optional for ordinary Triton kernels. Existing TLA module imports
# resolve to the shared implementation when first used.
for _name in ("cube", "dma", "scalar", "sync", "debug", "simd", "math"):
    globals()[_name] = sys.modules[f"{__name__}.{_name}"] = _module(_name)

sys.modules[f"{__name__}.scope"] = _module("scope")


def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(name)
    if name in ("buffer_type", "vector_type", "buffer", "vector"):
        source = import_module(__name__ + ".core")
    else:
        source = import_module("npuir.tla")
    value = getattr(source, name)
    globals()[name] = value
    return value


def jit(fn=None, **options):

    def decorate(function):
        return TLAJITFunction(function, **options)

    return decorate(fn) if fn is not None else decorate


__all__ = [
    'bfloat16', 'dtype', 'float16', 'float32', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
    'constexpr', 'program_id', 'range', 'static_assert', 'static_range', 'AddressSpace', 'L2CachePolicy', 'AtomicKind',
    'UnitFlagMode', 'FixpipeDMAMode', 'FixpipeDualDstMode', 'FixpipeSubBlock', 'FixpipePreQuantMode',
    'FixpipePreReluMode', 'LoadGM2UBParams', 'LoadGM2L1Mode', 'LoadGM2L1Params', 'CopyL12BTParams', 'CopyL1ToL0Params',
    'FixpipeL0C2GMParams', 'FixpipeL0C2L1Params', 'FixpipeL0C2UBParams', 'load_gm_to_ub', 'store_ub_to_gm',
    'load_gm_to_l1', 'load_gm_to_l1_mx_scale', 'copy_ub_to_l1', 'copy_l1_to_ub', 'copy_l1_to_bt', 'copy_l1_to_l0',
    'store_l0c_to_gm', 'copy_l0c_to_ub', 'copy_l0c_to_l1', 'set_ctrl', 'set_atomic', 'buffer', 'buffer_type', 'vector',
    'vector_type', 'alloc', 'fill', 'view', 'subview', 'reshape', 'load_scalar', 'store_scalar', 'select', 'abs',
    'maximum', 'minimum', 'cast', 'max_value', 'cdiv', 'infinity', 'clamp', 'scope', 'pipeline', 'math',
    'compensated_rstd', 'truncmod', 'sqrt', 'device_assert', 'device_print', 'annotate_multi_buffer', 'assume', 'simd',
    'cube', 'MxFormat', 'sync', 'sub_block_id', 'jit', 'experimental', 'Scalar', 'Buffer', 'Vector', 'load', 'dma',
    'scalar', 'debug'
]
