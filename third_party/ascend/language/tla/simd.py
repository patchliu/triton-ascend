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
"""TLA SIMD operations, lazily provided by the NPU-IR Python API."""
from inspect import isfunction

from ._bridge import bind


def _vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None):
    from bishengir import tla

    destination = ptr.buffer if isinstance(ptr, tla.BufferAccess) else ptr
    value = offsets_or_val if val is None else val
    # Preserve Triton's same-width signed/unsigned integer stores.
    if (isinstance(destination, tla.Buffer) and isinstance(value, tla.Vector) and value.dtype != destination.dtype
            and value.dtype.is_int() and destination.dtype.is_int()
            and value.dtype.primitive_bitwidth == destination.dtype.primitive_bitwidth):
        value = tla.simd.vbitcast(value, destination.dtype)
    if val is None:
        return tla.simd.vsts(ptr, value, dist=dist, mask=mask)
    return tla.simd.vsts(ptr, offsets_or_val, value, dist=dist, mask=mask)


def __getattr__(name):
    from bishengir.tla import simd

    if name == "__all__":
        return simd.__all__
    if name not in simd.__all__:
        raise AttributeError(name)
    value = getattr(simd, name)
    if isfunction(value):
        value = bind(_vsts if name == "vsts" else value)
        value.__name__ = name
    globals()[name] = value
    return value


def __dir__():
    return __getattr__("__all__")
