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
"""Shared scalar and fragment helpers for the NPU-IR builder."""

from functools import wraps

from bishengir import ir
from bishengir.dialects import arith


def emit(build):

    @wraps(build)
    def call(self, *args, **kwargs):
        return self._emit(build, *args, **kwargs)

    return call


def integer(value, type="i64"):
    return ir.IntegerAttr.get(ir.Type.parse(type), int(value))


def constant(type, value):
    if isinstance(type, str):
        type = ir.Type.parse(type)
    attr = (ir.IntegerAttr.get(type, int(value)) if ir.IntegerType.isinstance(type) or ir.IndexType.isinstance(type)
            else ir.FloatAttr.get(type, float(value)))
    return arith.ConstantOp(type, attr).result


def index(value):
    return value if ir.IndexType.isinstance(value.type) else arith.IndexCastOp(ir.IndexType.get(), value).result


def element_type(tag):
    return ir.Type.parse({"fp8e4nv": "f8E4M3FN", "fp8e5": "f8E5M2"}.get(tag, tag))


def vector_type(tag, lanes):
    return ir.VectorType.get([lanes], element_type(tag))
