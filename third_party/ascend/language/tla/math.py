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
"""
Math helpers for TLA scalars and vector kernels.

``compensated_rstd`` is the TLA-side expansion of TileKernels
``tile_kernels/quant/rstd.py`` (``make_rstd_impl``): it re-constructs the
compensated variance ``sum_sq / hidden + eps`` with an error-free TwoSum-style
multiplication-error recovery, then refines a naive 1/sqrt estimate with a
Newton step using the high/low parts of both constants.  The maths is *not*
the plain RMSNorm formula -- it must stay faithful to ``rstd.py`` (see
``ai/operators/quant/norm_forward.md`` §2).

The declarations below dispatch to NPU-IR through the shared fragment bridge.
"""

from triton.language import core as tl

from ._npuir import call, npuir
from .core import vector

__all__ = ["compensated_rstd", "truncmod", "sqrt"]


@tl.builtin
def truncmod(a, b, _semantic=None):
    """
    Integer remainder with division truncated toward zero.

    Like TileLang's ``T.truncmod``, a nonzero remainder has the sign of ``a``:
    ``truncmod(-7, 3)`` is -1 and ``truncmod(7, -3)`` is 1, unlike Python's
    floor-based ``%``. Integer type promotion follows Triton; mixed signed
    and unsigned tensor operands are rejected. Floating-point operands,
    block tensors, and SIMD vectors are not supported.

    :param a: integer scalar tensor or Python/constexpr integer dividend
    :param b: integer scalar tensor or Python/constexpr integer divisor;
        must be nonzero. Signed minimum divided by -1 is also undefined
    :return: scalar integer ``tl.tensor`` with the promoted operand dtype
    """
    a, b = tl._unwrap_if_constexpr(a), tl._unwrap_if_constexpr(b)
    for name, value in (("a", a), ("b", b)):
        if isinstance(value, tl.tensor):
            if value.type.is_block() or not value.dtype.is_int() or value.dtype == tl.int1:
                raise TypeError(f"truncmod {name} must be a non-boolean scalar integer tensor")
        elif type(value) is not int:
            raise TypeError(f"truncmod {name} must be a scalar integer or integer tensor")
    if type(b) is int and b == 0:
        raise ValueError("truncmod divisor must be nonzero")
    a, b = _semantic.binary_op_type_checking_impl(a, b, div_or_mod=True)
    return call("math.truncmod", a, b, semantic=_semantic)


@tl.builtin
def sqrt(x, _semantic=None):
    """
    Square root of a scalar or each lane of a SIMD vector.

    Like TileLang's ``T.sqrt``, this returns an IR expression, preserves the
    input dtype, and does not implicitly convert integers to floating point.

    :param x: f32 scalar tensor, Python/constexpr float inferred as f32 by
        Triton, or f16/f32 vector register. Block tensors are not supported
    :return: scalar ``tl.tensor`` or vector register, same dtype as ``x``;
        vector results also preserve the lane count
    """
    x = tl._unwrap_if_constexpr(x)
    if type(x) in (bool, int, float):
        x = _semantic.to_tensor(x)
    elif not isinstance(x, (tl.tensor, vector)):
        raise TypeError("sqrt requires a float32 scalar or a float16/float32 vector")
    return call("math.sqrt", x, semantic=_semantic)


@npuir
def compensated_rstd(square_sum, hidden, eps, _semantic=None):
    """
    Compensated reciprocal standard deviation of ``square_sum / hidden + eps``
    (TLA expansion of ``rstd.py`` make_rstd_impl).

    :param square_sum: f32 vector register holding ``sum_h x[h]**2`` (one value
        broadcast across all lanes, e.g. from an ``ONEPT_B32`` + ``BRC_B32``
        read-back)
    :param hidden: hidden size (positive Python/constexpr scalar); used to
        build the exact ``1/hidden`` high/low split
    :param eps: epsilon (>= 2^-126, ``rstd.py`` bound)
    :return: f32 vector register with the refined rstd replicated per lane
    """
    ...
