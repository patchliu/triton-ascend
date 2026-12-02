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
"""TLA aux_ops APIs supplied by NPU-IR."""
from bishengir.tla.debug import annotate_multi_buffer

from triton.language.core import builtin, _unwrap_if_constexpr
from triton.language import core as tl

from ._api import _builtin

__all__ = ["annotate_multi_buffer", "assume"]
annotate_multi_buffer = _builtin(annotate_multi_buffer, __name__)


@builtin
def assume(cond, _semantic=None):
    """
    Tell the compiler that a scalar boolean condition is true.

    Emits ``llvm.intr.assume`` as an optimization hint, not a runtime check.
    Unlike TileLang's host-checkable ``T.assume`` constraints, no launch-time
    assertion is generated. If the condition is false, behavior is undefined;
    use ``tla.device_assert`` when a runtime diagnostic is required.

    :param cond: Python/constexpr bool or scalar ``int1`` tensor; integer,
        block tensor, and SIMD vector conditions are not supported
    :return: None
    """
    cond = _unwrap_if_constexpr(cond)
    if isinstance(cond, tl.tensor):
        if cond.type.is_block() or cond.dtype != tl.int1:
            raise TypeError("assume requires a scalar int1 condition")
    elif not isinstance(cond, bool):
        raise TypeError("assume requires a bool or scalar int1 condition")
    _semantic.assume(_semantic.to_tensor(cond))
