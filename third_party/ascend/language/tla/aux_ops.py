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
"""
Compiler-hint helpers for the TLA namespace.

Migrated from TLA ``cann/extension/aux_ops.py`` (SIMD VF related subset):
``annotate_multi_buffer`` is the frontend declaration consumed by the
NPU-IR multi-buffer pass (``annotation.mark {hivm.multi_buffer = N : i32}``).
"""

from ._npuir import npuir

__all__ = ["annotate_multi_buffer", "assume"]


@npuir
def assume(cond, _semantic=None):
    """
    Tell the compiler that a scalar boolean condition is true.

    Emits ``llvm.intr.assume`` as an optimization hint, not a runtime check.
    Unlike TileLang's host-checkable ``T.assume`` constraints, no launch-time
    assertion is generated. If the condition is false, behavior is undefined.

    :param cond: Python/constexpr bool or scalar ``int1`` tensor; integer,
        block tensor, and SIMD vector conditions are not supported
    :return: None
    """
    ...


@npuir
def annotate_multi_buffer(buf, versions, _semantic=None):
    """
    Declare the multi-buffer version count for one storage buffer.

    ``versions`` must be a positive int; ``1`` opts the buffer out of
    multi-buffering.  The count is attached as an annotation hint consumed by
    the NPU-IR multi-buffer pass. Only annotate core-local storage. The kernel
    must manage the rotation of any buffer shared between cores.

    :param buf: the ``tla.buffer`` to annotate
    :param versions: the version count (positive int)
    """
    ...
