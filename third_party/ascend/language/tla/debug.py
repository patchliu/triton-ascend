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
"""tla.device_print: device diagnostics.

``device_print`` emits ``hivm.hir.debug`` directly instead of ``tt.print``
(``tt.print`` only takes TT_Type operands and the pure-buffer interface set has
no scalar-extraction op): a UB/GM buffer/memref or a ``buf[i0, i1, ...]`` element
range (lowered to a 0-d subview) can be printed at the buffer stage.  Only
allowed outside ``tla.scope`` and on UB/GM-backed values.

"""

from ._npuir import npuir

__all__ = ["device_print"]


@npuir
def device_print(prefix, *args, hex=False, _semantic=None, _generator=None):
    """Print values on device; only outside ``tla.scope`` and on UB/GM values.

    Each value emits one ``hivm.hir.debug`` op; ``buf[i0, i1, ...]`` element
    ranges lower to a 0-d subview so only that element is dumped.
    """
    ...
