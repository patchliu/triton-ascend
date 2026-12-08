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
"""In-place scalar fill for contiguous UB buffers.

The first version is deliberately narrow: it broadcasts one scalar into a UB
buffer through ``hivm.hir.vbrc`` and is only enabled for element types and
layouts that have been reviewed against the backend.  Unsupported spaces are
rejected with the portable alternative instead of being silently lowered:

* GM  -> ``tla.fill`` a UB buffer, then ``tla.store_ub_to_gm``.
* L0C -> ``tla.cube.mmad(..., clear_accum=True)``.
* L1/L0A/L0B/BT/FB -> not part of this version.

A destination must have a known zero offset and contiguous row-major strides.
Static subviews preserve their exact offset; shifted or dynamically offset
views and padded layouts are rejected by the TLA input contract.
"""

from ._npuir import npuir


@npuir
def fill(dst, value, _semantic=None):
    """Fills ``dst`` in place with one scalar value.

    Emits a single ``hivm.hir.vbrc`` with a scalar input; the scalar keeps an
    empty ``broadcast_dims`` attribute.  ``value`` is converted to the
    destination element type by the normal Triton scalar cast, and the buffer
    is not reallocated or copied.

    :param dst: UB buffer with a nonempty static shape, contiguous row-major layout and
        offset 0, as produced by :func:`tla.alloc` or a legal
        :func:`tla.reshape` of it.
    :type dst: tla.buffer
    :param value: An int32-range Python integer, or a Python float for a
        float32 destination.
    :type value: int or float
    :return: None. ``dst`` is updated in place.
    :rtype: None
    :raises ValueError: if ``dst`` is not a supported UB buffer or ``value``
        does not fit the destination element type.
    :raises TypeError: if ``dst`` is not a buffer or ``value`` is not scalar.
    """
    ...
