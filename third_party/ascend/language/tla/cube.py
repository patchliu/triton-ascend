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
"""Cube-core primitives for TLA (hivm.hir.mmadL1 / hivm.hir.mmadmxL1 / hivm.hir.mmadL0).

``mmad`` computes ``C = A x B (+C)`` with A=(M,K)/B=(K,N) in L1 and C in L0C.
Inputs may use logical 2-D shapes or physical 4-D NZ shapes. Transposition
is applied to the logical matrix dimensions represented by each L1 buffer.

``mmad_mx`` is the Ascend950PR microscaling variant: A/B are FP8/FP4 in L1,
per-32-element E8M0 scale factors live in L1, and C is an L0C accumulator.

``mmad_l0`` consumes explicit physical L0A/L0B tiles and writes L0C.
"""

from ._npuir import npuir
from enum import Enum

from ._decorator import experimental
from .dma import _is_fp8_buffer

__all__ = ["MxFormat", "mmad", "mmad_l0", "mmad_mx"]


class MxFormat(Enum):
    """Microscaling element format stored by an ``mmad_mx`` operand.

    ``E5M2`` and ``E4M3`` are the FP8 formats; ``E2M1`` selects packed FP4,
    whose L1 buffer holds two logical K values per byte.
    """
    E5M2 = "e5m2"
    E4M3 = "e4m3"
    E2M1 = "e2m1"


@experimental(when=lambda a, b, *args, **kwargs: _is_fp8_buffer(a) or _is_fp8_buffer(b), feature="FP8")
@npuir
def mmad(a, b, acc, transpose_a=False, transpose_b=False, clear_accum=False, unit_flag_ctrl=None, *,
         unit_flag_group_id=None, real_m=None, real_k=None, real_n=None, _semantic=None):
    """Multiplies L1 matrices into L0C using ``hivm.hir.mmadL1``.

    Computes ``acc = a @ b`` when ``clear_accum=True`` and adds the product to
    the existing accumulator otherwise.

    :param a: L1 left operand with logical shape ``(M, K)``, or ``(K, M)``
        when ``transpose_a=True``.
    :type a: tla.buffer
    :param b: L1 right operand with logical shape ``(K, N)``, or ``(N, K)``
        when ``transpose_b=True``, and the same element type as ``a``.
    :type b: tla.buffer
    :param acc: L0C accumulator with logical shape ``(real_m, real_n)``. Its
        element type must be a backend-supported accumulator type for ``a``
        and ``b``.
        On Ascend950, matching experimental FP8 inputs (`tl.float8e4nv`
        or `tl.float8e5`) use a float32 accumulator.
    :type acc: tla.buffer
    :param transpose_a: Compile-time native A-transpose flag. Defaults to
        ``False``. The transpose is carried by MMAD rather than a separate
        data movement, and the frontend swaps the two logical dimensions of
        ``a`` when validating the product.
    :type transpose_a: bool
    :param transpose_b: Compile-time native B-transpose flag. Defaults to
        ``False``. Like ``transpose_a`` it is carried by MMAD, and the
        frontend swaps the two logical dimensions of ``b``.
    :type transpose_b: bool
    :param clear_accum: Whether to initialize the accumulator before this
        multiplication. Defaults to ``False``; in that case ``acc`` must
        already contain valid values.
    :type clear_accum: bool
    :param unit_flag_ctrl: Compile-time UnitFlag mode, or ``None`` to leave
        the attribute unset (default). ``DISABLED`` (0),
        ``ENABLED_WITHOUT_UPDATE`` (2) and ``ENABLED_WITH_UPDATE`` (3) select
        explicit modes. Value 1 is reserved.
    :type unit_flag_ctrl: tla.UnitFlagMode, int or None
    :param unit_flag_group_id: Keyword-only compile-time signed 64-bit group
        ID, or ``None`` to leave it unset. Match the related Fixpipe protocol;
        valid hardware IDs are backend-dependent.
    :type unit_flag_group_id: int or None
    :param real_m: Actual M extent to compute, or ``None`` (default) for the
        full ``M``. Must be a positive compile-time multiple of 16 that does
        not exceed ``M``.
    :type real_m: int or None
    :param real_k: Actual K extent to compute, or ``None`` (default) for the
        full ``K``. Must be a positive compile-time multiple of 16 that does
        not exceed ``K``.
    :type real_k: int or None
    :param real_n: Actual N extent to compute, or ``None`` (default) for the
        full ``N``. Must be a positive compile-time multiple of 16 that does
        not exceed ``N``.
    :type real_n: int or None
    :return: None. The result is stored in ``acc``.
    :rtype: None

    .. note::
        Use inside ``tla.scope.cube()``. Each operand may independently use
        a logical 2-D shape or a physical 4-D NZ shape. A 4-D buffer has logical
        shape ``(shape[1] * shape[2], shape[0] * shape[3])``. After the
        transposes are applied the dimensions must satisfy ``a=(M,K)``,
        ``b=(K,N)`` and ``acc=(real_m, real_n)``. Explicit ``real_m``,
        ``real_k`` and ``real_n`` restrict the multiplication to a leading
        submatrix, and ``acc`` is a packed L0C accumulator that must match
        those actual extents exactly. Dtypes, block sizes and alignment are
        checked by the backend.

        To preserve a manually configured UnitFlag protocol, launch with
        ``unit_flag=False`` to disable automatic UnitFlag inference. Leaving
        ``unit_flag_ctrl=None`` does not explicitly disable the protocol.
    """
    ...


@npuir
def mmad_l0(a, b, acc, *, m, n, k, bias=None, clear_accum=False, disable_gemv=True, unit_flag_ctrl=None,
            _semantic=None):
    """Multiplies physical L0 tiles into L0C using A5 ``hivm.hir.mmadL0``.

    :param a: FP16 or BF16 L0A zN buffer with shape ``(k//16, m//16, 16, 16)``.
    :type a: tla.buffer
    :param b: FP16 or BF16 L0B nZ buffer with shape ``(k//16, n//16, 16, 16)``.
        Must have the same dtype as ``a``; mixed FP16/BF16 inputs are rejected.
        This differs from the physical L1 B layout used by :func:`mmad`.
    :type b: tla.buffer
    :param acc: FP32 L0C buffer with shape ``(n//16, m//16, 16, 16)``.
    :type acc: tla.buffer
    :param m: Compile-time M extent, a multiple of 16 in ``[16, 2048]``.
    :type m: int
    :param n: Compile-time N extent, a multiple of 16 in ``[16, 2048]``.
    :type n: int
    :param k: Compile-time K extent, a multiple of 16 in ``[16, 2048]``.
    :type k: int
    :param bias: Optional FP32 BT buffer of shape ``(n,)``. With bias,
        computes ``acc = a @ b + broadcast(bias)`` and replaces the old
        accumulator; ``clear_accum`` must be the compile-time value False.
    :type bias: tla.buffer or None
    :param clear_accum: Without bias, True computes ``acc = a @ b`` and
        False computes ``acc += a @ b``. A runtime scalar i1 is also accepted.
        Defaults to False; the caller must initialize acc before accumulating.
    :type clear_accum: bool or scalar tl.tensor of dtype tl.int1
    :param disable_gemv: Compile-time bool. The A5 implementation requires True.
    :type disable_gemv: bool
    :param unit_flag_ctrl: Compile-time UnitFlag mode. Only None (attribute
        absent) or ``tla.UnitFlagMode.DISABLED`` (0) is supported on A5.
    :type unit_flag_ctrl: tla.UnitFlagMode, int or None
    :return: None. The result is stored in ``acc``.
    :rtype: None

    .. note::
        Use inside ``tla.scope.cube()`` with an A5 backend that supports
        standalone MMAD L0. All buffers must have the exact physical shape
        and compact row-major strides, including size-one dimensions. Tile
        footprints must fit L0A/L0B (64 KiB each), L0C (256 KiB), and BT
        (4 KiB). A/B, acc and bias require 512, 1024 and 64 byte alignment,
        respectively. Compact subviews and nonzero offsets are supported;
        npuir must resolve the BT offset statically. Runtime L0 addresses
        and offsets are checked by the backend.

        This operation emits no copies, K loop or cross-pipe synchronization.
        Fill A/B with ``copy_l1_to_l0`` and bias with ``copy_l1_to_bt``;
        the caller owns buffer reuse and pipeline events. The CATLASS template
        owns the small-tile PIPE_M barrier. Standalone MMAD cannot share a
        function with L1 matmul/conv templates that own implicit L0 storage.
        Launch with ``unit_flag=False`` when using explicit UnitFlag settings.
    """
    ...


@npuir
def mmad_mx(a, b, scale_a, scale_b, acc, *, format_a=None, format_b=None, transpose_a=False, transpose_b=False,
            clear_accum=False, bias=None, real_m=None, real_k=None, real_n=None, _semantic=None):
    """Multiplies microscaled L1 matrices into L0C using ``hivm.hir.mmadmxL1``.

    Computes ``acc = MX(a, scale_a) @ MX(b, scale_b) (+bias)``, where each
    group of 32 logical K elements of ``a``/``b`` is scaled by one E8M0 byte.
    This is the Ascend950PR (A5) microscaling Cube instruction.

    :param a: L1 left operand. Its element type is ``tl.float8e5``,
        ``tl.float8e4nv`` or a packed 8-bit integer type. For packed FP4 the
        K axis stores two logical values per byte.
    :type a: tla.buffer
    :param b: L1 right operand with the same element type rules as ``a``.
    :type b: tla.buffer
    :param scale_a: L1 E8M0 (``int8``/``uint8``) scale buffer with logical
        shape ``(M, K // 32)``, or the equivalent 4-D zZ shape
        ``(M // 16, (K // 32 + 1) // 2, 16, 2)``.
    :type scale_a: tla.buffer
    :param scale_b: L1 E8M0 scale buffer with logical shape ``(N, K // 32)``,
        or the equivalent 4-D nN shape.
    :type scale_b: tla.buffer
    :param acc: L0C accumulator with logical shape ``(real_m, real_n)``.
    :type acc: tla.buffer
    :param format_a: Compile-time :class:`tla.MxFormat` of ``a``. Required for
        packed integer operands and inferred from FP8 element types. Defaults
        to ``None``.
    :type format_a: tla.MxFormat or None
    :param format_b: Compile-time :class:`tla.MxFormat` of ``b``, with the same
        rules as ``format_a``.
    :type format_b: tla.MxFormat or None
    :param transpose_a: Compile-time native A-transpose flag. Defaults to
        ``False``.
    :type transpose_a: bool
    :param transpose_b: Compile-time native B-transpose flag. Defaults to
        ``False``.
    :type transpose_b: bool
    :param clear_accum: Whether to initialize the accumulator before this
        multiplication. Defaults to ``False``.
    :type clear_accum: bool
    :param bias: Optional L1 per-channel bias with logical shape ``(N,)``,
        ``(1, N)`` or a 4-D zN shape. Defaults to ``None``.
    :type bias: tla.buffer or None
    :param real_m: Actual M extent, or ``None`` (default) for the full ``M``.
    :type real_m: int or None
    :param real_k: Actual reduction extent along the operands' K axis, or
        ``None`` (default) for the full extent. For packed FP4 this is the
        stored byte count (half the logical ``K``).
    :type real_k: int or None
    :param real_n: Actual N extent, or ``None`` (default) for the full ``N``.
    :type real_n: int or None
    :return: None. The result is stored in ``acc``.
    :rtype: None

    .. note::
        Use inside ``tla.scope.cube()``. Load scales with
        :func:`tla.load_gm_to_l1_mx_scale` so the backend emits the MX scale
        DMA instead of an ND-to-NZ conversion. FP4 requires both operands to
        use ``MxFormat.E2M1``; mixed FP8/FP4 is not supported by the backend.
        ``acc`` must match the actual ``(real_m, real_n)`` extents exactly.
    """
    ...
