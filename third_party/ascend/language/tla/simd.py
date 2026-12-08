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
SIMD vector-register primitives for the engram_fused_weight decode chains.

SIMD declarations dispatch to NPU-IR through the shared fragment bridge.
NPU-IR builds the AVE dialect ops (``ave.hir.*``); some interfaces compose
multiple AVE ops:

============================  ==========================================
API                           AVE op
============================  ==========================================
``vlds``                      ``ave.hir.vload``
``vsts``                      ``ave.hir.masked_store``
``pld`` / ``pst``              i1 load/store with explicit predicate density
``vgather`` / ``vld``          ``ave.hir.vgather`` (16/32-bit elements)
``vunpack``                   ``ave.hir.vextui`` / ``ave.hir.vextsi``
``vextf``                     ``ave.hir.vextf``
``vintlv``                    ``ave.hir.vintlv``
``vbitcast``                  ``vector.bitcast``
``vmul``                      ``ave.hir.vmul`` (optional mask/mode)
``vdiv``                      ``ave.hir.vdiv`` (``cast`` selects signedness)
``vmax`` / ``vmin``           ``ave.hir.vmax``/``vmin``, ``vumax``/``vumin`` if unsigned
``vmaxs``                     ``ave.hir.vmaxs`` / ``ave.hir.vumaxs``
``vexp``                      ``ave.hir.vexp``
``vabs`` / ``vneg``           ``ave.hir.vabs`` / ``ave.hir.vneg``
``vnot`` / ``vrelu``          ``ave.hir.vnot`` / ``ave.hir.vrelu``
``vsqrt``                     ``ave.hir.vsqrt``
``vabsdif`` / ``vexpdif``     ``ave.hir.vabs_diff`` / ``ave.hir.vexpdif``
``vdup`` / ``vdups``          ``ave.hir.broadcast`` (masked ``vdups``)
``vdupv``                     ``ave.hir.vector_broadcast`` (lowest/highest lane)
``ppack`` / ``punpack``        ``ave.hir.preg.pack`` / ``ave.hir.preg.unpack``
``pintlv`` / ``pdintlv``       ``ave.hir.preg.interleave`` / ``ave.hir.preg.deinterleave``
``vselr``                     ``ave.hir.vselr`` (bitwise register gather)
``vcgadd/max/min``            ``ave.hir.group_reduction`` (Ascend950 only)
============================  ==========================================

NPU-IR validates element-type support per operation because the AVE
lowering -- not the name -- decides: ``vexp`` is f16/f32 only, scalar
``vdup``/``vdups`` are 8/16/32-bit only (the 64-bit scalar wrapper drops the
predicate), ``vdupv`` additionally has a real 64-lane i64/u64 form, and
``vmaxs`` has no bf16/f8 scalar slot.  ``mode`` accepts both
``MODE.ZEROING`` and ``MODE.MERGING``.  For the accumulate/predicate family
(``vand``/``vmuls``/``vmula``/``vmadd``/``vaxpy``/``vln``) ``MERGING``
selects the op's own first vector operand for the inactive lanes with
``ave.hir.vsel`` -- for the accumulate ops that operand is ``acc``, which is
exactly CANN's dst-preserving predicate (CANN itself lowers merging to a vsel
against the destination on its V920 software-merge path).  ``vcvt`` has no
same-typed operand and rejects ``MODE.MERGING``.  ``vgather``/``vld`` and
``vunpack`` produce zero inactive results with either mode; their docstrings
describe memory-access and output-mask semantics. The other register ops
use NPU-IR's legacy same-typed ``+0`` SSA vector as the merge source: both modes read inactive lanes as zero there; use an explicit
``vsel(mask, op(...), old_value)`` when inactive lanes must keep their
previous value.  The 16/32-bit unsigned integer division software sequence
does not itself guarantee zero inactive lanes, so ``ZEROING`` appends a
masked select when a caller mask is supplied; ``MERGING``'s
select covers the same case, so the two select paths never stack.
``precision`` accepts the hardware-SFU tier (``None`` / ``PRECISION.FTZ_TRUE``)
and, for **f32 vdiv only**, the precise tiers (``PRECISION.EXACT`` /
``PRECISION.VDIV_0ULP_FTZ_TRUE``), which map onto ``ave.hir.vdivfhp``.  Plain
strings are not accepted.  ``vexp``'s FTZ-false software tier has no AVE
lowering, so it is not exposed as a ``PRECISION`` member.

The two supported decode chains (see ``TileKernels``
``quant/cast_back_asc.py`` / ``engram/engram_fused_weight_asc.py``):

- BF16: ``vlds(dist='UNPK_B16')`` -> ``vextf(f32, part='part_even')`` -> ``vmul``
- FP8 E4M3FN: ``vlds(dist='UNPK4_B8', elem=fp8e4nv)`` -> ``vextf(f32)`` -> ``vmul``
- store: ``vsts(..., dist='NORM_B32')``

Most full registers span 2048 bits; i64/u64 use 4096 bits. Conversion
result shapes follow their AVE operation contracts.  Dist/part/
NPU-IR validates pp/pge strings.
"""

from __future__ import annotations

from ._npuir import npuir

import enum

import triton.language as tl
from .core import vector

__all__ = [
    "MODE",
    "LOAD_DIST",
    "PRECISION",
    "PRED_DIST",
    "SQUEEZE_STORE",
    "CMP",
    "POS",
    "vlds",
    "pld",
    "pst",
    "vgather",
    "vgatherb",
    "vld",
    "vld2",
    "vunpack",
    "vsts",
    "vscatter",
    "vsstb",
    "vsub",
    "vor",
    "vmins",
    "vextf",
    "vintlv",
    "vdintlv",
    "vbitcast",
    "vmul",
    "vadd",
    "vadds",
    "vaddc",
    "vsubc",
    "vaddcs",
    "vsubcs",
    "vcpadd",
    "vsqz",
    "vusqz",
    "vshl",
    "vshls",
    "vshr",
    "vshrs",
    "vdiv",
    "vmax",
    "vmin",
    "vmaxs",
    "vexp",
    "vdup",
    "vdups",
    "vdupv",
    "vcvt",
    "vmula",
    "vxor",
    "vmod",
    "vsel",
    "vabs",
    "vneg",
    "vnot",
    "vrelu",
    "vsqrt",
    "vrsqrt",
    "vlrelu",
    "vprelu",
    "vexp",
    "vabsdif",
    "vexpdif",
    "vreduce",
    "vcadd",
    "vcmax",
    "vcmin",
    "vcmp",
    "vpack",
    "vreduce_min",
    "vci",
    "membar",
    "ppack",
    "punpack",
    "pintlv",
    "pdintlv",
    "vselr",
    "vcgadd",
    "vcgmax",
    "vcgmin",
]

# Precise element tags accepted by the AVE builder (ascend_ir.cc
# resolveSimdElementType).  Each tag maps to exactly one MLIR element type, so
# the frontend's declared dtype and the handle's IR type stay identical.
# ``fp8e4nv`` is the Triton spelling of the E4M3FN format (1-4-3, bias 7); the
# builder resolves it to Float8E4M3FNType.

# String spellings accepted by vbitcast()/vdup(), resolved to the canonical
# dtype names of the bundled Triton (``fp16``/``fp32``/``bf16``/``fp8e4nv``,
# ``int8``..``int64``, ``uint8``..``uint64``).  Kept as strings (not dtype
# objects) so this module does not evaluate tl.<dtype> at import time
# (extension/__init__ imports simd while triton.language is still initializing).


class MODE(str, enum.Enum):
    """Predicate mode for the SIMD register ops.

    * ``ZEROING`` (default) -> the bare masked AVE op, inactive lanes read
      as zero;
    * ``MERGING`` -> ``vsel(mask, result, merge_source)`` for the ops that
      define one::

          vand(a, b, mask, MODE.MERGING)       == vsel(mask, a & b, a)
          vmula(acc, x, y, mask, MODE.MERGING) == vsel(mask, acc + x*y, acc)

    AVE regbase value ops are pure SSA with no mutable destination, so
    ``MERGING`` cannot be CANN's native dst-preserving predicate
    ``OP_m(dst, src0, src1, mask)``.  The accumulate/predicate family
    (``vand``/``vmaxs``/``vmuls``/``vmula``/``vmadd``/``vaxpy``/``vln``) instead merges
    with the op's own first vector operand: for the accumulate ops that
    operand is ``acc``, which matches CANN's dst-preserving semantics exactly
    (CANN itself lowers merging to a vsel against the destination on its V920
    software-merge path).  ``vcvt`` changes dtype and has no same-typed
    operand, so it rejects ``MODE.MERGING``; compose
    ``vsel(mask, vcvt(...), keep)`` explicitly there. ``vgather``/``vld``
    and ``vunpack`` return zero in inactive output lanes under both modes.
    Other register ops use NPU-IR's same-typed ``+0`` merge source, so
    inactive lanes read as zero under either mode.
    """

    ZEROING = "MODE_ZEROING"
    MERGING = "MODE_MERGING"

    def __str__(self):
        return self.value


class LOAD_DIST(str, enum.Enum):
    """Load distribution of :func:`vlds` (``ave.hir.vload`` ``dist``).

    Mirrors NPU-IR load distributions one-to-one, so a member and the plain
    string of the same name are interchangeable; strings stay accepted for
    compatibility with existing kernels.  Only the members listed by a given
    interface are legal there.
    """

    NORM = "NORM"
    UNPK_B8 = "UNPK_B8"
    UNPK_B16 = "UNPK_B16"
    UNPK_B32 = "UNPK_B32"
    UNPK4_B8 = "UNPK4_B8"
    BLK = "BLK"
    BRC_B8 = "BRC_B8"
    BRC_B16 = "BRC_B16"
    BRC_B32 = "BRC_B32"
    BRC_B64 = "BRC_B64"
    DINTLV_B8 = "DINTLV_B8"
    DINTLV_B16 = "DINTLV_B16"
    DINTLV_B32 = "DINTLV_B32"
    BDINTLV = "BDINTLV"
    E2B_B16 = "E2B_B16"
    E2B_B32 = "E2B_B32"
    SPLT2CHN_B8 = "SPLT2CHN_B8"
    SPLT2CHN_B16 = "SPLT2CHN_B16"
    SPLT4CHN_B8 = "SPLT4CHN_B8"
    US_B8 = "US_B8"
    US_B16 = "US_B16"
    DS_B8 = "DS_B8"
    DS_B16 = "DS_B16"
    US = "US"
    DS = "DS"
    PK = "PK"

    def __str__(self):
        return self.value


class PRED_DIST(str, enum.Enum):
    """Distribution of :func:`pld` (``ave.hir.vload`` predicate patterns).

    Mirrors NPU-IR predicate distributions.  The names overlap with
    :class:`LOAD_DIST` but the semantics are bit-level predicate reads, not
    element distribution.
    """

    NORM = "NORM"
    US = "US"
    DS = "DS"

    def __str__(self):
        return self.value


class PRECISION(str, enum.Enum):
    """Precision / FTZ selector of :func:`vdiv`, :func:`vexp` and :func:`vsqrt`.

    Mirrors the documented ``tla.simd.PRECISION`` members.  Only members (or a
    ``tl.constexpr`` wrapping one) and ``None`` are accepted; plain strings are
    rejected.  ``None`` keeps the hardware SFU instruction.
    """

    FTZ_TRUE = "FTZ_TRUE"
    EXACT = "EXACT"
    VDIV_0ULP_FTZ_TRUE = "VDIV_0ULP_FTZ_TRUE"

    def __str__(self):
        return self.value


class SQUEEZE_STORE(str, enum.Enum):
    """Native ``squeeze_store`` selector for :func:`vsqz`.

    This is the hardware operand of the AVE squeeze instruction, mirroring the
    AscendC/TileLang ``MODE_STORED`` / ``MODE_NO_STORED`` spelling.  It is *not*
    a zeroing/merging write mode: it selects how the compacted result is
    stored.  On Ascend950 both values produce the same vector result, with the
    unused tail lanes left at zero.
    """

    STORED = "MODE_STORED"
    NO_STORED = "MODE_NO_STORED"

    def __str__(self):
        return self.value


class POS:
    """Lane selector for :func:`vdupv`.

    ``LOWEST`` duplicates lane 0, ``HIGHEST`` duplicates the last lane of the
    register.  These are single-lane broadcasts, not half-register copies.
    """

    LOWEST = "POS_LOWEST"
    HIGHEST = "POS_HIGHEST"


class CMP(enum.Enum):
    """Compare type for :func:`vcmp`."""

    EQ = "EQ"
    NE = "NE"
    GT = "GT"
    GE = "GE"
    LT = "LT"
    LE = "LE"
    UGT = "UGT"
    UGE = "UGE"
    ULT = "ULT"
    ULE = "ULE"


@npuir
def pld(ptr, offsets=None, *, width=8, dist=PRED_DIST.NORM, _semantic=None) -> vector:
    """Load a packed predicate from a contiguous byte UB buffer.

    ``width`` (8/16/32) sets the data-lane density and the returned predicate
    has 2048/width lanes. ``dist`` is a :class:`PRED_DIST` member (default
    ``PRED_DIST.NORM``); the plain string of the same name is also accepted.
    Bits are LSB-first within bytes: NORM reads bit i, US reads bit i//2,
    DS reads bit 2*i. Offsets are in bytes. Reserve 32
    readable bytes (64 for DS) at the address, aligned to 32 bytes.
    Dynamic addresses must satisfy the same bounds and alignment constraints.
    This is an unmasked load with no destination-preserving merging mode.
    """
    ...


@npuir
def pst(ptr, offsets_or_val, val=None, _semantic=None):
    """Store a predicate as LSB-first packed bits in a byte UB buffer.

    The predicate's 256/128/64 lanes determine PB8/PB16/PB32 density.
    There is no store mask or merging mode: every predicate bit is stored.
    Writes exactly 32/16/8 bytes respectively. Offsets are in bytes and
    must be 32-byte aligned. Dynamic offsets must satisfy the same bounds
    and alignment requirements as static offsets.
    """
    ...


@npuir
def vgather(ptr, index, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Gather a full register from contiguous UB using element indices.

    Supports signed/unsigned 16/32-bit integers and f16/bf16/f32 data.
    32-bit data requires 64 uint32 indices; 16-bit data requires 128 uint16
    indices. 8-bit data is not supported by this interface yet.

    ``ptr`` is a 1-D buffer or ``buf[base_offset]``; the base offset and
    indices are in elements. Active indices must be in bounds. The mask
    has one predicate lane per result lane and suppresses inactive memory
    accesses. Both modes return zero for inactive lanes, using the same
    masked gather without an extra select. Preserve old values with vsel.
    """
    ...


@npuir
def vld(ptr, index, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Indexed UB load, using :func:`vgather` and its element-index contract.

    This exposes full-register indexed loads without CANN's vector_address
    object or distribution controls. It does not update address state.
    Only 16/32-bit data is supported, using one AVE gather.
    """
    ...


@npuir
def vld2(src, dist=LOAD_DIST.DINTLV_B16, off=None, _semantic=None) -> tuple[vector, vector]:
    """Load two contiguous registers and return their even/odd lanes.

    ``dist`` is a :class:`LOAD_DIST` member (default ``LOAD_DIST.DINTLV_B16``);
    only ``DINTLV_B16`` / ``DINTLV_B32`` are legal and must match the element
    width.  The plain string of the same name is also accepted.  Loads a
    contiguous one-dimensional UB buffer.
    ``off`` is an additional element offset. The complete two-register
    range must be readable; this load has no mask or address update.
    """
    ...


@npuir
def vgatherb(base, index, mask=None, _semantic=None) -> vector:
    """Gather eight 32-byte blocks using byte offsets in index lanes 0..7.

    Initially supports int32/uint32/float32 UB data and 64 uint32 indices.
    Offsets must be four-byte aligned and active lanes must be in bounds.
    AVE expands each block into element indices for the existing gather;
    masked lanes do not access memory.
    """
    ...


@npuir
def vscatter(src, dst, index, mask=None, _semantic=None):
    """Scatter a 32-bit register to UB using uint32 element indices.

    Active indices must be in bounds and distinct. Inactive lanes do not
    write. Use membar("VST_VLD") before a dependent vector load.
    """
    ...


@npuir
def vlds(ptr, offsets=None, *, dist=LOAD_DIST.NORM, elem=None, _semantic=None) -> vector:
    """
    Vector-register load from UB (``ave.hir.vload``).

    :param ptr: ``tla.buffer`` in UB, or a subscripted element range
        ``buf[i0, i1, ...]`` whose indices become the offsets
    :param offsets: index values (int / constexpr / tensor), one per memref
        dim; omit when ``ptr`` is a subscripted buffer
    :param dist: load distribution, a :class:`LOAD_DIST` member (default
        ``LOAD_DIST.NORM``); the plain string of the same name is also
        accepted
    :param elem: result element dtype; defaults to the buffer element type.
        Use ``tl.float8e4nv`` (E4M3FN) for the packed FP8 profile.
    :return: full vector register (2048 bits, or 4096 bits for i64/u64)
    """
    ...


@npuir
def vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None, _semantic=None):
    """
    Vector-register masked store to UB (``ave.hir.masked_store``).

    :param ptr: ``tla.buffer`` in UB, or a subscripted element range
        ``buf[i0, i1, ...]`` whose indices become the offsets
    :param offsets_or_val: index values (int / constexpr / tensor), one per
        memref dim; or the vector register to store when ``ptr`` is a
        subscripted buffer
    :param val: vector register to store
    :param dist: store distribution; defaults to ``NORM_B32``
    :param mask: predicate vector; defaults to an all-true ``pge <ALL>`` mask
    """
    ...


@npuir
def vextf(src, target_dtype, mask=None, part="part_even", _semantic=None) -> vector:
    """
    Widening float conversion (``ave.hir.vextf``), e.g. bf16/f8e4m3fn -> f32.

    The result is a full F32 register: ``2048 // 32 == 64`` lanes.  The ``part``
    selector (``part_even``/``part_odd``) picks which half/quarter of the
    source register the intrinsic reads; it does not change the result width.

    :param src: source vector register
    :param target_dtype: destination element dtype (f32 for the decode chains)
    :param mask: predicate vector; defaults to an all-true mask of result width
    :param part: ``part_even`` / ``part_odd`` sub-register selector
    """
    ...


@npuir
def vintlv(src1, src2, _semantic=None):
    """
    Pairwise interleave of two vector registers (``ave.hir.vintlv``,
    ``Layout_Change::SPARSE``), returning the two result registers.
    """
    ...


@npuir
def vdintlv(src1, src2, _semantic=None):
    """
    Pairwise deinterleave of two vector registers (``ave.hir.vdintlv``,
    ``Layout_Change::SPARSE``), the inverse of :func:`vintlv`.
    """
    ...


@npuir
def vbitcast(src, dtype_str, _semantic=None) -> vector:
    """
    Bit reinterpretation of a vector register (``vector.bitcast``).

    :param dtype_str: destination element type, e.g. ``'f32'`` or ``'bf16'``
    :return: vector with ``src_lanes * src_bits / dst_bits`` lanes
    """
    ...


@npuir
def vmul(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector multiply (``ave.hir.vmul``).

    Each active lane computes ``lhs * rhs``.  Both operands must have the same
    dtype and lane count.  No broadcasting or implicit dtype conversion is
    performed.

    :param lhs: First vector register.
    :type lhs: tla.vector
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Product vector with the same dtype and lane count as the inputs.
    :rtype: tla.vector

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Integer results wrap modulo the
    element width.  The i64/u64 vector forms are not wired into this lowering
    path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    ...


@npuir
def vadd(src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector add (``ave.hir.vadd``).

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) or ``MODE.MERGING``.  MERGING
        materializes a same-typed ``+0`` merge source and selects it for the
        inactive lanes; it does not preserve ``src0``.
    """
    ...


@npuir
def vadds(src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector-scalar add (``ave.hir.vadds``).

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) or ``MODE.MERGING``
    """
    ...


@npuir
def vshl(src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector left shift (``ave.hir.vshl``).

    Each lane computes ``src0 << src1`` under the predicate.

    :param src0: Value vector register.
    :type src0: tla.vector
    :param src1: Shift-amount vector register with the same dtype and lane
        count as ``src0``.
    :type src1: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Shifted vector with the same dtype and lane count as ``src0``.
    :rtype: tla.vector

    Supported element types: i8/i16/i32 and u8/u16/u32.  The AVE shift
    lowering has no i64 path and CCE has no i64 vector-shift overload.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    ...


@npuir
def vshr(src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector right shift (``ave.hir.vshr``).

    Each lane computes ``src0 >> src1`` under the predicate.  The AVE
    ``sign`` operand selects arithmetic (signed) or logical (unsigned) right
    shift from the frontend dtype.

    :param src0: Value vector register.
    :type src0: tla.vector
    :param src1: Shift-amount vector register with the same dtype and lane
        count as ``src0``.
    :type src1: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Shifted vector with the same dtype and lane count as ``src0``.
    :rtype: tla.vector

    Supported element types: i8/i16/i32 and u8/u16/u32.  The AVE shift
    lowering has no i64 path and CCE has no i64 vector-shift overload.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    ...


@npuir
def vshls(src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise left shift by a scalar amount (``ave.hir.vshls``).

    Each lane computes ``src << scalar`` under the predicate.

    :param src: Value vector register.
    :type src: tla.vector
    :param scalar: Shift amount as a Python/``tl.constexpr`` integer or a
        scalar tensor.  The value is materialized at the vector element type.
    :type scalar: int, tl.constexpr, or scalar tl.tensor
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Shifted vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    Supported element types: i8/i16/i32 and u8/u16/u32.  Compile-time scalar
    values must fit the CCE int16 shift slot; runtime scalar tensors are not
    range-checked at compile time.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    ...


@npuir
def vshrs(src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """Right shift each lane by a scalar amount (``ave.hir.vshrs``).

    Signed i8/i16/i32 inputs use arithmetic shift; unsigned u8/u16/u32
    inputs use logical shift. The result preserves the source type.
    ``scalar`` may be a Python/constexpr integer or a scalar tensor of the
    source dtype, and its value must fit the CCE int16 shift slot.
    Runtime scalar values are not range-checked at compile time.

    ``mask=None`` enables every lane. Both ZEROING and the existing MERGING
    compatibility mode produce zero in inactive lanes; no prior destination
    value is preserved.
    """
    ...


@npuir
def vlrelu(src: vector, alpha, mask: vector = None, _semantic=None) -> vector:
    """
    Leaky ReLU with a scalar slope (``ave.hir.vlrelus``).

    Computes ``dst = src >= 0 ? src : alpha * src`` under the predicate.

    :param src: Value vector register.
    :type src: tla.vector
    :param alpha: Slope for negative lanes, as a Python/``tl.constexpr``
        number or a scalar tensor.  It is materialized at the vector element
        type.
    :type alpha: int, float, tl.constexpr, or scalar tl.tensor
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    Only f16/f32 are supported.  Inactive lanes use zeroing predication.
    """
    ...


@npuir
def vprelu(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Parametric ReLU with per-lane slopes (``ave.hir.vprelu``).

    Computes ``dst = src0 >= 0 ? src0 : src1 * src0`` under the predicate.

    :param src0: Value vector register.
    :type src0: tla.vector
    :param src1: Per-lane slope vector with the same dtype and lane count as
        ``src0``.
    :type src1: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :return: Vector with the same dtype and lane count as ``src0``.
    :rtype: tla.vector

    Only f16/f32 are supported.  Inactive lanes use zeroing predication.
    """
    ...


@npuir
def vaddc(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """
    Vector add with carry-out (``vaddc``) for i32/u32 registers.

    Returns ``(sum, carry)`` where ``sum = src0 + src1`` (modulo 2**32) and
    ``carry`` is an i1 mask holding the two's-complement carry-out of each
    lane, derived as ``sum <u src0``.  The AVE dialect has no dedicated
    ``vaddc`` op, so the result is always zeroing.
    """
    ...


@npuir
def vaddcs(src0: vector, src1: vector, carry: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """Add two full 64-lane integer registers with carry-in and carry-out.

    :param src0: full 64-lane ``int32`` or ``uint32`` register
    :param src1: register with the same dtype and lane count
    :param carry: required 64-lane predicate; ``True`` adds one to that lane
    :param mask: optional 64-lane predicate; ``None`` selects all lanes
    :return: ``(sum, carry_out)`` where
        ``sum = src0 + src1 + carry`` modulo 2**32 and ``carry_out`` is the
        unsigned carry-out
    :rtype: tuple[tla.vector, tla.vector]

    Inactive lanes return a zero sum and a false carry-out.
    """
    ...


@npuir
def vsubcs(src0: vector, src1: vector, borrow: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """Subtract two full 64-lane integer registers with borrow-in and borrow-out.

    :param src0: full 64-lane ``int32`` or ``uint32`` register
    :param src1: register with the same dtype and lane count
    :param borrow: required 64-lane predicate; ``True`` subtracts one
    :param mask: optional 64-lane predicate; ``None`` selects all lanes
    :return: ``(diff, borrow_out)`` where
        ``diff = src0 - src1 - borrow`` modulo 2**32 and ``borrow_out`` is the
        unsigned borrow-out
    :rtype: tuple[tla.vector, tla.vector]

    Inactive lanes return a zero difference and a false borrow-out.
    """
    ...


@npuir
def vcpadd(src: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """Sum adjacent source lanes and write the results to the lower half.

    For a full register with ``N`` lanes, result lane ``j < N/2`` is
    ``src[2*j] + src[2*j+1]`` for active inputs; inactive input lanes
    contribute zero.  The native op always leaves the upper half zero.

    :param src: full ``f16`` (128 lanes) or ``f32`` (64 lanes) register
    :param mask: optional predicate with one lane per source element;
        ``None`` selects all lanes
    :param mode: only ``MODE.ZEROING`` is supported; ``MODE.MERGING`` is
        rejected.  Compose ``tla.simd.vsel`` explicitly to keep values.
    :return: pair sums in the lower half; the upper half is zero
    :rtype: tla.vector
    """
    ...


@npuir
def vsqz(src: vector, mask: vector, mode: tl.constexpr = SQUEEZE_STORE.STORED, _semantic=None) -> vector:
    """Stable-compact selected source lanes into the lower result lanes.

    Active source values are copied in original order to result lanes
    ``0..count-1``, where ``count`` is the number of active mask lanes.
    Remaining lanes are zero. Supported full-register forms are:
    ``u8/i8`` 256 lanes, ``u16/i16`` 128 lanes, ``u32/i32`` 64 lanes,
    ``f16`` 128 lanes and ``f32`` 64 lanes.

    :param src: full source register to compact
    :param mask: required predicate selecting source lanes
    :param mode: native ``squeeze_store`` selector,
        ``SQUEEZE_STORE.STORED`` (default) or ``SQUEEZE_STORE.NO_STORED``.
        It is forwarded 1:1 to the hardware operand and is not a
        zeroing/merging write mode; both values leave the unused tail lanes
        zero, so the compacted result is identical.
    :return: compacted active values followed by zeros
    :rtype: tla.vector
    """
    ...


@npuir
def vusqz(mask: vector, dtype="u32", _semantic=None) -> vector:
    """Return the exclusive prefix count of an active-lane predicate.

    For result lane ``i``, the value is the number of active mask lanes with
    index smaller than ``i``. The result width follows ``dtype``:
    ``u8/i8`` uses 256 lanes, ``u16/i16`` uses 128 lanes, and ``u32/i32``
    uses 64 lanes.

    :param mask: required predicate with one lane per result element
    :param dtype: result element dtype; signed or unsigned 8/16/32-bit integer
    :return: exclusive prefix counts; signed results use the same bit pattern
    :rtype: tla.vector
    """
    ...


@npuir
def vsubc(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """
    Vector subtract with borrow-out (``vsubc``) for i32/u32 registers.

    Returns ``(diff, borrow)`` where ``diff = src0 - src1`` (modulo 2**32) and
    ``borrow`` is an i1 mask holding the two's-complement borrow-out of each
    lane, derived as ``src0 <u src1``.  The AVE dialect has no dedicated
    ``vsubc`` op, so this is composed from a masked ``ave.hir.vsub`` and an
    unsigned ``ave.hir.vcmp``; the result is always zeroing.

    Both operands must be full 64-lane ``int32`` or ``uint32`` registers with
    the same dtype.  Inactive lanes produce a zero difference and a false
    borrow.

    :param src0: Minuend vector register.
    :type src0: tla.vector
    :param src1: Subtrahend vector register with the same dtype.
    :type src1: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true mask.
    :type mask: tla.vector or None
    :return: ``(diff, borrow)`` vector pair; ``borrow`` is an i1 mask.
    :rtype: tuple[tla.vector, tla.vector]
    """
    ...


@npuir
def vdiv(src0, src1, mask=None, mode=MODE.ZEROING, precision=None, _semantic=None) -> vector:
    """
    Elementwise vector divide (``ave.hir.vdiv``).

    Unsigned integer operands select the unsigned library form through the
    op's ``cast`` attribute (``cast = #hivm.cast<cast_unsigned>``); signed and
    floating point operands keep the default signed cast.

    :param src0: dividend vector register
    :param src1: divisor vector register, same type as ``src0``
    :param mask: predicate vector; defaults to an all-true ``pge <ALL>`` mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    :param precision: ``None`` or ``PRECISION.FTZ_TRUE`` keep the hardware SFU
        instruction.  ``PRECISION.EXACT`` / ``PRECISION.VDIV_0ULP_FTZ_TRUE``
        select the real high-precision AVE op (``ave.hir.vdivfhp``, VFDivFHPOp),
        whose pinned regbase lowering is TileLang's 0ULP ``vdiv_0ulp_ftz_true``
        sequence; it is f32-only, matching TileLang, and f16 raises
        ``ValueError``.  Only ``tla.simd.PRECISION`` members are accepted (plain
        strings are rejected).  The caller mask is forwarded unchanged.  Note
        this differs from TileLang,
        where ``precision=None`` follows the global fast-math flag; TLA has no
        such flag and always emits the hardware instruction.
    :return: vector register, same type as ``src0``
    Inactive lanes are ``+0`` for both modes (there is no dst to preserve):
    ZEROING relies on the masked AVE op, MERGING explicitly selects a ``+0``
    merge source in the C++ builder.  For unsigned 16/32-bit operands with a
    caller-supplied mask, ZEROING additionally appends an explicit masked
    select because the underlying software division sequence does not zero
    inactive lanes by itself; MERGING reuses its builder-side merge select
    instead of stacking a second one.
    Supported element types: f16/f32/i16/i32/i64 (u16/u32/u64).
    """
    ...


@npuir
def vmax(src0, src1, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector maximum (``ave.hir.vmax``).

    Floating point and signed integers use ``ave.hir.vmax``; unsigned integers
    use ``ave.hir.vumax`` so the comparison is not silently signed.

    :param mask: predicate vector; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    Inactive lanes are ``+0`` for both modes: ZEROING relies on the masked AVE
    op, MERGING explicitly selects a ``+0`` merge source in the C++ builder.
    Supported element types: f16/bf16/f32/i8/i16/i32/i64 (u8/u16/u32/u64).
    """
    ...


@npuir
def vmin(src0, src1, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector minimum (``ave.hir.vmin``).

    Floating point and signed integers use ``ave.hir.vmin``; unsigned integers
    use ``ave.hir.vumin``.

    :param mask: predicate vector; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    Inactive lanes are ``+0`` for both modes: ZEROING relies on the masked AVE
    op, MERGING explicitly selects a ``+0`` merge source in the C++ builder.
    Supported element types: f16/bf16/f32/i8/i16/i32/i64 (u8/u16/u32/u64).
    """
    ...


@npuir
def vmaxs(src0, scalar, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Vector-vs-scalar maximum (``ave.hir.vmaxs`` / ``ave.hir.vumaxs``).

    The scalar operand must have exactly the vector's element type; it is
    either a constexpr number or a same-typed scalar tensor.  Constexpr
    integers are materialized with an exact integer constant (no Python double
    round-trip), so i64 values above 2**53 stay exact.  Unsigned 64-bit
    constexprs are passed as the equivalent two's-complement i64 bits, so the
    whole ``[0, 2**64)`` range is accepted (and out-of-range values raise
    ``ValueError``).

    :param scalar: constexpr number or scalar tensor, element type of ``src0``
    :param mask: predicate vector; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` appends ``vsel(mask, result, src0)`` so inactive
        lanes retain their original ``src0`` values. ZEROING leaves inactive
        lanes zero; because the 64-bit fallback ignores its mask, i64/u64 with
        an explicit mask additionally select zero.
    Supported element types: f16/f32/i8/i16/i32/i64 (u8/u16/u32/u64); the AVE
    vector-scalar contract has no bf16/f8 scalar slot.
    """
    ...


@npuir
def vexp(src, mask=None, mode=MODE.ZEROING, precision=None, _semantic=None) -> vector:
    """
    Elementwise natural exponential (``ave.hir.vexp``).

    :param mask: predicate vector; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    :param precision: ``None`` / ``PRECISION.FTZ_TRUE`` keep the hardware SFU
        instruction; any other member is rejected.  TileLang's FTZ-false tier
        (``vexp_1ulp_ftz_false``, ``exp(x/2)**2`` with a boundary select) has no
        committed AVE lowering, so it is not exposed as a ``PRECISION`` member
        rather than being accepted and rejected later.
    Inactive lanes are ``+0`` for both modes: ZEROING relies on the masked AVE
    op, MERGING explicitly selects a ``+0`` merge source in the C++ builder.
    Supported element types: f16/f32 (VFExpOp has no other lowering).
    """
    ...


@npuir
def vdup(scalar, dtype, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Masked scalar broadcast: broadcast ``scalar`` to a full register
    (``ave.hir.broadcast``, the masked ``vdups`` form).

    Register width is ``2048 // elem_bits`` lanes for the supported
    8/16/32-bit elements (a full i64 register would be 4096 bits / 64 lanes,
    but i64 is rejected below).

    :param scalar: constexpr number or scalar tensor of type ``dtype``
    :param dtype: target element dtype, ``tl.dtype`` object or a dtype name
        accepted by :func:`_resolve_element_dtype` (canonical Triton names and
        the TLA ``i8``/``i32``/``f16``/``u32`` short spellings)
    :param mask: predicate vector; defaults to an all-true mask of ``lanes``
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` emits the same op plus an ``ave.hir.vsel`` that
        merges a same-typed ``+0`` SSA vector into the inactive lanes.
        MERGING is not CANN's native dst-preserving predicate and does not keep
        the old dst/``src0`` lanes (see :class:`MODE`)
    Inactive lanes are ``+0`` for both modes: ZEROING relies on the masked AVE
    op, MERGING explicitly selects a ``+0`` merge source in the C++ builder.
    Supported element types: i8/i16/i32/bf16/f16/f32/fp8e4nv (u8/u16/u32).
    i64/u64 are rejected: the VdupsZ intrinsic is 8/16/32-bit only, and the
    64-bit library fallback (``_mlir_ciface_vdups_int64_t``) drops the
    predicate and would silently ignore a mask.
    """
    ...


@npuir
def vdups(scalar, dtype, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Masked scalar broadcast (``ave.hir.broadcast`` -> ``vdups.z``).

    Alias of :func:`vdup`: the AVE/CCE intrinsic is named ``vdups``, while the
    TileLang-facing spelling has historically been ``vdup``.  Element support,
    lane count, mask handling and mode semantics are identical to :func:`vdup`.
    """
    ...


@npuir
def vdupv(src, mask=None, pos=POS.LOWEST, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Broadcast one lane of ``src`` to the full register.

    Lowers to ``ave.hir.vector_broadcast``: ``pos=POS.LOWEST`` selects lane 0
    (``vdup.z``), ``pos=POS.HIGHEST`` selects the last lane (``vdupm.z``).
    This is a single-lane broadcast, not a half-register copy.

    :param src: source vector register
    :param mask: predicate vector; defaults to an all-true mask of ``src`` lanes
    :param pos: ``POS.LOWEST`` / ``POS.HIGHEST``
    :param mode: ``MODE.ZEROING`` emits the bare masked broadcast;
        ``MODE.MERGING`` emits it plus an ``ave.hir.vsel`` that merges a
        same-typed ``+0`` SSA vector into the inactive lanes.  MERGING is not
        CANN's native dst-preserving predicate (see :class:`MODE`)
    Supported element types: the same set as :func:`vdup` plus i64/u64.
    Unlike the masked scalar ``vdups`` path (whose 64-bit wrapper drops the
    predicate), ``vector_broadcast`` has a real 64-lane library entry
    (``_mlir_ciface_vdup_int64_t`` -> ``ave_vdup_i64``) that forwards the
    predicate and the lowest/highest selector.  i64 and u64 therefore share
    the same 64-lane ``vector<64xi64>`` / ``vector<64xi1>`` ABI; prefix,
    all-false and arbitrary masks were verified with the local simulator.
    """
    ...


@npuir
def vxor(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise bitwise XOR (``ave.hir.vxor``).

    Each active lane computes ``lhs ^ rhs`` on the raw element bit pattern.
    Both operands must have the same dtype and lane count.  No broadcasting
    or implicit dtype conversion is performed.

    :param lhs: First vector register.
    :type lhs: tla.vector
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: XOR result with the same dtype and lane count as the inputs.
    :rtype: tla.vector

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Floating-point operands are
    XORed as bit patterns, not as floating-point logical values.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    ...


@npuir
def vsub(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector subtract (``ave.hir.vsub``).

    Each active lane computes ``lhs - rhs``.  Both operands must have the same
    dtype and lane count.  No broadcasting or implicit dtype conversion is
    performed.

    :param lhs: Minuend vector register.
    :type lhs: tla.vector
    :param rhs: Subtrahend vector register with the same dtype and lane count
        as ``lhs``.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Difference vector with the same dtype and lane count as the
        inputs.
    :rtype: tla.vector

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Integer results wrap modulo the
    element width; unsigned operands use their raw two's-complement bit
    pattern.  The i64/u64 vector forms are not wired into this lowering path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes or ``lhs`` on inactive lanes.
    """
    ...


@npuir
def vabsdif(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Fused absolute difference (``ave.hir.vabs_diff``).

    Computes ``abs(lhs - rhs)`` in one instruction.  Both operands must have
    the same dtype and lane count.  This op performs no broadcasting and no
    implicit dtype conversion.

    Supported element types: f16/f32.  Full-register lane counts are 128 and
    64 respectively.  The AVE dialect also has integer absolute-difference
    intrinsics, but they are not wired into the current TLA lowering.

    :param lhs: Minuend vector register.
    :type lhs: tla.vector
    :param rhs: Subtrahend vector register with the same dtype and lane count.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as the inputs.
    :rtype: tla.vector
    """
    ...


@npuir
def vexpdif(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Fused exponential difference (``ave.hir.vexpdif``).

    Computes ``exp(lhs - rhs)`` in one instruction.  Both operands must have
    the same dtype and lane count.  This op performs no broadcasting and no
    implicit dtype conversion.

    Supported element types: f32 in the validated TLA contract.  The AVE TD,
    intrinsic lowering and CCE stub also list f16, but the f16 simulator path
    is not part of the current stable test contract.  f32 uses 64 lanes;
    f16, when used, uses 128 lanes.

    :param lhs: First vector register.
    :type lhs: tla.vector
    :param rhs: Second vector register with the same dtype and lane count.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as the inputs.
    :rtype: tla.vector

    .. note::
        ``vexpdif`` is the fused ``exp(lhs - rhs)`` instruction.  Do not
        assume it is interchangeable with ``vexp(lhs - rhs)`` for all
        precisions; the fused instruction has its own hardware rounding.
    """
    ...


@npuir
def vor(lhs, rhs, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise bitwise OR (``ave.hir.vor``).

    Each active lane computes ``lhs | rhs`` on the raw element bit pattern.
    Both operands must have the same dtype and lane count.  No broadcasting
    or implicit dtype conversion is performed.

    :param lhs: First vector register.
    :type lhs: tla.vector
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :type rhs: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: OR result with the same dtype and lane count as the inputs.
    :rtype: tla.vector

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Floating-point operands are
    ORed as bit patterns, not as floating-point logical values.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    ...


@npuir
def vand(src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise bitwise AND (``ave.hir.vand``).

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src0`` there (see :class:`MODE`)
    """
    ...


@npuir
def vmuls(src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise vector-scalar multiply (``ave.hir.vmuls``).

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src`` there (see :class:`MODE`)
    """
    ...


@npuir
def vmula(acc: vector, src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING,
          _semantic=None) -> vector:
    """
    Vector multiply-accumulate (``ave.hir.vmula``): ``acc + src0 * src1``.

    :param acc: accumulator vector register
    :param src0: first product operand
    :param src1: second product operand (same type as ``acc``)
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``acc`` there -- exactly CANN's dst-preserving
        predicate for an accumulator destination (see :class:`MODE`)
    """
    ...


@npuir
def vmadd(acc: vector, src0: vector, src1: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING,
          _semantic=None) -> vector:
    """
    Vector multiply-add (``ave.hir.vmula``): ``acc + src0 * src1``.

    TileLang-facing alias of :func:`vmula`; both lower to the same
    ``ave.hir.vmula`` meta-op, and ``MODE.MERGING`` keeps ``acc`` on the
    inactive lanes.
    """
    ...


@npuir
def vaxpy(acc: vector, src: vector, scalar, mask: vector = None, mode: tl.constexpr = MODE.ZEROING,
          _semantic=None) -> vector:
    """
    Vector AXPY (``acc + scalar * src``), composed as an unmasked
    ``vmuls`` followed by a masked ``vadd``.

    :param acc: accumulator vector register
    :param src: source vector register (same type as ``acc``)
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``acc`` there, via the merge select on the
        final ``vadd`` (see :class:`MODE`)
    """
    ...


@npuir
def vln(src: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise natural logarithm (``ave.hir.vln``) for f16/f32 registers.
    ``MODE.MERGING`` keeps ``src`` on the inactive lanes.

    :param src: source vector register
    :param mask: predicate register; defaults to an all-true mask
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src`` there (see :class:`MODE`)
    """
    ...


@npuir
def pand(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Predicate AND (``ave.hir.preg.and``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    :param mask: gating predicate; defaults to an all-true mask
    """
    ...


@npuir
def por(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Predicate OR (``ave.hir.preg.or``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    :param mask: gating predicate; defaults to an all-true mask
    """
    ...


@npuir
def pxor(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Predicate XOR (``ave.hir.preg.xor``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    :param mask: gating predicate; defaults to an all-true mask
    """
    ...


@npuir
def pnot(src: vector, mask: vector = None, _semantic=None) -> vector:
    """
    Predicate NOT (``ave.hir.preg.not``) on i1 registers.

    :param src: source predicate register
    :param mask: gating predicate; defaults to an all-true mask
    """
    ...


@npuir
def psel(src0: vector, src1: vector, mask: vector, _semantic=None) -> vector:
    """
    Predicate select (``ave.hir.vsel`` over i1 registers): per lane
    ``mask ? src0 : src1``.

    :param src0: predicate chosen where ``mask`` is true
    :param src1: predicate chosen where ``mask`` is false
    :param mask: selector predicate register
    """
    ...


@npuir
def vcmps(src: vector, scalar, mask: vector = None, op: tl.constexpr = CMP.LT, _semantic=None) -> vector:
    """
    Elementwise vector-scalar compare returning an i1 mask, composed as a
    scalar broadcast followed by ``vcmp``.

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mask: predicate register; defaults to an all-true mask
    :param op: ``CMP`` value (EQ/NE/GT/GE/LT/LE plus unsigned variants)
    """
    ...


@npuir
def tail_mask(value, width: tl.constexpr = 32, _semantic=None) -> vector:
    """
    Dynamic prefix predicate (TileLang ``update_mask``): lanes ``[0, value)``
    are true, the rest false.  Composed as ``vci(0) ULT broadcast(value)``
    over a 64-lane i32 register.

    :param value: number of leading true lanes; compile-time int or scalar
        int32 tensor
    :param width: element width of the guarded register; only 32 (the
        64-lane i32 register) is currently supported
    """
    ...


@npuir
def vmull(src0: vector, src1: vector, mask: vector = None, _semantic=None) -> tuple[vector, vector]:
    """
    Widening multiply (``ave.hir.mull``): the full-precision product
    ``src0 * src1`` returned as ``(low, high)`` halves carried in registers
    of the operand type.

    For i32 operands the 64-bit signed product is split into the low 32 and
    high 32 bits, both in i32 registers.

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mask: predicate register; defaults to an all-true mask
    """
    ...


class ROUND:
    """Rounding modes for :func:`vcvt` (hivm RoundMode spellings).

    ``R`` nearest-ties-even, ``A`` nearest-ties-away, ``F`` floor,
    ``C`` ceil, ``Z`` toward zero, ``O`` round to odd.
    """
    R = "rint"
    A = "round"
    F = "floor"
    C = "ceil"
    Z = "trunc"
    O = "odd"


class PART:
    """Sub-register selector for width-changing conversions."""
    EVEN = "part_even"
    ODD = "part_odd"
    LOWER = "lower"
    HIGHER = "higher"


class PAT:
    """Predicate patterns for :func:`pset` (``ave.hir.pge`` pattern set)."""
    ALL = "ALL"
    VL1 = "VL1"
    VL2 = "VL2"
    VL3 = "VL3"
    VL4 = "VL4"
    VL8 = "VL8"
    VL16 = "VL16"
    VL32 = "VL32"
    VL64 = "VL64"
    VL128 = "VL128"
    M3 = "M3"
    M4 = "M4"
    H = "H"
    Q = "Q"
    ALLF = "ALLF"


@npuir
def pset(elem_width: tl.constexpr, dist: tl.constexpr = PAT.ALL, _semantic=None) -> vector:
    """
    Predicate register set by pattern (``ave.hir.pge <pattern>``).

    :param elem_width: element width (8/16/32/64) of the guarded register;
        the predicate has ``2048 // elem_width`` lanes
    :param dist: :class:`PAT` pattern (or its spelling), e.g. ``PAT.ALL``,
        ``PAT.VL32``, ``PAT.H``, ``PAT.M4``, ``PAT.ALLF``
    """
    ...


@npuir
def vunpack(src: vector, target_dtype, mask=None, part=PART.EVEN, pp="pp0", signed=False, mode=MODE.ZEROING,
            _semantic=None) -> vector:
    """Widen selected integer lanes to a full register through AVE extension.

    Supports 8->16, 16->32 and 8->32 bit registers. For factor-two widening,
    EVEN/ODD selects src[0::2]/src[1::2]. For 8->32, ppN selects src[N::4]
    and part must remain EVEN. Contiguous LOWER/HIGHER halves and 32->64
    widening are not supported. ``signed`` chooses sign or zero extension
    independently of the source and result integer dtype signedness.

    The mask describes output lanes. Both modes produce zero inactive
    results; preserve an old destination with an explicit vsel. Extension
    uses an all-true source predicate, followed by a select only when an
    output mask is supplied.
    """
    ...


@npuir
def vcvt(src: vector, target_dtype, mask: vector = None, round: tl.constexpr = ROUND.R, sat: tl.constexpr = True,
         part: tl.constexpr = PART.EVEN, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Elementwise dtype conversion selected by the source/target dtypes:

    * fp -> narrower fp: ``ave.hir.vtruncf`` (lane count grows)
    * fp -> wider fp: ``ave.hir.vextf`` (lane count shrinks)
    * int -> fp: ``ave.hir.vcasti``-family (``s2f``/``u2f`` by signedness)
    * fp -> int: ``ave.hir.vcastf``-family (``f2s``/``f2u`` by signedness,
      with ``round`` and ``sat``)

    The lane count always follows ``total_bits / out_bits``.  The predicate
    granularity follows the **source** element in both directions (measured on
    Ascend950PR): ``f16 -> f32`` takes the f16 register's 128-lane ``b16``
    mask and gates the source lane each output reads, while ``f32 -> f16``
    takes the f32 register's 64-lane ``b32`` mask and gates whole lane pairs.
    Each f32 lane ``i`` pairs with the f16 lanes ``(2i, 2i+1)``: widening
    reads ``f16[2i]``/``f16[2i+1]`` into ``f32[i]`` and narrowing writes
    ``f16(x[i])`` into lane ``2i``/``2i+1``; ``part`` selects the pair element.

    :param src: source vector register
    :param target_dtype: destination element dtype
    :param mask: predicate register over the narrower element's lanes;
        defaults to an all-true mask
    :param round: :class:`ROUND` rounding mode (fp -> int and narrowing)
    :param sat: saturate on fp -> int conversion
    :param part: :class:`PART` sub-register selector for width changes
    :param mode: only ``MODE.ZEROING`` is supported.  The result dtype
        differs from every operand, so no merge source exists and
        ``MODE.MERGING`` raises; compose ``vsel(mask, vcvt(...), keep)``
        explicitly instead.
    """
    ...


@npuir
def vmins(src, scalar, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """
    Vector-scalar minimum (``ave.hir.vmins`` / ``ave.hir.vumins``).

    Each active lane computes ``min(src_lane, scalar)``.  Unsigned integer
    inputs select the unsigned AVE form; signed and floating-point inputs use
    the signed form.  No vector broadcasting or implicit dtype conversion is
    performed.

    :param src: Source vector register.
    :type src: tla.vector
    :param scalar: Scalar bound as a Python/``tl.constexpr`` number or a
        scalar tensor.  It is materialized at the vector element type.
    :type scalar: int, float, tl.constexpr, or scalar tl.tensor
    :param mask: Optional predicate with one ``i1`` lane per data lane;
        ``None`` selects an all-true mask.
    :type mask: tla.vector or None
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :type mode: tla.simd.MODE
    :return: Minimum vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    Supported element types are f16/f32, i8/i16/i32 and u8/u16/u32.  bf16,
    fp8, i64 and u64 are not supported by this vector-scalar path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve
        ``src`` or the previous destination lanes.
    """
    ...


@npuir
def vsstb(src, dst, stride, mask=None, update=False, _semantic=None):
    """
    Masked strided store of a vector to a 2-D UB buffer
    (``ave.hir.store_with_stride``).

    The source vector is written as consecutive 32-byte blocks.  Block ``k``
    starts ``k * stride`` elements after the destination start offset in
    row-major order.  The destination start is supplied by the two indices of
    a ``tla.buffer`` or a subscripted buffer access such as ``dst[row, col]``.
    This op has no return value.

    :param src: Source vector register.
    :type src: tla.vector
    :param dst: Two-dimensional UB buffer, or a subscripted buffer access
        carrying two indices.  Its element dtype must match ``src``.
    :type dst: tla.buffer or tla.buffer_access
    :param stride: Positive compile-time element stride between consecutive
        32-byte blocks.  It must be a multiple of ``32 / element_bytes``
        elements, and ``stride // (32 / element_bytes)`` must fit in 16 bits.
    :type stride: int or tl.constexpr
    :param mask: Optional predicate with one ``i1`` lane per source lane;
        ``None`` selects an all-true mask.  Inactive lanes are not written.
    :type mask: tla.vector or None
    :param update: Compile-time bool.  Only ``False`` is supported; ``True``
        raises ``NotImplementedError``.
    :type update: bool or tl.constexpr
    :return: This function has no return value.
    :rtype: None

    Supported element types are i8/i16/i32, u8/u16/u32, bf16/f16/f32,
    fp8e4nv and fp8e5.  The source and destination element dtypes must match.
    There is no predication ``mode`` parameter for this store.
    """
    ...


@npuir
def vmod(lhs, rhs, _semantic=None) -> vector:
    """
    Elementwise integer modulo (``ave.hir.vmod``) under an all-true mask.
    """
    ...


@npuir
def vsel(mask, true_val, false_val, _semantic=None) -> vector:
    """
    Bitwise select (``ave.hir.vsel``): ``mask ? true_val : false_val``.
    """
    ...


@npuir
def vabs(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Elementwise absolute value (``ave.hir.vabs``).

    Computes ``abs(src)`` for each active lane and returns a vector with the
    same dtype and lane count as ``src``.  The operation is a signed absolute
    value; unsigned integer registers are rejected instead of being silently
    interpreted with signed hardware semantics.

    Supported element types: f16/f32 and signed i8/i16/i32/i64.  Full-register
    lane counts are 256 (i8), 128 (i16/f16), 64 (i32/f32), and 64 for i64
    (4096-bit).

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    .. note::
        For unsigned integer values use an explicit select/compare sequence
        when the value range can include the sign bit.
    """
    ...


@npuir
def vneg(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Elementwise negation (``ave.hir.vneg``).

    Computes two's-complement negation for integer registers and floating
    point negation for f16/f32.  The result has the same dtype and lane count
    as ``src``; no implicit dtype conversion is performed.

    Supported element types: f16/f32 and signed or unsigned 8/16/32/64-bit
    integers.  Full-register lane counts are 256 (8-bit), 128 (16-bit/f16),
    64 (32-bit/f32), and 64 for 64-bit integers (4096-bit).  The 64-bit forms
    use the dedicated 2xVL library wrappers.

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector
    """
    ...


@npuir
def vnot(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Elementwise bitwise NOT (``ave.hir.vnot``).

    Inverts every bit of each active lane.  For floating-point registers this
    is a bit-pattern operation, not a logical negation and not a comparison
    result.  The returned vector has the same dtype and lane count as ``src``.

    Supported element types: f16/f32 and signed or unsigned 8/16/32/64-bit
    integers.  Full-register lane counts are 256 (8-bit), 128 (16-bit/f16),
    64 (32-bit/f32), and 64 for 64-bit integers (4096-bit).

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    .. note::
        This is a bitwise operation.  For logical conditions use
        :func:`vcmp` and :func:`vsel`.
    """
    ...


@npuir
def vrelu(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Elementwise rectified linear unit (``ave.hir.vrelu``).

    Computes ``max(src, 0)`` for each active lane.  The result has the same
    dtype and lane count as ``src``; no implicit dtype conversion is
    performed.

    Supported element types: f16/f32/i32.  Full-register lane counts are 128
    (f16), 64 (f32), and 64 (i32).  There is no dedicated 8/16/64-bit or
    unsigned-integer ReLU lowering.

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector

    .. note::
        For other supported dtypes use ``vmax(src, vdup(0, dtype))``.
    """
    ...


@npuir
def vsqrt(src, mask=None, mode=MODE.ZEROING, precision=None, _semantic=None) -> vector:
    """Elementwise square root (``ave.hir.vsqrt``).

    Computes the square root of each active lane using the hardware SFU
    instruction.  The result has the same dtype and lane count as ``src``.
    Negative inputs follow the hardware specification; this wrapper does not
    clamp or sanitize them.

    Supported element types: f16/f32.  Full-register lane counts are 128 and
    64 respectively.  There is no integer or 64-bit square-root lowering.

    :param src: Source vector register.
    :type src: tla.vector
    :param mask: Optional predicate with one ``i1`` lane per data lane.
        ``None`` means an all-true ``pge <ALL>`` mask.
    :type mask: tla.vector or None
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :type mode: tla.simd.MODE
    :param precision: ``None`` or ``PRECISION.FTZ_TRUE`` keeps the hardware SFU
        instruction.  Other precision tiers have no committed AVE lowering and
        are rejected.  Only ``tla.simd.PRECISION`` members are accepted (plain
        strings are rejected).
    :type precision: tla.simd.PRECISION or None
    :return: Vector with the same dtype and lane count as ``src``.
    :rtype: tla.vector
    """
    ...


@npuir
def vrsqrt(src, _semantic=None) -> vector:
    """Elementwise reciprocal square root (``ave.hir.vrsqrt``)."""
    ...


@npuir
def vreduce(src, kind, mask=None, _semantic=None) -> vector:
    """
    Horizontal reduction (``ave.hir.reduction``) of a vector register.

    ``kind`` is ``add`` / ``min`` / ``max`` / ``umin`` / ``umax``; the
    combining result is placed at the first lane (AVE reduction semantics).
    """
    ...


@npuir
def vcadd(src, mask=None, mode=MODE.ZEROING, _semantic=None) -> vector:
    """Sum active lanes using AVE reduction; the sum is in lane zero.

    Other lanes follow the existing reduction contract. MERGING is not
    supported because this interface has no destination to preserve.
    """
    ...


@npuir
def vcmax(src: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Horizontal max reduction (``vcmax`` -> ``ave.hir.reduction``).

    The maximum is placed in lane 0 of the result register.  Unsigned integer
    inputs use the ``umax`` combining kind.  Only ``MODE.ZEROING`` is
    supported.
    """
    ...


@npuir
def vcmin(src: vector, mask: vector = None, mode: tl.constexpr = MODE.ZEROING, _semantic=None) -> vector:
    """
    Horizontal min reduction (``vcmin`` -> ``ave.hir.reduction``).

    The minimum is placed in lane 0 of the result register.  Unsigned integer
    inputs use the ``umin`` combining kind.  Only ``MODE.ZEROING`` is
    supported.
    """
    ...


@npuir
def vcmp(src0: vector, src1: vector, mask: vector = None, op: tl.constexpr = CMP.EQ, _semantic=None) -> vector:
    """
    Elementwise compare (``ave.hir.vcmp``) returning an i1 mask.

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mask: predicate register; defaults to an all-true mask
    :param op: ``CMP`` value (EQ/NE/GT/GE/LT/LE plus the explicit unsigned
        UGT/UGE/ULT/ULE variants).  For unsigned integer operands the ordered
        comparisons are mapped to their unsigned counterparts automatically.
    """
    # Backwards compatibility: the old signature took the compare type as the
    # third positional argument, e.g. vcmp(a, b, "ne").
    ...


@npuir
def vpack(src: vector, part: tl.constexpr = "part_even", _semantic=None) -> vector:
    """
    Pack wider lanes to narrower lanes (``ave.hir.vpack``).

    The source lanes are narrowed and written into one half of the
    destination register.

    :param src: Source vector register.
    :type src: tla.vector
    :param part: ``part_even`` (default, low destination half) or
        ``part_odd`` (high destination half), matching :func:`vextf` /
        :func:`vcvt`.
    :type part: str or tl.constexpr
    :return: Vector with twice as many lanes and half the element width.
    :rtype: tla.vector

    The AVE verifier only permits b16 -> b8 and b32 -> b16 narrowing, so the
    supported source types are i16/u16 and i32/u32.  The low/high selector
    chooses which half of the destination register receives the narrowed
    bytes; the other half is unspecified for a single ``part_even`` /
    ``part_odd`` call.  Issue a matching operation into the same destination
    when both halves must be defined.

    .. note::
        A single call does not guarantee the unwritten destination half is
        zero or contains the original destination value.
    """
    ...


@npuir
def vreduce_min(regs, _semantic=None) -> vector:
    """
    Reduce a register or list of registers to the global min across all lanes
    and registers, broadcast to every lane.
    """
    ...


@npuir
def vci(base, _semantic=None) -> vector:
    """
    Lane-index register: lane ``i`` holds ``base + i`` (``ave.hir.vci``).

    The AVE VCI lowering supports i8/i16/i32/f16/f32 element widths; this
    interface fixes the element type to i32 with 64 lanes (2048 bits).  The
    ``base`` is either a Python int / constexpr (lowered to an ``arith.constant
    i32``) or a scalar i32 tensor (e.g. ``tl.program_id(0) * 64``).

    :param base: starting index for lane 0
    """
    ...


@npuir
def membar(scope, _semantic=None):
    """
    Memory barrier inside a VF (``ave.hir.membar``).

    ``scope`` names the AVE membar kind, e.g. ``VST_VLD`` (vector-store ->
    vector-load, used before reading values written by masked stores) or
    ``VV_ALL``.  Accepted scopes: VV_ALL, VST_VLD, VLD_VST, VST_VST, VS_ALL,
    VST_LD, VLD_ST, VST_ST, SV_ALL, ST_VLD, LD_VST, ST_VST, SS_ALL, ST_LD,
    LD_ST, ST_ST.
    """
    ...


@npuir
def ppack(src, part=PART.LOWER, _semantic=None):
    """Pack a 64/128-lane predicate into half of a 128/256-lane predicate.

    LOWER/HIGHER places all source lanes in the first/second result half;
    the other half is false. This changes density by two using native ppack.
    """
    ...


@npuir
def punpack(src, part=PART.LOWER, _semantic=None):
    """Select LOWER/HIGHER half of a 256/128-lane predicate, returning 128/64 lanes.

    The selected logical bits are unchanged; native punpack adjusts their
    physical spacing to the wider data-lane density. No extra mask or mode.
    """
    ...


@npuir
def pintlv(src0, src1, _semantic=None):
    """Interleave logical predicate lanes; return the first and second halves.

    Inputs must have identical 256/128/64-lane density, selecting native
    pintlv.b8/b16/b32 respectively. Output density matches the inputs.
    """
    ...


@npuir
def pdintlv(src0, src1, _semantic=None):
    """Deinterleave two concatenated predicates into even and odd logical lanes.

    Inverse of pintlv at matching 256/128/64-lane density. Both outputs have
    the input density; padding physical bits are not exposed as logical lanes.
    """
    ...


@npuir
def vselr(src, index, mask=None, mode=MODE.ZEROING, _semantic=None):
    """Permute a full register: result[i] = src[index[i]], using native vselr.

    Supports integer 8/16/32-bit, f16/bf16/f32 and fp8e4nv/fp8e5. Indices
    must be a full unsigned register with the same lane width, and every
    index must be in range (including masked-off lanes). Repeated indices
    are allowed. An optional result mask zeros inactive lanes in both modes;
    preserving old values requires explicit vsel. No UB round-trip.
    """
    ...


@npuir
def vcgadd(src, mask=None, mode=MODE.ZEROING, _semantic=None):
    """Sum active lanes in each 32-byte group on Ascend950 via AVE.

    Returns a full register: eight group results in lanes 0..7, zeros after.
    Native 8-bit group reductions are unavailable on Ascend950 and rejected.
    Mask density matches the source. Empty groups sum to zero; integer sums
    widen from i16/u16 to i32/u32 (64 output lanes), while i32/u32 wrap
    to 32 bits. Floating sums use the hardware reduction order.
    Both modes use the same native result, with no old destination operand.
    """
    ...


@npuir
def vcgmax(src, mask=None, mode=MODE.ZEROING, _semantic=None):
    """Ascend950 maximum of active lanes per 32-byte group; eight results then zeros.

    Returns the input dtype, including i16/u16. Empty groups use the
    native maximum-reduction identity. Floating special values follow the
    target's native reduction semantics, not a sequential Python max.
    """
    ...


@npuir
def vcgmin(src, mask=None, mode=MODE.ZEROING, _semantic=None):
    """Ascend950 minimum of active lanes per 32-byte group; eight results then zeros.

    Returns the input dtype, including i16/u16. Empty groups use the
    native minimum-reduction identity. Floating special values follow the
    target's native reduction semantics, not a sequential Python min.
    """
    ...
