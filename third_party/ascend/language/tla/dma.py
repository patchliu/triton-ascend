"""Explicit DMA routes and configuration objects passed through to HIVM.

Construct params inline, pass them as a host constexpr argument, or assign a
local configuration with ``p: tl.constexpr = tla.LoadGM2UBParams(...)``. Scalar
operand fields may contain runtime scalar tensors; attribute fields are static.
Shape, dtype and hardware restrictions are checked by the backend verifier.
"""

from ._npuir import npuir
from dataclasses import dataclass
from enum import Enum, IntEnum

from triton.language.core import builtin, float8e4nv, float8e5, _unwrap_if_constexpr
from ._decorator import experimental
from .core import buffer


def _is_fp8_buffer(value):
    return isinstance(value, buffer) and value.dtype in (float8e4nv, float8e5)


class L2CachePolicy(Enum):
    """L2 eviction hint for GM loads.

    - ``NORMAL_FV``: mark the data as likely to be evicted first.
    - ``NORMAL_LV``: mark the data as likely to be evicted last.

    The hint does not change correctness; the backend decides whether a
    target honors it.
    """

    NORMAL_FV = "EvictFirst"
    NORMAL_LV = "EvictLast"


class AtomicKind(Enum):
    """Atomic mode selected by the independent :func:`set_atomic` control.

    ``ADD``, ``MAX`` and ``MIN`` select the atomic update operation. ``NONE``
    resets the mode for following GM stores.
    """

    NONE = "none"
    ADD = "add"
    MAX = "max"
    MIN = "min"


class UnitFlagMode(IntEnum):
    """UnitFlag synchronization mode for Cube transfers.

    - ``DISABLED`` (0): UnitFlag disabled.
    - ``RESERVED`` (1): reserved value.
    - ``ENABLED_WITHOUT_UPDATE`` (2): enabled without updating the flag.
    - ``ENABLED_WITH_UPDATE`` (3): enabled and updating the flag.

    An unset ``unit_flag_ctrl`` differs from explicitly disabling UnitFlag;
    see :class:`FixpipeL0C2GMParams` for the manual-mode launch option.
    """

    DISABLED = 0
    RESERVED = 1
    ENABLED_WITHOUT_UPDATE = 2
    ENABLED_WITH_UPDATE = 3


class FixpipeDMAMode(Enum):
    """Layout conversion performed by an L0C Fixpipe transfer.

    - ``NZ2ND``: convert the fractal NZ layout to row-major ND.
    - ``NZ2DN``: convert to transposed ND.
    - ``NZ2NZ``: keep the fractal layout.

    Which modes a destination supports is checked by the backend.
    """

    NZ2ND = "nz2nd"
    NZ2DN = "nz2dn"
    NZ2NZ = "normal"


class FixpipeDualDstMode(Enum):
    """UB destination split for an L0C->UB Fixpipe transfer.

    For an ``M x N`` matrix in L0C:

    - ``NO_DUAL``: write the whole matrix to the UB indicated by the selected
      AIV sub-block.
    - ``ROW_SPLIT``: write ``M/2 x N`` to each UB; ``M`` must be a multiple of
      2.
    - ``COLUMN_SPLIT``: write ``M x N/2`` to each UB; ``N`` must be a multiple
      of 32.
    """

    NO_DUAL = "NO_DUAL"
    ROW_SPLIT = "ROW_SPLIT"
    COLUMN_SPLIT = "COLUMN_SPLIT"


class FixpipeSubBlock(Enum):
    """Target AIV sub-block for a single-destination Fixpipe transfer.

    ``SUB_BLOCK_0`` and ``SUB_BLOCK_1`` select the first or second sub-block.
    In a dual split, omit this attribute so the split mode determines both
    destinations.
    """

    SUB_BLOCK_0 = "sub_block_0"
    SUB_BLOCK_1 = "sub_block_1"


class FixpipePreQuantMode(Enum):
    """Pre-quantization conversion applied by an L0C Fixpipe transfer.

    - ``NO_QUANT``: no conversion.
    - ``F322F16``: ``float32`` to ``float16``.
    - ``S322I8``: ``int32`` to ``int8``.
    - ``QF322F32_PRE``: quantized ``float32`` to ``float32``.
    - ``F322BF16``: ``float32`` to ``bfloat16``.
    - ``QF322BF16_PRE``: scale ``float32`` by ``quant_scale`` before rounding
      to ``bfloat16`` on Ascend 950.

    The source and destination dtypes must match the selected conversion; the
    backend validates the combination.
    """

    NO_QUANT = "NO_QUANT"
    F322F16 = "F322F16"
    S322I8 = "S322I8"
    QF322F32_PRE = "QF322F32_PRE"
    F322BF16 = "F322BF16"
    QF322BF16_PRE = "QF322BF16_PRE"


class FixpipePreReluMode(Enum):
    """Pre-activation applied by an L0C Fixpipe transfer.

    - ``NO_RELU``: no activation.
    - ``NORMAL_RELU``: standard ReLU.
    - ``LEAKY_RELU``: leaky ReLU.
    - ``P_RELU``: PReLU.

    Activation support depends on the backend and target.
    """

    NO_RELU = "NO_RELU"
    NORMAL_RELU = "NORMAL_RELU"
    LEAKY_RELU = "LEAKY_RELU"
    P_RELU = "P_RELU"


@dataclass(frozen=True)
class LoadGM2UBParams:
    """Cache configuration for :func:`load_gm_to_ub`.

    :param l2_cache_ctrl: Compile-time L2 cache control: ``NORMAL_FV`` or
        ``NORMAL_LV``. ``None`` selects ``NORMAL_FV``.
    :type l2_cache_ctrl: tla.L2CachePolicy or None
    """
    l2_cache_ctrl: L2CachePolicy = None


class LoadGM2L1Mode(Enum):
    """Supported GM-to-L1 transfer modes."""

    ENABLE_ND2NZ = "enable_nd2nz"


@dataclass(frozen=True)
class LoadGM2L1Params:
    """Configuration for :func:`load_gm_to_l1`.

    :param l2_cache_ctrl: Compile-time MTE2 cache mode from 0 to 4. ``None`` omits the attribute, selecting mode 0.
    :type l2_cache_ctrl: int or None
    :param mode: Compile-time GM-to-L1 transfer mode. Only ND-to-NZ is supported.
    :type mode: LoadGM2L1Mode
    """
    l2_cache_ctrl: int = None
    mode: LoadGM2L1Mode = LoadGM2L1Mode.ENABLE_ND2NZ


@dataclass(frozen=True)
class CopyL12BTParams:
    """Configuration for :func:`copy_l1_to_bt`.

    :param n: Native L12BT ``n`` index operand. ``None`` (default) uses
        ``src.shape[-1]``. A runtime tensor must be a scalar integer;
        backend layout and extent restrictions still apply.
    :type n: int, scalar integer tl.tensor or None
    """
    n: object = None


@dataclass(frozen=True)
class CopyL12FBParams:
    """Reserved configuration for :func:`copy_l1_to_fb`.

    This immutable configuration has no fields. Constructing it is supported,
    but the copy operation itself always raises ``NotImplementedError``.
    """


@dataclass(frozen=True)
class CopyL1ToL0Params:
    """Configuration for :func:`copy_l1_to_l0`.

    :param is_transpose: Compile-time bool selecting the native source layout
        and transpose form. Defaults to ``False``; existing layout hints apply.
    :type is_transpose: bool

    Views specify the complete matrix region. Select K partitions
    with ``tla.subview``; there are no public K-partition attributes.
    """
    is_transpose: bool = False


@dataclass(frozen=True)
class FixpipeL0C2GMParams:
    """Configuration for :func:`store_l0c_to_gm`.

    :param dma_mode: Compile-time layout conversion. ``NZ2NZ`` (default)
        preserves NZ, ``NZ2ND`` produces ND, and ``NZ2DN`` produces transposed ND.
    :type dma_mode: tla.FixpipeDMAMode
    :param pre_quant: Compile-time conversion mode. Defaults to ``NO_QUANT``.
        See :class:`FixpipePreQuantMode` for the supported conversions.
    :type pre_quant: tla.FixpipePreQuantMode
    :param pre_relu: Compile-time activation mode. Defaults to ``NO_RELU``.
        Other enum members are ``NORMAL_RELU``, ``LEAKY_RELU`` and ``P_RELU``;
        support depends on the backend and target.
    :type pre_relu: tla.FixpipePreReluMode
    :param quant_scale: Optional scalar scale, converted to ``tl.float32``.
        Required combinations with ``pre_quant`` are backend-dependent.
        ``None`` (default) omits the operand.
    :type quant_scale: int, float, scalar tl.tensor or None
    :param unit_flag_ctrl: Compile-time UnitFlag mode. ``None`` (default)
        leaves it unset. ``DISABLED`` (0), ``ENABLED_WITHOUT_UPDATE`` (2) and
        ``ENABLED_WITH_UPDATE`` (3) encode explicit modes. Value 1 is reserved.
    :type unit_flag_ctrl: tla.UnitFlagMode, int or None
    :param unit_flag_group_id: Compile-time signed 64-bit group ID, or ``None``
        (default) to omit it. Match the corresponding MMAD protocol;
        valid hardware IDs are backend-dependent.
    :type unit_flag_group_id: int or None

    .. note::
        ``None`` is different from explicitly disabling UnitFlag. To preserve
        manual modes, launch with ``unit_flag=False`` to disable automatic
        UnitFlag inference. Enum membership alone does not guarantee support
        for every dtype or target.
    """
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    quant_scale: object = None
    unit_flag_ctrl: UnitFlagMode = None
    unit_flag_group_id: int = None


@dataclass(frozen=True)
class FixpipeL0C2L1Params:
    """Configuration for :func:`copy_l0c_to_l1`.

    :param dma_mode: Compile-time layout mode. Defaults to ``NZ2NZ``.
        The backend checks which modes are supported for an L1 destination.
    :type dma_mode: tla.FixpipeDMAMode
    :param pre_quant: Compile-time conversion mode. Defaults to ``NO_QUANT``.
        The destination dtype must match the selected conversion.
    :type pre_quant: tla.FixpipePreQuantMode
    :param pre_relu: Compile-time activation mode. Defaults to ``NO_RELU``.
    :type pre_relu: tla.FixpipePreReluMode
    :param channel_split: Compile-time native channel-split flag for the L1
        destination. Defaults to ``False``.
    :type channel_split: bool
    :param c0_pad_en: Compile-time native C0-padding flag. Defaults to ``True``.
    :type c0_pad_en: bool
    :param unit_flag_ctrl: Compile-time UnitFlag mode. ``None`` (default)
        omits it. Modes 0, 2 and 3 mean disabled, enabled without update and
        enabled with update, respectively. Value 1 is reserved.
    :type unit_flag_ctrl: tla.UnitFlagMode, int or None
    :param unit_flag_group_id: Compile-time signed 64-bit group ID, or ``None``
        (default) to omit it. Match the corresponding MMAD protocol.
    :type unit_flag_group_id: int or None
    :param quant_scale: Optional scalar scale, converted to ``tl.float32``.
        ``None`` (default) omits the operand.
    :type quant_scale: int, float, scalar tl.tensor or None

    See :class:`FixpipeL0C2GMParams` for enum meanings and the manual UnitFlag
    launch option. Supported mode/dtype combinations and group IDs depend
    on the backend's L1-destination implementation.
    """
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    channel_split: bool = False
    c0_pad_en: bool = True
    unit_flag_ctrl: UnitFlagMode = None
    unit_flag_group_id: int = None
    quant_scale: object = None


@dataclass(frozen=True)
class FixpipeL0C2UBParams:
    """Configuration for :func:`copy_l0c_to_ub`.

    :param dma_mode: Compile-time layout mode. Defaults to ``NZ2NZ``.
        ``NZ2ND`` produces ND; ``NZ2DN`` produces transposed ND.
    :type dma_mode: tla.FixpipeDMAMode
    :param dual_dst_mode: Compile-time UB destination selection: ``NO_DUAL``
        (default), ``ROW_SPLIT`` or ``COLUMN_SPLIT`` across two AIV sub-blocks.
    :type dual_dst_mode: tla.FixpipeDualDstMode
    :param sub_block_idx: AIV sub-block selected in single-destination mode.
        Defaults to ``SUB_BLOCK_0``; ``SUB_BLOCK_1`` selects the other sub-block.
        For a dual split, pass ``None`` to omit this attribute and let the split
        mode determine the two destinations.
    :type sub_block_idx: tla.FixpipeSubBlock or None
    :param pre_quant: Compile-time conversion mode. Defaults to ``NO_QUANT``.
        The destination dtype must match the selected conversion.
    :type pre_quant: tla.FixpipePreQuantMode
    :param pre_relu: Compile-time activation mode. Defaults to ``NO_RELU``.
    :type pre_relu: tla.FixpipePreReluMode
    :param quant_scale: Optional scalar scale, converted to ``tl.float32``.
        ``None`` (default) omits the operand.
    :type quant_scale: int, float, scalar tl.tensor or None
    :param unit_flag_ctrl: Compile-time UnitFlag mode. ``None`` (default)
        omits it. Modes 0, 2 and 3 mean disabled, enabled without update and
        enabled with update, respectively. Value 1 is reserved.
    :type unit_flag_ctrl: tla.UnitFlagMode, int or None
    :param unit_flag_group_id: Compile-time signed 64-bit group ID, or ``None``
        (default) to omit it. Match the corresponding MMAD protocol.
    :type unit_flag_group_id: int or None

    See :class:`FixpipeL0C2GMParams` for enum meanings and the manual UnitFlag
    launch option. Supported mode/dtype combinations and group IDs depend
    on the backend's UB-destination implementation.
    """
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    dual_dst_mode: FixpipeDualDstMode = FixpipeDualDstMode.NO_DUAL
    sub_block_idx: FixpipeSubBlock = FixpipeSubBlock.SUB_BLOCK_0
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    quant_scale: object = None
    unit_flag_ctrl: UnitFlagMode = None
    unit_flag_group_id: int = None


@npuir
def load_gm_to_ub(src, dst, params=None, _semantic=None):
    """Loads global memory into UB using ``hivm.hir.load``.

    :param src: GM source with ``space="gm"``, typically created with ``tla.view``.
    :type src: tla.buffer
    :param dst: UB destination with ``space="ub"`` and the same element type
        as ``src`` and a backend-compatible shape.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.LoadGM2UBParams()``. See :class:`LoadGM2UBParams` for field formats.
    :type params: tla.LoadGM2UBParams or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Pass buffer views, not raw pointers or buffer element accesses.
        Normal mode fills each burst to a 32-byte boundary.

    Example inside a ``@tla.jit`` kernel::

        tile = tla.alloc((16, 32), tl.float16)
        tla.load_gm_to_ub(tla.view(X, (16, 32)), tile)
    """
    ...


@npuir
def store_ub_to_gm(src, dst, _semantic=None):
    """Stores UB data to global memory using ``hivm.hir.store``.

    :param src: UB source with ``space="ub"``.
    :type src: tla.buffer
    :param dst: GM destination with ``space="gm"``, typically created with
        ``tla.view``. Its element type must match ``src``.
    :type dst: tla.buffer
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Source and destination views must describe a backend-compatible tile.
        Use :func:`set_atomic` to control the mode for following GM stores,
        synchronize their completion, then explicitly reset the mode with
        ``AtomicKind.NONE``.
    """
    ...


@experimental(when=lambda src, dst, *args, **kwargs: _is_fp8_buffer(src) or _is_fp8_buffer(dst), feature="FP8")
@npuir
def load_gm_to_l1(src, dst, params=None, _semantic=None):
    """Loads GM data into L1 with ND-to-NZ conversion using ``hivm.hir.nd2nz``.

    :param src: GM source in ND layout with a contiguous last dimension.
        On Ascend950, source and destination use matching float16,
        bfloat16, float32, or experimental FP8 (E4M3FN or E5M2). For float32,
        effective addresses, source row stride and transfer width must be
        32-byte aligned.
    :type src: tla.buffer
    :param dst: L1 destination with ``space="l1"`` in NZ layout. For
        a logical source shape ``(M, N)``, the physical shape is
        ``(N // C, M // 16, 16, C)`` with C=8 for float32 and C=16 for
        float16 and bfloat16, or C=32 for FP8.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.LoadGM2L1Params()``.
    :type params: tla.LoadGM2L1Params or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit this Cube transfer in ``tla.scope.cube()``. The two views must
        describe the same logical tile in their respective layouts. The
        backend checks dtype and layout alignment.
    """
    ...


@npuir
def load_gm_to_l1_mx_scale(src, dst, params=None, _semantic=None):
    """Loads an MX E8M0 scale tensor into L1 using ``hivm.hir.load_scale``.

    The native MX scale DMA converts the GM row-major scale layout into the
    zZ (A) / nN (B) fractal layout consumed by :func:`tla.cube.mmad_mx`.
    Unlike :func:`load_gm_to_l1`, this route does not emit an ND-to-NZ
    conversion, which cannot express the scale fractal.

    :param src: GM scale source with ``space="gm"`` and logical shape
        ``(rows, K // 32)``, typically created with ``tla.view``.
    :type src: tla.buffer
    :param dst: L1 destination with ``space="l1"`` and element type
        ``int8``/``uint8``. Its 4-D fractal shape is
        ``(rows // 16, (K // 32 + 1) // 2, 16, 2)``.
    :type dst: tla.buffer
    :param params: Reserved configuration object; must be ``None``.
    :type params: None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit this Cube transfer in ``tla.scope.cube()``. The scale tile must
        be contiguous along the ``K // 32`` axis. The backend checks the
        dtype, rank and alignment of both operands.
    """
    ...


@npuir
def copy_ub_to_l1(src, dst, *, _semantic=None):
    """Copies UB data into L1 using ``hivm.hir.copy``.

    :param src: UB source with ``space="ub"``.
    :type src: tla.buffer
    :param dst: L1 destination with ``space="l1"`` and a backend-compatible
        shape and element type.
    :type dst: tla.buffer
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        This route does not implicitly perform the GM-to-L1 ND2NZ conversion.
        On Ascend950, use matching float16, bfloat16 or float32 buffers
        with compatible physical layouts and a contiguous last dimension.
        Effective addresses, row widths and row strides must be 32-byte
        aligned, and the transfer must stay within each allocation.
        Synchronize the handoff from the Vector scope to the Cube scope.
    """
    ...


@npuir
def copy_l1_to_ub(src, dst, *, _semantic=None):
    """Copies L1 NZ data into UB ND layout using ``hivm.hir.l12ub``.

    :param src: L1 source with ``space="l1"`` in NZ layout.
    :type src: tla.buffer
    :param dst: UB destination with ``space="ub"`` in the corresponding ND layout.
    :type dst: tla.buffer
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit this Cube transfer in ``tla.scope.cube()``. Before a Vector scope
        consumes the destination, synchronize the handoff and select the AIV
        sub-block that owns the written UB.
        On Ascend950, use matching float16, bfloat16 or float32.
        The NZ source uses contiguous (16, C) blocks, where
        C = 32 / sizeof(dtype). Outer strides must be 32-byte aligned
        and the source blocks must not overlap. The ND destination has
        a contiguous last dimension. Effective addresses and the
        destination row stride must be 32-byte aligned. Accesses must
        stay within each allocation.
    """
    ...


@npuir
def copy_l1_to_bt(src, dst, params=None, _semantic=None):
    """Copies L1 data into the bias buffer using ``hivm.hir.l12bt``.

    :param src: L1 source with ``space="l1"``.
    :type src: tla.buffer
    :param dst: Bias-buffer destination with ``space="bt"``.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.CopyL12BTParams()``. Its ``n`` operand defaults to ``src.shape[-1]``.
        See :class:`CopyL12BTParams` for the scalar format.
    :type params: tla.CopyL12BTParams or None
    :return: None. The emitted operation writes to ``dst``.
    :rtype: None

    .. note::
        This frontend emits the native operation; standalone compilation
        requires L12BT lowering support in the selected backend. A recognized
        ``"bt"`` address space does not imply support for allocating it with
        ``tla.alloc``. Backend layout and dtype restrictions still apply.
    """
    ...


@builtin
def copy_l1_to_fb(src, dst, params=None, _semantic=None):
    """Describes the reserved L1-to-FixBUF transfer interface.

    :param src: L1 source with ``space="l1"``.
    :type src: tla.buffer
    :param dst: FixBUF destination with ``space="fb"``.
    :type dst: tla.buffer
    :param params: Empty configuration object. ``None`` (default) is equivalent
        to ``tla.CopyL12FBParams()``.
    :type params: tla.CopyL12FBParams or None
    :raises NotImplementedError: After validating the inputs, because no
        backend operation has been mapped to this route.

    .. note::
        This interface does not currently emit a copy or return a result.
        Constructing ``CopyL12FBParams`` does not make the route available.
    """
    if not isinstance(src, buffer) or not isinstance(dst, buffer):
        raise TypeError("TLA DMA expects two tla.buffer operands")
    if (src.space, dst.space) != ("l1", "fb"):
        raise ValueError(f"DMA interface expects L1->FixBUF, got {(src.space, dst.space)}")
    params = _unwrap_if_constexpr(params)
    if params is not None and type(params) is not CopyL12FBParams:
        raise TypeError(f"expected CopyL12FBParams, got {type(params).__name__}")
    raise NotImplementedError("PR #4403 has no L1->FixBUF DMA op; mapping requires backend review")


@npuir
def copy_l1_to_l0(src, dst, params=None, _semantic=None):
    """Copies L1 data into L0A/L0B using ``hivm.hir.l12l0``.

    :param src: L1 source view of the complete matrix region.
    :type src: tla.buffer
    :param dst: Matching L0A or L0B matrix view.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.CopyL1ToL0Params()`` (no transpose).
    :type params: tla.CopyL1ToL0Params or None
    :return: None. The destination buffer is updated in place.
    :rtype: None
    Static logical rank-2 and physical rank-4 views are passed through to NPUIR.
    Logical L0A is ``[M,K]`` and L0B is ``[K,N]``. Physical L0A/L0B is
    ``[K/C0,MN/16,16,C0]``. Both physical endpoints must have inner dimensions
    ``(16, C0)``, where ``C0=32/sizeof(dtype)``: 16 for float16/bfloat16 and
    8 for float32. Partial or oversized inner fractals are rejected,
    including when ``is_transpose=True``.
    Both endpoints must have the same float16, bfloat16 or float32 dtype.
    K and effective M/N must be multiples of 16. No rounding or zero fill
    is performed. NPUIR interprets source transpose and layout hints, checks
    matrix compatibility and performs any required layout conversion.

    .. note::
        Emit in ``tla.scope.cube()``. Use ``tla.subview`` for matrix origins
        and sizes. Input view/subview layouts, offsets and strides are retained
        without copy-specific descriptor rewriting or stride restrictions.
        NPUIR checks target layout support, alignment, physical address ranges
        and L0 capacity. This operation does not multiply matrices, allocate
        L0 slots or synchronize their reuse.

    Examples inside a ``@tla.jit`` cube scope, with compatible views::

        tla.copy_l1_to_l0(src_matrix, dst_matrix)
        src_tile = tla.subview(src, (0, ki * L0_K), (M, L0_K))
        tla.copy_l1_to_l0(src_tile, dst_tile)
    """
    ...


@npuir
def store_l0c_to_gm(src, dst, params=None, _semantic=None):
    """Stores the L0C accumulator to GM using ``hivm.hir.fixpipe``.

    :param src: L0C source with ``space="l0c"``, typically the fractal
        accumulator produced by ``tla.cube.mmad``.
    :type src: tla.buffer
    :param dst: GM destination with ``space="gm"``. Its shape and element
        type must match the selected layout and quantization mode.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.FixpipeL0C2GMParams()``. See :class:`FixpipeL0C2GMParams` for
        conversion, activation, scale and UnitFlag fields.
    :type params: tla.FixpipeL0C2GMParams or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit in ``tla.scope.cube()``. Select ``NZ2ND`` for a logical row-major
        GM output, or ``NZ2DN`` for transposed ND. The default ``NZ2NZ`` keeps
        the fractal layout. Dtype conversion is controlled by ``pre_quant``;
        the backend checks the destination layout, dtype and alignment.
    """
    ...


@npuir
def copy_l0c_to_ub(src, dst, params=None, _semantic=None):
    """Copies the L0C accumulator to UB using ``hivm.hir.fixpipe``.

    :param src: L0C source with ``space="l0c"`` in fractal layout.
    :type src: tla.buffer
    :param dst: UB destination with ``space="ub"``. Its shape and element
        type must match the selected layout and quantization mode.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.FixpipeL0C2UBParams()``. The default ``NZ2NZ`` requires a
        four-dimensional blocked destination. Select ``NZ2ND`` explicitly
        for a two-dimensional row-major destination.
    :type params: tla.FixpipeL0C2UBParams or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit in ``tla.scope.cube()`` and synchronize before a Vector consumer.
        With ``NO_DUAL``, only the selected AIV sub-block owns the output;
        with a split mode, each AIV must use its own output portion. Writing
        back unconditionally from both sub-blocks can overwrite valid data.
        Mode, dtype and alignment restrictions are checked by the backend.
        For four-dimensional NZ2NZ, a statically known destination block
        stride must fit in 16 bits (up to 4080 rows for 16-element blocks).
    """
    ...


@npuir
def copy_l0c_to_l1(src, dst, params=None, _semantic=None):
    """Copies the L0C accumulator to L1 using ``hivm.hir.fixpipe``.

    :param src: L0C source with ``space="l0c"`` in fractal layout.
    :type src: tla.buffer
    :param dst: L1 destination with ``space="l1"``. Its shape and element
        type must match the selected layout and quantization mode.
    :type dst: tla.buffer
    :param params: Configuration object. ``None`` (default) constructs
        ``tla.FixpipeL0C2L1Params()``. See :class:`FixpipeL0C2L1Params` for
        conversion, channel-split and C0-padding fields.
    :type params: tla.FixpipeL0C2L1Params or None
    :return: None. The destination buffer is updated in place.
    :rtype: None

    .. note::
        Emit in ``tla.scope.cube()``. The backend checks mode, dtype and
        alignment. If the result is subsequently copied to UB, synchronize
        with the Vector consumer and respect UB sub-block ownership.
    """
    ...


@npuir
def set_ctrl(enable, idx, _semantic=None):
    """Sets or clears a hardware CTRL bit using ``hivm.hir.set_ctrl``.

    :param enable: Compile-time ``True`` to set the bit or ``False`` to clear it.
    :type enable: bool
    :param idx: Compile-time bit index, representable as a signed 64-bit integer.
        The bit must be supported by the target hardware and backend.
    :type idx: int
    :return: None.
    :rtype: None

    .. note::
        The argument order is ``(enable, idx)``. Pass a numeric bit index,
        not a named mode enum. The previous state is not automatically restored.
        For example, ``tla.set_ctrl(False, 48)`` emits a clear of CTRL bit 48.
    """
    ...


@npuir
def set_atomic(kind, dtype, _semantic=None):
    """Set the atomic mode for following GM stores; use NONE to reset it."""
    ...
