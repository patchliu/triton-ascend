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
"""TLA SIMD instruction selection using the generated AVE bindings."""

from bishengir import ir
from bishengir.dialects import arith, hivm, hivmave as ave, memref, vector

from ._npuir_support import constant, element_type, emit, index, vector_type

_BINARY = {
    "mul": ave.VFMulOp,
    "add": ave.VFAddOp,
    "sub": ave.VFSubOp,
    "or": ave.VFOrOp,
    "and": ave.VFAndOp,
    "div": ave.VFDivOp,
    "divfhp": ave.VFDivFHPOp,
    "xor": ave.VFXorOp,
    "mod": ave.VFModOp,
    "absdiff": ave.VFAbsDiffOp,
    "expdif": ave.VFExpdifOp,
    "prelu": ave.VFPReluOp,
    "max": ave.VFMaxOp,
    "min": ave.VFMinOp,
    "umax": ave.VMaxUIOp,
    "umin": ave.VMinUIOp,
    "divu": ave.VFDivOp,
}
_SCALAR = {
    "adds": ave.VFAddsOp,
    "muls": ave.VFMulsOp,
    "maxs": ave.VFMaxsOp,
    "umaxs": ave.VMaxsUIOp,
    "mins": ave.VFMinsOp,
    "umins": ave.VMinsUIOp,
    "lrelus": ave.VFLRelusOp,
}
_UNARY = {
    "abs": ave.VFAbsOp,
    "neg": ave.VFNegOp,
    "not": ave.VFNotOp,
    "relu": ave.VFReluOp,
    "sqrt": ave.VFSqrtOp,
    "rsqrt": ave.VFRsqrtOp,
    "exp": ave.VFExpOp,
    "ln": ave.VFLnOp,
}
_SHIFTS = {"shl": ave.VFShlOp, "shr": ave.VFShrOp, "shls": ave.VFShlsOp, "shrs": ave.VFShrsOp}
_PREDICATE = {"and": ave.PregAndOp, "or": ave.PregOrOp, "xor": ave.PregXorOp}
_MEMBAR_SCOPE = (
    "VV_ALL",
    "VST_VLD",
    "VLD_VST",
    "VST_VST",
    "VS_ALL",
    "VST_LD",
    "VLD_ST",
    "VST_ST",
    "SV_ALL",
    "ST_VLD",
    "LD_VST",
    "ST_VST",
    "SS_ALL",
    "ST_LD",
    "LD_ST",
    "ST_ST",
)


def _apply_mode(result, mask, mode):
    if mode == "zeroing":
        return result
    if mode != "merging":
        raise ValueError(f"unknown SIMD mode: {mode}")
    zero = constant(ir.VectorType(result.type).element_type, 0)
    merge = ave.VFBroadcastScalarOp(result.type, zero).result
    return ave.VFSelectOp(result.type, mask, result, merge).result


def _cast(unsigned):
    return hivm.TypeFn.cast_unsigned if unsigned else hivm.TypeFn.cast_signed


def _predicate_byte_view(ptr, offset):
    ty = ir.MemRefType(ptr.type)
    if ty.layout != ir.AffineMapAttr.get(ir.AffineMap.get_identity(ty.rank)):
        metadata = memref.ExtractStridedMetadataOp(ptr)
        base_offset, size = metadata.results[1:3]
        offset = arith.AddIOp(base_offset, offset).result
        extent = arith.AddIOp(base_offset, size).result
        dynamic = ir.ShapedType.get_dynamic_size()
        base = ir.MemRefType.get([dynamic], ir.IntegerType.get_signless(8), memory_space=ty.memory_space)
        ptr = memref.ReinterpretCastOp(base, ptr, [], [extent], [], [0], [dynamic], [1]).result
    bits = ir.MemRefType.get([256], ir.IntegerType.get_signless(1), memory_space=ty.memory_space)
    return memref.ViewOp(bits, ptr, offset, []).result


class SimdBuilder:

    @emit
    def create_simd_vgatherb(self, ptr, indices, index_vec, mask, elem):
        return ave.VFBlockGatherOp(vector_type(elem, 64), ptr, [index(i) for i in indices], index_vec, mask).result

    @emit
    def create_simd_vscatter(self, ptr, indices, index_vec, mask, value):
        ave.VFScatterOp(ptr, [index(i) for i in indices], index_vec, mask, value)

    @emit
    def create_simd_pred_pack(self, src, unpack, part):
        op = ave.PregUnpackOp if unpack else ave.PregPackOp
        lanes = ir.VectorType(src.type).shape[0]
        out = vector_type("i1", lanes // 2 if unpack else lanes * 2)
        return op(out, src, part).result

    @emit
    def create_simd_pred_interleave(self, a, b, inverse):
        op = ave.PregDeinterleaveOp if inverse else ave.PregInterleaveOp
        return tuple(op(a.type, b.type, a, b).results)

    @emit
    def create_simd_vselr(self, src, index_vec, mask):
        return ave.VFRegisterGatherOp(src.type, src, index_vec, mask).result

    @emit
    def create_simd_group_reduce(self, kind, src, mask, unsigned):
        kind = ave.CombiningKind[kind.upper()]
        source_type = ir.VectorType(src.type)
        # i16 additions reduce into i32 lanes.
        out = vector_type(
            "i32", 64) if kind == ave.CombiningKind.ADD and str(source_type.element_type) == "i16" else source_type
        return ave.GroupReductionOp(out, kind, src, mask, cast=_cast(unsigned)).result

    @emit
    def create_simd_vgather(self, ptr, indices, index_vec, mask, elem, lanes):
        return ave.VFGatherOp(vector_type(elem, lanes), ptr, [index(i) for i in indices], index_vec, mask).result

    @emit
    def create_simd_pst(self, ptr, indices, val, pb):
        ptr = _predicate_byte_view(ptr, index(indices[0]))
        mask = ave.VFPgeOp(val.type, ave.PgePattern.ALL).result
        op = ave.VFMaskedStoreOp(ave.StoreDist.NORM_B8, ptr, [constant("index", 0)], mask, val)
        op.operation.attributes["functionType"] = ave.FunctionDistTypeAttr.get(ave.FunctionDistType[pb.upper()])

    @emit
    def create_simd_pld(self, ptr, indices, lanes, dist, pb):
        ptr = _predicate_byte_view(ptr, index(indices[0]))
        op = ave.VFLoadOp(vector_type("i1", lanes), None, ave.LoadDist[dist], ptr, [constant("index", 0)])
        op.operation.attributes["functionType"] = ave.FunctionDistTypeAttr.get(ave.FunctionDistType[pb.upper()])
        return op.results[0]

    @emit
    def create_simd_vlds(self, ptr, indices, elem_tag, lanes, dist):
        return ave.VFLoadOp(vector_type(elem_tag, lanes), None, ave.LoadDist[dist], ptr,
                            [index(i) for i in indices]).results[0]

    @emit
    def create_simd_vsts(self, ptr, indices, val, mask, dist):
        ave.VFMaskedStoreOp(ave.StoreDist[dist], ptr, [index(i) for i in indices], mask, val)

    @emit
    def create_simd_binary(self, kind, lhs, rhs, mask, mode="zeroing"):
        attrs = {"cast": hivm.TypeFn.cast_unsigned} if kind == "divu" else {}
        result = _BINARY[kind](lhs.type, lhs, rhs, mask, **attrs).result
        return _apply_mode(result, mask, mode)

    @emit
    def create_simd_shift(self, kind, lhs, rhs, mask, sign, mode="zeroing"):
        result = _SHIFTS[kind](lhs.type, lhs, rhs, mask, constant("i1", sign)).result
        return _apply_mode(result, mask, mode)

    create_simd_shift_scalar = create_simd_shift

    @emit
    def create_simd_binary_scalar(self, kind, vec, scalar, mask, mode="zeroing"):
        return _apply_mode(_SCALAR[kind](vec.type, vec, scalar, mask).result, mask, mode)

    create_simd_vec_scalar = create_simd_binary_scalar

    @emit
    def create_simd_vfma(self, acc, lhs, rhs, mask, mode="zeroing"):
        return _apply_mode(ave.VFMulaOp(acc.type, acc, lhs, rhs, mask).result, mask, mode)

    @emit
    def create_simd_preg_binary(self, kind, lhs, rhs, mask):
        return _PREDICATE[kind](lhs.type, ave.MaskWidth.B8, lhs, rhs, mask).result

    @emit
    def create_simd_preg_unary(self, kind, src, mask):
        if kind != "not":
            raise ValueError(f"unknown predicate unary kind: {kind}")
        return ave.PregNotOp(src.type, ave.MaskWidth.B8, src, mask).result

    @emit
    def create_simd_vmull(self, src1, src2, mask):
        return tuple(ave.VFVMULLOp(src1.type, src1.type, src1, src2, mask).results)

    @emit
    def create_simd_unary(self, kind, src, mask, mode="zeroing"):
        return _apply_mode(_UNARY[kind](src.type, src, mask).result, mask, mode)

    @emit
    def create_simd_vreduce(self, vector, mask, kind):
        return ave.ReductionOp(vector.type, ave.CombiningKind[kind.upper()], vector, mask).result

    @emit
    def create_simd_ave_vcpadd(self, src, mask):
        return ave.VcpaddOp(src.type, src, mask).result

    @emit
    def create_simd_ave_vsqz(self, src, mask, stored):
        mode = ave.SqueezeStoreMode.STORED if stored else ave.SqueezeStoreMode.NO_STORED
        return ave.VsqzOp(src.type, src, mask, squeeze_store=mode).result

    @emit
    def create_simd_ave_carry(self, kind, src0, src1, carry, mask, unsigned):
        op = {"vaddcs": ave.VaddcsOp, "vsubcs": ave.VsubcsOp}[kind]
        return tuple(op(src0.type, mask.type, src0, src1, carry, mask, cast=_cast(unsigned)).results)

    @emit
    def create_simd_ave_vusqz(self, mask, elem_tag, lanes):
        return ave.VusqzOp(vector_type(elem_tag, lanes), mask).result

    @emit
    def create_simd_vci(self, index, elem_tag, lanes, increase):
        direction = ave.VCIType.DECREASE if increase else ave.VCIType.INCREASE
        return ave.VFVCIOp(vector_type(elem_tag, lanes), index, direction).result

    @emit
    def create_simd_vcmp(self, cmp, lhs, rhs, mask):
        return ave.VFCmpOp(mask.type, ave.CmpType[cmp.upper()], lhs, rhs, mask).result

    @emit
    def create_simd_vbroadcast(self, src, mask, low, mode="zeroing"):
        return _apply_mode(ave.VFBroadcastVectorOp(src.type, src, mask, low).result, mask, mode)

    @emit
    def create_simd_vmembar(self, scope):
        ave.VFMemBarOp(constant("i32", _MEMBAR_SCOPE.index(scope)))

    @emit
    def create_simd_scalar(self, elem_tag, value):
        return constant(element_type(elem_tag), value)

    create_simd_scalar_int = create_simd_scalar

    @emit
    def create_simd_vsplat(self, scalar, elem_tag, lanes):
        return ave.VFBroadcastScalarOp(vector_type(elem_tag, lanes), scalar).result

    @emit
    def create_simd_vdup(self, scalar, elem_tag, lanes, mask, mode="zeroing"):
        result = ave.VFBroadcastScalarMaskOp(vector_type(elem_tag, lanes), scalar, mask).result
        return _apply_mode(result, mask, mode)

    @emit
    def create_simd_vpack(self, src, part, out_elem_tag, out_lanes):
        return ave.VFVpackOp(vector_type(out_elem_tag, out_lanes), src, part=part).result

    @emit
    def create_simd_vunpack(self, src, elem, part, pp, signed):
        src_ty = ir.VectorType(src.type)
        dst_elem = element_type(elem)
        output = ir.VectorType.get([2048 // ir.IntegerType(dst_elem).width], dst_elem)
        mask = ave.VFPgeOp(vector_type("i1", src_ty.shape[0]), ave.PgePattern.ALL).result
        factor4 = str(src_ty.element_type) == "i8" and str(dst_elem) == "i32"
        op = ave.VFExtSIOp if signed else ave.VFExtUIOp
        return op(output, src, mask, part=None if factor4 else ave.VCVT_PartType[part.upper()],
                  pp=ave.VCVT_PPType[pp.upper()] if factor4 else None).result

    @emit
    def create_simd_vcvt(self, kind, src, mask, out_elem_tag, part, round="round", sat=True, mode="zeroing"):
        src_type = ir.VectorType(src.type)
        src_elem = src_type.element_type
        out_elem = element_type(out_elem_tag)
        src_bits, out_bits = _bitwidth(src_elem), _bitwidth(out_elem)
        out_ty = ir.VectorType.get([src_type.shape[0] * src_bits // out_bits], out_elem)
        part = ave.VCVT_PartType[part.upper()]
        rnd = hivm.RoundMode[round.upper()]
        if kind == "truncf":
            op = ave.VFTruncFOp(out_ty, src, mask, rnd, sat, part)
        elif kind == "extf":
            op = ave.VFExtFOp(out_ty, src, mask, part)
        elif kind == "s2f":
            out_f16 = str(out_elem) == "f16"
            need_part = (src_bits == 8 and out_f16) or (src_bits == 16 and not out_f16) or src_bits == 64
            op = ave.VFSIntToFpOp(out_ty, src, mask, part=part if need_part else None,
                                  rnd=rnd if not need_part or src_bits == 64 else None)
        elif kind == "u2f":
            op = ave.VFUIntToFpOp(out_ty, src, mask, part, rnd=rnd if src_bits == 64 else None)
        elif kind == "f2s":
            op = ave.VFFpToSIntOp(out_ty, src, mask, rnd,
                                  sat=None if str(src_elem) == "f16" and out_bits == 32 else sat,
                                  part=part if src_bits != out_bits else None)
        elif kind == "f2u":
            op = ave.VFFpToUIntOp(out_ty, src, mask, rnd, sat, part)
        else:
            raise ValueError(f"unknown vcvt kind: {kind}")
        return _apply_mode(op.result, mask, mode)

    @emit
    def create_simd_pge(self, pattern, lanes):
        return ave.VFPgeOp(vector_type("i1", lanes), ave.PgePattern[pattern.upper()]).result

    @emit
    def create_simd_vsel(self, mask, true_val, false_val):
        return ave.VFSelectOp(true_val.type, mask, true_val, false_val).result

    @emit
    def create_simd_vintlv(self, src1, src2):
        return tuple(
            ave.VFInterleaveOp(src1.type, src2.type, src1, src2, layout_change=ave.Layout_Change.SPARSE).results)

    @emit
    def create_simd_vdintlv(self, src1, src2):
        return tuple(
            ave.VFDeInterleaveOp(src1.type, src2.type, src1, src2, layout_change=ave.Layout_Change.SPARSE).results)

    @emit
    def create_simd_bitcast(self, src, out_elem_tag, out_lanes):
        return vector.BitCastOp(vector_type(out_elem_tag, out_lanes), src).result

    @emit
    def create_simd_vsstb(self, ptr, indices, stride, val, mask):
        ave.VFStoreWithStrideOp(ptr, [index(i) for i in indices], constant("index", stride), mask, val)


def _bitwidth(type):
    if ir.IntegerType.isinstance(type):
        return ir.IntegerType(type).width
    return ir.FloatType(type).width
