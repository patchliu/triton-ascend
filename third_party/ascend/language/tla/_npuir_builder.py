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
"""Emit TLA operations with BiShengIR's Python bindings."""

from bishengir import ir
from bishengir.dialects import annotation, arith, builtin, hivm, memref, scf, scope

from triton._C.libtriton import ir as triton_ir
from triton._C.libtriton.ascend import ir as ascend_ir

from ._npuir_simd import SimdBuilder
from ._npuir_support import constant, emit, index, integer


class NpuirBuilder(SimdBuilder):

    def __init__(self, builder, context, arch):
        self._builder = builder
        self._native = ascend_ir.ascendnpu_ir_builder(context, arch)
        self._context = ir.Context()
        # The GM view uses Triton pointer types. BiShengIR treats them as
        # opaque; the receiving Triton context has their dialect registered.
        self._context.allow_unregistered_dialects = True
        with self._context, ir.Location.unknown():
            self._fragments = ir.Module.create()
        self.parse_attr = self._native.parse_attr
        self.get_scope_entry_block = self._native.get_entry_block

    def _emit(self, build, *args, **kwargs):
        """Bridge independent MLIR contexts through generic MLIR assembly."""
        operands = []
        with self._context, ir.Location.unknown():
            with ir.InsertionPoint(self._fragments.body):
                fragment = scf.ExecuteRegionOp([])
            block = fragment.regions[0].blocks.append()

            def convert(value):
                if isinstance(value, triton_ir.value):
                    operands.append(value)
                    return block.add_argument(ir.Type.parse(str(value.get_type())), ir.Location.current)
                if isinstance(value, triton_ir.type):
                    return ir.Type.parse(str(value))
                if isinstance(value, triton_ir.attribute):
                    return ir.Attribute.parse(str(value))
                if isinstance(value, dict):
                    return {key: convert(item) for key, item in value.items()}
                if isinstance(value, (list, tuple)):
                    return [convert(item) for item in value]
                return value

            with ir.InsertionPoint(block):
                result = build(self, *convert(args), **convert(kwargs))
                if isinstance(result, ir.OpView):
                    # Only callers requesting an operation handle use this
                    # path and return the final top-level operation.
                    values = []
                elif isinstance(result, ir.Value):
                    values = [result]
                else:
                    values = result or []
                if values:
                    scf.YieldOp(values)
                    fragment.operation.attributes["triton.fragment_results"] = ir.UnitAttr.get()
            text = fragment.operation.get_asm(print_generic_op_form=True, use_local_scope=True)

        self._native.restore_insertion_point(self._builder.get_insertion_point())
        self._native.set_loc(self._builder.get_loc())
        operations, results = self._native.insert_ir_fragment(text, operands)
        if isinstance(result, ir.OpView):
            return operations[-1]
        if isinstance(result, ir.Value):
            return results[0]
        if result is not None:
            return tuple(results)

    def create_tla_buffer_type(self, shape, element, space, strides, offset):
        if len(shape) != len(strides):
            raise ValueError("TLA buffer shape and strides must have the same rank")
        space = {"l1": "cbuf", "l0a": "ca", "l0b": "cb", "l0c": "cc", "bt": "biasbuf", "fb": "fixbuf"}.get(space, space)
        with self._context, ir.Location.unknown():
            dynamic = ir.ShapedType.get_dynamic_size()
            contiguous = offset == 0
            step = 1
            for dim, stride in zip(reversed(shape), reversed(strides)):
                if dim == dynamic or stride == dynamic or (dim > 1 and stride != step):
                    contiguous = False
                    break
                step *= dim
            layout = None if contiguous else ir.StridedLayoutAttr.get(dynamic if offset is None else offset, strides)
            memory = None if space == "gm" else ir.Attribute.parse(f"#hivm.address_space<{space}>")
            result = ir.MemRefType.get(shape, ir.Type.parse(str(element)), layout, memory)
            return self._native.parse_type(str(result))

    def create_tla_vector_type(self, lanes, element_type):
        with self._context, ir.Location.unknown():
            return self._native.parse_type(str(ir.VectorType.get([lanes], ir.Type.parse(str(element_type)))))

    @emit
    def create_tla_alloc(self, type):
        if not ir.MemRefType.isinstance(type) or not ir.MemRefType(type).has_static_shape:
            raise ValueError("TLA alloc requires a static memref")
        return memref.AllocOp(type, [], []).result

    @emit
    def create_tla_load_scalar(self, source):
        zeros = [constant("index", 0)] * ir.MemRefType(source.type).rank
        return memref.LoadOp(source, zeros).result

    @emit
    def create_tla_store_scalar(self, dest, value):
        zeros = [constant("index", 0)] * ir.MemRefType(dest.type).rank
        memref.StoreOp(value, dest, zeros)

    @emit
    def create_tla_fill(self, dst, value):
        hivm.VBrcOp(None, value, dst, broadcast_dims=ir.DenseI64ArrayAttr.get([]))

    @emit
    def create_tla_pointer_view(self, source, linear, result_type, sizes, strides):
        type = ir.MemRefType(result_type)
        _, _, address_space = str(source.type)[8:-1].partition(",")
        pointee = ir.RankedTensorType.get(type.shape, type.element_type)
        block_type = ir.Type.parse(f"!tt.ptr<{pointee}{', ' + address_space.strip() if address_space else ''}>")
        base = ir.Operation.create("tt.addptr", results=[source.type], operands=[source, linear]).result
        sizes = [constant("i64", size) if isinstance(size, int) else size for size in sizes]
        strides = [constant("i64", stride) if isinstance(stride, int) else stride for stride in strides]
        offsets = [constant("i32", 0) for _ in sizes]
        attrs = {"order": ir.DenseI32ArrayAttr.get(list(reversed(range(type.rank))))}
        if not type.has_static_shape or ir.ShapedType.get_dynamic_size() in type.get_strides_and_offset()[0]:
            attrs["tla.gm_view"] = ir.UnitAttr.get()
        block = ir.Operation.create("tt.make_tensor_ptr", results=[block_type],
                                    operands=[base, *sizes, *strides, *offsets], attributes=attrs)
        view = builtin.UnrealizedConversionCastOp([type], [block.result])
        view.operation.attributes["tla.gm_view"] = ir.UnitAttr.get()
        return view.result

    @emit
    def create_tla_subview(self, source, offsets, sizes, strides):
        mixed = [[item if isinstance(item, int) else index(item)
                  for item in values]
                 for values in (offsets, sizes, strides)]
        dynamic = ir.ShapedType.get_dynamic_size()
        static = [[item if isinstance(item, int) else dynamic for item in values] for values in mixed]
        operands = [[item for item in values if isinstance(item, ir.Value)] for values in mixed]
        source_type = ir.MemRefType(source.type)
        src_strides, src_offset = source_type.get_strides_and_offset()
        result_strides = [dynamic if dynamic in (lhs, rhs) else lhs * rhs for lhs, rhs in zip(src_strides, static[2])]
        result_offset = src_offset
        for offset, stride in zip(static[0], src_strides):
            if result_offset == dynamic or offset == dynamic or stride == dynamic:
                result_offset = dynamic
                break
            result_offset += offset * stride
        layout = ir.StridedLayoutAttr.get(result_offset, result_strides)
        result = ir.MemRefType.get(static[1], source_type.element_type, layout, source_type.memory_space)
        return memref.SubViewOp(result, source, *operands, *static).result

    @emit
    def create_tla_collapse_shape(self, source, result_type, reassociation):
        return memref.CollapseShapeOp(result_type, source, reassociation).result

    @emit
    def create_tla_expand_shape(self, source, result_type, reassociation):
        return memref.ExpandShapeOp(result_type, source, reassociation, [], ir.MemRefType(result_type).shape).result

    @emit
    def create_annotation_mark(self, target, key, value):
        annotation.MarkOp(target, []).operation.attributes[key] = value

    @emit
    def create_scope_op(self, attrs, result_types):
        op = scope.ScopeOp(result_types)
        self._attrs(op, attrs)
        return op

    @emit
    def scope_return(self, values):
        scope.ReturnOp(values)

    def create_tla_stage(self, tasks):
        if len(tasks) == 1:
            return tasks[0]
        insertion = self._builder.get_insertion_point()
        location = self._builder.get_loc()
        try:
            self._builder.set_insertion_point_before(tasks[-1].get_operation())
            stage = self.create_scope_op({}, [])
            body = self.get_scope_entry_block(stage)
            for task in tasks:
                self._native.move_op_to_end(task, body)
            self._builder.set_insertion_point_to_end(body)
            self.scope_return([])
            return stage
        finally:
            self._builder.restore_insertion_point(insertion)
            self._builder.set_loc(location)

    @emit
    def _pipeline_loop(self, stop):
        return scf.ForOp(constant("index", 0), index(stop), constant("index", 1))

    @emit
    def _pipeline_iv(self, value):
        return arith.IndexCastOp(ir.IntegerType.get_signless(64), value).result

    @emit
    def pipeline_yield(self):
        scf.YieldOp([])

    def create_tla_pipeline(self, stop):
        loop = self._pipeline_loop(stop)
        body = self.get_scope_entry_block(loop)
        self._builder.set_insertion_point_to_start(body)
        iv = self._pipeline_iv(body.arg(0))
        bound = self._native.get_integer_constant(stop)
        return loop, iv, bound is None or bound > 1

    def _core(self):
        context = getattr(self._builder, "_tla_context", None)
        return "CUBE" if getattr(context, "core_mode", None) == "cube" else "VECTOR"

    def _pipe(self, pipe, *, barrier=False):
        valid = {"PIPE_S", "PIPE_MTE2", "PIPE_MTE3"}
        core = self._core()
        valid.update({"PIPE_M", "PIPE_MTE1", "PIPE_FIX"} if core == "CUBE" else {"PIPE_V"})
        if pipe not in valid and not (barrier and pipe == "PIPE_ALL"):
            raise ValueError(f"sync pipe {pipe} is not supported by the enclosing {core.lower()} core")
        return ir.Attribute.parse(f"#hivm.pipe<{pipe}>")

    @staticmethod
    def _sync_id(value, limit, name, attr, *, label=None):
        label = label or name
        if isinstance(value, int):
            if not 0 <= value <= limit:
                raise ValueError(f"{label} must be in [0, {limit}]")
            return {f"static_{name}": attr(value)}
        if str(value.type) != "i64":
            raise ValueError(f"{label} must be an i64 scalar")
        return {f"dynamic_{name}": value}

    @emit
    def create_tla_barrier(self, pipe):
        hivm.PipeBarrierOp(self._pipe(pipe, barrier=True))

    @emit
    def _event(self, op, pipe, wait_pipe, event_id):
        ids = self._sync_id(event_id, 7, "event_id", lambda value: ir.Attribute.parse(f"#hivm.event<EVENT_ID{value}>"))
        op(self._pipe(pipe), self._pipe(wait_pipe), **ids)

    def create_tla_set_flag(self, pipe, wait_pipe, event_id):
        self._event(hivm.SetFlagOp, pipe, wait_pipe, event_id)

    def create_tla_wait_flag(self, pipe, wait_pipe, event_id):
        self._event(hivm.WaitFlagOp, pipe, wait_pipe, event_id)

    @emit
    def create_tla_sync_all(self, all_cores):
        mode = hivm.SyncBlockMode.ALL if all_cores else hivm.SyncBlockMode.ALL_VECTOR
        pipe = hivm.PIPE.PIPE_ALL
        hivm.SyncBlockOp(mode, tcube_pipe=pipe if all_cores else None, tvector_pipe=pipe)

    @emit
    def _block_sync(self, is_set, mode, pipe, flag_id):
        core = self._core()
        core_attr = ir.Attribute.parse(f"#hivm.tcore_type<{core}>")
        pipe = self._pipe(pipe)
        if mode == 3:
            op = hivm.SyncIntraBlockSetOp if is_set else hivm.SyncIntraBlockWaitOp
            ids = self._sync_id(flag_id, 31 if core == "CUBE" else 15, "sync_id", integer, label="flagid")
            op(core_attr, pipe, **ids)
        else:
            op = hivm.SyncBlockSetOp if is_set else hivm.SyncBlockWaitOp
            ids = self._sync_id(flag_id, 15, "flag_id", integer, label="flagid")
            op(core_attr, pipe, pipe, tsync_instr_mode=hivm.SyncBlockInstrMode(mode), **ids)

    def create_tla_block_set_flag(self, mode, pipe, flag_id):
        self._block_sync(True, mode, pipe, flag_id)

    def create_tla_block_wait_flag(self, mode, pipe, flag_id):
        self._block_sync(False, mode, pipe, flag_id)

    @emit
    def _buffer_sync(self, op, buf_id, pipe, nonblocking):
        op(self._pipe(pipe), nonblocking, **self._sync_id(buf_id, 31, "buf_id", integer, label="bufid"))

    def create_tla_mutex_lock(self, buf_id, pipe, nonblocking=False):
        self._buffer_sync(hivm.GetBufOp, buf_id, pipe, nonblocking)

    def create_tla_mutex_unlock(self, buf_id, pipe, nonblocking=False):
        self._buffer_sync(hivm.RlsBufOp, buf_id, pipe, nonblocking)

    @emit
    def create_tla_load(self, src, dst, l2_cache_ctrl=None):
        hivm.LoadOp(None, src, dst, eviction_policy=l2_cache_ctrl)

    @emit
    def create_tla_store(self, src, dst):
        hivm.StoreOp(None, src, dst)

    @staticmethod
    def _attrs(op, attrs):
        for name, value in attrs.items():
            if value is not None:
                op.operation.attributes[name] = value

    @emit
    def create_tla_nd2nz(self, src, dst, attrs):
        self._attrs(hivm.ND2NZOp([], src, dst, dst_continuous=True), attrs)

    @emit
    def create_tla_copy(self, src, dst, attrs, pad_value=None):
        self._attrs(hivm.CopyOp(None, src, dst, pad_value=pad_value), attrs)

    @emit
    def create_tla_l12ub(self, src, dst):
        hivm.L12UBOp(None, src, dst)

    @emit
    def create_tla_l12bt(self, src, dst, n):
        hivm.L12BTOp(None, src, dst, index(n))

    @emit
    def create_tla_l12l0(self, src, dst, k_part_idx, k_part, k_part_ceil, k_part_loop, k_part_actual, m, is_transposed):
        hivm.L12L0Op(None, src, dst, k_part_idx, k_part, k_part_ceil, k_part_loop, k_part_actual, m,
                     is_transposed=is_transposed)

    @staticmethod
    def _unit_flags(control, group):
        mode = None if control is None else ir.ArrayAttr.get([hivm.UnitFlagAttr.get(hivm.UNIT_FLAG(control))])
        return {"unit_flag_mode": mode, "unit_flag_group_id": group}

    @emit
    def create_tla_fixpipe(self, src, dst, attrs, quant_scale=None, unit_flag_ctrl=None, unit_flag_group_id=None):
        op = hivm.FixpipeOp(None, src, dst, [], dma_mode=hivm.FixpipeDMAMode.NZ2NZ,
                            pre_quant=hivm.FixpipePreQuantMode.NO_QUANT, pre_relu=hivm.FixpipePreReluMode.NO_RELU,
                            channel_split=False, c0_pad_en=True, quant_scale=quant_scale,
                            **self._unit_flags(unit_flag_ctrl, unit_flag_group_id))
        self._attrs(op, attrs)

    @emit
    def create_tla_get_sub_block_idx(self):
        return hivm.GetSubBlockIdxOp().result

    @emit
    def create_tla_set_ctrl(self, enable, idx):
        hivm.SetCtrlOp(enable, idx)

    @emit
    def create_tla_set_atomic(self, kind, type):
        hivm.SetAtomicOp(hivm.AtomicKind[kind.upper()], type_=ir.TypeAttr.get(type))

    create_hivm_load = create_tla_load
    create_hivm_store = create_tla_store

    @emit
    def create_hivm_debug(self, debugtype, prefix, hex, value):
        hivm.DebugOp(debugtype, prefix, hex, value)

    @emit
    def create_hivm_nd2nz(self, src, dst):
        hivm.ND2NZOp([], src, dst, dst_continuous=True)

    @emit
    def create_hivm_fixpipe(self, src, dst, dma_mode):
        hivm.FixpipeOp(None, src, dst, [], dma_mode=hivm.FixpipeDMAMode[dma_mode.upper()],
                       dual_dst_mode=hivm.FixpipeDualDstMode.NO_DUAL, pre_quant=hivm.FixpipePreQuantMode.NO_QUANT,
                       pre_relu=hivm.FixpipePreReluMode.NO_RELU, channel_split=False)

    @emit
    def create_hivm_mmadl1(self, a, b, c, init_condition, real_m, real_k, real_n, transpose_a=False, transpose_b=False,
                           unit_flag_ctrl=None, unit_flag_group_id=None):
        m, k, n = (constant("index", size) for size in (real_m, real_k, real_n))
        hivm.MmadL1Op([], a, b, constant("i1", init_condition), m, k, n, c, [], [], a_transpose=transpose_a,
                      b_transpose=transpose_b, **self._unit_flags(unit_flag_ctrl, unit_flag_group_id))

    @emit
    def create_hivm_mmadl0(self, a, b, c, init_condition, real_m, real_k, real_n, bias=None, disable_gemv=True,
                           unit_flag_ctrl=None):
        m, k, n = (constant("index", size) for size in (real_m, real_k, real_n))
        init = constant("i1", init_condition) if isinstance(init_condition, bool) else init_condition
        hivm.MmadL0Op([], a, b, m, k, n, c, constant("i1", False), constant("i1", bias is not None), init, [],
                      bias=bias, disable_gemv=disable_gemv, **self._unit_flags(unit_flag_ctrl, None))

    @emit
    def create_hivm_mmadmx(self, a, b, scale_a, scale_b, c, init_condition, real_m, real_k, real_n, lhs_format=None,
                           rhs_format=None, transpose_a=False, transpose_b=False, per_channel_bias=None):
        m, k, n = (constant("index", size) for size in (real_m, real_k, real_n))
        hivm.MmadMxL1Op([], a, b, scale_a, scale_b, constant("i1", init_condition), m, k, n, c, [],
                        lhsFormat=lhs_format, rhsFormat=rhs_format, a_transpose=transpose_a, b_transpose=transpose_b,
                        per_channel_bias=per_channel_bias)

    @emit
    def create_hivm_load_mx_scale(self, src, dst, is_transposed=False):
        hivm.LoadMXScaleOp(None, src, dst, is_transposed=is_transposed)

    @emit
    def _global_barrier(self, cube, all_cores, mixed, wrap):
        core = hivm.TCoreType.CUBE if cube else hivm.TCoreType.VECTOR
        pipe = hivm.PIPE
        src = pipe.PIPE_FIX if cube else pipe.PIPE_MTE3
        dst = pipe.PIPE_S
        modes = hivm.SyncBlockInstrMode
        inter = modes.INTER_BLOCK_SYNCHRONIZATION
        intra = modes.INTRA_BLOCK_SYNCHRONIZATION

        def sync(op, source, flag, mode=inter):
            op(core, source, dst, static_flag_id=integer(flag), tsync_instr_mode=mode)

        def barrier():
            set_flag, wait_flag = hivm.SyncBlockSetOp, hivm.SyncBlockWaitOp
            hivm.PipeBarrierOp(pipe.PIPE_ALL)
            if not all_cores or not mixed:
                flag = (13 if cube else 12) if all_cores else 14
                sync(set_flag, src, flag)
                sync(wait_flag, src, flag)
            elif cube:
                sync(wait_flag, pipe.PIPE_MTE3, 10, intra)
                sync(set_flag, src, 13)
                sync(wait_flag, src, 13)
                sync(set_flag, src, 11, intra)
            else:
                sync(set_flag, src, 10, intra)
                sync(wait_flag, pipe.PIPE_FIX, 11, intra)

        if wrap:
            op = scope.ScopeOp([])
            op.operation.attributes["hivm.tcore_type"] = ir.Attribute.parse(f"#hivm.tcore_type<{core}>")
            with ir.InsertionPoint(op.regions[0].blocks.append()):
                barrier()
                scope.ReturnOp([])
        else:
            barrier()


def lower_sync_all(module, context):
    """Expand global barriers once all kernel scopes and the core mode are known."""
    barriers = []
    module.walk(lambda op: barriers.append(op) if op.get_name() == hivm.SyncBlockOp.OPERATION_NAME else None)
    if not barriers:
        return

    builder = triton_ir.builder(context)
    npuir = NpuirBuilder(builder, context, "")
    module_core = str(module.get_attr("hivm.module_core_type"))
    mixed = module_core == "#hivm.module_core_type<MIX>"
    for op in barriers:
        mode = str(op.get_attr("sync_block_mode"))
        if mode not in {"#hivm.sync_block_mode<ALL>", "#hivm.sync_block_mode<ALL_VECTOR>"}:
            raise ValueError(f"unexpected TLA global barrier mode: {mode}")
        all_cores = mode == "#hivm.sync_block_mode<ALL>"
        enclosing_core = None
        parent = op.get_parent_op()
        while parent is not None:
            if parent.get_attr("hivm.vector_function") is not None:
                raise ValueError("sync_all must be outside SIMD/SIMT scopes")
            enclosing_core = enclosing_core or parent.get_attr("hivm.tcore_type")
            parent = parent.get_parent_op()
        cube = (str(enclosing_core) == "#hivm.tcore_type<CUBE>"
                if enclosing_core is not None else module_core == "#hivm.module_core_type<AIC>")
        if not all_cores and cube:
            raise ValueError("sync_all(False) requires a vector core")
        builder.set_insertion_point_before(op)
        if mixed and enclosing_core is None:
            if all_cores:
                npuir._global_barrier(True, all_cores, mixed, True)
            npuir._global_barrier(False, all_cores, mixed, True)
        else:
            npuir._global_barrier(cube, all_cores, mixed, False)
        op.erase()
