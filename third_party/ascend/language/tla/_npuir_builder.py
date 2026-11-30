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
"""Import NPU-IR operations at Triton's active insertion point."""

from bishengir import ir
from bishengir.dialects import arith, builtin, hivm, scf
from bishengir.tla import ops

from triton._C.libtriton import ir as triton_ir
from triton._C.libtriton.ascend import ir as ascend_ir


class NpuirBuilder:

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

    def emit(self, build, *args, **kwargs):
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
                result = build(*convert(args), **convert(kwargs))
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

    def create_type(self, factory, *args):
        with self._context, ir.Location.unknown():
            args = [ir.Type.parse(str(arg)) if isinstance(arg, triton_ir.type) else arg for arg in args]
            return self._native.parse_type(str(factory(*args)))

    def create_tla_pointer_view(self, *args):
        return self.emit(_pointer_view, *args)

    def create_tla_stage(self, tasks):
        if len(tasks) == 1:
            return tasks[0]
        insertion = self._builder.get_insertion_point()
        location = self._builder.get_loc()
        try:
            self._builder.set_insertion_point_before(tasks[-1].get_operation())
            stage = self.emit(ops.create_scope_op, {}, [])
            body = self.get_scope_entry_block(stage)
            for task in tasks:
                self._native.move_op_to_end(task, body)
            self._builder.set_insertion_point_to_end(body)
            self.emit(ops.scope_return, [])
            return stage
        finally:
            self._builder.restore_insertion_point(insertion)
            self._builder.set_loc(location)

    def create_tla_pipeline(self, stop):
        loop = self.emit(ops.pipeline_loop, stop)
        body = self.get_scope_entry_block(loop)
        self._builder.set_insertion_point_to_start(body)
        iv = self.emit(ops.pipeline_iv, body.arg(0))
        bound = self._native.get_integer_constant(stop)
        return loop, iv, bound is None or bound > 1


def _pointer_view(source, linear, result_type, sizes, strides):
    type = ir.MemRefType(result_type)
    _, _, address_space = str(source.type)[8:-1].partition(",")
    pointee = ir.RankedTensorType.get(type.shape, type.element_type)
    block_type = ir.Type.parse(f"!tt.ptr<{pointee}{', ' + address_space.strip() if address_space else ''}>")
    base = ir.Operation.create("tt.addptr", results=[source.type], operands=[source, linear]).result
    i64 = ir.IntegerType.get_signless(64)
    sizes = [arith.ConstantOp(i64, size).result if isinstance(size, int) else size for size in sizes]
    strides = [arith.ConstantOp(i64, stride).result if isinstance(stride, int) else stride for stride in strides]
    offsets = [arith.ConstantOp(ir.IntegerType.get_signless(32), 0).result for _ in sizes]
    attrs = {"order": ir.DenseI32ArrayAttr.get(list(reversed(range(type.rank))))}
    if not type.has_static_shape or ir.ShapedType.get_dynamic_size() in type.get_strides_and_offset()[0]:
        attrs["tla.gm_view"] = ir.UnitAttr.get()
    block = ir.Operation.create("tt.make_tensor_ptr", results=[block_type], operands=[base, *sizes, *strides, *offsets],
                                attributes=attrs)
    view = builtin.UnrealizedConversionCastOp([type], [block.result])
    view.operation.attributes["tla.gm_view"] = ir.UnitAttr.get()
    return view.result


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
                npuir.emit(ops.global_barrier, True, all_cores, mixed, True)
            npuir.emit(ops.global_barrier, False, all_cores, mixed, True)
        else:
            npuir.emit(ops.global_barrier, cube, all_cores, mixed, False)
        op.erase()
