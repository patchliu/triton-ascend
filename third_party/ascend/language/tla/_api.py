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
"""Import NPU-IR API results into Triton's independently linked MLIR context.

Only assembly and SSA operands cross this boundary; operation semantics stay
in NPU-IR. No per-operation native binding or temporary function is needed.
"""
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import wraps
from inspect import Parameter, isfunction, signature
import sys
from types import ModuleType

from bishengir import ir, tla as npuir
from bishengir.dialects import arith, builtin, scf
from bishengir.tla import _scope
from bishengir.tla.sync import _collect_manual_sync
from bishengir.tla._values import _Access
from triton.language import core as tl

from .core import buffer, buffer_access, buffer_type, vector, vector_type


def _dtype(kind):
    return tl.dtype(npuir.dtype(kind).name)


def _pointer_view(view, pointer):
    """Translate the NPU-IR view descriptor to Triton's pointer-view boundary."""
    op = view.handle.owner.opview
    bridge = op.source.owner
    i64, i32 = ir.IntegerType.get_signless(64), ir.IntegerType.get_signless(32)

    def constant(ty, value):
        return arith.ConstantOp(ty, ir.IntegerAttr.get(ty, value)).result

    def dimensions(static, dynamic):
        dynamic = iter(dynamic)
        result = []
        for value in static:
            if value == ir.ShapedType.get_dynamic_size():
                result.append(arith.IndexCastOp(i64, next(dynamic)).result)
            else:
                result.append(constant(i64, value))
        return result

    offset, = dimensions(op.static_offsets, op.offsets)
    base = ir.Operation.create("tt.addptr", results=[pointer.type], operands=[pointer, offset]).result
    sizes = dimensions(op.static_sizes, op.sizes)
    strides = dimensions(op.static_strides, op.strides)
    offsets = [constant(i32, 0) for _ in sizes]
    tensor = ir.RankedTensorType.get(view.type.shape, view.type.element_type)
    pointer_type = ir.Type.parse(f"!tt.ptr<{tensor}>")
    block = ir.Operation.create("tt.make_tensor_ptr", results=[pointer_type],
                                operands=[base, *sizes, *strides, *offsets],
                                attributes={"order": ir.DenseI32ArrayAttr.get(list(reversed(range(len(sizes)))))})
    if not view.type.has_static_shape or ir.ShapedType.get_dynamic_size() in op.static_strides:
        block.attributes["tla.gm_view"] = ir.UnitAttr.get()
    result = builtin.UnrealizedConversionCastOp([view.type], [block.result])
    result.operation.attributes["tla.gm_view"] = ir.UnitAttr.get()
    op.operation.erase()
    bridge.erase()
    return npuir.Buffer(result.results[0])


def register_api_modules():
    """Expose NPU-IR APIs under the existing Triton module import paths."""
    from ._decorator import experimental

    sources = {
        "alloc": (npuir.ops, ("alloc",)),
        "view": (npuir.ops, ("view", "subview", "reshape")),
        "fill": (npuir.scalar, ("fill",)),
        "debug": (npuir.debug, ("device_print", "device_assert")),
        "dma": (npuir.dma, npuir.dma.__all__),
        "cube": (npuir.cube, npuir.cube.__all__),
        "simd": (npuir.simd, npuir.simd.__all__),
        "sync": (npuir.sync, npuir.sync.__all__),
    }
    package = sys.modules[__package__]
    for name, (source, names) in sources.items():
        module = ModuleType(f"{__package__}.{name}", source.__doc__)
        module.__package__ = __package__
        module.__all__ = list(names)
        for symbol in names:
            value = getattr(source, symbol)
            setattr(module, symbol, _builtin(value, module.__name__) if isfunction(value) else value)
        sys.modules[module.__name__] = module
        setattr(package, name, module)

    for module, name in ((package.dma, "load_gm_to_l1"), (package.cube, "mmad")):
        setattr(module, name, experimental(
            getattr(module, name),
            when=lambda a, b, *args, **kwargs: a.dtype.is_fp8() or b.dtype.is_fp8(), feature="FP8"))


def _builtin(function, module):

    @wraps(function)
    def call(*args, _semantic=None, **kwargs):
        return _semantic.builder._tla_api.call(function, args, kwargs)

    # This is a Triton API entry, not a transparent decorator: dtype guards
    # must resolve the Triton name rather than unwrap into another package.
    del call.__wrapped__
    call._npuir_function = function
    sig = signature(function)
    call.__signature__ = sig.replace(
        parameters=[*sig.parameters.values(),
                    Parameter("_semantic", Parameter.KEYWORD_ONLY, default=None)])
    call.__module__ = module
    return tl.builtin(call)


@dataclass(frozen=True)
class _Result:
    index: int


class NpuirAPI:

    def __init__(self, builder, native):
        self.builder, self.native = builder, native
        self.ir_context = ir.Context()
        self.ir_context.allow_unregistered_dialects = True
        self.types = {}

    def type(self, factory):
        with self.ir_context, ir.Location.unknown():
            text = str(factory())
        if text not in self.types:
            self.types[text] = self.native.parse_type(text)
        return self.types[text]

    def call(self, function, args, kwargs):
        operands, arguments, pointers = [], {}, []
        with self.ir_context, ir.Location.unknown():
            module = ir.Module.create()
            target = getattr(self.builder.options, "arch", None)
            if target:
                module.operation.attributes["hacc.target"] = ir.Attribute.parse(f'#hacc.target<"{target}">')
            with ir.InsertionPoint(module.body):
                fragment = scf.ExecuteRegionOp([])
            block = fragment.regions[0].blocks.append()

            def convert(value):
                value = tl._unwrap_if_constexpr(value)
                if isinstance(value, tl.dtype):
                    return npuir.dtype(value.name)
                if isinstance(value, (buffer, vector, tl.tensor)):
                    if isinstance(value, tl.tensor) and value.type.is_block():
                        raise TypeError("TLA operations require scalar tensors or tla.vector values")
                    handle = value.handle
                    if handle.id() not in arguments:
                        operands.append(handle)
                        type_ = ir.Type.parse(str(handle.get_type()))
                        if isinstance(value, buffer):
                            storage = ir.MemRefType(type_)
                            type_ = ir.MemRefType.get(storage.shape,
                                                      npuir.dtype(value.dtype.name).ir_type(), storage.layout,
                                                      storage.memory_space)
                        arguments[handle.id()] = block.add_argument(type_, ir.Location.current)
                    raw = arguments[handle.id()]
                    if isinstance(value, buffer):
                        return npuir.Buffer(raw)
                    if isinstance(value, tl.tensor) and value.dtype.is_ptr():
                        pointers.append(raw)
                        kind = npuir.dtype(value.dtype.element_ty.name)
                        ty = npuir.buffer_type((None, ), kind)
                        return npuir.Buffer(builtin.UnrealizedConversionCastOp([ty], [raw]).results[0])
                    return npuir.from_ir(raw, dtype=npuir.dtype(value.dtype.name))
                if isinstance(value, buffer_access):
                    return _Access(convert(value.buffer), tuple(convert(i) for i in value.indices))
                if isinstance(value, (tuple, list, tl.tuple)):
                    return tuple(convert(item) for item in value)
                if isinstance(value, dict):
                    return {key: convert(item) for key, item in value.items()}
                if is_dataclass(value) and not isinstance(value, type):
                    return replace(value,
                                   **{field.name: convert(getattr(value, field.name))
                                      for field in fields(value)})
                return value

            values, result_types = [], []

            def describe(value):
                if isinstance(value, npuir.Buffer):
                    ty = buffer_type(value.shape, _dtype(value.dtype), value.space, value.strides, value.offset)
                elif isinstance(value, npuir.Vector):
                    ty = vector_type(value.shape[0], _dtype(value.dtype))
                elif isinstance(value, npuir.Scalar):
                    ty = _dtype(value.dtype)
                elif isinstance(value, tuple):
                    return tuple(describe(item) for item in value)
                else:
                    return value
                values.append(value.handle)
                result_types.append(ty)
                return _Result(len(values) - 1)

            scope = getattr(self.builder, "_tla_context", None)
            active = (_scope.simd if getattr(scope, "vf_mode", None) == "simd" else
                      _scope.cube if getattr(scope, "core_mode", None) == "cube" else _scope.vector)
            token = _scope._current.set(active if scope is not None else None)
            try:
                with ir.InsertionPoint(block), _collect_manual_sync() as manual_sync:
                    result = function(*convert(args), **convert(kwargs))
                    if function is npuir.view and pointers:
                        result = _pointer_view(result, pointers[0])
                    if "intra" not in manual_sync:
                        for op in block.operations:
                            if op.operation.name == "hivm.hir.pipe_barrier":
                                op.attributes["tla.implicit_sync"] = ir.UnitAttr.get()
                    structure = describe(result)
                    scf.YieldOp(values)
            finally:
                _scope._current.reset(token)
                # Break recursive closures on rejection as well as success;
                # they must not retain Values past the temporary module.
                convert = describe = None
            text = fragment.operation.get_asm(print_generic_op_form=True, use_local_scope=True)
            self.native.restore_insertion_point(self.builder.get_insertion_point())
            self.native.set_loc(self.builder.get_loc())
            handles = self.native.insert_ir_fragment(text, operands)
        results = []
        for ty, handle in zip(result_types, handles):
            if isinstance(ty, buffer_type):
                ty._ir_type = str(handle.get_type())
            results.append(ty._unflatten_ir([handle], 0)[0])

        def rebuild(value):
            if isinstance(value, tuple):
                return tl.tuple([rebuild(item) for item in value])
            return results[value.index] if isinstance(value, _Result) else value

        result = rebuild(structure)
        # Recursive local converters otherwise form cycles retaining native
        # Values beyond their owning temporary module.
        rebuild = None
        return result
