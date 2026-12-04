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
"""Bridge SIMD fragments between independently linked MLIR Python libraries."""
from dataclasses import dataclass
from functools import lru_cache, wraps
from hashlib import sha256
from importlib import metadata, util
from inspect import Parameter, signature
from pathlib import Path

from triton.language import core as tl
from .core import buffer, buffer_access, vector, vector_type


@lru_cache(maxsize=1)
def api_hash():
    # Non-SIMD TLA kernels remain usable without the optional Python package.
    spec = util.find_spec("bishengir")
    if spec is None:
        return ""
    digest = sha256()
    try:
        digest.update(metadata.version("bishengir").encode())
    except metadata.PackageNotFoundError:
        pass  # Source-tree development has no installed distribution metadata.
    for source in sorted(Path(next(iter(spec.submodule_search_locations))).joinpath("tla").glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def wrap(function):

    @wraps(function)
    def call(*args, _semantic=None, **kwargs):
        builder = _semantic.builder
        bridge = getattr(builder, "_npuir_simd", None)
        if bridge is None:
            bridge = builder._npuir_simd = _Bridge(builder)
        return bridge.call(builder, function, args, kwargs)

    # This is a Triton builtin, rather than a decorator transparent to its visitor.
    del call.__wrapped__
    call.__module__ = __package__ + ".simd"
    sig = signature(function)
    call.__signature__ = sig.replace(
        parameters=[*sig.parameters.values(),
                    Parameter("_semantic", Parameter.KEYWORD_ONLY, default=None)])
    return tl.builtin(call)


@dataclass(frozen=True)
class _Result:
    index: int


class _Bridge:

    def __init__(self, builder):
        from bishengir import ir

        self.native = builder._ascend_builder
        self.context = ir.Context()

    def call(self, builder, function, args, kwargs):
        from bishengir import ir, tla as npuir
        from bishengir.dialects import scf

        operands, arguments, values, types = [], {}, [], []
        with self.context, ir.Location.unknown():
            module = ir.Module.create()
            target = getattr(builder.options, "arch", None)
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
                        raise TypeError("SIMD operations require scalar tensors or TLA vectors")
                    handle = value.handle
                    if handle.id() not in arguments:
                        operands.append(handle)
                        type_ = ir.Type.parse(str(handle.get_type()))
                        arguments[handle.id()] = block.add_argument(type_, ir.Location.current)
                    kind = npuir.dtype(value.dtype.name)
                    wrapper = npuir.Buffer if isinstance(
                        value, buffer) else (npuir.Vector if isinstance(value, vector) else npuir.Scalar)
                    return wrapper(arguments[handle.id()], kind)
                if isinstance(value, buffer_access):
                    return convert(value.buffer)[tuple(convert(i) for i in value.indices)]
                if isinstance(value, (tuple, list, tl.tuple)):
                    return tuple(convert(item) for item in value)
                return value

            def collect(value):
                if isinstance(value, npuir.Vector):
                    type_ = vector_type(value.shape[0], tl.dtype(value.dtype.name))
                elif isinstance(value, npuir.Scalar):
                    type_ = tl.dtype(value.dtype.name)
                elif isinstance(value, tuple):
                    return tuple(collect(item) for item in value)
                else:
                    return value
                values.append(value.handle)
                types.append(type_)
                return _Result(len(values) - 1)

            scope = getattr(builder, "_tla_context", None)
            try:
                with ir.InsertionPoint(block), npuir.build_context(
                        core="cube" if getattr(scope, "core_mode", None) == "cube" else "vector",
                        simd=getattr(scope, "vf_mode", None) == "simd",
                ):
                    arguments_ = signature(function).bind(*(convert(v) for v in args),
                                                          **{k: convert(v)
                                                             for k, v in kwargs.items()})
                    if function.__name__ == "vsts":
                        # Triton permits signed/unsigned stores of identical physical type.
                        inputs = arguments_.arguments
                        destination = inputs["ptr"]
                        if isinstance(destination, npuir.BufferAccess):
                            destination = destination.buffer
                        key = "val" if inputs.get("val") is not None else "offsets_or_val"
                        source = inputs[key]
                        if (isinstance(destination, npuir.Buffer) and isinstance(source, npuir.Vector)
                                and source.dtype != destination.dtype and source.dtype.is_int()
                                and destination.dtype.is_int()
                                and source.dtype.primitive_bitwidth == destination.dtype.primitive_bitwidth):
                            inputs[key] = npuir.simd.vbitcast(source, destination.dtype.name)
                    result = function(*arguments_.args, **arguments_.kwargs)
                    structure = collect(result)
                    scf.YieldOp(values)
            finally:
                # Recursive closures must not retain native Values past their module.
                convert = collect = None
            text = fragment.operation.get_asm(print_generic_op_form=True, use_local_scope=True)
            self.native.restore_insertion_point(builder.get_insertion_point())
            self.native.set_loc(builder.get_loc())
            handles = self.native.insert_ir_fragment(text, operands)
        results = [type_._unflatten_ir([handle], 0)[0] for type_, handle in zip(types, handles)]

        def restore(value):
            if isinstance(value, tuple):
                return tl.tuple([restore(item) for item in value])
            return results[value.index] if isinstance(value, _Result) else value

        result = restore(structure)
        restore = None
        return result
