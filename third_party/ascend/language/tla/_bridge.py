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
"""Temporary IR interchange for incrementally migrated NPU-IR builders."""
from functools import wraps
from inspect import Parameter, signature

from triton.language import core as tl
from .core import buffer, buffer_access, buffer_type, vector, vector_type


def bind(function):
    """Adapt an NPU-IR TLA interface to the existing Triton AST value protocol."""

    @wraps(function)
    def call(*args, _semantic=None, **kwargs):
        builder = _semantic.builder
        owner = getattr(builder, "_tla_module", builder)
        context = getattr(owner, "_npuir_context", None)
        if context is None:
            from bishengir import ir

            context = owner._npuir_context = ir.Context()
        from bishengir import tla as npuir

        operands = []

        def emit(argument):
            arguments = {}

            def convert(value):
                value = tl._unwrap_if_constexpr(value)
                if isinstance(value, tl.dtype):
                    return npuir.dtype(value.name)
                if isinstance(value, (buffer, vector, tl.tensor)):
                    if isinstance(value, tl.tensor) and value.type.is_block():
                        raise TypeError("NPU-IR interfaces require scalar tensors or TLA values")
                    handle = value.handle
                    if handle.id() not in arguments:
                        operands.append(handle)
                        arguments[handle.id()] = argument(str(handle.get_type()))
                    kind = npuir.dtype(value.dtype.name)
                    wrapper = npuir.Buffer if isinstance(
                        value, buffer) else (npuir.Vector if isinstance(value, vector) else npuir.Scalar)
                    return wrapper(arguments[handle.id()], kind)
                if isinstance(value, buffer_access):
                    return convert(value.buffer)[tuple(convert(i) for i in value.indices)]
                if isinstance(value, (tuple, list, tl.tuple)):
                    return tuple(convert(item) for item in value)
                return value

            try:
                return function(*(convert(v) for v in args), **{k: convert(v) for k, v in kwargs.items()})
            finally:
                convert = None

        scope = getattr(builder, "_tla_context", None)
        fragment = npuir.build_fragment(emit, context=context, target=getattr(builder.options, "arch", None),
                                        core="cube" if getattr(scope, "core_mode", None) == "cube" else "vector",
                                        simd=getattr(scope, "vf_mode", None) == "simd")
        native = builder._ascend_builder
        native.restore_insertion_point(builder.get_insertion_point())
        native.set_loc(builder.get_loc())
        handles = native.insert_ir_fragment(fragment.ir, operands)

        def restore(value):
            if isinstance(value, tuple):
                values = [restore(item) for item in value]
                return tl.tuple([v if isinstance(v, tl.base_value) else tl.constexpr(v) for v in values])
            if not isinstance(value, npuir.FragmentResult):
                return value
            spec = value.type
            if isinstance(spec, npuir.dtype):
                type_ = tl.dtype(spec.name)
            elif isinstance(spec, npuir.vector_type):
                type_ = vector_type(spec.lanes, tl.dtype(spec.dtype.name))
            else:
                type_ = buffer_type(spec.shape, tl.dtype(spec.dtype.name), spec.space, spec.strides, spec.offset)
            return type_._unflatten_ir([handles[value.index]], 0)[0]

        try:
            return restore(fragment.result)
        finally:
            restore = None

    # Triton's visitor must call this builtin, not unwrap it to the NPU-IR function.
    del call.__wrapped__
    sig = signature(function)
    parameters = list(sig.parameters.values())
    index = next((i for i, p in enumerate(parameters) if p.kind == Parameter.VAR_KEYWORD), len(parameters))
    parameters.insert(index, Parameter("_semantic", Parameter.KEYWORD_ONLY, default=None))
    call.__signature__ = sig.replace(parameters=parameters)
    return tl.builtin(call)
