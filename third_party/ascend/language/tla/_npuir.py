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
"""Dispatch TLA declarations through typed NPU-IR fragments."""
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import cache, wraps
from hashlib import sha256
from importlib import import_module
from importlib.machinery import PathFinder
from inspect import signature
from pathlib import Path
import sys

from triton.language import core as tl
from .core import buffer, buffer_access, buffer_type, vector, vector_type


@cache
def package():
    """Select one provider for this process, preferring the bundled package."""
    from triton.backends.ascend import compiler

    directory = Path(compiler.__file__).parent / "bishengir/lib/python"
    if not (directory / "npuir/__init__.py").is_file():
        directory /= f"cp{sys.version_info.major}{sys.version_info.minor}{sys.abiflags}"
    if (directory / "npuir/__init__.py").is_file():

        class BundledFinder:

            @staticmethod
            def find_spec(fullname, path=None, target=None):
                if fullname == "npuir":
                    return PathFinder.find_spec(fullname, [str(directory)])

        finder = BundledFinder()
        sys.meta_path.insert(0, finder)
        try:
            provider = import_module("npuir")
        finally:
            sys.meta_path.remove(finder)
        if provider.__file__ is None or Path(
                provider.__file__).resolve() != (directory / "npuir/__init__.py").resolve():
            raise ImportError("TLA's bundled NPU-IR conflicts with the already imported npuir package")
        return provider
    try:
        return import_module("npuir")
    except ModuleNotFoundError as error:
        if error.name != "npuir":
            raise
        raise ImportError("TLA requires an NPU-IR package with Python fragment APIs") from error


@cache
def cache_key():
    """Fingerprint the selected API once; providers are immutable in a process."""
    from triton.backends.ascend import compiler

    root = Path(package().__file__).parent
    executable, _ = compiler._get_npucompiler_path()
    toolchain = Path(executable).parent.parent
    groups = [
        ("api", root,
         [root / "_build_info.json", *sorted(root.rglob("*.py")), *sorted((root / "_mlir_libs").glob("*.so"))]),
        ("toolchain", toolchain, [
            Path(executable), toolchain / "bin/hivmc", toolchain / "bin/hivmc-a5", *sorted(
                (toolchain / "lib").glob("*.bc"))
        ]),
    ]
    digest = sha256()
    for category, base, paths in groups:
        for path in paths:
            if path.is_file():
                digest.update(f"{category}/{path.relative_to(base)}".encode())
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
    return digest.hexdigest()


@cache
def _api():
    package()
    api = import_module("npuir.tla")
    if not hasattr(api, "build_fragment"):
        raise ImportError("The selected NPU-IR package does not provide build_fragment")
    from triton._C.libtriton import ascend

    return api, import_module("npuir.ir"), ascend


@cache
def _interface(path):
    api, _, _ = _api()
    target = api
    for name in path.split("."):
        target = getattr(target, name)
    return api, import_module(target.__module__), target


def _convert(value, api, namespace, argument, operands, inputs):
    value = tl._unwrap_if_constexpr(value)
    if isinstance(value, tl.dtype):
        if value.is_ptr() or value.is_block():
            raise TypeError(f"NPU-IR interfaces require scalar dtypes; got {value}")
        return api.dtype(value.name)
    if isinstance(value, tl.PropagateNan):
        return api.PropagateNan[value.name]
    if isinstance(value, Enum):
        kind = getattr(namespace, type(value).__name__, None) or getattr(api, type(value).__name__, None)
        if kind is None:
            module = type(value).__module__.rsplit(".", 1)[-1]
            kind = getattr(import_module(f"npuir.tla.{module}"), type(value).__name__)
        return kind[value.name] if value.name in kind.__members__ else kind(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        kind = getattr(api, type(value).__name__)
        return kind(
            **{
                field.name: _convert(getattr(value, field.name), api, namespace, argument, operands, inputs)
                for field in fields(value)
            })
    if isinstance(value, (buffer, vector, tl.tensor)):
        if isinstance(value, tl.tensor) and (value.type.is_block() or value.dtype.is_ptr()):
            raise TypeError("NPU-IR interfaces require scalar tensors or TLA values")
        handle = value.handle
        if handle.id() not in inputs:
            operands.append(handle)
            inputs[handle.id()] = argument(str(handle.get_type()))
        if isinstance(value, buffer):
            wrapper = api.Buffer
        elif isinstance(value, vector):
            wrapper = api.Vector
        else:
            wrapper = api.Scalar
        return wrapper(inputs[handle.id()], api.dtype(value.dtype.name))
    if isinstance(value, buffer_access):
        return _convert(value.buffer, api, namespace, argument, operands,
                        inputs)[tuple(_convert(i, api, namespace, argument, operands, inputs) for i in value.indices)]
    if isinstance(value, (tuple, list, tl.tuple)):
        return tuple(_convert(item, api, namespace, argument, operands, inputs) for item in value)
    return value


def _restore(value, handles, api):
    if isinstance(value, (tuple, list)):
        return tl.tuple([
            item if isinstance(item, tl.base_value) else tl.constexpr(item)
            for item in (_restore(v, handles, api) for v in value)
        ])
    if not isinstance(value, api.FragmentResult):
        return value
    spec = value.type
    if isinstance(spec, api.dtype):
        kind = tl.dtype(spec.name)
    elif isinstance(spec, api.vector_type):
        kind = vector_type(spec.lanes, tl.dtype(spec.dtype.name))
    else:
        kind = buffer_type(spec.shape, tl.dtype(spec.dtype.name), spec.space, spec.strides, spec.offset)
    return kind._unflatten_ir([handles[value.index]], 0)[0]


def _fragment(function, args, kwargs, semantic, *, api=None, namespace=None):
    default_api, ir, ascend = _api()
    api = default_api if api is None else api
    namespace = import_module(function.__module__) if namespace is None else namespace
    builder = semantic.builder
    context = getattr(builder, "_npuir_context", None)
    if context is None:
        context = builder._npuir_context = ir.Context()
    operands = []

    def emit(argument):
        inputs = {}
        return function(
            *(_convert(value, api, namespace, argument, operands, inputs) for value in args),
            **{name: _convert(value, api, namespace, argument, operands, inputs)
               for name, value in kwargs.items()})

    scope = getattr(builder, "_tla_context", None)
    target = getattr(getattr(builder, "options", None), "arch", None)
    fragment = api.build_fragment(emit, context=context, target=target,
                                  core="cube" if getattr(scope, "core_mode", None) == "cube" else "vector",
                                  simd=getattr(scope, "vf_mode", None) == "simd", in_scope=scope is not None)
    if fragment.target != target:
        raise ValueError(f"NPU-IR fragment target {fragment.target!r} does not match {target!r}")
    native = builder._ascend_builder
    native.restore_insertion_point(builder.get_insertion_point())
    native.set_loc(builder.get_loc())
    handles = ascend.ir.insert_ir_fragment(native, fragment.ir, operands)

    return _restore(fragment.result, handles, api)


def call(path, *args, semantic, **kwargs):
    """Forward a frontend-adapted call through the same fragment bridge."""
    api, namespace, function = _interface(path)
    return _fragment(function, args, kwargs, semantic, api=api, namespace=namespace)


def npuir(declaration):
    """Keep the public signature while NPU-IR owns the operation body."""
    module = declaration.__module__.rsplit(".", 1)[-1]
    path = declaration.__name__
    if module in ("simd", "cube", "math", "sync"):
        path = f"{module}.{path}"
    sig = signature(declaration)

    @wraps(declaration)
    def dispatch(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        semantic = bound.arguments.pop("_semantic")
        bound.arguments.pop("_generator", None)
        return call(path, *bound.args, semantic=semantic, **bound.kwargs)

    # The AST visitor must call the dispatcher, never unwrap to the empty declaration.
    del dispatch.__wrapped__
    dispatch.__signature__ = sig
    dispatch._npuir_path = path
    return tl.builtin(dispatch)
