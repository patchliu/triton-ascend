# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Map Triton language objects and launcher ABI to the NPU-IR frontend."""
import functools
from dataclasses import fields, is_dataclass
from enum import Enum, EnumMeta
from types import ModuleType

from npuir import ir, tla as api
from npuir.dialects import hacc, hivm
from npuir.tla import scalar, memory, _frontend as shared
from npuir.tla._kernel import _Kernel as SharedKernel
from npuir.tla._language import constexpr, range, static_range, static_assert, program_id, num_programs, _Grid
from npuir.tla._types import buffer_type, dtype
from npuir.tla._values import _Pointer
from triton import language as tl
from triton.language import pointer_type, str_to_ty
from triton.runtime.jit import JITFunction
from triton.compiler.errors import CompilationError, CompileTimeAssertionFailure

from ._options import preload_override


class _Body(shared._Body):

    def resolve(self, value):
        return _project(value)

    def attribute(self, value, name):
        if name == "dtype" and isinstance(value, _Pointer):
            return _PointerType(value.buffer.dtype)
        try:
            result = super().attribute(value, name)
        except AttributeError:
            if isinstance(value, (ModuleType, EnumMeta)):
                raise NotImplementedError(f"NPU-IR has no interface {name!r}") from None
            raise
        return _select if result is scalar.select else result

    def call(self, op, values, named):
        if getattr(op, "__module__", "") == __name__:
            return op(*values, **named)
        return super().call(op, values, named)

    def report_error(self, error, node):
        kind = CompileTimeAssertionFailure if isinstance(error, AssertionError) else CompilationError
        raise kind(self.source, node, str(error)) from error

    def unsupported(self, message, error_type=SyntaxError):
        raise error_type(message)


class _Kernel(SharedKernel):
    _visitor = _Body
    pointers = ()
    hints = None

    @staticmethod
    def resolve(value):
        return _project(value)

    def _physical_types(self, types):
        return ([buffer_type(
            (None, ), "i8").to_ir()] * 2 + super()._physical_types(types) + [ir.IntegerType.get_signless(32)] * 6)

    def _runtime_arguments(self, entry):
        return entry.arguments[2:-6]

    def _wrap_argument(self, name, value, kind):
        value = super()._wrap_argument(name, value, kind)
        return _Pointer(value, 0) if name in self.pointers else value

    def _grid(self, entry):
        return _Grid(entry, ids=entry.arguments[-6:])

    def _configure_entry(self, module, entry):
        attrs = entry.attributes
        attrs["hacc.entry"] = ir.UnitAttr.get()
        attrs["hacc.function_kind"] = hacc.HACCFuncTypeAttr.get(hacc.HACCFuncType.DEVICE)
        for name, value in {
                "global_kernel": "local", "parallel_mode": "simd", "mix_mode":
                "aiv" if "AIV" in str(attrs["hivm.func_core_type"]) else "mix"
        }.items():
            attrs[name] = ir.StringAttr.get(value)
        for name, index in (("SyncBlockLockArgIdx", 0), ("WorkspaceArgIdx", 1)):
            attrs[name] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), index)
        module.operation.attributes["hacc.mode"] = ir.StringAttr.get("tla")
        if self.hints:
            arguments = [{} for _ in entry.arguments]
            names = tuple(self._signature.parameters)
            for path, hints in self.hints.items():
                if len(path) != 1:
                    raise TypeError("TLA only supports top-level specialization attributes")
                name = names[path[0]]
                if name in self._constexprs:
                    continue
                for key, value in hints:
                    arguments[self._arguments.index(name) + 2][key] = ir.IntegerAttr.get(
                        ir.IntegerType.get_signless(32), value)
            entry.arg_attrs = ir.ArrayAttr.get([ir.DictAttr.get(values) for values in arguments])


class _PointerType:

    def __init__(self, element_ty):
        self.element_ty = element_ty


def _store(pointer, value):
    return scalar.store_scalar(memory.view(pointer, (1, )), value)


def _full(shape, value, kind):
    if shape != ():
        raise TypeError("TLA scalar full() requires shape ()")
    return scalar.cast(value, kind)


def _select(condition, yes, no):
    return scalar.select(scalar.cast(condition, "i1"), yes, no)


_CONTROL = {
    "range": range,
    "static_range": static_range,
    "static_assert": static_assert,
    "constexpr": constexpr,
    "program_id": program_id,
    "num_programs": num_programs,
    "load": scalar.load,
    "full": _full,
    "store": _store,
    "cast": scalar.cast,
    "where": _select,
    "maximum": scalar.maximum,
    "minimum": scalar.minimum,
    "abs": scalar.abs,
    "cdiv": scalar.cdiv,
}


class _Language(ModuleType):

    def __getattr__(self, name):
        if name in _CONTROL:
            return _CONTROL[name]
        return _project(getattr(tl, name))


_language = _Language("triton.language")


@functools.lru_cache(None)
def _helper(function):
    return _Kernel(function)


def _project(value):
    path = getattr(value, "_npuir_path", None)
    if path is not None:
        namespace, _, name = path.rpartition(".")
        return getattr(getattr(api, namespace) if namespace else api, name)
    if isinstance(value, tl.constexpr):
        return _project(value.value)
    if isinstance(value, tl.dtype):
        return dtype(value.name)
    if value is tl:
        return _language
    if value is tl.dtype:
        return dtype
    if value is tl.PropagateNan:
        return scalar.PropagateNan
    if isinstance(value, tl.PropagateNan):
        return scalar.PropagateNan[value.name]
    if isinstance(value, JITFunction):
        if value.noinline:
            raise NotImplementedError("noinline helpers require the native frontend")
        return _helper(value.fn)
    module = getattr(value, "__module__", "")
    if isinstance(value, ModuleType):
        module = value.__name__
    if module == __name__:
        return value
    if module == __package__ or module.startswith(__package__ + "."):
        component = module.rsplit(".", 1)[-1]
        namespace = getattr(api, component, api) if component in ("simd", "cube", "math", "sync") else api
        if isinstance(value, ModuleType):
            return namespace
        if isinstance(value, Enum):
            return getattr(namespace, type(value).__name__)[value.name]
        if is_dataclass(value) and not isinstance(value, type):
            return getattr(namespace,
                           type(value).__name__)(**{f.name: _project(getattr(value, f.name))
                                                    for f in fields(value)})
        name = getattr(value, "__name__", "")
        if name == "select":
            return _select
        result = getattr(namespace, name, None)
        if result is None:
            raise NotImplementedError(f"NPU-IR has no TLA interface {name!r}")
        return result
    if module.startswith("triton.language") and getattr(value, "__name__", "") in _CONTROL:
        return _CONTROL[value.__name__]
    return value


def build_module(fn, signature, constants, options, attrs=None):
    kernel = _Kernel(fn.fn, constexprs=constants)
    kernel.preload = preload_override(options.npuir_extra_options) is not False
    kernel.hints = attrs
    kernel.pointers = set()
    types = []
    for name in kernel._arguments:
        kind = signature[name]
        if isinstance(kind, str):
            kind = str_to_ty(kind, None)
        if isinstance(kind, pointer_type):
            kernel.pointers.add(name)
            kind = buffer_type((None, ), _project(kind.element_ty))
        types.append(_project(kind))
    with ir.Context(), ir.Location.unknown():
        return api.lower(kernel, types, target=options.arch,
                         **{name: _project(value)
                            for name, value in constants.items()})
