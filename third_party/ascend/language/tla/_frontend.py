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
"""Adapt Triton language values and launcher arguments to the shared TLA AST."""
import ast
import functools
import inspect
import textwrap
from collections import ChainMap
from enum import EnumMeta
from types import ModuleType

from triton import language as tl
from triton.runtime.jit import JITFunction
from triton.compiler.errors import CompilationError, CompileTimeAssertionFailure
from npuir import ir
from npuir.dialects import func, hacc, hivm, scf
from npuir.tla import scalar, memory, simd, scope
from npuir.tla import _frontend as shared
from npuir.tla._language import constexpr, range, static_range, static_assert, program_id, num_programs, _grid
from npuir.tla._types import buffer_type, vector_type, dtype
from npuir.tla._values import Buffer, Scalar, Vector, _Pointer, _Value, _cast, _condition

_Return = shared._Return
_is_compile_time = shared._is_compile_time


class _Grid:
    def __init__(self, entry):
        self.entry = entry

    def bind(self):
        return self.entry.arguments[-6:]


def _constexpr_annotation(annotation, function):
    if annotation is constexpr or annotation is tl.constexpr:
        return True
    if not isinstance(annotation, str):
        return False
    parts = annotation.strip("\"'").split(".")
    namespace = {**function.__globals__, **inspect.getclosurevars(function).nonlocals}
    value = namespace.get(parts[0])
    for name in parts[1:]:
        value = getattr(value, name, None) if isinstance(value, ModuleType) else None
    if value in (constexpr, tl.constexpr) or annotation.strip("\"'") == "constexpr":
        return True
    if parts[-1] == "constexpr":
        raise TypeError(f"cannot resolve constexpr annotation {annotation!r}")
    return False


class _Kernel:

    def __init__(self, function, options=None):
        self.options = options
        self._pointers = set()
        functools.update_wrapper(self, function)
        self.fn = function
        self._signature = inspect.signature(function, eval_str=False)
        parameters = self._signature.parameters.values()
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters):
            raise TypeError("TLA kernels require a fixed parameter list")
        self._constexprs = {p.name for p in parameters if _constexpr_annotation(p.annotation, function)}
        self._arguments = [p.name for p in parameters if p.name not in self._constexprs]
        self._positional = all(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                               for p in self._signature.parameters.values())

    def _bind(self, args, kwargs):
        if (not kwargs and self._positional and len(args) == len(self._signature.parameters)):
            return dict(zip(self._signature.parameters, args))
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return bound.arguments

    @functools.cached_property
    def _source(self):
        lines, start = inspect.getsourcelines(self.__wrapped__)
        source = textwrap.dedent("".join(lines))
        tree = ast.parse(source).body[0]
        if not isinstance(tree, ast.FunctionDef):
            raise TypeError("a TLA kernel must be a synchronous function")
        statements = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
        return statements, inspect.getfile(self.__wrapped__), start, source

    def _body(self, values, module, cores, options=None):
        for name in self._constexprs:
            if not _is_compile_time(values[name]):
                raise TypeError(f"TLA constexpr {name!r} requires a compile-time value")
        function = self.__wrapped__
        statements, file, start, source = self._source
        closure = inspect.getclosurevars(function)
        # Names used only by local annotations can be absent from bytecode.
        namespace = ChainMap(closure.nonlocals, function.__globals__)
        lower = _Body(
            namespace,
            values,
            self._constexprs,
            module,
            cores,
            file,
            start,
            frozenset(function.__code__.co_varnames),
            self.options if options is None else options,
            source,
        )
        try:
            lower.statements(statements)
        except _Return as returned:
            return returned.value
        return None

    def module(self, argument_types, target=None, /, **constants):
        """Lower in the active MLIR context for the optional device target."""
        return self._module(argument_types, constants, target=target)

    def _module(self, argument_types, constants, *, target=None):
        constants = dict(constants)
        argument_types = tuple(argument_types)
        if any(not isinstance(t, (dtype, buffer_type, vector_type)) for t in argument_types):
            raise TypeError("module arguments must be TLA logical types")
        if len(argument_types) != len(self._arguments):
            raise TypeError(f"expected {len(self._arguments)} runtime argument types")
        if constants.keys() - self._constexprs:
            names = ", ".join(sorted(constants.keys() - self._constexprs))
            raise TypeError(f"unknown TLA constexpr arguments: {names}")
        for name in self._constexprs:
            if name not in constants:
                default = self._signature.parameters[name].default
                if default is inspect.Parameter.empty:
                    raise TypeError(f"missing TLA constexpr argument {name!r}")
                constants[name] = default

        file, line = (
            inspect.getfile(self.__wrapped__),
            self.__wrapped__.__code__.co_firstlineno,
        )
        with ir.Location.file(file, line, 1):
            module = ir.Module.create()
            if target is not None:
                module.operation.attributes["hacc.target"] = ir.Attribute.parse(
                    f"#hacc.target<{ir.StringAttr.get(target)}>")
            with ir.InsertionPoint(module.body):
                physical = ([buffer_type((None, ), "i8").to_ir()] * 2 + [type_.to_ir() for type_ in argument_types] +
                            [ir.IntegerType.get_signless(32)] * 6)
                entry = func.FuncOp(self.__name__, (physical, []))
            block = entry.add_entry_block()
            cores = set()
            with ir.InsertionPoint(block):
                values = dict(constants)
                runtime_args = list(block.arguments)[2:]
                for name, value, type_ in zip(self._arguments, runtime_args, argument_types):
                    if isinstance(type_, buffer_type):
                        values[name] = _Pointer(Buffer(value, type_.dtype), 0) if name in self._pointers else Buffer(
                            value, type_.dtype)
                    elif isinstance(type_, vector_type):
                        values[name] = Vector(value, type_.dtype)
                    else:
                        values[name] = Scalar(value, type_)
                grid = _Grid(entry)
                token = _grid.set(grid)
                try:
                    if self._body(values, module, cores) is not None:
                        raise TypeError("TLA kernel entry cannot return a value")
                    func.ReturnOp([])
                finally:
                    _grid.reset(token)
            core = ("MIX" if len(cores) > 1 else "AIC" if hivm.TCoreType.CUBE in cores else "AIV")
            module.operation.attributes["hivm.module_core_type"] = (hivm.TModuleCoreTypeAttr.get(
                hivm.TModuleCoreType[core]))
            entry.attributes["hivm.func_core_type"] = hivm.TFuncCoreTypeAttr.get(hivm.TFuncCoreType[core])
            entry.attributes["hacc.entry"] = ir.UnitAttr.get()
            entry.attributes["hacc.function_kind"] = hacc.HACCFuncTypeAttr.get(hacc.HACCFuncType.DEVICE)
            entry.attributes["global_kernel"] = ir.StringAttr.get("local")
            entry.attributes["parallel_mode"] = ir.StringAttr.get("simd")
            entry.attributes["mix_mode"] = ir.StringAttr.get("aiv" if core == "AIV" else "mix")
            for key, index in (("SyncBlockLockArgIdx", 0), ("WorkspaceArgIdx", 1)):
                entry.attributes[key] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), index)
            module.operation.attributes["hacc.mode"] = ir.StringAttr.get("tla")
            module.operation.verify()
        return module


def _attribute(value, name):
    if isinstance(value, Scalar) and name == "shape":
        return ()
    if isinstance(value, _Pointer) and name == "dtype":
        return _PointerType(value.buffer.dtype)
    if isinstance(value, _PointerType) and name == "element_ty":
        return value.element_ty
    if isinstance(value, scope) and name == "task":
        return value.task
    if name.startswith("_"):
        raise AttributeError(f"unsupported TLA attribute {name!r}")
    if (isinstance(value, (ModuleType, EnumMeta, dtype))
            or any(value is cls for cls in (simd.POS, simd.ROUND, simd.PART, simd.PAT))
            or (isinstance(value, type) and issubclass(value, scope))):
        return _project(getattr(value, name))
    if isinstance(value, _Value) and name in (
            "dtype",
            "type",
            "shape",
            "strides",
            "offset",
            "space",
            "dim",
            "to",
    ):
        return _project(getattr(value, name))
    raise AttributeError(f"unsupported TLA attribute {name!r}")



class _Body(shared._Body):
    def __init__(self, namespace, values, constexprs, module, cores, file, start,
                 local_names, options=None, source=""):
        super().__init__(namespace, values, constexprs, module, cores, file, start, local_names)
        self.options, self.source = options, source

    def child(self):
        return _Body(self.namespace, dict(self.values), self.constexprs, self.module,
                     self.cores, self.file, self.start, self.local_names, self.options, self.source)

    def statements(self, body):
        for node in body:
            try:
                super().statements([node])
            except (TypeError, ValueError, NotImplementedError, SyntaxError, NameError, AssertionError) as error:
                kind = CompileTimeAssertionFailure if isinstance(error, AssertionError) else CompilationError
                raise kind(self.source, node, str(error)) from error

    def expression(self, node):
        if isinstance(node, ast.Name):
            return _project(super().expression(node))
        if isinstance(node, ast.Attribute):
            return _attribute(self.expression(node.value), node.attr)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return self.expression(node.left) ** self.expression(node.right)
        if isinstance(node, ast.Call):
            op = self.expression(node.func)
            if any(kw.arg is None for kw in node.keywords):
                raise SyntaxError("TLA calls do not support **kwargs unpacking")
            values = [self.expression(arg) for arg in node.args]
            named = {kw.arg: self.expression(kw.value) for kw in node.keywords}
            if isinstance(op, _Kernel):
                return op._body(op._bind(values, named), self.module, self.cores, self.options)
            if op in (min, max) and any(isinstance(v, Scalar) for v in values):
                if len(values) != 2 or named:
                    raise TypeError("runtime min/max expects two scalars")
                return scalar._extrema(*values, scalar.PropagateNan.NONE, op is max)
            if callable(op) and (op in shared._BUILTINS.values() or op in _CONTROL.values()
                                 or getattr(op, "__module__", "").startswith("npuir.tla")
                                 or (inspect.ismethod(op) and isinstance(op.__self__, (Buffer, Scalar, dtype)))):
                named.pop("_semantic", None)
                return op(*values, **named)
            raise SyntaxError("unsupported TLA call")
        return super().expression(node)


class _PointerType:

    def __init__(self, element_ty):
        self.element_ty = element_ty


def _load(pointer, mask=None, other=None):
    if mask is None or mask is True:
        return scalar.load(pointer)
    kind = pointer.dtype if isinstance(pointer, Buffer) else pointer.buffer.dtype
    if mask is False:
        return scalar.cast(0 if other is None else other, kind)
    operation = scf.IfOp(_condition(scalar.cast(mask, "i1")), [kind.to_ir()], hasElse=True)
    with ir.InsertionPoint(operation.then_block):
        scf.YieldOp([scalar.load(pointer).handle])
    with ir.InsertionPoint(operation.else_block):
        scf.YieldOp([scalar.cast(0 if other is None else other, kind).handle])
    return Scalar(operation.results[0], kind)


def _store(pointer, value):
    return scalar.store_scalar(memory.view(pointer, (1, )), value)


def _full(shape, value, kind):
    if shape != ():
        raise TypeError("TLA scalar full() requires shape ()")
    return scalar.cast(value, kind)


_CONTROL = {
    "range": range,
    "static_range": static_range,
    "static_assert": static_assert,
    "constexpr": constexpr,
    "program_id": program_id,
    "num_programs": num_programs,
    "load": _load,
    "full": _full,
    "store": _store,
    "cast": scalar.cast,
    "where": scalar.select,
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
    if isinstance(value, tl.constexpr):
        return _project(value.value)
    if isinstance(value, tl.dtype):
        return dtype(value.name)
    if value is tl:
        return _language
    if getattr(value, "__module__", "").startswith("triton.language") and getattr(value, "__name__", None) in _CONTROL:
        return _CONTROL[value.__name__]
    if value is tl.constexpr:
        return constexpr
    if value is tl.dtype:
        return dtype
    if value is tl.PropagateNan:
        return scalar.PropagateNan
    if isinstance(value, tl.PropagateNan):
        return scalar.PropagateNan[value.name]
    if isinstance(value, JITFunction):
        if value.noinline:
            raise ValueError("TLA helpers must be inlined")
        return _helper(value.fn)
    return value
