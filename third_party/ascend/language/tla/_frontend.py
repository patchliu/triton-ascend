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
from functools import reduce
import inspect
import textwrap
from collections import ChainMap
from enum import Enum, EnumMeta
from dataclasses import fields, is_dataclass
from types import ModuleType, SimpleNamespace

from npuir import ir, tla as api
from npuir.dialects import func, hacc, hivm, scf, scope as scope_ir
from npuir.passmanager import PassManager
from npuir.passes import builtin
from npuir.tla import scalar, memory, _frontend as shared
from npuir.tla._kernel import _Kernel as SharedKernel
from npuir.tla._scope import _Pipeline
from npuir.tla._language import constexpr, range, static_range, static_assert, program_id, num_programs, _grid
from npuir.tla._types import buffer_type, vector_type, dtype, _promote
from npuir.tla._values import Buffer, Scalar, Vector, _Pointer, _condition, _scalar_dtype
from triton import language as tl
from triton.language import pointer_type, str_to_ty
from triton.runtime.jit import JITFunction
from triton.compiler.errors import CompilationError, CompileTimeAssertionFailure

from ._npuir import Unsupported
from ._options import _PIPELINE_MODE, _PRELOAD_LOOP, preload_override

_Return = shared._Return
_is_compile_time = shared._is_compile_time


class _Grid:

    def __init__(self, entry):
        self.entry = entry

    def bind(self):
        return self.entry.arguments[-6:]


class _Kernel(SharedKernel):

    def __init__(self, function):
        self._pointers = set()
        functools.update_wrapper(self, function)
        self.fn = function
        self._signature = inspect.signature(function, eval_str=False)
        self._constexprs = {
            p.name
            for p in self._signature.parameters.values()
            if p.annotation in (constexpr, tl.constexpr)
            or isinstance(p.annotation, str) and p.annotation.strip("\"'").split(".")[-1] == "constexpr"
        }
        self._arguments = [p for p in self._signature.parameters if p not in self._constexprs]

    @functools.cached_property
    def _source_text(self):
        return textwrap.dedent(inspect.getsource(self.fn))

    def _body(self, values, module, cores):
        for name in self._constexprs:
            if not _is_compile_time(values[name]):
                raise TypeError(f"TLA constexpr {name!r} requires a compile-time value")
        function = self.__wrapped__
        statements, file, start = self._source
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
            self._source_text,
        )
        try:
            lower.statements(statements)
        except _Return as returned:
            return returned.value
        return None

    def module(self, argument_types, target=None, **constants):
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


class _Body(shared._Body):

    def __init__(self, namespace, values, constexprs, module, cores, file, start, local_names, source):
        super().__init__(namespace, values, constexprs, module, cores, file, start, local_names)
        self.source = source
        self._iteration = None

    def child(self):
        child = _Body(self.namespace, dict(self.values), self.constexprs, self.module, self.cores, self.file,
                      self.start, self.local_names, self.source)
        child._iteration = self._iteration
        return child

    def loop(self, name, iterator, body):
        # The shared visitor uses i64 internally; expose Triton's promoted dtype.
        if isinstance(iterator, range):
            kind = reduce(_promote, map(_scalar_dtype, (iterator.start, iterator.stop, iterator.step)))
        elif isinstance(iterator, _Pipeline):
            kind = _scalar_dtype(iterator.num_iters)
        else:
            return super().loop(name, iterator, body)
        self._iteration = name, kind
        try:
            return super().loop(name, iterator, body)
        finally:
            self._iteration = None

    def region(self, body):
        if self._iteration is not None:
            name, kind = self._iteration
            self.values[name] = scalar.cast(self.values[name], kind)
            self._iteration = None
        return super().region(body)

    def statements(self, body):
        for node in body:
            try:
                super().statements([node])
            except (TypeError, ValueError, NotImplementedError, SyntaxError, NameError, AssertionError) as error:
                kind = CompileTimeAssertionFailure if isinstance(error, AssertionError) else CompilationError
                raise kind(self.source, node, str(error)) from error

    def _finish_if(self, operation, results):
        if any(isinstance(value, Vector) for branch in results for value in branch):
            raise Unsupported("dynamic vector joins require native TLA")
        return super()._finish_if(operation, results)

    def _yield(self, child, names, initial):
        # Triton permits sign-only changes to loop-carried vector values.
        # The shared visitor intentionally requires one logical dtype.
        for name, before in zip(names, initial):
            after = child.values[name]
            if (isinstance(before, Vector) and isinstance(after, Vector) and before.type == after.type
                    and before.dtype != after.dtype):
                raise Unsupported("loop-carried vector signedness requires native TLA")
        return super()._yield(child, names, initial)

    def expression(self, node):
        if isinstance(node, ast.Name):
            return _project(super().expression(node))
        if isinstance(node, ast.Attribute):
            value = self.expression(node.value)
            if node.attr == "shape" and isinstance(value, Scalar):
                return ()
            if node.attr == "dtype" and isinstance(value, _Pointer):
                return _PointerType(value.buffer.dtype)
            try:
                result = _project(shared._attribute(value, node.attr))
            except AttributeError:
                if isinstance(value, (ModuleType, EnumMeta)):
                    raise Unsupported(f"NPU-IR has no interface {node.attr!r}") from None
                raise
            return _select if result is scalar.select else _store_scalar if result is scalar.store_scalar else result
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return self.expression(node.left)**self.expression(node.right)
        if isinstance(node, ast.Call):
            op = self.expression(node.func)
            if any(kw.arg is None for kw in node.keywords):
                raise Unsupported("TLA calls with **kwargs require the native frontend")
            values = [self.expression(arg) for arg in node.args]
            named = {kw.arg: self.expression(kw.value) for kw in node.keywords}
            if isinstance(op, _Kernel):
                return op._body(op._bind(values, named), self.module, self.cores)
            if op in (min, max) and any(isinstance(v, Scalar) for v in values):
                if len(values) != 2 or named:
                    raise TypeError("runtime min/max expects two scalars")
                return scalar._extrema(*values, scalar.PropagateNan.NONE, op is max)
            if callable(op) and (op in shared._BUILTINS.values() or op in _CONTROL.values() or op is _store_scalar
                                 or getattr(op, "__module__", "").startswith("npuir.tla") or
                                 (inspect.ismethod(op) and isinstance(op.__self__, (Buffer, Scalar, Vector, dtype)))):
                named.pop("_semantic", None)
                return op(*values, **named)
            raise Unsupported(f"native TLA callable: {op!r}")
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
    return _store_scalar(memory.view(pointer, (1, )), value)


def _full(shape, value, kind):
    if shape != ():
        raise TypeError("TLA scalar full() requires shape ()")
    return scalar.cast(value, kind)


def _store_scalar(buf, value, *, bypass_dcache=True):
    # Triton store semantics include conversion to the destination element type.
    return scalar.store_scalar(buf, scalar.cast(value, buf.dtype), bypass_dcache=bypass_dcache)


def _select(condition, yes, no):
    return scalar.select(scalar.cast(condition, "i1"), yes, no)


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
            raise Unsupported("noinline helpers require the native frontend")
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
        if name == "store_scalar":
            return _store_scalar
        result = getattr(namespace, name, None)
        if result is None:
            raise Unsupported(f"NPU-IR has no TLA interface {name!r}")
        return result
    if module.startswith("triton.language") and getattr(value, "__name__", "") in _CONTROL:
        return _CONTROL[value.__name__]
    return value


def _operations(op):
    yield op.operation
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield from _operations(child)


def build_module(fn, signature, constants, options, attrs=None):
    constants = {name: _project(value) for name, value in constants.items()}
    kernel = _Kernel(fn.fn)
    kernel._constexprs.update(constants)
    kernel._arguments = [name for name in fn.arg_names if name not in kernel._constexprs]
    types = []
    for name in kernel._arguments:
        kind = signature[name]
        if isinstance(kind, str):
            kind = str_to_ty(kind, None)
            if isinstance(kind, pointer_type):
                kernel._pointers.add(name)
                kind = buffer_type((None, ), _project(kind.element_ty))
            else:
                kind = _project(kind)
        elif hasattr(kind, "_spec"):
            kind = kind._spec
        types.append(kind)
    with ir.Context(), ir.Location.unknown():
        module = kernel.module(types, getattr(options, "arch", None), **constants)
        if preload_override(options.npuir_extra_options) is False and _PIPELINE_MODE in module.operation.attributes:
            module.operation.attributes[_PIPELINE_MODE] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
            for op in _operations(module.operation):
                for name in (_PRELOAD_LOOP, "hivm.preload_num", "hivm.max_preload_num"):
                    if name in op.attributes:
                        del op.attributes[name]
                        if name == "hivm.preload_num":
                            del op.attributes["no_inline"]
        entry = next(iter(module.body.operations))
        # Keep the specialization hints emitted by the ordinary Triton frontend.
        argument_attrs = [{} for _ in entry.arguments]
        for path, hints in (attrs or {}).items():
            if len(path) != 1:
                raise TypeError("TLA only supports top-level specialization attributes")
            name = fn.arg_names[path[0]]
            if name in kernel._constexprs:
                continue
            index = kernel._arguments.index(name) + 2
            for attr_name, value in hints:
                argument_attrs[index][attr_name] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), value)
        if attrs:
            entry.arg_attrs = ir.ArrayAttr.get([ir.DictAttr.get(values) for values in argument_attrs])
        return module


def _features(module):
    operations = tuple(_operations(module.operation))
    names = {op.name for op in operations}
    intra = {"hivm.hir.set_flag", "hivm.hir.wait_flag", "hivm.hir.pipe_barrier", "hivm.hir.get_buf", "hivm.hir.rls_buf"}
    cross = {
        "hivm.hir.sync_block", "hivm.hir.sync_block_set", "hivm.hir.sync_block_wait", "hivm.hir.sync_intra_block_set",
        "hivm.hir.sync_intra_block_wait"
    }
    attributes = module.operation.attributes
    return SimpleNamespace(
        has_intra_core_sync=any(op.name in intra and "tla.implicit_sync" not in op.attributes for op in operations),
        has_cross_core_sync=bool(names & cross),
        has_unit_flag=any("unit_flag" in str(attr) and "ENABLED" in str(attr)
                          for op in operations
                          for attr in op.attributes),
        has_multi_buffer=any("hivm.multi_buffer" in op.attributes for op in operations),
        uses_pipeline=_PIPELINE_MODE in attributes,
        pipeline_preload=bool(ir.IntegerAttr(attributes[_PIPELINE_MODE]).value)
        if _PIPELINE_MODE in attributes else None,
    )


def _lower_barriers(module):
    mixed = "MIX" in str(module.operation.attributes["hivm.module_core_type"])
    for op in list(_operations(module.operation)):
        if op.name != "hivm.hir.sync_block":
            continue
        vector_only = "ALL_VECTOR" in str(op.attributes["sync_block_mode"])
        parent, core = op.parent, None
        while parent is not None:
            if "hivm.vector_function" in parent.attributes:
                raise ValueError("sync_all must be outside SIMD scopes")
            if core is None and "hivm.tcore_type" in parent.attributes:
                core = "CUBE" in str(parent.attributes["hivm.tcore_type"])
            parent = parent.parent
        if core is None and not mixed:
            core = "AIC" in str(module.operation.attributes["hivm.module_core_type"])
        if vector_only and core:
            raise ValueError("sync_all(False) requires a vector core")

        def emit(cube):
            target = hivm.TCoreType.CUBE if cube else hivm.TCoreType.VECTOR
            src = hivm.PIPE.PIPE_FIX if cube else hivm.PIPE.PIPE_MTE3
            dst = hivm.PIPE.PIPE_S
            hivm.PipeBarrierOp(hivm.PIPE.PIPE_ALL)

            def event(setting, pipe, flag, mode):
                (hivm.SyncBlockSetOp if setting else hivm.SyncBlockWaitOp)(
                    target, pipe, dst, static_flag_id=ir.IntegerAttr.get(ir.IntegerType.get_signless(64), flag),
                    tsync_instr_mode=hivm.SyncBlockInstrMode(mode))

            if vector_only or not mixed:
                flag = 14 if vector_only else 13 if cube else 12
                event(True, src, flag, 0)
                event(False, src, flag, 0)
            elif cube:
                event(False, hivm.PIPE.PIPE_MTE3, 10, 2)
                event(True, src, 13, 0)
                event(False, src, 13, 0)
                event(True, src, 11, 2)
            else:
                event(True, src, 10, 2)
                event(False, hivm.PIPE.PIPE_FIX, 11, 2)

        with ir.InsertionPoint(op):
            if core is None:
                for cube in ((False, ) if vector_only else (True, False)):
                    scope = scope_ir.ScopeOp([])
                    scope.operation.attributes["hivm.tcore_type"] = hivm.TCoreTypeAttr.get(
                        hivm.TCoreType.CUBE if cube else hivm.TCoreType.VECTOR)
                    with ir.InsertionPoint(scope.regions[0].blocks.append()):
                        emit(cube)
                        scope_ir.ReturnOp([])
            else:
                emit(core)
        op.erase()


def lower_module(module):
    with module.context, ir.Location.unknown():
        _lower_barriers(module)
        for op in _operations(module.operation):
            if "tla.implicit_sync" in op.attributes:
                del op.attributes["tla.implicit_sync"]
        if _PIPELINE_MODE in module.operation.attributes:
            del module.operation.attributes[_PIPELINE_MODE]
        PassManager.parse(f"builtin.module({builtin.canonicalize()})").run(module.operation)
        module.operation.verify()
    return module
