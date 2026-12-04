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
"""Build a complete NPU-IR kernel and preserve the Triton launcher ABI."""
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from npuir import ir
from npuir.dialects import hivm, scope as scope_ir
from npuir.passmanager import PassManager
from npuir.passes import builtin
from npuir.tla import buffer_type
from triton.language import pointer_type, str_to_ty
from ._frontend import _Kernel, _project
from ._options import _PIPELINE_MODE, _PRELOAD_OPTION, infer_sync_options, preload_override


def _operations(op):
    yield op.operation
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield from _operations(child)


def build_module(fn, signature, constants, options, attrs=None):
    constants = {name: _project(value) for name, value in constants.items()}
    kernel = _Kernel(fn.fn, options)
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


def lower_for_backend(module, options):
    with module.context, ir.Location.unknown():
        features = _features(module)
        if features.pipeline_preload is not None and not options.compile_on_register_based:
            raise ValueError("tla.pipeline requires a register-based Ascend target")
        extra = options.npuir_extra_options
        flags = infer_sync_options(features, options.disable_auto_inject_block_sync, extra)
        lower_ttir(module)
        if features.pipeline_preload and preload_override(extra) is None:
            flags += (f"--{_PRELOAD_OPTION}=true", )
        return flags + extra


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


def lower_ttir(module, context=None, output_dir=None):
    if not isinstance(module, ir.Module):
        # Legacy offline callers already receive a complete func.func module.
        if not module.verify():
            raise ValueError("invalid TLA module")
        return module
    with module.context, ir.Location.unknown():
        _lower_barriers(module)
        for op in _operations(module.operation):
            if "tla.implicit_sync" in op.attributes:
                del op.attributes["tla.implicit_sync"]
        if _PIPELINE_MODE in module.operation.attributes:
            del module.operation.attributes[_PIPELINE_MODE]
        PassManager.parse(f"builtin.module({builtin.canonicalize()})").run(module.operation)
        module.operation.verify()
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / "01_linalg.mlir").write_text(str(module))
    return module


def add_ttir_pipeline(pm):
    # Helpers are inlined directly by the TLA visitor.
    pass


def ast_to_ttir(fn, signature, constexprs, context, options, module=None, *, attrs=None):
    # Preserve the existing offline API for callers owning a libtriton context.
    # The JIT entry calls build_module directly and never reparses this module.
    result = build_module(fn, signature, constexprs, options, attrs)
    lower_ttir(result)
    from triton._C.libtriton import ir as native_ir, ascend
    ascend.ir.load_tla_dialects(context)
    with NamedTemporaryFile(suffix=".mlir", mode="w") as stream:
        stream.write(str(result))
        stream.flush()
        native = native_ir.parse_mlir_module(stream.name, context)
    native.context = context
    return native


def _kernel_entries(module):
    """All non-private func.func ops: the ttadapter kernel entry candidates."""
    operations = []
    module.walk(operations.append)
    return [op for op in operations if op.get_name() == "func.func" and op.get_str_attr("sym_visibility") != "private"]


def check_ttadapter(module):
    """Validate the single-kernel boundary, not a runnable launcher ABI.

    Operation checks use the IR walk. The two integer ABI attributes are
    checked on the canonical printed entry header because this binding exposes
    only string/bool attributes on generic operations.
    """
    if not module.verify():
        raise ValueError("invalid ttadapter module")
    operations = []
    module.walk(operations.append)
    # Check the entry ABI and operations owned by the adapter, not the whole
    # Triton dialect. This does not enable SIMT scopes or a Tile lowering path.
    converted_ops = {
        "tt.func", "tt.call", "tt.return", "tt.addptr", "tt.ptr_to_int", "tt.get_program_id", "tt.get_num_programs",
        "tt.assert", "tt.load", "tt.store", "tt.clampf"
    }
    forbidden = [op.get_name() for op in operations if op.get_name() in converted_ops]
    if forbidden:
        raise ValueError(f"unconverted TLA adapter operations: {forbidden}")
    if any(op.get_name() == "hivm.hir.sync_block" for op in operations):
        raise ValueError("TLA global barriers must be expanded before npuir")
    entries = _kernel_entries(module)
    if len(entries) != 1:
        raise ValueError("expected exactly one public func.func kernel entry")
    entry = entries[0]
    for key, value in (("global_kernel", "local"), ("parallel_mode", "simd")):
        if entry.get_str_attr(key) != value:
            raise ValueError(f"kernel entry must have {key} = {value!r}")
    mix = entry.get_str_attr("mix_mode")
    if mix not in ("aiv", "mix"):
        raise ValueError(f"kernel entry mix_mode must be 'aiv' or 'mix', got {mix!r}")
    name = entry.get_str_attr("sym_name")
    header = next((line for line in str(module).splitlines()
                   if re.match(r"\s*func\.func (?:public )?@" + re.escape(name) + r"\(", line)), "")
    for key, index in (("SyncBlockLockArgIdx", 0), ("WorkspaceArgIdx", 1)):
        if not re.search(r"\b" + key + r" = " + str(index) + r" : i64\b", header):
            raise ValueError(f"kernel entry must have {key} = {index} : i64")
