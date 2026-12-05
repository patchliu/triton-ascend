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
"""Adapt the Ascend compilation stages for a single TLA compilation."""
import os
from types import FunctionType, SimpleNamespace

from triton.backends.ascend import compiler as ascend
from triton.compiler import compiler as triton_compiler

from ._options import _EXTRA_OPTIONS, normalize_extra_options


def _bind(fn, **dependencies):
    # Each invocation gets its own bindings, including concurrent JIT compilations.
    bound = FunctionType(fn.__code__, {**fn.__globals__, **dependencies}, fn.__name__, fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


def _compile_binary(compiler, module, metadata, options):
    extra = metadata["tla_compiler_args"]
    if not extra:
        return compiler(module, metadata, options)

    def command(argv):
        if os.path.basename(argv[0]) != "bishengir-compile":
            raise ValueError(f"TLA compiler arguments require bishengir-compile, got {argv[0]!r}")
        output = argv.index("-o")
        return [*argv[:output], *extra, *argv[output:]]

    def run_vendor(argv, *args, **kwargs):
        argv[:] = command(argv)
        return ascend._run_vendor_npubin(argv, *args, **kwargs)

    def join(argv):
        return ascend.shlex.join(command(argv))

    # The Ascend stages format the debug command and invoke the compiler separately.
    stage = _bind(compiler, _run_vendor_npubin=run_vendor, shlex=SimpleNamespace(**dict(vars(ascend.shlex), join=join)))
    return stage(module, metadata, options)


class _TLABackend(ascend.AscendBackend):
    # The generic reuse handler rebuilds kernels with a plain ASTSource.
    get_jit_reuse_handler = None

    def parse_options(self, opts):
        options = super().parse_options(opts)
        if options.block_batching_factor != 1:
            raise ValueError("TLA kernels do not support automatic block batching")
        object.__setattr__(options, "enable_tla_mode", True)
        object.__setattr__(options, _EXTRA_OPTIONS, normalize_extra_options(opts.get(_EXTRA_OPTIONS, ())))
        return options

    def add_stages(self, stages, options, language):
        super().add_stages(stages, options, language)

        native_ttir = stages["ttir"]

        def is_shared(module):
            return type(module).__module__.startswith("npuir.")

        stages["ttir"] = lambda module, metadata: module if is_shared(module) else native_ttir(module, metadata)

        def ttadapter(module, metadata):
            from .compiler import lower_for_backend

            metadata["has_auto_blockify_blacklist_op"] = False
            metadata["tla_frontend"] = "npuir" if is_shared(module) else "native"
            if is_shared(module):
                from npuir.tla._frontend import kernel_features, prepare
                from ._options import infer_sync_options, preload_override, _PRELOAD_OPTION

                features = kernel_features(module)
                if features.pipeline_preload is not None and not options.compile_on_register_based:
                    raise ValueError("tla.pipeline requires a register-based Ascend target")
                extra = options.npuir_extra_options
                flags = infer_sync_options(features, options.disable_auto_inject_block_sync, extra)
                if features.pipeline_preload and preload_override(extra) is None:
                    flags += (f"--{_PRELOAD_OPTION}=true", )
                metadata["tla_compiler_args"] = flags + extra
                prepare(module)
                metadata.update(profile_scratch_size=0, profile_scratch_align=1, program_grid_transforms=None,
                                program_grid_mapping_applied=False, coalesce_factor=1, coalesce_axis=-1,
                                coalesce_grid_ceil_div=False, row_coalescing_applied=False)
                text = module.operation.get_asm(enable_debug_info=options.debug)
            else:
                metadata["tla_compiler_args"] = lower_for_backend(module, options)
                ascend._export_profile_metadata(module, metadata)
                ascend._export_program_grid_metadata(module, metadata)
                text = ascend._serialize_module(module, options)
            if options.debug:
                ascend.get_dump_manager(metadata["hash"]).put(text, "kernel.ttadapter.mlir", binary=False)
            return text

        compiler = (ascend.linalg_to_bin_enable_npu_compile_910_95
                    if options.compile_on_910_95 else ascend.linalg_to_bin_enable_npu_compile_A2_A3)
        stages["ttadapter"] = ttadapter
        stages["npubin"] = ascend._with_debug_line(
            lambda module, metadata: _compile_binary(compiler, module, metadata, options), options)


def make_backend(target):
    return _TLABackend(target) if target.backend == "npu" else triton_compiler.make_backend(target)


def compile_tla(src, target=None, options=None, _env_vars=None):
    # The inner compiler selects the backend used to construct the stages.
    compile_one = _bind(triton_compiler._compile, make_backend=make_backend)
    return compile_one(src, target=target, options=options, _env_vars=_env_vars)
