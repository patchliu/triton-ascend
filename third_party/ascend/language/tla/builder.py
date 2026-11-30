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
"""Attach the NPU-IR operation builders to the Triton frontend."""

from functools import partial


def setup_unified_builder(builder, context, arch):
    from .dispatch import register_with_dispatch

    try:
        from bishengir.tla import ops, simd

        from ._npuir_builder import NpuirBuilder
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("bishengir"):
            raise RuntimeError("TLA requires the AscendNPU-IR Python package with bishengir.tla") from error
        raise

    register_with_dispatch()
    npuir = NpuirBuilder(builder, context, arch)
    for module in (ops, simd):
        for name, op in vars(module).items():
            if name.startswith("create_"):
                setattr(builder, name, partial(npuir.emit, op))

    builder.create_tla_buffer_type = partial(npuir.create_type, ops.buffer_type)
    builder.create_tla_vector_type = partial(npuir.create_type, ops.vector_type)
    builder.scope_return = partial(npuir.emit, ops.scope_return)
    builder.pipeline_yield = partial(npuir.emit, ops.pipeline_yield)
    builder.create_tla_pointer_view = npuir.create_tla_pointer_view
    builder.create_tla_stage = npuir.create_tla_stage
    builder.create_tla_pipeline = npuir.create_tla_pipeline
    builder.get_scope_entry_block = npuir.get_scope_entry_block
    builder.parse_attr = npuir.parse_attr
