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
"""Attach the NPU-IR builder to a TLA AST code generator."""


def setup_unified_builder(builder, context, arch):
    from .dispatch import register_with_dispatch
    try:
        from ._npuir_builder import NpuirBuilder
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("bishengir"):
            raise RuntimeError("TLA requires the AscendNPU-IR Python bindings for HIVM and AVE") from error
        raise

    register_with_dispatch()
    npuir = NpuirBuilder(builder, context, arch)
    for name in dir(npuir):
        if name.startswith("create_") or name in {
                "get_scope_entry_block", "parse_attr", "scope_return", "pipeline_yield"
        }:
            setattr(builder, name, getattr(npuir, name))
    return npuir
