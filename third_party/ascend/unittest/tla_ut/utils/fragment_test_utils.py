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
"""Real TLA values for operation-boundary contract tests."""
from types import SimpleNamespace

from triton._C.libtriton import ir
from triton._C.libtriton.ascend import ir as ascend_ir
from triton.language import core as tl
from triton.language.extra import tla
from triton.language.extra.cann.extension.builder import setup_unified_builder as setup_cann
from triton.language.extra.tla.builder import setup_unified_builder as setup_tla
from triton.language.semantic import TritonSemantic
from utils.tla_test_utils import make_context, Options


class NativeFrontend:

    def __init__(self, *types, core="vector", simd=False):
        self.context = make_context()
        self.builder = builder = ir.builder(self.context)
        builder.options = Options()
        builder.options.arch = "Ascend950PR_9579"
        builder.codegen_fns = {}
        native = ascend_ir.tla_builder(self.context, builder.options.arch)
        setup_cann(builder, native)
        setup_tla(builder, native)
        self.module = builder.create_module()
        self.module.set_attr("hacc.target", builder.parse_attr('#hacc.target<"Ascend950PR_9579">'))
        fn = builder.get_or_insert_function(self.module, "contract",
                                            builder.get_function_ty([t.to_ir(builder) for t in types], []), "public",
                                            False)
        self.module.push_back(fn)
        self.entry = fn.add_entry_block()
        builder.set_insertion_point_to_start(self.entry)
        self.values = tuple(t._unflatten_ir([fn.args(i)], 0)[0] for i, t in enumerate(types))
        kind = tla.scope.simd if simd else tla.scope.cube if core == "cube" else tla.scope.vector
        region = builder.create_scope_op(kind.mlir_attrs(builder), [])
        builder.set_insertion_point_to_start(builder.get_scope_entry_block(region))
        builder._tla_context = SimpleNamespace(core_mode=core, vf_mode="simd" if simd else None)
        self.semantic = TritonSemantic(builder)
        self.finished = False

    def __getitem__(self, index):
        return self.values[index]

    def text(self):
        if not self.finished:
            self.builder.scope_return([])
            self.builder.set_insertion_point_to_end(self.entry)
            self.builder.ret([])
            self.finished = True
        assert self.module.verify()
        return str(self.module)
