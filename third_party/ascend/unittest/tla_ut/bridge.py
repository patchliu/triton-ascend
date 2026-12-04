# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
"""Common NPU-IR adapter contracts, independent of the migrated API family."""
import gc
import inspect

from bishengir import ir, tla as npuir
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla._bridge import bind
from utils.tla_test_utils import compile_offline, lower_offline

allocate = bind(npuir.alloc)
subview = bind(npuir.subview)


@bind
def bounded(value, **options):
    return npuir.maximum(value, options["minimum"]), (None, 7)


@tl.core.builtin
def checked_offset(value, _semantic=None):
    result = bounded(value, minimum=0, _semantic=_semantic)
    assert result[1][0].value is None and result[1][1].value == 7
    return result[0]


@tla.jit
def mixed(X, Y):
    offset = checked_offset(tla.program_id(0))
    storage = allocate((128, ), tl.float32, space="ub")
    x = subview(storage, (32, ), (64, ))
    y = tla.alloc((64, ), tl.float32)
    tla.load_gm_to_ub(tla.view(X, (64, ), offsets=(offset * 64, )), x)
    with tla.scope.simd():
        value = tla.simd.vlds(x[0])
        tla.simd.vsts(y[0], tla.simd.vadd(value, value))
    tla.store_ub_to_gm(y, tla.view(Y, (64, ), offsets=(offset * 64, )))


def test_mixed_interfaces_and_context_lifetime(monkeypatch):
    gc.collect()
    initial = ir.Context._get_live_count()
    contexts = []
    build_fragment = npuir.build_fragment

    def observe(*args, **kwargs):
        contexts.append(kwargs["context"])
        return build_fragment(*args, **kwargs)

    monkeypatch.setattr(npuir, "build_fragment", observe)
    modules = []
    for _ in range(2):
        start = len(contexts)
        module, context = compile_offline(mixed, {"X": "*fp32", "Y": "*fp32"}, {})
        assert len({id(c) for c in contexts[start:]}) == 1
        assert 'offset: 32' in str(module)
        lower_offline(module, context)
        assert module.verify()
        modules.append((module, context))
    assert len({id(c) for c in contexts}) == 2
    modules.clear()
    contexts.clear()
    del module, context
    gc.collect()
    assert ir.Context._get_live_count() == initial


def test_keyword_forwarding_signature():
    assert list(inspect.signature(bounded).parameters) == ["value", "_semantic", "options"]
