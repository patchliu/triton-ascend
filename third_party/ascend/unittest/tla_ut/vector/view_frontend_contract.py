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
"""View aliasing, static/dynamic layout and pointer-entry contracts in real IR."""
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.fragment_test_utils import NativeFrontend


def frontend(shape=(8, 2064), strides=None, offset=0, *extra, space="ub"):
    return NativeFrontend(tla.buffer_type(shape, tl.bfloat16, space, strides, offset), *extra)


def test_subview_preserves_pitch():
    f = frontend()
    result = tla.subview(f[0], (0, 0), (8, 1040), _semantic=f.semantic)
    assert result.shape == (8, 1040) and result.strides == (2064, 1)
    assert result.dtype == f[0].dtype and result.space == "ub" and result.offset == 0
    assert "memref.subview" in f.text()


def test_view_rejects_buffer_source():
    f = frontend()
    with pytest.raises(TypeError, match="tla.subview"):
        tla.view(f[0], (8, 1040), _semantic=f.semantic)


def test_relative_subview_strides_and_offset():
    f = frontend((16, 16), (32, 1), 64)
    result = tla.subview(f[0], (1, 2), (4, 8), (2, 1), _semantic=f.semantic)
    assert result.strides == (64, 1) and result.offset == 98
    assert "memref.subview" in f.text()


def test_compact_prefix_uses_subview_and_reshape():
    f = frontend()
    flat = tla.reshape(f[0], (16512, ), _semantic=f.semantic)
    prefix = tla.subview(flat, (0, ), (8320, ), _semantic=f.semantic)
    result = tla.reshape(prefix, (8, 1040), _semantic=f.semantic)
    assert result.shape == (8, 1040) and result.strides == (1040, 1) and result.offset == 0
    text = f.text()
    assert text.index("memref.collapse_shape") < text.index("memref.subview") < text.index("memref.expand_shape")


@pytest.mark.parametrize("offset", [0, 128, None])
def test_reshape_preserves_offset_in_every_result_type(offset):
    f = frontend((8, 16), None, offset)
    result = tla.reshape(f[0], (4, 32), _semantic=f.semantic)
    assert result.offset == offset
    text = f.text()
    assert "memref.collapse_shape" in text and "memref.expand_shape" in text


@pytest.mark.parametrize("dtype,cast", [(tl.int32, "arith.index_cast"), (tl.uint32, "arith.index_castui")])
def test_runtime_offset_is_forwarded_to_subview(dtype, cast):
    f = frontend((16512, ), None, 0, dtype)
    result = tla.subview(f[0], (f[1], ), (8320, ), _semantic=f.semantic)
    assert result.offset is None
    text = f.text()
    assert cast in text and "memref.subview" in text


def test_runtime_size_and_stride_are_forwarded_to_subview():
    f = frontend((16512, ), None, 0, tl.int32, tl.int32)
    result = tla.subview(f[0], (0, ), (f[1], ), (f[2], ), _semantic=f.semantic)
    assert result.shape == (None, ) and result.strides == (None, )
    assert "memref.subview" in f.text()


def test_runtime_gm_entry_forwards_shape_and_strides():
    f = NativeFrontend(tl.pointer_type(tl.bfloat16), tl.int32, tl.int32)
    result = tla.view(f[0], (128, f[1]), (f[2], 1), (0, 0), _semantic=f.semantic)
    assert result.shape == (128, None) and result.strides == (None, 1) and result.space == "gm"
    text = f.text()
    assert "tt.make_tensor_ptr" in text and "arith.extsi" in text


def test_subview_on_gm_view_preserves_space():
    f = frontend((8, 256), (256, 1), space="gm")
    result = tla.subview(f[0], (0, 128), (4, 128), _semantic=f.semantic)
    assert result.space == "gm" and result.shape == (4, 128)
    assert result.strides == (256, 1) and result.offset == 128
    f.text()


def test_default_row_major_strides_with_dynamic_extent():
    f = NativeFrontend(tl.pointer_type(tl.bfloat16), tl.int32)
    result = tla.view(f[0], (128, f[1]), _semantic=f.semantic)
    assert result.strides == (None, 1)
    text = f.text()
    assert "tt.make_tensor_ptr" in text and "arith.muli" in text


def test_dynamic_entries_defer_runtime_bounds_check():
    f = frontend((8, 16), None, 0, tl.int32)
    result = tla.subview(f[0], (0, 8), (f[1], 8), _semantic=f.semantic)
    assert result.shape == (None, 8)
    f.text()


@pytest.mark.parametrize("offsets,sizes,strides,reason", [
    ((0, ), (8, 16), None, "source rank"),
    ((0, 0), (8, ), None, "source rank"),
    ((0, 0), (8, 16), (1, ), "source rank"),
    ((-1, 0), (8, 16), None, "at least 0"),
    ((1, 0), (8, 16), None, "exceeds"),
    ((0, 0), (8, 16), (2, 1), "exceeds"),
    ((0, 0), (0, 16), None, "at least 1"),
    ((0, 0), (8, 16), (1, 0), "at least 1"),
])
def test_invalid_slices_are_rejected(offsets, sizes, strides, reason):
    f = frontend((8, 16))
    with pytest.raises(ValueError, match=reason):
        tla.subview(f[0], offsets, sizes, strides, _semantic=f.semantic)


@pytest.mark.parametrize("offset", [True, 1.5])
def test_literal_offsets_must_be_integers(offset):
    f = frontend((16512, ))
    with pytest.raises(TypeError, match="integer"):
        tla.subview(f[0], (offset, ), (8320, ), _semantic=f.semantic)


@pytest.mark.parametrize("dtype", [tl.float32, tl.block_type(tl.int32, [2])])
def test_runtime_offsets_must_be_scalar_integers(dtype):
    f = frontend((16512, ), None, 0, dtype)
    with pytest.raises(TypeError, match="integer|scalar"):
        tla.subview(f[0], (f[1], ), (8320, ), _semantic=f.semantic)


def test_subview_rejects_non_buffer_source():
    f = frontend()
    with pytest.raises(TypeError, match="Buffer|buffer"):
        tla.subview(object(), (0, ), (16, ), _semantic=f.semantic)


@pytest.mark.parametrize("shape,strides", [((8, 1040), (2064, 1)), ((128, ), (2, ))])
def test_reshape_rejects_non_contiguous_slices(shape, strides):
    f = frontend(shape, strides, None)
    with pytest.raises(ValueError, match="contiguous row-major"):
        tla.reshape(f[0], (8, 1040) if len(shape) == 2 else (8, 16), _semantic=f.semantic)


def test_reshape_rejects_element_count_change():
    f = frontend((8320, ), None, None)
    with pytest.raises(ValueError, match="same element count"):
        tla.reshape(f[0], (8, 2064), _semantic=f.semantic)


def test_static_bounds_are_verified_with_other_dynamic_dimensions(capfd):
    f = frontend((8, 16), None, 0, tl.int32)
    tla.subview(f[0], (0, 8), (f[1], 16), _semantic=f.semantic)
    with pytest.raises(AssertionError):
        f.text()
    assert "out-of-bounds" in capfd.readouterr().err
