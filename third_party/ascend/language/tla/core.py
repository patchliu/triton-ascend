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
"""Value and logical-type aliases shared with NPU-IR."""
from npuir import tla as _api
from npuir.tla import AddressSpace, Buffer as buffer, Vector as vector
from triton.language.core import dtype


class buffer_type(_api.buffer_type):

    @property
    def element_ty(self):
        return dtype(self.dtype.name)

    def mangle(self):
        return f"buffer<{self.shape},{self.dtype},{self.space},{self.strides},{self.offset}>"


class vector_type(_api.vector_type):

    @property
    def element_ty(self):
        return dtype(self.dtype.name)

    def mangle(self):
        return f"vector<{self.lanes},{self.dtype}>"
