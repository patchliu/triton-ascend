// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
#include "ir.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "pybind11/pybind11.h"
#include <pybind11/stl.h>

#include <optional>

using namespace mlir;
namespace py = pybind11;

namespace {

struct TLAKernelFeatures {
  bool hasIntraCoreSync = false;
  bool hasCrossCoreSync = false;
  bool hasUnitFlag = false;
  bool hasMultiBuffer = false;
  bool usesPipeline = false;
  std::optional<bool> pipelinePreload;
};

TLAKernelFeatures getTLAKernelFeatures(ModuleOp module) {
  TLAKernelFeatures features;
  if (auto mode = module->getAttrOfType<IntegerAttr>("tla.pipeline")) {
    features.usesPipeline = true;
    features.pipelinePreload = mode.getInt() != 0;
  }
  module.walk([&](Operation *op) {
    features.hasIntraCoreSync |=
        isa<hivm::SetFlagOp, hivm::WaitFlagOp, hivm::PipeBarrierOp,
            hivm::GetBufOp, hivm::RlsBufOp>(op);
    features.hasCrossCoreSync |=
        isa<hivm::SyncBlockOp, hivm::SyncBlockSetOp, hivm::SyncBlockWaitOp,
            hivm::SyncIntraBlockSetOp, hivm::SyncIntraBlockWaitOp>(op);
    features.hasMultiBuffer |=
        isa<annotation::MarkOp>(op) && op->hasAttr(hivm::MultiBufferAttr::name);
    features.usesPipeline |=
        isa<scf::ForOp>(op) && op->hasAttr(hivm::CVPipelinedLoopAttr::name);
    if (auto flagged = dyn_cast<hivm::UnitFlagEnabledInterface>(op)) {
      if (auto modes = flagged.getUnitFlagModes())
        features.hasUnitFlag |=
            llvm::any_of(*modes, [](hivm::UnitFlagAttr attr) {
              auto mode = attr.getUnitFlag();
              return mode == hivm::UNIT_FLAG::ENABLED_WITH_UPDATE ||
                     mode == hivm::UNIT_FLAG::ENABLED_WITHOUT_UPDATE;
            });
    }
  });
  return features;
}

} // namespace

void init_tla_kernel(py::module &&m) {
  py::class_<TLAKernelFeatures>(m, "TLAKernelFeatures", py::module_local())
      .def_readonly("has_intra_core_sync", &TLAKernelFeatures::hasIntraCoreSync)
      .def_readonly("has_cross_core_sync", &TLAKernelFeatures::hasCrossCoreSync)
      .def_readonly("has_unit_flag", &TLAKernelFeatures::hasUnitFlag)
      .def_readonly("has_multi_buffer", &TLAKernelFeatures::hasMultiBuffer)
      .def_readonly("uses_pipeline", &TLAKernelFeatures::usesPipeline)
      .def_readonly("pipeline_preload", &TLAKernelFeatures::pipelinePreload);
  m.def("get_tla_kernel_features", &getTLAKernelFeatures, py::arg("module"));

  // Minimal func::FuncOp exposure for frontends that outline functions.
  py::class_<func::FuncOp, OpState>(m, "func_op", py::module_local())
      .def("args",
           [](func::FuncOp &self, unsigned idx) -> BlockArgument {
             if (idx >= self.getNumArguments())
               throw pybind11::index_error(
                   "Function argument index out of range");
             return self.getArgument(idx);
           })
      .def("get_num_args", &func::FuncOp::getNumArguments)
      .def(
          "add_entry_block",
          [](func::FuncOp &self) -> Block * { return self.addEntryBlock(); },
          py::return_value_policy::reference);
}
