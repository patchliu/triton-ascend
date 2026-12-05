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
// TLA-specific Ascend IR builder bindings.
#include "Utils/AscendNPUIROpBuilder.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "pybind11/pybind11.h"
#include <pybind11/stl.h>

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Types.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/StringMap.h"

#include <optional>
#include <utility>
#include <vector>

using namespace mlir;
namespace py = pybind11;

struct TLABuilder : public AscendNPUIROpBuilder {
  explicit TLABuilder(MLIRContext *context, std::string target = "",
                      std::string compile_mode = "simd")
      : AscendNPUIROpBuilder(context, target, compile_mode) {}
};

namespace {

// Core type of the enclosing TLA core-mode scope, defaulting to the AIV
// (vector) core that plain TLA kernels run on.
hivm::TCoreType enclosingCoreType(OpBuilder &builder) {
  Block *block = builder.getInsertionBlock();
  for (Operation *op = block ? block->getParentOp() : nullptr; op;
       op = op->getParentOp()) {
    if (auto attr = op->getAttrOfType<hivm::TCoreTypeAttr>("hivm.tcore_type"))
      return attr.getTcoretype();
  }
  return hivm::TCoreType::VECTOR;
}

// Pipes available to each core for explicit synchronization.
bool isSyncPipeSupported(hivm::PIPE pipe, hivm::TCoreType core) {
  switch (core) {
  case hivm::TCoreType::VECTOR:
    return pipe == hivm::PIPE::PIPE_S || pipe == hivm::PIPE::PIPE_V ||
           pipe == hivm::PIPE::PIPE_MTE2 || pipe == hivm::PIPE::PIPE_MTE3;
  case hivm::TCoreType::CUBE:
    return pipe == hivm::PIPE::PIPE_S || pipe == hivm::PIPE::PIPE_M ||
           pipe == hivm::PIPE::PIPE_MTE1 || pipe == hivm::PIPE::PIPE_MTE2 ||
           pipe == hivm::PIPE::PIPE_MTE3 || pipe == hivm::PIPE::PIPE_FIX;
  default:
    return false;
  }
}

// Resolve a frontend pipe name ("PIPE_MTE2") to its HIVM attribute and check
// that the enclosing core can use it. PIPE_ALL is only valid for barrier.
hivm::PipeAttr getSyncPipe(OpBuilder &builder, const std::string &pipe,
                           bool allowAll = false) {
  auto pipeEnum = hivm::symbolizePIPE(pipe);
  if (!pipeEnum)
    throw std::invalid_argument("unknown sync pipe: " + pipe);
  auto core = enclosingCoreType(builder);
  if (!(allowAll && *pipeEnum == hivm::PIPE::PIPE_ALL) &&
      !isSyncPipeSupported(*pipeEnum, core))
    throw std::invalid_argument(
        "sync pipe " + pipe + " is not supported by the enclosing " +
        (core == hivm::TCoreType::CUBE ? "cube" : "vector") + " core");
  return hivm::PipeAttr::get(builder.getContext(), *pipeEnum);
}

// Hardware ID limits and the frontend value that selects MODE.INTRA.
constexpr int64_t kMaxEventId = 7;
constexpr int64_t kMaxBlockFlagId = 15;
constexpr int64_t kMaxCubeIntraBlockId = 31;
constexpr int64_t kMaxVectorIntraBlockId = 15;
constexpr int64_t kMaxBufferId = 31;
constexpr int kSyncModeIntra = 3;

// Validate a frontend constant against its hardware range [0, max_id].
int64_t checkSyncRange(int64_t value, int64_t max_id, const char *what) {
  if (value < 0 || value > max_id)
    throw std::invalid_argument(std::string(what) + " must be in [0, " +
                                std::to_string(max_id) + "]");
  return value;
}

// Preserve a static ID or a runtime i64 scalar ID.
OpFoldResult getSyncId(TLABuilder &self, const py::object &id_value,
                       int64_t max_id, const char *what) {
  if (py::isinstance<py::int_>(id_value) &&
      !py::isinstance<py::bool_>(id_value))
    return self.getBuilder().getI64IntegerAttr(
        checkSyncRange(id_value.cast<int64_t>(), max_id, what));
  auto value = id_value.cast<Value>();
  if (!value.getType().isInteger(64))
    throw std::invalid_argument(std::string(what) + " must be an i64 scalar");
  return value;
}

template <typename Op>
void createEventSync(TLABuilder &self, const std::string &pipe,
                     const std::string &waitPipe, const py::object &event_id) {
  auto id = getSyncId(self, event_id, kMaxEventId, "event_id");
  hivm::EventAttr staticId;
  Value dynamicId;
  if (auto attr = dyn_cast<Attribute>(id))
    staticId = hivm::EventAttr::get(
        self.getBuilder().getContext(),
        static_cast<hivm::EVENT>(cast<IntegerAttr>(attr).getInt()));
  else
    dynamicId = cast<Value>(id);
  self.create<Op>(getSyncPipe(self.getBuilder(), pipe),
                  getSyncPipe(self.getBuilder(), waitPipe), staticId,
                  dynamicId);
}

// Cross-core set/wait are block-level synchronization: emit them with the
// block instruction mode requested by the frontend and the core type of the
// enclosing TLA scope. INTRA uses direct A5 intra-block counters, which keep
// their physical IDs instead of the automatic partner offset.
void createBlockSync(TLABuilder &self, const std::string &pipe,
                     const py::object &flag_id, int sync_mode, bool is_set) {
  auto &builder = self.getBuilder();
  auto *ctx = builder.getContext();
  auto core = enclosingCoreType(builder);
  auto coreAttr = hivm::TCoreTypeAttr::get(ctx, core);
  auto pipeAttr = getSyncPipe(builder, pipe);
  checkSyncRange(sync_mode, kSyncModeIntra, "sync mode");
  if (sync_mode == kSyncModeIntra) {
    const int64_t max_flag_id = core == hivm::TCoreType::CUBE
                                    ? kMaxCubeIntraBlockId
                                    : kMaxVectorIntraBlockId;
    auto flag_id_attr = getSyncId(self, flag_id, max_flag_id, "flagid");
    if (is_set)
      self.create<hivm::SyncIntraBlockSetOp>(coreAttr, pipeAttr, flag_id_attr);
    else
      self.create<hivm::SyncIntraBlockWaitOp>(coreAttr, pipeAttr, flag_id_attr);
    return;
  }
  auto flag_id_attr = getSyncId(self, flag_id, kMaxBlockFlagId, "flagid");
  auto mode_attr = hivm::SyncBlockInstrModeAttr::get(
      ctx, static_cast<hivm::SyncBlockInstrMode>(sync_mode));
  if (is_set)
    self.create<hivm::SyncBlockSetOp>(coreAttr, pipeAttr, pipeAttr,
                                      flag_id_attr, Value{}, mode_attr);
  else
    self.create<hivm::SyncBlockWaitOp>(coreAttr, pipeAttr, pipeAttr,
                                       flag_id_attr, mode_attr);
}

// Expand the TLA global barrier before handing IR to the affinity backend.
// Delay until all scopes are known: ALL in a pure AIV kernel is different
// from ALL in a mixed kernel, and a top-level mixed barrier needs both scopes.
void lowerTlaSyncAll(ModuleOp module) {
  auto *ctx = module.getContext();
  auto moduleCore =
      module->getAttrOfType<hivm::TModuleCoreTypeAttr>("hivm.module_core_type");
  bool mixed = moduleCore &&
               moduleCore.getModuleCoreType() == hivm::TModuleCoreType::MIX;
  SmallVector<hivm::SyncBlockOp> barriers;
  module.walk([&](hivm::SyncBlockOp op) { barriers.push_back(op); });
  for (auto op : barriers) {
    auto mode = op.getSyncBlockModeAttr().getSyncMode();
    if (mode != hivm::SyncBlockMode::ALL &&
        mode != hivm::SyncBlockMode::ALL_VECTOR)
      throw std::invalid_argument("unexpected TLA global barrier mode");
    OpBuilder builder(op);
    auto loc = op.getLoc();
    auto pipe = [&](hivm::PIPE value) {
      return hivm::PipeAttr::get(ctx, value);
    };
    auto cube = hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::CUBE);
    auto vector = hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::VECTOR);
    auto inter = hivm::SyncBlockInstrModeAttr::get(
        ctx, hivm::SyncBlockInstrMode::INTER_BLOCK_SYNCHRONIZATION);
    auto intra = hivm::SyncBlockInstrModeAttr::get(
        ctx, hivm::SyncBlockInstrMode::INTRA_BLOCK_SYNCHRONIZATION);
    auto set = [&](hivm::TCoreTypeAttr target, hivm::PipeAttr src,
                   hivm::PipeAttr dst, int64_t id,
                   hivm::SyncBlockInstrModeAttr instrMode) {
      builder.create<hivm::SyncBlockSetOp>(loc, target, src, dst,
                                           builder.getI64IntegerAttr(id),
                                           Value{}, instrMode);
    };
    auto wait = [&](hivm::TCoreTypeAttr target, hivm::PipeAttr src,
                    hivm::PipeAttr dst, int64_t id,
                    hivm::SyncBlockInstrModeAttr instrMode) {
      builder.create<hivm::SyncBlockWaitOp>(
          loc, target, src, dst, builder.getI64IntegerAttr(id), instrMode);
    };
    auto emit = [&](bool isCube) {
      auto core = isCube ? cube : vector;
      auto src = pipe(isCube ? hivm::PIPE::PIPE_FIX : hivm::PIPE::PIPE_MTE3);
      auto dst = pipe(hivm::PIPE::PIPE_S);
      builder.create<hivm::PipeBarrierOp>(loc, pipe(hivm::PIPE::PIPE_ALL));
      if (mode == hivm::SyncBlockMode::ALL_VECTOR || !mixed) {
        // Match HIVMDecomposeOp's default flags: ALL_VECTOR=14,
        // ALL on a pure Cube=13 or Vector=12 kernel.
        int64_t id = mode == hivm::SyncBlockMode::ALL_VECTOR ? 14
                     : isCube                                ? 13
                                                             : 12;
        set(core, src, dst, id, inter);
        wait(core, src, dst, id, inter);
      } else if (isCube) {
        wait(cube, pipe(hivm::PIPE::PIPE_MTE3), dst, 10, intra);
        set(cube, src, dst, 13, inter);
        wait(cube, src, dst, 13, inter);
        set(cube, src, dst, 11, intra);
      } else {
        set(vector, src, dst, 10, intra);
        wait(vector, pipe(hivm::PIPE::PIPE_FIX), dst, 11, intra);
      }
    };
    std::optional<bool> enclosingCube;
    for (Operation *parent = op->getParentOp(); parent;
         parent = parent->getParentOp()) {
      if (parent->hasAttr("hivm.vector_function"))
        throw std::invalid_argument(
            "sync_all must be outside SIMD/SIMT scopes");
      if (!enclosingCube) {
        if (auto core =
                parent->getAttrOfType<hivm::TCoreTypeAttr>("hivm.tcore_type"))
          enclosingCube = core.getTcoretype() == hivm::TCoreType::CUBE;
      }
    }
    if (mode == hivm::SyncBlockMode::ALL_VECTOR &&
        enclosingCube.value_or(moduleCore && moduleCore.getModuleCoreType() ==
                                                 hivm::TModuleCoreType::AIC))
      throw std::invalid_argument("sync_all(False) requires a vector core");
    if (mixed && !enclosingCube) {
      auto emitScope = [&](bool isCube) {
        OpBuilder::InsertionGuard guard(builder);
        auto scope = builder.create<scope::ScopeOp>(loc, TypeRange{});
        scope->setAttr("hivm.tcore_type", isCube ? cube : vector);
        if (scope.getRegion().empty())
          scope.getRegion().emplaceBlock();
        builder.setInsertionPointToStart(&scope.getRegion().front());
        emit(isCube);
        builder.create<scope::ReturnOp>(loc);
      };
      if (mode == hivm::SyncBlockMode::ALL)
        emitScope(true);
      emitScope(false);
    } else {
      bool isCube =
          enclosingCube.value_or(moduleCore && moduleCore.getModuleCoreType() ==
                                                   hivm::TModuleCoreType::AIC);
      emit(isCube);
    }
    op.erase();
  }
}

template <typename Op>
void createBufferSync(TLABuilder &self, const py::object &buf_id,
                      const std::string &pipe, bool nonblocking) {
  auto &builder = self.getBuilder();
  // PR4478 buffer-sync ops identify the core by their pipe and no longer
  // carry a TCoreTypeAttr. Keep the frontend pipe/core check for diagnostics.
  self.create<Op>(getSyncPipe(builder, pipe),
                  getSyncId(self, buf_id, kMaxBufferId, "bufid"),
                  builder.getBoolAttr(nonblocking));
}

// Zero-offset row-major memrefs stay identity: the canonical form, and the
// only layout PointerCastOp's LLVM lowering accepts. Subview/reinterpret
// results keep strided layouts via the dynamic-offset branch below. A dynamic
// dim or stride can never prove compactness, so it forces a strided layout.
MemRefLayoutAttrInterface tlaBufferLayout(MLIRContext *ctx,
                                          ArrayRef<int64_t> shape,
                                          ArrayRef<int64_t> strides,
                                          std::optional<int64_t> offset) {
  bool isIdentity = offset.has_value() && *offset == 0;
  if (isIdentity) {
    for (int64_t expectedStride = 1, i = shape.size(); i-- > 0;) {
      if (ShapedType::isDynamic(shape[i]) ||
          ShapedType::isDynamic(strides[i])) {
        isIdentity = false;
        break;
      }
      if (shape[i] > 1 && strides[i] != expectedStride) {
        isIdentity = false;
        break;
      }
      expectedStride *= shape[i];
    }
  }
  if (isIdentity)
    return {};
  return StridedLayoutAttr::get(ctx, offset.value_or(ShapedType::kDynamic),
                                strides);
}

// Index-typed foldable entry for subview/reinterpret_cast dims: a Python int
// is a compile-time constant, anything else a runtime scalar.
OpFoldResult toMixedDim(TLABuilder &self, const py::object &value) {
  if (py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value))
    return self.getBuilder().getIndexAttr(value.cast<int64_t>());
  auto dim = value.cast<Value>();
  if (!dim.getType().isIndex())
    dim =
        self.create<arith::IndexCastOp>(self.getBuilder().getIndexType(), dim);
  return dim;
}

// Runtime i64 shape/stride operand for tt.make_tensor_ptr: static entries
// become i64 constants, dynamic entries must already be i64 scalars.
Value toI64Dim(TLABuilder &self, const py::object &value) {
  if (py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value)) {
    int64_t dim = value.cast<int64_t>();
    if (dim <= 0)
      throw std::invalid_argument(
          "TLA GM view requires positive sizes and strides");
    return self.create<arith::ConstantIntOp>(dim, 64);
  }
  auto dim = value.cast<Value>();
  if (!dim.getType().isInteger(64))
    throw std::invalid_argument(
        "TLA GM view dynamic sizes and strides must be i64 scalars");
  return dim;
}

void checkDmaBuffers(Value src, Value dst) {
  if (!isa<MemRefType>(src.getType()) || !isa<MemRefType>(dst.getType()))
    throw std::invalid_argument("TLA DMA requires memref operands");
}

void setDmaAttrs(Operation *op, const py::dict &attrs) {
  for (auto item : attrs)
    if (!item.second.is_none())
      op->setAttr(py::cast<std::string>(item.first),
                  py::cast<Attribute>(item.second));
}

Value dmaIndexOperand(TLABuilder &self, Value value) {
  if (value && !value.getType().isIndex())
    return self.create<arith::IndexCastOp>(self.getBuilder().getIndexType(),
                                           value);
  return value;
}

// UnitFlag encoding belongs to native op construction. MMAD and Fixpipe
// share the backend enum mapping without exposing an attribute factory.
void setUnitFlagAttrs(OpBuilder &builder, Operation *op,
                      std::optional<int32_t> control,
                      std::optional<int64_t> groupId) {
  if (control) {
    auto mode = hivm::symbolizeUNIT_FLAG(static_cast<uint32_t>(*control));
    if (!mode)
      throw std::invalid_argument("unknown HIVM UnitFlag mode: " +
                                  std::to_string(*control));
    op->setAttr("unit_flag_mode", builder.getArrayAttr({hivm::UnitFlagAttr::get(
                                      builder.getContext(), *mode)}));
  }
  if (groupId)
    op->setAttr("unit_flag_group_id", builder.getI64IntegerAttr(*groupId));
}

// Static rank-reshape pieces: memref.collapse_shape / expand_shape with an
// explicit reassociation (groups of source dims per result dim).  The
// decomposition logic lives in the Python frontend (tla.reshape); these
// bindings only materialize the ops.  Shapes must be static and identity
// layouts are enforced there, so the emitted ops stay canonical.
template <typename ReshapeOp>
Value createReshapeOp(TLABuilder &self, Value source, Type resultType,
                      const std::vector<std::vector<int64_t>> &reassociation) {
  SmallVector<ReassociationIndices> groups;
  for (const auto &group : reassociation)
    groups.push_back(ReassociationIndices(group.begin(), group.end()));
  return self.getBuilder()
      .create<ReshapeOp>(self.getLastLoc(), resultType, source, groups)
      .getResult();
}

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
    if (op->hasAttr("tla.implicit_sync"))
      return;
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

void init_tla_builder(py::module &&m) {
  m.def("insert_ir_fragment", [](AscendNPUIROpBuilder &self,
                                 const std::string &text,
                                 const std::vector<Value> &operands) {
    auto &builder = self.getBuilder();
    auto *context = builder.getContext();
    context->getOrLoadDialect<memref::MemRefDialect>();
    context->getOrLoadDialect<vector::VectorDialect>();
    context->getOrLoadDialect<scf::SCFDialect>();
    // Enclosing scopes and target attributes are available after
    // cloning.
    auto module =
        parseSourceString<ModuleOp>(text, ParserConfig(context, false));
    if (!module)
      throw py::value_error("Could not parse the IR fragment");
    module->walk([](Operation *op) {
      if (!op->getName().isRegistered())
        throw py::value_error("Unregistered IR fragment operation: " +
                              op->getName().getStringRef().str());
    });
    auto &ops = module->getBody()->getOperations();
    auto fragment = llvm::hasSingleElement(ops)
                        ? dyn_cast<scf::ExecuteRegionOp>(ops.front())
                        : scf::ExecuteRegionOp{};
    if (!fragment || !llvm::hasSingleElement(fragment.getRegion()))
      throw py::value_error("Expected a single IR fragment block");
    auto &body = fragment.getRegion().front();
    auto ret =
        dyn_cast_or_null<scf::YieldOp>(body.empty() ? nullptr : &body.back());
    if (!ret || body.getNumArguments() != operands.size())
      throw py::value_error("Invalid IR fragment signature");
    IRMapping mapping;
    for (auto [arg, operand] : llvm::zip_equal(body.getArguments(), operands)) {
      if (arg.getType() != operand.getType())
        throw py::value_error("IR fragment operand type mismatch");
      mapping.map(arg, operand);
    }
    for (auto &op : body.without_terminator()) {
      Operation *inserted = builder.clone(op, mapping);
      inserted->walk(
          [&](Operation *nested) { nested->setLoc(self.getLastLoc()); });
    }
    std::vector<Value> results;
    for (Value result : ret.getOperands())
      results.push_back(mapping.lookup(result));
    return results;
  });
  py::class_<TLAKernelFeatures>(m, "TLAKernelFeatures", py::module_local())
      .def_readonly("has_intra_core_sync", &TLAKernelFeatures::hasIntraCoreSync)
      .def_readonly("has_cross_core_sync", &TLAKernelFeatures::hasCrossCoreSync)
      .def_readonly("has_unit_flag", &TLAKernelFeatures::hasUnitFlag)
      .def_readonly("has_multi_buffer", &TLAKernelFeatures::hasMultiBuffer)
      .def_readonly("uses_pipeline", &TLAKernelFeatures::usesPipeline)
      .def_readonly("pipeline_preload", &TLAKernelFeatures::pipelinePreload);
  m.def("get_tla_kernel_features", &getTLAKernelFeatures, py::arg("module"));
  m.def("lower_tla_sync_all", &lowerTlaSyncAll, py::arg("module"));
  py::class_<TLABuilder, AscendNPUIROpBuilder>(
      m, "tla_builder", py::module_local(), py::dynamic_attr())
      .def(py::init<MLIRContext *, std::string, std::string>(),
           py::arg("context"), py::arg("target") = "",
           py::arg("compile_mode") = "simd")
      .def(
          "create_tla_vector_type",
          [](TLABuilder &, int64_t lanes, Type elementType) -> Type {
            if (lanes <= 0 || !elementType.isIntOrFloat())
              throw std::invalid_argument("vector requires positive lanes and "
                                          "an integer or float element type");
            return VectorType::get({lanes}, elementType);
          },
          py::arg("lanes"), py::arg("element_type"))
      // Intra-core pipeline synchronization.
      .def(
          "create_tla_barrier",
          [](TLABuilder &self, const std::string &pipe) {
            self.create<hivm::PipeBarrierOp>(
                getSyncPipe(self.getBuilder(), pipe, /*allowAll=*/true));
          },
          py::arg("pipe"))
      .def(
          "create_tla_set_flag",
          [](TLABuilder &self, const std::string &pipe,
             const std::string &waitPipe, const py::object &event_id) {
            createEventSync<hivm::SetFlagOp>(self, pipe, waitPipe, event_id);
          },
          py::arg("pipe"), py::arg("wait_pipe"), py::arg("event_id"))
      .def(
          "create_tla_wait_flag",
          [](TLABuilder &self, const std::string &pipe,
             const std::string &waitPipe, const py::object &event_id) {
            createEventSync<hivm::WaitFlagOp>(self, pipe, waitPipe, event_id);
          },
          py::arg("pipe"), py::arg("wait_pipe"), py::arg("event_id"))
      // Hardware global barrier: AIV-only (false) or all AIC/AIV (true).
      .def(
          "create_tla_sync_all",
          [](TLABuilder &self, bool all_cores) {
            auto *ctx = self.getBuilder().getContext();
            auto pipeAll = hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_ALL);
            auto syncMode = hivm::SyncBlockModeAttr::get(
                ctx, all_cores ? hivm::SyncBlockMode::ALL
                               : hivm::SyncBlockMode::ALL_VECTOR);
            self.create<hivm::SyncBlockOp>(
                syncMode, IntegerAttr{}, Value{},
                all_cores ? pipeAll : hivm::PipeAttr{}, pipeAll);
          },
          py::arg("all_cores"))
      // Logical block modes 0..2 and mode 3 for one physical A5 counter.
      .def(
          "create_tla_block_set_flag",
          [](TLABuilder &self, int sync_mode, const std::string &pipe,
             const py::object &flag_id) {
            createBlockSync(self, pipe, flag_id, sync_mode, /*is_set=*/true);
          },
          py::arg("mode"), py::arg("pipe"), py::arg("flag_id"))
      .def(
          "create_tla_block_wait_flag",
          [](TLABuilder &self, int sync_mode, const std::string &pipe,
             const py::object &flag_id) {
            createBlockSync(self, pipe, flag_id, sync_mode, /*is_set=*/false);
          },
          py::arg("mode"), py::arg("pipe"), py::arg("flag_id"))
      // A5 buffer synchronization tokens.
      .def(
          "create_tla_mutex_lock",
          [](TLABuilder &self, const py::object &buf_id,
             const std::string &pipe, bool nonblocking) {
            createBufferSync<hivm::GetBufOp>(self, buf_id, pipe, nonblocking);
          },
          py::arg("buf_id"), py::arg("pipe"), py::arg("nonblocking") = false)
      .def(
          "create_tla_mutex_unlock",
          [](TLABuilder &self, const py::object &buf_id,
             const std::string &pipe, bool nonblocking) {
            createBufferSync<hivm::RlsBufOp>(self, buf_id, pipe, nonblocking);
          },
          py::arg("buf_id"), py::arg("pipe"), py::arg("nonblocking") = false)
      // SIMD vector-register ops (AVE dialect, ave.hir.*).
      .def("create_tla_buffer_type",
           [](TLABuilder &self, const std::vector<int64_t> &shape,
              Type elementType, const std::string &space,
              const std::vector<int64_t> &strides,
              std::optional<int64_t> offset) -> Type {
             auto memorySpace = hivm::symbolizeAddressSpace(space);
             if (!memorySpace) {
               // TLA frontend names -> HIVM #hivm.address_space mnemonics.
               static const llvm::StringMap<llvm::StringRef> kTlaToHivm = {
                   {"l1", "cbuf"}, {"l0a", "ca"},     {"l0b", "cb"},
                   {"l0c", "cc"},  {"bt", "biasbuf"}, {"fb", "fixbuf"}};
               auto it = kTlaToHivm.find(space);
               if (it != kTlaToHivm.end())
                 memorySpace = hivm::symbolizeAddressSpace(it->second);
             }
             if (!memorySpace)
               throw std::invalid_argument("unknown TLA address space: " +
                                           space);
             if (shape.size() != strides.size())
               throw std::invalid_argument(
                   "TLA buffer shape and strides must have the same rank");
             auto *ctx = self.getBuilder().getContext();
             // Match converted Triton pointer arguments. GM is inferred from
             // the argument/view chain; local buffers retain explicit spaces.
             return MemRefType::get(
                 shape, elementType,
                 tlaBufferLayout(ctx, shape, strides, offset),
                 *memorySpace == hivm::AddressSpace::GM
                     ? Attribute{}
                     : hivm::AddressSpaceAttr::get(ctx, *memorySpace));
           })
      .def("create_tla_alloc",
           [](TLABuilder &self, Type type) -> Value {
             auto memrefType = dyn_cast<MemRefType>(type);
             if (!memrefType || !memrefType.hasStaticShape())
               throw std::invalid_argument(
                   "TLA alloc requires a static memref");
             return self.create<memref::AllocOp>(memrefType).getResult();
           })
      .def("create_tla_load_scalar",
           [](TLABuilder &self, Value source, bool bypassDCache) {
             Value zero = self.create<arith::ConstantIndexOp>(0);
             SmallVector<Value> indices(
                 cast<MemRefType>(source.getType()).getRank(), zero);
             auto load =
                 self.create<memref::LoadOp>(source, ValueRange(indices));
             if (bypassDCache)
               load->setAttr(hivm::kDisableDCacheAttr,
                             self.getBuilder().getI32IntegerAttr(0));
             return load.getResult();
           })
      .def("create_tla_store_scalar",
           [](TLABuilder &self, Value dest, Value value, bool bypassDCache) {
             Value zero = self.create<arith::ConstantIndexOp>(0);
             SmallVector<Value> indices(
                 cast<MemRefType>(dest.getType()).getRank(), zero);
             auto store =
                 self.create<memref::StoreOp>(value, dest, ValueRange(indices));
             if (bypassDCache)
               store->setAttr(hivm::kDisableDCacheAttr,
                              self.getBuilder().getI32IntegerAttr(0));
           })
      // Scalar broadcast into one buffer: hivm.hir.vbrc with an empty
      // broadcast_dims array, which the verifier requires for scalar sources.
      // Only UB is enabled: InferCoreType maps UB to VECTOR and rejects other
      // spaces for this op.
      .def(
          "create_tla_fill",
          [](TLABuilder &self, Value dst, Value value) {
            auto dstType = dyn_cast<MemRefType>(dst.getType());
            if (!dstType)
              throw std::invalid_argument(
                  "TLA fill requires a memref destination");
            if (hivm::getOptionalHIVMAddressSpace(dstType) !=
                hivm::AddressSpace::UB)
              throw std::invalid_argument(
                  "TLA fill requires a UB destination buffer");
            if (isa<ShapedType>(value.getType()))
              throw std::invalid_argument("TLA fill requires a scalar value");
            if (value.getType() != dstType.getElementType())
              throw std::invalid_argument(
                  "TLA fill scalar type must match the destination element "
                  "type");
            self.create<hivm::VBrcOp>(TypeRange{}, value, dst);
          },
          py::arg("dst"), py::arg("value"))
      .def("create_tla_pointer_view",
           [](TLABuilder &self, Value source, Value linear, Type resultType,
              const std::vector<py::object> &sizes,
              const std::vector<py::object> &strides) -> Value {
             auto type = dyn_cast<MemRefType>(resultType);
             auto ptrType = dyn_cast<triton::PointerType>(source.getType());
             if (!type || !ptrType || type.getRank() == 0 ||
                 type.getMemorySpace() ||
                 type.getElementType() != ptrType.getPointeeType() ||
                 sizes.size() != static_cast<size_t>(type.getRank()) ||
                 strides.size() != sizes.size())
               throw std::invalid_argument("invalid TLA GM view type");
             if (!linear.getType().isInteger(64))
               throw std::invalid_argument(
                   "TLA GM view requires an i64 element offset");
             SmallVector<int64_t> staticStrides;
             int64_t staticOffset;
             if (failed(type.getStridesAndOffset(staticStrides, staticOffset)))
               throw std::invalid_argument(
                   "TLA GM view requires a strided layout");
             // Put the full signed displacement in the scalar base. Block
             // offsets are i32 and their standard lowering clamps negatives.
             Value base = self.create<triton::AddPtrOp>(source.getType(),
                                                        source, linear);
             SmallVector<Value> shapeValues, strideValues, offsets;
             SmallVector<int32_t> order;
             auto &builder = self.getBuilder();
             for (size_t i = 0; i < sizes.size(); ++i) {
               shapeValues.push_back(toI64Dim(self, sizes[i]));
               strideValues.push_back(toI64Dim(self, strides[i]));
               offsets.push_back(self.create<arith::ConstantIntOp>(0, 32));
               order.push_back(sizes.size() - 1 - i);
             }
             auto blockType =
                 RankedTensorType::get(type.getShape(), type.getElementType());
             auto blockPtrType =
                 triton::PointerType::get(blockType, ptrType.getAddressSpace());
             auto block = self.create<triton::MakeTensorPtrOp>(
                 blockPtrType, base, shapeValues, strideValues, offsets,
                 builder.getDenseI32ArrayAttr(order));
             if (!type.hasStaticShape() ||
                 llvm::any_of(staticStrides, ShapedType::isDynamic))
               block->setAttr("tla.gm_view", builder.getUnitAttr());
             auto bridge = self.create<UnrealizedConversionCastOp>(
                 TypeRange{resultType}, ValueRange{block.getResult()});
             bridge->setAttr("tla.gm_view", builder.getUnitAttr());
             return bridge.getResult(0);
           })
      .def("create_tla_subview",
           [](TLABuilder &self, Value source, const std::vector<Value> &offsets,
              const std::vector<py::object> &sizes,
              const std::vector<py::object> &strides) -> Value {
             auto type = dyn_cast<MemRefType>(source.getType());
             if (!type || offsets.size() != type.getRank() ||
                 sizes.size() != offsets.size() ||
                 strides.size() != offsets.size())
               throw std::invalid_argument(
                   "TLA subview operands must match memref rank");
             SmallVector<OpFoldResult> mixedOffsets, mixedSizes, mixedStrides;
             for (Value offset : offsets) {
               if (!offset.getType().isIndex())
                 offset = self.create<arith::IndexCastOp>(
                     self.getBuilder().getIndexType(), offset);
               mixedOffsets.push_back(offset);
             }
             for (const auto &size : sizes)
               mixedSizes.push_back(toMixedDim(self, size));
             for (const auto &stride : strides)
               mixedStrides.push_back(toMixedDim(self, stride));
             return self
                 .create<memref::SubViewOp>(source, mixedOffsets, mixedSizes,
                                            mixedStrides)
                 .getResult();
           })
      // memref.collapse_shape / expand_shape materialization (see
      // createReshapeOp above for the reassociation plumbing).
      .def("create_tla_collapse_shape",
           &createReshapeOp<memref::CollapseShapeOp>, py::arg("source"),
           py::arg("result_type"), py::arg("reassociation"))
      .def("create_tla_expand_shape", &createReshapeOp<memref::ExpandShapeOp>,
           py::arg("source"), py::arg("result_type"), py::arg("reassociation"))
      // Each explicit DMA binding materializes one native HIVM operation.
      .def(
          "create_tla_load",
          [](TLABuilder &self, Value src, Value dst,
             std::optional<Attribute> l2CacheCtrl) {
            checkDmaBuffers(src, dst);
            auto op = self.create<hivm::LoadOp>(TypeRange{}, src, dst,
                                                hivm::PadModeAttr{}, Value{},
                                                Value{}, Value{});
            if (l2CacheCtrl)
              op->setAttr("eviction_policy", *l2CacheCtrl);
          },
          py::arg("src"), py::arg("dst"),
          py::arg("l2_cache_ctrl") = std::nullopt)
      .def(
          "create_tla_store",
          [](TLABuilder &self, Value src, Value dst) {
            checkDmaBuffers(src, dst);
            self.create<hivm::StoreOp>(TypeRange{}, src, dst);
          },
          py::arg("src"), py::arg("dst"))
      .def(
          "create_tla_nd2nz",
          [](TLABuilder &self, Value src, Value dst, const py::dict &attrs) {
            checkDmaBuffers(src, dst);
            auto op = self.create<hivm::ND2NZOp>(
                TypeRange{}, src, dst, self.getBuilder().getUnitAttr());
            setDmaAttrs(op, attrs);
          },
          py::arg("src"), py::arg("dst"), py::arg("attrs"))
      .def(
          "create_tla_copy",
          [](TLABuilder &self, Value src, Value dst, const py::dict &attrs,
             std::optional<Value> padValue) {
            checkDmaBuffers(src, dst);
            auto op = self.create<hivm::CopyOp>(TypeRange{}, src, dst);
            if (padValue)
              op.getPadValueMutable().assign(*padValue);
            setDmaAttrs(op, attrs);
          },
          py::arg("src"), py::arg("dst"), py::arg("attrs"),
          py::arg("pad_value") = std::nullopt)
      .def("create_tla_l12ub",
           [](TLABuilder &self, Value src, Value dst) {
             checkDmaBuffers(src, dst);
             self.create<hivm::L12UBOp>(TypeRange{}, src, dst);
           })
      .def("create_tla_l12bt",
           [](TLABuilder &self, Value src, Value dst, Value n) {
             checkDmaBuffers(src, dst);
             self.create<hivm::L12BTOp>(TypeRange{}, src, dst,
                                        dmaIndexOperand(self, n));
           })
      .def(
          "create_tla_l12l0",
          [](TLABuilder &self, Value src, Value dst, bool isTransposed) {
            checkDmaBuffers(src, dst);
            auto srcType = cast<MemRefType>(src.getType());
            auto dstType = cast<MemRefType>(dst.getType());
            auto space = [](MemRefType type) {
              return dyn_cast_or_null<hivm::AddressSpaceAttr>(
                  type.getMemorySpace());
            };
            if (!space(srcType) || !space(dstType) ||
                space(srcType).getAddressSpace() != hivm::AddressSpace::L1 ||
                (space(dstType).getAddressSpace() != hivm::AddressSpace::L0A &&
                 space(dstType).getAddressSpace() != hivm::AddressSpace::L0B))
              throw py::value_error("copy_l1_to_l0 requires L1 to L0A/L0B");
            Type elem = srcType.getElementType();
            if (elem != dstType.getElementType() ||
                !(elem.isF16() || elem.isBF16() || elem.isF32()))
              throw py::type_error(
                  "copy_l1_to_l0 requires matching f16/bf16/f32");
            int64_t c0 = 256 / srcType.getElementTypeBitWidth();
            for (auto type : {srcType, dstType}) {
              if (!type.hasStaticShape() ||
                  (type.getRank() != 2 && type.getRank() != 4))
                throw py::value_error(
                    "copy_l1_to_l0 requires static rank 2 or 4");
              if (type.getRank() == 4 &&
                  (type.getDimSize(2) != 16 || type.getDimSize(3) != c0))
                throw py::value_error(
                    "copy_l1_to_l0 physical views require inner dimensions "
                    "(16, C0), where C0 = 32 / sizeof(dtype)");
            }
            auto op = self.create<hivm::L12L0Op>(src, dst, isTransposed);
            // The native builder derives the copy extent from dst. Keep the
            // operands' layouts, offsets and strides for the NPUIR pipeline.
            int64_t k = op.getKPartAttr().getInt();
            int64_t mn = op.getMAttr().getInt();
            if (k <= 0 || mn <= 0 || k % 16 || mn % 16) {
              op.erase();
              throw py::value_error(
                  "copy_l1_to_l0 K and M/N must be multiples of 16");
            }
          },
          py::arg("src"), py::arg("dst"), py::arg("is_transposed") = false)
      .def(
          "create_tla_fixpipe",
          [](TLABuilder &self, Value src, Value dst, const py::dict &attrs,
             std::optional<Value> quantScale,
             std::optional<int32_t> unitFlagCtrl,
             std::optional<int64_t> unitFlagGroupId) {
            checkDmaBuffers(src, dst);
            auto &builder = self.getBuilder();
            auto *ctx = builder.getContext();
            auto op = self.create<hivm::FixpipeOp>(
                TypeRange{}, src, dst,
                hivm::FixpipeDMAModeAttr::get(ctx, hivm::FixpipeDMAMode::NZ2NZ),
                hivm::FixpipeDualDstModeAttr{}, hivm::FixpipeSubBlockAttr{},
                hivm::FixpipePreQuantModeAttr::get(
                    ctx, hivm::FixpipePreQuantMode::NO_QUANT),
                hivm::FixpipePreReluModeAttr::get(
                    ctx, hivm::FixpipePreReluMode::NO_RELU),
                builder.getBoolAttr(false), builder.getBoolAttr(true),
                quantScale.value_or(Value{}));
            setDmaAttrs(op, attrs);
            setUnitFlagAttrs(builder, op, unitFlagCtrl, unitFlagGroupId);
          },
          py::arg("src"), py::arg("dst"), py::arg("attrs"),
          py::arg("quant_scale") = std::nullopt,
          py::arg("unit_flag_ctrl") = std::nullopt,
          py::arg("unit_flag_group_id") = std::nullopt)
      .def("create_tla_get_sub_block_idx",
           [](TLABuilder &self) -> Value {
             return self
                 .create<hivm::GetSubBlockIdxOp>(self.getBuilder().getI64Type())
                 .getResult();
           })
      .def("create_tla_set_ctrl",
           [](TLABuilder &self, bool enable, int64_t idx) {
             self.create<hivm::SetCtrlOp>(
                 self.getBuilder().getBoolAttr(enable),
                 self.getBuilder().getI64IntegerAttr(idx));
           })
      .def(
          "create_tla_set_atomic",
          [](TLABuilder &self, const std::string &kind, Type type) {
            hivm::AtomicKind atomicKind;
            if (kind == "none")
              atomicKind = hivm::AtomicKind::NONE;
            else if (kind == "add")
              atomicKind = hivm::AtomicKind::ADD;
            else if (kind == "max")
              atomicKind = hivm::AtomicKind::MAX;
            else if (kind == "min")
              atomicKind = hivm::AtomicKind::MIN;
            else
              throw std::invalid_argument("unsupported TLA atomic kind: " +
                                          kind);
            auto *ctx = self.getBuilder().getContext();
            self.create<hivm::SetAtomicOp>(
                hivm::AtomicKindAttr::get(ctx, atomicKind),
                TypeAttr::get(type));
          },
          py::arg("kind"), py::arg("type"))
      // Print at the buffer stage: hivm.hir.debug accepts memref/scalar
      // operands directly, no tt.print detour.
      .def(
          "create_hivm_debug",
          [](TLABuilder &self, std::string debugtype, std::string prefix,
             bool hex, Value value) {
            if (!value)
              throw std::invalid_argument("TLA debug requires a value operand");
            self.create<hivm::DebugOp>(debugtype, prefix, hex, value);
          },
          py::arg("debugtype"), py::arg("prefix"), py::arg("hex"),
          py::arg("value"))
      // C = A x B (+C): A=(M,K)/B=(K,N) in L1, C in L0C (f32/i32).
      // init_condition clears L0C first (clear_accum), real_m/k/n are the
      // actual tile sizes (arith.constant index); transposes set UnitAttrs.
      .def(
          "create_hivm_mmadl1",
          [](TLABuilder &self, Value a, Value b, Value c, bool init_condition,
             int64_t real_m, int64_t real_k, int64_t real_n, bool transposeA,
             bool transposeB, std::optional<int32_t> unitFlagCtrl,
             std::optional<int64_t> unitFlagGroupId) {
            auto &builder = self.getBuilder();
            auto loc = self.getLastLoc();
            auto init = builder.create<arith::ConstantOp>(
                loc, builder.getI1Type(), builder.getBoolAttr(init_condition));
            auto m = builder.create<arith::ConstantIndexOp>(loc, real_m);
            auto k = builder.create<arith::ConstantIndexOp>(loc, real_k);
            auto n = builder.create<arith::ConstantIndexOp>(loc, real_n);
            auto aTrans = transposeA ? builder.getUnitAttr() : UnitAttr{};
            auto bTrans = transposeB ? builder.getUnitAttr() : UnitAttr{};
            auto op = self.create<hivm::MmadL1Op>(
                TypeRange{}, a, b, init, m, k, n, c,
                /*per_channel_bias=*/Value{}, /*a_transpose=*/aTrans,
                /*b_transpose=*/bTrans, /*enable_HF32=*/UnitAttr{},
                /*enable_I4=*/UnitAttr{});
            setUnitFlagAttrs(builder, op, unitFlagCtrl, unitFlagGroupId);
          },
          py::arg("a"), py::arg("b"), py::arg("c"), py::arg("init_condition"),
          py::arg("real_m"), py::arg("real_k"), py::arg("real_n"),
          py::arg("transpose_a") = false, py::arg("transpose_b") = false,
          py::arg("unit_flag_ctrl") = std::nullopt,
          py::arg("unit_flag_group_id") = std::nullopt)
      .def(
          "create_hivm_mmadl0",
          [](TLABuilder &self, Value a, Value b, Value c,
             const py::object &initCondition, int64_t real_m, int64_t real_k,
             int64_t real_n, std::optional<Value> bias, bool disableGemv,
             std::optional<int32_t> unitFlagCtrl) {
            auto &builder = self.getBuilder();
            auto loc = self.getLastLoc();
            auto boolConstant = [&](bool value) -> Value {
              return builder.create<arith::ConstantOp>(
                  loc, builder.getI1Type(), builder.getBoolAttr(value));
            };
            Value init;
            if (py::isinstance<py::bool_>(initCondition))
              init = boolConstant(initCondition.cast<bool>());
            else
              init = initCondition.cast<Value>();
            if (!init || !init.getType().isInteger(1))
              throw std::invalid_argument(
                  "mmad_l0 init_condition must be a bool or scalar i1 value");
            auto m = builder.create<arith::ConstantIndexOp>(loc, real_m);
            auto k = builder.create<arith::ConstantIndexOp>(loc, real_k);
            auto n = builder.create<arith::ConstantIndexOp>(loc, real_n);
            auto op = self.create<hivm::MmadL0Op>(
                TypeRange{}, a, b, m, k, n, c,
                /*k_direction_align=*/boolConstant(false),
                /*is_with_bias=*/boolConstant(bias.has_value()), init,
                /*enable_HF32=*/UnitAttr{}, /*enable_I4=*/UnitAttr{},
                bias.value_or(Value{}), builder.getBoolAttr(disableGemv));
            setUnitFlagAttrs(builder, op, unitFlagCtrl, std::nullopt);
          },
          py::arg("a"), py::arg("b"), py::arg("c"), py::arg("init_condition"),
          py::arg("real_m"), py::arg("real_k"), py::arg("real_n"),
          py::arg("bias") = std::nullopt, py::arg("disable_gemv") = true,
          py::arg("unit_flag_ctrl") = std::nullopt)
      // C = MX(A, ScaleA) x MX(B, ScaleB) (+bias): A/B and the E8M0 scales are
      // in L1, C is an L0C accumulator. lhs_format/rhs_format are the native
      // HIVMMatmulDataformat codes (1=E5M2, 2=E4M3, 3=E2M1) and are only set
      // for packed integer operands; FP8 element types encode the format.
      .def(
          "create_hivm_mmadmx",
          [](TLABuilder &self, Value a, Value b, Value scaleA, Value scaleB,
             Value c, bool init_condition, int64_t real_m, int64_t real_k,
             int64_t real_n, std::optional<int32_t> lhsFormat,
             std::optional<int32_t> rhsFormat, bool transposeA, bool transposeB,
             std::optional<Value> perChannelBias) {
            auto &builder = self.getBuilder();
            auto loc = self.getLastLoc();
            auto init = builder.create<arith::ConstantOp>(
                loc, builder.getI1Type(), builder.getBoolAttr(init_condition));
            auto m = builder.create<arith::ConstantIndexOp>(loc, real_m);
            auto k = builder.create<arith::ConstantIndexOp>(loc, real_k);
            auto n = builder.create<arith::ConstantIndexOp>(loc, real_n);
            auto aTrans = transposeA ? builder.getUnitAttr() : UnitAttr{};
            auto bTrans = transposeB ? builder.getUnitAttr() : UnitAttr{};
            auto lhsAttr = lhsFormat ? builder.getI32IntegerAttr(*lhsFormat)
                                     : IntegerAttr{};
            auto rhsAttr = rhsFormat ? builder.getI32IntegerAttr(*rhsFormat)
                                     : IntegerAttr{};
            self.create<hivm::MmadMxL1Op>(
                TypeRange{}, a, b, scaleA, scaleB, init, m, k, n, c,
                /*lhsFormat=*/lhsAttr, /*rhsFormat=*/rhsAttr,
                /*a_transpose=*/aTrans, /*b_transpose=*/bTrans,
                /*per_channel_bias=*/perChannelBias.value_or(Value{}));
          },
          py::arg("a"), py::arg("b"), py::arg("scale_a"), py::arg("scale_b"),
          py::arg("c"), py::arg("init_condition"), py::arg("real_m"),
          py::arg("real_k"), py::arg("real_n"),
          py::arg("lhs_format") = std::nullopt,
          py::arg("rhs_format") = std::nullopt, py::arg("transpose_a") = false,
          py::arg("transpose_b") = false,
          py::arg("per_channel_bias") = std::nullopt)
      // GM -> L1 MX scale load (hivm.hir.load_scale). The source is a 2-D ND
      // E8M0 tensor and the destination the 4-D zZ/nN fractal buffer.
      .def(
          "create_hivm_load_mx_scale",
          [](TLABuilder &self, Value src, Value dst, bool isTransposed) {
            checkDmaBuffers(src, dst);
            self.create<hivm::LoadMXScaleOp>(TypeRange{}, src, dst,
                                             isTransposed);
          },
          py::arg("src"), py::arg("dst"), py::arg("is_transposed") = false)
      .def("create_scope_op",
           [](TLABuilder &self, py::dict &scopeAttrs,
              std::vector<Type> resultTypes) -> OpState {
             llvm::SmallVector<NamedAttribute> attrs;
             for (auto item : scopeAttrs) {
               std::string key = py::cast<std::string>(item.first);
               Attribute value = py::cast<Attribute>(item.second);
               attrs.push_back(
                   NamedAttribute(self.getBuilder().getStringAttr(key), value));
             }
             auto scopeOp = self.create<scope::ScopeOp>(TypeRange(resultTypes));
             scopeOp->setAttrs(attrs);
             return OpState(scopeOp);
           })
      .def("create_tla_stage",
           [](TLABuilder &, std::vector<OpState> tasks) {
             OpState last = tasks.at(tasks.size() - 1);
             if (tasks.size() == 1)
               return last;
             OpBuilder builder(last.getOperation());
             auto stage =
                 builder.create<scope::ScopeOp>(last.getLoc(), TypeRange{});
             Block &body = stage.getRegion().emplaceBlock();
             for (auto task : tasks)
               task->moveBefore(&body, body.end());
             builder.setInsertionPointToEnd(&body);
             builder.create<scope::ReturnOp>(last.getLoc(), ValueRange{});
             return OpState(stage);
           })
      .def("create_tla_pipeline",
           [](TLABuilder &self, Value stop) {
             auto &builder = self.getBuilder();
             if (!stop.getType().isInteger(32) && !stop.getType().isInteger(64))
               throw py::value_error("pipeline stop must be i32 or i64");
             Value lb = self.create<arith::ConstantIndexOp>(0);
             Value ub =
                 self.create<arith::IndexCastOp>(builder.getIndexType(), stop);
             Value step = self.create<arith::ConstantIndexOp>(1);
             auto loop = self.create<scf::ForOp>(lb, ub, step);
             // Python emits the body and its yield after scope/carry checks.
             loop.getBody()->getTerminator()->erase();
             builder.setInsertionPointToStart(loop.getBody());
             Value iv = self.create<arith::IndexCastOp>(builder.getI64Type(),
                                                        loop.getInductionVar());
             auto bound = stop.getDefiningOp<arith::ConstantIntOp>();
             return std::make_tuple(loop, iv, !bound || bound.value() > 1);
           })
      // Ensures the TLA scope has its entry block; the cann-shared
      // create_scope_op makes its own, so the emplace stays here to avoid
      // two blocks in non-TLA scopes.
      // pybind11 wraps Block in unique_ptr; reference keeps it alive.
      .def(
          "get_scope_entry_block",
          [](TLABuilder &self, OpState op) -> Block * {
            Region &region = op->getRegion(0);
            if (region.empty())
              region.emplaceBlock();
            return &region.front();
          },
          py::return_value_policy::reference)
      // Set an attribute on an existing operation. module.get_function is not
      // usable for the ttadapter entry: triton_to_linalg lowers it from
      // triton::FuncOp to mlir func::FuncOp, so lookupSymbol<FuncOp> misses it
      // (module.walk returns the operation itself).
      .def(
          "set_op_attr",
          [](TLABuilder &self, Operation *op, std::string &name,
             Attribute &attr) -> void { op->setAttr(name, attr); },
          py::arg("op"), py::arg("name"), py::arg("attr"));
}
