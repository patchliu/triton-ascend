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
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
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
#include <vector>

using namespace mlir;
namespace py = pybind11;

struct TLABuilder : public AscendNPUIROpBuilder {
  explicit TLABuilder(MLIRContext *context, std::string target = "",
                      std::string compile_mode = "simd")
      : AscendNPUIROpBuilder(context, target, compile_mode) {}
};

namespace {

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
    module->walk([&](Operation *op) {
      if (!op->getName().isRegistered())
        throw py::value_error("Unregistered IR fragment operation: " +
                              op->getName().getStringRef().str());
      // LLVM 19 has no operand bundles on assume; newer LLVM requires
      // the empty sizes attribute even for the same single-condition hint.
      if (auto assume = dyn_cast<LLVM::AssumeOp>(op);
          assume && assume->getNumOperands() == 1 &&
          !assume.getOpBundleSizesAttr())
        assume.setOpBundleSizesAttr(builder.getDenseI32ArrayAttr({}));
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
    results.reserve(ret.getNumOperands());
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
