# Triton TLA 与 NPU-IR Python API 对比及渐进迁移

核对时间：2026-12-04。Triton-Ascend `origin/main-dev`：`29f0f857b958a6f584bf767b38fe0af84dc32b86`；NPU-IR PR #5866：`d77535bfb183101e3692abb47aa2d46c66c9da38`；设备兼容修复：`b4ef8f69495875bdac888efc07898d5239e0622c`；公共 fragment API：`346530cc7369ccdb27786fb5726e8cce81df35bf`。

## 结论与范围

- 本分支迁移 `tla.simd` 操作、枚举和 `tla.math.compensated_rstd`。Triton 的 AST、JIT/runtime 调用流程、buffer/vector、Memory、DMA、Cube、Scalar、Sync、Debug 与编译后端保持现有实现。
- `tla.math` 保留 Scalar helper；`compensated_rstd` 整体委托 NPU-IR，避免在 Triton 重复实现或逐内部操作导入片段。
- NPU-IR 和 Triton 链接独立 MLIR；只传递 IR 文本、类型描述和 operand 列表，不跨库传递原生 Value/capsule。
- `_bridge.bind()` 是所有渐进迁移接口共用的适配器，统一转换 Scalar/Buffer/Vector、嵌套结果和关键字参数；NPU-IR 负责构建片段，Triton 公共 builder 负责导入。Context 按编译模块持有，指纹计算归属 JIT。
- 删除 43 个旧原生 SIMD 入口、4 个无调用者的 HIVM 别名及无调用者的 FuncOp 暴露；删除重复的 `simd_semantic.py` 和纯转发 `dispatch.py`。尚未迁移的 Memory/DMA/Cube/Sync 仍使用原实现。
- 最新 main-dev 相对旧迁移原型基线 `50e450955b`，TLA 目录的功能变化集中在 L1→L0 简化和 L0C→UB NZ2NZ 检查；它们不进入本次 SIMD-only 迁移。

## 相对之前迁移基线的上游变化

对比 `50e450955b` 至 `29f0f857b`，TLA 目录只有两项接口实现变动：

| 提交 | 变化 | 对迁移的影响 |
|---|---|---|
| [6a4375b7f](https://github.com/triton-lang/triton-ascend/commit/6a4375b7fe0a92e3a124ee98c31680c906661f17) | `CopyL1ToL0Params` 只保留 `is_transpose`，从 view 推导 K 分区 | NPU wrapper 尚需同步；本分支保留 Triton DMA |
| [2dcafaee7](https://github.com/triton-lang/triton-ascend/commit/2dcafaee7a65877e6a950f46121ade12067a71d1) | NZ2NZ 检查 4D blocked 输出和目的 stride 范围 | NPU wrapper 尚缺同样的前端检查；本分支保留 Triton DMA |

其余 SIMD、Scalar、Cube、Memory、Sync、Math 的公开接口在上述区间没有源码变动。下表进一步比较它们与当前 NPU-IR API 的调用形式和适配边界。

## 已确认的接口差异

1. `CopyL1ToL0Params`：main-dev 已删除 K 分区字段，`copy_l1_to_l0(src, dst)` 直接可用；当前 NPU-IR wrapper 仍要求六个字段。不可直接全量替换 DMA。
2. `copy_l0c_to_ub`：main-dev 在 NZ2NZ 模式下要求 4D blocked 输出，并检查目的 block stride 上限；NPU Python wrapper 的前端检查尚未同步。
3. 类型和值：NPU-IR 使用 signless 物理整数加逻辑 dtype；Triton 保留 tl.base_type/base_value 协议。SIMD 桥接负责包装输入并将返回值还原为 Triton 对象。
4. `copy_l1_to_fb` / `CopyL12FBParams` / L0A_SF / L0B_SF 是 Triton 预留接口，当前本就没有可用 lowering；NPU-IR 不导出它们。
5. `scope` / `pipeline` 名称相近不代表 visitor 可替换；本次保留 Triton 自己的 region 与任务构建。
6. `vsubcs`：当前 PR API 的借位标志极性与 Triton 不一致；设备精度测试已复现，兼容分支 `b4ef8f694` 在入/出端翻转 predicate。
7. SIMD 需要逐项验证返回 dtype/lane、mask、MERGING、rounding/part、索引和 buffer offset；签名扫描不能替代编译与设备测试。

NPU-IR 额外公开 `Scalar` / `Buffer` / `Vector` / `BufferAccess` 和 `build_context`，它们是共享操作的逻辑类型和值协议。本分支仅在桥接内部使用这些对象，返回时恢复 Triton 的 `vector` / scalar；不要求更换 Triton AST 或外部 kernel 写法。

## 全接口调用形状

表格去掉 Triton 注入的 `_semantic` 和 Python 类型注解；保留参数名、默认值、keyword-only 边界。类列出构造参数、dataclass 字段或枚举成员。共享类型/值协议差异对所有操作都适用。

| 分组 | 接口 | main-dev | NPU-IR | 差异及本次处理 |
|---|---|---|---|---|
| alloc | `tla.alloc` | `(shape, dtype, space=None)` | `(shape, dtype, space=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| view | `tla.subview` | `(src, offsets, sizes, strides=None)` | `(src, offsets, sizes, strides=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| view | `tla.view` | `(src, shape, strides=None, offsets=None)` | `(src, shape, strides=None, offsets=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| view | `tla.reshape` | `(src, shape)` | `(src, shape)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| fill | `tla.fill` | `(dst, value)` | `(dst, value)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.L2CachePolicy` | `{NORMAL_FV='EvictFirst', NORMAL_LV='EvictLast'}` | `{NORMAL_FV='EvictFirst', NORMAL_LV='EvictLast'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.AtomicKind` | `{NONE='none', ADD='add', MAX='max', MIN='min'}` | `{NONE='none', ADD='add', MAX='max', MIN='min'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.UnitFlagMode` | `{DISABLED=0, RESERVED=1, ENABLED_WITHOUT_UPDATE=2, ENABLED_WITH_UPDATE=3}` | `{DISABLED=0, RESERVED=1, ENABLED_WITHOUT_UPDATE=2, ENABLED_WITH_UPDATE=3}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.FixpipeDMAMode` | `{NZ2ND='nz2nd', NZ2DN='nz2dn', NZ2NZ='normal'}` | `{NZ2ND='nz2nd', NZ2DN='nz2dn', NZ2NZ='normal'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.FixpipeDualDstMode` | `{NO_DUAL='NO_DUAL', ROW_SPLIT='ROW_SPLIT', COLUMN_SPLIT='COLUMN_SPLIT'}` | `{NO_DUAL='NO_DUAL', ROW_SPLIT='ROW_SPLIT', COLUMN_SPLIT='COLUMN_SPLIT'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.FixpipeSubBlock` | `{SUB_BLOCK_0='sub_block_0', SUB_BLOCK_1='sub_block_1'}` | `{SUB_BLOCK_0='sub_block_0', SUB_BLOCK_1='sub_block_1'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.FixpipePreQuantMode` | `{NO_QUANT='NO_QUANT', F322F16='F322F16', S322I8='S322I8', QF322F32_PRE='QF322F32_PRE', F322BF16='F322BF16'}` | `{NO_QUANT='NO_QUANT', F322F16='F322F16', S322I8='S322I8', QF322F32_PRE='QF322F32_PRE', F322BF16='F322BF16'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.FixpipePreReluMode` | `{NO_RELU='NO_RELU', NORMAL_RELU='NORMAL_RELU', LEAKY_RELU='LEAKY_RELU', P_RELU='P_RELU'}` | `{NO_RELU='NO_RELU', NORMAL_RELU='NORMAL_RELU', LEAKY_RELU='LEAKY_RELU', P_RELU='P_RELU'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.LoadGM2UBParams` | `(l2_cache_ctrl=None)` | `(l2_cache_ctrl=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.LoadGM2L1Mode` | `{ENABLE_ND2NZ='enable_nd2nz'}` | `{ENABLE_ND2NZ='enable_nd2nz'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.LoadGM2L1Params` | `(l2_cache_ctrl=None, mode=LoadGM2L1Mode.ENABLE_ND2NZ)` | `(l2_cache_ctrl=None, mode=LoadGM2L1Mode.ENABLE_ND2NZ)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.CopyL12BTParams` | `(n=None)` | `(n=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.CopyL12FBParams` | `class` | `—` | Triton 的占位配置；NPU 未导出。 |
| dma | `tla.CopyL1ToL0Params` | `(is_transpose=False)` | `(is_transpose=False, k_part_idx=None, k_part=None, k_part_ceil=None, k_part_loop=None, k_part_actual=None, m=None)` | 实质差异：main-dev 只保留 is_transpose；NPU 仍有六个底层分区字段。 |
| dma | `tla.FixpipeL0C2GMParams` | `(dma_mode=FixpipeDMAMode.NZ2NZ, pre_quant=FixpipePreQuantMode.NO_QUANT, pre_relu=FixpipePreReluMode.NO_RELU, quant_scale=None, unit_flag_ctrl=None, unit_flag_group_id=None)` | `(dma_mode=FixpipeDMAMode.NZ2NZ, pre_quant=FixpipePreQuantMode.NO_QUANT, pre_relu=FixpipePreReluMode.NO_RELU, quant_scale=None, unit_flag_ctrl=None, unit_flag_group_id=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.FixpipeL0C2L1Params` | `(dma_mode=FixpipeDMAMode.NZ2NZ, pre_quant=FixpipePreQuantMode.NO_QUANT, pre_relu=FixpipePreReluMode.NO_RELU, channel_split=False, c0_pad_en=True, unit_flag_ctrl=None, unit_flag_group_id=None, quant_scale=None)` | `(dma_mode=FixpipeDMAMode.NZ2NZ, pre_quant=FixpipePreQuantMode.NO_QUANT, pre_relu=FixpipePreReluMode.NO_RELU, channel_split=False, c0_pad_en=True, unit_flag_ctrl=None, unit_flag_group_id=None, quant_scale=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.FixpipeL0C2UBParams` | `(dma_mode=FixpipeDMAMode.NZ2NZ, dual_dst_mode=FixpipeDualDstMode.NO_DUAL, sub_block_idx=FixpipeSubBlock.SUB_BLOCK_0, pre_quant=FixpipePreQuantMode.NO_QUANT, pre_relu=FixpipePreReluMode.NO_RELU, quant_scale=None, unit_flag_ctrl=None, unit_flag_group_id=None)` | `(dma_mode=FixpipeDMAMode.NZ2NZ, dual_dst_mode=FixpipeDualDstMode.NO_DUAL, sub_block_idx=FixpipeSubBlock.SUB_BLOCK_0, pre_quant=FixpipePreQuantMode.NO_QUANT, pre_relu=FixpipePreReluMode.NO_RELU, quant_scale=None, unit_flag_ctrl=None, unit_flag_group_id=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.load_gm_to_ub` | `(src, dst, params=None)` | `(src, dst, params=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.store_ub_to_gm` | `(src, dst)` | `(src, dst)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.load_gm_to_l1` | `(src, dst, params=None)` | `(src, dst, params=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.load_gm_to_l1_mx_scale` | `(src, dst, params=None)` | `(src, dst, params=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.copy_ub_to_l1` | `(src, dst)` | `(src, dst)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.copy_l1_to_ub` | `(src, dst)` | `(src, dst)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.copy_l1_to_bt` | `(src, dst, params=None)` | `(src, dst, params=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.copy_l1_to_fb` | `(src, dst, params=None)` | `—` | Triton 是明确报 NotImplementedError 的占位入口；NPU 未导出，不代表已有可用能力缺失。 |
| dma | `tla.copy_l1_to_l0` | `(src, dst, params=None)` | `(src, dst, params=None)` | 实质差异：main-dev 已从 view 推导范围；NPU API 仍要求 k_part_* / m。本次保留旧 DMA。 |
| dma | `tla.store_l0c_to_gm` | `(src, dst, params=None)` | `(src, dst, params=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.copy_l0c_to_ub` | `(src, dst, params=None)` | `(src, dst, params=None)` | 签名相同，但 main-dev 新增 NZ2NZ 的 4D / 16-bit stride 前端检查；NPU Python wrapper 未同步。 |
| dma | `tla.copy_l0c_to_l1` | `(src, dst, params=None)` | `(src, dst, params=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.set_ctrl` | `(enable, idx)` | `(enable, idx)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| dma | `tla.set_atomic` | `(kind, dtype)` | `(kind, dtype)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| cube | `tla.cube.MxFormat` | `{E5M2='e5m2', E4M3='e4m3', E2M1='e2m1'}` | `{E5M2='e5m2', E4M3='e4m3', E2M1='e2m1'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| cube | `tla.cube.mmad` | `(a, b, acc, transpose_a=False, transpose_b=False, clear_accum=False, unit_flag_ctrl=None, *, unit_flag_group_id=None, real_m=None, real_k=None, real_n=None)` | `(a, b, acc, transpose_a=False, transpose_b=False, clear_accum=False, unit_flag_ctrl=None, *, unit_flag_group_id=None, real_m=None, real_k=None, real_n=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| cube | `tla.cube.mmad_l0` | `(a, b, acc, *, m, n, k, bias=None, clear_accum=False, disable_gemv=True, unit_flag_ctrl=None)` | `(a, b, acc, *, m, n, k, bias=None, clear_accum=False, disable_gemv=True, unit_flag_ctrl=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| cube | `tla.cube.mmad_mx` | `(a, b, scale_a, scale_b, acc, *, format_a=None, format_b=None, transpose_a=False, transpose_b=False, clear_accum=False, bias=None, real_m=None, real_k=None, real_n=None)` | `(a, b, scale_a, scale_b, acc, *, format_a=None, format_b=None, transpose_a=False, transpose_b=False, clear_accum=False, bias=None, real_m=None, real_k=None, real_n=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| scalar | `tla.load_scalar` | `(buf)` | `(buf)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| scalar | `tla.store_scalar` | `(buf, value)` | `(buf, value)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| scalar | `tla.select` | `(condition, true_value, false_value)` | `(condition, true_value, false_value)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| scalar | `tla.abs` | `(x)` | `(x)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| scalar | `tla.maximum` | `(a, b, propagate_nan=tl.PropagateNan.NONE)` | `(a, b, propagate_nan=PropagateNan.NONE)` | 参数与默认语义相同；PropagateNan 的命名空间拼写不同。本次保留 Triton scalar。 |
| scalar | `tla.minimum` | `(a, b, propagate_nan=tl.PropagateNan.NONE)` | `(a, b, propagate_nan=PropagateNan.NONE)` | 参数与默认语义相同；PropagateNan 的命名空间拼写不同。本次保留 Triton scalar。 |
| scalar | `tla.cast` | `(input, dtype, fp_downcast_rounding=None, bitcast=False)` | `(input, dtype, fp_downcast_rounding=None, bitcast=False)` | 签名形状之外仍有 Triton scalar promotion、weak literal 等规则；本次保留原 scalar。 |
| scalar | `tla.max_value` | `(dtype)` | `(dtype)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| scalar | `tla.cdiv` | `(x, div, _generator=None)` | `(x, div)` | _generator 是 Triton AST 注入参数；用户调用形状一致，本次保留原实现。 |
| scalar | `tla.infinity` | `(dtype)` | `(dtype)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| scalar | `tla.clamp` | `(x, min, max, propagate_nan=tl.PropagateNan.NONE)` | `(x, min, max, propagate_nan=PropagateNan.NONE)` | 参数与默认语义相同；PropagateNan 的命名空间拼写不同。本次保留 Triton scalar。 |
| sync | `tla.sync.barrier` | `(pipe)` | `(pipe)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.set_flag` | `(pipe1, pipe2, event_id)` | `(pipe1, pipe2, event_id)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.wait_flag` | `(pipe1, pipe2, event_id)` | `(pipe1, pipe2, event_id)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.sync_all` | `(mode)` | `(mode)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.block_set_flag` | `(mode, pipe, flagid)` | `(mode, pipe, flagid)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.block_wait_flag` | `(mode, pipe, flagid)` | `(mode, pipe, flagid)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.mutex_lock` | `(bufid, pipe, mode=False)` | `(bufid, pipe, mode=False)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.mutex_unlock` | `(bufid, pipe, mode=False)` | `(bufid, pipe, mode=False)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.sub_block_id` | `()` | `()` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.MODE` | `{INTER=0, SUBBLOCK=1, BLOCK=2, INTRA=3}` | `{INTER=0, SUBBLOCK=1, BLOCK=2, INTRA=3}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| sync | `tla.sync.PIPE` | `{S='PIPE_S', V='PIPE_V', M='PIPE_M', MTE1='PIPE_MTE1', MTE2='PIPE_MTE2', MTE3='PIPE_MTE3', F='PIPE_FIX', ALL='PIPE_ALL', PIPE_S=S, PIPE_V=V, PIPE_M=M, PIPE_MTE1=MTE1, PIPE_MTE2=MTE2, PIPE_MTE3=MTE3, PIPE_FIX=F, PIPE_ALL=ALL}` | `{S='PIPE_S', V='PIPE_V', M='PIPE_M', MTE1='PIPE_MTE1', MTE2='PIPE_MTE2', MTE3='PIPE_MTE3', F='PIPE_FIX', ALL='PIPE_ALL'}` | 调用参数或默认值表达有差异，见两列；需要桥接/兼容验证。 |
| math | `tla.compensated_rstd` | `(square_sum, hidden, eps)` | `(square_sum, hidden, eps)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| math | `tla.truncmod` | `(a, b)` | `(a, b)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| math | `tla.sqrt` | `(x)` | `(x)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| debug | `tla.device_assert` | `(cond, msg='')` | `(cond, msg='')` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| debug | `tla.device_print` | `(prefix, *args, hex=False, _generator=None)` | `(prefix, *args, hex=False)` | _generator 是 Triton AST 注入参数；用户调用形状一致，本次保留原实现。 |
| aux_ops | `tla.annotate_multi_buffer` | `(buf, versions)` | `(buf, versions)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| aux_ops | `tla.assume` | `(cond)` | `(cond)` | 分别调用各自 LLVM binding；本次保留 Triton 实现，避免跨 LLVM 方言版本。 |
| simd | `tla.simd.MODE` | `{ZEROING='MODE_ZEROING', MERGING='MODE_MERGING'}` | `{ZEROING='MODE_ZEROING', MERGING='MODE_MERGING'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.LOAD_DIST` | `{NORM='NORM', UNPK_B8='UNPK_B8', UNPK_B16='UNPK_B16', UNPK_B32='UNPK_B32', UNPK4_B8='UNPK4_B8', BLK='BLK', BRC_B8='BRC_B8', BRC_B16='BRC_B16', BRC_B32='BRC_B32', BRC_B64='BRC_B64', DINTLV_B8='DINTLV_B8', DINTLV_B16='DINTLV_B16', DINTLV_B32='DINTLV_B32', BDINTLV='BDINTLV', E2B_B16='E2B_B16', E2B_B32='E2B_B32', SPLT2CHN_B8='SPLT2CHN_B8', SPLT2CHN_B16='SPLT2CHN_B16', SPLT4CHN_B8='SPLT4CHN_B8', US_B8='US_B8', US_B16='US_B16', DS_B8='DS_B8', DS_B16='DS_B16', US='US', DS='DS', PK='PK'}` | `{NORM='NORM', UNPK_B8='UNPK_B8', UNPK_B16='UNPK_B16', UNPK_B32='UNPK_B32', UNPK4_B8='UNPK4_B8', BLK='BLK', BRC_B8='BRC_B8', BRC_B16='BRC_B16', BRC_B32='BRC_B32', BRC_B64='BRC_B64', DINTLV_B8='DINTLV_B8', DINTLV_B16='DINTLV_B16', DINTLV_B32='DINTLV_B32', BDINTLV='BDINTLV', E2B_B16='E2B_B16', E2B_B32='E2B_B32', SPLT2CHN_B8='SPLT2CHN_B8', SPLT2CHN_B16='SPLT2CHN_B16', SPLT4CHN_B8='SPLT4CHN_B8', US_B8='US_B8', US_B16='US_B16', DS_B8='DS_B8', DS_B16='DS_B16', US='US', DS='DS', PK='PK'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.PRECISION` | `{FTZ_TRUE='FTZ_TRUE', EXACT='EXACT', VDIV_0ULP_FTZ_TRUE='VDIV_0ULP_FTZ_TRUE'}` | `{FTZ_TRUE='FTZ_TRUE', EXACT='EXACT', VDIV_0ULP_FTZ_TRUE='VDIV_0ULP_FTZ_TRUE'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.PRED_DIST` | `{NORM='NORM', US='US', DS='DS'}` | `{NORM='NORM', US='US', DS='DS'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.SQUEEZE_STORE` | `{STORED='MODE_STORED', NO_STORED='MODE_NO_STORED'}` | `{STORED='MODE_STORED', NO_STORED='MODE_NO_STORED'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.CMP` | `{EQ='EQ', NE='NE', GT='GT', GE='GE', LT='LT', LE='LE', UGT='UGT', UGE='UGE', ULT='ULT', ULE='ULE'}` | `{EQ='EQ', NE='NE', GT='GT', GE='GE', LT='LT', LE='LE', UGT='UGT', UGE='UGE', ULT='ULT', ULE='ULE'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.POS` | `{LOWEST='POS_LOWEST', HIGHEST='POS_HIGHEST'}` | `{LOWEST='POS_LOWEST', HIGHEST='POS_HIGHEST'}` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vlds` | `(ptr, offsets=None, *, dist=LOAD_DIST.NORM, elem=None)` | `(ptr, offsets=None, *, dist=LOAD_DIST.NORM, elem=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.pld` | `(ptr, offsets=None, *, width=8, dist=PRED_DIST.NORM)` | `(ptr, offsets=None, *, width=8, dist=PRED_DIST.NORM)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.pst` | `(ptr, offsets_or_val, val=None)` | `(ptr, offsets_or_val, val=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vgather` | `(ptr, index, mask=None, mode=MODE.ZEROING)` | `(ptr, index, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vgatherb` | `(base, index, mask=None)` | `(base, index, mask=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vld` | `(ptr, index, mask=None, mode=MODE.ZEROING)` | `(ptr, index, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vld2` | `(src, dist=LOAD_DIST.DINTLV_B16, off=None)` | `(src, dist=LOAD_DIST.DINTLV_B16, off=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vunpack` | `(src, target_dtype, mask=None, part=PART.EVEN, pp='pp0', signed=False, mode=MODE.ZEROING)` | `(src, target_dtype, mask=None, part=PART.EVEN, pp='pp0', signed=False, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vsts` | `(ptr, offsets_or_val, val=None, *, dist=None, mask=None)` | `(ptr, offsets_or_val, val=None, *, dist=None, mask=None)` | NPU API 要求严格逻辑 dtype；Triton 保留同宽整数按位写入，在适配层显式 vbitcast。 |
| simd | `tla.simd.vscatter` | `(src, dst, index, mask=None)` | `(src, dst, index, mask=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vsstb` | `(src, dst, stride, mask=None, update=False)` | `(src, dst, stride, mask=None, update=False)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vsub` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vor` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vmins` | `(src, scalar, mask=None, mode=MODE.ZEROING)` | `(src, scalar, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vextf` | `(src, target_dtype, mask=None, part='part_even')` | `(src, target_dtype, mask=None, part='part_even')` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vintlv` | `(src1, src2)` | `(src1, src2)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vdintlv` | `(src1, src2)` | `(src1, src2)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vbitcast` | `(src, dtype_str)` | `(src, dtype_str)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vmul` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vadd` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vadds` | `(src, scalar, mask=None, mode=MODE.ZEROING)` | `(src, scalar, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vaddc` | `(src0, src1, mask=None)` | `(src0, src1, mask=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vsubc` | `(src0, src1, mask=None)` | `(src0, src1, mask=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vaddcs` | `(src0, src1, carry, mask=None)` | `(src0, src1, carry, mask=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vsubcs` | `(src0, src1, borrow, mask=None)` | `(src0, src1, borrow, mask=None)` | 设备发现 d775 的 borrow/no-borrow 极性未转换；NPU 兼容分支 b4ef8f694 已修复。签名保持一致。 |
| simd | `tla.simd.vcpadd` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vsqz` | `(src, mask, mode=SQUEEZE_STORE.STORED)` | `(src, mask, mode=SQUEEZE_STORE.STORED)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vusqz` | `(mask, dtype='u32')` | `(mask, dtype='u32')` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vshl` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vshls` | `(src, scalar, mask=None, mode=MODE.ZEROING)` | `(src, scalar, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vshr` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vshrs` | `(src, scalar, mask=None, mode=MODE.ZEROING)` | `(src, scalar, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vdiv` | `(src0, src1, mask=None, mode=MODE.ZEROING, precision=None)` | `(src0, src1, mask=None, mode=MODE.ZEROING, precision=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vmax` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vmin` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | `(src0, src1, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vmaxs` | `(src0, scalar, mask=None, mode=MODE.ZEROING)` | `(src0, scalar, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vexp` | `(src, mask=None, mode=MODE.ZEROING, precision=None)` | `(src, mask=None, mode=MODE.ZEROING, precision=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vdup` | `(scalar, dtype, mask=None, mode=MODE.ZEROING)` | `(scalar, dtype, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vdups` | `(scalar, dtype, mask=None, mode=MODE.ZEROING)` | `(scalar, dtype, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vdupv` | `(src, mask=None, pos=POS.LOWEST, mode=MODE.ZEROING)` | `(src, mask=None, pos=POS.LOWEST, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vcvt` | `(src, target_dtype, mask=None, round=ROUND.R, sat=True, part=PART.EVEN, mode=MODE.ZEROING)` | `(src, target_dtype, mask=None, round=ROUND.R, sat=True, part=PART.EVEN, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vmula` | `(acc, src0, src1, mask=None, mode=MODE.ZEROING)` | `(acc, src0, src1, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vxor` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vmod` | `(lhs, rhs)` | `(lhs, rhs)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vsel` | `(mask, true_val, false_val)` | `(mask, true_val, false_val)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vabs` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vneg` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vnot` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vrelu` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vsqrt` | `(src, mask=None, mode=MODE.ZEROING, precision=None)` | `(src, mask=None, mode=MODE.ZEROING, precision=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vrsqrt` | `(src)` | `(src)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vlrelu` | `(src, alpha, mask=None)` | `(src, alpha, mask=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vprelu` | `(src0, src1, mask=None)` | `(src0, src1, mask=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vexp` | `(src, mask=None, mode=MODE.ZEROING, precision=None)` | `(src, mask=None, mode=MODE.ZEROING, precision=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vabsdif` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vexpdif` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | `(lhs, rhs, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vreduce` | `(src, kind, mask=None)` | `(src, kind, mask=None)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vcadd` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vcmax` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vcmin` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vcmp` | `(src0, src1, mask=None, op=CMP.EQ)` | `(src0, src1, mask=None, op=CMP.EQ)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vpack` | `(src, part='part_even')` | `(src, part='part_even')` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vreduce_min` | `(regs)` | `(regs)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vci` | `(base)` | `(base)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.membar` | `(scope)` | `(scope)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.ppack` | `(src, part=PART.LOWER)` | `(src, part=PART.LOWER)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.punpack` | `(src, part=PART.LOWER)` | `(src, part=PART.LOWER)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.pintlv` | `(src0, src1)` | `(src0, src1)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.pdintlv` | `(src0, src1)` | `(src0, src1)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vselr` | `(src, index, mask=None, mode=MODE.ZEROING)` | `(src, index, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vcgadd` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vcgmax` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| simd | `tla.simd.vcgmin` | `(src, mask=None, mode=MODE.ZEROING)` | `(src, mask=None, mode=MODE.ZEROING)` | 调用形状一致；不据此宣称 dtype/mask/rounding 行为等价。 |
| core | `tla.AddressSpace` | `{GM='gm', UB='ub', L1='l1', L0A='l0a', L0B='l0b', L0C='l0c', SSBUF='ssbuf', BT='bt', FB='fb', L0A_SF='l0a_sf', L0B_SF='l0b_sf'}` | `{GM='gm', UB='ub', L1='l1', L0A='l0a', L0B='l0b', L0C='l0c', SSBUF='ssbuf', BT='bt', FB='fb'}` | NPU 不导出 Triton 预留但未实现的 L0A_SF / L0B_SF。 |
| core | `tla.buffer_type` | `(shape, dtype, space='gm', strides=None, offset=0)` | `(shape, dtype, space='gm', strides=None, offset=0)` | 类型协议不同：Triton 继承 tl.base_type；NPU 是逻辑描述符，通过 .to_ir() 物化。 |
| core | `tla.buffer` | `(handle, ty)` | `(dtype)` | 值协议不同：Triton (handle, type)；NPU Buffer(handle, logical_dtype)。本次保留 Triton 值。 |
| core | `tla.vector_type` | `(lanes, element_ty)` | `(lanes, dtype)` | 类型协议不同：Triton 继承 tl.base_type；NPU 是逻辑描述符，通过 .to_ir() 物化。 |
| core | `tla.vector` | `(handle, ty)` | `(dtype)` | 值协议不同：Triton (handle, type)；NPU Vector(handle, logical_dtype)。桥接后返回 Triton vector。 |
| scope | `tla.scope` | `{core_mode='vector', vf_mode=None}` | `{core=hivm.TCoreType.VECTOR, vector_function=False}` | 保留 Triton 的 with / visitor 协议；NPU build_context 仅给共享操作提供同一个语义上下文。 |
| scope | `tla.scope.vector` | `{core_mode='vector'}` | `class` | 保留 Triton 的 with / visitor 协议；NPU build_context 仅给共享操作提供同一个语义上下文。 |
| scope | `tla.scope.simd` | `{core_mode='vector', vf_mode='simd'}` | `{vector_function=True}` | 保留 Triton 的 with / visitor 协议；NPU build_context 仅给共享操作提供同一个语义上下文。 |
| scope | `tla.scope.cube` | `{core_mode='cube'}` | `{core=hivm.TCoreType.CUBE}` | 保留 Triton 的 with / visitor 协议；NPU build_context 仅给共享操作提供同一个语义上下文。 |
| scope | `tla.pipeline` | `(num_iters)` | `(num_iters)` | 保留 Triton 的 with / visitor 协议；NPU build_context 仅给共享操作提供同一个语义上下文。 |
| _decorator | `tla.experimental` | `(fn=None, *, when=None, feature=None)` | `(fn)` | 调用参数或默认值表达有差异，见两列；需要桥接/兼容验证。 |
| frontend | `tla.jit` | `(fn=None, **kwargs)` | `—` | 四提交只有共享 Python API，没有独立 AST / JIT / runtime。本次保留原实现，并将 NPU API 指纹加入 cache key。 |
| alias | `tla.MxFormat` | `tla.cube.MxFormat` | `bishengir.tla.cube.MxFormat` | 同一对象的顶层 re-export，见对应命名空间。 |
| alias | `tla.sub_block_id` | `tla.sync.sub_block_id` | `bishengir.tla.sync.sub_block_id` | 同一对象的顶层 re-export，见对应命名空间。 |
| frontend | `tla.constexpr` | `triton.language.core.constexpr` | `四提交未提供同等 frontend 协议` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.program_id` | `triton.language.core.program_id` | `四提交未提供同等 frontend 协议` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.range` | `triton.language.core.range` | `四提交未提供同等 frontend 协议` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.static_range` | `triton.language.core.static_range` | `四提交未提供同等 frontend 协议` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.static_assert` | `triton.language.core.static_assert` | `四提交未提供同等 frontend 协议` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.dtype` | `triton.language.core.dtype` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.float16` | `triton.language.core.float16` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.bfloat16` | `triton.language.core.bfloat16` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.float32` | `triton.language.core.float32` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.int8` | `triton.language.core.int8` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.int16` | `triton.language.core.int16` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.int32` | `triton.language.core.int32` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.int64` | `triton.language.core.int64` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.uint8` | `triton.language.core.uint8` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.uint16` | `triton.language.core.uint16` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.uint32` | `triton.language.core.uint32` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |
| frontend | `tla.uint64` | `triton.language.core.uint64` | `逻辑 dtype / 描述符` | 本次保留 Triton 标量类型、编译期值与控制流；调用 NPU API 时转换。 |

## 构建、验证和交付

验证记录在实验报告中单独维护，分别标记静态覆盖、IR、完整编译、设备精度及性能结果。设备冷编译不等于源码/wheel 构建；wheel 均在 yun 生成。基线和候选使用同一 NPU-IR 编译器/模板、CANN、设备、输入和计时口径。

官方 `ascendnpu-ir` wheel 当前只列出 `ascendnpuir` 包，不直接安装 `bishengir.tla`。本次实验另行打包已构建的 `bishengir` Python 模块、原生库、编译器和模板；它是实验产物，不冒充现有官方 wheel 已支持该布局。

## 验证记录

### 版本与产物

- Triton 基线：`29f0f857b`；候选：[94d96a2d7](https://github.com/patchliu/triton-ascend/commit/94d96a2d743e2394a6107dda379711fbbefb436e)。分支：[codex/tla-simd-npuir-main-dev](https://github.com/patchliu/triton-ascend/tree/codex/tla-simd-npuir-main-dev)。
- NPU-IR API：PR #5866 的 `d77535bfb` 加 [b4ef8f694 借位修复](https://gitcode.com/liupengcheng2012/AscendNPU-IR/commit/b4ef8f69495875bdac888efc07898d5239e0622c)。修复独立推送至 [codex/tla-simd-api-compat](https://gitcode.com/liupengcheng2012/AscendNPU-IR/tree/codex%2Ftla-simd-api-compat)，原 PR 分支不变。
- Triton 原生方言按 main-dev 锁定 `4dae2d0b0`；共享 API/编译器基于 NPU-IR `ff1c369fd`。两边独立链接 MLIR，fragment 桥接没有混传原生对象。
- 产品代码净减少 **3,274 行**，另将旧 SIMD builder mock 检查迁移为真实 IR 合约测试。旧 C++ SIMD binding 暂保留；迁移路径不再调用它们。
- wheel 在 yun 构建，Ubuntu 24.04 / glibc 2.39 / CPython 3.11。NPU-IR 修复只改 Python，复用同一份已构建 native 库、编译器和模板后重新打包。
- 设备验证在 blue2-vpn 的 `j30074241` 容器、物理卡 2（Ascend950PR_9579），PyTorch 2.7.1、torch_npu 2.7.1.post7.dev20260707、CANN 9.3.0-weekly。构建侧 CANN 为 9.2.1；本报告只证明上述组合。

最终两份包在 yun：

```text
/home/liupengcheng/workspace/npuir/temp/20261204-tla-simd-python-api.aU2O8L/package/final/
  triton_ascend-3.6.0.dev20261204+git94d96a2d-cp311-cp311-linux_x86_64.whl
  bishengir-0.0.0+b4ef8f694-cp311-cp311-linux_x86_64.whl
```

SHA256（已在 blue2-vpn 验证一致）：

```text
triton:   4abf9b4d146b9cdebd66ebf3177eefe81142a275f315e295ba6934a5c9ab425a
bishengir:103c83cdab5f47ee9655e6b930525b09f099e34e95a68a0250e23112369fb8c0
```

实际执行的 `bishengir-compile` 来自隔离安装的修复 wheel，SHA256 为 `c81080ec16a9480d24fc137cdc0c57f7472f26c283d07262ea734161dbcf87c3`；真实 argv、Python 模块来源和包版本均保存在 `provenance.json`，未通过 PATH 推测实际编译器。

### 正确性

| 验证 | 结果与范围 |
|---|---|
| NPU-IR wheel API | 原 API 的 api/dma/cube/scalar/sync/debug/simd/math 八组通过；借位修复包的 simd 组另通过 |
| 最终 Triton wheel 完整前端 | 5,431 passed，1,887 按阶段 skipped，1 个原有 xfail；9 项需设备的测试留到下行设备矩阵 |
| 最终修复包 SIMD 前端/合约 | 360 passed，1,430 按阶段 skipped，9 项留到设备矩阵 |
| 基线 SIMD 设备矩阵 | 1,705 passed，1 个原有 skip |
| 候选 SIMD 设备矩阵 | **1,705 passed**：267 IR、176 compile、1,262 run；1 个原有 skip |
| MLA | 基线和候选均通过 ragged/peaked，长度 `(4, 129, 260, 1031)`，含 output 和 LSE 独立 FP32 reference |
| DSA | 基线和候选均通过 16 heads，SQ/KV=8192、TopK=2048、QK=576/V=512、BF16；normal/uniform/peaked/duplicates/invalid 五组输入 |

SIMD 的原有 skip 为 `add_cmp` 的运行测试：上游已标记 `NPUIR bd228fae regression (add_cmp e2e mismatch)`，本分支保留该标记，因此不宣称所有接口/所有架构都已通过设备验收。没有新增 blacklist 或关闭失败用例。

设备先发现 `vsubcs` 错一位，再修正共享 API 的输入/输出 predicate 极性后重跑全矩阵；不是修改精度阈值或测试期望来通过。`vsts` 的同宽整数兼容由 Triton 桥接显式 bitcast，NPU-IR 自身仍保持严格 dtype 契约。

### 热运行性能

使用同一份确定性 FP32 输入、同一编译器、同一物理卡，两个 wheel 分别安装在隔离目录。正式对照固定相同 CPU 核，预热 250 ms，按 B/C、C/B、B/C 交替做三轮。每轮 graph 捕获 128 次调用、测 31 个 replay 样本；同步调用另测 401 次。表中是三轮中位数的中位数。

| 用例 | 形状 | 基线 graph µs/次 | 候选 graph µs/次 | 基线同步调用 µs | 候选同步调用 µs |
|---|---|---:|---:|---:|---:|
| short_scale | 1×64 | 0.545 | 0.543 | 21.05 | 20.95 |
| scale | 56×64，8 次乘加 | 0.867 | 0.864 | 22.56 | 21.02 |
| rmsnorm | 56×256 | 0.898 | 0.895 | 21.58 | 21.05 |

三个用例所有轮次的新旧 `.npubin` 均逐字节一致。graph 时间差在 0.4% 内；同步调用的轮间范围重叠，因此在这三个用例上未观察到稳定的热运行退化，也不据此宣称提速。RMSNorm 相对独立 FP32 reference 的最大绝对误差为 `4.768e-7`。graph 均摊时间包含 graph 调度；同步调用时间包含 Python 调用和同步，二者不能混用。

前期未固定 CPU、仅做短暂预热时，同步调用在约 17–27 µs 波动，无法据此判断回归；原始样本同样保留。DSA/MLA 本轮验证精度，未测其性能；这些结果也不代表所有 kernel 的商用性能验收。

### 编译期开销与缓存

在 yun 对同一个 `vadd` 强制新建 Context/Module、执行 AST 与 symbol DCE，六次测量：

| 版本 | 首次 ms | 后五次中位数 ms |
|---|---:|---:|
| 原实现 | 12.93 | 10.26 |
| NPU-IR 桥接 | 113.97 | 33.64 |

第一次额外包含 NPU-IR Python/原生库初始化；后续重新构建仍需创建 fragment、序列化、解析和克隆。该测量不包含完整后端编译，也不是每次 kernel 调用耗时。正常调用同一特化命中内存/磁盘编译缓存后，不再构建 IR；新 dtype、constexpr、编译选项等产生新特化或缓存失效时，才再次支付编译成本。

#### 实际端到端冷编译

补测于同一 blue2-vpn 容器，使用最终两份 wheel 和同一编译器。每个 workload 使用全新磁盘缓存，清空相应 JIT 函数的内存 cache；基线/候选按 B1/C1、C2/B2、B3/C3 三轮交替执行。直接使用 Triton 自带 compilation listener，计时从编译器入口开始，到 `.npubin` 与 metadata 写完为止，覆盖 AST、全部 lowering 和出二进制；不包含 device module 加载、发射、执行、输入生成和 reference。每次冷编译的产物随后立即执行并核对精度。

下表为三轮中位数。DSA 同时列出完整算子的所有 kernel 编译总和，以及其中 TLA 主 kernel，避免把普通 Triton KV packing 的时间混在迁移开销中。

| Workload | 基线秒 | 候选秒 | 增加毫秒 | 增幅 |
|---|---:|---:|---:|---:|
| vadd 测试 kernel | 0.242 | 0.353 | 110 | 45.5% |
| RMSNorm | 3.058 | 3.361 | 303 | 9.9% |
| MLA ragged | 3.806 | 4.110 | 304 | 8.0% |
| DSA 完整算子（含 KV packing） | 1.412 | 1.842 | 430 | 30.5% |
| └ DSA 的 TLA 主 kernel | 1.021 | 1.424 | 403 | 39.5% |

冷编译确有可感知代价：本组用例增加约 0.1–0.4 秒；DSA 主 kernel 的相对增幅约 40%。MLA 的前端阶段约从 489 ms 增至 749 ms，DSA 主 kernel 约从 591 ms 增至 1,021 ms；后端也存在轮间波动，不能把总时间的每一毫秒都归因于 API。RMSNorm 三轮前端中位数从 7 ms 到 171 ms，表明新 Context/fragment 初始化开销也需要计入真实测量；不能直接把 yun 的 24 ms 差额套到每个 kernel。

正常重复调用由缓存消除这部分编译工作：实测 `vadd` 磁盘命中，原版约 **1.077 ms**、候选约 **0.993 ms**；保留 JIT 内存 cache 后再次调用，监听到 **0 次编译事件**。这些数值仍是编译器 cache-hit 路径耗时，不包含设备加载或运行。频繁产生新特化或进行大量调优时，冷编译成本会累积；已有特化的热执行不受这项成本影响。

全部三轮的 vadd、RMSNorm、MLA、DSA 新产物均通过精度检查；四个 TLA kernel 的新旧 `.npubin`，以及同一版本三次独立冷编译的产物，均逐字节一致。该轮测量代码为 `94d96a2d7` 和 NPU-IR `b4ef8f694`；下述历史结果不作为后续精简版本的新性能测量。`compile_timing.py`、六份原始 JSON、log 和汇总 `compile-summary.json` 已归档到实验目录。

当前方案适合渐进替换；正式推广仍需接好官方 Python wheel 发布与版本依赖。后续可再评估减少 fragment 序列化次数，这不影响本轮已经验证的热执行行为。

### 复现与证据

- yun 实验根目录：`/home/liupengcheng/workspace/npuir/temp/20261204-tla-simd-python-api.aU2O8L`。设备日志、JUnit、所有原始性能样本、`benchmark.py`、`provenance.py` 与 `compile_timing.py` 已归档为 `device-evidence.tar.gz`；构建日志、前端 JUnit 与打包脚本留在同一目录。
- blue2-vpn 隔离目录：`/home/l00898962/tla-simd-20261204`；`env/baseline`、`env/candidate`、`env/npuir-compat` 不覆盖原环境。
- yun 前端：安装最终两份 wheel 后，`TLA_TEST_STAGE=ir python -m pytest -q third_party/ascend/unittest/tla_ut -k 'not test_scatter_alias and not test_run_load_dist_brc'`。这 9 项在 yun 无设备且未遵守上游阶段过滤，设备验证完整执行它们。
- 设备：相同环境下设 `ASCEND_RT_VISIBLE_DEVICES=2 TLA_TEST_STAGE=run`，执行 `python -m pytest -q third_party/ascend/unittest/tla_ut/simd`；再执行 MLA ragged 和 DSA `test_run[16]`。
