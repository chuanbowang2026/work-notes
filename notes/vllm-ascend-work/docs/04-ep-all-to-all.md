# 方向 3：MoE expert-parallel all-to-all

> **结论：combine 走 bf16 占了 2/3 的字节，改 int8 可降 33%——而且 kernel 源码就在仓内，可改可编。**
> 另有 4 条候选被**证伪**，列在最后，避免浪费时间。
> 日期：2026-11-18。无硬件，纯源码分析。

---

## 0. 算子不是闭源的

`csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp` —— 1189 行 Ascend C，
**就在仓里**。以下全部是读码结论，不是从签名推断。

---

## 1. 字节数（已精确）

### 每 rank 的 token 数 m = T/TP = 2048

`prepare_finalize.py:275-306` 两个分支殊途同归。
**`use_sequence_parallel_moe` / FlashComm1 对 MoE all-to-all 的字节数没有任何影响**——
MC2 的 prepare 一直按 TP 切 token 维；FlashComm1 省的是 **attention 侧**的 all-reduce。

### dispatch 已经是 int8，没有压缩空间

`dispatch_ffn_combine_tiling.cpp:272`：`int64_t quantMode = 1;` **硬编码**。
kernel 入口绑定 `DispatchFFNCombine<int8_t, ...>`（`dispatch_ffn_combine.cpp:29`）→ ElementA = int8_t。
all-to-all 本身是 **pull** 语义（`kernel.hpp:841-863`），行是 `m×topK` 的展开集合，
**同一 token 的两个专家落在同一 peer 上也不去重**。

### combine 是 bf16，且目的端 barrier 之后才规约

`kernel.hpp:994-1013` → `ElementD2 = DTYPE_OUT`，Python 侧 `out = torch.empty_like(hidden_states)`
（`moe_comm_method.py:590`）锁死 bf16。
`kernel.hpp:970-977`：`shmem.CrossRankSync()` 之后才 `KernelMoeTokenUnpermute`，
`probs` 只在最后消费 → **无本地预规约、无去重**。

### 独立佐证

窗口按 `M*topK*K*sizeof(int8)*3` 分配（`tiling.cpp:287-293`），布局 `kernel.hpp:1153-1156` 是 1/3 : 2/3。
**`3 = 1(dispatch int8) + 2(combine bf16)`**，完全吻合。

| | 行数 | B/elem | 字节 |
|---|---|---|---|
| dispatch | 12,288 | 1 | 62.9 MB |
| combine | 12,288 | 2 | **125.8 MB（66.7%）** |
| 每层 | | | 188.7 MB |
| **×40 层** | | | **7.55 GB / rank / step** |

跨 fabric 的比例 15/16 = 93.75%（1/16 自己那份是本地 `CopyGMToGM`）。
消息粒度不是问题：每个 (src,dst) 对每层搬 ~3.9 MB，连续大块。

### padding 免费（杀掉一个猜想）

`kernel.hpp:360-380` 的 `ApplyXActiveMask` 把被 mask 的 token 的 `expertIdx` 改写成哨兵值，
**这些行不路由到任何地方，零线上字节**。DP token 数不均在这个算子里不花钱。

---

## 2. #1 杠杆：int8 combine（降 33.3%）

### 算子目前没有这个参数

`csrc/torch_binding.cpp:3226-3231` 的完整 schema 共 16 个参数，
**没有** `combine_quant_mode` / `comm_quant_mode` / `out_dtype`。
量化选择是**隐式**地由 `weight1[0].dtype()` 决定（`dispatch_ffn_combine_torch_adpt.h:38-40`）。
`combine_quant_mode`（`ascend_config.py:591`）只在 `token_dispatcher.py:279-286` 被读，
用于 `npu_moe_distribute_combine_v2` —— **在 fused 路径上确认是死代码**。

### 要改什么（全部在仓内，可编译：`csrc/build_aclnn.sh:156-158` 的 A3 分支）

1. `BlockEpilogue2`（`utils/block_epilogue_pertoken*.hpp`）：现在把 GMM2 的 int32 累加器用
   `gmPerTokenScale2` 反量化成 bf16 写给 peer。改成：算 per-row absmax，写 int8 + per-row fp32 scale
2. `KernelMoeTokenUnpermute<ElementD2, int32_t, float, true>`（`kernel.hpp:975`）：
   加权求和前先反量化。**它本来就用 `float` 累加**
3. 窗口布局 `kernel.hpp:1153-1156` 从 1/3:2/3 改成 1/2:1/2；tiling 检查 `3 → 2`（`tiling.cpp:288`）
4. 加一个 schema 参数或新 tiling key

### 精度有先例

华为在**非 fused 路径**上已经出货 int8 combine（`combine_quant_mode: 2` →
`npu_moe_distribute_combine_v2`，文档 `additional_config.md:83`）。同一个模型家族，他们认为可用于生产。

### 收益

188.7 → **125.8 MB/rank/layer = −33.3%**；7.55 → 5.03 GB/rank/step。
同时 combine 窗口减半 → 算子能装下的 token 预算翻倍。

### 没有"零代码替代方案"

退回 `enable_fused_mc2: 0` 拿 `combine_quant_mode` **不会在 prefill 选中 MC2**：
`_DISPATCH_FFN_COMBINE_TOKENS_PER_RANK_LIMIT = 512`（`ascend_forward_context.py:37-39`）
把 `mc2_tokens_capacity` 钳到 512×4 = 2048，而 `num_tokens=8192 > 2048` →
`_select_fused_or_capacity_moe_comm_method`（`:430-440`）会走 **ALLTOALL**，搬得更多。
这正是 fused_mc2 存在的理由。

**成本估计：2–4 人周**（Ascend C + catlass，数值验证需要 A3 实机）。

---

## 3. #2：combine 本地预规约（再降 9.3%，与 #1 叠加）

一个 rank 若持有某 token 的 2 个专家，现在会推回 **2 行** bf16。
`probs` 本来就是算子入参 → 推之前本地加权求和，combine 行数 6 → **5.17**。

> 期望去重率：6 个不同专家分布在 16 个 rank 上，
> `P(某 rank 至少中 1 个) = 1 − C(360,6)/C(384,6) = 0.3229` → **期望目的 rank 数 5.17**，不是 6。

- combine 预规约：125.8 → 108.3 MB → 总量 **−9.3%**
- dispatch 去重：62.9 → 54.2 → **−4.6%**（但要重做 `moe_init_routing_quant_v2` 的展开布局，难得多）
- 两者都做：**−13.9%**；叠加 int8 combine：188.7 → 108.4 MB/layer = **总共 −42.6%**

**只做 combine 那一半**是可行的（规约机制和 `probs` 都已就位，unpermute 的 `expandedRowIdx`
间接索引正好给了分组信息）。

---

## 4. #3：专家负载均衡（买时间，不买字节）

总分配数固定为 `T·k`，与放置无关。不均衡通过 per-expert-group 的 pull 循环和
`SyncAll`/`CrossRankSync` 屏障（`kernel.hpp:863-867, 970`）变成时间：**所有 rank 等最热的那个**。

### 统计学地板

节点每 step：16 rank × 2048 × 6 = **196,608** 次分配，分到 384 个专家，无 group-limited routing
（`model.py:234-260` 没传 `num_expert_group`/`topk_group`）。

- **专家级**：n=196608, p=1/384 → μ=512, σ=22.6 → E[max of 384] ≈ μ+3.1σ = 582 → **max/mean ≈ 1.14**
- **rank 级**（24 专家聚合）：μ=12288, σ=107.3 → E[max of 16] ≈ 12478 → **max/mean ≈ 1.016**

**rank 级不均衡的采样地板只有 1.6%。** 超出部分全是**系统性路由偏斜**，而那正是置换能修的。

→ **先测 rank max/mean**。若是 1.05，EPLB 的天花板只有 MoE 时间的 5%，不值得；若是 1.4，它是 #1 之后的第二杠杆。

### 机制确认可用

**热度采集在 `enable_fused_mc2=1` 下照常工作**——它从来不走 dispatcher：
`moe_comm_method.py:318` 预分配 `expert_token_nums`，fused 算子作为出参填充（`:607`），
`routed_experts.py:755-773` 按 `group_list_type == 1` 累加 `moe_load`。

**静态 `expert_map_path`** 机制上可用（置换在算子之前就烘进 `topk_ids`，
`routed_experts.py:652-653`），但 ⚠ **有隐患**：`generate_log2phy_map` 产出严格 rank-major 线性布局，
正是算子假设的；**任何非线性物理布局会在这条路径上静默误路由**
（对比非 fused 路径 `token_dispatcher.py:163` 有 `assert expert_map is not None`）。
且静态 EPLB 已标记将移除（`expert_parallelism_load_balancer.md:325-326`）。

### 一个潜在的静默精度悬崖

`max_output_size = mega_moe_max_tokens`（默认 65536），kernel **静默截断**超出的行
（`kernel.hpp:848-851, 1000-1003`）。期望 12,288 行 → 5.3× 余量，安全；
但极端偏斜下这是**不报错的精度损失**。

---

## 5. #4：解除 shared-expert 多流重叠的门禁（零字节，买时间）

`ascend_config.py:842-847` 在 `enable_fused_mc2 == 1` 时**强制置 False**。
整套重叠机制是完整的（辅助流 `utils.py:653-659`、milestone `dataclass/shared_experts.py:23-69`、
编排 `fused_moe.py:439-540`），但这里够不着——而且即使没有互斥，
`FusedMC2CommImpl.fused_experts` 也不发 stage event（`moe_comm_method.py:609-614`）。

shared expert ≈ 0.145 TFLOP/rank/layer vs routed ≈ 0.87 → **约 17% 的 routed GMM 工作量，
正串行地挨着一个通信受限的算子跑**。fused 算子是单次 kernel 调用，外面套第二条流结构上可行。
但它是 `KERNEL_TYPE_MIX_AIC_1_2`，占着核心——**互斥可能正是因为争用使其得不偿失**。

**证伪成本极低**（删掉 5 行守卫、打开开关、测），性价比最高。

---

## 6. #5：DBO / 微批流水（零字节，但能把通信藏起来）

`platform.py:924-930` 强制 `ubatch_size = 0`，注释写着 *"Parameter is currently ignored on Ascend."*
`_310p/worker/v2/model_state.py:275`：`assert ubatch_idx == 0, "DBO is not supported on Ascend"`。

**把 a2a 藏到计算下面的标准做法（双微批软件流水）在 Ascend 上根本没实现。**
这是唯一攻击**暴露时间**而非字节数的路线，且与上面所有优化正交可叠加。
代价是一个大的 model-runner 工程。

---

## 7. 一行实验：`isCombineV1` 阈值

`kernel.hpp:253-256`：
```cpp
isCombineV1 = true;
if (params.problemShape.m() * params.topK <= 4096) { isCombineV1 = false; }
```
m=2048, k=6 → 12,288 → 走 **V1**（在 `blockEpilogue1.Finalize()` 之后按 expert-group 粒度推送）。
**V2**（`block_epilogue_pertoken_v2.hpp:218`）把 peer 推送**融进 GMM2 的 block epilogue**，粒度更细、
重叠更好，但目前只给小 batch 用。V2 在 m=2048 下是否更优是纯经验问题，**改一行常量即可测**。

---

## 8. 被证伪的候选（别浪费时间）

| 候选 | 为什么死 |
|---|---|
| **分层 / 拓扑感知 dispatch** | `mc2_comm_alg` **不是本仓的算法**，只是转发给闭源 CANN 算子的字符串（`token_dispatcher.py:194,310`）。文档明说用途是**跨节点 RoCE**（`additional_config.md:66`），唯一的仓内用例是 **A2 双节点**。单节点扁平 HCCS 上没有第二层可利用。互斥是**结构性**的：`dispatch_ffn_combine` 压根**没有 `comm_alg` 参数**。 |
| **缩小 EP 宽度 / 复制专家** | EP16→EP4 只把跨 rank 流量从 15/16 降到 3/4，**仅 −20%**，却要 4× 专家显存。你每 rank 已有 **34 GB** 专家权重。**显存上直接死。** |
| **`mix_placement`** | ① k 从 6 变 **7**（`routed_experts.py:665-680`），给当前**零成本**的 shared expert **加上 16.7%** 的 dispatch+combine 流量；② 与 `enable_shared_expert_dp` 硬 `ValueError`（`ascend_config.py:1046-1049`）；③ `model.py:239` 还有个会在 init 就抛的 off-by-one。**是陷阱。** |
| **进一步量化 dispatch** | 已经是 int8（`quantMode = 1` 硬编码）。没了。 |

### shared expert 现状已确认最优

模式是 `SEQUENCE_PARALLEL_SEDP`（`shared_experts.py:208-227`）：分片激活 + 复制权重。
`_prepare_execution_input`（`:363-388`）和输出 epilogue（`:699-716`）都**没有** SEDP 分支，
`down_proj` 是 `reduce_results=False` 且 `tp_size==1`。
→ **纯本地 GEMM-act-GEMM，零 HCCL。** 代价是 4× 冗余 FLOP/权重，这个交易是划算的。

---

## 9. 排序

| # | 想法 | 字节降幅 | 可行性 | 置信度 |
|---|---|---|---|---|
| 1 | **int8 combine** | **−33.3%** | 中高（kernel 在仓内可编；华为在非 fused 路径已出货） | 高 |
| 2 | **combine 本地预规约** | −9.3%（+dispatch 去重 −13.9%） | 中（`probs` 已是入参） | 中 |
| 3 | **EPLB** | 0 字节，只买时间 | 高（fused 路径下热度采集确认可用） | 机制高，**收益未知——先测 rank max/mean** |
| 4 | **解除 shared-expert 重叠门禁** | 0 字节，藏 ~17% routed GMM | 测试成本极低，收益未知 | 低（互斥可能有真实原因） |
| 5 | **DBO / 微批流水** | 0 字节，藏掉大部分 a2a | 低（平台级禁用） | 发现高，成本高 |

---

## 10. ⚠ 做任何事之前

先把 **7.55 GB/rank/step** 和实测耗时对上。
若每 rank 有效带宽接近 350 GB/s → a2a 只有 ~22 ms，对比 ~130 ms 计算，**根本不是共主导项**，
那么 §5（重叠）和 §7（粒度）比 §2（字节）重要得多。
若实测远高于按字节推算的值，那瓶颈是屏障 / 不均衡 / 串行的 unpermute 尾巴，而不是字节数。

**这个测量决定了本方向的全部优先级。**
