# DeepSeek-V4.1-Flash @ Atlas 800 A3 单机 — prefill 结构性优化调研

> 2026-11-18。目标：单机 A3（16 逻辑设备，DP4/TP4/EP16，W8A8）的 **prefill 吞吐**。
> **全程无硬件，所有性能结论是机制级推导，不是实测。**

## 文档

| | 内容 |
|---|---|
| [01 基线与 Roofline](01-baseline-and-roofline.md) | 模型真实参数、硬件基线、瓶颈排序、显存账 |
| [02 Prefill 跳层](02-prefill-layer-skip.md) | **最大的一块，1.89×** |
| [03 SP 集合通信与 DSA-CP](03-sp-collectives-and-dsa-cp.md) | all-gather 超额 10×；DSA-CP 是否该开 |
| [04 EP all-to-all](04-ep-all-to-all.md) | int8 combine −33%；4 条候选被证伪 |
| [05 KV pool padding](05-kv-pool-padding.md) | ~15 行改动，并发 ×1.45（但不是吞吐优化） |

---

## 一句话结论

**prefill 由计算主导**（MoE GEMM），EP 通信占 10–30%，带宽不是瓶颈。
**唯一同时攻击这两项的是「prefill 跳过 decoder 半边」，理论 1.89×，且架构上是 bit-exact 的。**

---

## 瓶颈排序（节点级，每 step = 4 DP × 8192 token，150K 上下文）

| 项 | 代价 | 占比 |
|---|---|---|
| **dense 计算（40 层）** | 130 ms @100% MFU | **主导项** |
| EP dispatch+combine | 7.55 GB/rank → 22–86 ms | 10–30% |
| SP all-gather + reduce-scatter | 2.34 + 2.34 GiB/rank → 19–34 ms | 15–25% |
| 权重读取 | 21.5 ms | 16%，非瓶颈 |
| Engram host-UVA | ~4.5 ms | ~4%，非瓶颈 |
| indexer（唯一随 S 增长） | 150K 时 9.9%，交叉点 1.61M | 非瓶颈 |

---

## 四个方向的最终结论

### ① Prefill 跳过 layer 21-39 — **1.89×，强烈推荐**

layer 21-39 **不持有任何位置持久状态**（compressed KV 全读 L20 的；indexer k_cache 只存在于 2/8/14/20；
compressor ring 只在 2/8/14；Engram 在 {1,14}），唯一的是 128 宽 SWA cache。
→ prefill 时只需在一条**级联尾巴**上跑：`D(j) = 128 + (39-j)×127`，`D(21) = 2414`，
总计 24,149 layer-token，**与 P 无关**。

- **bit-exact，不是近似**
- 同时砍掉 19/40 的 **MoE all-to-all** → 计算和通信一起降
- 参数量三重校验：551.6B / 7.55B(20层) / 15.09B(40层) 精确对上官方 552B / 8B / 16B
- 上游 vLLM 也没做；但有可参照的通用范式 `kv_sharing_fast_prefill`（YOCO）

**阻塞**：prefix caching 的 `shared_prefix_boundary` 可落在 prompt 任意位置，跳层后那里是未初始化内存，
**失败形式是静默错误输出**。
→ **但 A3 单机配方本来就没开 prefix caching**（只有 PD 的 prefill 节点开）。先出 `--no-enable-prefix-caching` 版本。

**曾被担心的 DSpark 不阻塞**：draft 的 context KV 也是 128 宽滑窗（`dsa_v1.py:482-485`），
它今天在做 O(P) 的无用功。

### ② EP combine 改 int8 — **−33.3% 通信字节**

`dispatch_ffn_combine` 的 **kernel 源码就在仓内**（`csrc/mc2/.../dispatch_ffn_combine_kernel.hpp`，1189 行）。
dispatch 已是 int8（`quantMode=1` 硬编码），**combine 是 bf16 且占 66.7%**。
华为在非 fused 路径上已出货 int8 combine，精度有先例。估 2–4 人周。

### ③ all-gather 从 `[T,5120]` 改为 `[T,512]` — **−81% all-gather**

36 个非 kv-source 层的唯一全量消费者是 `wkv: 5120→512`。本地投影后 gather latent 即可。
层级总通信 −22%，且 gather 可异步重叠（今天是层顶部硬屏障）。
⚠ 与 ① 重叠——① 落地后这 22% 只作用在剩下 21 层上。

### ④ KV pool 去 padding — **~15 行，并发 ×1.45，但不是吞吐优化**

`STATE_RING_ROWS` 32→16 且 SWA `block_size` 128→64（**缺一不可**），pool 540,928→369,280 B。
并发 38.4→55.8 seq/DP-engine。
**诚实定位**：买的是 decode 并发和**抗抢占余量**（现在是 83% 占用率，满上下文请求会触发
recompute-preemption，那才会真的损失 prefill 吞吐），不是稳态吞吐。

---

## 被证伪的（别浪费时间）

| | 为什么死 |
|---|---|
| "V4.1 漏了 V4 的 SP guard" | A3 上 V4 只是把同样的集合通信**挪进算子内部**，字节数一样。V4 真正省的路径 `full_gather_wo_a_enabled` 被 `is_950()`（A5）门掉 |
| 删掉 V4.1 的 all-gather | **会静默写坏 cache**，是正确性 bug |
| 分层/拓扑感知 dispatch | `mc2_comm_alg` 不是本仓的算法，是转发给闭源 CANN 的字符串；用途是**跨节点 RoCE**；单节点扁平 HCCS 无第二层 |
| 缩小 EP 宽度 / 复制专家 | 仅 −20% 流量却要 4× 专家显存；每 rank 已有 34 GB。显存上直接死 |
| `mix_placement` | k 6→7，给**零成本**的 shared expert 加 16.7% 流量；且与 `enable_shared_expert_dp` 硬 ValueError |
| 进一步量化 dispatch | 已经是 int8 |
| `ascend_compilation_config` 全家 | V4.1 模型链上**没有 `@support_torch_compile`**，`torch.compile` 根本不跑 |
| `recompute_scheduler_enable` | 单机下直接 ValueError 启动失败 |

---

## 建议执行顺序

**第 0 步 —— 上板后先测 3 个数**（它们决定后面一切的优先级）：
1. **实际 MFU** —— roofline 给的是上界，真实值 25–50% 的区间决定所有优化的绝对收益
2. **EP a2a 实测耗时** —— 和 7.55 GB/rank/step 对账。若接近 22 ms 则它不是问题，
   重点转向重叠（④）和粒度（`isCombineV1` 阈值，改一行常量）；若远高于按字节推算值，
   瓶颈是屏障/不均衡/串行 unpermute 尾巴，而非字节数
3. **专家负载 rank max/mean** —— 采样地板是 1.016。若实测 1.05，EPLB 天花板只有 5%，不值得；若 1.4，它是第二杠杆

**顺带两个零成本测量**（不是"开关优化"，是信息获取）：
- `enable_dsa_cp: false` 的 A/B —— 直接测 40 次 all-to-all 在你真实 prompt 长度下买到了什么。
  用真实 config 重算的 break-even：每 die 有效带宽 175 GB/s 时平衡点在 50.6K，
  但 87 GB/s 时平衡点是 **154K**，即 150K 下**净亏**。这个数压在全局最弱的数据点上
- grep 日志确认 `[cpu_bind_mode]` 真的生效了（任何异常都只打一条 warning 就跳过，
  A3 需要容器 cpuset ≥80 CPU）

**第 1 步 —— 做方向 ①。** 它是唯一攻击主导项的，量级比其余三个加起来还大。
先出 `--no-enable-prefix-caching` + 统一尾巴（2541 token）的版本，改动范围见
[02 §7](02-prefill-layer-skip.md)。

**第 2 步 —— 视第 0 步的测量结果，选 ② 或 ③。**

**第 3 步 —— ④ 作为独立的小 PR。** 风险低、改动小，可以先发，和上面并行。

---

## 方法论

- 读到的结论带 `file:line`；推断明确标注；每条断言给置信度
- **没有硬件 ⇒ 不下任何"提升 X%"的结论**
- 提交按 `vllm-ascend/AGENTS.md`：`git commit -s` sign-off、conventional commits、从 fork 发 PR、新行为必须带 UT
- 单位统一 token/s；阶段名用 prefill / decode
