# DeepSeek-V4.1-Flash on Atlas 800 A3 — Prefill 基线与 Roofline

> 目标：单机 A3（16 逻辑设备）prefill 吞吐的**结构性**优化。
> 方法：无硬件，纯源码分析 + 解析建模。所有性能结论是机制级推导，**不是实测**。
> 日期：2026-11-18

---

## 0. 工作区

| 路径 | 内容 |
|---|---|
| `Code/vllm-ascend` | vllm-ascend `releases/v0.30.0rc2`，HEAD `7d825229` |
| `Code/vllm-upstream` | 上游 vLLM，pin 在 `.github/vllm-main-verified.commit` = `ced6857a` |
| `Code/vllm-ascend-work/ref/dsv41flash-config.json` | 官方 `config.json`（从 HF 取，3311 B，不含权重） |
| `Code/vllm-ascend-work/docs/` | 本文档 |

基准配置 = `docs/source/tutorials/models/DeepSeek-V4.1-Flash.md` §5.1 的 A3 单机 colocated 脚本：
DP4/TP4/EP16，W8A8，`max-model-len 150000`，`max-num-batched-tokens 8192`，`max-num-seqs 32`，
`block-size 128`，`gpu-memory-utilization 0.9`，`VLLM_USE_V2_MODEL_RUNNER=0`，prefill 走 eager。

---

## 1. 模型真实参数（已坐实）

来自官方 `config.json`。注意 `DeepseekV41Config` 在上游**不提供任何文本模型维度默认值**，只是摊平
`text_config`（`vllm/transformers_utils/configs/deepseek_v41.py`），所以这些值只能来自 checkpoint。

```
D(hidden)=5120   H=64   head_dim=512   qk_rope=64
q_lora_rank=1280   o_lora_rank=1024   o_groups=8
n_routed_experts=384   num_experts_per_tok=6   n_shared_experts=1   moe_intermediate_size=2304
vocab=129280   hc_mult=4   sliding_window=128
index_n_heads=32   index_head_dim=128   index_topk=512
candidate_topk_blocks=2048   candidate_block_size=8   candidate_source_layer_id=20
kv_source_layer_ids=[2,8,14,20]   index_source_layer_ids=[2,8,14,20,24,28,32,36]
engram_layer_ids=[1,14]   engram_head_dim=256   engram_n_heads=8   engram_max_ngram_size=4
compress_ratios = [0,0] + [2]*18 + [1]*20 + [0,0,0]
num_nextn_predict_layers=3   dspark_target_layer_ids=[37,38,39]
```

**参数量自洽校验（三个数字全对上，所以上面的理解是对的）：**

| 量 | 计算值 | 官方说法 |
|---|---|---|
| backbone 总参数 | **551.6 B** | 552B ✓ |
| 每 token 每层 active | 377.3 M | — |
| × 20 层 | **7.55 B** | "8B during Prefill" ✓ |
| × 40 层 | **15.09 B** | "16B during Decode" ✓ |
| Engram 表（不计入 552B） | 196.6 B 参数 → INT8 **221 GB**，放 host | — |

`compress_ratios` 恰好在 layer 20 从 2 切到 1 → **layer 0-19 = encoder，20-39 = decoder**，正是 20/20 分界。
这是"8B prefill / 16B decode"唯一自洽的解释，详见 §5 方向 1。

**派生事实（已验证）：**
- 40 层**全部**是 sparse MoE，无 dense 层（无 `first_k_dense_replace`）。
- `num_hash_layers` 缺省 → 0 → hash routing 关闭。`n_group`/`topk_group` 缺省 → 1 → 无 group-limited routing。
- A3 **没有** `DSV41_PACKED_CACHE` 能力（A5 专属），所以 FP4/MXFP8 打包 cache 路径在你的机器上**不生效**，走 BF16 通用布局。
- prefill 无专用 kernel：`AscendDSAV41Impl.forward` 内**零个** prefill/decode 分支，decode 只是 query 长度全为 1 的 batch。一套 `(T, S, r)` 参数化的代价模型同时覆盖两个阶段。

---

## 2. 硬件基线

⚠ **华为没有公开 910C datasheet**，以下为分析机构重建值，分歧处已标注。互连那一项误差最大，
而它恰好决定 EP all-to-all 的代价——这是 roofline 里最弱的一环。

| 量 | 整机 | 每逻辑设备（÷16） | 置信度 |
|---|---|---|---|
| 封装 | 8× Ascend 910C（双 die） | 1 die = 1 逻辑设备 | 高 |
| HBM 容量 | 1024 GB | **64 GB** | 高 |
| HBM 带宽 | 25.6 TB/s | **~1.6 TB/s** | 中（3.2–3.5 TB/s 分歧） |
| FP16 | 4480 TFLOPS（800I）/ 6000（800T） | 280 / 375 TFLOPS | 中（SKU 分档） |
| INT8 | ~8960 TOPS（800I） | **~560 TOPS** | 中低（按 2×FP16 推得，无独立确认） |
| Scale-up 互连 | UnifiedBus | ~350 GB/s 单向 per **NPU** | **低**（无 HCCL 实测公开数据） |

注：到处流传的 392 GB/s 是 **910B HCCS**，不是 A3，别用。

---

## 3. Roofline（每 step = 4 DP × 8192 token = 32768 token/节点）

**每 token FLOPs（dense，40 层）= 33.5 GFLOP**
（per layer：attn 投影 126.6M + MoE 249.7M + attention kernel 41.9M + mHC，MACs）

关键结构性质：**attention kernel 的代价与序列长度无关**。有效 KV 位置
`S_eff = min(p+1,128) + min(512, (p+1)/r) ≤ 640`，SWA 与 global 两个平面由一个 kernel 联合 softmax。
唯一随 S 增长的是 indexer 全扫：

| S（总长） | indexer GFLOP/token | 占总量 |
|---|---|---|
| 8,192 | 0.79 | 2.3% |
| 150,000 | 3.70 | **9.9%** |
| 1,048,576 | 22.10 | 39.7% |

**交叉点 S = 1.61M token。** 所以在你的单机配置（150K）下 indexer **不是**主要矛盾——
它要到 PD 配置的 1M 上下文才成为大头。（这条修正了早期一个判断。）

### 各项代价对比（150K 上下文，节点级，每 step）

| 项 | 代价 | 备注 |
|---|---|---|
| dense 计算 | 130 ms @100% MFU；MFU 40% → 325 ms | 35.7 GFLOP/token × 32768 |
| EP dispatch+combine | **7.55 GB/rank → 22–86 ms** | 见下方口径说明 |
| SP all-gather + reduce-scatter | 6.7 GB/DP-engine → 19–34 ms | 40 层 × 2 次 × [T,D] bf16 |
| 权重读取 | 34.5 GB/die → 21.5 ms | 被 8192 token 摊薄，**不是瓶颈** |
| Engram host-UVA | 453 MB → ~4.5 ms | 随机 288B gather，**不是瓶颈** |

**吞吐上界**：150K 上下文下 251 K token/s @100% MFU；MFU 50% → 126 K；MFU 30% → 75 K。

#### ⚠ EP 字节数的口径修正（原先写 86 ms 是错的）

`dispatch_ffn_combine` 的 kernel 源码**就在仓内**：`csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine_kernel.hpp`
（1189 行 Ascend C），不是闭源，以下为**读码**结论：

- 每 rank 的 token 数 `m = T/TP = 2048`（`prepare_finalize.py:275-306` 两个分支殊途同归）。
  **`use_sequence_parallel_moe` / FlashComm1 对 MoE all-to-all 的字节数没有任何影响**——
  MC2 的 prepare 一直都按 TP 切 token 维，FlashComm1 省的是 attention 侧的 all-reduce。
- dispatch **已经是 int8**（`quantMode = 1` 硬编码于 `dispatch_ffn_combine_tiling.cpp:272`），没有压缩空间。
- combine 是 **bf16**，且在目的端 barrier 之后才做加权求和（`kernel.hpp:970-977`），**无本地预规约、无去重**。
- 独立佐证：窗口按 `M*topK*K*sizeof(int8)*3` 分配（`tiling.cpp:287-293`），`3 = 1(dispatch int8) + 2(combine bf16)`，与布局 `kernel.hpp:1153-1156` 的 1/3 : 2/3 完全吻合。

| | 行数 | B/elem | 字节 |
|---|---|---|---|
| dispatch | 12,288 | 1 | 62.9 MB |
| combine | 12,288 | 2 | **125.8 MB（占 66.7%）** |
| 每层合计 | | | 188.7 MB |
| **× 40 层** | | | **7.55 GB / rank / step** |

**口径错在哪**：我原先的 30.2 GB 是**一个 DP engine 内 4 个 rank 的总和**，而这 4 个 rank 走的是
4 条独立链路，墙钟时间由**单 rank 的 7.55 GB** 决定。

真实耗时取决于每 die 的可用 UB 带宽，而这正是 §2 里置信度最低的一项：
- 若 350 GB/s/die（把 per-NPU 数字直接给一个 die）→ 21.6 ms
- 若 175 GB/s/die（per-NPU 350 由两个 die 均分，**我认为这个更可能**）→ 43 ms
- 再打 50–60% all-to-all 效率 → **72–86 ms**

**所以 EP a2a 大约占 step 的 10–30%，显著但不主导。** 上板第一件事就是实测这个数来收窄区间。

### 结论：prefill 由 **计算主导**

权重读取只占计算的 16%，Engram ~4%，EP a2a 10–30%。**最大的单项是 MoE GEMM 本身。**
这个结论把方向 1（砍掉一半的层 = 砍掉一半的计算）的优先级顶到最高：
它直接攻击主导项，而 EP 通信的各种优化攻击的是次要项。

---

## 4. 显存账（重要，且是个意外发现）

所有 cache spec 硬编码 `num_kv_heads=1` 且**无 TP 除法**（`cache_config.py:52,75,99,116`；
`core/kv_cache_interface.py:120-129`）→ **MLA latent KV 在 TP 内完全复制**，每 die 各存一份。

> 注：这**不是低效**，对 MLA 是正确设计——压缩 latent 是所有 head 共享的单个 512 宽向量，
> indexer K 也是刻意复制以避免 all-reduce（`indexer.py:33-36`）。TP 上没有东西可切。
> 这里只是用它来算容量。

```
每 die: 64 GB × 0.9 = 57.6 GB  −  权重 34.5 GB  =  free 23.1 GB
```

KV pool 的 page 分配（`cache_config.py:get_layer_tuples`）：4 个物理 slot，每 slot
`page = max(kv+index+folded, *alias page sizes)`，alias = compressor ring state + 10 个 SWA 层。

| slot | 实际需要 | 分配 page | 浪费 |
|---|---|---|---|
| L2 / L8 / L14（r=2） | 73,856 | 131,072 | **43.65%** |
| L20（r=1） | 147,712 | 147,712 | 0% |
| **合计/block-ID** | 369,280 | 540,928 | — |

每序列（150K）：`1172(MLA) + 20(SWA) + 1(state) = 1193` block-ID × 540,928 = **615.4 MiB**，
有效 443.7 MB → **浪费 31.25%**。
⚠ 浪费**全部**在 MLA 那 1172 个 block 上；SWA block 的效率是 96.9%（4 个成员共用同一 block-ID）。

**后果：**

| | MiB/seq（150K） | 150K 上下文下的并发 |
|---|---|---|
| 现状（含 padding） | 615.4 | **38.4 seq/DP-engine** |
| 去掉 padding | 423.7 | **55.8 seq/DP-engine** |

**官方 `--max-num-seqs 32` 是 38.4 这堵墙的 83% 占用率**——配置是贴着容量上限调的。

**根因（结构性）**：两类 footprint **固定**的 cache（SWA 窗口 ≈2 block/seq；compressor ring buffer 1 block/seq）
与 footprint **正比于序列长度**的 compressed KV（150K 时 1172 block/seq）共享同一个 tensor，
因而共享统一的 `block_stride`。前者只占 **1.76%** 的 block-ID，却决定了 100% block 的 page 大小。

→ **已确认可修**，两处改动缺一不可（`STATE_RING_ROWS` 32→16，SWA `block_size` 128→64），
~15 行生产代码。详见 [05-kv-pool-padding.md](05-kv-pool-padding.md)。
**但它买到的是并发和抗抢占余量，不是 prefill 吞吐。**

---

## 5. 四个结构性方向（状态：全部深挖中）

### 方向 1 — prefill 跑满 40 层，但架构可能只需要 ~21 层　【潜在 ~1.9×，最大一块】

**依据**：参数量算术三重吻合（§1），说明"8B prefill"= 每 prompt token 只过约一半的层。
layer 21-39 **不持有任何 compressed KV**（全读 L20 的，`model.py:742-745`；index k_cache 实际只存在于
2/8/14/20，`indexer.py:74-99`）。它们唯一的位置持久状态是 **128 宽的 SWA cache** →
理论上 prefill 时只需跑**最后 127 个 token**。`21/40 ≈ 0.525`。

**两个实现都没做**：vllm-ascend 和上游 vLLM 均全量遍历 40 层
（上游 `nvidia/model.py:702` 的 `islice(start_layer, end_layer)` 是 PP 切分，不是阶段切分）。

**最可能的杀手**：DSpark draft（`dspark_target_layer_ids=[37,38,39]`）若需要每个 prompt 位置的
layer 37-39 hidden state，则跳层不成立。prefix caching 的跨请求复用是第二个候选杀手。**正在验证。**

### 方向 2 — V4.1 漏了 V4 有的 SP guard　【对应 19–34 ms】

`deepseek_v4/model.py:768,774` 在 DSA-CP 下**跳过** per-layer `sp_all_gather`/`sp_reduce_scatter`；
`deepseek_v41/model.py:897-901` **无条件**执行，且配套的 `need_gather_q_kv`（`:808`）落在
`self.dsa_attn` 上，而 V4.1 的 forward（`:760-762` 走 `torch.ops.vllm.dsa_v41_forward`）从不调用它 → 死代码。
当前每层是 all-gather → all-to-all → reduce-scatter 三次集合通信。

**但**：初步判断该 all-gather 是**承重的**——DSA-CP 下只有 Q 侧工作被切分，
KV/compressor 的 cache 写入需要每个 rank 拿到全量 token。所以优化不是"删掉它"。**正在确认真实可省量。**

**附带问题**：DSA-CP 本身在 150K 下是否净收益？它的收益是把 O(T·S) 的 indexer 打分除以 TP，
而 §3 显示 indexer 在 150K 只占 ~10%；代价是 TP 倍复制的 KV/compressor 投影 + 每层一次 all-to-all
+ 复制的 `wq_b`/`attn_sink` 权重。**这可能是个 1M 上下文特性，在 150K 反而亏。正在算。**

### 方向 3 — EP all-to-all 的字节数　【与计算同量级】

combine 走 bf16，是 dispatch(int8) 的 2 倍，占总量 ~2/3。`combine_quant_mode` 存在
（`ascend_config.py:591`）但在 `enable_fused_mc2:1` 路径上是**死代码**——该路径走
`dispatch_ffn_combine` 直接绕过 token dispatcher。候选方向：量化 combine、拓扑感知/分层 dispatch、
利用 §4 的空闲显存做热专家复制。**正在评估。**

### 方向 4 — KV pool page 耦合　【并发 36.5 → 53.4】

见 §4。诚实说明：这主要买到的是**并发度和上下文长度**，对 prefill 吞吐本身是间接收益
（更多并发 prefill 可填满 8192 token 预算、调度更灵活）。**不要当成吞吐优化卖。**
真正的价值可能是把省下的显存转给方向 3 的专家复制。

---

## 6. 已知的"看起来能调但其实没用"（避免浪费时间）

这些是配置层面的，列出来是为了**排除**，不是建议：

- `ascend_compilation_config`（`enable_npugraph_ex` / `enable_static_kernel`）对 V4.1 目标模型**完全失效**——
  V4.1 的模型链上没有 `@support_torch_compile` 装饰器，`torch.compile` 根本不运行。
  上板后用日志验证：grep `"enable_npugraph_ex is enabled"`，大概率没有。
- `enable_flashcomm1: true` **冗余**——`enable_dsa_cp: true` 已经把它打开了。
- `enable_cpu_binding: true` **冗余**——默认就是 True。但要验证它没有被静默跳过
  （任何异常都只打一条 warning 就跳过；A3 需要容器 cpuset ≥80 CPU，否则直接 `RuntimeError` 被吞掉）。
  grep 日志 `[cpu_bind_mode]`。
- `multistream_overlap_shared_expert` 在 `enable_fused_mc2:1` 下被**强制置 False**。
- `recompute_scheduler_enable` 在单机（无 `kv_transfer_config`）下会**直接 ValueError 启动失败**。
- `mc2_comm_alg` / `combine_quant_mode` / `fusion_ops_gmmswigluquant` 在 fused_mc2 路径上全是死代码。

---

## 7. 无硬件无法回答的问题（上板第一批要测的）

1. 实际 MFU —— roofline 给的是上界，真实值可能在 25–50%，这个区间决定一切优化的绝对收益。
2. HCCL 在 A3 上的实测 all-to-all 带宽 —— §3 里误差最大的一项。
3. `dispatch_ffn_combine` 内部行为 —— 闭源算子，只能从签名和传入张量推断。
4. QLI 全扫 kernel 是否内部分块/提前退出 —— 决定 indexer 在长上下文的真实代价。
5. 专家负载不均的实际分布 —— 决定方向 3 中负载均衡的收益上限。

---

## 8. 方法论声明

- 所有"读到的"结论带 `file:line`，所有推断明确标注。
- 性能数字是**解析模型**，不是实测。任何"优化 X 带来 Y% 提升"的说法在上板前都不成立。
- 单位统一用 token/s；阶段名用 prefill / decode。
