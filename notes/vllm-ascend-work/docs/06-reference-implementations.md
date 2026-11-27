# 参考实现对比：DeepInfer / SGLang / vLLM 怎么做 Decoder SWA Bounded Replay

> 结论：**这个优化不是我们的发现，是官方设计，而且已有两个成熟实现。**
> vLLM（因而 vllm-ascend）是三者中唯一没做的。
> 日期：2026-11-18。纯源码分析，无硬件。

---

## 0. 权威来源

**论文**：DeepSeek-V4.1-Flash, arXiv 2609.19969（全文已抽取到 `ref/dsv41flash-paper.txt`）

§2.2 CED 原文：
> *"CED constructs the decoder's global KV cache from encoder outputs, allowing most prompt tokens
> to bypass full decoder computation while retaining layer-local sliding-window attention.
> This nearly halves prefill computation."*
> *"...inspired by **YOCO** (Sun et al., 2024)."*

§3.2.2 Decoder SWA Bounded Replay 原文：
> *"bounds the decoder forward pass to n_win tokens, nearly halving total prefill computation."*
> *"at every prefill, we replay the last n_win tokens of the prompt, feed their encoder outputs
> through the decoder layers under the same SWA truncation, and use the resulting decoder SWA KV
> **only for decoding, not for prefix caching**."*
> *"we additionally simulate the same replay during post-training for **train-aware adaptation**."*

**三个实现**（均已 clone 到 `ref/`）：
- `ref/deepinfer` —— DeepSeek 官方引擎，`a679bb8`
- `ref/sglang` —— `b1a02a5`
- `ref/vllm-upstream` —— `ced6857`（vllm-ascend 锁定的版本）

---

## 1. 实现状态

| | CED 缓存半边 | **省算半边**（Decoder SWA Bounded Replay） | Encoder SWA Bounded Replay |
|---|---|---|---|
| **DeepInfer** | ✅ | ✅ `YOCO_PREFILL_TRUNCATION_MODE=compact` | 🔸 只有钩子，策略不在开源范围 |
| **SGLang** | ✅ | ✅ `enable_decoder_swa_bounded_replay`，**默认开** | ✅ 独立 flag，默认关 |
| **vLLM** | ✅ | ❌ | ❌ |
| **vllm-ascend** | ✅（继承） | ❌ | ❌ |

---

## 2. 三个关键参数（三方一致）

| 参数 | 值 | 来源 |
|---|---|---|
| 边界层 | **layer 20** | DeepInfer：`n_prefill_layer` = 首个 `compress_ratio == 1` 的层（`hugging_face/config.py:158-162`）；SGLang：`max(kv_source_layer_ids)`（`deepseek_v4.py:4028-4041`） |
| 尾巴长度 | **128–140**，不是 2560 | SGLang `SWA_WINDOW=128`；DeepInfer `KEEP_TOKENS=140` |
| 是否精确 | **否，是刻意的近似** | 两家都公开承认 |

### ⚠ 尾巴长度的硬不变式（这是我们之前不知道的）

DeepInfer 有三处独立断言同一条约束：

```python
# deepinfer/worker/model_runner.py:109-113
assert self.window_size + envs.DEEPINFER_MAX_BACKTRACKING_TOKENS <= envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS
```
```cpp
// csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:352-358
// 截断范围要 >= window size + 回退 B，要保证回退后仍然有 window size 个
TORCH_CHECK_GE(keep_tokens, args.window_size + args.max_backtracking_tokens)
```

**`max_backtracking_tokens` 就是投机解码的回退预算**：
```python
# deepinfer/environ.py:139
DEEPINFER_MAX_BACKTRACKING_TOKENS = max(_int(v), envs.DEEPINFER_USE_NEXTN_DECODE + 1)   # 5+1 = 6
```

语义：验证 n 个草稿 token 后最多拒绝 n 个，序列回滚重解码；每个回滚位置仍需完整的 128 键窗口。
所以 SWA ring 必须装 `128 + 6 = 134`，replay 的后缀必须覆盖全部。

> **`keep_tokens >= window_size + max(配置值, num_speculative_tokens + 1)`**
> 140 = 134 + 6 余量（代码里推导不出 140，是出货默认值）。
> **对我们**：A3 单机配方没开投机解码 → 下界 129；PD 配方用 DSpark 5 → 下界 134。

---

## 3. SGLang 怎么做的（最佳移植参照）

和 vLLM 同构的开源引擎，所以结构可直接对照。

**入口**（`python/sglang/srt/models/deepseek_v4.py:4028-4041`）：
```python
last_source = max(config.kv_source_layer_ids)      # = 20
self.late_layer_start = last_source if self.tail_writes_source_kv else last_source + 1
```

**层循环**（`:4226-4310`）仍跑满 40 层，但在 `i == late_layer_start` 处换行集合：
```python
saved_full = attn_backend.enter_late_layer_tail(forward_batch)   # :4303
state = state.take_rows(tail.rows)                               # :4305-4312
hidden_states = residual_batch.set_written(state, forward_batch)
input_ids = tail.rows(input_ids)
positions = tail.positions
```

**它解决了我们识别出的三个难点：**

1. **layer 20 要劈开**（既要为所有 token 产 global KV，又只需为尾巴算 attention/MoE）
   → 先 `write_tail_source_kv` 为**每一行**写 layer 20 的压缩 KV（`:4251-4267`），**然后**才切尾巴。
   所以 `late_layer_start = 20` 而非 21。
2. **SWA 截断** → `swa_replay_start` 掩码（`attn_metadata_kernels.py:542-556`）
3. **前缀缓存** → `unified_radix_cache.py:4630-4657` 的 `window_reprefill_tail_tokens`
   截断 radix key，使任何前缀命中的最后 128 个 token 重新 prefill

**公开承认近似**（CLI 帮助，`arg_groups/fields/exec_.py:197-208`）：
> *"**Not numerically equivalent to full prefill**; requests for prompt logprobs compute every
> prompt row. Use `--no-enable-decoder-swa-bounded-replay` to retain full prefill, e.g. for RL
> rollouts whose logprobs must match the trainer."*

**自动启用条件**（`deepseek_v4_hook.py:511-537`）：CUDA/HIP、无 CP、无 `enable_return_hidden_states`、
prefill graph backend 为 DISABLED 或 BREAKABLE、DP attention 仅限 attn-TP-1 + `none`/`megamoe` MoE。

**专用测试**：`test_dsv41_late_layer_tail_readers.py`、`test_encoder_swa_replay.py`、
`test_deepseek_v41_cp_bounded_replay.py`、`test_decoder_tail_moe_bound.py`

---

## 4. DeepInfer 怎么做的（官方，细节最全）

### 4.1 三种模式 —— **移植策略的关键**

| | `off` | `mask` | `compact` |
|---|---|---|---|
| 裁剪行 | — | **否** | 是 |
| 可见域 | 全 | **窄（与 compact 相同）** | 窄 |
| 省计算 | 0 | **仅 consumer SWA attention（<2%）** | consumer 行 ×(attn+MoE+HC) |
| 用途 | 基线 | **数值对齐 / 排查** | 生产 |

`mask` 和 `compact` 共用同一个可见性函数（C++ `yoco_swa_visibility`）。

> **这是最好的移植路径**：先做 `mask`（纯 attention mask 改动，零管道工作），
> 验证与 `compact` 位级一致，再做 `compact`。

### 4.2 可见域是一个 4 元 pivot 数组，不是 mask

```cpp
// prepare_tensor_input_v4.cpp:149-168
int32_t abs_lo = std::clamp(std::max({pos - window_size + 1, rect_lo, valid_start}), 0, pos + 1);
```
**三路取最大**，不是两路：`rect_lo = data_len - keep_tokens`，`valid_start` 是 encoder replay 的地板。
产出 `{start_slot, sec1_len, k_lo, new_len}`，在设备上展开成 `[rows, window]` 的 int32 索引（`-1` = 屏蔽）。

对 vllm-ascend 的含义：**映射到 per-query 的键索引表，不是布尔掩码。**

### 4.3 chunked prefill 不需要"是否最后一块"的标志 ⭐

```cpp
int32_t data_len = p_seq->seq_data->get_len();          // 整个序列长度
int32_t clip_prefix = compact ? std::clamp(data_len - keep_tokens - q_start, 0, q_len - 1) : 0;
```
矩形锚定在**整个序列**的尾部，所以任何结束于 `data_len - keep_tokens` 之前的 chunk
自动裁到**一个占位行**（`q_len - 1` 的上界保证 `keep_len >= 1`，供采样器寻址）。

> **这解掉了我早先文档里"chunked prefill 要把 is-last-chunk 打通到 forward"的难题——根本不需要。**
> vLLM 侧的等价物是 `request.num_prompt_tokens`，现成可用。

### 4.4 边界层跑两次 attn-norm

```python
# deepinfer/model_executor/models/decoder_layer.py:134-142
compact_inputs, full_inputs = compact_yoco_boundary(...)
cross_layer_runtime.consumer_full_hidden = self.attn_norm_forward(*full_inputs)[1]   # 全量 → 产 KV
hidden_states, residual = compact_inputs                                             # 压缩 → 往下走
```
**没有 scatter-back**，hidden 一路压缩到 LM head，采样器按压缩行索引
（`csrc/engine/prepare_sample.cpp:168-199`）。

### 4.5 ⚠ decoder SWA KV **不是**从 encoder 输出投影的

```python
# deepinfer/hugging_face/config.py:20,47
_GPT_DEFAULTS = { "yoco_swa_share_hidden": False }      # 硬编码 False，全仓无覆盖
```
consumer 层的 SWA KV 走融合的 `q_a_kv_swa_proj`，**从各自的 hidden state 投影**。

> **这正是这个优化必须近似的根本原因**，也是一个移植陷阱：
> **不要以为可以用 encoder 输出直接投影出 decoder SWA KV 来绕过 replay。**

### 4.6 收益模型（`csrc/engine/flops_estimator.hpp`，可读）

> **节省比例 = `f × (1 − keep_tokens/N)`**，`f` = consumer 半边占 prefill 总 FLOPs 的比例，`f → 1/2`

上界：**N=4096 时 48.3%，N=32768 时 49.8%**。
注意实际比例**随 N 下降**，因为 producer 半边的全局注意力是 N² 增长的，会稀释固定的行节省。

和我早先算的 **1.89×（≈47%）** 吻合。

### 4.7 验证工具：**零容差，全部位级比较**

`examples/yoco/yoco_equiv.py`（1057 行）里**没有** `allclose`、没有 rtol/atol、没有阈值。
`rmse`/`max_abs`/`kl` 只在判定失败**之后**作为诊断打印。

**但要注意它证明的是什么**：
```python
assert ref_impls == {IMPL_MASK} and cand_impls == {IMPL_COMPACTION}   # :989-991
```
**它证明 `mask ≡ compact`，从不衡量截断本身的精度代价。**
后者由论文说的 train-aware adaptation 承担。

---

## 5. vLLM 做了什么、缺什么

**已实现**（`vllm/models/deepseek_v41/attention.py`）：
- `:947-951` 只有 kv-source 层拥有 compressed KV cache
- `:477-487` 只有 kv-source 层有 compressor
- `:295-296` `kv_source_layer_id = max(s <= layer_id)` → 21-39 层全解析到 layer 20

**缺的**：`nvidia/model.py:702-705` 和 `amd/model.py:610-613` 的层循环对全部 40 层、全部 token 无条件执行。
`grep "fast_prefill|logits_indices|num_logits" vllm/models/deepseek_v41/` → **零命中**。

### `kv_sharing_fast_prefill`（vLLM 的通用 YOCO 机制）为什么用不上

⚠ **我早先在 `02` 文档里给的理由是错的**（说 `kv_source_layer_ids=[2,8,14,20]` 交错、构不成尾部连续段）。
按 `max(s <= layer_id)` 规则，**layer 21-39 本来就是尾部连续段**，layer 20 作为 producer 正确落在集合外。

真正挡住的是三个具体原因：
1. `DeepseekV4Attention`（`attention.py:161`）**不是** `vllm...Attention` 实例，
   而资格检测只扫 `Attention`（`attn_utils.py:148`）→ V4.1 的层根本不在候选集
2. 保留子集**硬编码为 `logits_indices`**（`gpu_model_runner.py:2492-2497`），无参数化入口
3. metadata 构造器把 `seq_lens` 和 `slot_mapping` **原样透传**（`utils.py:697,702`）——
   恰好破坏 bounded replay 需要的两件事：SWA 截断、decoder 层写自己的 SWA KV

好消息：第 2、3 项改动很小（`utils.py:631-706` 的数学本来就对任意有序索引集通用）。

### 另一处修正

早先我猜 vLLM 的 `get_replay_boundaries` 可能是论文的 Encoder SWA Bounded Replay ——**是错的**。
那是前缀缓存的 block 驱逐策略（`kv_cache_coordinator.py:314-334`），同名不同物。

---

## 6. 三方交叉验证的一个结论

**SGLang 和 vLLM 都没有 per-decoder-layer 的 `W_KV_l`**，都是 layer 20 一次投影、20-39 层共享。
DeepInfer 虽有 `shared_hidden_kv_proj`，但只有 kv-source 层持有，decoder 半边只有 layer 20 是 kv source。

→ 三条独立证据一致：**论文 eq.1 的下标 `l` 在实现上是共享的**，层相关性在 query/output 侧而非 KV 侧。

---

## 7. 对 vllm-ascend 移植的影响

### 7.1 我早先文档里要改的

| 早先结论 | 修正 |
|---|---|
| prefix caching 是**阻塞**，要做调度器工作 | **不是**。两个成熟解法：SGLang 的 radix key 截断、DeepInfer 的 stored/dropped 层分区 |
| chunked prefill 要把 is-last-chunk 打通到 forward | **不需要**。矩形锚定在 `num_prompt_tokens`，非末块自动裁到占位行 |
| 尾巴用精确的 2541 级联 | 两家都用 **128–140 的近似**，且 checkpoint 做过 train-aware adaptation |
| `kv_sharing_fast_prefill` 因交错拓扑不适用 | 理由错了，真实原因见 §5 |
| 无硬件无法验证 | **可以**。`mask` vs `compact` 的位级等价是纯逻辑判据 |

### 7.2 新增的约束

1. **`keep_tokens >= window + max(配置, num_spec_tokens + 1)`** —— 硬不变式
2. **SGLang：稀疏 prefill 与 bounded replay 在同一 step 上互斥**
   （`_use_sparse_prefill` 排除带 late-layer tail 的 batch，`deepseek_v4_backend.py:3075-3104`）
   → 收益不能和 FlashMLA 稀疏 prefill 简单叠加
3. **SGLang 为这个尾巴专门写了 graph runner**（`row_bucket_graph_runner.py`）
   → Ascend 侧的 ACL Graph 也要配套，不是只改模型 forward
4. **prompt_logprobs 不兼容** —— 两家都强制走全量路径

### 7.3 DeepInfer 里**不能**照搬的（按工作量排序）

1. **SWA KV 不分页** —— 是 per-sequence 定长 ring（`cache_engine.py:215-217`），
   旁边还有第二个分配器 `state_manager`。vllm-ascend 用 hybrid allocator 分页 SWA。
   **`slot_mapping_store_swa`、`-1` 占位约定、`window+backtracking` ring 定容、
   stored/dropped 分区全都要按分页重推。这是最大的一块。**
2. **prefill attention 读的是 gather 后的连续 KV 缓冲**，不是 block table
   （`attn.py:812-852`：`[swa history | current swa | compressed main]`）
3. **stored/dropped 状态分区**在 vLLM 里无等价物（前缀缓存是按 block hash 统一的）
4. 采样器行索引在 C++ 里按压缩输出重建
5. 平衡 CP（zigzag mirror）—— CP=1 时不需要
6. `CrossLayerRuntime` 跨 40 层的可变运行时通道 —— vLLM 侧最接近的钩子是 `ForwardContext`

### 7.4 DeepInfer 的 Ascend 路径：有，但**目标是 950（A5），不是 A3**

- `tilelang_ops/asc/` 有 43 个 `_tl` 算子，和 CUDA 侧只差一个（debug 用的 outlier detection）
- `requirements-ascend.txt`：`torch==2.13.0+cpu`、`torch-npu==2.13.0rc1`；README 说 Ascend 950 + CANN 9.2
- **代码里没有任何 CANN/SOC 版本门禁，也没有 Atlas 800 A3 的兼容矩阵**
- `vendor/` 六个 submodule 全是空的（DeepGEMM/DeepEP/DeepSelect/FlashMLA），实际 kernel 读不到

A3 相关的已知降级：V4 mixed/fp32-scale KV store 直接 `NotImplementedError`；
fused norm+rope+attn+cast 仅 GPU；mega gate / fused shared expert 仅 GPU；
`use_ascend_kv_layout` 被强制 `False`。

---

## 8. 建议的移植顺序（来自 DeepInfer 的结构）

1. **`mask` 模式，CP=1，不分块** —— 只需层划分 + 三路取最大的可见性公式 + decoder 层的窄掩码。零加速，但钉死语义
2. **等价性测试框架** —— 位级、零容差、带解析参考。**必须在第 3 步之前做**
3. **`compact` 模式，CP=1，单块 prefill** —— `clip_prefix`、边界层压缩 gather、双 attn-norm、
   全量 KV 写、采样器行重索引
4. **chunked prefill** —— 若矩形锚定在 `num_prompt_tokens` 应当自动成立，验证占位行路径
5. **前缀缓存 / stored-vs-dropped 层分区** —— 对 vLLM hybrid allocator 的最大改造
6. **MTP/DSpark 耦合与 `W + B` ring 余量**

贯穿始终的不变式：**`keep_tokens >= window_size + max_backtracking_tokens`**
