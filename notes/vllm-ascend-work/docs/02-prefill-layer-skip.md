# 方向 1：Prefill 跳过 decoder 半边（layer 21-39）

> **结论：架构上成立，且是 bit-exact（不是近似）。150K 上下文下 prefill 理论加速 1.89×。**
> 状态：NEEDS-X —— 可做，但有一个真实阻塞项（prefix caching）必须先绕开。
> 日期：2026-11-18。无硬件，纯源码分析。

---

## ⚠ 本文档已被 [06-reference-implementations.md](06-reference-implementations.md) 部分取代

后续查证发现：**这个优化是 DeepSeek 的官方设计（论文 §2.2 / §3.2.2，名为
Decoder SWA Bounded Replay），且 DeepInfer（官方）和 SGLang 都已实现，SGLang 默认开启。**
本文档的推导结论正确，但以下五点要以 06 号文档为准：

| 本文的结论 | 修正 |
|---|---|
| §4 prefix caching 是**阻塞项**，需要调度器工作 | **不是阻塞**。两个成熟解法：SGLang 的 radix key 截断（`unified_radix_cache.py:4630-4657`）、DeepInfer 的 stored/dropped 层分区 |
| §5 chunked prefill 要把 is-last-chunk 打通到 `forward` | **不需要**。把矩形锚定在 `num_prompt_tokens` 即可，非末块自动裁到一个占位行 |
| §2 用 bit-exact 的 2541 级联尾巴 | 两个实现都用 **128–140 的近似**；checkpoint 做过 train-aware adaptation，近似是训练侧保证的 |
| §8 `kv_sharing_fast_prefill` 因交错拓扑不适用 | **理由是错的**。layer 21-39 本来就是尾部连续段。真实原因见 06 §5 |
| §9 无硬件不能验证 | **可以**。`mask` vs `compact` 的位级等价是纯逻辑判据 |

**新增的硬约束**（本文没有）：`keep_tokens >= window_size + max(配置, num_spec_tokens + 1)`。
投机解码回退时每个回滚位置仍需完整 128 键窗口。

---

## 1. 为什么成立

**依据**：layer 21-39 **不拥有任何位置持久状态**，除了自己 128 宽的 SWA cache。
它们的 global/sparse 平面读的是 **layer 20 的 `long_kv_cache`**，而那个是对所有位置完整构建的。

穷举检查（全部读码，非推断）：

| 状态 | 归属 | 结论 |
|---|---|---|
| `swa_cache` | **每**层都有（`model.py:627-633`） | 只在 127 位置内被读 → 见 §2 |
| indexer `k_cache` / `_folded` | 仅 `owns_k = role.is_kv_source`（`indexer.py:74-99`） | layer 24/28/32/36 是 index **source** 但不是 kv source → `owns_k=False` → **连 `wk`/`k_norm` 都没有，零持久状态** |
| compressor `state_cache` | 仅 `ratio==2` 且 `is_kv_source`（`compressor.py:23,36-47`） | layer 20 是 ratio 1 → 有 compressor 但**无 state_cache**。ring 只存在于 2/8/14 |
| Engram | 仅 `engram_layer_ids = {1,14}`（`model.py:836-840`） | 是 token-id 的 n-gram 哈希查表，**不依赖 hidden state**，全在 ≤20 |
| DSpark draft | 见 §3 | **不阻塞** |
| `aux_hidden_state_layers` | 取 layer 37/38/39 的残差流（`model.py:1557-1563`） | 只需最后 ~128 个位置 |
| prefix caching | — | **真实阻塞**，见 §4 |
| chunked prefill | — | 可解，见 §5 |

跨层交接全是 per-forward 的（`DeepseekV41SharedAttentionState`，`model.py:489-504`），
且 index source 永远在 consumer **下方**（`_latest_source`，`model.py:506`），所以 consumer
需要的区间总是 source 区间的子集——自洽。

mHC 严格 per-token（sinkhorn 只在 `hc_mult=4` 轴上，`model.py:855-877`），无跨 token 混合。
MoE routing 也是 per-token。`attn_sink` 是 per-head logit，不是缓存的 token。

---

## 2. ⚠ 关键纠正：不是"最后 127 个 token"，是级联尾巴

**我最初的想法是错的，照做会产生静默的错误输出。**

layer *j* 在位置 *r* 的 SWA K/V 是 layer *j* **输入**的投影 = layer *j-1* 在 *r* 的**输出**。
所以要让 layer 39 的 SWA 在 `[P-128, P-1]` 正确，就需要 layer 38 的输出覆盖该区间，
而那又需要 layer 38 的 SWA 覆盖 `[P-255, P-1]`……每往下一层，需要的尾巴多 `window-1 = 127`：

```
D(j) = 128 + (39 - j) * 127          # layer j 必须跑的尾部位置数
D(39)=128   D(38)=255   D(37)=382  ...  D(21)=2414
Σ = 24,149 layer-token（常数，与 P 无关）
```

这个级联是 **bit-exact 的**，不是近似。

窗口是「往回 127，往前 0」，两个仓都确认：
- `vllm-upstream/vllm/v1/attention/backends/mla/sparse_swa.py:264-266,351` ——
  `gather_len = query_len + min(prefix_len, window_size - 1)`，**从不读超过 127**
- `vllm-upstream/vllm/models/deepseek_v41/common/ops/cache_utils.py:915-917`
- `vllm-ascend/vllm_ascend/attention/dsa_v41.py:1118-1119` ——
  `ori_win_left = window_size - 1`，`ori_win_right = 0`

> **VL 变体注意**：图像 span 内窗口变成双向（`attention.py:249-254`），
> 128 → 128+`max_image_tokens`(1024)，级联尾巴涨到 ~22K。150K 下仍然划算，但公式要改。

---

## 3. DSpark 为什么不阻塞

draft 自己的 context KV **也是 128 宽的滑窗**：
- `dspark.py:111-125`：draft 的 role 是 `compress_ratio=0` → 纯 SWA，无 long KV，无 indexer
- `dspark.py:76-95`：cache spec 是 `AscendSlidingWindowMLASpec`，`sliding_window = 128`
- 决定性证据 `dsa_v1.py:482-485`：`start_pos = (prefix_lens - window_size).clamp(min=0)`

所以 `precompute_and_store_context_kv`（`dspark.py:295-309`）为全部 P 个 context token 写 draft KV，
**但只有最后 127 个会被读**。它需要 layer 37/38/39 在最后 ~128 个位置的 aux hidden state，
而级联尾巴给了 ≥255。

→ DSpark 是**协同改造项**（把它的 context 范围也收到窗口内），不是阻塞项。
顺带说明：**DSpark 今天在做 O(P) 的无用功。**

---

## 4. 真实阻塞：prefix caching

开了 `--enable-prefix-caching` 后，滑窗组**会**参与前缀缓存，vLLM 会在"可达边界"处登记一段 SWA 尾巴：
- `vllm/v1/core/single_type_kv_cache_manager.py:1134-1142`
- 边界 = replay 边界 **+ `request.shared_prefix_boundary`**（`:501-503`）

**(a) replay 边界 —— 可修。** `get_replay_boundaries` 返回 `(num_prompt_tokens - 1,)`
（`kv_cache_coordinator.py:314-334`）。只要尾巴覆盖它即可：
`tail ≥ scheduler_block_size + sliding_window + swa_block_size`。
2541 的尾巴对任何 `scheduler_block_size ≲ 2300` 都够。
> ⚠ **`scheduler_block_size` 的实际值是静态分析唯一没钉死的数**，上板要确认。

**(b) `shared_prefix_boundary` —— 真正的阻塞。**
它被设为最长的单组命中（`kv_cache_manager.py:313-318`），是**流量学习出来的，可以落在 prompt 的任何位置**
（比如 150K 里的第 100,000 个 token）。跳层之后 layer 21-39 在那里根本没跑过，
登记的 SWA 尾巴就是**未初始化内存**。而且没有任何校验——`block_pool.py:281-302`
纯按调度器的 token 计数登记，**失败形式是静默的错误输出，不是断言**。

**修法是现成的一等公民机制**：整组可以通过 `prefix_cacheable = False` 退出前缀缓存，
且退出是"从命中查找里**排除**该组"而不是把命中归零
（`kv_cache_coordinator.py:740-752`）。仓内已有先例：
`AscendIndexerKPoolTailSpec.prefix_cacheable = False`（`vllm_ascend/core/kv_cache_interface.py:318-320`）。
代价：命中后 SWA 窗口在**全部 40 层**都是空的，调度器必须强制重算最后 ~2.5K token。
钩子也存在（`SlidingWindowSpec.extra_retained_tokens` / `coordinator.num_reprefillable_tokens`）但没接。
150K prompt + 100K 命中的情况下约 +5%。

> **落地策略：先用 `--no-enable-prefix-caching` 出第一版**，prefix caching 作为独立的调度器工作后续做。
> 注意基准配置 §5.1 的单机脚本**本来就没开** prefix caching（只有 PD 的 prefill 节点开了）。

---

## 5. Chunked prefill：可解，有一个坑

runner 知道，但 `forward()` 不知道。

- 可算：`num_computed_tokens_cpu[i] + num_scheduled_tokens[i]` vs `num_prompt_tokens_cpu_tensor[i]`
  （`npu_input_batch.py:116-129`）；Ascend 已经在 `model_runner_v1.py:1604` 在设备上算了 chunk 结束位置
- **坑**：`is_prefilling`（`model_runner_v1.py:3600-3609`）比较的是 chunk **起点**和 prompt 长度，
  在全部 19 个 chunk 上都为 True。**不能拿它当判据。**
- `ForwardContext` 不带 prompt 长度。Ascend 上最省事：在
  `set_ascend_forward_context`（`ascend_forward_context.py:101-200`）里挂个属性
- 最后一个 chunk 可能很小（`scheduler.py:504-522` 的强制边界），所以**尾巴会跨 chunk**——
  需要 per-token mask，不能用 per-chunk 布尔
- 抢占重算（`scheduler.py:905,1038-1040`）和 MTP 尾部重算都会移动边界

---

## 6. 收益

| P | layer 21-39 的开销占比 | 整体 prefill 加速 |
|---|---|---|
| 2,048 | 62% | 1.22× |
| 8,192 | 15.5% | 1.67× |
| 32,768 | 3.9% | 1.84× |
| **150,000** | 0.85% | **1.89×** |

盈亏平衡点 **P ≈ 1,271**。
用「19 层统一一个 2,541 token 的尾巴」这种更简单的实现（**推荐**，一个子 batch、一套 metadata，仍然精确）：
**150K 下 1.876×**。

**额外收益（agent 没提，但直接成立）**：跳掉 19/40 的层 = 同时跳掉 19/40 的 **MoE all-to-all**。
所以这不只是计算加速，EP 通信量也同比下降 ~47%。结合
[01-baseline-and-roofline.md](01-baseline-and-roofline.md) 的结论（计算是主导项、EP a2a 占 10-30%），
**这是唯一一个同时攻击两个最大项的优化。**

---

## 7. 改动范围

1. **打通尾巴判据**：在 `ascend_forward_context.py` 加 `prefill_tail_mask`（或 per-request
   `num_prompt_tokens`），在 `model_runner_v1.py:1604` 附近算
2. **层循环**（`model.py:1554-1591`）：`layer_idx >= 21` 时把 `hidden_states`/`pre_mix`/`positions`
   gather 到尾部索引，跑完 scatter 回去（或者压缩着穿过 19 层，到 layer 39 再 scatter 一次）。
   **用统一尾巴**，更简单且仍精确
3. **共享 buffer** 要 gather 到压缩布局：`topk_indices_buffer`、`candidate_indices_buffer`、
   `candidate_lengths_buffer`、`topk_lengths_buffer`（`model.py:941-1010`）都是按 batch-token 索引的
4. **Attention metadata**：10 个 SWA 组（`cache_config.py:209-218`）需要压缩版的
   `query_start_loc`/`seq_lens`/`slot_mapping`。
   注意 SWA page **别名**到 long-KV 的 block pool（`cache_config.py:159-178,248-274`），
   block 无论如何都存在 → **只是跳过写入，不需要改分配器**
5. **DSpark**：把 `precompute_and_store_context_kv`（`dspark.py:295-309`）和
   `dspark_proposer.py:258-259` 收到窗口范围内
6. **Guard**：`prompt_logprobs` 开启时禁用（需要每个 prompt 位置的最终 hidden state）；
   prefix caching 开启时禁用（直到 §4 做完）；VL 路径禁用（双向图像窗口）

### 会坏的东西
- prompt logprobs（按请求退出）
- prefix caching（§4）
- `aux_hidden_states` / `_mtp_hidden_buffer`（`model.py:1593-1599`）在被跳过的位置是垃圾值，
  必须 mask 或收窄 drafter 范围，否则 NaN 会写进死的 cache slot
- PP 切在 21-39 内部没问题；切在 layer 20 和它的 consumer 之间本来就不支持（`attention.py:420-424`）

---

## 8. 上游有没有类似机制

`deepseek_v41` 两棵树里**零** TODO、零 flag、零死代码——8B/16B 只出现在散文里
（`docs/source/tutorials/models/DeepSeek-V4.1-Flash.md:7-10`）。

但**通用机制是存在的**：`cache_config.kv_sharing_fast_prefill`
（`vllm/config/cache.py:221-224`，原文就是 *"some layers can skip tokens corresponding to prefill"*，YOCO），
配套有 `get_kv_sharing_fast_prefill_eligible_layers`、
`make_kv_sharing_fast_prefill_common_attn_metadata`、模型侧模板
（`gemma3n.py:897-920` / `gemma4.py:1095-1131`），Ascend 也有镜像
（`model_runner_v1.py:2339,3710-3712`）。

**不是 drop-in**：它选的是 KV-sharing 层的**尾部连续段**，而 V4.1 的
`kv_source_layer_ids=[2,8,14,20]` 是交错拓扑，构不成这种段；而且它只保留 logits 位置，不保留窗口尾巴。
但这给了改动一个**可参照的上游范式**，对日后 upstream 有利。

---

## 9. 置信度

| 断言 | 置信度 | 依据 |
|---|---|---|
| layer 21-39 无持久状态（除 SWA） | **高** | 穷举读码，带 file:line |
| 级联尾巴公式 bit-exact | **高** | 两个仓三处窗口定义一致 |
| DSpark 不阻塞 | **高** | `dsa_v1.py:482-485` 决定性 |
| prefix caching 阻塞 | **高** | 机制链完整，且失败是静默的 |
| 1.89× 加速 | **中高** | 算术可复现，但基于「计算正比于层数」；实际 MFU 在 21 层压缩布局下可能变化 |
| EP a2a 同比下降 47% | **中高** | 直接推论，未单独验证 |

**没有硬件，以上全部是机制级推导。上板前不能声称任何实测收益。**
