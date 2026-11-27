# 方向 4：KV pool 的 page 耦合

> **结论：问题是真的，修法很小（~15 行生产代码 + 8 个 UT 文件），能把 pool 完全去 padding，
> 并发容量 ×1.45。但它不是 prefill 吞吐优化——别那样卖。**
> 日期：2026-11-18。无硬件，纯源码分析。

---

## 1. 现状（已被仓内 UT 钉死）

`tests/ut/models/test_deepseek_v41_cache.py:273-287` 硬编码了这些常数：
```python
assert [g.kv_cache_spec.page_size_bytes for g in groups] == [540928, 393216] + [540928] * 10
assert get_deepseek_v41_pool_bytes_per_block(groups) == 540928
assert page_sizes == [131072] * 3 + [147712]
```

A3 走非 A5 路径已确认：`_A3_CAPABILITIES`（`hardware_profile.py:278-282`）既无 `DSV41_PACKED_CACHE`
也无 `DSV4_COMPRESSED_CACHE` → `uses_a5_packed_cache()` 为 False，且**不创建 folded index spec**。

| spec | 公式 | 字节 |
|---|---|---|
| MLA ratio-2 | `(128/2) × 512 × 2B` | 65,536 |
| MLA ratio-1 | `128 × 512 × 2B` | 131,072 |
| Index ratio-2 | `(128/2) × (128×1B + 1×2B)` | 8,320 |
| Index ratio-1 | `128 × 130` | 16,640 |
| **SWA** | `128 × 512 × 2B` | **131,072** |
| **State ring** | `32 × (2×512) × 4B` | **131,072** |

→ slot L2/L8/L14 = `max(73856, 131072, 131072)` = **131,072**（slack 57,216 = **43.65%**）
→ slot L20 = `max(147712, 131072)` = 147,712（无 slack）
→ pool = **540,928 B / block-ID**

`group_cache_specs`（`cache_config.py:194`）把 slack 记在 index spec 的 padding 上
（index_L2 报 65,536 而非 8,320），所以它不是"洞"，是被会计掉的 padding。

**关键语义**：`layer_stride=0, block_stride=page_size`（`cache_config.py:258-268`），
4 个 tensor 共享同一个全局 `num_blocks` →
**一个 block-ID 无论被哪个 group 占用，都要花掉 `sum(page_sizes)` = 540,928 B。**

---

## 2. ⚠ 对我初算的三处修正

| | 我算的 | 实际 | 说明 |
|---|---|---|---|
| 每序列 MLA block 数（150K） | 1171 | **1172** | `cdiv(150000,128) = 1171.875` |
| 总浪费率 | 31.7% | **31.25%** | 我错误地把 43.65% 的浪费率也摊到了 SWA/state block 上 |
| 每 DP engine 并发 | 36.5 → 53.4 | **38.4 → 55.8** | 比例 1.453× 不变 |

**最重要的一处**：**SWA block 的效率是 96.9%，不是 56%。**
一个 SWA group 的 4 个成员落在 4 个不同 slot 的**同一个 block-ID** 上 → 524,288/540,928。
UT:294-299 确认：`swa_padding.count(0) == 30 and swa_padding.count(16640) == 10` ——
40 个 SWA 层里有 30 个**零 padding**。

**所有浪费都在 MLA group 的那 1172 个 block 上**（369,280 有效 / 540,928 = 68.3%）。

每序列账（150K，decode 稳态）：
```
MLA  group × 1  : 1172 block/seq
SWA  group × 10 : cdiv(128,128)+1 = 2 block/seq each  → 20
state group × 1 : 1 block/seq
合计 1193 block × 540,928 = 615.4 MiB/seq
有效 443,675,136 B → 浪费 31.25%
```

**结构性陈述反而更锐利了：那 21 个固定 footprint 的 block-ID（占 1.76%）
决定了全部 1193 个 block 的 page 大小。**

### 另一处需要收回的框架

我之前说"MLA KV 在 TP 内完全复制"时隐含了"这是低效"的意味。**这个框架是错的，要收回。**
对 MLA 来说这是正确设计：压缩 latent 是所有 head 共享的单个 512 宽向量，
indexer K 也是**刻意**复制的（`indexer.py:33-36` 原文：*"so every rank produces identical sparse
indices without an all-reduce"*）。TP 上**没有东西可切**。
（DCP 会切，但配方没开 `--decode-context-parallel-size`；`enable_dsa_cp` 是 prefill 的计算并行，不是 KV 切分。）

---

## 3. `STATE_RING_ROWS = 32` 可以降 —— 它是字面量，不是算子 ABI

- Triton kernel 把 `CACHE_SIZE` 当 **`tl.constexpr` 参数**，不是写死 32。
  通用入口 `compressor()` 从张量推导：`cache_size = state_cache.shape[1]`（`compressor_triton.py:474`）
- ring 实际需要装多少：`_pooled_blocked`（`:86-198`）只在 `seg_off < 0` 时读 ring 行，
  对残余组而言是 `start_pos % RATIO ≤ RATIO-1 = **1 行**`
- 上游自己的 docstring 给了定容规则（`vllm/v1/kv_cache_interface.py:865-873`）：
  `CACHE_SIZE ≥ (RATIO-1) + 1 + num_spec_tokens`。ratio 2 → `2 + num_spec_tokens`。
  **A3 单机配方没开投机解码**；带 dspark/MTP-3 则需 ≥5

**阻塞点只是四个字面量**：`compressor_from_projected`（V4.1 实际调用的那个，`compressor.py:55-67`）
在 `:662, :682, :695, :715` 硬编码了 32，而它调用的是**和 `compressor()` 同一套** kernel。
下游无人依赖 32：ring metadata builder（`ops/triton/c2_ring_metadata.py` 整个文件）
只带 `start_pos/used/bases/block_id`。

**旁证**：DSV4 兄弟版的 state block size 是随逻辑 block size 缩放的 ——
`_DSV4_BLOCK_SIZES` index 3 = `{128:32, 64:16, 32:8}`（`layer.py:35-39`）。
且 `HardwareCapability.DSA_C128_STATE_SMALL_BLOCK_SIZES`（`hardware_profile.py:79-81`）
明确 A3 的 state kernel block size 是 `[8,16,32]`。

→ **取 16**（= DSV4 在 block_size=64 时的值，留 14 个 token 的 lookahead 余量，
且 ratio-2 的 slot 地板本来就是 73,856，再小也没用）。

---

## 4. SWA 解耦：只有一条路可行

| 方案 | 结论 |
|---|---|
| (b) SWA+state 独立 `KVCacheTensor` | **更差。** `KVCacheConfig` 只有一个全局 `num_blocks`，hybrid allocator 从单一 `BlockPool` 发 ID。独立 tensor 仍要覆盖全 ID 范围 → 在 MLA pool **之上**再付 `num_blocks × 131072 × 4`。现有的别名化恰恰是这个设计聪明的地方 |
| (c) 换 layer-to-slot 分配 | **无用。** 两个 alias 都是 131,072，在**每个** slot 都超过 ratio-2 的需求。而且拆细反而更糟——一个 block-ID 无论被几个 slot 用都要花 540,928 |
| **(a) 缩小 SWA 的 `block_size`** | **可行，这就是修法** |

要求：SWA page ≤ 73,856 → `block_size × 512 × 2 ≤ 73856` → `block_size ≤ 72` → **取 64**（最大合法值）

可行性逐项核对（全部读码）：

| 约束 | 结论 |
|---|---|
| kernel block size | `csrc/attention/sparse_flash_mla/README.md:288`：*"Atlas A2/A3：block_size 取值为 16 的倍数，最大支持 1024"*。64 合法 |
| 跨步 `ori_kv` | **40 个 SWA cache 里已有 10 个在生产中是跨步的**（131,072 装在 147,712 的 slot 里）。kernel 已经在消费这种布局 |
| 组间混合 block size | **已经是现状**：UT:179 断言 `[g.block_size for g in uniform] == [64, 32] + [64]*10` |
| `scheduler_block_size` | `lcm(128, 16, 64) = 128`，不变 |
| prefix caching | `hash_block_size = gcd(...)` 从 128 降到 64。合法，正是 Gemma-3 式混合场景；`128 % 2 == 0` 通过 `kv_cache_utils.py:805-808` 的检查 |
| `refresh_block_size` | 只碰**逻辑** `cache_config.block_size`，从不读写 SWA spec 的 block size。其 `deepseek_v4` 分支按 `model_type` 匹配，V4.1 是 `"deepseek_v41"` → 落到通用路径。**无冲突** |
| slot mapping | 对 `storage_block_size` 完全泛型（`dsa_v41.py:943, 1021-1027`） |
| Engram | `AscendEngramSlotCache` 泛型读 `swa_cache_layer.block_size`，且文档明说它**不是**逻辑 block size。slot 数 5.87M → 4.30M，**变小** |

**两处改动缺一不可**：只缩 ring，SWA 仍顶住 131,072；只缩 SWA，ring 仍顶住 131,072。

---

## 5. 收益 —— 诚实版本

新布局：SWA block 64 → 65,536；ring 16 → 65,536。
slot 变成 `max(73856, 65536) = 73856` ×3 + `147712` ×1 →
**pool = 369,280 B/block，恰好等于有效 MLA 字节，完全去 padding。**

```
新: 1172(MLA) + 10×3(SWA, cdiv(128,64)+1) + 1(state) = 1203 block × 369,280 = 423.7 MiB/seq
旧: 1193 block × 540,928 = 615.4 MiB/seq
→ 1.453×
```
（block 32 反而更差：1223 × 369,280 = 451.6 MB。**64 是最优值。**）

每 DP engine 150K 序列：**38.4 → 55.8**

### 这对 prefill 吞吐有帮助吗？**基本没有，不要那样卖。**

- prefill 吞吐在 `max-num-batched-tokens 8192` 下是 compute-bound 的。
  **一个 150K 请求自己就能供满 ~18 个完整 chunk**，1–2 个常驻请求就把 batch 填满了。
  常驻容量 38→56 不改变一个 8192-token chunk 跑多快
- 省出的 KV 显存也**不能**用来显著提高 `max-num-batched-tokens`——
  那个预算受限于激活/workspace 显存，不是 KV

### 真正买到的

1. **decode 并发** —— 每 step 能捎带更多序列，提高**总** token/s
2. **抗抢占余量** —— `--max-num-seqs 32` 对 38.4 的墙是 **83% 占用率**。
   任何满上下文的请求都会把你推进 recompute-preemption，**而那会实打实地损失 prefill 吞吐**。
   **消除这个悬崖才是诚实的 prefill 侧收益——是尾延迟/稳定性的赢，不是稳态吞吐的赢。**

### ⚠ 一个要披露的反效果

`max_in_flight_tokens = 2 × 8192 = 16384`（异步调度，`config/vllm.py:602-610`）。
chunked prefill 中的请求瞬时持有 `cdiv(127 + 16384, bs) + 1` 个 SWA block/组：
- bs=128：131×10 = 1310 block ≈ 709 MB
- bs=64：260×10 = 2600 block ≈ 960 MB

**每个并发 prefill 的请求多占 ~250 MB。** 1–2 个在飞时约占 pool 的 1%，
但这是本修改唯一让情况变坏的地方，必须披露。

---

## 6. 最小补丁

4 个文件，~15 行生产代码。

1. **`models/deepseek_v41/cache_config.py:27`** —— `STATE_RING_ROWS = 32` → `16`，
   加注释推导 `(RATIO-1) + 1 + max_lookahead`
2. **`models/deepseek_v41/model.py:568-570`** —— 替换
   `block_size = DSV4_BLOCK_SIZES[cache_config.block_size][0][1]`。
   最简：模块常量 `SWA_STORAGE_BLOCK_SIZE = 64`（AGENTS.md「No Magic Numbers」要求具名）。
   **更好：推导**成「保持 `swa_page ≤ mla_page + index_page` 的最大 16 倍数」，
   这样它跟着 `head_dim`/`block_size` 走而不是再写死一张表
3. **`ops/triton/compressor/compressor_triton.py:662, 682, 695, 715`** ——
   把四个硬编码 32 改为从 `state_cache.shape[1]` 推导，照 `compressor()` 在 `:474` 已有的做法。
   **这是唯一贴近 kernel 的改动，且不碰任何 `.cpp`/ACLNN 算子**
4. **`tests/deepseek_v41_utils.py:217`** —— 参考实现里的 `block_size != STATE_RING_ROWS` 守卫

`get_layer_tuples` / `group_cache_specs` / `get_deepseek_v41_kv_cache_config`
**不用改**——它们已经完全由推导驱动，新 tuple 会自动变成 `[73856]*3 + [147712]`，pool = 369,280。

### 必须更新的测试（AGENTS.md 要求新行为带 UT）

| 测试 | 变化 |
|---|---|
| `test_production_layout_matches_design`（`:273-301`） | `[369280, 196608] + [369280]*10`；pool `369280`；`page_sizes == [73856]*3 + [147712]`；**40 个 SWA cache 全部变成非连续**（`:301` 的 `== 30` 翻成 `0`） |
| `test_twelve_groups_share_four_layer_slots`（`:175-222`） | `[64, 16] + [32]*10`。⚠ **fixture 用的是 `cache_config.block_size=64`，所以 SWA 常量必须是推导的，不能写死 64** |
| `test_compressor_registers_state_cache_…`（`:139-154`） | `block_size == 16` |
| `test_model_registration_and_binding`（`:426`） | `get_storage_block_size == 16` |
| `test_dspark_is_one_additional_group…`（`:443,466-470`） | pool `369280`；`(17,64,1,512)`，stride `(36928,512,512,1)` |
| `tests/ut/models/test_deepseek_v41_dspark.py:50` | `65536` |
| `tests/ut/core/test_circular_buffer.py:76-77` | 确认该 fixture 是否源自 V4.1 |
| `tests/ut/attention/test_dsa_v41{,_cp}.py` | ring size 参数化 |

**新增 UT**：
(i) ratio-2 ring 在 chunk 边界的正确性（残余 1 行的 carry），把
`compressor_ratio2_reference`（`tests/deepseek_v41_utils.py:203-247`）改成 ring-size 参数化；
(ii) 回归断言 ratio-2 slot 的 page 恰等于 `kv_bytes + index_bytes`，**防止未来某个 alias 又把它顶回去**；
(iii) 投机回滚场景覆盖 `CACHE_SIZE ≥ 2 + num_spec_tokens`。

---

## 7. 置信度

| 断言 | 置信度 |
|---|---|
| 540,928 B/block，3/4 的 slot slack 43.65% | **确定**（UT 已断言这些常数） |
| 1193 block/seq，浪费 31.25% | **高** |
| SWA block 效率 96.9%，浪费全在 MLA | **高**（UT:294-299） |
| `STATE_RING_ROWS` 是 slack，32 是 Python/Triton 字面量 | **高**；"无未读到的消费者依赖 32" 为中高 |
| SWA `block_size=64` 在 A3 上 kernel 合法 | **高**（仓内 kernel 文档，非实测） |
| 方案 (b) 更差 / 方案 (c) 无用 | 高 / 确定 |
| 38.4 → 55.8 序列 | **中**（依赖我给的 23.1 GiB 空闲值，agent 无法从源码验证）；**比例 1.453× 为高** |
| 无 prefill 吞吐收益 | **中高** |
| bs=64 下每个在飞 prefill 多占 250 MB | **高** |
