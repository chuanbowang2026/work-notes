# 方向 2：SP 集合通信与 DSA-CP

> **我的原假设被证伪**：V4.1 并没有"漏掉" V4 的优化——在 A3 上 V4 和 V4.1 的通信量**逐字节相同**。
> **但挖出了一个更好的**：per-layer all-gather **超额 10 倍**，可降 81%（层级总通信降 22%）。
> 日期：2026-11-18。无硬件，纯源码分析。

---

## 1. 原假设为什么错

代码差异是真的：
- `deepseek_v4/model.py:766-776`：`if self.use_sequence_parallel_moe and not self.enable_dsa_cp:` 才做 SP 集合通信
- `deepseek_v41/model.py:896-901`：无 `enable_dsa_cp` 守卫，无条件做

**但 V4 不是"避免"，是"挪位置"。** `dsa_cp.py:1823` 在 `AscendDSACPImpl._forward` 内部：
```python
hidden_states = hidden_states_local
if need_gather_q_kv:
    hidden_states = tensor_model_parallel_all_gather(hidden_states_local, dim=0)
```
加上 `:1743-1744` 的 `sp_reduce_scatter`——**同一个张量、同一个 TP 组、同样的字节数**，只是从 decoder layer
挪进了算子内部。

### V4 唯一真正省的路径，在 A3 上是关的

`dsa_cp.py:1721` 的 `full_gather_wo_a_enabled` 为真时，V4 会同时跳过 all-to-all 和 reduce-scatter
（每个 rank 用完整的 `wo_a`/`wo_b` 权重，为自己的 token 切片产出完整输出，**那就是 SP 分片本身**）。
这是一个真正更优的调度。

但 `dsa_cp.py:1453-1455`：
```python
# A5 uses full o_proj weight gathering. A3 keeps the activation
# all-to-all path to avoid gathering the full o_proj weights.
self.enable_dsa_cp_full_o_proj = enable_dsa_cp_full_o_proj() and is_950()
```
`is_950()` = A5（`device/device_config.py:61`）。**你是 A3 → 恒 False → V4 也拿不到这个好处。**

→ **在 A3 上 V4 与 V4.1 通信完全等价。** 这条路堵死。

### `need_gather_q_kv` 确实是死代码（但只是卫生问题）

调用链绕开它：`DeepseekV41DecoderLayer.forward:899` → `DeepseekV41Attention.forward`
（`model.py:760-763`）→ `torch.ops.vllm.dsa_v41_forward` → `dsa_v41.py:56-64` → `attn.v41_impl.forward`。
`self.dsa_attn`（接收 `need_gather_q_kv` 的那个对象）**从未被调用**，只当权重容器和
`swa_cache_layer` / `_forward_o_proj` 的宿主用。

→ 值得发一个清理 PR 删掉死参数（`model.py:601,670,689,703,808`），但**不是性能优化**。

---

## 2. all-gather 是承重的（不能删）

`dsa_v41_cp.py:188-196` 把 hidden 拆成两路：
```python
return self._preprocess(attn, hidden_states[start:], hidden_states, ...)
#                             ^^^ query: 本地 1/TP      ^^^ cache: 全量
```

谁吃全量（`dsa_v41.py:350-389`）：

| op | 输入范围 |
|---|---|
| `wq_a`→`q_norm`→`wq_b`、Q RoPE、indexer query/weights | **本地 1/TP** |
| **`wkv`→`kv_norm`→KV RoPE**（`_project_kv`，`:327-331`） | **全量** |
| **SWA cache 写入**（`:296-308`） | **全量** |
| **compressor `wkv`/`wgate`/`pool_projected`**（仅 kv-source 层） | **全量** |
| **indexer `update_keys`**（`indexer.py:104-120`） | **全量** |

原因：SWA/long-KV/index cache 在 TP 内是**复制**的，不是切分的
（`indexer.py:33-35` 原文：*"All index heads are replicated on each TP rank … so every rank produces
identical sparse indices without an all-reduce"*）。每个 rank 必须写每个 token 的 cache 行。

**删掉 all-gather = 静默写坏 cache。** 这是正确性 bug，不是优化。

---

## 3. 真正的发现：all-gather 超额 10×

CP 的 token 切分与 SP 分片**完全一致**（`dsa_cp.py:1139-1144` vs `sequence_parallel.py:36-43`），
所以 `sp_all_gather(x)` 之后 `x[start:]` 恰好就是本 rank gather 前的那一份。

**每个 rank gather 了 60 MiB，其中 3/4 只是为了喂一个 `5120 → 512` 的矩阵乘。**

36 个非 kv-source 层的唯一全量消费者就是 `wkv: 5120 → 512`（`model.py:417-424`，`ReplicatedLinear`）。
`wkv` 是 per-token 的，而每个 rank 已经有自己的 token → **可以本地投影，然后 gather `[T, 512]` 的 latent**：

| | 每层 | ×40 层 |
|---|---|---|
| 现状 gather `[T, 5120]` | 60.0 MiB | 2.34 GiB/rank/step |
| 改为 gather `[T, 512]`（36 层） | 6.0 MiB | — |
| kv-source 层（2/8/14/20）仍需全量 | 60.0 MiB | — |
| **合计** | — | **2400 → 456 MiB（降 81%）** |

层级总通信（N=64）：**8.44 → 6.54 GiB/rank/step，降 22%**。
附带还省掉 3/4 的冗余 `wkv` 计算（~1.2 TFLOP/step，可忽略，但白给）。

**额外好处**：新的 gather 只依赖本地数据 → 可以**异步发射并与 `wq_a`/`wq_b`/indexer 重叠**，
而今天的 gather 是层顶部的硬屏障。

### 改动位置
1. 在 DSA-CP 下恢复 V4 式守卫，去掉 `model.py:898` 的 `sp_all_gather`
2. `dsa_v41_cp.py:189-192` 把本地分片同时作为 query 和 cache 传入
3. 把 gather 挪进 `AscendDSAV41Impl._project_kv`（`dsa_v41.py:327-331`）：本地投影 →
   `tensor_model_parallel_all_gather` 那个 `[T/TP, 512]` 结果 → 再 `_write_swa_cache`
4. 4 个 kv-source 层保留全量 hidden 的 gather（compressor 的 C2 ring
   `compressor.py:55-67` 对 token 是顺序的，是硬骨头）

**要检查的阻塞点**：`multistream_preprocess`（`dsa_v41.py:440-496`）用完整 `cache_hidden` 在两条流上
交错 Q-vector 和 KV-cube；`_project_output`（`dsa_v41_cp.py:209-225`）按 `hidden_states.shape[0]` 做 padding。
PCP 路径（`dsa_v41_cp.py:466-473`）同样 gather 全量 hidden，一并适用。

> ⚠ 注意这条和 [方向 1](02-prefill-layer-skip.md) **有重叠**：跳掉 19 层后，这 22% 的降幅只作用在剩下的 21 层上。
> 两者可叠加但不是简单相乘。方向 1 优先。

---

## 4. DSA-CP 在 150K 下到底值不值？**取决于一个我们不知道的数**

### 它买到什么、付出什么（读码）

**买到**（work ÷ TP）：
- indexer —— 没有 CP 时是**完全复制**的（`indexer.py:33-35`）
- `wq_a`（5120 → 1280）

**买到零**：
- `wq_b`：CP 下是 `ReplicatedLinear`，非 CP 下是 `ColumnParallelLinear`（`model.py:407`）——
  MACs 完全相同，CP 下权重还更多
- 主 sparse-MLA kernel：`T/TP` token × 全部 head vs `T` token × `n_local_heads`，相同
- `wkv` / compressor / cache 写入：两种情况都是全量
- MoE：无关

**付出**：
- **40 层每层一次 all-to-all**（`dsa_v41_cp.py:215`），**包括 layer 0 和 1**——
  它们 `compress_ratio=0`，根本没有 indexer
- 复制的 `wq_b` 权重和全 head 的 `attn_sink`

### 层拓扑让收益比看上去窄得多

`index_source_layer_ids = [2,8,14,20,24,28,32,36]` → indexer 只在 **8/40 层**跑。
而 `uses_candidate_filter`（`model.py:548`）使 **24/28/32/36 只扫 candidate block**（16384 个位置），
不扫全序列。→ **真正 O(T·S) 全扫只有 4 层：2, 8, 14, 20。**

### 用真实 config 重算的 break-even

> agent 手上没有 `config.json`，把 `index_n_heads` 假设成 64（实际 **32**）、`q_lora_rank` 假设 2048
> （实际 **1280**）。下面是用真实值重算的，**收益比它估的低约一半**。

all-to-all 代价：**4.03 GB/rank/step**（N=64，40 层）

| 平均 S | DSA-CP 省下 | break-even 带宽 @560 TOPS |
|---|---|---|
| 20 K | 9.04 TFLOP | 249.5 GB/s |
| 75 K（150K 上下文的 chunked 均值） | 15.96 TFLOP | **141.3 GB/s** |
| 150 K | 25.39 TFLOP | 88.8 GB/s |
| 500 K | 69.43 TFLOP | 32.5 GB/s |

反过来，给定每 die 有效带宽，求盈亏平衡的平均上下文：

| 每 die 有效带宽 | break-even S | 判断 |
|---|---|---|
| 350 GB/s | — | 净赚 |
| **175 GB/s**（我认为最可能：per-NPU 350 由两个 die 均分） | **50.6 K** | 净赚 |
| 100 GB/s | 127.4 K | 勉强 |
| 87 GB/s（175 打 50% all-to-all 效率） | **154.2 K** | **150K 下净亏** |

**结论**：`enable_dsa_cp: true` 在 150K 下**不是自明正确的**。它的价值完全压在
[01 号文档](01-baseline-and-roofline.md) §2 里置信度最低的那个数（每 die UB 有效带宽）上。

**而且 `--max-model-len` 是上限，不是负载。** 真实 prompt 长度分布才是判据：
- 100–150K 的 prompt：DSA-CP 明显赚
- ~20K：盈亏平衡
- <10–15K：**净亏**，为一个几乎不花钱的 indexer 付 40 次 all-to-all

佐证：仓内 A2 四节点配置在 `--max-model-len 1048576` 下**既不用 `enable_dsa_cp` 也不用
`enable_flashcomm1`**（`DeepSeek-V4.1-Flash.md:698-716`），PD 的 Decode 节点也完全不用 DSA-CP（`:531-538`）。

### 最便宜的高信息量实验

`"enable_dsa_cp": false, "enable_flashcomm1": true` 是**完全受支持**的路径：
`get_v41_cp_classes()`（`dsa_v41_cp.py:34-45`）返回普通的 `AscendDSAV41Impl`，
`wq_b` 退回 `ColumnParallelLinear`，层级的 SP 集合通信照常工作。
`ascend_config.py:806` 表明 DSA-CP 在 SP 关闭时会自动关，所以依赖是单向的——可以只关 CP 留 FlashComm1。

> 这**不是**"调个开关当优化"，而是**一次测量**：它直接告诉你 40 次 all-to-all 在你的真实 prompt
> 长度下买到了什么。方向 2 的代码改动（§3）是否值得做，取决于这个测量结果。

### Decode 侧的附带观察

单机 colocated 下 decode 走**同一个** `AscendDSAV41CPImpl`——
`AscendDSAV41CPMetadataBuilder.build`（`dsa_v41_cp.py:112-167`）**没有 decode 旁路**，
不像 V4 有 `full_gather_wo_a_enabled … and not is_decode`（`dsa_cp.py:1721`）。
`max_num_seqs=32` / TP4 → 每 rank 8 个 token，却要付 40 次小 all-to-all，
而且 `FULL_DECODE_ONLY` 图抹不掉线上的通信。**这可能是个独立的 decode TPOT 问题**，超出本次 prefill 范围。

---

## 5. 优先级

| | 动作 | 性质 | 判断 |
|---|---|---|---|
| 1 | 测 `enable_dsa_cp: false` 的 A/B | **测量**，一行 | 零风险，决定下面做不做 |
| 2 | 36 层改 gather `[T,512]` latent | **结构性代码改动** | all-gather 降 81%，层级通信降 22%，且改善重叠 |
| 3 | 删 `need_gather_q_kv` 死参数 | 卫生 | 可发清理 PR，非性能 |
| 4 | 为 A3 重新评估 full-weight o_proj | 大改动 | Ascend 团队已明确为 A3 否决过，要用数据推翻 |

**不要去追"补上 V4 的守卫"**——那是死路（§1），而且单纯删掉 V4.1 的 all-gather 会写坏 cache。

---

## 6. 置信度

| 断言 | 置信度 |
|---|---|
| A3 上 V4/V4.1 通信等价 | **高**（`is_950()` 门禁是决定性的） |
| all-gather 承重、不能删 | **高**（读码，消费者清单完整） |
| all-gather 可降到 `[T,512]`，省 81% | **中高**（机制清楚，但 `multistream_preprocess` 的交错是未验证的阻塞点） |
| `need_gather_q_kv` 在 V4.1 是死代码 | **高**（调用链完整） |
| DSA-CP break-even 的**结构与标度律** | **高** |
| break-even 的**绝对数值** | **中**——压在每 die 有效带宽上，那是全局最弱的数据点 |
