# Qwen3.6-35B-A3B 结构

> 整理于 2026-11-12。数据来源：HF 仓库 `Qwen/Qwen3.6-35B-A3B` 的 `config.json`，
> 以及我们自己转出的 `Qwen3.6-35B-A3B-Q4_K_M.gguf`（753 个张量）逐个读出的形状与量化类型。
> 不是从模型卡抄的，是从权重里读的。

## 1. 身份

| | |
|---|---|
| HF 架构名 | `Qwen3_5MoeForConditionalGeneration`（`model_type: qwen3_5_moe`） |
| 文本子模型 | `qwen3_5_moe_text` |
| llama.cpp 架构 | `qwen35moe`（`LLM_ARCH_QWEN35MOE`，实现在 `src/models/qwen35moe.cpp`） |
| 转换器 | `conversion/qwen3vl.py`（和 Qwen3-VL 共用一个注册） |
| 多模态 | 是（`image_token_id: 248056`），纯文本推理可以不管 |

### 为什么叫 3.6，config 里却是 3_5

`architectures` 和 `model_type` 标的是 **transformers 里的实现类**，不是产品版本号。
Qwen3.6 的网络结构沿用 Qwen3.5 的建模代码没有改动，所以指向 `transformers.models.qwen3_5_moe`；
config 里**没有 `auto_map`**，说明它不走远程代码、必须对应库内真实存在的类。实测
transformers 5.22.2 里 qwen3 系列只有
`qwen3 / qwen3_5 / qwen3_5_moe / qwen3_asr / qwen3_moe / qwen3_next / qwen3_omni_moe / qwen3_vl / qwen3_vl_moe`
——**根本没有 `qwen3_6`**。

同一个 config 里还有第二个例证：`tokenizer_class: Qwen2Tokenizer`，一个 3.6 的模型用着名为
Qwen2 的分词器类。这是 HF 生态的惯例（Qwen2.5 全系用 `Qwen2ForCausalLM`）：**版本号升，
只要结构没变，类名就不动。**

对我们的实际意义：结构与 Qwen3.5-MoE 同源，**为它写的算子对整个 Qwen3.5 / 3.6 MoE 系列
通用**，不是给单个模型做的一次性工作。

一句话：**MoE + 混合注意力 + 自带 MTP 头**，三样都不是常规 Transformer。

## 2. 骨架

```
40 层 + 1 层 MTP 头（blk.40）
hidden_size      2048
vocab_size       248320
max_position     262144
rms_norm_eps     1e-6
hidden_act       silu
tie_word_embeddings  false（output.weight 独立，508M 参数）
```

**层的排布**：每 4 层一个全注意力（`full_attention_interval: 4`）

```
linear, linear, linear, full,  linear, linear, linear, full,  …
→ linear_attention 30 层   full_attention 10 层
```

这个 3:1 的比例是理解这个模型的关键——**四分之三的层不是注意力**。

## 3. 线性注意力层（30 层）

门控 delta net（gated delta rule），不是 softmax 注意力，没有 KV cache，而是一个
**循环状态**。

| 张量 | 形状 | 量化 |
|---|---|---|
| `attn_norm.weight` | 2048 | F32 |
| `attn_qkv.weight` | 2048 × 8192 | **Q6_K** |
| `attn_gate.weight` | 2048 × 4096 | Q4_K |
| `ssm_conv1d.weight` | 4 × 8192 | F32 |
| `ssm_alpha.weight` | 2048 × 32 | Q4_K |
| `ssm_beta.weight` | 2048 × 32 | Q4_K |
| `ssm_a` | 32 | F32 |
| `ssm_dt.bias` | 32 | F32 |
| `ssm_norm.weight` | 128 | F32 |
| `ssm_out.weight` | 4096 × 2048 | Q4_K |
| `post_attention_norm.weight` | 2048 | F32 |

超参：

```
linear_conv_kernel_dim   4        因果卷积核宽
linear_num_key_heads     16       key 头数
linear_key_head_dim      128
linear_num_value_heads   32       value 头数（是 key 头的 2 倍）
linear_value_head_dim    128
mamba_ssm_dtype          float32  状态用 f32，不是 bf16
```

状态规模：32 个 value 头 × 128 × 128 的 f32 矩阵 = 每层 2 MB，30 层共 **60 MB**，
与序列长度无关（这是线性注意力的卖点）。

ggml 侧落成 `cache_r_*` 张量，由 `llama_memory_recurrent` 分配。

## 4. 全注意力层（10 层）

常规 GQA，但有三处非标准：

| 张量 | 形状 | 量化 |
|---|---|---|
| `attn_q.weight` | 2048 × 8192 | Q4_K |
| `attn_k.weight` | 2048 × 512 | Q4_K |
| `attn_v.weight` | 2048 × 512 | **Q6_K** |
| `attn_output.weight` | 4096 × 2048 | Q4_K |
| `attn_q_norm.weight` | 256 | F32 |
| `attn_k_norm.weight` | 256 | F32 |

```
num_attention_heads   16
num_key_value_heads   2        GQA 8:1
head_dim              256      ← 不是常见的 128
partial_rotary_factor 0.25     ← 只有前 64 维过 RoPE，其余 192 维不转
attn_output_gate      true     ← 输出还要过一道门控
attention_bias        false
```

注意 `attn_q` 的 8192 = 16 头 × 512，而 head_dim 是 256 —— q 投影出来的宽度是头数 ×
head_dim × 2，与 `attn_output_gate` 对应（一半做 q、一半做门）。

## 5. MoE（40 层每层都有）

```
num_experts              256
num_experts_per_tok      8      → 每 token 激活 3.125%
moe_intermediate_size    512
shared_expert_intermediate_size  512   每层另有一个恒定参与的共享专家
```

| 张量 | 形状 | 量化 |
|---|---|---|
| `ffn_gate_inp.weight` | 2048 × 256 | F32（路由） |
| `ffn_gate_exps.weight` | 2048 × 512 × 256 | Q4_K |
| `ffn_up_exps.weight` | 2048 × 512 × 256 | Q4_K |
| `ffn_down_exps.weight` | 512 × 2048 × 256 | **Q6_K** |
| `ffn_gate_inp_shexp.weight` | 2048 | F32 |
| `ffn_gate_shexp.weight` | 2048 × 512 | Q4_K |
| `ffn_up_shexp.weight` | 2048 × 512 | Q4_K |
| `ffn_down_shexp.weight` | 512 × 2048 | **Q6_K** |

专家权重 = 每层 805M 参数 × 40 层 ≈ **32.2B**，即模型 35B 里的绝大部分；
但每 token 只读其中 8/256。

## 6. MTP 头

`blk.40.nextn.*`：`eh_proj.weight`、`enorm.weight`、`hnorm.weight`、`shared_head_norm.weight`
（`mtp_num_hidden_layers: 1`，`mtp_use_dedicated_embeddings: false`）。

**模型自带多 token 预测头，GGUF 里也转出来了**，不需要外挂草稿模型。llama.cpp 侧对应
`--spec-type draft-mtp`。

## 7. 量化分布（我们转的 Q4_K_M）

```
753 个张量：Q4_K 379，F32 310，Q6_K 64
文件大小：BF16 66.19 GiB → Q4_K_M 20.22 GiB
```

Q6_K 只有 64 个张量，却是性能上最要命的一组——见下。

## 8. 每 token 的字节账（对 KS1 的意义）

decode 时每个 token 要从 DDR 读过的权重。按我们板上的存储格式算：
Q4_K 走 u4 布局 **0.625 字节/参数**，而 **Q6_K 目前整个转成 bf16，2 字节/参数**。

| 组 | 活跃参数 | 现在 | Q6_K 若走双平面 |
|---|---|---|---|
| 专家 gate + up（Q4_K） | 671M | 419 MB | 419 MB |
| 专家 down（**Q6_K**） | 336M | **672 MB** | 336 MB |
| 线性层 attn_qkv（**Q6_K**） | 504M | **1008 MB** | 504 MB |
| 线性层 attn_gate + ssm_out | 504M | 315 MB | 315 MB |
| 共享专家 | 126M | 136 MB | 94 MB |
| 全注意力层 | 270M | 180 MB | 150 MB |
| `output.weight`（**Q6_K**） | 508M | **1016 MB** | 508 MB |
| **合计** | ≈2.9B | **≈3.7 GB** | **≈2.3 GB** |

**三处 Q6_K（专家 down、线性层 qkv、输出层）吃掉了近一半的字节**，而它们只占 64 个张量。

折算吞吐上限（假设全部算子在 NPU 上、打满带宽）：

| 格式 | 字节/token | @95 GB/s 单芯粒 | 双芯粒 |
|---|---|---|---|
| 现在 | 3.7 GB | 25.6 token/s | 51 token/s |
| Q6_K 双平面 | 2.3 GB | 41 token/s | **82 token/s** |

对照：同机 CPU **17.93 token/s**，同事的 vLLM **67 token/s**。

## 9. 对我们后端的含义

**跑通的硬门槛**（ggml 规定：预分配张量上的算子必须由它所在 buffer 的后端执行，
执行不了是 abort 而不是回退）：循环状态 `cache_r_*` 默认跟层走、落在 NPU buffer 上，
所以线性注意力用到的每一个算子我们都得接住。临时绕法是 `-nkvo`
（`llama-memory-recurrent.cpp:84`，`offload` 为假时 buft 就是 CPU），代价是 30 层整层
回到 CPU，图被切成每 token 约 335 段，实测只有 **6.47 token/s**。

**要让它有意义，缺四样**：

1. `MUL_MAT_ID`（MoE 路由）—— 40 层全要。难点：专家号在设备内存的 `ids` 里，主机
   按号选权重就得每步 d2h 读回，图没法复用；必须写成 kernel 内部按 ids gather。
2. 线性注意力整套（`SSM_CONV` + 门控 delta 递推 + 配套的 4D 带步长拷贝）—— 30/40 层。
3. head_dim **256** 的 FlashAttention，外加 `partial_rotary_factor 0.25` 与
   `attn_output_gate`—— 我们现有的 FA 全是 d128 特化。
4. Q6_K 双平面 —— 字节账上最大的一笔（−38%），且已在 Qwen3-8B 上用 6.23 亿权重
   逐值验证过（精度持平、字节少 44%），只差集成。

## 10. 文件位置

| | |
|---|---|
| HF 原始权重 | npu4 `~/workspace/llama-npu/hf35`（67 GB，37 个文件，已校验） |
| BF16 GGUF | npu4 `~/workspace/llama-npu/models35/Qwen3.6-35B-A3B-BF16.gguf`（66.19 GiB） |
| Q4_K_M | npu4 同目录 + npu3 `~/workspace/llama-npu/models/`（20.22 GiB） |

⚠ **NAS 上 `/mnt/nas241/dopamine/models/hf/Qwen--Qwen3.6-35B-A3B` 是残缺的**：
`.files` 列 26 个 safetensors 实际只有 15 个，且没有 `tokenizer.json` /
`tokenizer_config.json` / `vocab.json`。直接拿它转换会死在
`BPE pre-tokenizer was not recognized`（转换器退回默认 GPT2，哈希对不上）。
缺的部分从 `https://hf-mirror.com/Qwen/Qwen3.6-35B-A3B` 补（单路 5.2 MB/s，4 路并行 12.5）。
`/mnt/nas241/dopamine/weights/qwen36-35b-a3b-deploy-20261102` 那 21 GB 是厂商 calBLAS
的 `param_blk*.bin` 部署格式，llama.cpp 用不了。

## 11. MoE 的 FFN 在算什么（含 gate/up/SwiGLU 融合）

> 整理于 2026-11-16。配合第 5 节的权重表读。数字用本模型真实值：
> `n_embd(K)=2048`、每专家中间维 `expert_ff(N)=512`、`256` 个专家、每 token 选 `8` 个。

### 11.1 从 dense FFN 到 MoE

普通（dense）Transformer 每层注意力之后接一个前馈网络，对每个 token 的向量 `x`（长 2048）做
**SwiGLU FFN**：

```
FFN(x) = down( silu(gate · x) ⊙ (up · x) )
```

- `gate`、`up`：两个 `[512, 2048]` 矩阵，把 2048 维各升到 512 维（两份）
- `silu(gate·x) ⊙ (up·x)`：SwiGLU 门控，`⊙` 逐元素乘（一份当"内容"、一份当"开关"）；
  silu(z) = z·sigmoid(z) = z/(1+e⁻ᶻ)
- `down`：`[2048, 512]` 矩阵，再降回 2048 维

**MoE 把这一个 FFN 换成 256 个并存的小 FFN（专家），但每 token 只用 8 个**：

```
1) 路由(router)：决定每个 token 用哪 8 个专家 + 各自的混合权重
   logits  = ffn_gate_inp · x        → [256, ntok]   每个专家一个分数
   topk(softmax(logits), 8)          → ids[8,ntok]   选中的专家编号（在设备内存里）
                                     → weights[8,ntok] 每个专家的混合权重
2) 对选中的 8 个专家各跑一遍小 FFN：
   y_j = down_e( silu(gate_e · x) ⊙ (up_e · x) )，   e = ids[j]
3) 加权求和：  FFN(x) = Σ_j  weights[j] · y_j   （再叠加一个恒参与的共享专家）
```

A3B = "256 专家、每 token 只激活约 **3B** 参数"：总参 35B，但每步只读 8/256 的专家权重。

### 11.2 ggml 图里的节点与形状

第 2 步的前半截（`silu(gate·x)⊙(up·x)`）在 `build_moe_ffn` 里是三个计算图节点，
图中先后为：

```
节点1  up   = mul_mat_id(up_exps,   cur, ids)   → [512, 8, ntok]
节点2  gate = mul_mat_id(gate_exps, cur, ids)   → [512, 8, ntok]
节点3  cur  = swiglu_split(gate, up)            → [512, 8, ntok]  = silu(gate) ⊙ up
```

- **`cur`**：进来的激活，就是上面的 `x`——每个 token 2048 维（注意力+归一化后的结果）。
  叫 cur 是因为 llama.cpp 用滚动变量 `cur` 表示"当前张量"，算完一步覆盖它。
- **`mul_mat_id`（gather-matmul，带 id 的矩阵乘）**：普通 `mul_mat` 是"一个权重 × 激活"；
  `mul_mat_id` 是"**按 `ids` 给每个 token 挑不同专家权重**再乘"。`up_exps`/`gate_exps` 是
  **256 个专家权重摞成一摞** `[2048, 512, 256]`；对第 t 个 token 的第 j 个槽位，取
  `e = ids[j,t]`，算 `up_exps[:,:,e] · cur[:,t]`。**gather 必须在 kernel 内部做**——专家号在
  设备内存，主机侧取权重偏移就要每步 d2h 读回、图没法复用。
- **`swiglu_split(gate, up)`**：对两个已算好的 `[512,8,ntok]` 做逐元素 `silu(gate) ⊙ up`。
  `split` = gate 和 up 是**两个独立张量**（另有 `swiglu` 是单张量左右半切）。silu 作用在
  src[0]=gate 上。

**为什么能融**：节点1、节点2 **读同一个 `cur`、同一个 `ids`**，只是权重摞不同。原来发三次
给 NPU（up、gate、swiglu 各一次），融合 kernel `mul_mat_id_gate_up_silu_u4p` 把它变成一次：
**一次把 `cur` 转 bf16，逐列块里同时算 gate/up，当场 silu⊙ 写出**。三次发射→一次，省两次
"每节 56.8µs"的固定开销 + swiglu 那次。实测 prefill +16.8%、decode +11.8%，输出逐 token 一致
（提交 `57df7575b`）。只在 u4 post-scale 专家栈、非 TP 切分时启用，否则回退。

### 11.3 融合 kernel 的参数（dispatch 实参）

**维度**
| 参数 | 含义 | 值 |
|---|---|---|
| `K` | 每专家的**输入维** = n_embd | 2048 |
| `N` | 每专家的**输出维** = expert_ff | 512 |
| `nids` | 每 token 选几个专家 = n_expert_used | 8 |
| `ntok` | 这一批 token 数 | decode=1 / prefill=提示长度 |
| `nt` | 列分块数 = N/TN | 512/tn |

**激活（cur）**——`cur` 先转 bf16 存进 scratch 再喂矩阵乘
| 参数 | 含义 |
|---|---|
| `x_ptr`(xp) | 转好的 bf16 激活 |
| `xs_ptr`(xs) | 激活的**分组和**：u4 在线反量化的 offset 项。权重 = 4bit 码 + 每 32 个 K 一组的 scale/zero，offset 项（Σ 激活 · zero）提成循环外一次点积，省得在 K 循环里反复算 |
| `sxt` / `sxe` | 激活的 **token 间步长** / **槽位间步长**（共享专家 sxe=0=广播；MoE 每槽不同） |
| `sst` / `sse` / `sxs` | 分组和 xs 的 token / 槽位 / 行步长 |

**权重（gate、up 各一套三平面）**——u4 post-scale 布局，一个专家摞一个专家
| 参数 | 含义 |
|---|---|
| `gwq_ptr` / `uwq_ptr` | gate / up 的 **4bit 码平面**(codes) |
| `gs_ptr` / `us_ptr` | gate / up 的 **scale 平面**（每 32 个 K 一个，bf16） |
| `gz_ptr` / `uz_ptr` | gate / up 的 **zero/min 平面** |
| `weq` | 每专家占多少码字节 = `N*K/2`（u4=0.5 字节/权重） |
| `wes` | 每专家占多少 scale/zero 元素 = `ng*N`，`ng=K/32` 是分组数 |

> 取第 e 个专家的权重 = 基址 + `e*weq`（码）/ `e*wes`（scale、zero）——这就是 kernel 内部
> "按 ids gather"的实现。

**输出 + 路由**
| 参数 | 含义 |
|---|---|
| `ids_ptr` | 专家编号表 `[8, ntok]`，`sids` 是它的 token 步长 |
| `y_ptr` | 输出 `[512, 8, ntok]`，`sy` 行步长、`syt` token 步长 |

一句话串起来：对每个 token（`ntok`）的每个槽位（`nids`），读专家号 `e`，去 gate/up 两摞权重里
取第 `e` 份（偏移 `e*weq`/`e*wes`），各和激活做 `K→N`（2048→512）的矩阵乘得到 gate、up，当场
`silu(gate)⊙up` 写进 `y`。

### 11.4 这一截之后（down 与加权求和）

融合只覆盖 gate/up/SwiGLU。往下还有：

```
down     = mul_mat_id(down_exps, cur, ids)   → [2048, 8, ntok]   （N→K，512→2048）
experts  = down ⊙ weights                    逐专家乘路由权重
moe_out  = Σ_{j=0..7} experts[:,j,:]         7 条 ggml_add 把 8 份加起来 → [2048, ntok]
         + 共享专家                           （恒参与的那一个）
```

- **down 没融**：它在 SwiGLU 之后、要 gather 完整中间激活，融不进 gate/up 那一刀。
- **加权求和（7 条 ADD）试过融合成一次"沿专家轴 reduce"，判无效、已回退**（2026-11-16）。
  见第 12 章。

## 12. 优化点登记册（KS1 NPU 后端）

> 整理于 2026-11-16，随进展更新。这是针对本模型在自研后端 `ggml_backend_npu` 上的优化清单：
> 已落地、已否决、待做各一节，每条都带实测数字和原因，避免重走。
> 基线（npu3，Q4K-pure，`-ngl 34`）：**decode ≈ 7 token/s、prefill ≈ 20 token/s**；
> 同机 CPU 22.58 / 93.82；厂商 vLLM ≈ 67。

### 12.0 总纲：decode 的真瓶颈是矩阵乘的工作量/带宽，不是发射次数（2026-11-16 实测修正）

> ⚠ **此前"发射次数 ≈ 性能"的结论是基于设备作业计时（56.8µs/节占 decode 设备时间 63%）
> 推出来的，但 2026-11-16 的 wall-clock 实测把它推翻了。** 两条独立证据：

**证据一：两个减发射的融合都触发了、都没用。** expert-sum（专家聚合 7 ADD→1 reduce）和
ssm_gate（线性注意力门控 ADD+SOFTPLUS+MUL→1）都实测**正确触发**（profile 里 SOFTPLUS 清零、
ADD 计数下降），但 decode **7.12→7.13、7.12→7.15**，纹丝不动。减了小算子的发射，wall-clock 无感。

**证据二：-ngl 扫描——每往 NPU 多放一层，decode 就更慢。**（Q4K-pure，`-t 32`，64 token）

| -ngl（NPU 上几层） | decode token/s | NPU 设备时间 |
|---|---|---|
| 0（纯 CPU，32 线程） | **74.98** | — |
| 20 | 17.47 | ~3.1 ms/层 |
| 34 | 11.05 | ~3.1 ms/层 |
| 40（全 NPU） | **6.67** | ~3.1 ms/层 |

每个 NPU 层恒定吃 **~3.1 ms** 设备时间；CPU 层只要 ~0.34 ms（74.98 t/s ÷ 40 层）。
**NPU 每层比 CPU 慢约 9×**，而且单调——放越多层越慢。

> ⚠ 注意 `-t` 线程数影响巨大：此前记的 decode ~7、CPU 22.58 是 `-t 1`（CPU 被饿着）。
> `-t 32` 下 ngl=34 是 **11.05**、纯 CPU 是 **74.98**。对比要锁同一个 `-t`。

**结论（新指南针）**：decode 慢在**矩阵乘本身**——M=1 时矩阵单元只用 7%，加上权重字节读
（尤其 Q6_K 整个转 bf16）。这就是为什么 **gate_up_silu（砍矩阵乘工作量 + 不落中间结果）有效
（+11%）、而所有只砍小算子发射的融合无效**。

```
decode 每 NPU 层时间 ≈ 权重读带宽  +  M=1 矩阵乘低效  +  少量固定开销
                        └──── 大头在这两项，砍发射动不了 ────┘
```

**对 A3B 这种"每 token 只激活 3B、单流 decode"的模型，NPU 本质上打不过 CPU**：M=1 浪费矩阵
单元、每 token 工作量太小摊不平。**NPU 的价值在 prefill（M>1、算力密集）和批量，不在单流
decode。** 所以 decode 优化的性价比很低，别在小算子融合上继续花时间。

### 12.1 ✅ 已落地

| 优化 | 效果 | 说明 |
|---|---|---|
| **gate/up + SwiGLU 融合** | prefill **+16.8%**、decode **+11.8%**（提交 `57df7575b`） | 见第 11 章。3 连算子→1 kernel，省 2 次固定开销 + swiglu。长上下文（1763 token）同样 +16.9%/+10.8%；输出逐 token 一致；`GGML_NPU_FUSE` 门控 |
| **RMS_NORM + MUL 融合** | 每步省约 145 次发射 | 已有框架（`npu_rms_norm_mul_fusable`）；归一化紧跟的逐元素乘并成一次 |
| **Q4_K 走 u4 post-scale** | 0.75→**0.625 字节/权重**，且不再需要 fma-per-block 补丁 | scale 作用在累加器上；`[K/32,N]` 每 32 个 K 一组正好是 Q4_K 的天然粒度 |
| **offset 项提升出 K 循环** | u4 反量化代价从 +1100% 降到 +21% | offset = Σ激活·zero，提成循环外一次点积（激活分组和 xs） |
| **decode 激活缩行 + M=1 特化** | 矩阵指令从 16 行缩到 1 行 | bf16 激活带掩码 load 直接喂 tl.dot，编译器才肯缩行 |
| **图录放（graph replay）** | 省主机侧开销 | 空跑收集作业，命中缓存就 replay；d2d 改常驻 scratch + cpy |
| **ffn_down 专家按 u4 存** | 35B 全 40 层可装单芯粒 | 见 `537b4c262`；否则 down（Q6_K→bf16）9.39 GB 单块装不下 |

### 12.2 ❌ 试过、否决

| 优化 | 结论 | 原因 |
|---|---|---|
| **线性注意力门控融合（ssm_gate）** | **触发了但无收益，已回退**（2026-11-16） | 把 `gate = softplus(alpha+dt)·a` 的 ADD+SOFTPLUS+MUL（30 层里约 24 层在 NPU）融成一次 `ssm_gate_f32`（softplus 复用现有 atanh 级数，**逐位一致**）。profile 确认**正确触发 216 次**（SOFTPLUS 清零、ADD 3114→2898、MUL 504→288）。但 decode **7.12→7.13**、prefill 略降。**和 expert-sum 一起成为"减发射无用"的第二个铁证**，见 12.0。附带纠正：**NPU 的 softplus 其实能跑**（atanh 级数绕开 log/neg/abs，`build_kernels.py` 的 `_unary_rows` OP==3），早先"softplus 做不了"的记录已过时 |
| **MoE 专家加权求和融合（expert-sum）** | 触发率低且无收益，已回退（2026-11-16） | 想把 7 条聚合 ADD 塌成一次沿专家轴 reduce（kernel `moe_sum_experts_f32` 已编）。①调度器把混合模型的图切成 **2~11 节点小碎片**，专家切片进碎片后 `view_src` 被清成叶子（op NONE），只能靠数据指针等距识别链，每步只命中约 1 层；②就算命中，塌 7→1 对 decode 无感（同 12.0）。**纠偏：decode 里 ADD 占 20% 的大头是线性注意力门控 `[32,...]`，不是专家聚合——但两者融了都没用** |
| **双芯粒张量并行（`GGML_NPU_TP=2`）** | 对 35B 是**负优化**（decode 7.12→4.54、prefill 20.57→16.07），已默认关 | 镜像池 TP 只省带宽、不省容量。但 ①`launch_pair` 每个 matmul 两颗芯粒各发一次 + all-gather，发射数≈翻倍，砸在固定开销上；②35B-A3B 每 token 只激活 ~3B，decode 不吃带宽，TP 省的东西用不上；③专家权重卡在 whole-data ABI，列切分可能没真省带宽。**对这个模型，双芯粒的价值是省容量（装更大模型/更长 KV），不是提速**。8B 那种 dense 能切、吃带宽的才是正收益 |
| **批量解码（batched decode）** | 不是捷径 | B=1→2 掉进 16 行 tile，2.5 倍台阶；NPU 涨 4.4×、CPU 近乎线性涨 11.6×，差距反而拉大 |
| **加大 K 循环步长（32→64）** | 更慢 +16~56% | bf16 fma 只收行标量形，一个 64-K 块的 4 个子块必须共用 scale，和 Q4_K 的 32 冲突 |

### 12.3 📋 待做 / 候选（按性价比与 ROI）

| 优化 | 潜在收益 | 代价 / 风险 | 备注 |
|---|---|---|---|
| **64-K 布局** | dense matmul bench **1.42×（8B）/ 1.2×（35B）** | **dense 部分小**；MoE 要新写 kernel | 见 12.4 详细 scoping。**dense kernel 已存在、已编进 `out-new`（`mul_mat_u4_{f32,xb1}`，孤儿态），只差"恢复打包 + 接 dispatch"**；但**对 35B 几乎没用**——专家栈走 `mul_mat_id`，要另写 64-K 的 `mul_mat_id` 二号件（大工程 + 补丁）。**64-K-dense 真正受益的是 8B dense 模型**，不是 35B |
| ~~把 SSM 缓存搬上 NPU（去掉 `-nkvo`）~~ | ❌ **NO-GO，已 scoping 判定延后**（2026-11-16） | 大，且会更慢 | 见 12.6 |
| ~~Q6_K 双平面~~ | ❌ **已实现、已默认关、实测更慢** | — | `npu_packed_q6p`（`GGML_NPU_Q6P`，默认 0）早已实现：8B 上 **−17%**（6.19→5.14），因为 Q6_K 组只有 16-K 宽、拆两平面后 K-步数翻倍，per-step 成本主导。**省字节换来更多步数，在 step-bound 的板上是负的**。只在"要容量装得下"时开。第 8 节那个"−38% 字节→41 t/s"是**带宽上限的理论值，实测不成立**（这板不是带宽受限） |
| **打低每节 56.8µs 固定开销** | 直接作用在 decode 的 63% 上 | 编译器/运行时组的活（减少链节数、合并 CCU 启动） | 比在应用层折腾收益根本得多；需要和 calcc/docc/dort 团队合作 |
| **更多整块融合**（q_norm+rope、set_rows K/V、共享专家 gate/up/silu 等相邻算子） | 每合一处省一次固定开销 | 小~中，逐个写 kernel | 只做"一个碎片内连续算子"的，像 gate_up 那样；碎片边界的不做 |

**一句话路线（2026-11-16 按实测重排）**：

- **decode 优化性价比已很低**——NPU 单流 decode 本质打不过 CPU（M=1 浪费矩阵单元 + 每 token
  工作量太小），别再在小算子融合上花时间（已两次证伪）。能动 decode/prefill 的只剩**降 K-步数/
  提矩阵乘效率**：64-K 布局、M=1 专门优化。（注意 Q6_K 双平面是**反向**的——省字节换多步数，更慢。）
- **NPU 的价值在 prefill 和批量**：那里 M>1、算力密集，gate_up_silu 已拿到 +17%。继续做
  prefill 侧的整块融合、64-K 布局更值。
- **中期天花板**是**减少 NPU↔CPU 碎片**（把线性注意力/SSM 搬上 NPU，30/40 层现在整层在 CPU）——
  这既减少来回切、也让更大的融合（甚至 layer megakernel）成为可能。大工程，值得专门排期。
- **megakernel（一个 layer 一个算子）**：理论上能把一层的几十次发射压成一次，但①图被 CPU 边界
  切碎，backend 只看得到碎片，跨界融不了；②就算融了，decode 不是发射受限（见 12.0），收益存疑；
  ③Triton 层面两段 matmul 链接（中间激活要按 K 组重读、但在寄存器里无法动态切片）也难写。
  **要做 megakernel，前提是先把 SSM 搬上 NPU、减少碎片，且目标应是 prefill 而非 decode。**

### 12.4 ⚠ prefill 也打不过 CPU（2026-11-16 实测）+ 64-K 的 scoping

**prefill NPU vs CPU（`-t 32`，1763 token）**：ngl 40=**24.92**、ngl 34=28.96、ngl 0（纯 CPU）=**220.66** token/s。
**CPU 在 prefill 也快约 9×，且 NPU 放越多层越慢。** 所以"NPU 价值在 prefill"只对"优化使得上劲"
成立，**不等于 NPU prefill 能赢 CPU**——对这个 A3B MoE（专家只有 512 维、3B 激活、混合注意力），
CPU 32 线程全面碾压。NPU 真正能赢的是**稠密大模型**和**大批量**，不是稀疏 MoE 单流。

**64-K 布局 scoping 结论（agent 2026-11-16）**：
- **dense 的 64-K kernel 已经存在、已编进 `out-new`**（`_u4_tile`/`mul_mat_u4_{f32,xb1}_tn{64..512}`，
  是 11-10 post-scale 上位前的旧路径，现孤儿态）。64-K 组一次 `tl.dot` 吃 64 K = **一半 K-步数**，
  这是 1.42× 的全部来由；它用 **fma-per-block**（每 16 块行标量烤进权重），所以**不能**是 post-scale。
- 实现 = **恢复 64-K 打包 + 接 dispatch**，不是写 kernel。索引公式、nbytes（0.75 B/权重）、dispatch
  短参数表（无 offset 项、无 xs、TN 封顶 512）agent 都给了。`GGML_NPU_K64` 门控、限 `ne[2]==1`（dense）
  可把 blast radius 锁在 dense u4 matmul。
- **fma-per-block 只在编译期**（`activate-patched.sh` 只换 calcc/docc，产物 ELF 在旧运行时照跑），
  和现在的生产构建命令一样，无运行时依赖。
- ⚠ **对 35B 几乎没用**：35B 的大头是专家 `mul_mat_id`，dense kernel 不覆盖；要帮 35B 得另写
  `mul_mat_id_u4` + `mul_mat_id_gate_up_silu_u4`（各 4 档 TN，补丁编），是"全部 mm_id kernel"那档大工程。
- 代价：+0.125 B/权重（0.625→0.75）、TN 封顶 512（丢 post-scale 的 TN=1024）、精度退回旧 u4
  （bf16 舍入，要重验 test-backend-ops 容差）、无 TP 切分 k64 kernel。
- **结论**：64-K-dense 是**给 8B dense 的便宜真·win（1.42×，kernel 现成）**；对 35B 不值（专家不覆盖，
  MoE 二号件工程大，且 prefill 本就比 CPU 慢 9×）。做不做取决于目标是"提升后端 dense 性能"还是
  "死磕 35B"。
- ✅ **已实现并提交 `3c183bbb6`（`GGML_NPU_K64`，默认关，仅稠密 u4）**。实测 8B Q4_K 单芯粒：
  **prefill 17.02→24.03（+41%）**、**decode 6.13→5.80（−5%）**、贪心输出逐字一致（204/204）。
  **是 prefill 向优化**：prefill 步数主导→半步数大赢；decode 带宽主导→多 0.125 B/权重反伤。
  所以 decode 为主保持默认关。对 35B 没用（专家走 mul_mat_id，无 64-K 二号件）。不改变"8B Q4_K
  prefill 仍输 CPU 75"的大局，是后端自身质量提升。

### 12.5 ⭐ 找到了 NPU 真能赢 CPU 的配置：BF16 稠密 + 单流 decode + 双芯粒（2026-11-16）

既然量化模型 NPU 全面输 CPU，就去找 NPU 的结构性优势——**DDR 带宽**。它在 memory-bound 的场景赢：

**Qwen3-8B BF16（稠密，非 MoE），单流 decode，200 token，贪心**：

| 配置 | decode token/s | prefill token/s |
|---|---|---|
| CPU（`-t 32`） | 3.60 | 70.3 |
| NPU 单芯粒 | 4.34 | 23.0 |
| **NPU 双芯粒 TP=2** | **6.03** | 14.4 |

- **NPU 双芯粒 decode 6.03 vs CPU 3.60 = 1.68× 赢**；输出与 CPU 贪心**逐字完全一致**（388/388）。
- **为什么赢**：BF16 decode 每 token 要读满 15.26 GB 权重 → memory-bound。CPU 后端对 BF16 没有优化
  内核 + 内存带宽低（3.60 t/s）；NPU DDR ~95 GB/s，且 **8B 稠密能列切分**（不像 35B MoE 切不动），
  两颗芯粒带宽叠加 → 6.03。这是真·结构性优势，不是测量假象。
- **为什么只在这个配置赢**：① 必须 BF16（量化的话 CPU 有优化核、字节还少，CPU 赢）；② 必须 decode
  （prefill 算力受限，CPU 32 线程碾压；TP 还因发射翻倍反伤 prefill）；③ 必须稠密（MoE 专家列切分卡在
  whole-data ABI）；④ 必须单流（批量 CPU 扩展性更好，B=16 时反超 5.4×）。
- **这是 NPU 后端目前唯一拿得出手的"赢 CPU"战绩**，也是优化应该聚焦的方向。

### 12.6 SSM 上 NPU（去掉 `-nkvo`）—— scoping 判定 NO-GO（2026-11-16）

**纠正一个长期的误解**：`-nkvo` **不是**把 30 层线性注意力搬到 CPU。线性注意力的**重算早就在 NPU 上**
（`GATED_DELTA_NET`、`SSM_CONV`、`L2_NORM`、各 norm、所有 matmul，npu3 已验证）。`-nkvo` 只是把**循环
状态缓存**（`cache_r_*`/`cache_s_*`）放 CPU，代价是每层一次小的状态拷贝来回（碎片）。缓存 buft 在
`llama-memory-recurrent.cpp:86` 决定（`offload = !no_kv_offload`）。

**去掉 `-nkvo` 要补的（缓存一上 NPU，写它的算子就必须在 NPU，否则 abort）**：
- **4D conv 缓存 `SET_ROWS`（难）**：每通道 scatter 3-float（12 字节）行，sub-cacheline、非对齐，正好撞上
  后端 64 字节对齐模型。要写专门 kernel。
- 多快照 / `states_extra` 的带步长 `CPY`（prefill，中等；decode 已支持）。
- ⚠ **`-nkvo` 是一个全局开关，连 KV 缓存一起管**：去掉它，10 个全注意力层的 **head_dim-256
  FLASH_ATTN_EXT 就必须在 NPU**，而现在 FA 只有 d128 → 要**新写一整套 d256 FA**（难）。
- 还有 Regime 耦合：NPU 友好的 `GATED_DELTA_NET` 只在 `keep` 分支（`n_rs_seq>0`）出现，而那个 regime 的
  conv 存储恰好用上面那个 4D `SET_ROWS`——想绕开就得自己实现整个 chunked delta-net（更大）。

**判定：NO-GO，延后**。因为 ①ngl 扫描已证明 NPU 每层比 CPU 慢 9×、层越多越慢，去掉 `-nkvo` 把更多活搬上
设备 = **更慢**；②重算本就在 NPU、输出已正确，`-nkvo` 只省一个小状态拷贝、不是"30 层在 CPU"；③要补的两块
（4D conv SET_ROWS + d256 FA）都是硬骨头，为一个会让性能倒退的覆盖勾。**35B 的发货配置就用 `-nkvo`**。
只有当（a）NPU 单算子速度先追到 CPU 附近、或（b）外部规范强制"不许 `-nkvo`"时才重启，且按 step1→4 做、
停在 step6（d256 FA）之前。详细 op 清单和实现步骤见本条 scoping 记录。
- ⚠ **赢随上下文变长而缩小**：短上下文 NPU-TP2 6.02 vs CPU 3.71 = **1.62×**；长上下文（~1700 token 提示）
  NPU 4.29 vs CPU 3.60 = **1.19×**。因为 KV 增长后注意力（FA）读整个 KV、而 FA 不吃 TP 列切分，NPU decode
  被拖到 4.29、CPU 稳在 3.60。所以这个赢在短对话最明显；长上下文想保持优势得优化 NPU 的 FA（长 KV 读）。

**全矩阵 benchmark（2026-11-16，`-t 32` 给 CPU、`-t 8` 给 NPU，贪心）——decode token/s：**

| 模型 | CPU | NPU TP1 | NPU TP2 |
|---|---|---|---|
| **8B BF16** | 3.71 | 4.34 | **6.02 ← 唯一的赢(1.62×)** |
| 8B Q4_K | 8.70 | 6.13 | 7.42 |
| 8B Q8_0 | 7.15 | 4.35 | — |
| 35B Q4K-pure | 21.31 | 7.68 | — |

prefill 全部 CPU 大赢（8B BF16 CPU 83.6 vs NPU TP1 27.7；35B CPU 88 vs NPU 26.6）。
**结论定稿：NPU 后端对 LLM 推理只在"BF16 稠密 + 单流 decode + 双芯粒"一个格子赢 CPU，其余全输。**
Q8_0 也输是因为 CPU 有优化的 Q8 核、字节还比 BF16 少；量化越狠 CPU 优势越大。

## 13. 2026-11-17 实测与更正（8B 为主，结论对后端通用）

### 13.1 64-K 布局多次测量（8B Q4_K_M，单芯粒，每格 3 次平均，三次之间差 ≤0.13 token/s）

| prompt 长度 | prefill 关 → 开 | 变化 | decode 关 → 开 | 变化 | 输出 |
|---|---|---|---|---|---|
| 短（24 token） | 16.96 → 24.03 | +42% | 6.13 → 5.80 | −5.4% | 3/3 逐字一致 |
| 中（517 token） | 18.91 → 25.08 | +33% | 5.52 → 5.25 | −4.9% | 3/3 逐字一致 |
| 长（1525 token） | 14.53 → 17.94 | +23% | 4.63 → 4.44 | −4.1% | 3/3 逐字一致 |

- prompt 越长提升越小：64-K 只加速矩阵乘，长 prompt 下注意力占比变大。
- 总耗时盈亏点：**本轮输出 token 数 < 本轮需要 prefill 的 token 数 × 约 1.4**（短 prompt 约 1.9）时，开 64-K 总时间更短。
  适合 RAG / 摘要（长输入短输出），不适合聊天。默认保持关。
- 注意：这里的"prompt 长度"是本轮要 prefill 的 token 数；多轮对话开 prompt cache 时它和累计上下文长度不是一回事。

### 13.2 双芯粒 TP 的真实开销（8B BF16 decode，图重放开，消融 + journal 逐链计时）

**⚠ 更正**：`ggml-npu.cpp:2034` 的注释说 o_proj / down "需要 all-reduce 所以复制执行"——**过时、不对**。切分只看列数
（`npu_tp_split_n`：N ≥ 2048、半边 4 KiB 页对齐），o / down 都是 4096 列，**已经按列切了**（按列切每颗芯粒拿完整输入、算一半输出列，
只需 all-gather，和 vllm-dope 一样）。计数证据：每 token 181 次交换 = 36 层 × 5（q、o、gate、up、down）+ 输出层。
k / v 只有 1024 列，半边 2 KiB 不满足页对齐，**不切**（`GGML_NPU_TP_MIN_N=1024` 也切不了）。**不需要 all-reduce**，dopeadapter 也没有。

| 配置 | decode | 每 token 墙钟 | 每 token 设备 | 交换 |
|---|---|---|---|---|
| A 单芯粒 | 4.35 | 229.6 ms | 229.2 ms | 0 |
| B TP=2 全复制（`TP_MIN_N=999999999`） | 4.00 | 249.3 ms | 244.8 ms | 0 |
| **C TP=2 默认** | **6.02** | **165.6 ms** | **163.4 ms** | 181 次 / 5.9 MB |

journal：每 token 872 个作业连成 37 条链（约一层一条，每条 24 个作业）；三种配置作业数相同，墙钟 ≈ 设备时间（主机开销可忽略）。
中间每层 A 5.99 / B 6.21 / C 4.33 ms；输出层 15.14 / 15.33 / 8.19 ms。

**C 每层 4.33 ms 的构成**（由 A→C 每层省 1.66 ms、少读 184.6 MB 反推，切分矩阵乘约 95–98 GB/s，已打满 DDR）：

| 部分 | 耗时 | 占比 |
|---|---|---|
| 读权重（已切分） | ~2.12 ms | 49% |
| **不随权重减少的工作，两颗芯粒各做一遍**（norm、RoPE、FA、SET_ROWS、ADD、SwiGLU、激活转换、各发射固定开销） | **~1.93 ms** | **45%** |
| 两芯粒作业固定开销（B−A 每链 ~0.2 ms；文档：两芯粒作业 ~0.25 ms，单芯粒 ~0.06 ms） | ~0.23 ms | 5% |
| 交换（5 次，每次 ~10 µs） | ~0.05 ms | 1% |

**离理想 2×（114.6 ms）差 48.6 ms**：复制执行 ~34.7 ms（71%）、两芯粒固定开销 ~8.5 ms（17%）、k/v 不切 ~3.2 ms（7%）、
交换 ~1.9 ms（4%）、输出层尾巴 ~0.6 ms。理论上限（只看权重读）1.92×，实测 1.39×。
**交换几乎不花时间；早先"成对发射效率只有 50%"的说法不成立。**

- 未解释：B 配置第 2 条链稳定多 7.4 ms（13.38 vs 6.21，30 次重放都一样），C 里没有。不影响 C。
- 关图重放时 TP 是负的：op 级 profile TP=2 只有 2.16 token/s（单芯粒 3.54），每个小算子多付 ~0.24 ms 两芯粒作业固定开销。

**下一步（按收益）**：注意力按头切（q/k norm、RoPE、KV 写入、FA 成对发射，KV 每芯粒半份头——vllm-dope `tensor_parallel.py` 的做法，
只改后端）→ prefill 用 `[2, T, N/2]` 分块布局（交换从 M 段压成 1 段，每段 ~8.5 µs）→ SwiGLU 在半列上算（gate+up 一次交换）。

### 13.3 和 TP 不兼容 / 叠加效果差的优化

| 类别 | 项 | 原因 |
|---|---|---|
| 代码互斥 | MoE gate/up/SwiGLU 融合 | `ggml-npu.cpp:2419` 专家切分时不融合（没写成对版本），35B 开 TP 丢掉 +11.8% |
| 代码互斥 | 64-K 布局 | `:2126` k64 kernel 无切分版，TP 下复制执行，两颗都读全量 |
| 代码互斥 | Q4_K prefill | `:2214` u4 只在 decode 时切 |
| 收益被削 | 量化 | 8B BF16 TP 1.39×，Q4_K 只有 1.21×（6.13→7.42）：字节越少 TP 能省的越少 |
| 收益被削 | MoE / 小矩阵 | 35B decode 7.12→4.54；专家只有 512 列 |
| 收益被削 | 图切碎（`-ngl` 部分、`-nkvo`、CONCAT 留 CPU） | 每段单独重放、各付两芯粒固定开销 + 捎带 |
| 收益被削 | 关图重放 / 抓不进图的操作 | 见上，TP 变负 |
| 收益被削 | prefill / 批量 | 8B BF16 prefill 23.0→14.4；疑为行主序交换段数（未 profile 证实） |
| 收益被削 | 长上下文 | FA 复制执行，1.62× → 1.19×（~1700 token） |

### 13.4 `-ngl 34` 的真实含义（更正"34/40 层在 NPU"）

llama.cpp（`src/llama-model.cpp:1766`）：层号 0…`n_layer_all−1`，**输出层也算一层**，`-ngl N` 把最后 N 层放设备。
35B 的 `n_layer_all = 41`（40 层 + MTP 头 `blk.40`），加输出层共 42。ngl 34 → 起始层 8：
**第 0–7 层（8 层）在 CPU，第 8–39 层（32 层）+ MTP 头 + 输出层在 NPU**；embedding 永远 CPU。
CPU 上 8 层含 2 个全注意力层（3、7）。`-nkvo` 另把所有层的 KV / SSM 状态放 CPU。速度上 ngl 越大越慢（见 12.0），ngl 34 是演示 / 发货配置，不是最快。

### 13.5 投机解码 / MTP 为什么效果不好（11-11 实测汇总）

- 4 位矩阵乘是**向量单元瓶颈**（post-scale 每步在 `[BM, TN]` 累加器上乘 scale），不是带宽瓶颈：8B gate 按行数 BM=1/2/4/8/16 耗时
  0.554/0.655/1.167/2.095/3.338 ms，近似线性。GPU 上多验证几行近乎免费，这里不是。
- 原 kernel M≥2 一律开 16 行 tile（M=2 贵 6×，同事在 vLLM 上看到的就是这个）；已改为按行数选 xb2/4/8（`05976bbc7`）。
- 最优草稿数 = 档位 − 1（ngram-cache 原写死 8 → M=9 掉进 16 行档；`1da6d83a4` 改成可配）。
- 端到端：验证 8 行约 3.1× 单步时间 → 每步要接受 >3.1 个才打平。复述类 6.2→11.6（1.87×）；自由生成 ngram 5.5、0.6B 草稿放 CPU 4.7，都亏。
- 35B 真 MTP：当前构建加载时 `blk.40.nextn.*` 被 ignoring，`draft-mtp` 对 qwen35moe 没接上；MoE 下多 token 会读更多专家，收益本就更小（推断）。
- 根治方向：把 scale 从向量单元挪到 TU 的 `enable_scale` / `init_acc`，让矩阵乘回到带宽瓶颈。bf16 路径的 BM 曲线未测。

### 13.6 编译器 / dopeadapter 改动清单

- **改过**：calcc `src/tile/generic.rs` `fma_rows` + docc `crates/calt/src/pass/calvx_to_calt.rs` `fma_bf16`（`fma-per-block`，各十几行）。
  64-K 依赖它；默认 post-scale 路径不依赖。**仍只在本地**：补丁与 issue 草稿在 `~/Code/work/AIinfra/llama-dope/compiler-patches/`，
  calcc / docc 自己的测试集没跑、issue 没提。docc 11-21 起有关单门禁。
- **dopeadapter 没改**：镜像池、成对发射、交换、读段声明、`h2d_on`、图录放成链都是现成能力。
- **被限制、在后端绕过的**：f32 log/neg/abs 需 `numeric_env.finite_only`（softplus 用 atanh 级数）；docc 不收标量 max/mul（L2 norm 用 eps²）；
  f32 激活在 kernel 内转 bf16 编译器缩不了行（先单独转）；不能传列偏移实参（加到指针上）；只有 4 位能读时展开（Q8_0 存 bf16）；
  i4 窗口须 1024 倍数；每 K 步 ~1.5 µs、两芯粒作业 ~0.25 ms 固定开销；新 dort 要 DeviceRT 固件；无原生 C libdort（内嵌 CPython）。
