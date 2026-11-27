# Qwen3.5-397B-A17B 在 vllm-dope / KS1 16 芯粒上：模型结构、跑通方案、优化方向

> 2026-11-23。数字来自检查点的 `config.json`（`Qwen/Qwen3.5-397B-A17B-FP8`）和本项目已做的工作；进度细节见同目录 `进展.md`，计划见 `workingplan.md`。

## 一、模型结构

### 1.1 基本参数

| 项 | 值 |
|---|---|
| 名称 | Qwen/Qwen3.5-397B-A17B（上板用 FP8 版 `Qwen3.5-397B-A17B-FP8`，块量化 128×128，float8_e4m3） |
| 架构 | `qwen3_5_moe`（多模态外壳 `Qwen3_5MoeForConditionalGeneration`；我们只跑文本 `language_model_only`） |
| 隐藏宽 hidden | 4096 |
| 层数 | 60 = 45 层 GDN 线性注意力 + 15 层门控全注意力，`full_attention_interval=4`（每 4 层第 4 层是全注意力） |
| 词表 | 248320，embed 与 lm_head 不共享 |
| MoE | 每层 512 个路由专家选 10 个（`num_experts_per_tok=10`），专家中间维 1024；另有 1 个共享专家（中间维 1024），输出乘 `sigmoid(shared_expert_gate(x))` |
| MTP | 1 层多 token 预测（`mtp_num_hidden_layers=1`），可做投机解码，当前未用 |

### 1.2 每层的结构

每层都是：`RMSNorm → 注意力（GDN 或全注意力）→ 残差 → RMSNorm → MoE（路由专家 + 共享专家）→ 残差`。

**门控全注意力（15 层，`Qwen3NextAttention`）**
- 32 个 Q 头、2 个 KV 头（GQA 16:1），头宽 256；
- q_proj 带输出门：每个头输出 `[q, gate]` 两份，注意力输出乘 `sigmoid(gate)`；
- q、k 各做一次 Gemma 式 RMSNorm；部分旋转：头宽 256 只转前 64 维（交错 M-RoPE，只跑文本时退化成一维）；
- 有 KV cache（只有这 15 层有）。

**GDN 线性注意力（45 层，Gated DeltaNet）**
- K 头 16、V 头 64，头宽 128；`key_dim = 16·128 = 2048`、`value_dim = 64·128 = 8192`；
- `in_proj_qkvz`：4096 → 20480（q 2048、k 2048、v 8192、z 8192）；`in_proj_ba`：4096 → 128（b、a 各 64）；
- 因果卷积：kernel 4，通道 12288（q、k、v），之后 silu；
- q、k 做 l2norm；门 `g = −exp(A_log)·softplus(a + dt_bias)`、`β = sigmoid(b)`；delta rule 递推，状态每层 `[64, 128, 128]` f32；
- 门控 RMSNorm（先 norm 后乘 `silu(z)`），`out_proj`：8192 → 4096；
- 没有 KV cache，每条请求只有固定大小的状态（卷积状态 `[3, 12288]` + 递推状态），不随上下文变长。

### 1.3 参数量（按 config 逐项算）

| 部件 | 单个 | 数量 | 合计 |
|---|---|---|---|
| 路由专家（gate、up、down：3×1024×4096） | 12.6M | 512 × 60 | 386.5B |
| GDN 层 | 118.0M | 45 | 5.31B |
| 全注意力层 | 104.9M | 15 | 1.57B |
| 共享专家 | 12.6M | 60 | 0.75B |
| 路由门（512×4096） | 2.1M | 60 | 0.13B |
| embed、lm_head | 1.02B | 各 1 | 2.03B |
| **总参数** | | | **396.4B ≈ 397B** |
| **激活参数**（每 token 只算选中的 10 个专家） | | | **17.35B ≈ A17B**（路由专家 7.55B、GDN 5.31B、embed+lm_head 2.04B、全注意力 1.57B、共享专家+路由门 0.88B） |

HF 页面写 403B，是把视觉编码器和 MTP 层也算进去了。

### 1.4 内存账（FP8，TP16）

| 项 | 大小 |
|---|---|
| 权重总计（只文本） | 约 399 GB：FP8 部分约 394 GB + 块 scale 约 0.1 GB + BF16 部分（embed 2 GB、lm_head 2 GB、路由门、in_proj_ba、卷积、norm）约 4.4 GB |
| npu5 板卡 | 512 GiB，16 颗芯粒，每颗 32 GiB，可用约 31.3 GB |
| 每颗权重 | 切开的 (399−2)/16 ≈ 24.8 GB + 复制的 embed 2.0 GB ≈ **26.8 GB** |
| 每颗剩余 | 约 4.5 GB，放 KV、GDN 状态、kernel 镜像、激活 |
| KV（每 token、每颗） | 15 层 × K/V × 1 个 KV 头 × 256 × 2 B ≈ 15 KB（2 个 KV 头复制到 16 颗，每颗存 1 个）；32k 上下文一条约 0.5 GB |
| GDN 状态（每条请求） | 全模型约 190 MB，每颗约 12 MB |

结论：
- FP8 + 16 颗放得下，余量不宽。
- BF16 每颗约 52 GB，放不下；8 颗 FP8 每颗约 52 GB，也放不下。8 颗只有量化到 W4 才可能放下。
- 主机内存（npu5 只有 31 GB）放不下整份权重，装载必须按层流式读、切、上板。

## 二、怎么跑通

### 2.1 总体路线

```
vLLM 0.32（empty 构建） + vllm-dope 插件（平台、层替换、替身）
        │
        ├── 线性层 / 注意力 / 小算子：Triton → triton-dope 编译链（calcc / docc）→ KS1 ELF
        ├── 大算子（GDN、MoE、路由、线性）：dopekern 原生件（Rust → CalVX → docc，五道门禁）
        │       由 torch-dope 的提供者表 / native_* 接口发射
        └── 板内张量并行（TP16）：dopeadapter 规划器出切法，设备层成对发射 + 交换（all-gather）
```

关键取舍：
- **TP 只按输出维切，不做部分和、不归约**：每个输出元素在一颗芯粒上按单芯粒的次序算完，再交换成整行。TP16 和单芯粒逐位相同，对拍可以要求 bit-exact。
- **MoE 走专家内切**：每颗算每个专家中间维的 1/16，即 64；不走 EP。
- **必须用 FP8 检查点**。

### 2.2 补了哪些算子 / 适配

| 部分 | 补了什么 | 位置 |
|---|---|---|
| GDN 递推 | `gdn_rec_dec_*`（解码）、`gdn_rec_pf_*`（预填分块）；状态槽距 `ss` 是运行期实参（混合模型里状态和注意力共用页） | dopekern `crates/kernels-gdn` |
| GDN 因果卷积 | `gdn_conv_dec_*`、`gdn_conv_pf_*`（SD 版式 `[slot,3,C]`） | 同上 |
| GDN 门控 RMSNorm、输出门 | `gdn_gnorm_*`、`gdn_attn_gate_*` | 同上 |
| GDN 档位 | 单芯粒 hv64_hk16 / c12288；TP16 hv4_hk1 / c768；TP8 hv8_hk2 / c1536；35B 单芯粒与 TP2 | `tiers.rs` |
| GDN 整层接入 | `DopeQwenGatedDeltaNet` 替换 vLLM 的 FLA Triton 实现；元数据构建器改成在主机上算；in_proj_ba 补零到 256 行 | vllm-dope `layers/gdn.py` |
| 路由 top-10 | `moe_route_sm` 支持 k ≤ 16（按 alignup(k,8) 个 lane 写），加 e512 k10 档 | dopekern `kernels-moe` |
| MoE 专家（BF16） | TP16 每颗的分段件：`moe_gu_r{1,2,4,8}_t10_k4096_i64`、`moe_dn_r*_t10_k1024_n256`、`moe_gup_k4096_i64`、`moe_dnp_k1024_n256`、`moe_comb_h256_k10`；单芯粒 t10 档 | 同上 |
| MoE 专家（FP8，W8A16） | `moe_gu_fp8_*`、`moe_dn_fp8_*`、`moe_gup_fp8_*`、`moe_dnp_fp8_*`。bf16×fp8 的 m.mma docc 编不过，改为在 VU 上把码展宽成 bf16，再走 bf16 MMA | 同上 |
| FP8 线性层 | FlagGems `mm_fp8`：修了 scale 越界，支持补到 512 列的权重；FP8 MoE 块 scale 细分到 64 | FlagGems `tremble_fp8`、`tremble_tpc_moe` |
| 门控全注意力 | 后端声明 kernel 块 16/32/64，大页拆成 64 交给注意力件；头宽 256 的预填改为 32 行一档，原来超出 VU 缓冲被拒 | vllm-dope `attention/` |
| 混合 KV | 平台开 `support_hybrid_kv_cache`，块大小取到 2 的幂；块表换算在主机上做 | `platform.py`、`attention/backend.py` |
| 替身与小算子 | M-RoPE 位置、新块清零、接受数 scatter/fill、块表聚集的行偏移、N 不是 32 倍数的线性层补零行 | vllm-dope `standins/`、`runner/` |
| TP16 执行侧 | 族 `attn`、`gdn`、`moe`、`mlp`（共享专家）、`o_proj`（含 GDN out_proj）、`lm_head` 全部接上；FP8 下各族按 N 切码和块 scale | vllm-dope `tensor_parallel.py`、`tp_attention.py`、`tp_gdn.py`、`tp_moe.py` |
| 规划器 | 认 GDN 混合与 MoE；两颗时允许一颗没活 | dopeadapter（补丁，待发版） |

当前剩余回退：初始化元数据时 vLLM 上游的 `cumsum`、`sub` 各 1 次，其余算子全部在设备上执行。

### 2.3 TP16 每颗芯粒的切法与交换

| 族 | 每颗算什么 | 交换（all-gather 成整行） |
|---|---|---|
| attn | 2 个 Q 头（连门）、1 个 KV 头（8 颗共一个，复制），qkv 1536 列 | X2：注意力输出，每颗每行 1 KiB |
| gdn | 1 个 K 头、4 个 V 头，卷积 768 通道，状态 `[4,128,128]` | XG：门控 RMSNorm 输出，每颗每行 1 KiB |
| o_proj | o_proj / out_proj 输出 4096 = 8 个面板，号大的 8 颗各 1 个 | X3 |
| moe | 每个专家中间维 64 列、down 输出 256 列；路由门复制 | XE1（act，每行 128 B）、XE2（加权和，每行 512 B） |
| mlp（共享专家） | 中间维 1024 = 2 个面板，只有 2 颗有活；down 8 颗 | X4、X5 |
| lm_head | 词表按面板切 | XH |

每层 6 次交换（GDN 层：XG、X3、XE1、XE2、X4、X5；全注意力层：X2、X3、XE1、XE2、X4、X5），60 层每步约 360 次，再加 1 次 XH。

### 2.4 阶段与验收

| 阶段 | 验收 | 现状（11-23） |
|---|---|---|
| 1. kernel 齐 | 预检在 TP16 计划下全部命中原生件；每个件单独和参照逐元素对拍 | ✅ dopekern 458 件，五道门禁（ref、elf、audit、guard、mutate）全过 |
| 2. 编得出 | 397B 缩层（2 层、假权重）在假后端上起得来，严格模式不带钩子 | ✅ 单芯粒与 TP16 六族全切逐位相同（BF16、FP8，MoE 走原生）；35B TP2 也逐位相同 |
| 3. 上板对 | 真板上和参照逐 token 对拍 | ⏸ 等板（npu5 被占）和检查点存储（npu5 的 USB 盘坏了） |
| 4. 服务可用 | OpenAI 接口、并发、长上下文、取消 | 未开始 |
| 5. agent 验收 | | 未开始 |
| 6. 质量过线 | | 未开始 |

### 2.5 上板前还要做的

1. **板上 A/B**：65 个件（新 MoE 件、ELF 有变化的 22 个老 MoE 件、GDN 档、路由件）在真板上和 KS1 参照逐位比；工具 `probe/board_ab.py` 已备好。
2. **397B 缩小版单芯粒真板跑**：和假后端结果比 token 与 logits 摘要；脚本 `probe/probe_board.sh` 已备好。
3. **真权重逐层对拍**：取 GDN、全注意力、MoE 各一层的真权重，TP16 假后端对 PyTorch CPU 参照，验证装载映射和 FP8 数值。
4. **整模型容量核算**：真 config 下 TP16 每颗的权重、KV、状态、镜像实际多大，能支持多长的上下文和多少并发。
5. **流式装载**：npu5 主机内存 31 GB，按层读、切、上板，主机不留整份。
6. **整模型 TP16 上板**：和参照逐 token 对拍；参照可以是 vLLM CPU 逐层，或 HF transformers 分层算。

## 三、怎么优化

### 3.1 性能模型

decode 主要受访存带宽限制：每个 token 要读一遍激活权重，FP8 下约 17 GB，分到 16 颗每颗约 1.1 GB。另外还有：
- **交换开销**：每步约 361 次 all-gather，每次数据量小，主要成本是延迟；
- **发射开销**：每层若干个 kernel，60 层；
- **MoE 的不均衡**：不同 token 选中的专家不同，解码时每颗要读 10 个专家的切片。

单 token decode 的速度上限 ≈ 每颗带宽 ÷ 1.1 GB，再扣掉交换和发射。上板后先实测，按 token/s 记录，拆出读权重、交换、发射各占多少，再决定优先做哪项。

### 3.2 优化清单（按预期收益排序）

| # | 方向 | 内容 | 说明 |
|---|---|---|---|
| 1 | 解码录图 | `graph: decode`：整步录图重放，省掉每步约几百个 kernel 的主机发射开销 | vllm-dope 已有这个选项，要在 TP16 + 混合模型下打通。MoE k=10 缺 16 行档，9～16 个请求会落到预填路径、录不了图，要补 |
| 2 | 交换次数 | 每层 6 次可以合并：共享专家并进路由专家，当作第 513 个专家，X4/X5 并进 XE1/XE2，每层少 2 次；X3 和下一处交换流水起来 | 交换次数从 ~361 降到 ~241 |
| 3 | 交换和计算重叠 | 交换在独立的 DMA 通道上做，和下一个 kernel 并行 | 要设备层支持 |
| 4 | 共享专家切法 | 中间维 1024 只有 2 个面板，16 颗里 14 颗闲着；换更细的切法（例如 128 列一块），或者并进路由专家 | 消除负载不均 |
| 5 | FP8 MoE 件 | 预填时码常驻在 VB，不每块重读；fp8 → bf16 展宽和转置并进 MMA 前的流水；争取 docc 支持 bf16×fp8 直接 MMA | 现在每个 k 段都要展宽一次 |
| 6 | 融合 | rmsnorm、rotary、silu_and_mul 融合批；GDN 的 l2norm 和门并进递推件；路由 softmax、top-k 和打包并成一个件 | 减少件数和访存 |
| 7 | embed 切分 | embed 2 GB 现在每颗一份，按词表切开后每颗省约 1.9 GB，多出的空间可放 KV 或加大批 | 查表要改成「本颗命中就查，再交换」 |
| 8 | 预填 | GDN 预填分块大小和流水；注意力预填头宽 256 目前只有 32 行一档，补更大的档要拆 VU 缓冲 | 影响首 token 延迟 |
| 9 | 投机解码 | 用模型自带的 MTP 层，每步多出约 1 个 token | 现在投机解码不支持（混合模型状态回滚、起草器和目标共用词表头），工作量大，放在后期 |
| 10 | KV / 状态 | KV FP8 化；GDN 状态 f32 → bf16 要评估精度；前缀缓存（GDN 状态要按块存快照） | 提升并发和长上下文 |
| 11 | MoE 负载 | 统计专家热度；热门专家多给块，冷门专家合并发射 | 后期 |

### 3.3 精度与质量

- 对拍层级：单件（KS1 参照逐位）→ 单层（真权重，对 PyTorch CPU）→ 整模型（逐 token，对 vLLM CPU 参照或已有可信结果）。
- FP8 和 BF16 的差异按质量评测判断，不要求逐位相同；TP16 和单芯粒必须逐位相同，这是现有设计的不变量。
- 质量过线：按回归工具的判卷（R1 / R2 / LEDGER）和下游评测集。

## 四、相关位置

- 进展：`doc/进展.md`；计划：`doc/workingplan.md`；工具链问题：`~/Code/work/docs/工具链问题.md`
- 代码：ks1-vm `~/workspace/vllm-397b/wt/integ6`（vllm-dope 集成分支 `tremble_integ6`）；dopekern、torch-dope 在本机 `~/Code/work/vllm/` 下（分支 `tremble_moe_fp8` 等）
- 真板环境：ks1-vm `.venv-board` + `activate-board.sh`；npu5 `~/workspace/qwen397b/`
- 检查点：ks1-vm `~/workspace/vllm-397b/ckpt/Qwen3.5-397B-A17B-FP8`（下载中）
