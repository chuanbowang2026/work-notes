# 工作计划：vllm-dope 上 16 芯粒 Qwen 397B

按阶段推进，每一阶段有明确的验收标准，过了再进下一阶段。进度记在同目录 `进展.md`。

## 0. 摸底（本周）

- 弄清"kernel 已齐"的出处，拿到 397B 的 `config.json`，找到权重和 16 芯粒的机器
- 用 vllm-dope 的形状预检（`d5cea9b`），按 397B 的配置和 TP16 的切法，在本地（不上板）列出每颗芯粒要用的 kernel 档，以及提供者表里缺哪些
- 产出：缺件清单（GDN、因果卷积，以及 MoE、线性层、注意力在 397B 形状下缺的档）

## 1. kernel 齐

- 补 GDN 线性注意力：因果卷积、gated delta rule 的解码递推与预填分块、门控 RMSNorm、状态槽读写；走 dopekern 原生件，对齐 vLLM 的 FLA 参照
- 补 397B 形状下缺的档：MoE（512 专家、取前 10、专家中间维 1024）、门控注意力（按 TP16 切头后的形状）、词表 24.8 万的 lm_head 和采样
- 验收：预检在 TP16 计划下全部命中原生件；每个件单独和参照逐元素对拍

## 2. 编得出

- vllm-dope 产品路径打开混合 KV 支持，去掉回归工具里的绕法
- 先用 Qwen3.6-35B 当同族小样本：在多模型回归里从 T0 推到 T2 / T3
- 验收：397B 缩层配置（2 层、假权重）在假后端上起得来，严格模式不带钩子

## 3. 上板对

- 先 35B 在 2 芯粒上对，再 397B 在 16 芯粒上对（权重切分装载、跨芯粒交换）
- 验收：和 vLLM 的 CPU / torch 参照逐 token 对拍，按现有判卷跑 R1 / R2 / LEDGER

## 4. 服务可用

- OpenAI 接口端到端、并发、长上下文、取消
- 测 prefill / decode 的 token/s，找瓶颈（每 token 的发射数、跨芯粒交换次数、MoE 专家调度），做优化

## 5. agent 验收、6. 质量过线

- 按整模型路线报告里的 Agent 验收线，在 harness（Claude Code、Codex、OpenCode 等）上跑固定任务
- 质量：按 quality 团队的评测集和噪声底线过线

## 已定的取舍（11-21）

- **MoE 按专家内 TP16 切**（每颗每个专家中间维 64），不走专家并行。单路 decode 每层每颗读权重：TP 约 8.7 MB 且 16 颗均衡；
  EP 平均 7.9 MB，但一步要等最慢的那颗（10 个专家落 16 颗，常有一颗 2～3 个，25～38 MB），每层还多两次 all-to-all；
  vllm-dope 现在也只做 TP。FP8 的 128×128 分块在 I=64 时由 vLLM 0.32 的 block refine 细分成 64×128（子块沿用父块的 scale），
  MoE 方法是我们自己的，这一步自己支持。
- **精度用 FP8 checkpoint**（`Qwen/Qwen3.5-397B-A17B-FP8`：128×128 分块 e4m3 + f32 scale，激活动态量化；路由门、共享专家门、
  in_proj_a/b、conv1d、lm_head、embedding 不量化）。除专家外，attention 的 qkv/o、GDN 的 in_proj_qkv/z 与 out_proj、共享专家也都是 FP8。
  **先走 vllm-dope 现有的 FlagGems FP8 路**（`dope_fp8` 线性层、MoE 路线 B 的 `moe_packed_fp8`）把模型跑通，原生 FP8 kernel 作为之后的性能项。
- **路由选 10 个**：torch-dope 要连续的 `[T, k]`，k=10 时一行 40 B、不是 32 B 的整倍数，撞 KS1 的对齐限制，路由件和 MoE 接入要一起设计（待做）。
- **GDN 接入方式**：vllm-dope 用 `PluggableLayer.register_oot("qwen_gated_delta_net_attention")` 整层换掉 vLLM 的 GDN 层，核心经 torch-dope
  `native_gdn` 发 dopekern 的件；纯 decode 的步走两个 decode 件，有 prefill 的步整批走两个 prefill 件；平台开 `support_hybrid_kv_cache`。

## 协作

- 改动优先提到 vllm-dope、dopekern 的 `jamesg_mm10` 分支，动手前先读各仓的 AGENTS.md；push 前和用户确认
- 上板前查占用 `sudo fuser -v /dev/calculet0`，不抢别人的板
