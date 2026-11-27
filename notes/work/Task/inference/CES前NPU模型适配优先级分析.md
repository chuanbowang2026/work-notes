# CES 前 NPU 模型适配优先级分析

更新于 2026-11-18
modellist重点关注下（用整模型编译极致压榨性能），每个人可以去根据优先级编译优化这些模型，四个人自己群里沟通分工别做重，整模型编译这块的优化可以问问中天大佬，逐算子路线可以暂缓，我在设计新架构 

## 结论：先做 6 个 P0 大模型和 3 个 P0 小模型，多数能复用已跑通的 Qwen 架构

资源有限时，按「架构族」而不是按单个模型排期。Qwen3.5 混合架构（Qwen3.6-35B 已在 NPU 上跑）一次打通，能覆盖 27B 到 397B 五个热门大模型，还能带上 Qwen3-ASR、Qwen3-TTS、Qwen3.5 读屏模型这些用同一类解码器的小模型。DeepSeek V4 一族是开发者用量最大、Spark 跑不动的一档，是 CES 上「Spark 做不到」的主打。小模型方面，语音识别 + OCR + 语音合成凑齐一套，就能在 CES 上演示「全本地的语音 / 文档 Agent」——NVIDIA 2026 CES 的机器人演示语音输出还是调用 ElevenLabs 云端。

| 优先级 | 类别 | 模型 | 总参/激活 | 需要的显存档 | 架构族 / 复用 | 为什么 |
|---|---|---|---|---|---|---|
| P0 | 大模型 | Qwen3.6-35B-A3B | 36B/3B | 64 GB（FP8 36 GB） | Qwen3.5 混合 | NVIDIA Spark 所有 Agent 教程的默认模型；我们已在跑，补 MTP 与 64k+ 上下文即可同台对比 |
| P0 | 大模型 | Qwen3.8-27B | 27.8B 稠密 | 64 GB（FP8 31 GB） | Qwen3.5 混合 | 近 3 个月下载最多的新本地模型；SWE-bench Verified 86.0（独立）；npu3 上有 Qwen3.8-27B-mtp 的 calbin（未在 npu4 上验证） |
| P0 | 大模型 | gpt-oss-120b（+20b） | 117B/5.1B | 128 GB（MXFP4 61 GB） | gpt-oss | 每个评测博主的统一标尺，Spark 上 58.7 tok/s 是公开基线；实测 Agent 能力弱（难题 19/32），只作速度标尺 |
| P0 | 大模型 | Qwen3.5-122B-A10B | 125B/10B | 128 GB（4-bit 约 65 GB） | Qwen3.5 混合 | 社区单台 Spark 首选，Spark 上只有 14–20 tok/s，是能赢的点；厂商栈已测过 21.4 tok/s |
| P0 | 大模型 | DeepSeek V4-Flash → V4.1-Flash | 284B/13B → 552B/16B | 256 GB（原生 167 GB）→ 512 GB（约 3.5-bit） | DeepSeek V4 | V4.1-Flash 是 OpenRouter 用量第一（每周 61.9 万亿 token）；单台 Spark 只能跑 Q2 的 V4-Flash |
| P0 | 大模型 | GLM-5.3-Flash | 321B/18B | 512 GB（FP8 328 GB）或 256 GB（4-bit） | GLM-5（DSA + 线性注意力） | HF 30 天下载 638 万；SWE-bench Verified 92.0（独立）；MIT 许可 |
| P0 | 语音识别 | Qwen3-ASR 1.7B / 0.6B | 2.3B / 0.9B | 几 GB | 音频编码器 + Qwen3 解码器 | 开放模型中文第一（Open ASR 榜 CER 2.12）；我们实测英文 WER 1.7%、中文 CER 1.0%，中文比 Whisper 好 9 倍 |
| P0 | 文档 OCR | PaddleOCR-VL-1.6 | 0.96B | 几 GB | NaViT 视觉编码器 + ERNIE-4.5 0.3B | OmniDocBench v1.6 96.3（榜单前列）；我们实测 2.1 页/秒，比其他 OCR 快 2–7 倍 |
| P0 | 语音合成 | Kokoro-82M | 82M | CPU 即可 | StyleTTS2（非 LLM） | HF 30 天 1310 万下载，Spark 演示自带；社区普遍直接在 CPU 上实时运行（我们只在 GPU 上测过，RTF 0.012），可以先不占 NPU 适配人力 |
| P1 | 大模型 | Qwen3.8-Flash-Next | 125B/6B（另 51B n-gram 嵌入） | 256 GB（FP8 186 GB），128 GB 只能 4-bit 且很紧 | Qwen 混合 + 稀疏索引 | 最新的 Qwen 本地模型，下载约 300 万；复用 P0 两族的部件 |
| P1 | 大模型 | Qwen3.5-397B-A17B | 403B/17B | 256 GB（4-bit 约 214 GB） | Qwen3.5 混合 | 122B 通了以后几乎零成本；Mac Studio 512 GB 的对比主力 |
| P1 | 大模型 | Gemma 4 26B-A4B / 31B | 25B/3.8B、31B 稠密 | 64 GB | Gemma 4 | LM Studio 下载第一（930 万），评测必出现；公开 SWE 分偏低，但我们的难题实测 31B 29/32、26B 27/32，和 Qwen3.6 同档 |
| P1 | 大模型 | Qwen3-Coder-30B-A3B / Coder-Next | 30B/3B、80B/3B | 64 / 128 GB | Qwen3 MoE / Qwen3-Next | llama.cpp 作者的 Spark 基准集里有，编码 Agent 常用 |
| P1 | 大模型 | Hy4-flash | 220B/12B | 256 GB（FP8） | DeepSeek V4 式（DSA + Engram） | OpenRouter 周用量第二（主要是腾讯自家应用）；11-17 刚发布，还没有独立评分 |
| P1 | 大模型 | GLM-5.3 | 753B/40B | 512 GB（NVFP4 464 GB，很紧） | MLA + DSA（DeepSeek V3.2 式，和 V4 族共用稀疏索引） | 独立 SWE-bench Verified 95.4、AA 32，是能放进 512 GB 的最强模型；要 FP4 支持且显存很紧，作为 512 GB 的冲刺目标 |
| P1 | 语音合成 | Qwen3-TTS 0.6B / 1.7B | 0.9B / 1.9B | 几 GB | Qwen3 LM + 编解码器 | 能克隆声音，HF 语音栈默认；实测中文可懂度 0.6B 最好（CER 0.3%），但朴素部署生成 1 秒音频要 1.5 秒，要加速 |
| P1 | 语音识别 | Parakeet TDT v3 / Whisper large-v3-turbo | 0.6B / 0.8B | 几 GB | FastConformer / 编码器-解码器 | Parakeet 是 NVIDIA 演示和 HF 语音栈的默认、速度最快；Whisper 是开发者必问的勾选项（实测英文 2.2%、中文 8.9%） |
| P1 | 文档 OCR | GLM-OCR | 0.9–1.3B | 几 GB | CogViT + 小 GLM | Ollama 940 万拉取，OmniDocBench 95.2 |
| P1 | 读屏 VLM | Qwen3.5-2B / 4B（视觉） | 2–4B | 几 GB | Qwen3.5 视觉编码器 + 解码器 | Agent 看屏幕用；同一个视觉编码器还能带 OvisOCR、MiniCPM-OCR、Chandra-OCR-2 |
| P1 | 语音对话 | Qwen3-Omni-30B-A3B | 35B/3B | 64 GB | Qwen3 MoE（Thinker-Talker） | 一个模型端到端语音进、语音出 |
| P2 | 大模型 | Nemotron 3 Super / 3.5 Lightning | 120B/12B、32B/3B | 128 / 64 GB | Nemotron-H（Mamba-2 混合） | NVIDIA 自己的演示模型，对比表会出现；Agent 独立评分低 |
| P2 | 大模型 | Llama 3.1 8B / 70B | 稠密 | 64 GB | Llama | 老对比表里的带宽基准，移植便宜 |
| P2 | 大模型 | MiniMax M3 系列、Step 5、MiMo-V2.6-Flash | 309B–600B | 256–512 GB | 各自不同 | 用量或独立评分不突出，单独一套架构 |
| P2 | 文档 OCR | DeepSeek-OCR-2 / Unlimited-OCR-2、Chandra-OCR-2、MinerU2.5-Pro | 1.2–5.3B | 几 GB | DeepSeek-3B-MoE、Qwen3.5 VL、Qwen2-VL | 实测 DeepSeek-OCR-2 0.79、Chandra 0.85 但只有 0.32 页/秒；P0/P1 已覆盖主要场景 |
| P2 | 语音 | Nemotron 3.5 ASR / Transcribe、OmniVoice、VoxCPM2、PersonaPlex-7B、Ming-3.0-audio-flash | 0.6B–128B | 几 GB – 256 GB | 各自不同 | 各有亮点（全双工、600 种语言、128B 语音大模型炫技），但不是开发者默认选择 |

不做：Kimi K3 / K3.1 Pro（2.8T，原生 1.56 TB）、DeepSeek V4-Pro（893 GB）、Qwen3.8-2.4T——512 GB 也放不下。

## 怎么排的

每个候选按三个角度打分，再用两条硬件约束调整顺序。

1. **能力**：只信独立测量（Vals.ai 的 SWE-bench Verified、tbench.ai 的 Terminal-Bench 4.1、Artificial Analysis 指数），厂商自报只作参考；再加我们自己在 A100 上用真实 Agent Runtime 跑的任务。
2. **开发者使用**：OpenRouter 每周 token 量（云端 Agent 真实用量）、Hugging Face / ModelScope 30 天下载和 Ollama / LM Studio 拉取量（本地用量）、NVIDIA Spark 教程和评测博主用的模型（对比时必然被问到的）。
3. **新**：3 个月内发布的加分；但没有用量和独立评分的新模型（如 11-17 的 Hy4-flash）只进观察名单。

两条硬件约束：

- **显存档**：每芯粒 32 GB，2/4/8/16 芯粒 = 64/128/256/512 GB（CES 目标态，引自 10-31 定的对比口径）。每个模型按「能放下且留出 KV」的最小一档归类。
- **移植成本**：同一架构族里已经跑通一个模型，后面的基本只是编译和显存；全新算子（稀疏索引、Engram、Mamba-2、MXFP4）要单独排期。

最后按 CES 叙事分两类：博主一定会拿来和 Spark 比的「标尺模型」，和 Spark（128 GB）放不下或只能低精度跑的「我们能赢的模型」。

## 开发者在用什么

云端 Agent 的用量集中在 300B 以上的大 MoE（DeepSeek V4.1 Flash、GLM-5.3-Flash、Hy4），本地的用量集中在 27B–35B（Qwen3.8-27B、Qwen3.6-35B、Gemma 4）。两端中间（120B–330B）正好是 128 GB 的 Spark 放不下、开发者又想本地跑的那一段。

![openrouter.ai/rankings · 开放权重模型前 8 名 · 2026-11-17 当周](images/openrouter-weekly-tokens.png)

*openrouter.ai/rankings · 开放权重模型前 8 名 · 2026-11-17 当周*

OpenRouter 的用量主要来自 Agent 工具：当天排名前几位是 Hermes Agent、Claude Code、Kilo Code、pi、Codex、OpenClaw。Hy4 的量主要来自腾讯自家的 CodeBuddy，不完全代表外部开发者。

![Hugging Face API · 30 天下载 · 2026-11-18](images/hf-30d-downloads.png)

*Hugging Face API · 30 天下载 · 2026-11-18*

按显存档，社区（r/LocalLLaMA、NVIDIA 论坛、11 月的配置指南）推荐的是：

- **≤ 32–64 GB**：Qwen3.8-27B、Qwen3.6-35B-A3B（速度）、Gemma 4 31B / 26B-A4B；小显存用 gpt-oss-20b。
- **128 GB（Spark、Strix Halo）**：gpt-oss-120b、Qwen3.5-122B-A10B、Qwen3.8-Flash-Next（4-bit 约 111 GB，很紧）、Nemotron Super；单台 Spark 上 DeepSeek V4-Flash 只能跑 Q2。
- **256–512 GB（Mac Studio）**：DeepSeek V4-Flash（antirez 的 ds4 引擎，M3 Ultra 约 27–37 tok/s）、GLM-5.3-Flash、Qwen3.5-397B。

本地最常用的 Agent 工具是 OpenCode 和 pi，其次 Qwen Code、Codex CLI、Cline / Kilo Code；Claude Code 的系统提示约 33k token，在本地模型上容易撞上下文上限。这意味着适配时 **64k 以上上下文和工具调用解析器** 必须一起交付，只跑通对话不够。

## 能力：公开的 Agent 评分

独立评分里，能在 512 GB 内运行的最强开放模型是 GLM-5.3（SWE-bench Verified 95.4，NVFP4 版 464 GB 勉强放进 512 GB）和 GLM-5.3-Flash（92.0），其次是 DeepSeek V4 系列；64 GB 以内最强的是 Qwen3.8-27B（86.0），明显领先同档的 Gemma 4 和 gpt-oss。下表「I」= 独立测量，「V」= 厂商自报。

| 模型 | 总参/激活 | 发布 | SWE-bench Verified | Terminal-Bench | AA 智能指数 v5 | 最小显存档 |
|---|---|---|---|---|---|---|
| GLM-5.3 | 753B/40B | 2026-08 | 95.4 I | 4.1: 41.2 I | 32 | 512 GB（NVFP4 464 GB，很紧） |
| GLM-5.3-Flash | 321B/18B | 2026-08 | 92.0 I | 4.1: 37.0 I | 28 | 256 GB（4-bit） |
| DeepSeek V4-Flash-0731 | 284B/13B | 2026-07 | 88.8 I | 2.1: 82.7 V | — | 256 GB |
| DeepSeek V4.1-Flash-1017 | 552B/16B | 2026-10 | — | 4.1: 38.5 I | 33 | 512 GB（约 3.5-bit） |
| Qwen3.8-27B | 27.8B 稠密 | 2026-08 | 86.0 I | 2.1: 73.0 V | 20 | 64 GB |
| Qwen3.6-27B | 27.8B 稠密 | 2026-04 | 77.2 V | 2.0: 59.3 V | — | 64 GB |
| Qwen3.5-397B-A17B | 403B/17B | 2026-02 | 76.4 V | 2.0: 52.5 V | — | 256 GB |
| Qwen3.6-35B-A3B | 36B/3B | 2026-04 | 73.4 V | 2.0: 51.5 V | — | 64 GB |
| Qwen3.5-122B-A10B | 125B/10B | 2026-02 | 72.0 V | 2.0: 49.4 V | — | 128 GB |
| Qwen3.8-Flash-Next | 125B/6B | 2026-08 | SWE-Pro 62.5 V | — | 29 | 256 GB（128 GB 仅 4-bit） |
| gpt-oss-120b | 117B/5.1B | 2025-08 | 62.4 V / 33.6 I | — | 4 | 128 GB |
| Gemma 4 31B | 31B 稠密 | 2026-03 | 52.0（Qwen 测） | 2.0: 42.9 | 4 | 64 GB |
| Nemotron 3.5 Lightning | 32B/3B | 2026-08 | 51.6 V | 2.1: 24.6 V | 6 | 64 GB |

注意：SWE-bench Verified 已经饱和，Vals.ai 9 月 1 日起不再更新，只能当上限参考；Terminal-Bench 各版本之间不可比。开放模型里最强的 Kimi K3.1 Pro（AA 46）和 Qwen3.8-2.4T 都在 1.5 TB 以上，512 GB 放不下。

## 新发布：近 3 个月的模型和 CES 前可能来的

近 3 个月的新模型几乎都用了新算子（稀疏索引、Engram / n-gram 嵌入、线性注意力、FP4 专家），所以「自动编译工具」覆盖哪些算子，比单个模型更关键。

| 发布 | 模型 | 一句话 |
|---|---|---|
| 2026-11-17 | Hy4-flash（220B/12B） | 腾讯，DSA + Engram，还没有独立评分 |
| 2026-11-02 | Kimi K3.1 Pro（2.8T） | 开放模型最强，但 1.56 TB |
| 2026-10-27 | Ling-3.1-flash（560B/25B） | 混合线性注意力 |
| 2026-10-17 | DeepSeek V4.1-Flash-1017 | OpenRouter 用量第一 |
| 2026-10-17 | MiniMax-M3.1-Flash（428B/23B） | 采用度低 |
| 2026-10-07 – 10-12 | Nemotron 3.5 Bolt / Super VL | NVIDIA 主推 |
| 2026-09-27 | MiMo-V2.6-Flash / Pro | 小米 |
| 2026-09-20 | Step 5 Preview（600B/27B） | 阶跃 |
| 2026-09-10 | DeepSeek V4.1-Flash | — |
| 2026-08-25 | GLM-5.3 / GLM-5.3-Flash | MIT（Flash） |
| 2026-08-24 | Qwen3.8-Flash-Next | 新架构 qwen4_exp |
| 2026-08-05 | Qwen3.8-27B | 本地下载第一 |

CES（2027-01）前可能来的：

- **Qwen4 小模型**：阿里 11-16 发了闭源的 Qwen4-Max，并说小尺寸会开源，日期和尺寸未公布。最可能打乱排序的就是这个；很可能沿用 qwen4_exp（即 Qwen3.8-Flash-Next 的架构），所以 P1 的 Flash-Next 也是为它提前铺路。
- **Hy4 正式版**：权重「稍后」，无日期。
- **DeepSeek V4.1-Pro**：只有传闻；V5 更可能在 2027 年。
- 没有找到 Gemma 5、gpt-oss 新版、Llama 5、Kimi K4、GLM-6 在 CES 前发布的迹象。

## 语音和 OCR 小模型

小模型的工作量不在解码器，而在编码器：多数热门语音和 OCR 模型的解码器是 Qwen3 / Qwen3.5（Qwen3-ASR、Qwen3-TTS、OmniVoice、Chandra-OCR-2、OvisOCR、Qwen3-Omni），硬件团队在大模型之外只需要再做一个视觉编码器和一个音频编码器。不复用 LLM 的只有 Parakeet（FastConformer）、Whisper、Kokoro（StyleTTS2）、PaddleOCR-VL（NaViT + ERNIE 0.3B）、GLM-OCR（CogViT + 小 GLM）。

下面三张表把公开榜单和我们 11-18 在 A100 上的实测放在一起。我们的测试集更容易（LibriSpeech 干净语音、AISHELL-1），所以绝对数比榜单低，只看模型之间的排序。

**语音识别**（公开：HF Open ASR 榜 v1.16.1 英文平均 WER；实测：英文 WER / 中文 CER / RTF，越低越好）

| 模型 | 参数 | 架构 | 公开 WER | 实测 | 使用度（HF 30 天） |
|---|---|---|---|---|---|
| Qwen3-ASR-1.7B | 2.3B | 音频编码器 + Qwen3 解码器 | 6.15；中文 CER 2.12，开放模型第一 | 1.7% / 1.0% / 0.094 | 159 万，另 GGUF 227 万 |
| Qwen3-ASR-0.6B | 0.9B | 同上 | 7.07 | 2.0% / 1.9% / 0.093 | — |
| Parakeet TDT 0.6B v3 | 0.6B | FastConformer + TDT | 7.04；速度 RTFx 6000 以上 | 未测：镜像只有 0.35 MB/s，下载被放弃 | 265 万（MLX）+ 53 万 |
| Whisper large-v3-turbo | 0.8B | 编码器-解码器 | 8.75 | 2.2% / 8.9% / 0.026 | 480 万；Home Assistant、Open WebUI、Pipecat 默认 |
| SenseVoice-Small | 约 0.23B | 非自回归编码器 | — | 3.3% / 6.5% / 0.007 | FunASR 2.1 万星 |
| Paraformer-large | — | 非自回归，只做中文 | — | — / 1.4% / 0.010 | — |
| Nemotron 3.5 Transcribe | 34B/4.3B | Nemotron Lightning + 音频编码器 | 6.13；多语言 4.5，开放模型最好 | 未测 | 8.8 万（10-07 发布） |

**语音合成**（公开：Artificial Analysis 语音竞技场 Elo；实测：RTF / 中文 CER / 英文 WER，可懂度用 Qwen3-ASR-1.7B 转写计算）

| 模型 | 参数 | 架构 | Elo | 实测 | 使用度 | 许可 |
|---|---|---|---|---|---|---|
| Kokoro-82M | 82M | StyleTTS2 | 1060 | 0.012 / 0.0% / 2.2% | 1310 万 | Apache-2.0 |
| Qwen3-TTS 0.6B | 0.9B | Qwen3 LM + 12 Hz 编解码器 | — | 1.54 / 0.3% / 2.2% | — | Apache-2.0 |
| Qwen3-TTS 1.7B | 1.9B | 同上 | 929（可能是 API 版） | 1.50 / 7.2% / 4.9% | 406 万（Base） | Apache-2.0 |
| Fish Audio Drama 3 | 35.9B/3B | MoE + 混合线性注意力 | 1279，开放第一 | 未测 | 4.3 万 | 只限研究 |
| Phonon 31M | 31M | flow matching + Mimi 编解码器 | 1110 | 未测 | 33 万 | Apache-2.0 |
| Chatterbox | 约 0.5B | Llama 式 LM + flow | 1020 | 未测 | 258 万 | MIT |
| OmniVoice | 0.61B | Qwen3-0.6B，600+ 种语言 | — | 未测 | 421 万 | 待查 |
| CosyVoice3 / IndexTTS-2.5 | 0.5B / — | LLM + flow | — | 未测（推理代码只在 GitHub） | ModelScope 34 万 / 48 万 | — |

**文档 OCR**（公开：OmniDocBench v1.6 官方分，越高越好；实测：同一基准抽 60 页的整页文字相似度 / 8 路并发页每秒）

| 模型 | 参数 | 架构 | OmniDocBench | 实测 | 使用度 |
|---|---|---|---|---|---|
| PaddleOCR-VL-1.6 | 0.96B | NaViT + ERNIE-4.5 0.3B | 96.34 | 0.821 / 2.12 | PaddleOCR 9.3 万星 |
| MinerU2.5-Pro | 1.2B | Qwen2-VL | 95.75（榜单和它同一实验室） | 未测（要两段式流水线） | ModelScope 93 万 |
| GLM-OCR | 0.9–1.3B | CogViT + 小 GLM | 95.22 | 未测 | Ollama 940 万次拉取 |
| Unlimited-OCR（百度） | 3.3B | DeepSeek-OCR 架构 | 94.00 | 未测 | 565 万 |
| dots.ocr | 3B | — | 90.77 | 1.5 版没跑通：60 页里多数在重复同一段，换成模型卡的采样参数也一样，属于我们的部署问题，分数不作数 | 36 万 |
| DeepSeek-OCR-2 | 3.4B | DeepEncoder v2 + DeepSeek-3B-MoE | 90.25 | 0.792 / 1.08 | 24 万 |
| Chandra | 5.3B（v2） | v2 基于 Qwen3.5 VL | olmOCR-Bench 85.8（自报） | v1：0.851 / 0.32 | 134 万 |
| GOT-OCR-2.0 | 0.6B | — | — | 0.731 / 0.06（transformers 串行） | — |

实测排序和官方榜一致：PaddleOCR-VL 既准又快；Chandra 最准但慢 6 倍。

**语音对话（语音进、语音出）**：Qwen3-Omni-30B-A3B 复用 Qwen3 MoE，最容易；PersonaPlex-7B（NVIDIA，基于 Moshi）能全双工插话；Ming-3.0-audio-flash（128B MoE）在 Big Bench Audio 上 99.8，适合 256–512 GB 机器炫技。但 Artificial Analysis 的数据显示，要 Agent 会做事，「语音识别 → 我们已经适配的大模型 → 语音合成」串联仍然比端到端模型强。这也是把 Qwen3-ASR、Kokoro / Qwen3-TTS 放进 P0/P1 的原因。

## 架构族与适配成本

把候选的 config.json 逐一拉下来看，P0 和 P1 里的 15 个大模型只属于三套架构（语音和 OCR 小模型见上一节）。硬件团队按「一套架构一条线」排人，比按模型逐个排更省人。

![各模型 config.json（ModelScope，2026-11-19）· 显存档按 FP8 或原生精度能放下的最小一档](images/architecture-families.png)

*各模型 config.json（ModelScope，2026-11-19）· 显存档按 FP8 或原生精度能放下的最小一档*

- **Qwen3.5 混合**：我们已经有 Qwen3.6-35B 的 calbin，npu3 上还有 Qwen3.8-27B（带 MTP）的 calbin（未在 npu4 上验证），厂商栈测过 Qwen3.5-122B。同一族内只是层数、宽度、专家数不同，工作量主要在显存切分和多芯粒并行。
- **DeepSeek V4 式**：是唯一需要大量新算子的一族，但它是用量最大、Spark 最吃力的一族。GLM-5.3（glm_moe_dsa）和 Hy4-flash 都是 MLA + DSA 索引的变体；GLM-5.3-Flash 把一半层换成线性注意力，正好能复用 Qwen 一族的线性注意力算子。
- **滑窗 + 全注意力**：算子最常见，风险在 MXFP4 权重格式（gpt-oss）——若 NPU 不支持，要转成 INT4/FP8 并说明，博主会问是否和 Spark 同精度。

## 我们在 A100 上的实测

实测支持 P0 的排法：Qwen3.8-27B 是唯一全对的模型；已在 NPU 上跑的 Qwen3.6-35B 做对 29/32，而 A100 上解码快 3.5 倍（172 对 49 tok/s），是速度和能力最平衡的一个。gpt-oss 是博主比速度的标尺，不是能力的标尺——演示干活时不要用它。

![训练机 A100-80G 实测 · 2026-11-19 · scripts/hard_suite.py，每题自测过（初始文件不过、参考解通过）](images/hard-suite-pass.png)

*训练机 A100-80G 实测 · 2026-11-19 · scripts/hard_suite.py，每题自测过（初始文件不过、参考解通过）*

速度和工具调用（A100 上的数只用来比较模型之间的相对快慢，不能推到 NPU；FP8 权重在 A100 上走 W8A16 内核）：

| 模型 | 单路解码 tok/s | 8k 预填充 tok/s | 8 路总 tok/s | 工具调用（22 例） | 简单 Agent 题 |
|---|---|---|---|---|---|
| Qwen3.8-27B（FP8） | 49 | 3033 | 243 | 22/22 | 55/60 |
| Qwen3.6-35B-A3B（FP8） | 172 | 10518 | 722 | 21/22 | 30/30 |
| Gemma 4 31B（加载时转 FP8） | 40 | 2183 | 192 | 21/22 | 60/60 |
| Qwen3.6-27B（FP8） | 49 | 3017 | 243 | 22/22 | 27/30 |
| Gemma 4 26B-A4B | 131 | 6362 | 441 | 22/22 | 30/30 |
| Qwen3-Coder-30B-A3B（FP8） | 149 | 14372 | 708 | 21/22 | 28/30 |
| Nemotron 3.5 Lightning（转 FP8） | 217 | 13446 | 788 | 19/22 | 45/60 |
| gpt-oss-120b（MXFP4） | 164 | 8682 | 631 | 19/22 | 42/60 |
| GLM-4.7-Flash | 102 | 11373 | 326 | 22/22 | 17/30 |
| gpt-oss-20b（MXFP4） | 235 | 14372 | 956 | 19/22 | 18/30 |
| Devstral Small 2 | 59 | 3250 | 261 | 21/22 | 19/30 |
| Gemma 4 E4B | 112 | 17059 | 728 | 22/22 | 11/30 |

怎么读：

- **工具调用已经不区分模型**（19–22/22），区分度在多步任务。「简单 Agent 题」是第一轮的修 bug / 写测试 / CSV 报表，新加的模型每题跑了 2 遍（分母 60）。
- **难题里模型主要输在「没仔细读规格」**：把日志里的报错堆栈当成请求来数（README 明说不是）、金额用分不用元、重命名后忘了留弃用别名、金额 1.005 没有按「四舍五入到分」得 1.01。这些正是真实 Agent 工作里的失败方式。
- **稠密 27B 的代价**：Qwen3.8-27B 最准，但每题中位 28 秒，是 Qwen3.6-35B（13 秒）的两倍多。在拼带宽的 NPU 上差距只会更大，所以它和 MTP / 推测解码要一起交付。
- **没测到的**：DeepSeek V4、GLM-5.3、Qwen3.5-122B、Qwen3.8-Flash-Next 都放不进一张 80 GB 卡，它们的能力只能看「能力」一节的公开评分。用同一套难题在多卡机器上测它们，是下一步里最值得做的。

语音和 OCR 的实测在「语音和 OCR 小模型」一节的表里。原始结果在训练机 `/tmp/joey-bench/results/`，脚本在 `agent_computer/model-bench/scripts/`。

## 之前的测试够不够

不够。第一轮（11-17 到 11-19）覆盖的是 8 个 35B 以下的模型，用来选「日常跑什么」够了，用来定 CES 适配顺序有五个缺口：

| 缺口 | 影响 | 这次补了什么 |
|---|---|---|
| 漏了最新的模型 | Qwen3.8-27B（本地下载第一）、DeepSeek V4、GLM-5.3 都不在列表里 | 做了用量 / 能力 / 发布三方面调研；在 A100 上加测 Qwen3.8-27B、gpt-oss-120b、Gemma 4 31B、Nemotron 3.5 Lightning |
| Agent 题太简单 | 两个模型 30/30，分不出高低 | 新写 16 道难题（多文件、读规格、隐藏检查），每题 2 遍，跑 10 个模型 |
| 只测到 35B | CES 的卖点在 120B–550B，而一张 A100-80G 放不下 | 加了 gpt-oss-120b；更大的只能用公开独立评分（见「能力」） |
| 速度是 GPU 的 | A100 上的 tok/s 不能推到 NPU | 报告里只用它做模型之间的相对比较；NPU 数字用厂商栈 / dort / 11.80 的实测 |
| 只用了我们自己的 Runtime | 开发者用的是 OpenCode、pi、Claude Code，工具格式和系统提示长度不同 | **没补**：装 OpenCode 要从 GitHub 镜像下二进制，被安全规则拦下，需要你确认来源或自己装 |

还应该再深入比较的，按价值排：

1. **在更大的机器上测大模型**：DeepSeek V4-Flash、GLM-5.3-Flash、Qwen3.5-122B、Qwen3.8-Flash-Next 用同一套难题实测。办法是租 2–8 卡的 H100/H200（约一天），或者用 OpenRouter API 直接跑官方服务（便宜，但要把题目发到外部服务）。
2. **用 OpenCode / OpenClaw 跑同一套题**：确认工具调用解析和 30k+ 系统提示下模型还能用，这正是博主会做的。
3. **长上下文**：现在所有测试都在 32k 内；Agent 实际要 64k–128k，预填充速度是我们最有可能赢的数字，需要单独测。

## CES 演示：博主会拿什么和 Spark 比

博主的测法已经固定：llama.cpp `llama-bench` 的 pp2048 / tg32，空上下文和 32k 各测一次，预填充和解码分开报。解码上 Spark、Strix Halo、Mac 差不多（都卡在内存带宽），预填充 Spark 快 2–3 倍。下表是标尺模型的 Spark 公开数字和我们现在的数字。

| 模型 | Spark 解码 tok/s（公开） | 我们现在 | 判断 |
|---|---|---|---|
| Qwen3.6-35B-A3B | 66.9（Signal65）；NVFP4 76.7，加 MTP 约 108 | 厂商栈 50.6（1K）；npu4 calbin 约 56；11.80 上 jamesg 的服务约 143（11-18 我们实测：单路、贪心、32k 上下文） | 用 11.80 那套可以正面比；要把它的口径（单路、贪心、上下文长度）对齐 llama-bench |
| gpt-oss-120b | 58.7（llama.cpp）；两台 Spark 81 | 未适配 | P0：至少要 ≥ 60 才不输 |
| Qwen3.5-122B-A10B | 14–20（NVFP4），打补丁最高 51（未核实） | 厂商栈 21.4 | 已经不输，适合当「更大模型」的第一步 |
| Qwen3.6/3.8-27B 稠密 | 11.9；Mac M5 Ultra 42.6 | 厂商栈 7.7，dort 10.6 | **弱点**：稠密模型拼带宽，不要当主演示，只作「能跑」 |
| DeepSeek V4-Flash | 单台只能 Q2：18（2k）、13.8（64k） | 未适配 | 我们 256 GB 跑 FP8/原生精度：同速度也是质量碾压 |

**Spark 做不到、我们能赢的演示**（256–512 GB 一台机器）：

1. DeepSeek V4-Flash（284B，原生 167 GB）—— 单台 Spark 只能跑 Q2，Mac 512 GB 用 ds4 引擎约 27–37 tok/s；我们 256 GB 一台就能跑原生精度。OpenRouter 第一的 V4.1-Flash 原生约 510 GB，要压到约 3.5-bit 才进得了 512 GB，作为冲刺目标。
2. GLM-5.3-Flash FP8（328 GB）—— 独立 SWE-bench 92，Spark 至少要 3 台。
3. Qwen3.5-397B-A17B（约 214 GB 4-bit）—— Mac M3 Ultra 4k 上下文 33.8、32k 只有 18.5，而 Mac 在这类大模型上的预填充只有 120–235 tok/s。**长上下文下的预填充速度是最容易赢的数字**，Agent 场景每轮都要重新预填充几万 token。

现场演示最好是「同一个 Agent 任务、同一个工具（OpenCode 或 OpenClaw）、两台机器」，而不是只报 tok/s：大模型在我们这边做对、Spark 上的小模型或低精度模型做错，媒体一眼能看懂。对外数字要标「目标值 / 实测值」和量化精度。

**小模型能做的两个演示**（小模型不拼 tok/s，拼「全本地、不联网」）：

1. **全本地语音 Agent**：Qwen3-ASR（或 Parakeet）→ Qwen3.6-35B 干活 → Qwen3-TTS 克隆声音（Kokoro 兜底）。直接对标 NVIDIA 2026 CES 用 ElevenLabs 云端发声的机器人演示；Hugging Face 的开源语音栈默认也是「Parakeet → Qwen3.5-4B → Qwen3-TTS」，开发者一看就懂。
2. **文档 Agent**：PaddleOCR-VL 把一摞扫描件几秒内变成 Markdown，再由大模型问答。Spark 的官方教程（截至 10-23 的版本）里没有 OCR。

## 风险、未核实项和下一步

最大的风险不在选哪个模型，而在 DeepSeek V4 式算子（稀疏索引、Engram、超连接）能否在 12 月中前进自动编译工具——这决定了「Spark 做不到」的演示有没有。

- **稠密模型是弱点**：27B 稠密在我们这里 7.7–10.6 tok/s，Spark 11.9、Mac M5 Ultra 42.6。博主一定会测 Qwen3.8-27B，需要 MTP 或推测解码先补上。
- **MXFP4 / NVFP4**：gpt-oss 和大量下载量高的量化版是 FP4。NPU 若不支持，对外要写清「我们用 INT4/FP8」。
- **Qwen4 小模型**可能在 CES 前发布；沿用 qwen4_exp 的话，P1 的 Qwen3.8-Flash-Next 已经铺好路。
- **未核实**：Step 5 权重日期和许可、Hy4 许可、DeepSeek V4.1-Pro 传闻、Spark 上 122B 「打补丁到 51 tok/s」、Reddit 原帖（只拿到了镜像和摘要）。各方对 DeepSeek V4.1-Flash 参数量的说法不一（552B / HF 计 763B）。

下一步：

- [ ] 硬件团队确认自动编译工具支持哪些算子（线性注意力、MLA、DSA 索引、MXFP4、Mamba-2），对照本文的架构族重排工期
- [ ] 12 月给博主的样机：至少带 P0 里的 Qwen3.6-35B、Qwen3.8-27B、gpt-oss-120b、Qwen3.5-122B，并附 llama-bench 格式的自测数字
- [ ] 在多卡机器或 OpenRouter 上用同一套难题实测 DeepSeek V4-Flash 和 GLM-5.3-Flash
- [ ] 用 OpenCode 跑一遍同样的题

### 来源

- [OpenRouter 排行](https://openrouter.ai/rankings) · [OpenRouter 编程榜](https://openrouter.ai/collections/programming) · [OpenRouter 应用榜](https://openrouter.ai/apps)
- [Hugging Face 下载排行](https://huggingface.co/models?pipeline_tag=text-generation&sort=downloads) · [Ollama 热门](https://ollama.com/library?sort=popular) · [LM Studio](https://lmstudio.ai/models)
- [Vals.ai SWE-bench](https://www.vals.ai/benchmarks/swebench) · [Terminal-Bench 榜](https://www.tbench.ai/leaderboard) · [Artificial Analysis 开放模型](https://artificialanalysis.ai/models/open-source)
- 模型卡：[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [DeepSeek V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) · [Hy4-flash](https://huggingface.co/tencent/Hy4-flash) · [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
- Spark 对比：[NVIDIA DGX Spark playbooks](https://github.com/NVIDIA/dgx-spark-playbooks) · [llama.cpp Spark 基准](https://github.com/ggml-org/llama.cpp/blob/master/benches/dgx-spark/dgx-spark.md) · [Signal65 Spark vs Halo](https://signal65.com/research/ai/amd-ryzen-ai-halo-first-look/) · [LMSYS gpt-oss on Spark](https://lmsys.org/blog/2025-11-03-gpt-oss-on-nvidia-dgx-spark) · [NetworkChuck M5 Ultra 数据](https://thenetworkchuck.github.io/mac-studio-m5-ultra-local-ai/) · [antirez ds4 性能](https://github.com/antirez/ds4/blob/main/docs/PERFORMANCE.md)
- 社区：[本地 Agent 工具排行](https://llmconfigurator.com/en/blog/best-agent-harness-for-local-llms) · [HN 本地编码模型讨论统计](https://tomtunguz.com/local-coding-models) · [GB10 128 GB Agent 实测](https://github.com/DG1001/local-agentic-coding-128gb) · [Qwen4-Max 闭源发布](https://thenextweb.com/news/alibaba-launches-qwen4-max-flagship-ai-model-without-open-weights)
- 内部：NPU 速度取自陈凤 10-13 报告（厂商栈 SDK 3.5.0）、jw238 的 dort 数据、11-18 在 11.80 上的实测；目标态口径取自 10-31 的对比约定。

- 语音 / OCR：[Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) · [Artificial Analysis TTS 竞技场](https://artificialanalysis.ai/text-to-speech/leaderboard) · [Artificial Analysis 语音对话](https://artificialanalysis.ai/speech-to-speech) · [OmniDocBench](https://github.com/opendatalab/OmniDocBench) · [olmOCR-Bench](https://github.com/allenai/olmocr) · [HF speech-to-speech](https://github.com/huggingface/speech-to-speech) · [NVIDIA Reachy Mini CES 2026](https://huggingface.co/blog/nvidia-reachy-mini) · [Ollama OCR 模型](https://ollama.com/search?q=ocr)

注：网页数字由调研代理抓取整理，我没有逐页复核；确定工期前请先点开对应模型卡确认参数量和许可。
