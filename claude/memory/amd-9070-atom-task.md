---
name: amd-9070-atom-task
description: 11-26 新支线：用户手上两张 AMD RX 9070（RDNA4 gfx1201，各 16 GB），目标是让 ROCm/ATOM 适配模型；调研结论与选型
metadata:
  node_type: memory
  type: project
  originSessionId: 07cf217e-cd12-4ac4-95da-bf50896e24b2
  modified: 2026-11-26T09:45:40.134Z
---

2026-11-26 用户说手上有两张 AMD RX 9070，目的是「让 rocm/atom 适配模型」，先让我看哪些模型值得做（只调研，没动手）。

- ATOM = ROCm/ATOM（AiTer Optimized Model，nano-vllm 衍生、基于 AITER 的推理引擎，MIT），主打 MI300/MI355。
- RDNA4（gfx1201）是 2026-06 起的**实验性**支持（路线图 #989，PoC @carlushuang）：全 Triton 路径（AITER 预编 HIP .so 只有 gfx94x/95x）。
  只有 Qwen3-8B-FP8（RX 9070 XT 单卡约 53 token/s，屋顶 86）和 Ministral-3-8B 两个配方。
  已知不行：tl.dot(fp8,fp8)、FP8 KV、滑窗、TP=2（主机 IOMMU / RCCL）、BF16 tgemm 段错误；MoE / MLA / MXFP4 在 RDNA4 上没人做过。
  issue #867：README 例子（Qwen3-0.6B）在 gfx1201 上崩（fp8 KV 的 finfo、rmsnorm_quant 段错误），未修。
- 我给的选型：先复现 Qwen3-8B-FP8 并修 #867 → 打通 TP=2 → GPT-OSS-20B（单卡放得下，MoE+MXFP4+滑窗+sink）→ Qwen3-30B-A3B / Qwen3.6-35B-A3B（TP2，4 bit）→ Moonlight-16B-A3B（DeepSeekV3 结构的小模型，练 MLA）。
- 是否往上游 ROCm/ATOM 提 PR、作者署名等还没问。

**Why:** 与 KS1 主线无关的支线；Qwen3.6-35B 在公司 CES Modelzoo 也有数，可横向对比。
**How to apply:** 用户问到 AMD / ATOM / 9070 时从这里接；动手前确认机器、ROCm 版本、是否上游提 PR。
