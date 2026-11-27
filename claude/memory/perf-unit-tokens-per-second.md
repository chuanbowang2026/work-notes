---
name: perf-unit-tokens-per-second
description: 性能口径与术语：一律用 token/s（不用 ms/token），阶段名用 prefill / decode（不用中文译名）
metadata:
  node_type: memory
  type: feedback
  originSessionId: 151ea686-00ee-4421-b353-f660940a4f8b
  modified: 2026-11-10T11:37:14.037Z
---

汇报材料、文档、对话里谈推理性能时的固定口径。用户 2026-11-10 两次指出（单位那次此前也说过但没存进记忆，导致重犯）。

## 单位：token/s

**一律用 token/s（每秒多少 token），不要写 ms/token（每个 token 多少毫秒）。**

- 换算 `token/s = 1000 / (ms per token)`，但**不要自己换算**：llama.cpp 日志本身两个都打印
  （`... ms per token, N tokens per second`），**直接取它的 tokens per second 那一项**。
- 例外是**不表示速率的量**：加载耗时（秒）、每作业固定开销（µs）、一步之内的耗时分解（ms）、跨芯粒传输耗时（ms）
  —— 这些保持原单位，但要标清楚是耗时分解而不是性能指标。

**Why:** token/s 是行业通行口径，和同事的 vllm-dope、厂商 calBLAS 的数字能直接对比；ms/token 还要读者自己换算，
而且数值越小越好、方向和直觉相反。

## 术语：用英文标准词

**推理两个阶段一律写 `prefill` 和 `decode`，不要用「预填充」「解码」这类中文译名。**

**Why:** 这是行业标准术语，和 llama.cpp 日志、vllm-dope 的选项、同事之间的口头交流都对得上；中文译名反而要读者回译。

同理，其他已成惯例的英文术语（KV cache、GGUF、kernel、token）也直接用原词，不必翻译。

相关进度见 [[llama-npu-workspace]]。
