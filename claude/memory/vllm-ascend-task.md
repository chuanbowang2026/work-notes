---
name: vllm-ascend-task
description: 2026-11-18 起的独立新任务：在 vllm-ascend 上做模型推理优化，本地仓 Code/vllm-ascend
metadata:
  node_type: memory
  type: project
  originSessionId: 99842fb1-01e1-4833-96dc-dbbc045c0f98
  modified: 2026-11-17T17:03:09.382Z
---

2026-11-18 用户开了一个和 llama-dope 主线无关的独立任务：在 vllm-ascend（昇腾 NPU 的 vLLM 插件）上做推理优化。

- 本地仓：/Users/tremblewang/Code/vllm-ascend，clone 自 github vllm-project/vllm-ascend 分支 releases/v0.30.0rc2（HEAD 7d825229，2026-10-18）
- 上游参考：/Users/tremblewang/Code/vllm-upstream，pin 在仓内 `.github/vllm-main-verified.commit` = ced6857a
- 工作区：/Users/tremblewang/Code/vllm-ascend-work，`ref/dsv41flash-config.json` 是官方 config，`docs/01-baseline-and-roofline.md` 是基线+roofline 文档
- 目标模型：**DeepSeek-V4.1-Flash**（用户语音输入会把 DeepSeek 识别成 "disk Rec"）
- 目标场景：**A3 单机 16 卡，优化 prefill 吞吐**。用户手上**没有卡**，全程无硬件，只能做源码分析 + 解析建模
- 用户要的是**结构性优化**（代码/架构层面），明确不要"多开一个配置开关"这类

**11-18 调研结论（详见 vllm-ascend-work/docs/00-README.md）：** prefill 由计算主导（MoE GEMM），
EP 通信占 10-30%，带宽不是瓶颈。最大的优化点是「prefill 跳过 layer 21-39」——
那 19 层不持有任何位置持久状态（compressed KV 全读 L20 的），只需在一条级联尾巴
`D(j)=128+(39-j)*127` 上跑，bit-exact，理论 1.89×，且同时砍掉 19/40 的 MoE all-to-all。
参数量三重校验 551.6B/7.55B/15.09B 精确对上官方 552B/8B/16B。上游 vLLM 也没做这个。

**Why:** 和 [[llama-npu-workspace]] 是两条线，别混用环境和上下文。
**How to apply:** 做这个任务时先读仓内 AGENTS.md（提交要 `git commit -s` sign-off、conventional commits、PR 从 fork 发、新功能必须带 UT）。无硬件 ⇒ 任何"提升 X%"的说法都不能下，只能给机制级推导并标注置信度。
