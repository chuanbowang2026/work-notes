---
name: vllm-dope-doc
description: vLLM（dopame）安装与使用说明文档的位置，及其对 llama-dope 的参照价值
metadata:
  type: reference
---

`/Users/tremblewang/Code/work/docs/vLLM（dopame）安装与使用说明.md`：自研 vLLM 的内网安装（gitea pypi 源
`http://gitea.dopamine/api/packages/inference/pypi/simple`，钉 `vllm==0.32.0+dopame`）、启动参数、`dort calbin run`
跑 calbin 的用法。

对 llama-dope 的价值：**`--additional-config` 的选项表基本就是自研栈的优化清单**，可直接当路线参照——
- `prepack: linear`（线性层权重预打包，文档称「Qwen3-8B 解码约快一倍」）→ 对应我们的 NPU_PACKED，已做
- `graph: decode`（解码步录整图重放）→ 已做
- `fusion: [rmsnorm, rotary, silu_and_mul]` → 我们只融了 RMS_NORM+MUL，rotary 和 silu_and_mul 还没
- `placement: tp, placement_chips: 2`（板内两芯粒张量并行）→ **我们完全没碰**，而他们「板上已判卷合格」的正是
  Qwen3-8B bf16 两芯粒；这是带宽翻倍的潜在空间
- `coverage_report`（结束时写哪些算子在设备上、哪些回退 CPU）→ 值得给 llama-dope 也做一个

另：`dort device` 可看板子占用、`dort device reprobe -i <卡号> --yes` 复位卡死的板（约 100 秒），但 ks1-vm
上没装 dort 命令，查占用见 [[ks1-board-lock]]。calbin 下载见 [[calbin-public-catalog]]。
