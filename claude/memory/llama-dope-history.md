---
name: llama-dope-history
description: llama-dope（llama.cpp 的 KS1 NPU 后端）从零引入的经过：路线选择、设计决策、M0/M2、建仓，以及实际做法与设计的偏差（截至 2026-11-09）
metadata:
  node_type: memory
  type: project
  originSessionId: c3b1d8d8-5f93-488a-a5a2-5cb3822d4d70
  modified: 2026-11-09T05:05:50.255Z
---

llama-dope 从零到 2026-11-09 的经过（用户要求记在 memory 里）。工作区与仓库位置见 [[llama-npu-workspace]]。

1. **起点与路线（2026-11-09）**：主线从 C 方向（triton-dope 编译覆盖面）切到 Target.md：给 llama.cpp 写 KS1 NPU 后端，加载标准 GGUF，保留 llama-cli/server，可在 NPU/CPU 间切换。两条路：厂商 cal-llama（CalRT 跑离线编译的整模型 calbin，GGUF 只提供词表）vs 自研逐算子路线（同 vllm-dope：ggml 后端 -> dopeadapter -> Triton/calcc/docc kernel）。**用户选了自研逐算子路线**，命名 llama-dope，厂商方案只做性能对标。目标模型由用户定为 **Qwen3-8B**（自研栈验证最充分），开发用 0.6B。CPU 基线显示板上现有方案 decode（约 200 ms/token）比本机 CPU（Qwen3-8B Q8_0 约 135 ms）还慢。
2. **设计三个关键决策**（DESIGN.md）：①设备入口先用「方案 B」内嵌 CPython 调 eager.open("dort") 取 dope_api C 函数表（原生 C 的 libdort 没权限），以后只换取表代码；②板上无 f16、矩阵乘只有 bf16xbf16->f32，KV 用 bf16，精度按 PPL 差 + 逐 token 一致率衡量；③每作业约 100 µs 固定开销，最终靠图录放/成链/融合。里程碑 M0 打通 -> M1 真板 -> M2 BF16 跑通 -> M3 量化 -> M4 性能 -> M5 扩展。
3. **M0（之前的会话）**：建 ggml/src/ggml-npu 四件套，上游只改 3 个文件注册后端；triton-dope AOT 编 ADD kernel。原计划先 fake 后端，实际直接上真板（M1 并入 M0），ADD 16/16 通过；暴露三条规则：64 B 对齐、指针不重叠、发射开销大。
4. **M2（2026-11-09 本会话）**：补齐 Qwen3 算子（RMS_NORM、MUL、ROPE、SWIGLU、GET_ROWS、SET_ROWS、CPY、MUL_MAT bf16、FLASH_ATTN_EXT），试错摸清编译链/守卫规则（行距实参含 ne0 x 元素字节须为 64 的倍数等）。Qwen3-0.6B BF16 在 NPU 端到端生成，短提示贪心解码与 CPU 逐 token 一致；decode 549 ms/token，MUL_MAT 占 83%。
5. **建仓（2026-11-09，用户同意「本地先建仓」）**：本机 llama.cpp 完整 fork，分支 llama-dope，提交 479fb8b88；未推 Gitea（建议 inference/llama-dope，待用户定）。

6. **M3/M4 第一轮（2026-11-09 晚，用户说「开始做 M3 和 M4」）**：照 FlagGems mm_packed 做打包权重 + 设备图录放 + FA 大分块，0.6B decode 549 -> 82.6 ms；Qwen3-8B Q8_0/Q4_K_M 首次在 NPU 跑通（约 360 ms/token，CPU 135/82）。量化权重目前是加载时反量化成 bf16，因为工具链不支持 int8 加宽（在线反量化只有 7.9 GB/s）。改动未提交。

**与设计的偏差**：kernel 没用 calBLAS（缺 matmul/rms_norm），全用 Triton + triton-dope；未对齐视图直接拒给 CPU，没做「对齐基址 + 偏移」；M2 只跑通 0.6B，8B 和 PPL 对比未做；M3 量化、M4 图录放未开始。

**Why:** 用户要求把「llama-dope 怎么从零引入」记在 memory 里，作为项目来龙去脉的依据。
**How to apply:** 用户问项目由来、为什么这样选路线、当前和设计的差距时，以此为准；细节规则和进度以 skill `llama-npu` 为准。
