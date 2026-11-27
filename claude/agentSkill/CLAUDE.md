# 通用背景知识

## 我的主线任务（2026-11-09 起）

@/Users/tremblewang/Code/agentSkill/skills/dopamine-infra/Target.md

- 用户：王传波（Tremble），负责 KS1 NPU 的 C 方向开发；公司仓库和服务器的信息见 skill `dopamine-infra`、`dopamine-repos`；主线任务 llama-dope（llama.cpp 的 KS1 后端，走和同事 vllm-dope 一样的自研逐算子路线）的设计、进度和环境见 skill `llama-npu`（做这个任务前先读）

## 改代码的协作规则（2026-11-09）

- 所有相关仓库都**可以改**（包括同事的 vllm-dope、dopeadapter、calBLAS、tritonpass、mlirpass 等）
- **有 push 权限的仓库**：直接改，**发布新版本**
- **没有 push 权限的仓库**：在本地积累 patch，然后**提 PR**，由负责人合并
- 当前权限见 skill `dopamine-repos` 的「权限」一节；动手前先读该仓的 AGENTS.md，push、发版这类对外操作仍要先和用户确认
