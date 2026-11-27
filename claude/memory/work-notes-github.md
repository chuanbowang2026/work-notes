---
name: work-notes-github
description: 11-27 换电脑：笔记、技能、记忆、未推分支 bundle 放在个人 GitHub 私有仓库 chuanbowang2026/work-notes；交接包与恢复步骤
metadata:
  node_type: memory
  type: reference
  originSessionId: 07cf217e-cd12-4ac4-95da-bf50896e24b2
  modified: 2026-11-27T04:38:50.241Z
---

2026-11-27 用户要换电脑（本地代码和对话都会没），公司 Gitea 当时 502 推不了。

- **私有仓库** https://github.com/chuanbowang2026/work-notes（用户选了笔记加代码 bundle 都放，明确知道公司代码放个人账号的风险）：
  `notes/`（原 ~/Code 下文档）、`q397-scripts/`（397B 临时目录里的脚本补丁）、`claude/`（agentSkill、memory、CLAUDE.md、settings、ssh config）、
  `git-bundles/`（dopekern 23、torch-dope 16、vllm-dope 3、docc 1、rust 1 个 tremble_* 分支 + vllm-ascend 未提交补丁）。README 有恢复步骤。
  明文密码（技能里的 Gitea / ks1-vm 密码、.q397/tc-setup.sh）已换成占位符。**不能改成公开。**
- 邮件版放在旧电脑 `~/Downloads/换电脑交接-20261127/`（邮件 1 交接包 19 MB；对话记录 4 个 20 MB 分卷，含明文密码，用户自定发不发）。
- 打包脚本 `/tmp/handover-tools/make_handover.sh`（旧电脑上）。
- 待办：Gitea 恢复后把上面那些分支推回公司仓库（推前问用户）。

用户的个人 GitHub 账号是 chuanbowang2026（gh 已登录，有 repo 权限）；其余公开仓库是 vllm、vllm-ascend、aiter 等 fork。
