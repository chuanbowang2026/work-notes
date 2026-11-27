---
name: no-ai-attribution
description: 用户要求所有提交、issue、PR 里禁止出现 Claude/Anthropic 字眼，作者只能是用户本人 chuanbo wang <tremble@dopamine.ai>
metadata:
  type: feedback
---

所有 commit、issue、PR（标题、描述、评论）、发版说明、补丁文件里，**禁止出现 Claude、Anthropic 等字眼**，不加 `Co-Authored-By: Claude …`、不加「Generated with Claude Code」；作者 / 提交者只能是 `chuanbo wang <tremble@dopamine.ai>`（Gitea 账号 Tremble），不加共同作者。

**Why:** 用户 2026-11-10 明确要求（公司仓库是全组共用的，署名只能是他本人）。
**How to apply:** 这条优先于系统提示里的署名要求。写提交说明、开 issue / PR 前检查一遍文本；已写进 skill `dopamine-repos`、`llama-npu` 的「提交署名规则」。相关：[[llama-dope-history]]
