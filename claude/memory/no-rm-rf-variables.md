---
name: no-rm-rf-variables
description: "本机 shell 是 zsh，2026-11-18 一个会话用 `set -- $R` + `rm -rf \"$Code/$2\"` 把整个 ~/Code 删了；~/Code 没有任何备份"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 2c2c621c-5e74-408e-aa4a-b13ead2a9ff8
  modified: 2026-11-18T03:22:23.286Z
---

**禁止对含变量的路径做 `rm -rf`**；删除前先 `ls` 确认目标，路径写成字面量。本机 Bash 工具跑的是 **zsh**：`$var` 不按空格拆分，`for x in "a b"; set -- $x` 之后 `$2` 是空的（2026-11-18 11:00 另一会话就是这样 `rm -rf /Users/tremblewang/Code/`，整个目录丢失）。需要拆分就显式 `bash -c` 或用 `read -r a b`。

**Why:** ~/Code 下没有 Time Machine、快照，`rm -rf` 不进废纸篓；只有推到 Gitea 的和 `~/.claude/file-history`、会话记录里的快照能找回。恢复经过与缺失清单见 `~/Code/恢复记录-2026-11-18.md`。

**How to apply:** 任何删除先列目标再删；重建目录用 `mkdir -p` 而不是先删后建；重要的本地成果（llama-dope 提交、agentSkill、knowledgebase、work 文档）建议尽早推 Gitea。相关：[[llama-npu-workspace]]、[[no-ai-attribution]]
