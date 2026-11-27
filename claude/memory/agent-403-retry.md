---
name: agent-403-retry
description: 后台 agent 报 API 403 authentication_failed 时直接 SendMessage 续跑重试，不用让用户 /login
metadata:
  node_type: memory
  type: feedback
  originSessionId: 2c2c621c-5e74-408e-aa4a-b13ead2a9ff8
  modified: 2026-11-25T11:56:44.026Z
---

后台 agent 因「API Error: 403 Request not allowed (authentication_failed)」中断时，直接用 SendMessage 让它从断点继续，失败就多试几次；不要先叫用户 /login。

**Why:** 2026-11-25 用户说这个 403 基本只是没命中，多尝试就可以了。

**How to apply:** 收到 403 失败通知 → 立刻 SendMessage 续跑（注明中断处、遵守原硬规矩），简短告知用户已续上即可。相关：[[qwen397b-vllm-dope-task]]
