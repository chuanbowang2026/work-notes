# 给 AI 编码助手的约定

> 本文件入库、所有人共用；各自本机的 CLAUDE.md 不入库。用 Claude Code 的话，在本机 CLAUDE.md 里加一行 `@AGENTS.md` 引用本文件。

安装、构建与测试见 [README.md](README.md)；提交说明用 conventional commits（`type(scope): 说明`，中文，写为什么），末尾一行署名。本文件只补一条。

## 提交说明里加一行 `Feature:`（QA 的 feature 级汇总用）

QA 每天 10 点汇总前一天的 feature，要说清「整条链往前走了哪几步」，要把分散在 dopeadapter / torch-dope / triton-dope / vllm-dope 几个仓库、多天的提交归到
同一件事上。本仓库直推 main、没有 PR，汇总脚本只能靠提交说明里的这一行归类。

写法：正文末尾、署名之前，加一行

```
Feature: <这件事的名字>
```

- 名字用人话，2～8 个字；同一件事的所有提交写同一个名字，**跨仓库也用同一个**（如 `Feature: 图录放整条链`、`Feature: 真板判卷`、
  `Feature: 权重预打包`）。开一件新事时起一个名字，之后沿用，不要换说法。
- 一次提交只做一件事就写一行；确实同时改了两件事，写两行 `Feature:`。
- 小修（笔误、格式、依赖升版、NFC）可以不写，汇总会把它们列在「未归属」里。
- 「怎么验的：」行照旧写；`Feature:` 行只给 QA 的汇总脚本看，不影响 CI、不拦推送。

示例：

```
feat(graph): 解码整图把 compute_logits 一并录进去

……为什么这么改……

怎么验的：假后端全栈驱动，logits 逐位一致。

Feature: 图录放整条链

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
```
