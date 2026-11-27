---
name: diagrams-editable
description: 给用户画图/做讲解页时默认带「编辑面板」，让他自己在浏览器里改字体、字号、颜色和文字（skill editable-diagram）
metadata:
  node_type: memory
  type: feedback
  originSessionId: 2c2c621c-5e74-408e-aa4a-b13ead2a9ff8
  modified: 2026-11-23T10:55:01.932Z
---

给用户画图（流程图、架构图、讲解页）时，默认做成自包含 HTML 并带上编辑面板：按 skill `editable-diagram`
（`~/.claude/skills/editable-diagram/`：`SKILL.md` 讲页面约定，`editor-panel.html` 是要原样粘进去的面板）。

**Why:** 2026-11-23 用户说「希望可以直接上手修改字体等等信息」，选了「网页里加编辑面板」，并要求写成 skill/memory 以后照做。
同一次里用户又要求加了「隐藏编辑按钮」和「拖选局部文字单独改样式」（已做进 skill 的 editor-panel.html）。还要求：通用的图不要写具体模型层和参数；图里文字不能重叠；不要编号红点；按用户要的语言（那次要英文）写图。

**How to apply:** 新图一开始就按 skill 的约定写（变量化的字体/颜色/字号、SVG 文字只用 class），交付时告诉用户「用浏览器打开本地文件，右下角『编辑』，改完点下载」。
发布成 Artifact 时下载会被沙箱拦，要说明。相关：[[reply-in-chinese]]
