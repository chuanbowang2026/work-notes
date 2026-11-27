---
name: editable-diagram
description: 给 HTML 图/说明页加一个「编辑面板」，让用户在浏览器里直接改字体、字号、颜色和文字，改完下载成新文件。用户要画图、流程图、架构图、讲解页，或者说想自己上手改样式/文字时使用；给这个用户做的图默认就带上。
---

# 可编辑的 HTML 图（编辑面板）

用户（Tremble）希望拿到图之后能**自己直接改**：换字体、调字号、改颜色、改文字，而不是每次都回来让我改。
做法：图照常写成一个自包含的 HTML（内联 SVG + 页面 CSS），在页面末尾粘上本目录的 `editor-panel.html`，
再写一段该页的 `#ed-config`。右下角出现「编辑」按钮，打开就是面板。

参考实现：`~/Code/work/vllm/doc/大模型推理流程.html`（LLM 推理流程图，2026-11-23）。

## 页面要满足的约定（面板靠它们工作）

1. **所有可调的东西都是 `:root` 上的 CSS 变量**，组件只通过变量取值：
   - 字体：`--font-body`、`--font-display`（可选 `--font-mono`）；标题、图标题等用 `var(--font-display)`。
   - 颜色：每个有含义的颜色一个变量（如 `--prefill`、`--decode`、`--ink`、`--muted`、`--bg`），**值写成 6 位 hex**（颜色选择器只认 hex）。
   - 字号倍数：`--page-scale: 1`（网页正文，`body { font-size: calc(15px * var(--page-scale)) }`）和
     `--svg-scale: 1`（图里文字，如 `.t { font-size: calc(13px * var(--svg-scale)) }`）。
2. **SVG 里的文字不写内联 `font-size` / `fill` / `font-family`**，一律用 class，由页面 CSS 按变量着色、定字号。
   否则面板改不动它们。每个文字是一个独立的 `<text>`（不要拆成多个 `<tspan>`），点了才好整体改。
3. 亮色/暗色主题照常用 `@media (prefers-color-scheme: dark)` 重定义变量；面板改颜色是写到 `<html style>` 上，
   亮暗两种主题同时生效（面板里已注明）。

## 怎么加

1. 把 `editor-panel.html` 的全部内容原样粘到页面最末尾（`</main>` 之后）。
2. 在它前面加该页的配置（JSON，没写的项用缺省）：

```html
<script type="application/json" id="ed-config">
{
  "fontVars":  [["--font-body", "正文字体"], ["--font-display", "标题字体"], ["--font-mono", "等宽字体"]],
  "scaleVars": [["--svg-scale", "图里文字", 0.7, 1.6], ["--page-scale", "网页文字", 0.8, 1.4]],
  "colorVars": [["--prefill", "Prefill"], ["--decode", "Decode"], ["--ink", "文字"], ["--bg", "背景"]],
  "textSelector": "h1, h2, h3, p, figcaption, td, th"
}
</script>
```

   - `scaleVars` 每项是 `[变量, 标签, 最小倍数, 最大倍数]`。
   - `textSelector` 是「点击直接改文字」时设成 `contenteditable` 的网页元素；SVG 的 `<text>` 总是可点。
   - 字体列表缺省带了 IBM Plex Sans、Inter、Roboto、Source Sans 3、Lato、Space Grotesk、Noto Sans SC、Noto Serif SC、
     Merriweather、JetBrains Mono 和「系统默认」；选中时才从 Google Fonts 加载。要加别的字体在配置里写 `"fonts": [["名字","google"], ...]`。
3. 用 node 检查一下脚本和 JSON 能解析（`new Function(脚本)`、`JSON.parse(配置)`），然后告诉用户用浏览器**直接打开本地文件**。

## 面板能做什么 / 不能做什么

- 能：换各处字体、拖滑块调图里和网页的字号、改每个命名颜色、打开「点击文字直接修改」后改网页文字和图里文字
  （图里的文字弹出一个输入框，回车确认、Esc 取消）、「下载修改后的 HTML」保存成新文件（带着面板，下次还能接着改）、撤销全部样式修改。
- **局部文字**（11-23 用户要求加的）：拖选一段文字（网页里或图里同一个 `<text>` 内），只给这一段加粗 / 斜体 / 下划线 / 放大缩小 /
  改颜色 / 换字体，或「清除选中部分的格式」。网页里包 `<span data-ed-span style=…>`，图里包 `<tspan data-ed-span style=…>`（颜色用 `fill`）。
  图里整段替换（点文字弹输入框）会去掉这段里的局部样式；在拖选时不会弹输入框。
- **隐藏编辑按钮**（11-23 用户要求加的）：面板「显示」里点「隐藏编辑按钮」，截图、演示时页面上什么都不留；
  按 `Ctrl+Shift+E`（Mac `⌘+Shift+E`）或双击右下角恢复。
- 保存方式是**下载新文件**：页面里的改动不会自动写回原文件，刷新就没了。提醒用户改完先下载、再用新文件替换原文件。
- **只在本地打开文件时能下载**。发布成 claude.ai 的 Artifact 后，沙箱会拦下载；那种场景改用 Artifact 自带的保存能力，或者只给本地文件。
- 不能拖动框和箭头的位置（要挪位置就回来让我改坐标，或改用 draw.io）。

## 写给自己的检查清单

- [ ] SVG 文字全用 class，没有内联字号/颜色；每段文字一个 `<text>`。
- [ ] 所有颜色变量是 6 位 hex，`:root` 里都有首次定义。
- [ ] 字号都走 `calc(Npx * var(--svg-scale|--page-scale))`。
- [ ] 文字不重叠（改字号放大到 1.3 倍时也大致不撞，标签离箭头/框留够空）。
- [ ] 粘了 `editor-panel.html` + 写了 `#ed-config`，脚本与 JSON 能解析。
- [ ] 本地直接打开时没有 Artifact 骨架里的 `[hidden]{display:none!important}`：任何写了 `display:` 的元素，
      要靠 `hidden` 属性隐藏就得补一条 `X[hidden]{display:none!important}`（11-23 面板因 `display:grid` 隐藏不掉，已在面板里补上）。
