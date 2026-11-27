# work-notes（私有）

2026-11-27 换电脑时的交接：工作笔记、Claude 技能与记忆、未推到公司 Gitea 的分支（git bundle）。**私有仓库，含公司内部资料，不要改成公开。**

本仓库的目录对应关系：`notes/` = 原 `~/Code` 下的文档（交接包里的 `docs/code-docs.tar.gz`）；`q397-scripts/` = `docs/q397-scripts.tar.gz`；`claude/` = `claude-规则技能记忆.tar.gz`；`git-bundles/` 同名。对话记录不在这里（含明文密码，走邮件）。

以下是原交接说明：

## 交接说明

## 包里有什么

| 文件 | 内容 |
|---|---|
| `git-bundles/*.bundle` | 本机有、Gitea 上没有的 git 提交：dopekern 23 个分支、torch-dope 16 个、vllm-dope 6 个、docc 1 个、rust 1 个（明细见 `MANIFEST-git.txt`） |
| `git-bundles/vllm-ascend-ref-未提交改动.patch` | vllm-ascend `feat/triton-mxfp-k-scale-scatter` 分支上 5 个没提交的文件 |
| `docs/code-docs.tar.gz` | `~/Code` 下不是 git 的文档：work/vllm/doc、work/Task、work/docs、work/AIinfra、knowledgebase、personal、vllm-ascend-work 的文档与脚本 |
| `docs/q397-scripts.tar.gz` | 397B 临时目录 `.q397` 里的脚本、补丁、bundle、状态说明（99 GB 的构建产物、venv、日志没带，可重建） |
| `claude-规则技能记忆.tar.gz` | 全局 CLAUDE.md、4 个技能（agentSkill）、记忆（memory）、settings.json、ssh 的 config（不含私钥） |
| `claude-对话记录.tar.gz`（另发） | 全部 Claude 对话原文（81 MB）；**里面有明文密码**（技能原文被载入过），见下 |

**不在包里、要在新电脑上重新弄的**：
- SSH 私钥 `~/.ssh/id_ed25519`：新电脑生成新 key，把公钥加到 Gitea、ks1-vm、npu3、npu5。
- Gitea 令牌 `~/.config/dopamine/gitea.token`：在 Gitea 上新建一个，旧的建议作废。
- 技能里的密码已换成 `<Gitea密码>`、`<ks1-vm密码>` 占位符，恢复后自己填回。

**服务器上的东西不受影响**：ks1-vm、npu3、npu5 上的工作区都还在（npu3 的 `/tmp` 是 tmpfs，重启会丢，GLM-OCR 与 Qwen3-TTS 的脚本已备份到 ks1-vm 的 `npu3-files/`）。
已推到 Gitea 的：vllm-dope `tremble_glmocr`、`tremble_qwen3tts`；llama-dope 按本机记录已全部推过；vllm-ascend 的分支在 GitHub 的 fork 上。

## 新电脑上怎么恢复

### 1. Claude 的规则、技能、记忆
```bash
mkdir -p ~/Code ~/.claude/projects/-Users-<新用户名>-Code
cp -R claude/agentSkill ~/Code/agentSkill
ln -s ~/Code/agentSkill/skills ~/.claude/skills
cp claude/home-CLAUDE.md ~/.claude/CLAUDE.md   # 内容是一行 @/Users/tremblewang/Code/agentSkill/CLAUDE.md，用户名变了要改路径
cp -R claude/memory ~/.claude/projects/-Users-<新用户名>-Code/memory
cp claude/ssh-config ~/.ssh/config
```
记忆目录名由工作目录路径决定（`/Users/<用户名>/Code` → `-Users-<用户名>-Code`），用户名不同就按新名字建。

### 2. 文档
```bash
cp -R notes/. ~/Code/
mkdir -p ~/Code/work/vllm/.q397 && cp -R q397-scripts/. ~/Code/work/vllm/.q397/
```

### 3. git 分支（以 dopekern 为例，其余同理）
```bash
cd ~/Code/work/vllm
git clone http://gitea.dopamine/inference/dopekern.git
cd dopekern
git fetch /path/to/dopekern.bundle 'refs/heads/*:refs/heads/*'
git branch | grep tremble_      # 23 个分支都回来了
```
bundle 只带 Gitea 上没有的提交，所以必须先 clone 再 fetch。仓库地址：
dopekern、torch-dope、vllm-dope 在 `inference/`，docc 在 `calculet/`，rust 在 `complier/`。

vllm-ascend：从 GitHub fork clone 后切到 `feat/triton-mxfp-k-scale-scatter`，`git apply vllm-ascend-ref-未提交改动.patch`。

### 4. 对话记录（可选）
解到 `~/.claude/projects/` 下，目录名改成新用户名对应的名字，`claude --resume` 就能看到旧会话。只是留档的话，不解也行。

## Gitea 恢复后要推的
交机前 Gitea 在 502，没推成。恢复后在旧电脑（或用 bundle 在新电脑）上推这些分支，推之前和用户确认：
- inference/dopekern：23 个 `tremble_*`
- inference/torch-dope：16 个 `tremble_*`
- inference/vllm-dope：`tremble_perfM2`、`tremble_perfM3`、`tremble_perfQ`（其余 3 个已在远端某分支里）
- calculet/docc：`tremble_f32_neg_abs`
- complier/rust：`tremble_cvx_if_loops`
