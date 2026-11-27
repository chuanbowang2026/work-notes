---
name: dopamine-infra
description: 公司内网基础设施信息：Gitea 代码仓库（gitea.dopamine）的地址、SSH 配置和账号，以及KS1 开发服务器 ks1-vm（带 NPU 板）的连接方式、硬件、存储和工作区。涉及 clone/push 代码、访问 Gitea、SSH 登录 ks1-vm 时使用。
---

> ⚠ **重建版（2026-11-18）**：原文件随 `~/Code` 被误删，且没有任何完整副本。本文由历史会话里的原文片段、
> `~/.ssh/config` 和记忆重建；标「原文」的行是逐字找回的，其余是补写，可能和原文有出入，请核对后补全。
> 主线任务原文见同目录 `Target.md`。

## Gitea 代码仓库（gitea.dopamine）

- SSH：`git@gitea.dopamine`，端口 **2333**（`~/.ssh/config` 里 `Host gitea.dopamine` 已配好 `Port 2333`、`User git`）
- 账号：`Tremble`（原文）
- **SSH key**：本机 key 能以 `tremble` 身份认证，但对 inference/triton-dope、inference/vllm-dope、quality/* **没有权限**，这些要用 HTTP：（原文）
  `git clone http://Tremble:<Gitea密码>@gitea.dopamine/<org>/<repo>.git`（clone 后把 remote 改回不带密码的 URL）（原文）
- API 用法：`curl -u 'Tremble:<Gitea密码>' http://gitea.dopamine/api/v1/repos/search?limit=50`（原文）
- 各仓库用途、上下游和当前权限见 skill `dopamine-repos`
- 主线仓：`git@gitea.dopamine:inference/llama-dope.git`，分支 `llama-dope`

## KS1 开发服务器 ks1-vm（主机名 npu4-2chip，物理机，插着 KS1 NPU 板）（原文标题）

- 地址 `192.168.10.187`；`~/.ssh/config` 别名 `ks1-vm` / `npu4`
- 用户：`wangchuanbo`，密码 `<ks1-vm密码>`；**本机 SSH key 免密登录**，直接 `ssh ks1-vm`（原文）
- NPU：PCI `07:00.0`（20f5:c001），驱动 `calculet_pci`，设备 `/dev/calculet0`；状态 `/sys/class/*/calculet0/board_state`。这块板是**共享**的，脚本使用共享板锁（原文）
- **唯一装有工具链的机器**：`~/workspace/llama-npu/toolchain-new/`（calcc/docc 源码与补丁版，`source toolchain-new/activate-patched.sh`），kernel 在这里编（纯 CPU，不碰板）
- `tools/`：calcc/docc 工具链（dope-toolchain-linux-x86_64-…）、`bind-calculet.sh`（恢复驱动绑定）、`npu-masked-select.py`（真板最小例）（原文）
- 2026-11-10 曾掉驱动（测试内核没编 calculet_pci.ko），11-11 恢复

## 开发机 npu3（当前上板跑性能 / 端到端）

- 地址 `192.168.10.109`，用户 `tremble`，`ssh npu3`（`ForwardAgent yes`）
- 2 芯粒，DeviceRT drt `0x3010101`；工作目录 `~/workspace/llama-npu`（构建 `llama.cpp/build-npu`，kernel 目录 `m2/out-new`，模型 `models/`）
- 板子在郭伟杰名下跑性能验证，用前知会；同事（jamesg 的 vLLM、sweet 的 sglang-dope）也会占板。查占用 `sudo fuser -v /dev/calculet0`，**不抢、不杀别人的进程**
- 跑 NPU 的环境变量：`GGML_NPU_KERNELS=~/workspace/llama-npu/m2/out-new DOPEADAPTER_BOARD_WINDOW=yes GGML_NPU_POOL_MB=29000`
- 板锁与借还（agentos-inference 常驻占用时）见记忆 `ks1-board-lock`

## SSH 配置片段（`~/.ssh/config`）

```
Host gitea.dopamine
    Port 2333
    User git
Host ks1-vm npu4
    HostName 192.168.10.187
    User wangchuanbo
Host npu3
    HostName 192.168.10.109
    User tremble
    ForwardAgent yes
```
