---
name: board16-host
description: 16 芯粒真板机 192.168.11.16（北京，calculet-MS-7D99）的登录、存储、限制与占用约定
metadata:
  node_type: memory
  type: reference
  originSessionId: 2c2c621c-5e74-408e-aa4a-b13ead2a9ff8
  modified: 2026-11-23T04:13:24.808Z
---

2026-11-22 用户为 Qwen 397B 任务占的 16 芯粒机（板卡 512 GiB，i5-14600K），登记在 chuanbo wang 名下（11-22 13:58 起、没写到期）。

- 登录：`ssh tremble@192.168.11.16`（免密钥已通；账号在 wheel 组）。机器上常驻用户还有 calculet、wzx。
- 限制：主机内存只有 31 GB（常只剩约 8 GB），跑不了假后端整模型（那种去 ks1-vm）；系统 Python 3.14，没有 git/uv/cargo/gcc，
  wheel 在 ks1-vm 上编好再拷过来。能上 gitea、pypi、pytorch、modelscope。
- 存储：**`/data/geil_2t`（sdb）和 `/data/liyh_glm`（sda）都是 USB 移动硬盘；sdb 11-23 实测静默坏数据**（同一段 O_DIRECT 读 4 次 4 个哈希，
  内核报 EXT4 checksum 错），上面的东西一律不可信，别放检查点。可靠的只有两块 NVMe：`/home`（11-23 约 104 GB 空闲）、`/data/ds41`（calculet 的）。
  代码与 venv 在 `~/workspace/qwen397b/`（/home 上）。397B-FP8 检查点先下在 ks1-vm `~/workspace/vllm-397b/ckpt/`（NVMe、1.1 TB 空闲）。
- 板锁 `/opt/data/locks/board.lock`（`flock -n ... true` 判空闲，`cat` 看持有者）；wzx（`h3_serve`）、liyh（calculet 账号下的 GLM-5.3）轮流在用。
  不碰别人进程。`~/envs/rt` 是别人建的，别动。
- **占板脚本**：`~/workspace/qwen397b/board-hold.sh`（11-23 13:34 起改成阻塞 `flock` 在内核里排队等——wzx 的 h3_serve 分段之间会短暂放锁，30 秒轮询抢不到；board.lock 与 board-0000:01:00.0.lock 都空就一起占住、在锁文件写明 tremble），
  `board-release.sh` 放开；日志 `~/workspace/qwen397b/board-hold.log`（出现 HELD 即已占到）。用户规矩：**真要用时才占**，占到就跑、跑完就放。
  **用户规矩（11-23 被批评后定的）：让轮询就是「一空马上占、马上跑」，占到绝不自作主张放锁**（12:25 占到后我擅自放了，wzx 立刻接走，用户很不满）。
  现在 board-hold.sh 带自动运行：占到后调 `board-run.sh`（① `probe/board_ab.py run` 65 件 A/B ② `probe/probe_board.sh` 397B 缩小版单芯粒），
  跑完才放锁；运行时 dort 用 `board_lock="external"`（锁一直在 board-hold.sh 手里，中间不放）。结果在 `runs/board/ab/ab-<时间>.json`、`runs/board/single-<时间>/`。
  11-23 12:39 起在轮询（wzx 的 h3 视频生成占着）。
  注意：放开后锁文件里还留着我们写的 tremble 文字，真正持有者要看 `/proc/locks` 里该 inode 的 pid。
- 真板环境：`~/workspace/qwen397b/`（`.venv` py3.12、`activate.sh`、`vllm-dope/` 是 integ6 1eef590、dopeadapter 真板版），自检已过；
  开板要 `DOPEADAPTER_BOARD_WINDOW=yes` + `--yes-open-board`，锁用绝对路径。板机连不上 github/pypi.org（公共包走清华镜像）；ks1-vm 到 npu5 没直连 key，经本机中转。

相关：[[qwen397b-vllm-dope-task]]、[[ks1-board-lock]]。

**⚠ 11-23 事故：真板进程正在 DMA 时绝不能被打断**——不用 py-spy / ptrace 采样上板进程，不对它发 SIGINT/SIGTERM，等它自己跑完或超时。
16:20 一次 `py-spy record --native` 打断了 H2C/C2H 传输（内核 `calculet ... transfer interrupted`），驱动在这条错误路径上不归还 CMA，
CmaFree 从 256 MB 掉到 20 MB 且进程退出也不回，之后谁开板都 `Failed to allocate DMA buffer`（dort 报原始码 18 DeviceUnavailable）。
恢复要 root 重载 `calculet_pci` 或重启。查空闲：`grep CmaFree /proc/meminfo`（正常应接近 256 MB）。驱动缺陷要报给驱动负责人。

- **11-24 起**：同事加装 1 TB NVMe（nvme2n1，ZHITAI Ti600s），我分区格式化成 ext4 挂在 **`/data/ssd1t`**（fstab 按 UUID、nofail；目录 1777），
  我们的东西在 `/data/ssd1t/tremble-qwen397b/`；4 GB 写读校验通过。397B-FP8 检查点在 npu5 上直接从 ModelScope 下到这里（约 28 MB/s）——
  ks1-vm→npu5 跨地域只有 1～3 MB/s（RTT 42 ms），别用来搬大文件。坏的 USB 盘 sdb 已拔、`/data/geil_2t` 已不存在。
  tremble 有免密 sudo（11-24 用户同意后用它重启过一次 npu5，恢复了泄漏的 CMA）。npu5 没有 rsync；ssh 偶尔会无故 Permission denied，重试即可。
- **⚠ sshd 罚封（11-25 凌晨踩到）**：npu5 的 sshd 开着 `PerSourcePenalties`（authfail 等累加，最长封 600 s）。我们出口 IP 是 192.168.110.61，
  并发 ssh 太多、加上没带 BatchMode 的 ssh 退到密码认证失败，整个 IP 被封，表现为 Permission denied / Connection reset 时好时坏。
  所以：到 npu5 的 ssh 一律 `-o BatchMode=yes -o PreferredAuthentications=publickey`，尽量 `ControlMaster=auto` 复用一条连接，轮询 ≥ 60 s，
  等待循环别用会自匹配的 pgrep（当时有三个两天前遗留的自匹配循环一直在连），用完的等待循环要收掉。
