---
name: qwen397b-vllm-dope-task
description: 当前主线：vllm-dope 上 16 芯粒跑 Qwen/Qwen3.5-397B-A17B（FP8）；11-24 整模型已在 npu5 真板跑通（录图 decode 2.24 token/s），进入性能优化
metadata:
  node_type: memory
  type: project
  originSessionId: 2c2c621c-5e74-408e-aa4a-b13ead2a9ff8
  modified: 2026-11-23T04:13:18.676Z
---

2026-11-20 起最高优先级任务：在 vllm-dope 上对 16 芯粒的 **Qwen/Qwen3.5-397B-A17B** 做适配和优化（`qwen3_5_moe`，60 层 = 45 GDN + 15 门控全注意力，512 专家选 10，hidden 4096，词表 248320；上板用 FP8 版 `Qwen3.5-397B-A17B-FP8`，406 GB）。阶段：kernel 齐 → 编得出 → 上板对 → 服务可用 → agent 验收 → 质量过线。

**Why:** 用户说任务"彻底改了"；之前的 llama-dope 主线、Rust 框架调研都让位。

**How to apply:** 新工作默认围绕这个任务。先读这些（都在 `~/Code/work/vllm/doc/`）：`进展.md`（逐日进展与提交号）、`workingplan.md`、`Qwen3.5-397B模型结构与跑通优化.md`（结构、补了哪些算子、TP16 切法、内存账、优化清单）。任务总文档 `~/Code/work/Task/inference/00 当前最高优先级任务.md`。工作目录 `~/Code/work/vllm`，用户要求不乱建目录和文档。

**11-23 状态：**
- kernel 齐 ✅、编得出 ✅。**11-23 下午第一次上真板（npu5）**：65 件 A/B 全逐位相同；397B 缩小版（假权重）真板 TP16 六族全切与真板单芯粒逐位相同（BF16 摘要 7cf850fb…、FP8 762f2913…）。真板与假后端差 1 ULP 是假后端 Triton 件用 IEEE rsqrt 的保真度问题，**以后以真板为准**。还没跑整模型真权重（检查点在 ks1-vm，npu5 NVMe 放不下）。FP8 MoE 件比 BF16 慢 12 倍（2.5 ms vs 0.2 ms），是首要优化点。
- 集成分支：ks1-vm `~/workspace/vllm-397b/wt/integ6`（vllm-dope `tremble_integ6` 1eef590）。dopekern 本机 `~/Code/work/vllm/dopekern` 分支 `tremble_moe_fp8` 6a10b11（wheel g6a10b11，458 件）；torch-dope `tremble_moe_fp8` ff520fe；FlagGems ks1-vm `FlagGems-tpc`（`tremble_tpc_moe` f1658424）；dopeadapter 补丁（规划器两份 + `tremble_tp2_idle` b22a6cb）。**全部本地、没 push，push/PR/发版要用户确认。**
- 关键坑：假权重对拍必须用 d66d4bc（CPU 生成器统一填）；ks1-vm 主机 60 GB 多人共用，整模型假后端进程约 17 GB，跑前看 `free -g`；等待别的进程时 pgrep 模式别自匹配（用 `[d]rive` 写法）。
- 上板阻塞：npu4（ks1-vm）板上是厂商固件 C920_main，dort 不认（要重刷 DeviceRT，需用户协调）；npu5 被 wzx/liyh 轮流占，用户同意「真要用时再占」，见 [[board16-host]]；npu5 的 NVMe 放不下 406 GB 检查点，**待用户协调存储**。
- 397B-FP8 检查点 **11-23 已下完** 在 ks1-vm `~/workspace/vllm-397b/ckpt/Qwen3.5-397B-A17B-FP8`（94 个分片、378 GiB，modelscope 报 Snapshot ready）；35B 也在同目录。
- 真板工具已备好：ks1-vm `.venv-board`、`activate-board.sh`、`probe/probe_board.sh`（单芯粒真板跑）、`probe/board_ab.py`（65 件板上 A/B，用例在 `runs/board-npu4/ab/cases`）；11-23 已完整拷到 npu5：`~/workspace/qwen397b/runs/board/`（ab/cases 65 个、911 MB；含假后端参照 fake-single-e16-1tok）、`runs/model-hdr-e16/`、`probe/{board_ab.py,drive_ext_board.py,probe_board.sh}`。**还要做**：把这三个脚本里 ks1-vm 的路径改成 npu5 的（`~/workspace/vllm-397b/activate-board.sh` → `~/workspace/qwen397b/activate.sh`，`~/workspace/vllm-397b` → `~/workspace/qwen397b`，`runs/board-npu4` → `runs/board`，`runs/probe-tp16/model-hdr-e16` → `runs/model-hdr-e16`，WT → `~/workspace/qwen397b/vllm-dope`），再开 board-hold.sh 轮询。
- 下一步：占到 npu5 → 先 A/B 65 件 → 397B 缩小版单芯粒真板（对假后端参照 tokens `{0:[3634],1:[2223]}`、摘要 602c71f1…、b0e49896…）→ 放锁；检查点有地方放后跑整模型 TP16。不靠板子可并行做：整模型容量核算、真权重逐层对拍、服务层（阶段 4）、MoE k10 的 16 行档。

agent 频繁因 API 403/504 中断，用 SendMessage 续上即可。相关：[[board16-host]]、[[ks1-board-lock]]、[[vllm-dope-doc]]、[[reply-in-chinese]]

**11-24 晚：整模型在 npu5 真板跑通**——分支 `tremble_full397b`（ks1-vm `wt/full397b`，npu5 代码 `~/workspace/qwen397b/vllm-dope-full` 11dc35f），
检查点 npu5 `/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8`；回答正确；录图 decode 2.24 token/s、eager 0.25；TTFT ~7.8 s；装载 ~21 min。
瓶颈：MoE FP8 件约占 decode 六成（FP8 MoE 同事在做，可能在 calBLAS / DeepSeek Flash 那条线，等用户给负责人）；每颗芯粒比规划多 2.7 GB 未查明，只剩 1.14 GB；
prefill 未录图。npu5 `runs/full397b/STOP_FULL` 闸文件存在时 probe_full.sh 不跑整模型，跑前删。详见 doc/进展.md 11-24 节。

**FP8 MoE / FP8 线性复用**：同事张中天（Gitea 账号应是 `bitbi`，待用户确认）做 DeepSeek V4.1 Flash，代码在 `complier/calBLAS` 的 `examples/deepseek_v41_flash/`（tp16 探针、打包、serve），通用件在 `src/kernels/fp4tu.rs`（TU 8 位模式直接吃 E4M3 码、激活照官方量化成 FP8、UE8M0 拼指数缩放）、`src/kernels/moe.rs`（`moe_head!` / `moe_mid!` 十六芯粒融合件、`tokens = M` 多行版）、`linear!(w = e4m3(G))`。他按每颗算一组 16 个专家切 MoE，和我们的专家内切不同，对接前要对齐切法。

**11-24 晚起四路并行压性能**（用户要求「尽可能压榨性能、融合也并行做」，借鉴张中天的写法、不整套搬）：
A FP8 MoE 改 TU 原生（dopekern `tremble_perfA_moefp8`，vllm-dope `wt/perfA`）；B FP8 稠密线性原生件（`tremble_perfB_linfp8`、`wt/perfB`）；
C 小算子融合与去拷贝（`wt/perfC`、FlagGems/dopekern `tremble_perfC*`）；D 内存余量（每颗多 2.7 GB）+ prefill 录图 + 批量 decode（`wt/perfD`）。
约定：各路 wheel 只装私有目录（ks1-vm `~/workspace/vllm-397b/perf/<X>/`、npu5 `/data/ssd1t/tremble-qwen397b/perf/<X>/`）+ PYTHONPATH，不碰共享 venv；
npu5 占板 `TAG=<X> RUN_SCRIPT=... ./board-hold.sh` 各自排队（11-24 改成支持多路），pid 文件 `board-hold.<TAG>.pid`。

**用户决定（11-24）：FP8 走 W8A8（激活也量化成 FP8、TU 原生 fp8×fp8），以性能为主**——不必和现在的 W8A16 逐位相同，只要回答正常；TP16 与单芯粒逐位相同仍须保持。

**本机工具链位置（11-25 起）**：原 `/tmp/q397`（dopekern 出件工具链 tc/、各路 dopekern worktree、venv、corevenv）被 macOS 每晚清理 /tmp 删掉了一部分（venv、corevenv 坏），已整体搬到 **`/Users/tremblewang/Code/work/vllm/.q397`**，`/tmp/q397` 只是符号链接、随时可能被清。以后一律用真实路径，别再往 /tmp 放要留几天的东西。

**11-25 早：集成版（vllm-dope `tremble_perf_integ` 9fa0f1e = D+A+C+B）整模型 decode 批 1 5.76 token/s（11-24 是 2.24），批 8 17.5；批 16 退化待查；W8A8 线性件大 N 有 3 处不逐位，未启用（线性用 W8A16）。**

**11-25 第二轮四路并行**（都从 `tremble_perf_integ` 开）：E 修 W8A8 线性件大 N bug + 路由门按芯粒切（`tremble_perfE`）；F 批 16 退化 + 批量吞吐 + 录图中间量复用（`tremble_perfF`）；
G 层程序把两次交换之间的小件合并（最大一块，目标每步 < 100 ms，`tremble_perfG`）；H 负载均衡（o_proj/out_proj 8/16、共享专家 2/16 颗有活）+ 合并/重叠交换（`tremble_perfH`）。
MTP 投机解码等前三步有结果后再开。理论：每颗每步读约 1.3 GB，带宽下限约 13 ms/步（批 1 约 75 token/s），工程目标 20～30 token/s。

**11-26 integ3（第三轮合并，全部本地未推）**：vllm-dope `tremble_perf_integ3` 88e4a9c（ks1-vm `wt/perfinteg3`，= integ2 + K+N+P+M + 测试修正）、dopekern `tremble_perf_integ3` 96e5f78（本机 `.q397/I3/dopekern`，J+L+M + rotary 位置补种子）、torch-dope 4bf0233。
整模型（npu5）批 1 **10.82 token/s（92 ms/步）**、批 2 11.54、批 4/8/16 15.9/20.1/21.6；MTP k=3 10.26（不如不开）。层程序只换批 1/2（`/data/ssd1t/tremble-qwen397b/perf/I3/lp-full`），批 4+ 换了变慢。
所有批量测速用 P 路 paused 提交。npu5 CmaFree 11-26 起停在约 20 MB（同事 h3_serve 后未归还），第 2 轮闸降到 19 MB 跑通；K 有 DFlash 不逐位遗留。详见 doc/进展.md 11-26 integ3 节。

**11-27 状态**：npu5 芯片全部拆卸修正，停工一天。最新合并 tremble_perf_integ4（vllm-dope 246a345；含 integ3 + R MoE 多行件 + J 生成器 + M2 MTP 起草进图 + H2 多行合并交换 + K 修复），r1 不带层程序：批1 8.16、批16 28.2；MTP k=3 批1 12.88 token/s（逐 token 一致）。下一步：编 lptool → integ4 导出重生成批 1/2/4 层程序 → 测批 1（预期 11+）与 MTP k=3（预期 13.5–14）。用户口径：先以单并发（批 1）为主。npu5 主机内存常被 wzx docc 编译占 16–17 GB 致 OOM，开跑前等 MemAvailable≥24 GB。详见 ~/Code/work/vllm/doc/进展.md 11-26 各节。
