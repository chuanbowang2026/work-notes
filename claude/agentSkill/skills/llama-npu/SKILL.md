---
name: llama-npu
description: 主线任务「llama.cpp 的 KS1 NPU 后端 ggml_backend_npu」的设计方案、调研结论、环境现状和进度。做这个任务的任何工作（设计、编码、测试、上板、和厂商 cal-llama 对比）之前先读。
---

# llama-dope：llama.cpp 的 KS1 NPU 后端（ggml_backend_npu）

**项目名 llama-dope**（用户起的名字）。**路线已定（2026-11-09）：走自研的逐算子路线，和同事的 vllm-dope 一致**——ggml 后端 → dopeadapter 设备层 → calcc/docc 编译的 kernel，加载标准 GGUF。**不走**厂商 cal-llama/CalRT 的整模型 calbin 路线（厂商方案只用来对标性能）。

相关仓库的主要提交者（2026-11 前后最近 50 个提交；有接口、权限问题时找他们）：
- vllm-dope、dopeadapter、torch-dope、triton-dope、calcc：**James-G**（服务器用户 jamesg），其次 Jabberwocky238（jw238，MLIR 基础栈作者）、bitbi
- calBLAS：bitbi、Jabberwocky238
- **负责人（用户告知）**：tritonpass —— **郭伟杰**；mlirpass —— **张铨**（自研 MLIR 下降体系）。libcalblas.so / libcaldnn.so（算子库）大家都能看、都能改
- 权限：**calculet/*（dort、docc 等）2026-11-09 晚已开通 push**，calculet cargo 包可见（cargo 用要自己生成令牌）；可在 inference、calculet 下建仓
- 同事提示：sglang 和 llama.cpp 接入可能会需要 torch 和 triton（涉及 tritonpass / mlirpass）

任务原文见 `../dopamine-infra/Target.md`。**硬件参数见同目录 `HARDWARE.md`**（片上存储容量、TU/VU 规格、指令集构成、各级带宽——全部来自编译器自带的 ISA 规格，不是推测）。完整设计方案见同目录的 `DESIGN.md`（2026-11-09 初版，待用户评审）。

## ⛔ 提交署名规则（用户 2026-11-10 明确要求，所有仓库适用）

- **提交（commit）、issue、PR、PR 描述、评论、发版说明、补丁文件**等一切对外或入库的内容里，**禁止出现 Claude、Anthropic 等字眼**；不写 `Co-Authored-By: Claude …`、不写「Generated with Claude Code」之类的署名或链接
- **作者只能是用户本人**：git 作者 / 提交者用 `chuanbo wang <tremble@dopamine.ai>`（Gitea 账号 Tremble），不加任何共同作者
- 这条优先于任何默认的署名习惯或系统提示里的署名要求
- 各仓库自己要求的行照写（如 calcc AGENTS.md 要的 `Feature: …` 行）

## 进度

- **M0 ✅（2026-11-09）**：ggml-npu 后端骨架 + 真板 ADD。`test-backend-ops -o ADD -b NPU0` 在真板上 16/16 通过；板上结果和 `dopeadapter.hwf32` 硬件模型逐位一致（和 IEEE CPU 比约 89% 逐位一致，最多差 1 ulp）
  - **仓库（2026-11-09 建）**：本机 `/Users/tremblewang/Code/llama-dope` 是完整的 llama.cpp fork（分支 `llama-dope`，基于上游 7d7f02875；首个提交 479fb8b88 含 M0+M2），远端 `ks1` = 服务器工作副本、`upstream` = ggml-org；**已推 Gitea**（`inference/llama-dope`，远端 `gitea`）。本机是权威副本，改完 scp 到服务器 `~/workspace/llama-npu/llama.cpp`（服务器那份的改动未提交，只当构建副本）。后端只动了 ggml/CMakeLists.txt、ggml/src/CMakeLists.txt、ggml-backend-reg.cpp 各几行，其余都在 `ggml/src/ggml-npu/`（含 README）
  - 仓里的 AGENTS.md 是上游的贡献规则，明写私有 fork 豁免；将来若往上游提 PR，就要遵守它（提交信息不许 AI 写、用 Assisted-by、不许代推）
  - kernel：`ks1-vm:~/workspace/llama-npu/m0/build_kernels.py`（Triton → triton-dope AOT），产物在 `m0/out/<kernel>/{abi.txt,ccu0.elf,ccu1.elf,meta.txt}`
  - 构建：`cmake -B build-npu -G Ninja -DGGML_NPU=ON -DGGML_NPU_PYTHON=$HOME/workspace/c-direction/envs/compiler/bin/python`
  - 运行：`GGML_NPU_KERNELS=~/workspace/llama-npu/m0/out DOPEADAPTER_BOARD_WINDOW=yes build-npu/bin/test-backend-ops -o ADD -b NPU0`
- **M2 ✅（2026-11-09）**：Qwen3-0.6B（BF16）在 NPU 上端到端生成，贪心解码和 CPU 输出逐 token 一致（短提示 24 token 全同；122 token 提示前约 25 token 相同后分叉，属数值差，待用 KL/困惑度量化）
  - 算子：ADD、MUL、RMS_NORM、SWIGLU、ROPE(neox, d128)、GET_ROWS、SET_ROWS、CPY/DUP/CONT、MUL_MAT(bf16×f32)、FLASH_ATTN_EXT(bf16 KV, d128)；test-backend-ops 中能接的用例全过（SET_ROWS 的测试形状都是 3D/4D，不接，靠端到端验证）
  - kernel 源：`llama-dope/ggml/src/ggml-npu/kernels/build_kernels.py`（权威副本；服务器上拷到 `~/workspace/llama-npu/m2/` 编，产物 `m2/out/`，`python build_kernels.py out [名字子串…]`，要先 `source ~/workspace/c-direction/activate.sh`）；`kernels/probe.py`（服务器上拷到 m2/）是 Python 直接上板测单个 kernel 的小工具
  - 模型：`models/Qwen3-0.6B-BF16-from-Q8_0.gguf`（Q8_0 经 `llama-quantize --allow-requantize … BF16` 转来，仅开发用）
  - 运行：`GGML_NPU_KERNELS=~/workspace/llama-npu/m2/out DOPEADAPTER_BOARD_WINDOW=yes llama-completion -m … -ngl 99 -dev NPU0 -fa on -ctk bf16 -ctv bf16`（**KV 必须 bf16**：板上没有 f16；FA 必须开）。图只有 2 个 split：输入嵌入的 GET_ROWS 按 llama 惯例在 CPU，其余全在 NPU
  - 性能（未优化）：prefill 24.4 token/s（122 token），decode 1.82 token/s。`GGML_NPU_PROFILE=1` 退出时打印逐算子耗时：MUL_MAT 占 83%（层内每次约 1.85 ms，输出层 151936×1024 一次 119 ms ≈ 2.6 GB/s），小逐元素算子每次 65–150 µs（固定开销）
- **M3/M4 第一轮（2026-11-09 晚，未提交，改动在本机仓库工作区）**：0.6B decode 1.82 -> 12.1 token/s；**Qwen3-8B Q8_0 / Q4_K_M 在 NPU 上跑通，约 2.78 token/s**（CPU 7.41 / 12.2 token/s；Q4_K_M 32 token 与 CPU 一致，Q8_0 第 13 个 token 起分叉，待 PPL）
  - 打包权重：额外 buffer 类型 `NPU_PACKED`（`ggml_backend_dev_get_extra_bufts`），默认 NPU buft 上的 MUL_MAT 一律拒，加载器就把 MUL_MAT 权重放进 NPU_PACKED；格式 `[K/64, N, 64]`（=FlagGems mm_packed），kernel `mul_mat_packed_bf16_f32_tn{512,256,128,64}`，8B 形状约 55 GB/s（`kernels/mm_bench.py` 对比各变体）
  - 量化权重（Q8_0/Q4_x/Q5_x/K 系列/F16）在 set_tensor 时主机上 to_float -> bf16 -> 打包（多线程）；`get_alloc_size` 对量化权重可以大于 nbytes（ggml 只对量化/空 op 放行）
  - 图录放（`GGML_NPU_GRAPH`，默认开）：graph_compute 先空跑收集作业，和缓存（最多 4 张）相同就 `graph_replay`，否则 record -> instantiate -> replay；d2d 不能录，原来的「临时缓冲 + d2d」改成常驻 scratch + cpy kernel
  - decode FA：`fattn_head_*_t{16,64,128}`，取能整除 KV 的最大分块（`GGML_NPU_FA_TILE` 可限）
  - 8B 运行：`GGML_NPU_POOL_MB=24576 ... -c 2048`；池最大约 29 GB（窗口终点 0x80a200000）
- **第三轮（2026-11-10 凌晨）**：Q4_K 在线反量化（`mul_mat_u4_{xb1,f32}_tn*`，`GGML_NPU_U4`）+ decode bf16 激活缩行 + 小算子拆行，**8B Q4_K_M 5.52 token/s**（CPU 12.2）；8B Q8_0 约 4.00；0.6B 约 15.4 token/s。生产 kernel 目录 `m2/out-new`（toolchain-new 补丁版编）

### ⭐ 2026-11-10 白天：前三轮已提交，瓶颈已定位，精度已判卷

**完整设计与全部实测数据见同目录 `DESIGN.md`（11-10 按实测重写过，开工前读它）。** 以下是要点：

- **提交**（本机 `~/Code/llama-dope`，仍未推 Gitea）：`ab29eccb` 三轮性能工作（795 行逐段审过、服务器编译验证）、`5f3e8b25` bench 工具+字节核算、`0de9c281` Q6_K 双平面验证、`26558963` offset 提升出 K 循环、`8d4bd8e0` 否定结果
- **✅ 精度判卷合格，这一关过了**：`llama-perplexity --kl-divergence`，wikitext-2 10 chunk。Q4_K_M ln(PPL_NPU/PPL_CPU) = **0.00470 ± 0.00506**（不确定度比差值还大 = 统计上分不出高下），top-1 96.78%；Q8_0 0.00513 ± 0.00423、top-1 98.16%、最大 KLD 0.0748。**Q8_0 比 Q4_K_M 更准，所以此前记的「Q8_0 第 13 个 token 分叉」是良性的**，疑虑销掉。KL 基准文件在 `~/workspace/llama-npu/kld/`
- **⭐ 板上存储格式本身就让目标不可达**（`tools-npu/weight_bytes.py` 算的）：8B Q4_K_M 板上权重 **7.681 GB**（文件才 4.671），95 GB/s 下光读一遍 80.9 ms，即上限 12.4 token/s，而 CPU 是 12.2 token/s。其中 **Q6_K 以 21% 的参数吃掉 42% 的字节**（3.208 GB），因为它被整个转成 bf16
- **⭐ u4 路径卡在 55–72 GB/s，bf16 能到 95** → 字节砍一半只换 1.3–1.5 倍。矩阵单元（0.089 ms）、向量单元、片上 tile 流量都排除了，剩下是 DDR 读效率只有 66%
- **已验证待集成的三项**：Q4_K post-scale（scale 作用在累加器上，0.75→0.625 B/权重，且**不再需要 fma-per-block 补丁**）、offset 项提升成循环外一次点积（代价从 +1100% 降到 +21%）、TN=1024（4 位码片上占用小，bf16 开不到）。8B gate 实测 0.478 ms vs 现在 0.665 vs bf16 1.063。Q6_K 双平面已用 6.23 亿权重逐值验证（精度持平、字节少 44%）。**合计预计 181 → 约 153 ms**
- **一步 861 个作业**；逐算子：MUL_MAT 132 ms(42.6%)、输出层 13.4、RMS_NORM+MUL 27（每步 181 次）、FA 16、ROPE 15、SWIGLU 11
- **下一步**（按性价比）：集成上述三项 → z 预转置成连续 tile → 小算子融合（`rotary`、`silu_and_mul`，vllm-dope 已有可参照）→ **两芯粒张量并行**（真正够得着 82 的多半是它，但是最大的一块改动）
- ❌ **别再走**：加大 K 循环步长（1→2→4 组，单调更慢 +16%/+56%）；offset 写在 K 循环里（`tl.sum` 慢 12 倍，广播编不过）；TN=1024 当独立优化（现有 kernel 都编不过）

### ⭐⭐ 2026-11-10 傍晚：Qwen3-8B 未量化 BF16 跑通 + llama-server + 换机器到 npu3

**⚠ 开工先读同目录 `DESIGN.md` 第 1.1 节（硬件平台）——npu4 已不可用，现在用 npu3。**

- **机器换了**：`ssh tremble@192.168.10.109`（npu3），工作目录同样是 `~/workspace/llama-npu`。
  npu4（原 `ks1-vm`）11-10 16:39 重启进测试内核 `7.3.3-ackernel-jsrt`，`calculet_pci.ko` 只给旧内核编过 → **掉驱动，`/dev/calculet0` 消失**。npu1 死、npu2 寄修、npu5 磁盘不够。
  机器台账：`http://npulab.dopamine/`（192.168.10.243）。**面板看不出驱动状态，换机器前必须实际探 `/dev/calculet0` + `lsmod` + 开一次板。**
- **npu3 比 npu4 快一倍**：每作业开销 197.9 → **94.6 µs**，0.6B prefill 24.4 → **74.9 token/s**。
  运行时是 **DeviceRT drt 0x3010101**（npu4 是厂商固件 0x2010100），**所以「新版 dort 打不开板、必须新编旧跑」这条限制在 npu3 上不成立**。
- **npu3 环境全套自建**：`envs/rt`（venv，Python 3.14，`pip install dopeadapter numpy cmake ninja`，dopeadapter 从内网源 `http://gitea.dopamine/api/packages/inference/pypi/simple` 装，是 **abi3 轮子**所以 3.14 能用）；构建 `cmake -B build-npu -G Ninja -DGGML_NPU=ON -DGGML_NPU_PYTHON=$HOME/workspace/llama-npu/envs/rt/bin/python`，421/421 通过。
  **npu4 → npu3 直传**：本机 `ssh-add ~/.ssh/id_ed25519` 后 `ssh -A ks1-vm`，再 scp 到 `tremble@192.168.10.109`，约 **95 MB/s**。
- ⭐ **Qwen3-8B 未量化 BF16 跑通**（HF 原始权重 → `convert_hf_to_gguf.py --outtype bf16`，253 个张量 100% BF16，15.26 GiB）：
  **npu3 上 4.35 token/s**（npu4 上 2.17），prefill 21.6 token/s，加载 6.79 秒，图录放 31/34 全中。
  **CPU 同模型 1.99 token/s → 这是第一个 NPU 快过 CPU 的配置（2.2 倍）**，但原因是 llama.cpp 的 CPU 后端对未量化 BF16 没有优化内核，不是 NPU 强。
  判卷最严：**最大 KLD 0.00500、top-1 99.49%**（Q8_0 是 0.0748 / 98.16%，Q4_K_M 是 0.3961 / 96.78%）。
  ⚠ 但 BF16 的 `ln(PPL_NPU/PPL_CPU) = 0.00715 ± 0.00399`，**不确定度小于差值**（约 1.8σ），所以不能像量化版那样说「统计上分不出高下」。
- ✅ **`llama-server` 验证通过**（任务书要求，此前一直没测）：`/v1/completions` 和 `/v1/chat/completions` 都正常，多轮上下文正确。
  ⚠ **就绪检查要判 HTTP 状态码**：`curl -s .../health >/dev/null && break` 是错的，curl 对 503「Loading model」也返回 exit 0 → 会在模型没加载完时就发请求。用 `-o /dev/null -w '%{http_code}'` 判 200。
- ✅ **一桩悬案了结**：npu4 上 BF16 一步 461 ms 而设备只占 226 ms，多出的 235 ms 主机侧开销**不是我们代码的问题**——npu3 上设备时间几乎一样（229 ms）而整步也是 230 ms，主机侧开销归零。**换平台能复现之前，别急着把异常归因到自己代码。**
- ⚠ **第 9 节那些 kernel 级数字（post-scale、TN=1024、66 GB/s 的瓶颈画像）全部测自 npu4，迁到 npu3 后要重测。** 结论本身（scale 搬累加器、offset 提升出循环、4 位码能开更大 TN）是关于编译器和布局的，应当与平台无关；倍数要重测。
- ⭐⭐ **双芯粒张量并行：运行时原生支持，通信几乎免费（11-10 实测，详见 DESIGN.md 第 9.5 节）**
  `eager.open(..., tp=2)`：对框架只有一个设备，池是**两颗芯粒同址各一份的镜像池**（地址相同，图和 kernel 不用改地址）；
  `split(writes=[[chip0],[chip1]])` 按芯粒发射、`exchange` all-gather、`broadcast` 装复制权重、`upload_at(chip=)` 散播切分权重、
  `tp_state` 查状态，**全部可录进图**。与 vllm-dope 的 `placement=tp` 同一套。
  **通信代价**：16 KiB（一层激活）逐次发射 0.276 ms，**录进图重放只要 0.023 ms**；72 次（36 层×2 归约）合计 **1.64 ms**，
  回报显示 `device_jobs: 1` —— 整批串成一个设备作业。大块渐近带宽约 21 GB/s。
  ⚠ 只有录图模式便宜；图录不成会从 1.6 ms 跳到 20 ms。
  **折算**：Q4_K_M 5.80 → 约 8.6 token/s（叠加 kernel 三项约 9.7，CPU 是 11.91）；BF16 4.35 → 约 6.8（CPU 3.79）。
  **路线已重排：双芯粒排在 kernel 优化之前**（1.5 倍 vs 1.17 倍）。
  📋 待解决：`exchange` 是复制不是归约，**行并行（o_proj、down）需要 all-reduce** —— 要么各写不同地址后用 ADD kernel 相加，
  要么像 vllm-dope 的 `tp_split` 那样选择性切分、没切的层两颗芯粒各算一遍。
- ⚠ **kernel 级数字已在 npu3 重测**（8B gate，post-scale+TN1024）：npu3 比 npu4 **慢 8–17%**，bf16 两台持平。
  即 npu3 的优势在**发射开销**（每作业 94.6 vs 197.9 µs）而非持续算力。post-scale 相对现生产方案的优势从 28% 降到 **21%**，
  全模型折算从约 1.35 倍降到约 **1.17 倍**。结论方向不变，幅度下调。
- ⚠ **prefill落后于 CPU**（11-10 发现）：NPU 三档都是 21.6 token/s（不随权重大小变化，说明不受带宽限制），
  而 CPU 是 31～70 token/s。四轮优化全压在decode 路径，**prefill基本没碰过**，是块没开垦的地。
- **借板子的礼节**：npu3 在郭伟杰名下（任务「性能验证」）。它的板锁是空的，**不需要像 npu4 那样抢占**（npu4 是服务死攥着锁，必须 unload 同事的模型）。但他的任务是性能验证，**同时跑会互相污染数据**，所以用前要知会。

### ⭐⭐ 2026-11-11：npu4 复活、批量解码判了死刑、post-scale 在 npu4 复现

- **npu4 复活**：11-11 09:45 有人给测试内核编了 `calculet_pci.ko`，`/dev/calculet0` 回来了，实测开板成功、kernel 编译链完好。
  **它仍是唯一有工具链的机器**（`toolchain-new/` + calcc/docc 源码 + ISA 规格都在它上面，npu3 上一份都没有 → npu3 编不了 kernel）。
  ⚠ 新工具链的 dort 依旧打不开 npu4 的板（厂商固件 C920_main）→ **编译用 `activate-patched.sh`，上板用 `c-direction/envs/compiler` 的 python**。
  分工：**npu4 编译 + 功能验证，npu3 测性能（快一倍），npu5（16 芯粒，192.168.11.16，北京，磁盘只剩 29 GB）做多芯粒**。
- **代码早已推 Gitea**（`gitea/llama-dope` = 本地 HEAD）。此前记的「还没推」是错的。
  `fma-per-block` 补丁已导出存进仓库 `tools-npu/patches/`（原先只在 npu4 工作区）。
- ❌ **批量解码不是捷径（实测判死刑）**。`llama-batched-bench -npp 64 -ntg 32 -npl 1,2,4,8,16`，8B Q4_K_M，npu3：

  | B | NPU decode tok/s | CPU decode tok/s（32 线程） |
  |---|---|---|
  | 1 | 5.80 | 11.92 |
  | 2 | **4.58** | 22.70 |
  | 4 | 9.99 | 43.87 |
  | 8 | 16.78 | 68.99 |
  | 16 | **25.52** | **137.97** |

  NPU 涨 4.4 倍，**CPU 涨 11.6 倍（近乎线性）**，差距从 2.1 倍拉大到 **5.4 倍**。
  每步耗时：B=1 0.172 s（缩行快路径）→ B=2 **0.437 s**（掉进 16 行 tile，2.5 倍台阶）→ B=16 0.627 s。
  「M≤16 免费」只对 B≥2 成立（token ×8 而时间 +43%），B=1→2 的台阶把红利吃掉大半。
  **结论：别指望换吞吐口径取胜，老老实实砍字节 / 提带宽 / 上芯粒。**
- ⚠ **prefill的旧数字 21.6 token/s 作废**：那是 5～6 token 提示测的，几乎全是固定开销。
  64 token 提示下 NPU 是 **31.9（B=1）～43.4（B≥2）token/s**，CPU 是 **157～228**。仍落后约 5 倍，但没有原来记的那么离谱。
- ✅ **post-scale 在 npu4 复现**（新工具链编、旧运行时跑，`mm_u4_bench.py` 变体 `u4qxbz3`）：
  8B gate **TN=1024 时 0.477 ms**，对比生产版 `u4` 0.665（**快 28%**）、bf16 打包 1.063；relerr 4.5e-07。
  8B q/o 0.181（bf16 0.376）、8B down 0.462（bf16 1.049）。
  **TN=1024 只有 post-scale 编得过**（4 位码在片上保持压缩）；生产版和 bf16 都报 `calt-place：gib1 放不下：要 131072 字节，只有 65536`。
  ⭐ post-scale 的 `[K/32, N]` 每 32 K 一组 scale **正好是 Q4_K 的天然粒度**（它的子块就是 32 个权重一个 scale/min）；
  现在的生产布局 `[K/64, N/16, 4, 16]` 是把同一个 scale 复制了两份，所以 0.75 → 0.625 B/权重是白捡的。

### ⭐ 2026-11-12：MUL_MAT_ID 落地，以及两条很贵的教训

- ✅ **`MUL_MAT_ID` 已实现**（`mul_mat_id_u4p_tn*` 走 Q4_K 的 post-scale 布局，`mul_mat_id_bf16_tn*` 走打包 bf16，各四档 TN）。
  专家编号在设备内存里，**gather 必须在 kernel 内部做**——读回主机算偏移的话每步实参都不同，录的图就废了。
  ABI 把 `wq/s/z` 记成 `whole data`，`weq`/`wes` 当成运行期行距（都是 64 B 的整数倍，能过）。
  两种权重都要接：只接 Q4_K 的话 `ffn_down`（Q6_K）留在 CPU，每层多切一刀，图段反而从 2008 涨到 2510。
- ⚠⚠ **`supports_op` 不只是运行期分派开关，它决定权重放进哪个 buffer。**
  加载器 `weight_buft_supported` 拿一个**假算子**来问，形状是通用的：
  `b = [K, n_expert_used, 512]`、`ids = [n_expert_used, 512]`。
  按「我只想优化 decode」的形状回答（要求 ne[1]==1、ne[2]==1），NPU_PACKED 就被判定用不上，
  **14.4 GB 专家权重全落到 CPU_REPACK**。症状极具迷惑性：profile 里 NPU 一直在忙（有 replay 有 job），
  改什么都没反应——它忙的是别的算子。**查权重到底在哪，看 `load_tensors: … model buffer size`**：
  8B 正常是 `NPU_PACKED 6614 MiB`，35B 当时是 `NPU_PACKED 2179 / CPU_REPACK 14402 MiB`。
- ⚠ **35B 在我们现在的格式下装不进一颗芯粒**（`pool_exhausted`，要 9.39 GB 的单块 buffer）：
  gate+up 专家 21.5B 参数 × 0.625 = 13.4 GB，**down 专家 10.7B × 2（Q6_K 整个转 bf16）= 21.5 GB**，
  加其余约 3.2 GB，**合计约 38 GB，而芯粒只有 32 GB、池上限约 29 GB**。
  **双芯粒救不了**——我们的 TP 是镜像池，两颗各存一份完整权重，省带宽不省容量。
  → **Q6_K 双平面从「优化」变成「前置条件」**（1 B/参数后总量约 26.5 GB）。临时绕法：`--pure Q4_K` 量化一版（18.68 GiB）。

### ⭐⭐⭐ 2026-11-12 通宵：作业开销的旧结论作废、双芯粒跑通、35B 摸底

- ⭐⭐ **作业开销的真相（11-13 实测，推翻前两版结论）**：硬件按**链里的每一节（每次 CCU 启动）**收固定费，**56.8 µs/节**，
  与 kernel 身份无关、与串成几个设备作业无关（`m2/link_cost.py`、`link_cost2.py`）。串链只省主机侧。
  8B 一步 decode 约 888 次发射 → **约 50 ms、占 31%**。之前的「94.6 µs × 861 = 81 ms（50%）」用的是逐次发射的数，
  「38 个设备作业 × 94.6 = 3.6 ms（2%）」数错了对象——**两版都作废**。
  **并掉一次发射就省约 56 µs**（444 次 2 行 = 25.4 ms vs 888 次 1 行 = 50.4 ms）→ **小算子融合有大油水**。
  每步非矩阵乘发射约 580 次（cpy_gsum 144、RMS_NORM 145、ROPE 72、SET_ROWS 72、ADD 72、SWIGLU 36、FA 36），
  真实计算每次不到 5 µs，几乎全是空转；ggml 图里 q_norm/k_norm、rope_q/k、set_rows K/V、q/k 与 gate/up 矩阵乘都**相邻**。
- ✅ **双芯粒张量并行（`GGML_NPU_TP=2`）跑通**：镜像池 + 成对发射 + all-gather，全部能录进图。
  列并行（切输出维，所以 o / down 也能切，不需要 all-reduce）。**6.19 → 7.49 token/s（1.22 倍）**，输出逐字一致。
  两个坑都是守卫的范围核查：**不能只移权重基址**（范围按 ABI 表达式算，会越界）→ 要同时把列循环上界改成半幅（实参 `nt`）；
  **不能传列偏移实参**（编译器认成运行期行距，chip0 传 0 被拒 `stride_invalid`）。
  📋 **未解 bug（最高优先级）**：`llama-completion` 下 TP=2 快（7.49 token/s），但 **`llama-cli` 和 `llama-server` 下掉到 ~1.96 token/s**。
  同提示、同图、每步作业数 / 交换次数（~170）/ 串链率三者全同、`auto_fixes` = 0，所以不是交换开销。未定位。TP 默认关，不影响现有配置。
- ⚠ **f32 的 `log` / `neg` / `abs` 要 `numeric_env.finite_only = true`**，triton-dope 没开，docc 一律拒。
  （sigmoid 能过是因为 `1/(1+exp(-x))` 被认成内建。）softplus 因此做不了，留在 CPU。
  **值得问编译器组：开这个开关能一次解锁一批基本数学函数。**
- 📋 **Qwen3.6-35B-A3B 摸底**（`Qwen3_5MoeForConditionalGeneration`，llama.cpp 架构名 `qwen35moe`）：
  - **NAS 上那份是残缺的**：`.files` 列 26 个 safetensors 实际只有 15 个，且没有 tokenizer。
    从 `hf-mirror.com` 补齐（4 路并行约 12.5 MB/s，单路 5.2），完整 67 GB → BF16 GGUF 66.19 GiB → **Q4_K_M 20.22 GiB**。
  - **CPU 基线 17.93 token/s**（npu4，32 线程）。对标：同事 vLLM 67 token/s。
  - 结构：**256 个专家** + 共享专家 + 路由；**3/4 的层是线性注意力（SSM）**，1/4 是全注意力；head_dim **256**（我们的 FA 全是 d128）。
  - 上 NPU 的拦路虎是**预分配张量规则**：循环状态缓存 `cache_r_l0` 分配在 NPU buffer 上，调度器要求
    它上面的算子必须由 NPU 跑，跑不了就 abort（不是回退）。已补 SCALE、SIGMOID，下一个是 `cache_r` 视图上的 **CPY**（4D 带步长）。
  - 还缺：`MUL_MAT_ID`（MoE 路由）、`SSM_CONV`、`CONCAT`、`REPEAT_4D`、d256 的 FA。
  - ⚠ **`MUL_MAT_ID` 的设计难点**：专家号在设备内存里（ids 张量）。主机侧按号选权重偏移就要每步 d2h 读回，
    图没法复用——必须写成 kernel 内部按 ids 做 gather（像 GET_ROWS 那样，abi 记 `whole data`）。
  - 💡 **若要近期拿到 MoE 的成绩，Qwen3-30B-A3B 是更现实的目标**：纯 MoE、标准注意力、head_dim 128，
    不需要线性注意力那一整套。

### ⭐⭐ 2026-11-13：线性注意力路径（GDN）真板判卷合格

**⚠ 当前 working tree（本机 `~/Code/llama-dope`）有一大批未提交改动，是线性注意力路径的收尾**：`supports_op`/dispatch
认领了 **GATED_DELTA_NET、SSM_CONV、CONCAT、L2_NORM、SOFTPLUS**，kernel 齐（`gdn_f32_d128_h32_hk{16,32}`、
`ssm_conv_f32_k4`、`l2_norm_f32`、`softplus_f32`），外加 decode 提速的 `mul_mat_u4p_xbc_x2`（gate+up 双发射融合，
省 ~57µs/次）和 test-backend-ops 的 Qwen3.6 形状用例。**这批已在 npu3 真板验证，但还没提交、没跑端到端 35B。**

- ⚠⚠ **带 TP 的 ggml-npu.cpp 只能在 npu3 上编**：TP（双芯粒）代码**无条件编译**，用到 `dope_tp_span`/`tp_pair_begin`/
  `tp_exchange` 和 `dope_replay_report` 的新字段（`device_jobs`/`chains`/`exchanges`/`auto_fixes`…），这些只在 **npu3 的
  新版 dopeadapter（DeviceRT, envs/rt）** 头文件里有。**npu4 的 c-direction 旧 dopeadapter（厂商固件）编不过**（光换
  header 不行，旧运行时填不满新结构体会读越界）。→ 现在 **npu3 既能编也能跑当前代码**；要恢复 npu4 当功能验证机，得把
  TP 代码用 `#ifdef` 按 header 特性围起来（待办）。
- ✅ **GATED_DELTA_NET 真板判卷合格**（`test-backend-ops -o GATED_DELTA_NET -b NPU0`，npu3）：**5/5 过**，含
  **decode（T=1）**、短 prefill（T=10）、T=512、T=2048，全是 Qwen3.6 形状（D=128、H=32 v 头、HK=16 q·k 头、
  v_repeat=2、单序列）。`npu_gdn_supported` 要求 D==128 && H==32 && HK∈{16,32} && 单序列 && 非 permuted && kda==0 &&
  K==1；通用测试里其它形状（v_repeat≠2 → H≠32、n_seqs>1、permuted）报 not supported 是**正常的收窄**，不是失败。
- ✅ **SOFTPLUS 能编能跑**（之前记"做不了"作废）：`softplus = log(1+exp(v))` 用绕过 log/neg/abs 的写法
  （build_kernels.py `_unary` 里），docc 编得过，test-backend-ops 1/1 过。**可把 softplus 从 CPU 收回 NPU。**
  （注：是否还需要给编译器组提"开 numeric_env.finite_only"的建议，取决于别处是否还要 log/neg/abs；softplus 本身已解。）
- ⚠ **L2_NORM 4/5**：唯一失败是 **eps=10** 的压力用例（ERR 1%），**对真实模型良性**。kernel 用
  `1/√(Σx²+eps²)` 近似 ggml 的 `1/max(√Σx², eps)`（host 传 eps²），因为 docc 不收标量 `max`(`s.cmp`)/`s.mul`；
  两者只在 `√Σx²≈eps` 的交叉区发散。模型里 q/k L2-norm 的 eps≈1e-6 ≪ √Σx²(O(10))，近似精确。**不必为 eps=10 改**。
- ⬜ **SSM_CONV、CONCAT 真板上 0/0**（通用形状全 not supported）：predicate 按模型实际用法收窄——CONCAT 只接
  conv-concat 形（`ggml_npu_conv_concat`，复用 `cpy_f32_f32`），SSM_CONV 只接那种 CONCAT-窗口形（`ssm_conv_f32_k4`）。
  **靠端到端 35B 验证，不靠 test-backend-ops。**
- **编译/运行工作流（已跑通）**：kernel 在 **npu4** 用 `source toolchain-new/activate-patched.sh`（⚠ 别用管道接
  source，管道开子 shell venv 不生效）+ `python build_kernels.py out-new [名字子串]` 编（纯 CPU 不碰板）；产物 rsync
  到 **npu3**（`ssh -A ks1-vm` 后 npu4→npu3 直传，~95MB/s）；npu3 上 `source envs/rt/bin/activate` + `ninja -C
  build-npu test-backend-ops`（rsync `-a` 保留旧 mtime，改完要 `touch` 源文件否则 ninja 不重编）；跑用
  `GGML_NPU_KERNELS=~/workspace/llama-npu/m2/out-new DOPEADAPTER_BOARD_WINDOW=yes build-npu/bin/test-backend-ops -o <OP> -b NPU0`。
- 📋 **下一步**：①把这批改动提交（GDN/SSM/CONCAT/L2/softplus + 融合 kernel）；②端到端 35B——Q4K-pure（18.68 GiB，
  绕容量）或试 Q6_K 双平面后的 Q4_K_M 是否也装得下；③TP 代码加 `#ifdef` 恢复 npu4 可编。

### ⭐⭐ 2026-11-16：MoE gate/up + SwiGLU 融合（prefill +16.8%、decode +11.8%，输出逐 token 一致）

- **做了什么**：`build_moe_ffn` 对每层连续发射 `up = mul_mat_id(up_exps, cur, ids)`、`gate = mul_mat_id(gate_exps, cur, ids)`、`cur = swiglu_split(gate, up)`（= silu(gate)·up）。两次矩阵乘共用同一激活和 ids。新增融合 kernel **`mul_mat_id_gate_up_silu_u4p`**（`build_kernels.py`：把 `_u4_post_tile` 抽成返回累加器的 `_u4_acc`，融合 kernel 调两次 + 就地 silu），一次转激活、逐列块同时算 gate/up 两份专家积、算完直接 `silu(gate)*up` 写出。**三次发射 → 一次**，省两次按链固定开销（56.8 µs/节）+ swiglu 那次。
- **接线**（`ggml-npu.cpp`）：`npu_moe_gate_up_silu_fusable` + `ggml_npu_mul_mat_id_gate_up_silu`，挂在 `ggml_npu_compute_at`（返回 3 表示吃掉 3 个节点），`GGML_NPU_FUSE` 门控（和已有的 RMS_NORM+MUL 融合同一开关）。**只在 u4 post-scale 专家栈、非 TP 列切分时启用，否则回退原路径**（ffn_down 的 dense 共享专家、q6 栈都走回退）。
  - ⚠ **gate/up 是兄弟节点**（都读激活、互不消费），所以 `ggml_can_fuse` 的「每个节点消费前驱」规则不适用——手写 fusable 校验：i/i+1 都是 MUL_MAT_ID 且各只被消费一次（`ggml_node_has_n_uses(..,1)`）、i+2 是 swiglu 且两半正好是这两个 matmul。
- **实测**（npu3，35B Q4K-pure，`-ngl 34`，`GGML_NPU_FUSE` 1 vs 0 同提示 A/B）：
  - **贪心输出 `diff` 逐 token 完全一致**（融合不改变结果）。
  - prefill **17.61 → 20.57 token/s（+16.8%）**、decode **6.37 → 7.12 token/s（+11.8%）**（127 runs）。两条路径都受益：融合主要省的是按链固定开销，decode（固定开销占大头）也跟着快。
  - 提交 **`57df7575b`**（作者 `chuanbo wang`，无 AI 署名；**仅本地，未推 Gitea**）。kernel 四档 tn{512,256,128,64} 已在 npu3 `m2/out-new`、npu4 编过。
- **下一步候选（均未动，列出备忘）**：①64-K 布局（matmul bench 过 1.2–1.42×，但要改权重打包 + 全部 mm/mm_id kernel + fma-per-block 补丁工具链，blast radius 大，别夜里盲改）；②ADD 融合（decode profile 里 ADD 占 20.6%，全是小 elementwise 纯固定开销）；③共享专家的 dense gate/up/silu 同样可融（但只占 1/257 计算量，ROI 低）。

### ⭐⭐⭐ 2026-11-13 下午：Qwen3.6-35B-A3B 端到端在 NPU 上跑通（正确输出 + 实测 token/s）

**结果**：**35B（Q4K-pure，18.6 GiB）端到端在 NPU 上正确生成**，输出与 CPU 一致（贪心「中国的首都是北京…」、AI 介绍长文连贯）。
- 配置：npu3、`-ngl 34`（40 层里 34 层在 NPU，6 层 + CONCAT 在 CPU）、`-nkvo -fa on -ctk/-ctv bf16`、`GGML_NPU_CONCAT=0`、`GGML_NPU_POOL_MB=29000`。
- **性能（npu3）：decode 6.86 token/s、prefill 19.35 token/s**。同机 **CPU 基线（32 线程）：decode 22.58、prefill 93.82** → **NPU 目前比 CPU 慢约 3.3×**（部分 offload 的 CPU/NPU 往返 + 未优化 kernel + 发射开销；厂商 vLLM 约 67）。
- 命令：`GGML_NPU_CONCAT=0 GGML_NPU_KERNELS=~/workspace/llama-npu/m2/out-new DOPEADAPTER_BOARD_WINDOW=yes GGML_NPU_POOL_MB=29000 build-npu/bin/llama-completion -m models/Qwen3.6-35B-A3B-Q4K-pure.gguf -ngl 34 -dev NPU0 -nkvo -fa on -ctk bf16 -ctv bf16 -c 2048 ...`

**修了三个真 bug（都已提交：`6c83f13e6` kernel、`fbb9be229` 打包+开关）**，用「逐层 bisect + 逐算子 env 开关 + K 阈值」定位：
1. ⭐ **主因：MoE 专家权重打包 AoS vs kernel 读 SoA**。`mul_mat_id` 的 kernel 按平面读（全部专家 codes→全部 s→全部 z，每专家 weq/wes 远），但 `ggml_backend_npu_packed_buffer_set_tensor` 按 AoS 写（每专家 `[codes|s|z]` 连一起）。**dense（ne[2]==1）和 bf16 单平面两者相同，所以 8B 从没暴露**；MoE 256 专家全部 scale/offset 错位 → 路由专家输出偏，但 **shared expert + 残差保住连贯**，所以表现为**随 NPU 层数累积的退化**（ngl≤3 还对、ngl≥8 退化、ngl=32 硬崩），极具迷惑性。改成三平面分区打包解决，总字节不变。
2. **ffn_down 专家 K=512（ng=16<32）**：`_u4_post_tile` 的 offset 项和 `cpy_gsum` 都按「每步 32 组、上界 ng-32+1」写 → 空循环 → offset 跳过、xp/xs 没写。加 constexpr `TAIL`（dense 不变，id 走掩码尾部）+ cpy_gsum 改每步 16 组。
3. **CONCAT→SSM_CONV 设备内交接算错**（各自单独正确，NPU→NPU 错；非布局/非 conv_tail/非图录放/非别名，疑 ggml-alloc 跨 split buffer 复用）。**未修**，用新加的 `GGML_NPU_CONCAT=0` 把 CONCAT 留 CPU 绕过（每层一次小拷贝）。

**bisect 方法论（有用）**：逐层 `-ngl N` 二分定位坏层；给可疑算子加 env 开关（`GGML_NPU_{GDN,MMID,SSM,CONCAT,CONVTAIL}`，临时在 npu3）逐个甩回 CPU；`GGML_NPU_MMID_MINK` 按 K 阈值把一部分专家甩回 CPU，区分 gate/up(K=2048) 与 down(K=512)——正是它推翻了「down 是元凶」的误判、指向 gate/up 从而找到 SoA 主因。

**容量墙仍在**：Q4K-pure 打包后约 34 GiB > 单芯粒池上限约 29 GB（POOL_MB 推到 31000 即超物理窗口失败）→ 最多 `-ngl 34`，装不下全部 40 层。要全上 NPU 需双芯粒**专家切分**（当前 TP 是镜像池、救不了容量）或更激进压缩。

**下一步（性能）**：①修 CONCAT→SSM 让线性注意力全上 NPU；②专家切分跨双芯粒解容量 → 全 40 层上板；③小算子融合减发射（56.8µs/节）；④prefill 基本没优化过。当前 6.86 token/s 是「正确跑通」的起点，不是优化后的数。

### ⭐⭐ 2026-11-15：CONCAT→SSM bug 根因定位+默认修正；两个并行 fork 的结论

**目标：把 bug 修干净让 35B 默认无短板 + 并行推性能（开了多个 fork）。** 共享单板/单工作区的约束下，让每个 fork 用独立服务器构建目录（`~/workspace/llama-npu-{fusion,cap}`）+ 独立 kernel 输出目录，npu4 编译不抢板，npu3 上板用 flock 串行、功能优先性能最后。

- ✅ **CONCAT→SSM bug 根因定位并默认修好**（提交 `c4d2d0862`）。方法：给节点 dump 加设备地址（fprintf stderr，绕开 sink），对比 CONCAT 在 NPU 的层 vs 在 CPU 的层。
  - **根因**：`ggml_npu_conv_concat` 把 conv 窗口按 **`[整块 a | 整块 b]` 平铺拷贝**，但 ggml 的 dim-0 CONCAT 是**按通道交织** a、b（`op[t + c*(K0+T)]`，每通道 a 的 K0 个接 b 的 T 个）。SSM_CONV kernel（和 CPU 一致）读交织布局，所以 **CONCAT 在设备上喂 SSM 就算错**；CONCAT 在 CPU（调度器拷贝出 ggml 原生交织布局）时 SSM 读就对。同一 kernel，差别只在谁产出窗口字节。
  - ⚠ **调度器对 CONCAT 的放置随运行/ngl 变化**（ngl≤8 放 CPU 所以不崩，ngl 深了部分层放 NPU → 崩），所以 bug 时隐时现、极难定位。
  - **修法**：`npu_conv_concat_match` 默认返回 false（`GGML_NPU_CONCAT` 默认 0），它同时门控 CONCAT/SSM_CONV/尾部 CPY → 整条 conv 路径留 CPU（已验证正确），每层一次 ~400 KB 主机拷贝。**35B 现在开箱即正确，不再需要手设 env**。实测默认 ngl 34 输出「北京，北京是中国的首都…」正确。
  - 📋 **真正全上 NPU 的修法**（未做）：让 `ggml_npu_conv_concat` 产出交织布局——a 部分是按通道的 strided 拷贝（cpy ne0=K0,nrows=C,sd=K0+T 可做），b 部分（time-major [T,C]）要**转置拷贝**（现有 cpy_f32_f32 不支持 k 步长=C），需要新 kernel。收益小（conv 很便宜），优先级低。
  - ⚠ **别走的弯路**（都试过无效）：强制 scratch（不是 dst/src 自别名）、关图录放（不是 record/replay）、改 conv_tail 放置（不是 conv_tail）；解耦"CONCAT 留 CPU 但 SSM 留 NPU"反而让调度器把 SSM 也丢回 CPU 且仍错，不如整条留 CPU 干净。

- ⭐ **容量 fork：双芯粒专家切分已在真板 de-risk，给出实现方案（未实现）**。关键验证（npu3 `/tmp/probe_split.py`）：`eager.open(tp=2)` 下 `alloc(n)` 的 n 是**每芯粒**计（8 MiB alloc 就是 8 MiB 不是 16），`upload_at(addr, data, chip=k)` 只写芯粒 k、让该段处于 **SPLIT 态**（两芯粒各存各的）。→ **半尺寸 buffer、每芯粒只存一半** 确认可行（现有镜像池 TP 省带宽不省容量，这个省容量）。专家权重占 ~18.7 GiB/34 GiB，只切专家即可 34→**~24.6 GiB**，装进 ~31 GiB 窗口，`-ngl 40`（全模型）可行。实现 = 新 buffer 类型 `NPU_PACKED_TP`（get_alloc_size 减半）+ set_tensor 按列切分 upload_at + 给 `ggml_npu_mul_mat_id` 加 TP（列切分→all-gather，gate/up/down 都适用，不需 all-reduce）。是**下一个大活**。
- ⚠ **fusion fork：launch 融合对大矩阵乘在已成链路径里不省时间（重要负结果）**。接了 gate+up 双发射 `mul_mat_u4p_xbc_x2`（+68 行、有开关、数值逐字正确），但 **8B decode 6.13→6.05 token/s（无提速，设备时间甚至略增）**，发射数 890→854。原因：**56.8µs/节的开销在图录放成链后已被摊平（"串链只省主机侧"）**，而 gate/up 是带宽受限的大矩阵乘，本身计算时间远超一次发射开销。→ **"888 次发射×56.8µs=31%"这笔账在链式重放里兑现不了**。推论：小算子（ADD/ROPE/真实计算<5µs）理论上更该省，但**要先单独测"链式路径里减发射到底省不省设备时间"再决定**，否则同样白干。`GGML_NPU_FUSE_MM` 建议默认关。性能要涨得靠**砍字节/提带宽/上芯粒**，不是减发射。

### ⭐⭐ 2026-11-15（续）：双芯粒专家列切分——存储减半已通，matmul TP 卡在 whole-data ABI（WIP 提交 2c46d4f22）

目标：让 35B 全部 40 层上 NPU（去掉部分 offload）。做法=专家栈按输出列切分，每芯粒只存 N/2 列。
- ✅ **存储切分成功**：`GGML_NPU_TP=2` 下，`npu_packed_tp_split`（ne[2]>1 的 u4/q6 平面、ne[1]%32==0）的专家栈：get_alloc_size 减半 + set_tensor 按列打成两个半 buffer 用 **`h2d_on(chip, dst, src, n)`** 分别写两颗芯粒（SPLIT 态）。**`-ngl 40`（全部 40 层）加载成功，约 24.6 GiB**，容量墙在加载层面打破。（镜像池 TP 只省带宽；这个真省容量。`alloc(n)` 在 tp2 下 n 是每芯粒计。）
- ⚠ **matmul TP 未通，根因=whole-data ABI（已深挖 dopeadapter 源码确认）**。配对发射本身提交正确（submit 日志 paired=1），但 `graph_instantiate` 报「复制发射读到 [gate,up] 各芯粒各异」（`crates/eager/src/graph/tp.rs:355` 的 Replicated 路径）。
  - **"运行时旧"的猜测推翻了**：装的 `_rt.abi3.so`（Nov 10）比 `reads` 字段（Nov 9 加，`graph.rs:139`）新，**运行时支持 read-span**；我也给 `launch_pair` 加了 `rspan[2]` + submit 填 `dope_tp_writes.n_reads/reads`。
  - **真因**：`mul_mat_id` 的权重指针（gather，按 ids 选任意专家）在 kabi 里是 **whole data**——守卫把**整块 ggml 分配**当读区间。于是 ①任何**复制发射**（如 down 的 bf16 matmul、别层权重）只要读的权重和 split 的 gate/up 在同一 ggml buffer，其 whole-data extent 就横跨 split 区 → 复制发射读各异 → 拒；②即便我的配对发射，`check_declared`（`graph/tp.rs:424`）要求声明的读段**盖住** kabi 的 extent（=整 buffer），我声明的 [wq, half] 盖不住 → 会被拒 `tp_pair_mismatch`。
  - **真正的修法**：让 mul_mat_id 的 gather 权重声明**精确 extent**（每芯粒的半 buffer 大小）而非 whole data。机制参考 SET_ROWS 的**隐藏实参 `<指针>__extent`**（triton-dope 追加）。涉及 build_kernels.py 的 kernel 写法 + triton-dope 的 ABI 生成（我有 push 权限）。**这是下一步的核心活**，但较深：要搞清 triton-dope 怎么给 gather 指针定 extent、能否用 __extent 把它收窄到半 buffer。
  - 旁证：**down 专家 K=512 走 bf16 镜像**（非 split），它的 bf16 matmul 是复制发射，和 split 的 gate/up 同 buffer 时正是触发源之一。若把 down 也 split（需 bf16 列切分 + mul_mat_id_bf16 TP），可消掉这个复制发射源，但配对发射自身的 check_declared 问题仍在（还是要 __extent）。
- ⚠ **down 专家不切**：K=512 不满足 `npu_packed_u4` 的 `ne[0]%1024==0` → down 走 bf16 打包（2 B/权重、镜像、非平面），只有 gate/up 切。down 占容量不小，后续要么放宽 u4 的 K 限制、要么单独处理。
- **默认 TP=1 不受影响**（切分代码全门控在 tp2），35B 默认仍正确（ngl 34 验证）。
- 📋 **待办（任一）**：①确认/升级 npu3 的 dopeadapter 到支持 read-span 的版本（问 James-G）；②改 ABI 让 mul_mat_id 权重声明精确 extent 而非 whole data；③每个专家栈单独成 ggml buffer 使 whole-data extent 不跨栈。`h2d_on` API：`eager_capi.h:569`。
- **h2d_on 工作流坑**：和之前一样，`GGML_LOG_INFO` 被工具 sink 丢，调试要用 `fprintf(stderr)`；节点 dump（`GGML_NPU_DUMP_NODES`）已是 stderr。

### ⭐⭐ 2026-11-15（三）：优化调研 + ffn_down u4（解容量墙）+ 关键发现：NPU decode 每层慢于 CPU

**优化调研（两个 fork 挖 vllm-dope / FlagGems / perfchart / calBLAS）结论**：
- **decode 是带宽瓶颈**（perfchart：M=1 矩阵单元只用 7% 算力 283/4096）；DDR 长连续读 99.5 GB/s，512B 行只 64、<4KB 只 24 → **布局连续性是最大杠杆**。
- 最该抄：①TP 的正确做法（一族全成对发射、不让复制发射读 split buffer——正好解我 whole-data 卡点）②MoE 专家 block-panel 布局（板上读快 2.14-2.80×）③u4 codes 改 FlagGems 的 `[K/64,N/16,4,16,8]` 让 64 K 连续（我们现在 32 K、55-72 GB/s vs bf16 95）④小算子融合（rms/rotary/silu/qk_norm，FlagGems 现成，真省作业）⑤gate+up+silu/整个 MoE 融成 1-2 作业（省中间物化重读）。FP8 只对 prefill 值。
- **融合负结论修正**：大矩阵乘融合无效（计算>>发射开销），但**小算子融合 + 省物化的融合有效**。

**✅ 做了 ffn_down u4（提交 `537b4c262`）**：放开 `npu_packed_u4` 的 K%1024→专家栈 K%256 即可。ffn_down(K=512) 从 bf16(2.0 B)改 u4(0.625)，**省约 14 GB → 35B 全部 40 层装进单芯粒（34→19 GB），容量墙消失、不再需要双芯粒 TP 解容量**。xs 组和行 K=512 时只 32 B 不满 64 → 补齐到 ngp=32 组（分配/sg/sse/sst/sxs）。dense 小权重(共享专家 down,ne[2]==1)仍 bf16。输出逐字正确。

**⚠⚠ 关键发现（颠覆假设）：NPU decode 每层比 CPU 慢 ~2.5-3ms**。实测 35B：
  | ngl | decode token/s | 说明 |
  |---|---|---|
  | 24 | **8.74** | 更多层在 CPU |
  | 34 | 6.90（down bf16 时 6.84）| |
  | 40 | 6.24 | 全层 NPU |
  **层越往 CPU 放越快** → "部分 offload 是最大拖累"是错的，CPU 层在帮忙。down-u4 让 NPU 层只快 1%（K=512 省的字节被固定开销吃掉）。
  → **真正让 decode 快起来，必须把 NPU 单算子（带宽/布局）优化到比 CPU 快**，这是上面调研的 ②③④⑤（深改、未做）。快速改动动不了大盘。当前 NPU decode 还没到"值得用"的程度；全层上板（ngl 40）要等单算子优化后才占优。

### ⭐⭐⭐ 2026-11-18 凌晨：Qwen-Image 2.1 在 NPU 上 350 → 148 s（2.4×），追平/略快于 CPU，详见 `~/Code/work/AIinfra/multimodal/进度.md`「夜间优化」与 `夜间计划.md`
- 一键：npu3 `bash ~/workspace/llama-npu/qwen_image.sh "提示词"`。最佳开关：`GGML_NPU_MM_BM=128 GGML_NPU_FA_TOKN=q64_t128 SD_FA_NOPAD=1 GGML_NPU_SWIGLU_BLOCK=2048`，`-t 8`，图录放开。
- 关键教训：①非 llama.cpp 前端（sd.cpp）不会查 `ggml_backend_dev_get_extra_bufts`，权重落普通缓冲区 → 我们的 MUL_MAT 全拒 → 要在前端补"按矩阵乘支持选额外缓冲区"；②sd.cpp 用 `ggml_backend_sched_set_tensor_backend` 强钉节点，会把主机指针直接交给后端 → 后端加主机张量暂存；③FA 的 f16 mask 行须 64 字节整倍；④16×16 的 FA prefill 小块在长序列上全是每步固定开销，换 q64_t128 + 无 mask 版；⑤纯逐元素/搬运算子（NORM、CONT、CONCAT、PAD）上 NPU 不比 CPU + 拷贝快；⑥calcc 访存合同：偏移须"根视图 + 一次子视图"、mask 须逐维前缀，`tl.minimum` 钳下标会被拒。
- 新 kernel：`mul_mat_packed_bf16_xbm{32,64,128}_tn*`、`fattn_tok_bf16_d128_q*_t*`、`fattn_tokn_bf16_d128_q*_t*`、`swiglu_f32_b{1024,2048}`、`norm_f32`、`cpy_rows3_f32`、`cpy_rows3t_f32`（均已编进 npu3 `m2/out-new`）。

### ⭐⭐ 2026-11-17 晚：多模态生成跑通（音频 Qwen3-TTS、图片 SD1.5），详见 `~/Code/work/AIinfra/multimodal/进度.md`
- 音频：`llama-tts` + Qwen3-TTS-1.7B bf16，主干 NPU、mmproj CPU 可用（16.7 s vs CPU 12.8 s）。纯 CPU 要 `-dev none`。
- 图片：stable-diffusion.cpp 用我们的 ggml（`SD_USE_UPSTREAM_GGML` + `SD_GGML_SOURCE_DIR`），UNet 放 NPU 出图正确（377 s vs CPU 176 s）；VAE 放 NPU 段错误未查。
- 为 sd.cpp 加了主机张量暂存（`GGML_NPU_STAGE`，未提交）：sd.cpp 强制钉节点到 NPU，绕过调度器拷贝。
- 下一步：Wan2.1-T2V-1.3B 视频。

### ⭐⭐ 2026-11-17：64-K 复测、TP 开销拆解、几处更正（详细数据见 `~/Code/knowledgebase/Qwen3.6-35B-A3B.md` 第 13 章）
- **TP 真实开销**（8B BF16，消融 A 单芯粒 / B TP=2 全复制 / C TP=2 默认 + journal 逐链计时）：C 是 1.39×，理论上限 1.92×。
  损失：**复制执行的非矩阵乘工作 71%**、两芯粒作业固定开销 17%、k/v 不切 7%、交换 4%。切分矩阵乘已打满 DDR。
  **o / down 早已按列切**（`ggml-npu.cpp:2034` 注释过时），**不需要 all-reduce**；dopeadapter 只有交换（all-gather）和广播。
  下一步首选：**注意力按头切**（照 vllm-dope `tensor_parallel.py`），只改后端。
- **和 TP 互斥**：gate/up 融合（`:2419`）、64-K（`:2126`）、u4 prefill 不切（`:2214`）。量化、MoE、图切碎、关图重放、prefill、长上下文都削弱 TP 收益。
- **64-K**：prefill +42/+33/+23%（24/517/1525 token），decode −5%，逐字一致；默认关，适合长输入短输出。
- **`-ngl 34` 更正**：35B `n_layer_all=41`（含 MTP 头），输出层也算一层 → 第 0–7 层 CPU、第 8–39 层 + 输出层 NPU（不是"34/40"）。
- **MTP/投机解码**结论汇总、编译器 / dopeadapter 改动清单也在第 13 章。
- 实验脚本：`/tmp/tpcost_local.sh`（消融）、`/tmp/jparse.py` / `/tmp/jcmp.py`（解析 dopeadapter journal.bin）、`/tmp/k64rep_local.sh`；服务器上结果在 `/tmp/tpo/`、`/tmp/k64rep.out`（/tmp 会被清，关键数字已进 knowledgebase）。

## M3/M4 学到的（2026-11-09）

- **⭐ 低比特权重的硬件事实（2026-11-09 读 docc/calcc 源码，详见下面几条）**：
  - 搬运引擎 dm3（L1B -> VB）只会在搬运时展开 **4 位**码（u4/s4 -> s8/bf16，`docc/crates/calisa/isa/isa.md:3692`），**没有 int8 的读取时加宽**；int8 -> bf16 只能走向量单元逐元素的 `v.dtypecvt`，所以 Q8_0 在线反量化快不起来（7.9 GB/s 就是这一档）
  - `q.w8tobf16`、`q.w4tobf16` docc **永久拒收**（`calq/README.md:98-99`，两次舍入）；真正落成片上原语的只有 `q.u4tobf16`
  - FP8 快是因为矩阵单元右操作数**直接吃 fp8**（`calcc/crates/core/src/lower.rs:409-418`），不用加宽
  - 合同限制在 calcc-triton（新版 dope-opt 已并进 calcc）：`calcc/crates/triton/src/pass/contract.rs:470-477` 只放 sitofp i32->f32、`:479-487` uitofp 只放 i4->bf16；calcc 核心层其实收 i8->f32（`tile/generic.rs:474`）。放宽合同只能省约 25%
  - docc aaa56c49 起列主序 rhs 已收 int8（`calvx_to_calt.rs:6316`）；calcc 新版有 `dope-row-window-shapes` 等 pass 缓解「窗口不许降秩」
  - `unpack_u4`：TTIR 定形串 -> calcc `pass/unpack_u4.rs` 改成 i4 窗口读 + uitofp；硬约束：每段 i4 窗口码数是 **1024 的整数倍且紧排**（`tile/generic.rs:637`）；group=32 在编译器层可行（FlagGems 限 64/128 是它自己的版式）
  - **路线**：Q4_K 走 u4（自己把 6 位打包的 scale/min 解成每 32 个 K 一组的 bf16）；**Q8_0 / Q6_K 可拆成高低两个 u4 平面**（q+128 = 16*hi + lo，w = 16d*hi + d*lo - 128d），两次 u4 矩阵乘，读 1 字节/权重；或者转 fp8（有损）复用 FlagGems mm_fp8
- **⭐ decode 矩阵乘的真瓶颈（2026-11-09 深夜）**：M=1 时 tl.dot 照样按 16 行算（矩阵单元实测约 283 MAC/拍/核，16 行 tile ≈ 30 G 权重/s，与权重几位无关）。要让编译器把矩阵指令缩到 1 行，**激活必须以 bf16 直接带掩码 load 后喂 tl.dot**（`mask = rm < tl.minimum(M, 1)` 或 M 为 constexpr 1），f32 load 再 `.to(bf16)` 会造出满 16 行的 tile、缩不了。缩行后 bf16 打包权重约 95 GB/s（DDR 两核读峰值 99.5），4 位权重再快约 1.8 倍（8B 4096x4096：bf16 0.377 ms、u4 0.205 ms），Q8_0 拆两平面与 bf16 持平（不值得）。后端：`mul_mat_packed_bf16_xb1_tn*` + 一次 `cpy_f32_bf16` 把激活转进 scratch 2（连续 MUL_MAT 同输入只转一次），8B 3.21 -> 4.00 token/s
- **生产 kernel 改用新工具链编**：`source toolchain-new/activate-patched.sh; python build_kernels.py out-new`（m2/out-new），全部 36 个都编得过，新 docc 编的 bf16 矩阵乘本身就快约 10%；运行仍用 c-direction 的 dopeadapter
- **calcc/docc 本地补丁 `llama-dope/fma-per-block`**（ks1-vm `toolchain-new/repos/{calcc,docc}`，未推）：bf16 fma 收「每个 16x16 块各自的 16 个行标量」（scale 形状 `[g, 4, 16]`），这样每步 64 个 K、每 32 个一组的 Q4_K/Q8_0 也能用；calcc `src/tile/generic.rs` fma_rows、docc `crates/calt/src/pass/calvx_to_calt.rs` fma_bf16（前几维并成组，同一条 v.ma）。补丁版工具链 `toolchain-new/activate-patched.sh`（DOPE_TOOLCHAIN_LOCK 指 `patched/toolchain.lock`）。要提 issue/PR 给 calcc（James-G）、docc
- **4 位矩阵乘实测（2026-11-09 夜，`kernels/mm_u4_bench.py`，新工具链编、旧运行时跑）**：
  - 新工具链在 `ks1-vm:~/workspace/llama-npu/toolchain-new/`（`source activate.sh`；calcc f1a97c8 + docc aaa56c49 + calcc-triton aa09935，dope-opt 已并进 calcc，不用编 LLVM）
  - **新版 dort（toolchain-new 里的 dopeadapter ff40d51a）打不开这块板**：板上是厂商固件 C920_main（rt 2.1 / ABI 1.0，drt 0x2010100），新 dort 要 DeviceRT，要重刷固件（共享板，不要自己刷）。**新 docc 出的 ELF 用旧运行时（c-direction 的 dopeadapter）能跑**，所以编译用新环境、上板用旧环境（脚本先 `compile` 落盘再 `run`）
  - 单平面 u4（Q4_K 式，每 32 个 K 一组 scale/offset，bf16 `fma`）和双平面（Q8_0 拆 hi/lo）都**编得过、算得对**（相对误差约 1e-6）
  - **但不比 bf16 快**：8B 4096x4096 M=1：bf16 打包 0.62 ms、u4 0.79 ms、双平面 1.54 ms。去掉 fma、改 TN、M=1 特化（新 calcc 已能编）都不变 -> 瓶颈是**每步循环的固定开销**（每步 32 个 K 约 1.5 µs）
  - 每步改成 64 个 K 被拒：bf16 `math.fma` 只收「行标量形」，**一个 64-K 块的 4 个 16-K 子块必须共用 scale**（calcc 合同 5.5）-> 组大小必须 >= 64（这才是 FlagGems W4 只收 64/128 的原因），和 Q8_0/Q4_K 的 32 冲突
  - 同一循环体里两次「permute+reshape 喂 dot」被拒（转置结果被共用）：多平面要写成一次循环里的 runtime 平面循环
- **ISA 其实支持 int8 加宽**（complier/calvxus `SPEC-1.0.md`）：`q.cvt` 可在 i8/u8/fp8/bf16/i32/f32 等 11 种类型间任意互转；还有 `q.w8tobf16`（i8 码 x f32 scale，scale 是每行 `[N, 1]` 一个，和 Q8_0 每 32 个一个不同）、`q.u4tobf16`、`q.w4tobf16`、`q.fp8tobf16`。缺的是 dope-opt/calcc/docc 把 Triton 的转换接到这些指令上
- 编译链改动涉及：triton-dope（dope-opt，可推）、complier/calcc（可推，但编译和发布要 calculet cargo 注册表令牌）、calculet/docc（看不到）；结论是请 James-G 那边改，自己改至少要 calculet 令牌 + docc 读权限
- **int8 不能直接加宽**：dope-opt 的 sitofp 只认 i32 -> f32（`i8 -> bf16`、`i32 -> bf16` 都拒，E-TYPE）；Triton 会把 `.to(f32).to(bf16)` 合成一步，要中间夹一个 f32 运算（如乘 scale）才保得住
- **列主序视图只能直接当矩阵乘右操作数**（docc：「只收 bf16、目的 vcache 要被 m.load 读进 rhs」）：要先在向量单元上加工的码值，必须按 n 连续（行主序 `[K 块, N]`）摆，比如 `[K/32, N/TN, 32, TN]`
- 于是 Q8_0 在线反量化（int8 -> i32 -> f32 x scale -> bf16 -> dot）能编能算对，但只有约 7.9 GB/s，比 bf16 打包（约 36–55 GB/s）慢；M=1 当 constexpr 的版本 dope-opt 内部错误（「窗口不许降秩」）
- triton-dope 11-06 起有 `tl.extra.dope.unpack_u4`（4 位码硬件加宽），FlagGems `_dope/ops/mm_w4.py`（分组 64/128）、`mm_fp8.py`（fp8 -> bf16 直接 `.to`，每 64 个 K 一条矩阵指令后在向量单元乘 scale）是低比特的参考实现；服务器 c-direction 环境还是 11-03 的
- FlagGems `_dope/ops/mm.py` 的文档是矩阵乘的经验总结：累加器必须 `acc = tl.dot(a, b, acc)` 从循环前的零开始成链；逐元素运算第一个操作数会被就地写（`scale * p`、`bias + acc` 要把 scale/bias 放前面）；带掩码的向量读在设备上是独立循环，很贵
- **不带掩码的循环读，上界要写成 `N - TILE + 1`**：`for j0 in range(0, KV, TILE)` 里守卫推不出 KV 是 TILE 的倍数，按最后一块从 KV-1 起算，多读 TILE-1 行；张量贴着缓冲区末尾时（如 `-c 512` 时最后一层的 V cache）就报 `out_of_bounds`。写成 `range(0, KV - TILE + 1, TILE)`（FlagGems 同样做法）。2026-11-09 在 FA 的两个 kernel 上踩到
- 作业固定开销约 100 µs（设备侧），图录放只能省主机侧；0.6B 每步约 650 个作业，所以 0.6B 的 decode 下不去 65 ms 左右，要靠融合减少作业数

## M2 学到的（编译链 / 守卫的硬规则）

- **运行期行距 = 发射前提**：编译器把用作行距的整数实参标进 abi（`arg i i32 名 stride <元素字节>…`），守卫核「×元素字节是 64 的倍数、≥0、被写指针 ≠0」，不合格拒 `stride_invalid`。**列循环里的 `ne0` 也会被当成行距** → 行长必须是 64 B 的整倍数（f32 ne0%16，涉及 bf16 的 ne0%32）；行距 0 = 只读广播（拿来做 src1 单行广播）
- 偏移里别写 `%`、`//`：会把 `ne1` 一类变成行距，或者 dope-opt 直接拒（向量的取模偏移 E-FORM）→ kernel 一律 2D（行 × 行距），4D 张量在主机上能合并就压成 2D，不能就不接
- 每个 program 的条数（`rpp`）放进**写指针**的起点：一般没事；但 FA 里 `ipp` 被标成了行距 → 改成 `for it in range(pid, n, PROGS)`（步长必须是编译期常数）
- **作业是串行的**、一个作业两颗核 → 永远 grid=(2,)，一次 launch 一个作业，kernel 内部循环
- 写的位置依赖读到的数据（SET_ROWS）：一维窗口证不出两核不写同一个 32 B 段 → 按 vllm-dope kv_write 的写法用 2D 窗口（外层维运行期长度、内层静态），triton-dope 会**追加隐藏实参 `<指针>__extent`**（从该指针起可写的元素数），C 侧要自己补上
- 下标来自内存的读（GET_ROWS）abi 写 `whole data`：守卫把**整块分配**算作读区间 → 同一 buffer 里的输出被判 aliased_write，要走临时缓冲（模型里嵌入表在权重 buffer，不受影响）
- 数据 reshape 不行（CalVX 没有 reshape），只有贴着 load/store 的能折进投影；带运行期行距的广播（stride 0 视图）也不行 → FA 分成两个 kernel：prefill 用 `fattn_tok`（16 token × 1 头），decode 用 `fattn_head_g{2,4,8}`（一个 KV 头的 G 个 q 头 × 1 token）
- 值的 bitcast 不支持 → f16 掩码按位算术解码；NORM 模式 RoPE 要步长 2 的 load（E-FORM），Qwen 用 NEOX，先不做
- RoPE 的 cos/sin 用主机按 ggml 的 rope_yarn 预算的表（`GGML_NPU_ROPE_MAX_POS`，默认 65536 个位置），避开设备上近似的三角函数
- 编译诊断：异常的 `.diagnostics` 属性里有逐条原因，build_kernels.py 已打印

## M0 学到的（写后端必须遵守）

- **64 B 对齐**：kernel 指针必须 64 B 对齐；写访问的范围按 64 B 向上取整 → buffer 的 `get_alignment`=64，buffer 大小补齐到 64；**不能**在 `get_alloc_size` 里补齐（新版 ggml 断言 size ≤ nbytes）。视图偏移不对齐的 → `supports_op` 拒绝（用 `view_offs` 判断）
- **指针不许重叠**：docc 假设入口指针互不重叠，设备层守卫拒绝 `aliased_write`。ggml-alloc 经常让输出复用输入的地址（就地写）→ 每个逐元素算子都要有 **in-place 版本的 kernel**；部分重叠的走 `alloc_transient` 临时缓冲 + d2d
- **数值**：比较时用 `hwf32` 做逐位参照；test-backend-ops 的 NMSE 容差对 1 ulp 的差异没问题
- **开销**：ADD 4096 元素约 **486 µs/次**（16 个 program → 8 个作业 → 8 次 launch，约 60 µs/作业）。Python 侧 launch_jobs 约 2–3 ms。→ kernel 要设计成**少数作业、kernel 内部循环**（FlagGems 的做法），并尽早做图录放
- 嵌入 Python：`PyConfig.program_name` 指向 venv 的 python 就能识别 venv；`install_signal_handlers=0`；拿到函数表后 `PyEval_SaveThread` 释放 GIL；退出时 `atexit` 里关设备
- 设备只在设置了 `GGML_NPU_KERNELS` 且 `/dev/calculet0` 存在时才暴露，打开是惰性的（不会因为普通的 llama.cpp 运行而占用板锁）

## 环境现状（2026-11-09）

- 服务器 `ssh ks1-vm`，工作目录 `~/workspace/llama-npu/`
  - `llama.cpp/`：上游 master，提交 7d7f02875（b12211）；`build-cpu/` 是 CPU 参考版（Ninja Release）
  - `models/`：qwen2.5-0.5b-instruct-{fp16,q8_0,q4_k_m}.gguf（和厂商示例对比用）；Qwen3-0.6B-Q8_0、Qwen3-8B-{Q8_0,Q4_K_M}.gguf（主线）
- CPU 基线（16 线程，llama-bench，tok/s）：

  | 精度 | pp128 | tg64 |
  |---|---|---|
  | F16 | 2232 | 57.6 |
  | Q8_0 | 2140 | 110.7 |
  | Q4_K_M | 2124 | 145.2 |

- **Qwen3 CPU 基线**（同机 16 线程，tok/s；括号里是每 token 耗时）：

  | 模型 | pp128 | tg64 |
  |---|---|---|
  | Qwen3-0.6B Q8_0 | 1637 | 90.0（11 ms） |
  | **Qwen3-8B Q8_0** | 153 | **7.38（135 ms）** |
  | **Qwen3-8B Q4_K_M** | 215 | **12.26（82 ms）** |

  ⚠ 对比板上：vllm-dope 判卷 bf16 约 4.65 token/s、calBLAS FP8 约 5.05 token/s —— **目前 NPU 方案的 decode 比这台机器的 CPU 还慢**，M4 的性能目标至少要超过 CPU（Q8_0 高于 7.41、Q4_K_M 高于 12.2 token/s）
- Qwen3-8B 的张量类型：Q8_0 版 = q8_0 ×254 + f32 ×145；**Q4_K_M 版只有 q4_K ×217 + q6_K ×37** + f32（比 Qwen2.5-0.5B 简单，只需要两种 K 量化 kernel）
- Qwen2 一次前向用到的 ggml 算子（= 第一阶段必须实现的集合）：
  `MUL_MAT`（每层 7 次 + output）、`GET_ROWS`、`ADD`（含 bias）、`MUL`、`RMS_NORM`、`ROPE`、`SWIGLU`、`FLASH_ATTN_EXT`、`SET_ROWS`（写 KV，f16）、`CPY`/`DUP`，以及不需要计算的视图类算子 VIEW/RESHAPE/PERMUTE
- Q4_K_M 文件实际包含的张量类型：Q4_K、Q5_0（多数）、Q6_K、Q8_0、F32。**一个 "Q4_K_M" 模型就需要 4 种量化格式的 kernel**

## 目标模型（2026-11-09 用户确认）

**以 Qwen3-8B 系列为准**。原因：自研栈（vllm-dope 判卷、calBLAS）验证得最充分的就是 Qwen3-8B，kernel 和板上结果都能直接对比。
- 开发调试用 Qwen3-0.6B（同架构，体积小），验收用 Qwen3-8B（Q8_0、Q4_K_M；以后需要 BF16 的话，从 HF 原始权重转出来）
- 板上参照：vllm-dope 判卷 bf16 整图约 2.27 token/s，成链后约 4.65；calBLAS Qwen3-8B-FP8 约 5.05 token/s；厂商 calbin 方案待测
- NAS 上已有的 Qwen3-8B 权重：`/mnt/nas241/dopamine/models/hf/Qwen--Qwen3-8B-FP8`、`/mnt/nas241/dopamine/weights/qwen3-8b-{fp8-20261030,i8-20261107}`（自研栈的格式）

## 厂商 SDK 位置（cal-llama / cal-vllm）

`/mnt/nas241/dopamine/models/calbin-vendor/_delivery-hualai-sftp-20260921/sdk315/smg_release_v3.1.5-beta.1_2d5e8969_20260915/v3/3.1.5-beta.1/`
- `docs/`：cal-llama安装与使用手册.md、cal-vllm安装与使用手册.md、错误码、calrt-features.md、版本说明与已知问题.md、SDK快速入门手册.md
- `payload/images/`：podman 镜像 calculet_llama_v2.1.5(-debug)_*.tar.gz、calculet_vllm_v1.1.5_*.tar.gz
- `payload/runtime/`：libcalrt（deb + pycalrt whl）、calcorert
- `payload/examples/`：minimodels（Qwen2.5-0.5B、Qwen3-VL-4B calbin）、vllm_models（DeepSeek-R1-Distill-Qwen-7B calbin）
- 另有 `/mnt/nas241/dopamine/calrt/`（emmett 放的 libcalrt.so.1.0.2、qwen30b_server 等）

## 可用的板上产物（2026-11-09 盘点；dort/docc 不改源码，直接用产物）

| 产物 | 位置 | 状态 |
|---|---|---|
| docc 0.4.1 (fc34e599) + calcc 0.3.0 (c98df0c) | `ks1-vm:~/workspace/c-direction/tools/dope-toolchain-linux-x86_64-c98df0c-fc34e599/bin/` | ✅ 可用（就是 toolchain-dist 2026-11-02 的发布版） |
| dopeadapter 轮子（dort 静态链接在里面，能驱动真板） | toolchain-dist Release `2026-11-02-core-wheel-linux-x86_64`；c-direction 的 envs/compiler 里已经装好 | ✅ 可用 → 设计中的方案 B（嵌入 Python） |
| **libdort.so + dort_kernel.h** | 只在其他人的私有 home 目录（emmett、joey），普通权限读不到；toolchain-dist 和 NAS 上都没有 | ❌ **用户说需要时再开权限**；不要用 sudo 去别人目录拿 |

## 关键事实（来自 dopeadapter / torch-dope / vllm-dope / calBLAS 调研）

- **设备入口**：dopeadapter 的 C 接口 `eager_capi.h`（`dope_api` 函数表）在生产环境里只能从 Python 扩展 `dopeadapter._rt` 的 PyCapsule 取，而且没有 open/close；staticlib（`crates/eager-capi`，特性 `c-symbols`）有 open，但写死了 **fake 后端**。真板走 dort（calculet/dort，私有仓库，需要令牌）。dort 另外发布了 `libdort.so` + `dort_kernel.h`（session_open/alloc/write/read、kernel_launch），API 细节未确认
- **kernel**：Triton → calcc → docc → `ccu0.elf` + `ccu1.elf` + ABI 记录 v2（文本）；`image_new` 加载，`launch` 发射。calcc 产出的 kernel 没有 grid 硬件支持，由主机把 grid 展开成逐个作业，`program_id`/`num_programs` 作为隐藏的 i32 实参追加。一个作业固定用两核
- **开销**：每个作业设备侧约 100 µs，主机侧约 180 µs → **必须用图录放 + 成链**（record_begin…graph_replay）。参考：Qwen3-8B decode 约 4.65 token/s
- **数据类型**：**没有 f16**；只在 f32 上计算，bf16 只存不算；矩阵乘只有 bf16×bf16→f32（aligned16）；VU 的 f32 不符合 IEEE（exp/rsqrt 是查表近似）；fp8/int8/int4 只存储，用 `q.*` 指令反量化
- **内存**：池默认 256 MiB，可以用 `pool_bytes` 调大；kernel 的指针实参必须 **64 B 对齐**（DDR 读不对齐会**静默读错**）；同芯粒内的 d2d 会经主机中转（慢）；`addr>>40` 是芯粒号
- **纯 C 通路**：`libcalblas.so`（calBLAS/cffi，头文件 `calblas.h`）只计算「发射计划」`calblas_plan`（kernel 名、两核 ELF、实参、读写范围），**不碰设备**；发射用 `libdort.so` 的 `dort_kernel_launch`（`calblas_arg` 与 `dort_kabi_arg` 布局相同）。全程不需要 Python。kernel 按「形状档」（profile）在编译期特化，表里没有的形状返回 `CALBLAS_NOT_SUPPORTED`，由调用方回退。现有入口：conv2d/layout/attention/transpose/group_norm/convert/pick/argmin（sd15 档），**还没有 matmul、rms_norm**
- **决定（2026-11-09，用户）：kernel 不用 calBLAS，全部用 Triton + triton-dope 写。** 原因：calBLAS 缺 matmul 和 rms_norm（llama-dope 最核心的两个算子），而且它的 kernel 本来也是 Triton/calcc 链产出的，走它只是多一层形状档约束。calBLAS 只当参考实现和性能对标看
- **可复用的 kernel**：FlagGems dope 分支（add/mul/silu/softmax/rsqrt/mm/index_select/copy…）、vllm-dope 的 KV 写入与注意力 kernel（页大小 64）、calBLAS `linear!`（w4/w8/fp8/i8，但 STATUS 显示大量编不出、数值未验证）
- **厂商 cal-llama**（NAS SDK v3.1.5 的 docs/cal-llama安装与使用手册.md）：**不走 ggml**，直接用 CalRT 跑离线编译的整模型 calbin（W8A8-W4AF16），GGUF 只用来提供词表；llama-cli 不支持。**只能作为性能对标，不能作为架构参考**。CalRT（libcalrt）是整模型粒度的接口，没有单 kernel 发射

## 待确认 / 阻塞（问用户或相关负责人）

1. dopeadapter 能否提供真板（dort）的 C 构建（staticlib 带 dort 后端 + open）—— 决定长期方案
2. calculet 组织（dort、docc）的读权限 / cargo 令牌
3. ~~toolchain-dist Releases 的下载权限~~：2026-11-09 实测能下载（HTTP 200）。但上面只有 2026-11-02 一版工具链（calcc c98df0c + docc fc34e599）；triton-dope 最新（11-09，带 `unpack_u4`）锁的是 calcc f1a97c8 / calcc-triton aa09935 / docc aaa56c49，**没有发布**，服务器上也没有 → 要请 James-G 发一版配套工具链，或者拿 calculet 令牌自己编 calcc、拿 docc 二进制
4. **`fma-per-block` 补丁可能不必推了**：post-scale 落地后 Q4_K 不再需要「每个 16×16 块各自的行标量」这个能力（scale 改成作用在累加器上）。等集成完确认没有别的用处，就不用给 calcc/docc 提 PR 了
5. **板子是共享的**：常被 `agentos-inference.service`（AgentOS npu4 演示线，消费方是 joey 的 webdemo）占着，**真正持 flock 的是它下面的 `calculet-reasoner`**。借还流程见记忆 `ks1-board-lock`——只 unload 模型、不停服务（HTTPS 管理接口 `https://127.0.0.1:4001/api/admin/models/{unload,load}`，`curl -sk`），比 `systemctl stop` 轻得多。**抢占前要有人授权**；机器上没有 `dort` 命令，查占用用 `flock -n` + `sudo fuser`
6. **llama-server 还没验证**（任务书明确要求支持 server 服务）；代码还没推 Gitea（建议 inference/llama-dope）
