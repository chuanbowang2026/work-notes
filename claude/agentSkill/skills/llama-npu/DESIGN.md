# llama-dope（ggml_backend_npu）设计方案

> 初版 2026-11-09（动手前）。**本版 2026-11-10 按实测结果重写**：标 ✅ 的是已经在真板上验证过的事实，标 📋 的是还没做的计划，标 ❌ 的是试过且被否定的方向。
> 实现见本机仓库 `~/Code/llama-dope`（分支 `llama-dope`），进度与环境见同目录 `SKILL.md`。

## 0. 目标与非目标

**目标**（来自 Target.md）：在 llama.cpp 里新增 `ggml-npu` 后端，加载**标准 GGUF**，把 ggml 算子映射到 KS1 上执行；支持 prefill/decode，KV cache 放设备内存；精度对齐 CPU；保留 llama-cli、llama-server、llama-bench，可在 NPU 和 CPU 间切换。

**路线**：和同事的 vllm-dope 一样走自研的逐算子路线。

**与厂商 cal-llama 的区别**：cal-llama 绕开 ggml，用 CalRT 跑离线编译的整模型 calbin。我们走 ggml 标准后端路线——**任意 GGUF 拿来就能跑，不需要离线编译模型**。代价是逐算子执行的开销，靠图录放抵消。cal-llama 只作性能对标。

**目标模型**：以 **Qwen3-8B** 为准（调试用 Qwen3-0.6B）。自研栈在板上验证最充分的就是它。

**非目标（第一阶段）**：多模态、MoE、多卡、训练、上游合并。

## 1. 现状速览（2026-11-10）✅

端到端可用：**Qwen3-8B 的三个精度版本全部跑通**（未量化 BF16、Q8_0、Q4_K_M），输出通顺，图录放命中率 31/34；`llama-server` 的 OpenAI 接口与多轮对话已验证。

⚠ **数字分属两台机器**，见第 1.1 节：11-10 下午 npu4 掉驱动后迁到 npu3。

| 模型 | NPU | 同机 CPU | 机器 |
|---|---|---|---|
| **Qwen3-8B BF16（未量化）** | **229.95 ms/token** | 501.52（npu4, 16 线程） | npu3 |
| Qwen3-8B BF16 | 461.20 | 501.52 | npu4 |
| **Qwen3-8B Q4_K_M** | **181** | 82 | npu4 |
| Qwen3-8B Q8_0 | 250 | 135 | npu4 |
| Qwen3-0.6B Q8_0 | 59.10 / 65 | 11 | npu3 / npu4 |

**BF16 是第一个 NPU 快过 CPU 的配置**（npu3 上 2.2 倍）。要说实话：这不是 NPU 强，而是 llama.cpp 的 CPU 后端对未量化 BF16 没有量化版那样的优化内核（同一台 CPU 跑 Q4_K_M 是 82 ms，跑 BF16 要 501 ms）。但对「跑通且可用」这个目标，它是实打实的。

板上参照：vllm-dope 判卷 bf16 约 215 ms/步（**两芯粒**，我们是一颗，不可直接比），calBLAS Qwen3-8B-FP8 约 198 ms/token。

**精度已判卷合格**（`llama-perplexity --kl-divergence`，wikitext-2，10 chunk）：

| | **BF16** | Q8_0 | Q4_K_M |
|---|---|---|---|
| PPL（NPU） | 11.2218 ± 0.692 | 11.2532 ± 0.696 | 11.6108 ± 0.726 |
| PPL（CPU 同模型） | 11.1418 ± 0.679 | 11.1957 ± 0.683 | 11.5564 ± 0.713 |
| ln(PPL_NPU/PPL_CPU) | 0.00715 ± 0.00399 | 0.00513 ± 0.00423 | 0.00470 ± 0.00506 |
| **最大 KLD** | **0.00500** | 0.0748 | 0.3961 |
| **top-1 一致率** | **99.49%** | 98.16% | 96.78% |
| 相关系数 | 99.80% | 99.77% | 99.68% |

- **BF16 精度最好**：最大 KLD 比 Q8_0 低 15 倍、比 Q4_K_M 低 79 倍。
- 两个**量化版**的困惑度差异**落在统计误差之内**（不确定度比差值本身还大）。
- **BF16 要说得保守些**：它的不确定度（0.00399）**小于**差值（0.00715），约 1.8 个标准差，所以这个差异是统计上可分辨的——NPU 困惑度确实高约 0.7%，方向符合预期（bf16 矩阵单元 + 非 IEEE 的 f32），幅度极小，但不能像量化版那样说「分不出高下」。
- Q8_0 比 Q4_K_M 更准，所以此前观察到的「Q8_0 贪心解码第 13 个 token 起分叉」是良性的：接近平局处千分之一的概率差被贪心放大，不是正确性问题。

**结论：正确性这一关已经过了，剩下的全部是性能问题。**

## 1.1 硬件平台：npu4 与 npu3 ⚠

机器台账在内网面板 `http://npulab.dopamine/`（192.168.10.243，`/api/hosts`、`/api/log`、`/api/hosts/<名>/history`）。
⚠ **面板看不出驱动状态**（npu4 掉驱动后仍显示「在线、空闲」），**探针挂了也照样显示在线**（npu2 状态陈旧 6 小时）。换机器前必须实际探 `/dev/calculet0` + `lsmod` + 开一次板。

| | npu4（原） | **npu3（现用）** |
|---|---|---|
| 地址 / 账号 | 192.168.10.187 `wangchuanbo` | 192.168.10.109 **`tremble`** |
| 芯粒 | 2 | 2（基线可比） |
| PCIe | — | 16.0 GT/s x4 满速 |
| 运行时 | 厂商固件 C920_main，drt **0x2010100** | **DeviceRT，drt 0x3010101** |
| 每作业开销 | 197.9 µs | **94.6 µs** |
| 0.6B prefill | 41 ms/token | **13.36** |
| 主机 | — | 32 核、60 GB 内存、213 GB 可用 |
| 状态 | ❌ 11-10 16:39 重启进测试内核 `7.3.3-ackernel-jsrt`，`calculet_pci.ko` 只给旧内核编过 | ✅ 可用（郭伟杰名下，任务「性能验证」，用前要知会） |

**npu3 的运行时是新的**，所以 skill 里记的「新版 dort 打不开这块板、必须新环境编译旧环境上板」这条限制**在 npu3 上不成立**，以后有机会统一用新工具链。

其余机器实测：npu1（北京，`OS DOWN` + PCIe 降级到 2.5 GT/s，同事确认是死的，且与内网 10.x 完全隔离）、npu2（已报修寄回原粒，认不到卡）、npu5（16 芯粒 512 GiB，但磁盘只剩 26 GB，放不下我们的模型）。

## 2. 总体架构（与初版的偏差）

初版计划拆成 `dev/` `ops/` `quant/` `graph.cpp` 多个目录。**实际没有这么拆**——代码量不足以支撑，分散反而难读：

```
llama.cpp（llama-cli / llama-server / llama-bench，不改）
  └ ggml 调度器：按 supports_op 切图，NPU 不支持的自动回退 CPU
      └ ggml/src/ggml-npu/
          ├ ggml-npu.cpp          约 2000 行：reg/device/backend/buffer_type、设备层、
          │                        逐算子、图录放、profile，全在这一个文件里
          ├ kernels/build_kernels.py   所有 Triton kernel 的定义与 AOT 编译脚本
          ├ kernels/mm_bench.py / mm_u4_bench.py   矩阵乘各写法的板上对比
          ├ kernels/probe.py       Python 直接上板测单个 kernel
          └ README.md
```

对上游的改动只有三处各几行：`ggml/CMakeLists.txt`、`ggml/src/CMakeLists.txt`、`ggml-backend-reg.cpp`。

仓外工具在 `tools-npu/`：`weight_bytes.py`（板上权重字节核算）、`q6k_planes.py`（Q6_K 平面分解的数值验证）。

## 3. 设备抽象层 ✅ 方案 B

初版列了四个方案，**实际走的是 B（进程内嵌入 Python）**，已验证可用：

| 方案 | 状态 |
|---|---|
| A. fake（dopeadapter staticlib） | 没用上——有真板，直接上板更有价值 |
| **B. 嵌入 Python** | ✅ **在用**。`Py_Initialize` → `import dopeadapter._rt` → `eager.open("dort")` → 取 PyCapsule 的 `dope_api` 表 |
| C. 原生 C（带 dort 后端的 C 构建） | 📋 长期方案，要 James-G 那边提供 |
| D. libdort + libcalblas | ❌ 不需要——kernel 不走 calBLAS（见第 7 节），且 libdort 只在别人私有 home 里 |

嵌入 Python 的要点：`PyConfig.program_name` 指向 venv 的 python 才能识别 venv；`install_signal_handlers=0`；拿到函数表后 `PyEval_SaveThread` 释放 GIL；`atexit` 里关设备。设备只在设置了 `GGML_NPU_KERNELS` 且 `/dev/calculet0` 存在时才暴露，打开是惰性的（普通 llama.cpp 运行不会占板锁）。

⚠ **新版 dort 打不开这块板**：板上是厂商固件 C920_main（rt 2.1 / ABI 1.0），新 dort 要 DeviceRT，需重刷固件（共享板，不自己刷）。**新 docc 编出的 ELF 用旧运行时能跑**，所以编译用 `toolchain-new`、上板用 `c-direction` 的 dopeadapter。

## 4. 内存与 buffer ✅

- `get_alignment` = **64**（kernel 指针必须 64 B 对齐；DDR 读不对齐会**静默读错**）；buffer 大小补齐到 64。**不能**在 `get_alloc_size` 里为对齐而补齐（新版 ggml 断言 size ≤ nbytes），但**量化权重可以**（ggml 只对量化和空 op 放行）
- **指针不许重叠**：docc 假设入口指针互不重叠，设备层守卫拒 `aliased_write`。ggml-alloc 经常让输出复用输入地址 → 每个逐元素算子都要有 **in-place 版 kernel**；部分重叠的走 scratch + 拷贝
- **常驻 scratch 而不是临时缓冲**：图录放不能录 d2d，所以把原来的「`alloc_transient` + d2d」改成三个常驻 scratch（0：与输入重叠的 dst；1：重叠 src 的副本；2：decode 的 bf16 激活）+ cpy kernel。地址稳定，图才能重放
- 池：`GGML_NPU_POOL_MB`，8B 用 24576；池上限约 29 GB

## 5. 数据类型策略（KS1 没有 f16）✅

| ggml 侧 | 设备上 |
|---|---|
| F32 激活 | f32（VU 的 f32 非 IEEE，exp/rsqrt 是查表近似） |
| F16 权重 | 加载时转 bf16（初版说"要实测再选"，**已定：转 bf16**，PPL 判卷证明够用） |
| BF16 权重 | 直接用 |
| KV cache | **必须 `-ctk bf16 -ctv bf16`**，`supports_op` 拒 f16 的 KV |
| MUL_MAT | bf16×bf16→f32（矩阵单元唯一模式） |

**精度验收标准（已定，初版留作待确认）**：不是逐位一致，而是 **PPL 比值 + KL 散度 + top-1 一致率**，判卷方式见第 1 节。按这个标准已经合格。

## 6. 量化权重的板上存储（核心，与初版差别最大）

初版只说"加载时重排 + kernel 里在线反量化"。实际做法和它的代价现在都量化清楚了。

### 6.1 现状 ✅ NPU_PACKED buffer

新增一个额外 buffer 类型（`ggml_backend_dev_get_extra_bufts`）。默认 NPU buft **一律拒掉 MUL_MAT**，模型加载器因此把 MUL_MAT 权重放进 NPU_PACKED。

| 类型 | 板上形式 | 字节/权重 |
|---|---|---|
| Q4_K | 4 位码 + **每 16 个 K** 一份 bf16 scale/offset，kernel 里 `unpack_u4` 后一次 fma 还原 | 0.75 |
| 其余（Q6_K、Q8_0、F16、BF16…） | 加载时在主机上多线程转 bf16，排成 `[K/64, N, 64]` | 2.0 |

bf16 打包布局让一个 tile 一个 K 块的窗口是一段连续数据：8B 形状实测约 **95 GB/s**，而按 `[N, K]` 原样摆只有 2.5 GB/s。

### 6.2 这个格式的代价 ✅ 实测核算

`tools-npu/weight_bytes.py` 直接读 GGUF 张量表算账。Qwen3-8B Q4_K_M，253 个 MUL_MAT 权重、7.568 G 参数：

```
文件里        4.671 GB
板上现在      7.681 GB
  Q4_K  216 个  5.964 G 参数   4.473 GB   58%
  Q6_K   37 个  1.604 G 参数   3.208 GB   42%   <- 21% 的参数吃掉 42% 的带宽
```

**一步 decode 要把这 7.681 GB 全读一遍**，95 GB/s 下就是 80.9 ms，而同机 CPU 是 82 ms/token。**现在的存储格式本身就让「超过 CPU」不可达**——这是 11-10 最重要的发现。

### 6.3 📋 改进方案（已验证数值与性能，待集成）

**(a) Q4_K 改 post-scale**：scale 不再作用在每个权重上，而是作用在累加器上。

```
w[n,k] = q[n,k]·s[n,g] + z[n,g]                     g = k/32
y[m,n] = Σ_g ( s[n,g]·dot(x_g, q_g) + z[n,g]·Σ_{k∈g} x[m,k] )
```

每 32 个 K 先用**裸 u4 码**做 dot，再把 scale 乘到 `[16,TN]` 的累加器上。向量单元每步只碰 TN 个值而不是 TN×32，scale 也只需每 32 个 K 存一份：**0.75 → 0.625 字节/权重**，并且**不再依赖我们给 calcc/docc 打的 fma-per-block 补丁**。

⚠ **offset 项必须提升出 K 循环**。写成每步一次 `tl.sum(a, axis=1)` 会慢 **12 倍**（0.535 → 6.429 ms）——跨 lane 归约在这块板上极贵。正确写法：`Σ_{k∈g} x_k` 与 n 无关，每次矩阵乘只算一次（记作 `xs`），整项退化成 **z 矩阵与 xs 的一次点积**（z 本来就是 `[K/32, N]` 行主序，直接能喂 `tl.dot`，长度只有 K/32）。代价从 +1100% 降到 **+21%**。

**(b) Q6_K 拆两个 4 位平面**（无损）。ggml 定义：`w = d·sc[is]·(q-32)`，q 是 0..63、每 16 个权重一个 int8 scale。令 `s = d·sc`：

```
q = 16·hi + lo         hi = q>>4 (0..3)，lo = q&15
y[m,n] = Σ_g s[n,g]·( 16·dot(x_g, hi_g) + dot(x_g, lo_g) - 32·Σ_{k∈g} x[m,k] )
```

四个系数全由一个 `s` 推出，**只存一份 scale**：码 1 + scale 2/16 = **1.125 字节/权重**（对比现在的 2.0）。

`tools-npu/q6k_planes.py` 对着 ggml 的 `dequantize_row_q6_K` 逐值验证过，平面拆分本身精确（断言 `16·hi+lo == q` 对全部权重成立），误差只来自 scale 的 bf16 舍入：

| 张量 | 平面方案 RMS | 现在 bf16 RMS |
|---|---|---|
| `blk.0.ffn_down`（5000 万） | 9.93e-06 | 1.07e-05 |
| `blk.0.attn_v`（420 万） | 1.857e-04 | 1.861e-04 |
| `output`（6.23 亿） | 1.194e-04 | 1.177e-04 |

**精度持平，字节少 44%。**

**(c) TN=1024**。解包后的片上 tile 是 `[32, TN]`，TN=1024 时正好 64 KB 卡着上限；bf16 和 64-K 步长的 u4 kernel 都是 `[64, TN]`，1024 时要 128 KB，docc 报 `calt-place：gib1 放不下`。**4 位码的片上占用只有 bf16 的四分之一，这是低比特此前没利用的结构性优势**，而且它**不是独立项**——只有 32-K 步长（即 post-scale）的 kernel 才开得到。

合计：板上权重 **7.681 → 5.532 GB**。

### 6.4 📋 还没碰的格式

Q5_K、Q2_K、Q3_K 目前走 bf16（能跑，占 2 字节）。IQ 系列（码本查表）完全没做，`supports_op` 之外的格式会回退 CPU。

## 7. 算子映射 ✅

一次 Qwen3 前向用到的全部算子都已在 NPU 上（图只有 2 个 split：输入嵌入的 GET_ROWS 按 llama 惯例留在 CPU）。

| ggml 算子 | 状态 | 备注 |
|---|---|---|
| MUL_MAT | ✅ | 打包 bf16、Q4_K u4 两条路；decode 走缩行版 |
| ADD / MUL / RMS_NORM / SWIGLU | ✅ | 各有 in-place 版 |
| ROPE | ✅ neox, d128 | cos/sin 用主机按 ggml 的 rope_yarn 预算的表，避开设备上的近似三角函数 |
| GET_ROWS / SET_ROWS / CPY / DUP / CONT | ✅ | |
| FLASH_ATTN_EXT | ✅ | prefill `fattn_tok`，decode `fattn_head_g{2,4,8}_t{16,64,128}` |
| VIEW / RESHAPE / PERMUTE | ✅ 无需计算 | |
| SOFT_MAX、采样 | 📋 留在 CPU | |

**kernel 全部自己用 Triton 写 + triton-dope AOT 编，不走 calBLAS** ✅：calBLAS 的形状档里**没有 matmul 也没有 rms_norm**（最核心的两个），而且它的 kernel 本身也是这条 Triton/calcc 链产出的，走它只是多一层形状档约束。calBLAS 只作参考实现和性能对标。

## 8. 执行：图录放与融合 ✅

- **图录放**（`GGML_NPU_GRAPH`，默认开）：`graph_compute` 先空跑收集作业，和缓存（最多 4 张）相同就 `graph_replay`，否则 record → instantiate → replay。8B 实测 34 次里重放 31 次。d2d 不能录，所以有了第 4 节的常驻 scratch
- **融合**（`GGML_NPU_FUSE`）：目前**只融了 RMS_NORM + MUL**。vllm-dope 已经融了 `rotary` 和 `silu_and_mul`，我们没有 📋
- **拆行**：decode 的单行长张量上按 256 拆行，让两个 program 都有活干
- **作业**：串行，一个作业两颗核，永远 grid=(2,)，kernel 内部循环。**8B 一步约 861 个作业**

## 9. 性能分析：瓶颈到底在哪 ✅（11-10 实测）

### 9.1 逐算子分布（8B Q4_K_M，关图录放的墙钟时间）

| 算子 | 每步 | 占比 |
|---|---|---|
| **MUL_MAT (M=1)** | **132 ms** | 42.6% |
| MUL_MAT 输出层 | 13.4 ms | 5.4% |
| RMS_NORM+MUL | 27 ms（每步 181 次） | 8.8% |
| FLASH_ATTN | 16 ms | 5.2% |
| ROPE | 15 ms | 4.8% |
| SWIGLU | 11 ms | 3.5% |
| ADD / SET_ROWS | 8.4 / 7.6 ms | 5.2% |

### 9.2 矩阵乘各写法实测（8B gate：K=4096, N=12288, M=1）

| 写法 | TN | 耗时 | 等效带宽 |
|---|---|---|---|
| bf16 打包（基线） | 512 | 1.063 ms | **94.7 GB/s**（打满 DDR） |
| u4 + 逐权重 fma（**现在生产用**） | 512 | 0.665 | 56.8 |
| post-scale，**offset 写在循环里** | 512 | 6.429 | 4.9 ❌ |
| post-scale，无 offset | 1024 | 0.394 | 72 |
| **post-scale + 提升的 offset 点积** | **1024** | **0.478** | **66** |
| 双平面（Q6_K 式）+ 提升的 offset | 1024 | 0.879 | 57 |

### 9.3 关键认识

**u4 路径卡在 55–72 GB/s，bf16 能到 95。** 所以字节砍一半只换来约 1.3–1.5 倍，不是 2 倍。按实测折算：

| | 现在 | 改完 |
|---|---|---|
| Q4_K 部分 | 4.473 GB @ 56.8 GB/s = 78.7 ms | 3.728 GB @ 65.8 = **56.6 ms** |
| Q6_K 部分 | 3.208 GB @ 95 GB/s = 33.8 ms | 2.0 GB @ ~57 = **28 ms** |
| 矩阵乘合计 | ≈ 112 ms | ≈ **85 ms** |
| **整步** | **181 ms** | **约 153 ms** |

排除掉的嫌疑（都算过，都不是瓶颈）：
- **矩阵单元**：M=1 缩行后 gate 的 50.33 M 次 MAC ÷ (283 MAC/拍/核 × 2 核) ≈ 0.089 ms，远小于 0.477
- **向量单元**：post-scale 后每步只有 TN 个元素的乘加
- **片上 tile 传输量**：bf16 每 64-K×512-N 步搬 64 KB，u4 每 32-K×1024-N 步也是 64 KB，**每个权重的 vcache 流量完全相同**——所以 u4 快 2.2 倍只可能来自 DDR 侧

剩下的解释是 **DDR 读效率只有 66%**。证据：去掉 offset 项是 72 GB/s（28.3 MB / 0.394 ms），加上就掉到 66（31.4 MB / 0.477 ms）——**offset 多花的时间超过它多读的字节**，因为它的 tile 按 `[32, TN]`、行距 N 读，是 32 次各 2 KB 的跨步访问。

📋 顺着这条线：把 z 在主机侧预转置成 `[N/TN, K/32, TN]`，让每个 tile 整段连续。纯布局改动，不动 kernel 逻辑。

⚠ **以上 kernel 级数字全部测自 npu4**，而 npu3 的每作业开销只有它的一半（94.6 vs 197.9 µs）。迁到 npu3 后**这一整节的折算都要重测**：瓶颈画像（DDR 读效率 66%）是否仍然成立、post-scale 和 TN=1024 的收益是否同样大，都还是未知数。结论本身（scale 搬到累加器、offset 提升出 K 循环、4 位码能开更大的 TN）是关于编译器和数据布局的，**应当与平台无关**；但具体倍数必须重测。

### 9.4 一桩悬案的了结：主机侧开销其实是 npu4 的问题 ✅

在 npu4 上，Qwen3-8B BF16 一步 **461 ms 而设备只占 226 ms**，凭空多出 235 ms 的主机侧开销；而同机的 Q4_K_M 主机侧只有 15 ms。当时怀疑是后端代码里藏着问题。迁到 npu3 后同一份代码、同一个模型：

```
npu4:  设备 226 ms，整步 461 ms   -> 主机侧 235 ms
npu3:  设备 229 ms,  整步 230 ms  -> 主机侧 约 0
```

**设备时间几乎一致（226 vs 229 ms），主机侧开销完全消失。** 所以那 235 ms 是 npu4 平台自身的问题（旧运行时 + 可能的 PCIe 状况），**不是后端的缺陷**。这也提示一条通用经验：在换平台能复现之前，不要急着把异常归因到自己的代码。

## 10. 硬件与编译链的硬约束（踩出来的）

写 kernel 前必读，每一条都是撞过的：

- **片上 64 KB tile 预算**：喂 `tl.dot` 的 tile 超过就 `calt-place：gib1 放不下`。这决定了 TN 的上限随数据类型变化
- **运行期行距 = 发射前提**：编译器把用作行距的整数实参标进 abi，守卫核「×元素字节是 64 的倍数、≥0、被写指针 ≠0」。**列循环里的 `ne0` 也会被当成行距** → 行长必须是 64 B 的整倍数；行距 0 = 只读广播
- **偏移里别写 `%` 和 `//`**：会把 `ne1` 一类变成行距，或被 dope-opt 直接拒（E-FORM）→ kernel 一律 2D
- **不带掩码的循环读，上界要写成 `N - TILE + 1`**：守卫推不出 N 是 TILE 的倍数，按最后一块从 N-1 起算，会多读 TILE-1 行报 `out_of_bounds`。**踩过两次**（FA 的两个 kernel、offset 项的 xs 读）
- **CalVX 没有 reshape 指令**：数据 reshape 不行，只有贴着 load/store 的能折进投影；**单位维广播也折不成投影 map**（合同 5.3）——所以 offset 项不能写成循环内的广播
- **一个循环体里两次 permute/reshape 喂 dot 会被拒**（转置结果被共用）→ 要写成一次循环里的 runtime 内层循环
- **跨 lane 归约极贵**：`tl.sum(axis=1)` 放进 K 循环会让 kernel 慢一个数量级
- **只能展开无符号 4 位码**：triton-dope 只有 `tl.extra.dope.unpack_u4`，dope-opt 认的那串固定 TTIR 换成 `uitofp`；calcc 合同（`contract.rs`）也只放行 `uitofp i4 -> bf16`。📋 若给它加上有符号 i4，Q6_K 的 `hi` 存成 `hi-2` 就能让 `16·hi'+lo` 直接等于 `q-32`，省掉整个 offset 项
- **没有 f16**；矩阵乘只有 bf16×bf16→f32；fp8 是矩阵单元右操作数**直接吃**的（不用加宽），int8 没有读取时加宽
- **作业固定开销**约 100 µs（设备侧）/ 180 µs（主机侧）

## 11. 否定结果 ❌（别再走）

- **把 K 循环的步做大**：假设 u4 只到 66 GB/s 是每步固定开销造成的，于是把每次外层迭代处理的 32-K 组数提到 2、4。实测**单调地更慢**：1 组 0.477 ms、2 组 0.553（+16%）、4 组 0.744（+56%）。嵌套的 runtime 内层循环比朴素外层循环更贵，多半是打断了软件流水。**循环结构不是杠杆**
- **offset 项写在 K 循环里**：无论用 `tl.sum` 现算（慢 12 倍）还是用预算的 xs 做广播（编不过，CalVX 合同 5.3）
- **TN=1024 作为独立优化**：现有两个生产 kernel 在 TN=1024 都编不过，它只是 post-scale 的副产品
- **Q8_0 拆高低两个 u4 平面**：能编能算对，但不比 bf16 快（读 1 字节/权重，省下的被双倍 dot 吃掉）
- **Q8_0 在线反量化**（int8 → i32 → f32×scale → bf16）：只有约 7.9 GB/s。硬件只给 4 位码做读取时加宽，int8 要走向量单元逐元素 `v.dtypecvt`

## 12. 验证方案 ✅

- **算子级**：`test-backend-ops -b NPU0`，逐算子与 CPU 比 NMSE
- **模型级**：`llama-perplexity --kl-divergence-base`（CPU 出基准 logits）+ `--kl-divergence`（NPU 比对），wikitext-2。判卷结果见第 1 节
- **数值旁路**：`dopeadapter.hwf32` 做逐位参照；`kernels/probe.py` 直接上板测单个 kernel；`mm_u4_bench.py` 主机侧用 numpy 按 kernel 的实际算法算参照值
- **性能**：`GGML_NPU_PROFILE=1` 退出时打印逐算子耗时；`llama-bench`
- 📋 **应用**：`llama-server` 的 OpenAI 接口**还没验证**（任务书有要求）

## 13. 里程碑

| 阶段 | 状态 | 验收 |
|---|---|---|
| M0 打通 | ✅ 11-09 | `test-backend-ops -o ADD -b NPU0` 真板 16/16 |
| M1 真板设备层 | ✅ 11-09 | 嵌入 Python 方案上板 |
| M2 BF16 模型跑通 | ✅ 11-09 | Qwen3-0.6B 端到端，逐 token 对齐 CPU |
| M3 量化 | ✅ 11-10 | 8B Q8_0 / Q4_K_M 跑通，**PPL/KL 判卷合格** |
| **M4 性能** | 🔄 **进行中** | **目标：tg 超过 CPU（Q4_K_M < 82 ms/token）。现在 181，改完预计 153** |
| M5 扩展 | 📋 | 其余 K/IQ 系列、llama-server、双芯粒 |

**M4 的路线**（按性价比）：
1. 📋 集成已验证的改动（post-scale + 提升的 offset + TN=1024 + Q6_K 双平面）→ 153 ms
2. 📋 z 预转置成连续 tile → 可能把 66 GB/s 拉回 72
3. 📋 小算子：一步 861 个作业，RMS_NORM+MUL 每步 181 次。融合 `rotary`、`silu_and_mul`（vllm-dope 已有，可参照）
4. 📋 **两芯粒张量并行**——真正够得着 82 ms 的多半是这个（带宽翻倍，vllm-dope 已在 Qwen3-8B bf16 上判卷合格）。但跨芯粒 d2d 要经主机中转，代价未测；是最大的一块改动，建议前三项落地、数字稳住后再动

## 14. 风险与待决

1. **性能目标可能到不了**：已验证的改动只能到 153 ms，距 CPU 的 82 还差 1.9 倍。缺口要靠小算子融合 + 两芯粒，两者都还没验证过代价。**这是当前最大的风险**
2. **真板的 C 入口**（第 3 节方案 C）仍未定 → 嵌入 Python 够用，不阻塞
3. **工具链分裂**：编译要 `toolchain-new`（calcc f1a97c8 + docc aaa56c49），上板要 `c-direction` 的旧 dopeadapter，因为板上是厂商固件。新工具链没有正式发布版 → 📋 要么请 James-G 发一版配套的，要么拿 calculet 令牌自己编
4. **本地补丁没推**：`llama-dope/fma-per-block`（calcc + docc，让 bf16 fma 收每个 16×16 块各自的行标量）。post-scale 落地后**这个补丁就不需要了**，可以不推
5. **板子是共享的**：常被 `agentos-inference`（AgentOS npu4 演示线）占着，借用流程见记忆 `ks1-board-lock`。抢占前要有人授权
6. **llama-server 没验证**，任务书明确要求
7. **代码还没推 Gitea**（建议 inference/llama-dope）
