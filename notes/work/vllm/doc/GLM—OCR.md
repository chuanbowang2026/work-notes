# GLM-OCR 在 vllm-dope 上

> 2026-11-23 开始，11-23 晚结束这一轮。模型 `zai-org/GLM-OCR`，单芯粒，npu3 真板。11-26 整理。

## 0. 一览

| 项 | 现状 |
|---|---|
| 跑通 | 离线（`LLM.chat`）与 `vllm serve`（OpenAI 接口）都在真板上跑通 |
| 精度（A14） | 两张图与 HF transformers CPU bf16 贪心**逐 token 相同**（每一步优化后都对过）；视觉注意力不逐位（对 f32 SDPA 差 7e-4），按验收手册噪声底待研发确认；CER 未测 |
| 性能 | 一页文档图（896×448，输出 77 token）**9.0 s**：TTFT 6.1 s、decode **25.9 token/s**（整步录图）。首跑是 187.7 s |
| 吞吐 | serve 并发 1 / 2 / 4 = 6.4 / 7.4 / 8.2 页/分钟（视觉编码器的 prefill 串行） |
| 代码 | vllm-dope 分支 `tremble_glmocr`，8 个提交（11-26 已推到 gitea `inference/vllm-dope` 的独立分支，未进 main） |
| 剩余瓶颈 | 视觉编码器 prefill（约占一页的 2/3），卡在 kernel / 编译器层面（注意力片上缓冲、逐元素代码生成） |

## 1. 模型

GLM-OCR 是智谱（zai-org）开源的文档 OCR 多模态模型，MIT 许可，技术报告 arXiv 2603.10910。
做正文、公式、表格、印章、代码类文档的识别与结构化抽取，支持中、英、法、西、俄、德、日、韩。

**结构**（GLM-V 的编码器 – 解码器）：CogViT 视觉编码器 → 带 token 下采样的连接器 → GLM-0.5B 语言解码器。
训练加了多 token 预测（MTP）和全任务强化学习，检查点带一层 MTP（可做投机解码）。

**用法**（提示词固定）：
- 文档解析：`Text Recognition:`、`Formula Recognition:`、`Table Recognition:`，输出原文 / LaTeX / 表格；
- 信息抽取：提示词给一份 JSON 模板，输出填好的 JSON。

官方完整流水线是两段：PP-DocLayout-V3 先做版面分析切区域，再把各区域交给 GLM-OCR，最后拼成 Markdown（官方 SDK `github.com/zai-org/GLM-OCR`）。
直接调模型只做单区域 / 整页识别。官方成绩：OmniDocBench V1.5 综合 94.62；速度（GPU，单副本单并发）PDF 1.86 页/s。

| 项 | 值（config.json） |
|---|---|
| 架构 | `GlmOcrForConditionalGeneration`（`glm_ocr`），vLLM 0.32 / transformers 5.19 原生支持 |
| 参数 | 官方称 0.9B；safetensors 1.325B（含 MTP 层与词表），BF16 单文件 2.65 GB |
| 文本解码器 | 16 层，hidden 1536，FFN 4608，16 q 头 / 8 KV 头（GQA），头宽 128，词表 59392 |
| 文本位置编码 | M-RoPE（t、h、w），`mrope_section [16, 24, 24]`，**GPT-J 式成对旋转** |
| 视觉编码器 | 24 层，hidden 1024，FFN 4096，16 头 **MHA**，头宽 64，q/k 带 RMSNorm，二维轴向 RoPE（neox、转一半） |
| 图像切块 | patch 14×14，2×2 合并 ⇒ 一个图像 token = 28×28 像素；最多约 12K 个图像 token |

**一次请求**：
1. 主机预处理：缩放、切 patch，聊天模板展开图像占位 token；
2. 视觉编码器：24 个 ViT 块，**非因果全注意力**，一张图一条序列（896×448 的图 2048 个 patch）；
3. 图像嵌入替换占位 token，M-RoPE 给图像 token 按（t、h、w）编位置；
4. GLM-0.5B prefill + 贪心 decode。

负载形状：prefill 重在视觉编码器（长序列、MHA、头宽 64）；decode 是 0.5B 小模型，带宽小、发射多，主机开销占比高。

## 2. 容量与芯粒数

- 权重 2.65 GB；KV 每 token 64 KiB（16 层 × 2 × 8 × 128 × 2 B），一页 A4 + 4K 输出约 0.6 GB；视觉激活峰值 0.4–0.8 GB。单请求合计 4–5 GB。
- **1 颗芯粒足够**（池上限约 29 GB），剩下的给 KV，可并发约 30–40 个页面请求。
- 不建议 TP（模型小、跨芯粒 21 GB/s）。要吞吐就多副本；但**同一块板上两个进程各开一颗芯粒不行**（见附录 B）。

## 3. 改动（vllm-dope 分支 `tremble_glmocr`，基于 integ6 `1eef590`）

ks1-vm `~/workspace/glm-ocr/vllm-dope`；11-26 已推到 gitea 同名分支（未进 main）。合计 16 个文件 +728 / −30 行（产品代码 8 个、测试 8 个）。

| 提交 | 改了什么 | 为什么 | 数值 |
|---|---|---|---|
| `c4925e1` feat(platform) | 配置闸放行多模态模型的图像输入（视频、音频仍拒）；`validate_request` 收只带图像占位的请求 | 原来多模态一律拒 | — |
| `50a1ccc` fix(attention) | `forward_jit.py`：`num_queries_per_kv == 1` 时 `query_mask_1` 被折成 i1 标量，改成恒真的向量比较 | MHA 时 docc 报 `calvx.vec.fill` 出不了 ELF（以前的模型都带 GQA） | GQA 的 ELF 前后逐字节相同 |
| `97f4e64` perf(mm_encoder_attn) | 新增 `layers/mm_encoder_attn.py`：视觉注意力走插件分页注意力内核的非因果特化，每层临时分页 KV；`VLLM_DOPE_MM_ENCODER_ATTN=0` 关 | torch-dope 的 SDPA 拆成逐头 mm + softmax，softmax 每行约 80 µs，占设备 82% | 对 f32 SDPA 最大误差 0.00074 |
| `5344288` perf(mrope) | 原生 mrope 件不收的二维位置，在主机表里取 cos/sin，一步一次 | 上游每层 `cos_sin_cache[positions]` 二维下标没有设备件，整张表回退（每页 1250 次、65 s） | 与上游逐位相同 |
| `cc493b3` perf(embed_table) | 多模态模型的词嵌入在主机镜像里取行 | 真板 `index_select` 件带两核锁槽，设备层拒（E-ABI），每步整张 182 MB 表回退；假后端不查这条 | 逐位相同 |
| `36649ec` perf(mrope) | 一次前向只取一次 cos/sin；GPT-J 旋转改成 `X·C + (X·R)·S`（R 是成对交换的选择矩阵） | `x[..., ::2]` 跨步切片设备不收，每层回退 | 逐位相同 |
| `30f987b` perf(mrope) | cos/sin 由替身 `prepare_rope_positions` 在图外暂存进常驻缓冲（`STAGE_HOOKS`），前向只切缓冲 | 读回位置是同步，录不进图；这样解码能整步录图 | 逐位相同 |
| `7c45136` perf(apply_rotary) | 新增 `layers/apply_rotary.py`：视觉旋转用同形张量 + 选择矩阵；`VLLM_DOPE_APPLY_ROTARY=0` 关 | 视觉旋转每层 54.6 → 47.9 ms | 逐位相同 |

测试：改了 `test_platform_config`、`test_validate_request`、`support/vllm_scenarios`、`test_attention_non_causal_chain`、`support/non_causal_chain_run`；
新增 `test_mm_encoder_attn`、`test_mrope_gptj_swap`、`test_apply_rotary`。全套（假后端，-n 8）10642 过、595 跳、4 败：
2 例在 integ6 基线上同样失败，2 例是并发负载下超时、单独跑过。

**不在 vllm-dope 里的本地补丁**（只打在 npu3 / ks1-vm 的拷贝里，没进任何仓）：
- FlagGems `runtime/backend/_dope/device_params.py`：`GEMS_DOPE_MAX_PROGRAMS=2` 时逐元素的 grid 封成一个作业（配 `FLAGGEMS_CACHE_DIR` 另放缓存）。
  原来按块数开 grid，一次 `cat` / `mul` 发成百上千个作业（每个约 60 µs 固定开销）。板上 6 类逐元素与 CPU 逐位相同。**这一项要不要提 PR 待定。**
- FlagGems dope softmax 改循环行版（新旧逐位相同）：视觉注意力换路后已不在热路径，不留也行。

## 4. 结果（npu3 真板，单芯粒）

测试图：6 行英文文档 896×448（prompt 524 token，含 512 个图像 token），贪心，输出 77 token。排除首编（预热一次后测）。

| 步骤 | TTFT | prefill | decode | 一页 |
|---|---|---|---|---|
| 首跑（回退全放） | — | — | — | 187.7 s（含首编） |
| ① M-RoPE 主机取表 `5344288` | 106 s | 4.9 token/s | 3.2 token/s | 约 130 s |
| ② 视觉注意力走分页注意力 `97f4e64` | 11 s | 48 | 5.6 | 24.4 s |
| ③ 词嵌入主机镜像取行 `cc493b3` | 12.3 s | 43 | 6.8 | 23.5 s |
| ④ 逐元素 grid 封 2（FlagGems 本地补丁） | 6.4 s | 81 | 6.5 | 18.2 s |
| ⑤ GPT-J 旋转连续化 `36649ec` | 6.4 s | 81 | 9.1 | 14.7 s |
| ⑥ 解码整步录图 `30f987b` | 6.2 s | 84 | **25.9** | 9.2 s |
| ⑦ 视觉旋转选择矩阵 `7c45136` | **6.1 s** | — | 25.9 | **9.0 s** |

每一步都与 HF CPU 参照逐 token 相同。识别结果：
`Quarterly Report 2026 Q3 Revenue grew 12.4% to 3,580 million. Operating margin: 18.7 percent Net income was 642 million yuan. Headcount increased from 1,204 to 1,377. Outlook: steady growth expected in Q4.`

**serve**：同一张图两次请求结果一致、正确；同一张图重复请求命中缓存约 3 s。
并发 1 / 2 / 4 = 6.4 / 7.4 / 8.2 页/分钟：每页约 6 s 的视觉 prefill 串行，并发只摊薄了 decode。

## 5. 现在的瓶颈

一页 9.0 s ≈ 视觉 prefill 约 6 s + decode 77 token 约 3 s。prefill 设备时间约 5.6 s：

| 部分 | 时间 | 卡在哪 |
|---|---|---|
| 视觉注意力 | 约 2.3 s（约 2% 算力） | 128 行 / 页 128 的档要 530,944 B 片上缓冲，比上限多 6.5 KB；现在用 128 行 / 页 64。片上缓冲由 docc 放置决定，改 kernel 源码牵不动 |
| 视觉线性层 | 约 1.3 s（约 1.3 TFLOPS） | prefill 时每层切 32 个作业，M 方向不循环 |
| 视觉旋转 | 约 1.1 s | 逐元素 kernel 本身慢 |
| silu_and_mul | 0.5 s（一次 12 ms） | 同上；gate_up 带 bias、行数多，现有「gate_up 带 silu」融合用不上 |
| rms_norm | 0.35 s | 小算子固定开销 |

**逐元素慢是同一个根**：FlagGems 逐元素一次 200 万元素约 10 ms（约 1 GB/s），silu_and_mul 约 0.7 G 元素/s，离 DDR 带宽差两个数量级。
发射数已经很少，慢在 kernel 里面：Triton → calcc/docc 给向量单元出的代码在大张量上效率极低。这是编译器侧的问题。

## 6. 环境与怎么跑

- **代码**：ks1-vm `~/workspace/glm-ocr/vllm-dope`（分支 `tremble_glmocr`）。
- **ks1-vm 假后端**：`~/workspace/glm-ocr/env_fake.sh`（只读复用 `vllm-397b/.venv`）。真链测试另要 `DOPE_TOOLCHAIN_DIR=~/workspace/glm-ocr/toolchain`。
- **npu3 真板**：`/tmp/tremble-glmocr`，**tmpfs，重启即丢**（npu3 的 /home 只剩约 3.6 GB）。脚本与配置已备份到 ks1-vm `~/workspace/glm-ocr/npu3-files/`。
  - `.venv`：npu5 同一套轮子 + `sqlalchemy` + **`pip install -e vllm-dope`**（不 `-e` 装，平台插件不注册，报 `Device string must not be empty`）；
  - `env_board.sh`（会 `cd` 进 vllm-dope）、`board-hold.sh`（轮询板锁，空了占、跑 `board-run.sh`、跑完放锁）。
- **起服务**：
  ```bash
  bash /tmp/tremble-glmocr/serve.sh     # 端口 8000；板子被占就打印占用者并退出，不抢；已开 graph=decode、逐元素 grid 封 2
  # 起来的标志：日志里 "Application startup complete"（约 20 s）
  /tmp/tremble-glmocr/.venv/bin/python /tmp/tremble-glmocr/ocr.py <图片> ["Text Recognition:" | "Table Recognition:" | "Formula Recognition:"]
  # 停：serve 终端里 Ctrl-C 一次（温和退出、放锁）；用完清锁文件里的旧 pid：flock -n $L -c ": > $L"
  ```
  参数要点：`TORCH_DOPE_FALLBACK=allow`、`--limit-mm-per-prompt '{"image":1,"video":0}'`、单图上限 2048 个图像 token（约 160 万像素，大图等比缩小）、
  `--max-num-batched-tokens 2048`、`--kv-cache-memory-bytes 1G`。板子被占时可用 `serve-when-free.sh` 等空了再起。
- **网页演示**：`demo-start.sh` / `demo-stop.sh`（端口 8080）。
- **脚本**（`scripts/`）：`run_dope.py`（离线驱动，分开测 TTFT 与完整生成）、`ref_hf.py`（HF CPU 参照 → `runs/ref_*.json`）、
  `test_mm_attn.py` / `test_softmax.py` / `test_gems_grid.py` / `test_vrope_dev.py`（单件对拍，`TEST_BOARD=0` 上真板）、`bench_*.py`（单件计时）、
  `patch_gems_grid.py`（打 FlagGems grid 补丁）、`pyspy_top.py`（py-spy 折叠栈汇总）。
- **诊断**：npu3 上 `sudo /tmp/tremble-glmocr/py-spy record -p <EngineCore pid> --format raw`；`TORCH_DOPE_TRACE_BOUNCE=1` 列每种回退的原因与调用处；
  设备账看 `coverage_report`，发射日志看 `tools.journal_summary`。

板子：npu3 常被 sweet 的 sglang、hjs 的 multiserver 轮流占；npu4 板上是厂商固件 C920_main，dort 不认，要重刷 DeviceRT。

## 7. 下一步（按收益）

| 项 | 预期 | 难点 |
|---|---|---|
| 注意力 kernel 省 6.5 KB 片上缓冲，换 128 行 / 页 128 | 每层约 98 → 70 ms，每页省约 0.7 s | 要从 docc 的放置（calt-place）那一侧看，两种源码改写都试过不行 |
| FlagGems / calcc 逐元素代码生成的效率 | 视觉旋转、silu_and_mul、copy 合计 2 s 以上 | 编译器向量代码生成 |
| 视觉 MLP 的 silu_and_mul 融进 gate_up 尾巴 | 0.5 s | 带 bias、行数多 |
| 线性层 prefill 的 M 方向循环、少切作业 | 视觉线性层 1.3 s 的一部分 | — |
| 视觉编码器张量并行（tp=2 成对发射） | 视觉 prefill 约 5 → 3 s，一页 9 → 约 6.5 s | 几天；现有 TP 只照 Qwen 一族写 |
| 严格模式（去掉 `TORCH_DOPE_FALLBACK=allow`） | 正确性交付 | 剩下的回退要上设备或进放行名单 |
| 更大的对拍集（中文、表格、公式、拍照件） | 正确性交付 | 按 R3 口径批量判 |
| 整条流水线（serve + PP-DocLayout-V3 + 官方 SDK） | 与模型卡 1.86 页/s 同口径比 | — |
| MTP 投机解码 | decode 再快 | 插件现在只有 n-gram / DFlash |

## 附录 A：优化方法

每一步先看设备账与发射日志找大头，再动手；每一步与 HF CPU 参照逐 token 对拍，能逐位的单件先在 CPU / 假后端逐位核。
- 第一轮大头：`aten::index.Tensor_out`（M-RoPE 查表）回退 65 s → ①；
- 第二轮：`softmax_rows_kernel` 占设备 82%（一次 2048×2048 约 160 ms）→ ②；
- 第三轮：decode 墙钟 178 ms、设备只有 37 ms，主机开销是 5 倍 → 去回退（③④⑤）后整步录图（⑥）。

## 附录 B：做过但没进提交的实验

- **视觉注意力 128 键一页**：128 行一档要 530,944 B > 524,288 B 编不出；64 行一档时页 128 比页 64 快 27%，但不如现在的 128 行 / 页 64（97.7 ms）。
  两种省缓冲写法（非因果只按键掩；scale 预乘进 Q）在 CPU / 假后端逐位核过，板上仍放不下（后者反而要 577,024 B）。已撤回。
- **视觉旋转三种写法**（L=2048）：上游 54.6 ms、选择矩阵 47.9 ms（进了 ⑦）、二维两半直写 72 ms。慢在逐元素 kernel 本身。
- **双芯粒**：
  - 两个进程各开一颗芯粒不行：设备层一个进程一块板一个会话，开设备会清端队列，两个进程会互相清掉；
  - 同一进程 tp=1 两个线程分打 chip0 / chip1 是串行的（0.36 + 0.39 = 0.74 s，异步提交也一样）；
  - 只有 tp=2 的成对发射能并行，要给视觉编码器写 TP。想要吞吐翻倍，眼下更省事的是多块板各起一份 serve，前面加路由。
