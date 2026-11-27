# Qwen3-TTS 在 vllm-dope 上

> 2026-11-25 开始，11-26 跑通并优化一轮。模型 `Qwen/Qwen3-TTS-12Hz-1.7B-Base`（声音克隆，Apache-2.0），经 vLLM-Omni 0.32.0，单芯粒，npu3 真板。

## 0. 一览

| 项 | 现状 |
|---|---|
| 跑通 | `vllm serve --omni` 起服务，`/v1/audio/speech` 做声音克隆（参考音频 + 文字稿 → 24 kHz wav），英文、中文都通 |
| 性能 | 英文 6.88 s 音频用 **32.8 s**（RTF **4.8**），中文 7.44 s 音频用 32.8 s（RTF 4.4）。首跑 RTF 59.6；CPU 参照（16 线程）RTF 约 2 |
| 精度（A14） | **待确认**：码本前 5 帧与 CPU bf16 参照相同，第 5 帧起分岔，不逐位。CPU 参照自己 bf16 对 fp32 也在第 6 帧分岔，可作噪声底的依据，但按验收手册须由研发确认噪声底后才能判 |
| 代码 | vllm-dope 分支 `tremble_qwen3tts`（基于 `tremble_glmocr`），提交 `6b86554`（11-26 已推到 gitea `inference/vllm-dope` 的独立分支，未进 main） |
| 分工 | talker 在 dope 上；code predictor、声码器、参考音频编码器、说话人编码器在 CPU 上 |
| 剩余瓶颈 | 每帧约 0.38 s：talker 逐算子约 40%、CPU 声码器约 26%、CPU code predictor 约 17% |

RTF = 生成耗时 / 音频时长，< 1 才算实时：每帧（80 ms 音频）要在 80 ms 内出完。

## 1. 模型

Qwen3-TTS 是通义千问的语音合成模型，支持 10 种语言（中、英、日、韩、德、法、俄、葡、西、意）。
它用自研的 12.5 Hz 多码本语音 tokenizer，以「离散多码本语言模型」端到端出语音，不走 LM + DiT。
Base 版做**声音克隆**：给一段参考音频和它的文字稿，用这个声音读新文本。

| 部分 | 结构 | 作用 |
|---|---|---|
| Talker | Qwen3 式解码器：28 层、hidden 2048、FFN 6144、16 q 头 / 8 KV 头、头宽 128，交错 M-RoPE `[24, 20, 20]`，约 1.4B | 读文本与参考音色，每 80 ms 一帧（12.5 帧/s），每帧出第 1 个码本（词表 3072） |
| Code Predictor | 5 层、hidden 1024、FFN 3072、16 / 8 头 | 每帧再逐个出其余 15 个码本（词表 2048）；vLLM-Omni 里叫 eager_mtp |
| 声码器（speech tokenizer 解码器） | 8 层 Transformer（滑窗 72）+ 卷积上采样 8×5×4×3×2×2 = 1920 倍 | 每帧 16 个码本 ⇒ 1920 个采样点（24 kHz） |
| 参考音频编码器（Mimi）、说话人编码器（ECAPA） | 卷积为主 | 把参考音频编成码本（72 帧上下文）和音色向量，每请求一次 |

**一秒语音的工作量**：talker 12.5 步 decode + code predictor 187.5 步小 decode + 声码器 12.5 次。
所以 TTS 的负载是「大量极小的步」：每步算得少、发射多，固定开销占大头。

## 2. 容量

- 检查点 4.3 GB（含 speech tokenizer），bf16；
- talker 的 KV 每 token 112 KiB（28 层 × 2 × 8 × 128 × 2 B），一句话（参考 + 文本 + 生成）几百 token，配置给 1 GiB 足够；
- **1 颗芯粒足够**，配置里设备池给 12 GiB。

## 3. 接入方式

主线 vLLM 0.32 没有 qwen3_tts，官方支持在 **vLLM-Omni**，版本号与 vLLM 一一对应（vllm-omni 0.32.0 ⇔ vllm 0.32.0）。
vLLM-Omni 有自己的平台插件组（`vllm_omni.platform_plugins`），由平台类告诉它用哪个 worker。

- **只能单 stage**：vLLM-Omni 缺省把 talker 与声码器拆成两个 stage、两个进程。dope 的设备层一个进程一个会话，开设备会清端队列，
  两个进程不能同开一块板。所以用 `qwen3_tts_fused`：talker、code predictor、流式声码器都在一个进程里。
- **运行器组合**：`class X(DopeModelRunner, OmniXModelRunner)`，Dope 在外层。反过来不行：Omni 的 `execute_model` / `sample_tokens` 不调 super，
  Dope 的记账与采样包装会被整段跳过。
- **worker**：以 `DopeWorker` 为底（开设备、内存预算、热身都是 dope 的），经 vLLM 的 `_make_model_runner` 钩子换运行器，
  从 Omni 只带 `OmniWorkerMixin`。不继承 Omni 的 `OmniGPUWorkerBase`：它的 `init_device` 只认 cuda / musa。

## 4. 改动（vllm-dope 分支 `tremble_qwen3tts`，提交 `6b86554`）

ks1-vm `~/workspace/glm-ocr/vllm-dope`；11-26 已推到 gitea 同名分支（未进 main）。6 个文件 +565 / −1 行。

| 文件 | 内容 |
|---|---|
| `vllm_dope/omni/platform.py`（新） | `DopeOmniPlatform(DopePlatform, OmniPlatform)`：worker 指向下面两个；不支持 inductor / 图捕获；设备 `dope:0`；`detect()` 在当前平台是 dope 时返回类名 |
| `vllm_dope/omni/worker.py`（新） | `DopeOmniARModelRunner`、`DopeOmniGenerationModelRunner`；`DopeOmniARWorker`、`DopeOmniGenerationWorker` |
| `vllm_dope/omni/patches.py`（新） | 7 处补丁，只在设备是 dope 时生效（下表） |
| `vllm_dope/omni/__init__.py`（新） | 说明 |
| `vllm_dope/platform.py` | worker_cls 已是 `vllm_dope.*` 时不覆盖（否则 Omni 的 worker 会被换回）；加 `set_device`（Omni 的输出线程会调） |
| `pyproject.toml` | 入口 `[project.entry-points."vllm_omni.platform_plugins"] dope = "vllm_dope.omni.platform:detect"` |

| # | 补丁 | 原因 | 数值 |
|---|---|---|---|
| 1 | 单 stage 流式解码放行 dope | 上游只认 CUDA | — |
| 2 | 参考音频编码器（Mimi）放 CPU fp32 | 全是 conv1d；0 维 int64 在 FlagGems 件上出错；每请求只算一次 | — |
| 3 | 说话人编码器（ECAPA）放 CPU fp32 | 同上（conv1d + stft） | — |
| 4 | eager-MTP 快路放行，`eager_pre/post` 换纯 torch | 原 Triton kernel 读写 int64 指针，calcc 不收；单 stage 出 PCM 只挂在这条路上 | — |
| 5 | 流式声码器放 CPU：Transformer 算整窗（72 帧上下文），卷积段只喂最后 10 帧 | 上游是 CUDA/Triton 融合，没有 CPU 版；卷积的感受野只有几帧 | 与整窗解码差 ≤ 1 LSB（3e-5） |
| 6 | code predictor 放 CPU（bf16）+ 增量 K/V | 每帧 15 步 × 5 层的单 token 小算子，dope 上全是作业固定开销；上游增量 K/V 只在 CUDA 开，别处每步把 16 个位置重算 | 码本与放设备时相同 |
| 7 | 在 `OmniMRotaryEmbedding` 名下登记 vllm-dope 的 M-RoPE | vLLM-Omni 把 `MRotaryEmbedding` 换成子类，CustomOp 按类名找树外实现，认不上；talker 每层把整张表回退到主机取行 | — |

可调的环境变量：
- `QWEN3TTS_DECODE_CONTEXT`：声码器上下文帧，缺省 72；
- `QWEN3TTS_CONV_CONTEXT`：卷积段帧，缺省 10；
- `QWEN3TTS_CP_DTYPE`：CPU code predictor 的 dtype，缺省 bfloat16；
- `QWEN3TTS_CP_ON_DEVICE=1`：code predictor 回设备上跑；
- `QWEN3TTS_DUMP_CODES=<目录>`：把每个槽位的码本历史写成 `slot<k>.pt`，对拍用。

## 5. 结果（npu3 真板，单芯粒，11-26）

英文句 `Hello, this is Qwen three TTS running on the K S one N P U. It clones a voice from a short clip.`（6.88 s 音频），一次请求端到端：

| 步骤 | 耗时 | RTF | 说明 |
|---|---|---|---|
| 首次打通 | 410 s | 59.6 | 每帧约 4.7 s：CPU 整窗声码器 53%、dope 上的 code predictor 36%、talker 8% |
| ① 声码器卷积段只喂最后 10 帧 | 254 s | 36.9 | 整窗卷积每帧约 1 s → 约 0.1 s |
| ② code predictor 放 CPU + 增量 K/V | 113 s | 16.0 | code predictor 每帧约 1.8 s → 约 0.15 s |
| ③ M-RoPE 走 vllm-dope 实现 + `OMP_NUM_THREADS=16` | **32.8 s** | **4.8** | vLLM 缺省把 worker 压到 1 个线程，CPU 部分慢 3 倍多 |

中文句 `你好，这是在自研 NPU 上运行的语音合成模型，它可以用一小段录音克隆说话人的声音。`：7.44 s 音频，32.8 s，RTF 4.4。

**CPU 参照**（官方 `qwen-tts` 0.1.1，ks1-vm 16 线程，贪心）：

| 句子 | bf16 | fp32 |
|---|---|---|
| 英文 | 6.88 s 音频 / 14.3 s（86 帧） | 7.12 s 音频 / 36.1 s（89 帧） |
| 中文 | 7.68 s 音频 / 15.4 s（96 帧） | 7.84 s 音频 / 41.9 s（98 帧） |

**精度**（码本逐帧对拍，`scripts/cmp_codes.py`）：

| 比较 | 前几帧 | 第 1 码本（talker 出的）开始分岔 |
|---|---|---|
| dope 对 CPU bf16（英文、中文） | 前 5 帧基本相同 | 第 5 帧 |
| CPU bf16 对 CPU fp32（英文、中文） | 前 6 帧基本相同 | 第 6 帧 |

贪心自回归会把很小的数值差放大，分岔后各走各的。dope 的偏离与 CPU 自己换精度是一个量级；按验收手册，非逐位要按研发确认的噪声底判，**A14 记为待确认**。
第 0 帧有一个码本在两组比较里都对不上，可能是那一步 logits 接近并列。

试听（本机 `/tmp/qwen3tts-audio/`）：`en-7.wav`、`zh-1.wav` 是 NPU 的，`en-bf16.wav`、`zh-bf16.wav` 是 CPU 参照。

## 6. 现在的瓶颈

py-spy（每帧约 0.38 s）：

| 部分 | 占比 | 说明 |
|---|---|---|
| talker（dope） | 约 40% | 28 层逐算子 eager（packed gemm、RMSNorm、qk norm），没录图 |
| 声码器（CPU） | 约 26% | 每帧一次：Transformer 73 帧 + 卷积 11 帧 |
| code predictor（CPU） | 约 17% | 每帧 15 步 |
| 其他 | 约 17% | 采样、调度、拷贝 |

三部分是**串行**的：设备算 talker 时 CPU 闲着，CPU 算声码器时设备闲着。

## 7. 环境与怎么跑

- **代码**：ks1-vm `~/workspace/glm-ocr/vllm-dope`（分支 `tremble_qwen3tts`）。vLLM-Omni 0.32.0 源码（只读）在 ks1-vm `~/workspace/qwen3-tts/pkg/src/vllm_omni`。
- **CPU 参照**：ks1-vm `~/workspace/qwen3-tts`：
  - `.venv-ref`：官方 `qwen-tts` 0.1.1 + transformers 4.57.3 + CPU torch，与 vLLM 那套版本冲突，分开装；
  - `scripts/qwen3tts_ref.py <输出目录> bf16|fp32`；结果在 `runs/ref/`、`runs/ref-fp32/`（wav + `*.codes.pt`）。
- **npu3 真板**：`/tmp/tremble-qwen3tts`，**tmpfs，重启即丢**。脚本、配置、参照码本已备份到 ks1-vm `~/workspace/qwen3-tts/npu3-files/`。
  - 复用 GLM-OCR 的 `/tmp/tremble-glmocr/.venv`（`-e` 装着 vllm-dope；改代码后要同步到 `/tmp/tremble-glmocr/vllm-dope`）；
  - `pyover/`：vllm-omni 0.32.0（`--no-deps`）+ aenum、omegaconf、soundfile、diffusers、torchaudio 2.11.1（CPU 源）、av 等，经 PYTHONPATH 叠上去。
    里面还有一个手写的入口 `vllm_dope_omni_plugin-0.0.1.dist-info`；重装 vllm-dope 后入口由 `pyproject.toml` 提供，这个可以删；
  - `ckpt/Qwen3-TTS-12Hz-1.7B-Base`、`data/clone.wav`（官方示例参考音频）。
- **起服务**：
  ```bash
  bash /tmp/tremble-qwen3tts/serve_tts.sh            # 端口 8091；板子被占就打印占用者并退出，不抢
  # 起来的标志：curl localhost:8091/v1/models 里有 qwen3-tts
  /tmp/tremble-glmocr/.venv/bin/python /tmp/tremble-qwen3tts/scripts/tts_client.py out.wav English "Hello world."   # 打印音频时长、耗时、RTF
  ```
  `serve_tts.sh` 要点：
  - **`unset VLLM_PLUGINS`**：vLLM-Omni 按它过滤插件，只写 dope 会挡掉 Omni 自己的模型登记；
  - `OMP_NUM_THREADS=16`、`TORCH_DOPE_FALLBACK=allow`、FlagGems grid 封 2。

  配置 `qwen3_tts_dope.yaml`：单 stage、`enforce_eager`、贪心 + `repetition_penalty 1.05`、code predictor 不采样（与 CPU 参照一致）。
- **停服务**：API 进程收到 SIGTERM 后常挂住。先 `kill -TERM <vllm serve 的 pid>`，等 20 s 还在就 `kill -KILL`；
  然后清锁文件：`L=/opt/data/locks/board.lock; flock -n $L -c ": > $L"`。
- **对拍**：起服务前设 `QWEN3TTS_DUMP_CODES=<目录>`，请求后跑 `python -I scripts/cmp_codes.py <目录>/slot*.pt runs/ref/en-bf16.codes.pt`。
- **剖析**：`sudo /tmp/tremble-glmocr/py-spy record -p <StageEngineCoreProc 的 pid> --format raw -o x.raw`，再 `python3 /tmp/tremble-glmocr/scripts/pyspy_top.py x.raw`。

## 8. 下一步（按收益）

| 项 | 预期 | 说明 |
|---|---|---|
| CPU 部分与设备并行 | 每帧 0.38 → 约 0.2 s | 声码器解第 n 帧时，设备已经在算第 n+1 帧的 talker；code predictor 依赖当帧的 talker，只能与声码器重叠 |
| talker 整步录图 | talker 每帧约 0.15 s → 几十 ms | vllm-dope 已有图模式；要看 Omni 的 `execute_model` 与 eager-MTP 能不能录 |
| 声码器卷积段放设备 | 声码器每帧约 0.1 s 再降 | conv1d 要 torch-dope 收（现在只收二维卷积），或改写成 im2col + mm |
| code predictor 回设备并录图 | 每帧 15 步一次重放 | 要先有录图；CPU 版已够快，优先级低 |
| 并发（`max_num_seqs 4`） | 吞吐 | 还没测多路请求 |
| 采样模式（官方缺省 `do_sample`）、更多语言与长文本 | 正确性 | 现在只对过贪心、两句话 |

## 附录：打通过程中踩的坑

| 现象 | 原因 | 处理 |
|---|---|---|
| Omni 的模型找不到 | `VLLM_PLUGINS=dope` 把 Omni 自己的登记插件也过滤了 | `unset VLLM_PLUGINS` |
| `talker_stream_decode requires CUDA` | 单 stage 流式解码只认 CUDA | 补丁 1 |
| Mimi 编码器报 `self.dim() cannot be 0 to view Long as Int` | FlagGems 件对 0 维 int64 出错 | 补丁 2（放 CPU） |
| `Talker stream decode requires the fused eager-MTP path` | eager-MTP 快路只认 CUDA，Triton kernel 读写 int64 指针 | 补丁 4 |
| 流式声码器的 Triton kernel 编不出 | 按控制值取址，calcc 不收 | 补丁 5（CPU 解码器） |
| 「权重未初始化」 | 把 CPU 解码器挂成模块属性，被当成子模块登记 | 存进 `__dict__` |
| 输出线程 `NotImplementedError` | Omni 的 `NativeOutputWorker` 线程会调 `current_platform.set_device` | `DopePlatform.set_device` |
| 码本对拍错一位 | 参考音频的上下文是 72 帧，不是 73 | 对拍从第 72 帧起算 |
| torchaudio 的 .so 不匹配 | 版本与 torch 不配 | 从 CPU 源装 torchaudio 2.11.1 |
