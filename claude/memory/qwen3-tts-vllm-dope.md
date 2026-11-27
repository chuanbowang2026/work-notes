---
name: qwen3-tts-vllm-dope
description: 11-25 起的任务：在 vllm-dope 上做 Qwen/Qwen3-TTS-12Hz-1.7B-Base（经 vLLM-Omni 0.32.0）；工作区、参照、接入思路
metadata:
  node_type: memory
  type: project
  originSessionId: 07cf217e-cd12-4ac4-95da-bf50896e24b2
  modified: 2026-11-25T15:25:17.933Z
---

2026-11-25 用户要求「在 vllm-dope 上做」Qwen3-TTS-12Hz-1.7B-Base（声音克隆，Apache-2.0）。之前（11-17）llama.cpp 路线跑通过（NPU 16.7 s / CPU 12.8 s），用户点名要 vllm-dope。

- **路线**：主线 vLLM 0.32 没有 qwen3_tts；官方支持在 **vLLM-Omni**，它与 vLLM 版本号一一对应，**vllm-omni==0.32.0** 正好配我们钉的 vllm 0.32.0（transformers 要 5.16.1–5.20，我们 5.19 可以）。
  vLLM-Omni 有自己的平台插件组（`OMNI_PLATFORM_PLUGINS_GROUP`，`OmniPlatform.get_omni_ar_worker_cls / get_omni_generation_worker_cls`），昇腾的做法是 `OmniNPUWorkerBase(NPUWorker)` + 自写 AR / Generation runner（约 3800 行）。
  我们要写 `DopeOmniPlatform` + 把 vLLM-Omni 的 V2 runner（`worker_v2/omni_ar_model_runner.py` 等，约 7300 行，与 DopeModelRunner 同基类 V2 GPUModelRunner）和 DopeWorker / DopeModelRunner 组合起来。Tenstorrent 的 vllm-tt-plugin 做过同样的事（issue #180）。
- **结构**：Talker（Qwen3 式 28 层、2048、GQA 16/8、头宽 128，12.5 帧/s）→ Code Predictor（5 层、1024，每帧再 15 步，vLLM-Omni 里叫 eager_mtp）→ Code2Wav（speech tokenizer 解码器：8 层 Transformer 滑窗 72 + 卷积上采样 1920 倍，24 kHz）。deploy：`vllm_omni/deploy/qwen3_tts.yaml`，两个 stage（talker AR、code2wav generation），共享内存分块流式。
- **工作区**（ks1-vm `~/workspace/qwen3-tts`）：`ckpt/Qwen3-TTS-12Hz-1.7B-Base`（4.3 GB）、`pkg/src/vllm_omni`（0.32.0 源码，只读看）、`pyover/`（vllm_omni --no-deps 装在这，叠在 vllm-397b/.venv 之上，同 GLM-OCR 的做法）、
  `.venv-ref`（官方 qwen-tts 0.1.1 + transformers 4.57.3 + CPU torch 2.15，**和 vLLM 那套分开**，版本冲突）、`data/clone.wav`（官方示例参考音频）、`scripts/qwen3tts_ref.py`。
- **CPU 参照**（11-25，bf16、贪心 do_sample=False + subtalker_dosample=False，16 线程）：`runs/ref/`：en 6.88 s 音频 14.3 s（86 帧），zh 7.68 s 音频 15.4 s（96 帧），RTF 约 2；码本存成 `*.codes.pt`（[帧, 16]），dope 上按它逐 token 对拍。
- **进展（11-26）**：npu3 真板端到端跑通，英文句 RTF 59.6 → **4.8**（32.8 s / 6.88 s 音频），中文 4.4。代码在 ks1-vm `~/workspace/glm-ocr/vllm-dope` 分支 `tremble_qwen3tts`（11-26 已推 gitea 独立分支，提交 6b86554，未进 main），npu3 环境 `/tmp/tremble-qwen3tts`（`serve_tts.sh`、`scripts/tts_client.py`、`cmp_codes.py`）。
  关键坑：必须 `unset VLLM_PLUGINS`；`OMP_NUM_THREADS=16`（vLLM 把 worker 压 1 线程）；Omni 把 MRotaryEmbedding 换成 `OmniMRotaryEmbedding`，要在这个名下再登记 dope 的实现；声码器、code predictor、参考音频/说话人编码器放 CPU。
  精度：码本第 5 帧起与 CPU bf16 参照分岔，CPU 参照自己 bf16 对 fp32 第 6 帧起分岔——正常。serve 的 API 进程 SIGTERM 后常挂住，要 KILL。
- 文档：`~/Code/work/vllm/doc/Qwen3-TTS.md`。用户 11-25 强调过：**只让调研时别上板、别动手**；这次是明确让做。

- 11-26 整理：文档 `Qwen3-TTS.md` 已重写；npu3 tmpfs 上的脚本、yaml、参照码本已备份到 ks1-vm `~/workspace/qwen3-tts/npu3-files/`；fp32 CPU 参照在 ks1-vm `runs/ref-fp32/`。
相关：[[glm-ocr-vllm-dope]]（同样的 vllm-dope 多模态接入经验、npu3 环境与轮询脚本）、[[ks1-board-lock]]
