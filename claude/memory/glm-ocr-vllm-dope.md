---
name: glm-ocr-vllm-dope
description: 11-23 起的支线：用 vllm-dope 在 npu3 真板跑 zai-org/GLM-OCR（多模态 OCR，1.33B BF16，单芯粒够）；分支、环境、轮询脚本位置
metadata:
  node_type: memory
  type: project
  originSessionId: 07cf217e-cd12-4ac4-95da-bf50896e24b2
  modified: 2026-11-23T05:32:33.995Z
---

2026-11-23 用户要求用 **vllm-dope** 跑 zai-org/GLM-OCR（`glm_ocr`，CogViT 24 层 + GLM-0.5B 16 层，BF16 2.65 GB，KV 64 KiB/token，单芯粒绰绰有余）。与 397B 主线无关，另一个 agent 在做 397B。

- 代码：ks1-vm `~/workspace/glm-ocr/vllm-dope`，分支 `tremble_glmocr`（从 integ6 1eef590 克隆，origin 指 vllm-397b/wt/integ6）。11-23 已提交 4 个（c4925e1 platform、50a1ccc MHA、97f4e64 mm_encoder_attn、5344288 mrope），**未 push；用户 11-23 明确说暂时别推到 vllm-dope，等他再说**。文档 `~/Code/work/vllm/doc/GLM—OCR.md`。
- ks1-vm 假后端（复用 vllm-397b/.venv 只读，`~/workspace/glm-ocr/env_fake.sh`）：引擎起得来、视觉编码器在设备路径上跑，但参考执行器极慢。
- CPU 参照（HF transformers）：`runs/ref_hello.json`、`runs/ref_doc.json`。
- npu3 环境在 **/tmp/tremble-glmocr**（tmpfs，重启即丢；/home 只剩 3.6 GB）：`.venv`（npu5 同套轮子 + sqlalchemy + `-e vllm-dope`，必须 -e 装否则平台插件不注册）、`env_board.sh`、`board-hold.sh`（轮询 board.lock + board-0000:07:00.0.lock，占到即跑 `board-run.sh`、跑完放锁）、日志 `board-hold.log`、结果 `runs/board-*`。
- **11-23 13:37–13:42 npu3 真板首跑通过**（回退全放、单芯粒、eager）：hello 18 token、doc（524 prompt）77 token 均与 HF CPU 参照逐 token 相同。doc 生成 187.7 s 含首编 kernel；回退大头是 M-RoPE 的 `cos_sin_cache[positions]`（aten::index.Tensor_out 1250 次、65 s）、index_select 5.3 s、rotary 的 mul/cat。下一步：这些搬上设备、测 prefill/decode token/s、严格模式。
- **11-23 下午优化（全部与 CPU 参照逐 token 相同）**：doc 图 TTFT 106→11 s（prefill 4.9→48 token/s），decode 3.2→5.6 token/s。改动（ks1-vm 分支 tremble_glmocr，未提交）：
  ① `layers/mrope.py` 原生件不收的二维位置在主机取 cos/sin 表、一步一次（CPU 上逐位对过）；
  ② 新增 `layers/mm_encoder_attn.py`：视觉编码器注意力走插件分页注意力的非因果特化（每层临时分页 KV，`VLLM_DOPE_MM_ENCODER_ATTN=0` 关）；
  ③ `attention/forward_jit.py` MHA 修补：num_queries_per_kv==1 时 query_mask_1 被折成 i1 标量，docc 报 calvx.vec.fill 出不了 ELF（之前所有模型都带 GQA 没碰到）；GQA 分支是 constexpr 另一支，ELF 应不变（待逐字节核）。
  ④ FlagGems dope softmax 循环行版（只打在 npu3 venv 里，新旧逐位同；视觉注意力换路后已不是瓶颈）。
  旧瓶颈：SDPA 被 torch-dope 拆成逐头 mm+softmax，softmax 每行 ~80 µs，占设备 82%；calBLAS 没有这些注意力档。
  剩余：decode 每步 ~37 ms（277 次发射，mm 18.7 ms），可试 graph decode；prefill 里 copy/elementwise 各 ~2.5 s。
- **11-23 傍晚第二轮优化**：TTFT 6.4 s、decode 9.1 token/s（一页 14.7 s），仍逐 token 相同。新提交 cc493b3（词嵌入主机镜像取行：真板 index_select kernel 带两核锁槽被设备层拒 E-ABI，假后端不查）、36649ec（GPT-J 旋转改选择矩阵 mm + 连续逐元素）；FlagGems 本地补丁 `GEMS_DOPE_MAX_PROGRAMS=2`（逐元素 grid 封一个作业，配 `FLAGGEMS_CACHE_DIR`），只在 npu3/ks1-vm 拷贝里。下一步：graph decode（M-RoPE 的位置读回要挪出图）。诊断：npu3 `sudo` 可用 py-spy；`TORCH_DOPE_TRACE_BOUNCE=1` 列回退原因。⚠ ks1-vm /tmp 有别人的 dis.py，脚本别放 /tmp。
- **11-23 18:35 graph decode 通了**（30f987b：M-RoPE cos/sin 由替身 prepare_rope_positions 经 STAGE_HOOKS 暂存进常驻缓冲）：decode 25.9 token/s、一页 9.2 s，serve 已开 graph=decode，仍逐 token 相同。现在 prefill（视觉编码器）占 2/3：视觉注意力约 2.3 s/页。
- 11-23 19:05：7c45136 视觉旋转（小收益），一页 9.0 s；并发 1/2/4 = 6.4/7.4/8.2 页/分钟（视觉 prefill 串行）。剩余瓶颈都要动 kernel：注意力 128 行×页 128 差 6.5 KB vb、FlagGems 逐元素约 1 GB/s、silu_and_mul 12 ms。serve 在跑（graph=decode）。
- 双芯粒（11-23 21:00 实测）：两进程同板不行（设备层一进程一会话、开设备清队列）；同进程 tp=1 两线程分打 chip0/chip1 是串行的（0.36+0.39=0.74 s，异步提交也一样）；只有 tp=2 成对发射能并行，要给视觉编码器写 TP（几天，估 +35% 吞吐）。
- 11-23 22:30 单芯粒 kernel 实验（都撤回）：注意力页 128 两种省 vb 写法都放不下（只按键掩不变、scale 预乘进 Q 反而 577 KB），vb 由 docc 放置决定；逐元素/silu 慢在 kernel 内部（约 1 GB/s），是 calcc/docc 向量代码生成的问题。代码停在 7c45136，serve 在跑。
- npu4 不能用：板上是厂商固件 C920_main，要重刷 DeviceRT（会断 agentos 演示），需用户协调。npu3 板常被 sweet 的 sglang 占。

- 11-26 整理：文档 `GLM—OCR.md` 已按现状重写（一览/改动 8 提交/结果/瓶颈/环境/下一步）；npu3 tmpfs 上的脚本已备份到 ks1-vm `~/workspace/glm-ocr/npu3-files/`。
- **11-26 用户同意推送**：`tremble_glmocr`（7c45136）与 `tremble_qwen3tts`（6b86554）推到 gitea `inference/vllm-dope` 的独立分支，**未进 main**（仓库约定直推 main，但两分支压着 397B 集成线 183 个未上 main 的提交，用户选了推独立分支）。推法：本机用 `~/.config/dopamine/gitea.token` 经 http.extraHeader 推，ks1-vm 上没凭据。验收口径见 `work/Task/inference/CES Modelzoo - FAE 模型适配开发手册.md`（L1–L6、A01–A15）。
相关：[[qwen397b-vllm-dope-task]]、[[ks1-board-lock]]
