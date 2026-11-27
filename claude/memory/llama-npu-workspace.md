---
name: llama-npu-workspace
description: 2026-11-09 起主线改为 llama.cpp 的 KS1 NPU 后端；2026-11-10 起板子从 npu4 换到 npu3（tremble@192.168.10.109），Mac 本地仓库在 Code/llama-dope
metadata:
  node_type: memory
  type: project
  originSessionId: 1331f750-90b1-456a-9097-6b898813e0bd
  modified: 2026-11-16T14:59:19.635Z
---

2026-11-09 主线从 C 方向（triton-dope/dope-opt 编译覆盖面）切换到 llama.cpp 的 `ggml_backend_npu` 后端开发。
- ⚠ **工作机 2026-11-10 换了**：原 `ks1-vm`（npu4, 192.168.10.187）当天 16:39 重启进测试内核 `7.3.3-ackernel-jsrt`，`calculet_pci.ko` 只给旧内核编过 → 掉驱动不可用。
  **现用 npu3：`ssh tremble@192.168.10.109`**，工作区同样是 `~/workspace/llama-npu`（全套环境已自建：`envs/rt` venv、`llama.cpp/build-npu`、`m2/out-new` kernel、models、kld）。
  npu3 每作业开销只有 npu4 的一半（94.6 vs 197.9 µs），运行时是新的 DeviceRT。机器台账见 `http://npulab.dopamine/`，**面板看不出驱动状态，换机器前务必实际探一次**。详见 skill `llama-npu` 的 DESIGN.md 第 1.1 节
- 原 npu4 工作区：`ks1-vm ~/workspace/llama-npu/llama.cpp`（上游 commit 7d7f02875），CPU 参考构建 `build-cpu`
- Mac 本地 `/Users/tremblewang/Code/llama-dope` 是 llama.cpp fork 仓库（分支 llama-dope，2026-11-09 建，权威副本）；进度与规则见 skill `llama-npu`
- ✅ **2026-11-10 已推 Gitea：`inference/llama-dope`**（`ssh://git@gitea.dopamine:2333/inference/llama-dope.git`，远端名 `gitea`，默认分支 llama-dope，组织内可见，406 MB 含上游完整历史）。
  Gitea 令牌已放 `~/.config/dopamine/gitea.token`（权限 600）。
  ⚠ 上游 llama.cpp 的历史里有别人提交自带的 `Assisted-by: Claude …` 署名行，那是上游贡献者写的，与 [[no-ai-attribution]] 无关——该规则只约束我们自己的提交（已核验 6 个全部干净）
- 给人看的进度文档：`Code/work/AIinfra/llama-dope/开发进度.md`（2026-11-09 建，进度有变化时同步更新）
- `Code/vLLM` 是上游 vllm-ascend，可当后端插件的参考
- 任务文档：`work/Task/inference/00 当前最高优先级任务.md`；`2 方向与分工.md`、`6 王传波-C方向任务表.md` 已暂停，优先级低于 Target.md
- 旧 C 方向的两项本地修复（67e8d6a、e4fa2d2）仍处于待评审、未推送状态
- ✅ **2026-11-16：MoE gate/up+SwiGLU 融合落地（提交 `57df7575b`，仅本地未推）**：新增融合 kernel `mul_mat_id_gate_up_silu_u4p`（把 `_u4_post_tile` 抽出 `_u4_acc` 复用），把 build_moe_ffn 连续的 up/gate 两次 `mul_mat_id` + `swiglu_split` 三次发射并成一次，省两次按链固定开销（56.8 µs/节）+ swiglu 一次。`GGML_NPU_FUSE` 门控，仅 u4 post-scale 专家栈非 TP 切分时启用，否则回退。gate/up 是兄弟节点（互不消费），`ggml_can_fuse` 不适用，手写 fusable 校验（两 MUL_MAT_ID 各只被 swiglu 消费一次）。**35B Q4K-pure（npu3，ngl 34）贪心输出与未融合逐 token 一致；prefill 17.61→20.57（+16.8%）、decode 6.37→7.12 token/s（+11.8%）**。kernel 已在 npu3 `m2/out-new`。下一步候选（未动）：64-K 布局（matmul 1.2-1.42×，但要改打包+全 matmul kernel+fma-per-block 补丁，风险大）、ADD 融合（decode 占 20.6%）
- ⭐⭐ **2026-11-16 晚：找到 NPU 唯一能赢 CPU 的配置 = 8B BF16 稠密 + 单流 decode + 双芯粒**。全矩阵 benchmark（`-t 32` 给 CPU、`-t 8` 给 NPU，decode token/s）：8B-BF16 CPU 3.71 / NPU-TP1 4.34 / **NPU-TP2 6.02（赢 1.62×）**；8B-Q4K 8.70/6.13/7.42（CPU 赢）；8B-Q8 7.15/4.35（CPU 赢）；35B 21.31/7.68（CPU 赢）。prefill 全部 CPU 大赢。**只有 BF16 decode 赢**——BF16 memory-bound、CPU 没优化核、NPU DDR 带宽高 + 8B 稠密能列切分（TP 把两芯粒带宽叠加）。量化越狠 CPU 越赢。输出与 CPU 贪心逐字一致（388/388）。TP=2 的加速上限≈1.4×/TP1（只有矩阵乘那 54% 吃 TP，其余 46% 不随 TP 缩）。
- ✅ **2026-11-16：TP=2 在 llama-cli 下掉速的 bug 已没了**（旧记录 11-12 的 1.96 t/s）。现 llama-cli TP=2 = 5.6 t/s ≈ llama-completion 6.03，`graph replay` 正常（不再重录）。**那个赢在交互式/chat.sh 下可用**。
- ✅ **2026-11-16：64-K u4 布局已做并提交 `3c183bbb6`**（`GGML_NPU_K64` 默认关，仅稠密 u4）。8B Q4_K 单芯粒 **prefill +41%**（17→24）、decode −5%（64-K 多 0.125 B/权重、decode 带宽受限）、贪心逐字一致。复用早已编好的孤儿 kernel `mul_mat_u4_{f32,xb1}`。是 prefill 向 opt-in。
- ⭐ **2026-11-16 决定性定位：decode 的瓶颈是矩阵乘工作量/带宽，不是发射次数**。两条铁证：①expert-sum 和 **ssm_gate（线性注意力门控 ADD+SOFTPLUS+MUL→1，逐位一致，profile 确认触发 216 次）** 两个减发射的融合都正确触发、decode 都纹丝不动（7.12→7.13）；②`-ngl` 扫描（Q4K-pure，`-t 32`，64 tok）：ngl 0=**74.98**、20=17.47、34=11.05、40=**6.67** t/s——**每往 NPU 多放一层就更慢，NPU 每层比 CPU 慢约 9×**（~3.1ms/NPU层 vs ~0.34ms/CPU层）。⚠ `-t` 影响巨大：此前记的 decode ~7 / CPU 22.58 是 `-t 1`（CPU 饿着），`-t 32` 才是真相。**结论**：NPU 单流 decode 本质打不过 CPU（M=1 只用矩阵单元 7% + 每 token 工作量太小）；别再做小算子融合（已两次证伪）；decode 能动的只剩砍矩阵乘字节（Q6_K 双平面 −38%）；**NPU 的价值在 prefill 和批量**（gate_up_silu 已拿 +17%）。附带：**NPU 的 softplus 其实能跑**（atanh 级数，`_unary_rows` OP==3），早先记录过时。全景见 `Code/knowledgebase/Qwen3.6-35B-A3B.md` 第 12 章
- ❌ **2026-11-16：MoE 专家求和融合（expert-sum）试了，判死刑，已回退**：想把 build_moe_ffn 聚合 8 个专家输出的 7 条 ADD 链（`ffn_moe_out`）塌成一次沿专家轴 reduce（kernel `moe_sum_experts_f32` 已在 npu4 编过）。**结论：无收益**，decode 7.12→7.15（噪声）、prefill 还略降，已 `git checkout` 回退到 `57df7575b`，kernel 和 dispatch 都不留。两个原因：①检测只能在**碎片级**做——调度器把图切成 2~11 节点的小碎片（混合模型 3/4 是线性注意力，CONCAT/SSM 在 CPU，每层 NPU↔CPU 来回切），专家切片进碎片后 `view_src` 被清成叶子（op NONE），只能靠**数据指针等距**识别链（步长==n_embd），能识别但**每步只命中约 1 层**（34 层里绝大多数聚合链因碎片边界/n_uses 不匹配）；②就算命中，塌 7→1 对 decode 时间无感。**教训**：这个模型 decode 的 ADD 大头其实是**线性注意力的门控小加法**（`[32,...]`），不是专家聚合；别再在 expert-sum 上花时间。真要提速还是回到 gate_up 那类能整块命中的融合，或打低每节 56.8µs。DUMP 技巧：`GGML_NPU_DUMP_NODES=N` 只在 graph 录制路径打印、按第 N 张图；碎片很小，找 MoE 那张要试 ordinal（gate/up/swiglu 融合后 `ffn_moe_gate` 直接跳到 `ffn_moe_down`，聚合链在紧随的碎片，节点 0-6 是 7 条 ADD → `ffn_moe_out`）
- ✅ **2026-11-13：Qwen3.6-35B-A3B（qwen35moe）端到端在 NPU 上正确跑通**（npu3，Q4K-pure，`-ngl 34` + `GGML_NPU_CONCAT=0` + `-nkvo`）：decode 6.86 / prefill 19.35 token/s（同机 CPU 22.58 / 93.82，**NPU 暂比 CPU 慢 ~3.3×，未优化**）。修了三个真 bug 并提交（`6c83f13e6`、`fbb9be229`）：①主因 MoE 专家权重打包 AoS vs kernel 读 SoA（dense/8B 不暴露）；②ffn_down K=512 的 offset/组和小专家；③CONCAT→SSM 设备内交接错（未修，用 GGML_NPU_CONCAT=0 绕过）。容量墙仍在（34 GiB>29 GB 池，最多 34/40 层）。**这几个提交尚未推 Gitea**。细节全在 skill `llama-npu` 的 11-13 条目

**Why:** 代码在本机仓库，构建、上板在服务器。
**How to apply:** 改代码在本机仓库，scp 到 ks1-vm 构建运行；可参考 ggml-cann 等现有后端的结构。
