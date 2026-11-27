# scatter_mxfp_k_scale Triton kernel —— 首次 NPU 测试报告

- 日期：2026-11-19
- 被测对象：`vllm_ascend/ops/triton/scatter_mxfp_k_scale.py`（Triton kernel + launcher）
- 分支/commit：myfork `feat/triton-mxfp-k-scale-scatter` @ `5c8f31843`（github.com/chuanbowang2026/vllm-ascend，基线 releases/v0.30.0rc2 `7d82522`）
- 结论先行：**三关全部通过**（host UT 15P / NPU 精度 38P bit-exact / benchmark 12 组 bit-exact）；
  prefill 规模 **6.1-8.4x 加速**，decode 规模（512 tok × 8 heads）**回退 0.65x**；GB/s 0.04-1.13，
  **证实 triton-ascend 2 字节非连续 store 未向量化**。
- 原始日志：本地 `mxfp_scatter_run_20261119.log`（同目录）；远端 NFS `/a3_inference/itask/workdir/wcb02561275/mxfp_scatter_run_20261119.log`

---

## 1. 背景与被测对象

C8-MXFP（QFA）注意力后端每层每步要把 per-token 的 MXFP K-scale 写进 paged PA_NZ K-scale cache。原实现是一行
PyTorch 高级索引赋值（下称 **eager 路径**，torch 逐算子立即执行，无融合）：

```python
key_scale_cache[block_ids, :, seg_ids, :, frag_ids, :] = key_scale
```

三个高级索引被 slice 隔开 → torch 必须把它们广播成前导轴、物化一个 permute 中间张量，再交给
`IndexPutV2`；uint8/fp8 输入时该算子整个掉到 AICPU 慢速路径。

被测 kernel 用 Triton 直接计算每个目标地址（无中间张量、留在 AICore），并把末尾 `size=2, stride=1`
的字节对 bitcast 成 1 个 int16 —— 元素数减半、访存粒度翻倍。launch 无 host-device 同步、形状静态，
可被 graph 捕获。

上卡前状态：仅在 CPU 对拍过 144 个配置的地址公式（bit-exact），**kernel 本身从未在 NPU 运行过**。
本次要回答两个未知：① NPU 上是否逐位一致；② 2 字节非连续 store 是否向量化（GB/s 个位数 = 未向量化）。

## 2. 测试环境

| 项 | 值 |
|---|---|
| 平台 | 贵安 itask 任务 `chuanbo-mxfp-scatter`（A3，2×hpu910a3，单卡 ASCEND_RT_VISIBLE_DEVICES=0） |
| 节点 / 超节点 | 10.30.12.234 / 43117103；Pod `…-c88n5`，Pod 网络 |
| 镜像 | `hcr.meta-guian02.guian.hw-a3.local/antsys/vllm:release_0.30.0_1013_202610211952_aarch64` |
| 软件栈 | CANN 9.2.0 / torch 2.10.0+cpu / torch_npu 2.10.0.post4 / **triton 3.2.0** / vllm 0.1.dev100+g022658354 |
| vllm_ascend | 镜像安装树 `/usr/local/python3.11.15/lib/python3.11/site-packages/vllm_ascend`（release_0.30.0_1013 构建）；被测模块以文件覆盖方式装入（原文件备份 `.bak`），未改其它代码 |
| 部署方式 | 物料 tar.gz（kernel + 3 个测试 + `tests/ut/base.py` + 一键脚本）经 `itask cp` 推入（md5 两端校验一致），`/data/mxfp_scatter/` 解包执行 |

## 3. 测试内容与判定标准

### 3.1 host UT（`tests/ut/ops/test_scatter_mxfp_k_scale.py`，无硬件）
锁定两个最容易错、且与设备无关的性质：bitcast 契约（不满足布局必须 `ValueError` 以便 caller 回退）和
launch 几何（`BLOCK_T = clamp(4096/PAYLOAD_P2, 1, 256)`、program 数），以及地址公式对 eager 赋值的 CPU 对拍。

### 3.2 NPU 精度（`tests/e2e/.../triton/test_scatter_mxfp_k_scale.py`）
判据 = **与 eager 高级索引赋值逐位相等**（`torch.equal`，纯数据搬运无算术，rtol=atol=0）。
覆盖矩阵：`num_tokens ∈ {1,15,512,4096} × num_kv_heads ∈ {1,4,8} × head_dim ∈ {64,128,192}`（F∈{1,2,3}，
含非 2 幂 F），block_size=512，目的槽位 randperm 保证唯一；另加 2 个专项：未触碰页保持原样、
真实 PA_NZ 形态的**带 page gap 的 strided 视图**。

### 3.3 benchmark（`benchmark_scatter_mxfp_k_scale.py`）
- 形状：block_size=512、head_dim=128（payload=N×2），tokens 采用**连续槽位**（真实 prefill 的落位方式）；
- 计时：每配置先验证两条路径 bit-exact，再 warmup 20 + 计时 100 次（`torch.npu.synchronize` 包夹）；
- 输出：eager/triton 单次延迟、加速比、triton 有效带宽（搬移字节 = numel×2，读+写）。
## 4. 结果

### 4.1 正确性（两轮运行均通过）

| 关卡 | 结果 |
|---|---|
| host UT | **15 passed**（11.4s） |
| NPU 精度 | **38 passed**（10.1s），36 参数化 + 2 专项全部 `torch.equal` |
| benchmark 前置校验 | 12/12 配置 `match=True` |

### 4.2 性能（第二轮完整数据；第一轮复现一致，偏差 ≤5%）

| tokens | heads | 搬移字节 | eager us | triton us | 加速比 | triton GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 2048 | 226.0 | 97.4 | 2.32x | 0.04 |
| 2048 | 1 | 8192 | 312.4 | 100.1 | 3.12x | 0.16 |
| 8192 | 1 | 32768 | 686.1 | 107.5 | 6.38x | 0.61 |
| 32768 | 1 | 131072 | 2133.2 | 287.8 | 7.41x | 0.91 |
| 512 | 4 | 8192 | 310.0 | 297.1 | 1.04x | 0.06 |
| 2048 | 4 | 32768 | 690.4 | 313.2 | 2.20x | 0.21 |
| 8192 | 4 | 131072 | 2098.0 | 313.8 | 6.68x | 0.84 |
| 32768 | 4 | 524288 | 7465.5 | 926.7 | **8.06x** | **1.13** |
| **512** | **8** | 16384 | **372.0** | **572.6** | **0.65x** | 0.06 |
| 2048 | 8 | 65536 | 1098.1 | 606.7 | 1.81x | 0.22 |
| 8192 | 8 | 262144 | 3695.5 | 608.9 | 6.07x | 0.86 |
| 32768 | 8 | 1048576 | 14833.4 | 1902.7 | 7.80x | 1.10 |

## 5. 分析

1. **正确性**：包括带 gap 的真实 PA_NZ strided 视图在内全部逐位一致 → kernel 语义与 eager 完全等价，
   "从来没上过卡"这一最大风险关闭（A3 口径；见 §6 残留）。
2. **GB/s 0.04-1.13，个位数成立**：32K×8 时 2MB 搬移量只跑出 1.1 GB/s，与标量写（每元素独立 2B store）
   的量级吻合 → **triton-ascend 对该 2 字节非连续 store 确实没有向量化**（target.md 预判的未知落地）。
   但 eager 更慢（同场景 0.14 GB/s 量级，AICPU 路径），所以整体仍是大额净赢。
3. **延迟结构（规模规律）**：
   - heads=1（payload=2）：launch 地板 ~97us；512→8192 tokens 几乎不变（program 数 2→32，单波被
     并行 vector core 吸收），32K（128 programs，4 波）才涨到 288us；
   - heads=8（payload=16，BLOCK_T=256）：平台期 ~570-610us（512→8192 tokens），32K 到 1903us
     → 单波 ~600us，是 per-element 标量写成本主导，不是 launch；
   - eager 随 tokens×heads 近线性（IndexPutV2 + 中间张量物化）。
4. **唯一回退点：512 tokens × 8 heads（≈ decode 步的写入规模）**，triton 572.6us vs eager 372.0us
   （0.60-0.65x，两轮一致）。该写每层每步都发生，若生产负载 decode 批量落在这个区间且 N=8，
   会是净负收益；≥2048 tokens 后转正，≥8192 后 6x+。
5. **一个值得记录的优化线索**：cache 布局里同一 `(block, head, seg, frag_dim)` 组内 16 个 token 的
   槽位是**连续的 32 字节**（16×int16）。当前 kernel 按 token 行组织 tile，把这段连续性打散成逐元素
   scatter；若按 `(block, seg)` 分组、让相邻 lane 对齐到这 32B 段，store 可升级为向量写——这是把
   GB/s 从个位数拉起来的最直接结构改法（配合更大的 tile / 合并 index 加载）。

## 6. 结论与建议

- **可合入判断（就 A3 证据而言）**：正确性达标；prefill 侧收益明确（6-8x）；建议 caller 侧做
  **size-based dispatch**：`num_tokens` 小（约 <1-2K，精确阈值可用 N=8 的 372us vs 607us 交点估计）
  且 heads 高时回退 eager，其余走 triton。
- **待决策/待办**：
  1. decode 规模回退的处理方式（caller 侧分流 vs 先攻 kernel 固定成本）；
  2. **A5（950PR/DT）实机验证**：C8-MXFP 生产路径是 A5-only（fp8 QFA、512-token 块），本集群只有
     A3；A3 结论证明 triton 语义与平台无关的部分，A5 实机仍需一轮（含 GB/s 是否同样标量化）；
  3. GB/s 优化（§5.5）是否立项。
- **环境保留**：任务 `chuanbo-mxfp-scatter` 保持 Running（/data 下物料与日志齐全），可随时迭代。

## 7. 复现方式

```bash
# 物料（本地 staging）推容器并后台执行，全部命令免引号复合：
wsl -d Ubuntu-22.04 -- bash <staging>/stage_and_push.sh        # 打包(tar.gz) + itask cp + 解包 /data/mxfp_scatter
wsl -d Ubuntu-22.04 -- bash -lc 'itask exec chuanbo-mxfp-scatter -- bash /data/mxfp_scatter/start_bg.sh'
wsl -d Ubuntu-22.04 -- bash -lc 'itask exec chuanbo-mxfp-scatter -- cat /data/mxfp_scatter/run.log'
```

（staging 目录：`C:\Users\ChuanboWang\AppData\Local\Temp\opencode\mxfp_scatter\`；一键脚本会把 kernel
模块覆盖进镜像安装树 `…/site-packages/vllm_ascend/ops/triton/` 后依次跑 UT→精度→benchmark。）

## 8. 过程中排掉的环境问题（与 kernel 无关，已沉淀至 `D:\workspace\itask\SKILL.md`）

1. `itask exec` 复合命令的**双引号会被传输层剥掉**（`bash -c "a && b"` 实际只执行 `a`）→ 复合逻辑一律
   脚本文件化，简单命令用直接 argv 形式；
2. `itask cp` 报"远端暂存清理未确认"超时，但数据已完整落盘（md5 校验为准）；
3. `itask ssh-tunnel` 卡在容器内安装 socat（容器 yum 源不通，182K 下载挂死）→ 本次全程未用 tunnel，
   exec+cp 文件流即可完成全部验证。

---
*阶段记录（AGENTS.md 模板版）：`record_20261119_npu_verify.md`；任务定义：`target.md`。*
