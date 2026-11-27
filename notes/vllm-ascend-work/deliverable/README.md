# DeepSeek-V4.1-Flash @ Atlas 800 A3 —— Decoder SWA Bounded Replay 交付包

> 目标环境：Atlas 800 A3 单节点，8× Ascend 910C = 16 逻辑设备，官方 docker 镜像，
> 完整 DeepSeek-V4.1-Flash W8A8 权重。
> 传输方式：手工拷贝（本目录打包后整体传入）。

---

## 这是什么

给 vllm-ascend 加上 **Decoder SWA Bounded Replay**（prefill 把 layer 20-39 限制到最后 ~140 个 token）。

这不是我们发明的优化：
- **论文**：DeepSeek-V4.1-Flash（arXiv 2609.19969）§2.2 CED / §3.2.2 SWA Bounded Replay
- **DeepInfer**（DeepSeek 官方引擎）已实现：`YOCO_PREFILL_TRUNCATION_MODE=compact`
- **SGLang** 已实现且默认开启：`enable_decoder_swa_bounded_replay`
- **vLLM / vllm-ascend 没有实现** —— 这是我们要补的

理论收益：prefill **节省 ~47-50%**（论文说 "nearly halves prefill computation"；
DeepInfer 的 FlopsEstimator 给出上界 N=32768 时 49.8%）。

---

## 阶段划分

| 阶段 | 内容 | 需要 NPU | 需要权重 | 状态 |
|---|---|---|---|---|
| **0** | 环境探测 + 基线性能 | 部分 | 部分 | ✅ 本包 |
| 1 | `mask` 模式实现 + 单测 | 是 | 否（单测） | 待发 |
| 2 | 等价性测试框架 | 是 | 是 | 待发 |
| 3 | `compact` 模式实现 | 是 | 是 | 待发 |
| 4 | e2e 精度 + 性能 | 是 | 是 | 待发 |

**为什么先做第 0 阶段**：它回答三个决定后续优先级的问题（实际 MFU、EP all-to-all 实测耗时、
专家负载不均），并且**验证一批我在无硬件时只能推导的结构性断言**。
如果其中某条被证伪，后面的设计要改。

**为什么 mask 在 compact 之前**：两者共用同一个可见性函数，但 `mask` 不裁剪行、不省计算，
纯粹用于**钉死语义**。DeepInfer 的验证工具 `yoco_equiv.py` 做的就是 `mask` vs `compact` 的
**零容差位级比较**——这是验证 `compact` 正确性的唯一手段。先有 `mask`，才有判据。

---

## 约定

所有自测脚本遵循：
- **首行输出判定**：`PASS` / `FAIL` / `INCONCLUSIVE`
- **退出码**：`0` = PASS，`1` = FAIL，`2` = INCONCLUSIVE（**2 不算过**）
- Python 一律用 `python3 -I` 运行（隔离模式，避免脚本目录污染 import）

---

## 第 0 阶段：怎么跑

```bash
# 在 A3 机器上，解包后
cd stage0-probe

# 1) 不需要 NPU、不需要权重 —— 先跑这个，可在任何机器上跑
python3 -I 03_probe_model.py --config /path/to/DeepSeek-V4.1-Flash/config.json

# 2) 需要 NPU，不需要权重 —— 在容器内跑
bash 01_probe_env.sh
python3 -I 02_probe_caps.py

# 3) 需要权重 —— 启服务后跑
bash 04_baseline_serve.sh /path/to/weights     # 前台启动，等 "Application startup complete"
# 另开一个终端：
python3 -I 05_bench_prefill.py --url http://127.0.0.1:8900 --model dsv41
```

或者一键（会跳过无法满足前置条件的项）：
```bash
bash run_all.sh /path/to/DeepSeek-V4.1-Flash
```

### 产出

每个脚本在 `results/` 下写一份 JSON。把整个 `results/` 目录回传给我，我据此：
- 确认/修正 roofline（实际 MFU 决定所有优化的绝对收益）
- 定 EP 通信类优化的优先级（若 a2a 实测接近 22 ms 则降级，接近 86 ms 则升级）
- 定 EPLB 要不要做（rank max/mean 的采样地板是 1.016；实测 1.05 不值得，1.4 值得）
- **修正第 1 阶段的设计**（若结构性断言被证伪）

---

## 第 0 阶段验证的结构性断言

这些是我在无硬件时从源码推导的，**每条都可能错**，脚本会逐条判定：

| # | 断言 | 脚本 | 若证伪的后果 |
|---|---|---|---|
| A1 | 设备是 A3，且**没有** `DSV41_PACKED_CACHE` 能力 | 02 | KV 不是 BF16 而是 FP4/MXFP8 → §4 显存账全错 |
| A2 | V4.1 模型链上**没有** `@support_torch_compile` | 02 | `ascend_compilation_config` 不是摆设，要重新评估 |
| A3 | KV pool page = `[131072]*3 + [147712]`，合计 **540928 B/block** | 03 | 显存账和并发上限要重算 |
| A4 | 有效 2885 B/token vs 分配 4226 B/token | 03 | 同上 |
| A5 | backbone 551.6B，每层每 token active 377.3M | 03 | roofline 的 FLOP 基数要重算 |
| A6 | 边界层 = `max(kv_source_layer_ids)` = **20**，layer 21-39 不持有 compressed KV | 03 | **整个优化的前提**，若错则方案作废 |
| A7 | CPU binding 实际生效（容器 cpuset ≥ 80 CPU） | 01/02 | 任何异常只打一条 warning 就跳过，可能一直没生效 |

---

## 目录

```
stage0-probe/
├── run_all.sh                  一键跑（跳过前置不满足的项）
├── lib/verdict.py              判定/退出码/JSON 输出的公共实现
├── 01_probe_env.sh             SOC、CANN、驱动、cpuset、设备节点、shm
├── 02_probe_caps.py            硬件能力位 + 编译装饰器 + 配置解析（需 NPU）
├── 03_probe_model.py           层划分、KV pool、参数量（纯 CPU，无需权重）
├── 04_baseline_serve.sh        官方配方启服务
├── 05_bench_prefill.py         prefill 吞吐 + MFU（需服务）
└── results/                    产出，回传这个目录
```

---

## 后续阶段预告

第 1 阶段（`mask` 模式）会包含：
- `vllm_ascend/envs.py` 的新环境变量（`VLLM_ASCEND_*` 命名，带文档，按 AGENTS.md 要求）
- `ascend_config.py` 的新字段（注意该类是 `extra="forbid"`，必须显式声明）
- 模型侧 forward 的边界层分支
- attention metadata 的 `rect_lo` 下界
- CPU mock 单测（`tests/ut/` 下，按仓库约定，无需 NPU 即可跑）

**一个已知的关键未知数**：A3 走的非 A5 路径用 `torch.ops._C_ascend.npu_sparse_flash_mla`，
目前的滑窗是 `ori_mask_mode=4, ori_win_left=127, ori_win_right=0`——**标量窗宽**。
如果这个算子表达不了 per-query 的下界（`rect_lo` 地板），mask 模式就得换一种表达
（显式索引表 / per-query `seq_lens` 截断）。这一点正在查，第 1 阶段会给出结论。
