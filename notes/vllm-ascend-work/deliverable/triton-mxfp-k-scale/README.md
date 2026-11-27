# MXFP K-scale scatter: Triton 替代 IndexPutV2

把 `vllm-ascend` C8-MXFP 注意力里每层每步都要做一次的 K-scale 散射写，从 PyTorch
advanced-indexing 赋值（底层 `index_put_` → `IndexPutV2`）换成一个 Triton kernel。

基线分支：`releases/v0.30.0rc2` @ `7d82522`。

## 换掉的是什么

`vllm_ascend/attention/attention_c8_mxfp.py:378`

```python
key_scale_cache[block_ids, :, seg_ids, :, frag_ids, :] = key_scale
```

- `key_scale`：`[num_tokens, N, F, 2]`，1 字节 dtype
- `key_scale_cache`：PA_NZ 6-D `[num_blocks, N, S, F, 16, 2]`
- `N = num_kv_heads`，`F = head_dim // 64`，`S = block_size // 16`

慢的原因有三层，叠在一起：

1. **三个 advanced index 落在 dim 0/2/4，被 dim 1/3/5 的 basic slice 隔开。**
   PyTorch 必须把 advanced 索引的结果维度提到最前，先物化一个 permute 过的中间张量，
   再把写入交给 `IndexPutV2`。
2. **float8 上 `index_put_` 整个 fallback 到 AICPU**（仓里原注释已写明，所以现有代码
   才用 uint8 view 绕）。
3. **每 token 实写量极小**：`N*F*2` 字节，`head_dim=128`、`N=8` 时才 32 字节，
   纯碎片化散射。

## 怎么做的

`vllm_ascend/ops/triton/scatter_mxfp_k_scale.py`

核心观察：源和目标的**最后一维都是 `size=2, stride=1` 的连续字节对**，所以先 bitcast
成 16-bit，把 `j` 轴整个消掉——payload 元素数减半、访存粒度翻倍。kernel 随即退化成

```
dst[block, n, seg, f, frag] = src[t, n, f]
```

每个 program 处理 `BLOCK_T` 个 token × `PAYLOAD_P2` 个 payload 元素，直接算地址，
不物化任何中间张量。索引在地址相乘前提升到 int64，防 32-bit 溢出。

保留的语义（和原实现逐条对齐）：

- padded row 已被 `mxfp_k_scale_slot_index` clamp 到 slot 0，照写 null block，
  **不加 mask**——这样 shape 全静态，capture-safe（无 host-device sync、无
  data-dependent shape）。
- 目标 slot 唯一性是调用方前提，和 advanced-indexing 赋值的要求一样，kernel 不检查
  （检查需要 D2H 同步）。
- 布局无法 bitcast 时抛 `ValueError`，调用点回退到原 eager 写法；**其他异常照常抛**，
  不会静默吃掉真错误。

没有新增 env 开关（符合 AGENTS.md 对 env var 的严格评审要求，也避免了纯配置项）。

## 应用

```bash
cd <vllm-ascend repo>            # releases/v0.30.0rc2
git apply /path/to/triton-mxfp-k-scale-scatter.patch
```

改动：3 个新文件 + `attention_c8_mxfp.py` 15 行纯新增，共 626 行。

## 跑测试

```bash
# 单元测试（CPU 即可，不需要卡）
pytest -sv tests/ut/ops/test_scatter_mxfp_k_scale.py

# NPU 上和 eager 逐 bit 对拍（需要卡）
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_scatter_mxfp_k_scale.py

# 性能对比（需要卡，自包含，直接 python 跑）
python tests/e2e/nightly/single_node/ops/singlecard_ops/benchmark_scatter_mxfp_k_scale.py
```

benchmark 会扫 `num_tokens ∈ {512, 2048, 8192, 32768}` × `num_kv_heads ∈ {1,4,8}`，
每行输出 eager µs / triton µs / 加速比 / 有效带宽，并且**先验证两条路径 bit-exact 再计时**，
不会给一个算错的 kernel 报加速比。

## 已经验证到哪一步

**无卡环境下已验证**（本机 CPU torch 2.8）：

- 地址公式与 eager advanced-indexing **逐 bit 等价**：144 个配置全过
  （`num_tokens ∈ {1,7,64,257,1000}` × `heads ∈ {1,2,8,16}` ×
  `F ∈ {1,2,3,4}`（head_dim 64/128/192/256）× `segs ∈ {1,2,4}`）
- clamped padded row 行为与 eager 一致
- 带页间距（dim0 stride > payload）的 strided cache 一致
- bitcast 的全部失败模式都正确收敛成 `ValueError`
- launch geometry（PAYLOAD/PAYLOAD_P2/BLOCK_T/grid）与单元测试断言一致
- `ruff check` + `ruff format` 干净（line-length 120）

验证脚本留在 `vllm-ascend-work/`：`verify_mxfp_k_scale_formula.py`、
`verify_launch_geometry.py`，用 `.venv-verify` 跑。

**尚未验证（需要卡）**：

- Triton kernel 在 NPU 上编译并通过对拍
- 实际加速比 —— **本地无硬件，不下任何性能数字**
- graph capture（FULL / PIECEWISE）下的 replay 行为
- `triton-ascend==3.2.2` 对 int16 散射 store 的实际代码生成质量

端到端影响请用 token/s 口径（prefill 吞吐），不要用 ms/token。

## 已知风险

1. **int16 散射 store 的 codegen 未知。** 昇腾 Triton 对 2 字节非连续 store 的向量化
   能力没查证。如果生成的是逐元素标量 store，收益会打折；那时的下一步是把 `F` 维
   也合进一次访问（`f` 步长 32 字节，可考虑整 32 字节块搬运）。
2. **`BLOCK_T` 是静态启发式**（tile 预算 4096 个 16-bit 元素 ≈ 8 KiB），没按 UB 实际
   大小自适应。仓里 `ops/triton/triton_utils.py` 有 `get_ub_size_bytes()`，若 profiling
   显示 tile 太小可以接上。
3. **只覆盖了 C8-MXFP 这一条路径。** 前面排查时列出的另外几处 `index_copy_`
   （`sfa_kv_offload.py:916/1001`、`mla_v1.py:1538`、`ops/gdn.py:731-732` 等）没动。
