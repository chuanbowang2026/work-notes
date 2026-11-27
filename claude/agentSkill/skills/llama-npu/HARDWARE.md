# KS1 NPU 硬件参数

> 2026-11-10 整理。权威来源是编译器自带的 ISA 规格与硬件模型（不是推测）：
> - `docc/crates/calisa/isa/isa.md`（3783 行指令规格）与 `isa.yml`（10643 行）
> - `docc/crates/calisa/src/{access,tu,vu,ccu,dma}.rs`（docc 的硬件模型）
> - 源码在 `ks1-vm:~/workspace/llama-npu/toolchain-new/repos/docc/`
>
> 带「实测」的数字来自我们自己在板上的测量，其余来自上述源码。

## 1. 层级与规模

```
板卡 ── 芯粒(chiplet) ── CCU(核)
                          ├─ 标量核（RISC-V）
                          ├─ VU 向量单元
                          ├─ TU 张量单元
                          └─ DM0~DM3 四组搬运引擎
```

| 机器 | 芯粒 | 板内存 | 每芯粒 | PCIe |
|---|---|---|---|---|
| npu3 / npu4 | 2 | 64 GiB | 32 GiB | 16.0 GT/s x4 |
| npu1 | 4 | 128 GiB | 32 GiB | 2.5 GT/s（降级） |
| npu5 | 16 | 512 GiB | 32 GiB | 16.0 GT/s x4 |

- **CCU 频率 1000 MHz**（npulab 面板的 `ccu_mhz`）
- **一个作业固定用 2 颗 CCU**（kernel 产物就是 `ccu0.elf` + `ccu1.elf`），**作业串行执行**，所以我们的 grid 永远是 `(2,)`
- 地址的 `>>40` 是芯粒号

## 2. 指令集构成（isa.md 的分节）

| 类别 | 条数 | 代表 |
|---|---|---|
| Scalar | 100 | `s.min`、`s.countbit0`、分支、CSR 读写、整数乘除、FP32 |
| AIX（向量） | 60 | 1/2/3 操作数的向量运算、块内指令 |
| **Tensor** | **2** | **`m.gemm`、`m.updatecsr`** |
| DM0 | 3 | `dm0.normal`、`dm0.embedding` |
| DM1 | 2 | `dm1.normal` |
| DM2 | 7 | `dm2.vb2core`、`vb2ddr`、`indexop`、`im2col`、`matcvt`、`ib` |
| DM3 | 4 | `dm3.l1b2vb`、`dm3.raw2hwptn` |

标量核是 RISC-V：指令字段 `rd`/`rs1`/`rs2` 都是 **5 位 → 32 个标量寄存器**；条件分支范围 ±4 KiB。

## 3. 片上存储（`calisa/src/access.rs` 的 `Space`）

| 名称 | 容量 | 用途 |
|---|---|---|
| **VB** 向量缓冲 | **512 KiB** | VU 的操作数、DMA 的中转站 |
| **L1B** 一级缓冲 | **4 MiB** | 4 个 bank group × 1 MiB |
| **GIB0** | **64 KiB** | TU 的 `mat0`（ping 在 0、pong 在 32 KiB） |
| **GIB1** | **64 KiB** | TU 的 `mat1`（同上乒乓） |
| **GIB2** | **32 KiB** | bias 与 scale |
| **GOB** | **256 KiB** | TU 的输出缓冲，**FIFO、不可寻址** |
| DDR | 32 GiB/芯粒 | 或 SharedRAM，按基址区分 |

⭐ **我们一直撞的「片上 64 KB tile 上限」就是 GIB1。** docc 报的 `calt-place：gib1 放不下：要到 131072 字节，只有 65536` 正是这一行。
而 TN=1024 的 u4 kernel 解包后是 `[32, 1024]` bf16 = 64 KiB，**正好把 GIB1 占满**（此时用不了乒乓）。

## 4. TU 张量单元（`m.gemm`）

**数据通路**：

```
([init_acc | bias] + mat0 @ mat1) · [scale] ─┬─ dump_to_vb=1 ─► 换类型 ─► ReLU ─► VB
                                             └─ dump_to_vb=0 ─────────────────► GOB
                                                      ▲                          │
                                                      └──── init_acc=1 ──────────┘
```

**块粒度 (D0, D1, D2)**：

| 操作数位宽 | D0 | D1 | D2 | 一块 mat1 | 一条指令覆盖的 K |
|---|---|---|---|---|---|
| 16 位（bf16） | 16 | 16 | 16 | 512 B | **16** |
| **8 位（s8/u8/fp8）** | 16 | **32** | **32** | 1 KiB | **32** |

`(mm, kk, nn)` 是三个方向上的块数。

**两种模式**：

- 矩阵模式：`[16,16]×[16,16]→[16,16]`（16 位）、`[16,32]×[32,32]→[16,32]`（8 位）
- ⭐ **向量矩阵模式 `is_vec_mat_mode`**：`[1,16]×[16,16]→[1,16]`、`[1,32]×[32,32]→[1,32]`
  —— **这就是我们"decode 缩行"要触发的硬件能力**：M=1 时不必按 16 行算。此时 `mat0` 在 GIB0 里要紧密存放。

**支持的元素组合**（其余行为未知）：

```
s8/u8 × s8/u8      fp8_143/fp8_152 两种随意配      bf16 × bf16
```

**输出到 VB 可选格式**：PRED、S8、U8、S16、U16、S32、U32、FP8_143、FP8_152、BF16、F32

**内建的后处理**（都不额外花 VU）：

- `enable_bias`：每列一个，浮点时 f32、定点时 s32，放 GIB2
- `enable_scale`：**每列一个 f32**，对 `[mm,nn]` 结果做 `[mm,nn]*[1,nn]`，放 GIB2 的 0
- `enable_relu`：只在写 VB 时有效
- `init_acc`：从 GOB 取已有结果续累加（GOB 是 FIFO，没有乒乓）

**实测**：约 283 MAC/拍/核。

## 5. VU 向量单元

- **一个块 = D0 × D2 = 16 行 × 32 B = 512 B 的输入元素**；`lanes = 512 / 元素宽度`
  → f32 128 个元素/块、bf16 256 个
- 沿 D0 扩展的 src 只有 32 B，沿 D2 扩展的只有 16 个元素
- **hw 方向并行度 8**（isa.yml 里关于 depthwise conv 的注释）
- **两层循环**：外层 `exec_times` 次、内层 `acc_times_m1 + 1` 次；`enable_acc=1` 时内层只累不写
- **掩码**：`mask ≠ 0` 时每行前 `mask+1` 个元素有效；`mask = 0` 时用 CSR 里的 **512 位位图**；
  无效元素写 0 还是不写由 `VuWrMaskMode` 定
- **f32 不符合 IEEE**：exp / rsqrt 是查表近似（所以我们的 RMS_NORM 要补一次牛顿迭代）

## 6. 搬运引擎

| 引擎 | 方向 / 职责 |
|---|---|
| DM0 | `normal`、`embedding`（查表搬运） |
| DM1 | `normal` |
| DM2 | VB 往外：`vb2core`、`vb2ddr`、`indexop`、`im2col`、`matcvt`、`ib` |
| **DM3** | **`l1b2vb`（L1B → VB）、`raw2hwptn`** |

⭐ **DM3 在搬运途中展开 4 位码**（u4/s4 → s8/bf16），这是「4 位权重不花 VU 就能还原」的硬件基础。
换 u4 ⇒ bf16 时三个字段拼成 13 位长度 `L`，`L+1` 是输出的 bf16 个数。
**没有 8 位的读取时加宽**——int8 要变 bf16 只能走 VU 的逐元素转换。

一行的长度由三个字段拼成：`burst_len_div_block_m1`（512 B 一块）、`mask`、`use_mask_as_wr_mask`。

## 7. 实测带宽（我们自己测的）

| 通路 | 带宽 | 备注 |
|---|---|---|
| DDR 读（两核） | ~99.5 GB/s | npu4；bf16 打包矩阵乘实测可达 92–95 |
| u4 路径有效带宽 | 55–72 GB/s | 打不满，受每步固定开销限制 |
| **跨芯粒** | **21 GB/s** | 大块渐近值；小块逐次发射有 0.29 ms 固定开销 |
| 跨芯粒（录图重放） | 0.023 ms/次（16 KiB） | 整批串成一个设备作业 |
| 主机 ↔ 板卡 | **2.8 GB/s** | H2D 与 D2H 相近，所以 15 GB 权重要装 5–7 秒 |
| 每作业固定开销 | 94.6 µs（npu3）/ 197.9 µs（npu4） | 设备侧 |

## 8. ⭐ 对我们尚未利用的硬件能力

这几条是整理参数时发现的，**当前实现都没用上**：

1. **TU 原生吃 s8/u8，而且 8 位模式一条指令覆盖 K=32（bf16 只有 16）。**
   我们现在把 Q8_0 在加载时转成 bf16（2 字节/权重）。若直接以 int8 喂 TU：**字节减半、每条指令的 K 翻倍**。
   难点是 Q8_0 的 scale 是每 32 个 K 一个，而 TU 的 `enable_scale` 是每列一个——需要按 K 组分段累加，
   正好是我们已经验证过的 post-scale 结构。**这可能是比双芯粒更省事的一大块收益，值得优先验证。**
2. **TU 内建 bias 和 scale**，不花 VU。我们现在的 post-scale 是在 VU 上做的。
3. **TU 内建 ReLU 与输出换类型**（写 VB 时）。
4. **`dm0.embedding`** 是查表搬运指令 —— GET_ROWS 目前在 CPU 上，也许能搬到设备。
5. **`dm2.im2col`、`dm2.indexop`** —— 卷积和索引操作有硬件支持（当前 llama 用不上，多模态会用到）。
6. **GOB 256 KiB 的 FIFO 续累加（`init_acc`）** —— 大 K 的矩阵乘可以分段累加而不回 VB。
