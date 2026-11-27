# calBLAS 现状

## 2026-10-28：DeepSeek-V4-Flash（十六芯粒）

- 主机遍：`cargo run -p deepseek-v4-flash 43` ⇒ 43 层 3455 个张量、1868 个作业（2 层滑窗、21 层 CSA、20 层 HCA；3 层查表路由），示意地址的 bind 通过。
- 设备遍：48 个 kernel 都降到 CalVX；ELF 一个没出，原因同下（docc calt 读不进 `calvx.view.dyn_bind` / `calvx.sys.query`）。
- 数值没有验证。已知和 torch 不逐位相同的地方：
  - 专家权重：checkpoint 是 FP4，这里换成仿射四位（组长 32），有损。
  - mHC 的 pre / post / comb 与 Sinkhorn 20 轮、索引的分数、压缩器的 softmax 都用 bf16（torch 是 f32）；超越函数与除法只收 bf16。
  - o_a 的两颗部分和不经 bf16 舍入就进 o_b（torch 先舍成 bf16）。
- 部署要主机配合的：rope 那 64 维打包时从相邻一对重排成前偶后奇（q / kv / 压缩器 / 索引 / o_a 的输入行一起排）；CSA 两个压缩器状态环的 gate 初值 −MAX；q_b 之后的 norm 给全 1 的 w；
  两张角度表（θ = 1e4；θ = 1.6e5 + YaRN）主机算好、归约到 (−π, π]。

## 2026-10-28：MiniMax-M3.1-Flash（十六芯粒）

- 主机遍：`cargo run -p minimax-m31-flash 60` ⇒ 60 层 3683 个张量、2447 个作业，示意地址的 bind 通过；SRAM 工作区 59904 字节（专家号表、块号表）。
- 设备遍：36 个 kernel 都降到 CalVX（`target/…/npu/minimax_m31_flash.cvx`）。**一个 ELF 都没出**：工具链换成 CalVX 之后，docc calt 读不进
  rustc_codegen_cvx 出的 `calvx.view.dyn_bind` / `calvx.sys.query`。qwen36 等旧例子现在也一样全挂，不是这几个模板的问题。
- 换 CalVX 之后没有 cwx-check 那样的核对，下表的 cwx-check 数是 10-24 CWX 时的。
- 数值没有验证。已知和 torch 不逐位相同的地方：
  - 专家权重：checkpoint 是 NVFP4，这里换成仿射四位（组长 16），有损；要逐位就得写 NVFP4 反量化。
  - 索引块分用 bf16 取最大（torch 是 f32）：两块分数很接近时，选出的块可能不同。
  - (1 + w) 先舍成 bf16（同 prefill 的 `p_rms!`）。
- 上下文 ≤ 2048（16 块以内）时，选的块就是全部块，等于稠密注意力。

2026-10-24，本机；数值都没有验证（未上板）。

## 每个例子

| 例子 | kernel | cwx op | cwx-check 对不上 | 出两核 ELF（docc 的 calt） |
| --- | --- | --- | --- | --- |
| `qwen38_27b` | 36 | 1720 | 0 | 20 |
| `qwen36_35b_a3b` | 43 | 1997 | 0 | 20 |
| `deepseek_qwen7b` | 14 | 1095 | 0 | 8 |
| `qwen3_8b` | 14 | 861 | 0 | 14 |
| `phi4` | 13 | 1083 | 0 | 13 |
| `laya` | 4 | 112 | 0 | 4 |
| 合计 | 124 | 6868 | 0 | 79 |

计划（`cargo run -p <例子> <层数>`，整模型）：qwen38 64 层 1861 个作业；qwen36 40 层 1405 个；deepseek 28 层 479 个；qwen3_8b 36 层 686 个；phi4 40 层 683 个。
引擎表认下了全部运算，示意地址的 bind 通过；没有发射。

## 编不出 ELF 的原因（除标了「未查清」的，都是 docc 现在的限制）

| 原因 | 个数 | kernel |
| --- | --- | --- |
| calt 不收 `cwx.when`（谓词区域） | 2 | qwen38_conv1d、qwen36_conv1d |
| calt 的 copy 只收除最外一维外紧排的块（每头一行 32 B 的标量铺法用不了） | 2 | qwen38_deltanet、qwen36_deltanet |
| `cwx.transfer` 归 calk（多芯粒），单芯粒的 `Calt::elf` 不收（预期之内） | 9 | qwen38_gather_124160、qwen38_gather_2560、qwen38_gather_3072、qwen38_gather_8704、qwen36_gather_1024、qwen36_gather_124160、qwen36_gather_2048、qwen36_gather_256、qwen36_gather_experts |
| calt 不支持 ui4 块上的视图（`calt/src/program.rs`：只能整块用），也不收 `cwx.dequantize`；docc 的 W4 参照实现同样要用 ui4 视图 | 25 | qwen38_linear_17408x2560、qwen38_linear_5120x3072、qwen38_linear_5120x3072_g256、qwen38_linear_5120x32、qwen38_linear_5120x32_bias、qwen38_linear_5120x512、qwen38_linear_5120x5120、qwen38_linear_5120x8704、qwen38_linear_6144x2560、qwen38_lm_head、qwen36_linear_2048x16、qwen36_linear_2048x16_bias、qwen36_linear_2048x2048、qwen36_linear_2048x2048_g256、qwen36_linear_2048x256、qwen36_linear_2048x4096、qwen36_linear_4096x1024、qwen36_linear_512x1024、qwen36_lm_head、deepseek_linear_18944x3584、deepseek_linear_3584x18944、deepseek_linear_3584x3584、deepseek_linear_3584x3584_bias、deepseek_linear_3584x512_bias、deepseek_lm_head |
| calt 的行归约一步至多 7 行（每组 q 头 8 个） | 1 | qwen36_flash |
| calt 只收随运行时标量仿射的偏移（末 token 行号 = (len − 1) & 15） | 1 | qwen36_hwptn2_mat |
| calt 的 layout(to_hwptn) 认不出这一形 | 1 | qwen36_mat2_hwptn |
| calt 循环里 sload 的下标只收常数（专家号随槽号变） | 2 | qwen36_moe_dense、qwen36_moe_glu |
| calt 片上放置：VB 放不下（未查清） | 1 | qwen36_moe_gate_post |
| calt 不收 `cwx.sort` | 1 | qwen36_moe_gate_pre |

设备遍：`cargo build --workspace --lib --target dopamine-unknown-none-elf`（dopamine 工具链，docc main aba24c9），本机 5.9 秒出完六个例子。
