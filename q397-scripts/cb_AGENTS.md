# 在 calBLAS 里干活的规矩

## 1. 整步程序：设备遍一次编出来，⛔ 脚本拼 MLIR 文本

整个模型（静态存储 + 全部 kernel + 入口）是**一份 `.cvx`**，由设备遍一次编译出来：

```bash
qwen36-deploy <厂商 calbin> -o out --jobs jobs.txt --kernels <只有 kernel 的 .cvxo>   # ⇒ out/decode/step.rs
cp out/decode/step.rs examples/qwen36_35b_a3b/src/step.gen.rs
cargo build -p qwen36-35b-a3b --lib --features step --target dopamine-unknown-none-cvx
#  ⇒ target/dopamine-unknown-none-cvx/npu/qwen36_35b_a3b.cvx：calvx.program + mem.decl + 全部 kernel + @step
```

`npu::decls!` 出 `calvx.mem.decl`、`#[npu::program]` 出 `calvx.program` 的 entry（写法见 `../rust/npu/SYNTAX.md` §3.5）。

⛔ **拿脚本把各 kernel 的 MLIR 文本拼成整步程序**（以前的 `gen_step.py` / `deploy/src/step.rs` 的 `module()`）。
那条路绕过类型检查，已经踩出过四种坑，全都是编译器本该拦下的：

| 坑 | 症状 |
| --- | --- |
| 漏带 `#[npu::func]` 的子程序 | docc 报「没有 `calvx.func @gemv_5`」 |
| 程序级数值合同写成 `rnu + aligned16` | docc 照合同拒 bf16 的 `vec.fma` |
| 两核 kernel 进不了 `cores = 1` 的程序 | docc 报「要 2 颗核分算，这次调用只有 1 颗」 |
| 权重偏移 > 4 GiB | 设备端 `usize` 只有 32 位（要 `Ptr::at(u64)`） |

`tools/bench/gen.py`（逐算子计时）是同一个问题的残留，也该收进这条路。

## 2. `cores = 2` 是常规路径；`cores = 1` 是高级手段

- **整步程序默认 `cores = 2`**：两核分算的 kernel（`#[npu::kernel(cores = 2)]`）两核都调，其余包在
  `if core_rank() == 0 { … }` 里，后面跟一条 `sync_cores()`。
- **`cores = 1` 只在确有理由时用**（例如要单核复现某个数值、或刻意不要两核分算）。
  ⛔ 把它当成常规测试路径，⛔ 为了绕开工具链的限制就默认降到单核 —— 那是把缺口藏起来，不是修它。
  要降级得在提交信息里写明为什么、什么时候能去掉。

🚨 **`cores = 2` 的 kernel 调完必须 `sync_cores()`**，下一步才能读它的输出 —— 两核各写一半，
0 号核独算的那些（`if core_rank() == 0 { … }`）、以及把整段发出去的 `all_gather`，都要等另一颗核写完。
⛔ 同一块地址既当 `cores = 2` kernel 的输入又当它的输出（原地）：两核「先读整条 x 进 VB、再写自己那半 y」，
0 号核可能在 1 号核读完 x 之前就改了它。
症状和上面的名次 bug 一样 —— **同一份件同一份权重每跑一次换一个结果**，连 `cvx run` 都在变。
2026-11-02 在 `examples/tiny` 上定位：修之前 `cvx run` 三次出 303 / 41 / 499，修之后三次相同、
且和主机参照 `tiny-ref` **512/512 逐位相同**。`qwen36-deploy` 的生成器同一天补上（每个作业后一条屏障）。

## 2.5 先用 `examples/tiny` 试功能，⛔ 拿 35B 的 21 GB 去试

`examples/tiny`：和 qwen36 走**同一套 kernel 模板**，尺寸缩到隐藏 512、16 个专家 top 2、词表 512，
整套权重 8.4 MiB × 2。一轮「出件 ⇒ 模拟器 ⇒ 上板」约 1 分钟（35B 光部署权重就 195 秒）。

```bash
cargo build -q -p tiny --lib --features step --target dopamine-unknown-none-cvx   # 一份 .cvx = 整个模型
cargo run -q --release -p tiny-pack -- <目录>                                      # 确定的伪随机权重
cvx run <目录>/step.cvxo --cores 2 --prompt 7 --gen 2 \
  --set "0:@w=<目录>/param_blk0.bin" --set "1:@w=<目录>/param_blk1.bin"             # 参照（逐位确定）
docc calbin from-calvx <目录> -o <cal> && dort calbin run …                        # 板子，和参照比
```

查中间结果：把要看的那一块拷进 `out_outputs_0`，模拟器 `--dump-decl 0:@out_outputs_0=<文件>`，
板子 `dort mem read -a <obuf 的 vaddr> -s <字节>`（vaddr 在 calbin 的 `submodel_memory_reserved_info.txt` 里），逐字节比。

🚨 **⛔ 直接 `broadcast` 输入的声明**（`broadcast(in_xxx(), …)`）：npu3 上板子挂死在 prefill、CCU `flying/flying`。
把同一个程序改成广播一块 `workspace` 的声明就过。⇒ 先把主机写的输入抄进 workspace 再广播
（`qwen36-deploy` 已经这么出了）。2026-11-02 用 `examples/tiny` 二分出来的。

🚨 **`cores = 2` 时跨芯粒搬运被两颗核各发了一遍**，而且 1 号核那一份与芯粒名次无关
（搬运来自 `calvx-to-calk`，那一遍没有名次参数；名次只在 `calk-to-calisa` 的握手里用）⇒
`ccu1_chip0` 与 `ccu1_chip1` 逐字节相同，chip 1 的 ccu1 按名次 0 发 D2D。
症状：**同一份 calbin 同一份权重两次跑结果不同**（40 层 qwen36 跑出过 0、142959、三次 DeviceCrash）。
docc `3f069b6` 修了（`calvx-to-calk` 加 `core` 选项，非 0 号核只去掉 `calk.transfer`、**保留握手**
—— 把整条 coll 删掉会连两核屏障一起删，0 号核会卡在屏障上等 1 号核）。
自查：出完 calbin 比一下 `md5sum ccu1_chip*.elf`，两颗芯粒相同且里面有跨芯粒搬运就是这个病。

✅ **主机参照 `tiny-ref`**（`cargo run -q --release -p tiny-pack --bin tiny-ref -- <目录> <token> [out.bin]`）：
直接读 `param_blk0.bin`，按各 kernel 的数值写法在 CPU 上算一遍 logits。不是逐位参照
（`exp` / `rsqrt` / `÷` 在 KS1 上是近似指令），但板子和模拟器都对不上时，它是唯一的第三方 ——
**两边独立实现对上了才算数**。2026-11-02 它和修好后的 `cvx run` 512/512 逐位相同。

🚨 **带 `rsqrt` / `exp` 的模型，模拟器与真机不可能逐位相同。** KS1 的这两个是**查表近似**，
离「精确值再舍成 bf16」最多 1 个 ULP；除法（`v.fdiv`）倒是精确的。用 `examples/vuprobe` 在
npu1 与 npu5 两块板（固件还不一样）上标定过，两块板逐字节相同 ⇒ 是稳定的硬件性质：

| 算子 | 板子 = 精确 | 离精确最多 |
| --- | --- | --- |
| `rsqrt` | 290 / 512 | 1 ULP |
| `exp` | 429 / 512 | 1 ULP |
| `1/x`（除法） | 512 / 512 | 0 |

而 `cvx run` 把这三个都按精确值算。⇒ ⛔ 拿模拟器当真机的逐位参照。后果比看上去严重：
MoE 的 top-k 会把这 1 ULP 放大成「选了不同的专家」，整模型输出完全不同 —— 2026-11-02 的
`examples/tiny` 就是这样，前四步逐位相同，第二个 rms 差 1 ULP，之后全散。

🚨 **上板之前先查板子健康**，否则红了也说明不了问题：

```bash
dort device -i 0 | grep "Dev  :"      # 要 OS up   RT up
```

不是 `RT up` ⇒ `dort device reprobe -i 0 --yes`（SOFT_RESET，**只有这一步重启板上 RT**）⇒ 等 15 秒
⇒ `sudo rmmod calculet_pci && sudo insmod ~/cal-pcie-driver/calculet_pci.ko`（reprobe 后设备节点会变成
`/dev/calculet1`，这一步归位）⇒ 等 `RT up`。
⛔ 只做 rmmod / insmod 想救崩掉的板子：那只重绑主机驱动，不重启 RT，会一直停在 `OS up / RT DOWN`、
所有件报 `configure 失败：NoDevice`。

⚠ **模拟器（`cvx run`）不是金标准**（CLAUDE.md：「npu 模拟器是不可信的」）。同一个小模型只是加 / 去
`double_buffer`，`cvx run` 的结果就从 `494 214` 变成 `275 368` —— 后来查明那是**程序自己缺屏障**
（上一条），`cvx run` 连着跑三次都不一样；但它仍然只验过这一个小模型，结论照旧：它适合**看结构性错误**（挂死、越界、
整段为零），⛔ 拿它的逐位输出当对错的判据。

🚨 **一次只动一个变量**。2026-11-02 追「板子 vs 模拟器」的数值差时连换了 quant.rs / moe.rs / step.rs /
double_buffer / calk 五样，等发现 glu 从「差 1 ULP」变成「完全不同」，已经没有受控基线能判断是哪一步。
`examples/tiny` 一轮 1 分钟，没有理由省这几轮。

## 3. 数值：部署成功 ≠ 算对；权重块和程序是同一次构建的产物

改了 kernel 就要拿**真权重**对逐 token，⛔ 只看 bench（全零权重、只量时间）跑通就算数。

```bash
# qwen36：npu3 上从 token 760 贪心 9 步，参照 1156 369 18816 310 1791 264 4145 1957 421
dort calbin run -i 0 -f cal -m <模型> -d <模型> --tokens 760 -s 9 \
  --in-tokens in_input_ids --in-positions in_position_ids --out-logits out_outputs_0
```

🚨 **`param_blk{c}.bin` 和 step 是 `qwen36-deploy` 同一次构建的两个产物，要一起出、一起用。**
⛔ 捡现成的权重块配新程序 —— 那不是「另一个版本的权重」，那是**把当时的 bug 一起捡回来**。
同一份厂商 calbin + 同一份 calBLAS 出的权重块必须逐字节确定；两次不一样就是 bug，要查到底，⛔ 挑一份能跑的用。

2026-11-02 踩到的：NAS 上 10-29 的 `param_blk1` 里 chip 1 的 embedding 表是全零（厂商只存一份，当时没给 chip 1 补，
`f489e9b` 已修），配今天的程序跑出 9 个 token 全是 0；`param_blk0` 倒是逐字节相同，所以一开始没怀疑到权重上。
## 4. 性能：对厂商，不对自己

厂商的数就是目标，`~/coding/calcl/cpp_lib/ops/include/*.h` 是它的实现。量法见 README「逐算子计时」。
DDR 实测上限约 84 GB/s（大块连续读）⇒ 矩阵乘的下界 = 权重字节数 ÷ 84 GB/s，厂商基本贴着它跑。
报性能时说清口径（几颗芯粒、几颗核、哪一层），⛔ 拿单芯粒的数去比厂商两芯粒的。

## 5. 提交说明里写一行 `Feature:`

QA 每天 10 点汇总前一天的 feature，要说清「整条链往前走了哪几步」，要把分散在多个仓库、多天的提交归到同一件事上。走 PR 的提交靠分支名就能归，
直推 main 的提交只能靠提交说明里的这一行：正文末尾、署名之前写 `Feature: <这件事的名字>`。

- 名字用人话，2～8 个字；同一件事的所有提交写同一个名字，**跨仓库也用同一个**（如 `Feature: CalVX 1.0 换代`、`Feature: 两核发射`）。
  开一件新事时起名，之后沿用，⛔ 换说法。
- 一次提交一件事就写一行；同时改了两件事写两行。小修（笔误、格式、依赖升版）可以不写。
- 只给汇总脚本看，不影响 CI、不拦推送。各仓库同一写法。
