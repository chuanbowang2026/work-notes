# docc

KS1（Calculet NPU）的 kernel 编译器，地位对标 CUDA 的 **ptxas**：**输入 CalVX、输出每颗 CCU 的 ELF**。命令行入口是 `docc`（`docc/`）。

- **CalVX 1.0** 是资源级虚拟 ISA（对标 PTX：程序自带存储规划，mem.decl 静态存储、view、vec.cache / m.cache）：规范源头的 td 与汇编器都在
  calculet-calvxus（proto + asm；registry `calculet` 的 =0.1.2）。
  caltc 只交 CalVXPackage；**docc 是独立后端**：物理分配（片上空间、地址）、同步实现、CalVX ⇒ 指令都在这里。
  （2026-10-27 用户定：CWX 概念整个消失，CalVX 取代它。）
- **图算子 ⇒ CalVX 归上层**，⛔ docc 的职责。

## 架构（两颗 CCU 组成一颗芯粒，芯粒内都归 calt，calk 管跨芯粒）

⚠ 2026-10-27 用户更正层名：`calvx` 是虚拟 ISA 那一层（CalVX）；原 `calvx`（宽指令、ELF）与原 `calisa`（宽指令表）合并为 **`calisa`**（ISA 那一层）。

```text
  上层（caltc / 图编译器）：⇒ CalVX                             ⛔ 不在 docc 的职责里
      │
      ▼
  calvx ── CalVX 的读入（.cvxo 二进制、.cvx 汇编或 MLIR）+ 逐条按虚拟指令表解码 + 入口合同（calvxus；kernel 参数 = 各 mem.decl 的基址 + 入口的标量）
      │
      │   各自从 CalVX 下降、各自直接落到 calisa（⛔ 经别的线），docc 把流水线串起来
      ├── calt   芯粒内的一切：calvx-to-calt（调用展开、片上空间与搬运路线：ddr ⇒ l1b ⇒ vb、vec ⇒ VU、convert 是真算子）、
      │          片上原语 copy / convert / layout / map / reduce / mma / loop …、barrier{engines / pair}、芯粒内的 signal / wait
      │          ⇒ 放置、依赖（DPD 令牌，推断与时序在 cald）、指令选择、运行时循环 ⇒ 宽指令 + 标量
      ├── calk   跨芯粒：calvx-to-calk（mem.load ⇒ coll.* ⇒ mem.store ⇒ 握手 + job 记录，D2D 做不到原地的经 SRAM 中转）、C920 job list（calk-launch /
      │          calk-lower / calk-to-xcaltask ⇒ calxt）、握手 calk.handshake ──calk-to-calisa──▶ SyncUnit（按 (芯粒, 核)；calt 原样挪进 kernel、ccu1 只留同步）
      └── calq   ⭐ 一切量化：WxAx（权重一档 × 激活一档的嵌套枚举，按 ISA 推执行计划）、calvx.q.* 换码在 WxAx 里的位置与收拒（Coding）、换类型的逐位参考
      │
      ▼
  calisa ── ISA 那一层（ptxas 的后半）：宽指令 + 标量程序 ⇒ 汇编 ⇒ 每颗 CCU 的 ELF
           （xcalculet 扩展挂在 riscvc 上；宽指令表由 isa.yml 生成：`crates/calisa/isa` ──docc gen──▶ `src/isa.gen.rs`）
```

🚨 **数值严格**（2026-10-27 用户定）：做不到与 CalVX 数值合同逐位相同的一律拒（报是哪条 op、差在哪），⛔ 偷偷降精度；
bf16 ⇄ f32 是真算子（`vec.convert` ⇒ `calt.convert`），⛔ 吸进别的算子。
⭐ `m.mma`：TU 做不到缺省的合同（K 升序、每步 RNE：npu3 上逐位只有 62 / 256），它的累加另有一套 —— 2026-10-28 npu1 定向探针定出、
随机与链式数据全逐位：K 每 16 一块，块内各积舍到 2^(E − 23)（E = 块里最大积的指数）、块间与 acc 精确相加、末了舍一次，两处都是
「就近、正中间往 +∞」。CalVX 的 numeric_env 为此加了 `accumulation = aligned16` 与 `rounding_mode = rnu`（calvx-proto 的 td；参考执行器 cvxo
用上板读回当 golden）⇒ docc **只收**这样声明的 `m.mma`，其余 `m.*` 照拒。2026-10-28 npu2：K 64 / 128、N 16 / 32、两条接力全逐位。
另：TU 读 GIB1 的 b，bf16 是 `[n/16][k][16]` 分块排布、八位是 `[n][k]`（`calvx_to_calt.rs` 的 `rhs_to_gib1`；bf16 这一种 2026-11-06 npu-03 上 BQ-21 的读回与 calvxus emu 逐位相同）。

| 层 | crate | 现状（2026-10-27） |
| --- | --- | --- |
| 输入 | `calvx` | caltc 背书的 29 份 .cvxo / .cvx（calvx-assembler 的语料）全部读得进、印成 MLIR 再解码得过；入口与参数 |
| 芯粒内 | `calt` | calt 文本 ⇒ ELF 通：直线、一层运行时循环、mma 累加串、广播、ui4 展开；calvx-to-calt 收 view.bind / subview / mem.load / mem.store（整个视图）、vec.fill / convert / 逐元素运算、for（步长 1、无携带值）、call（展开）、事件（去掉） |
| 跨芯粒 | `calk` | C920 job list（`calk-lower` ⇒ `PlanC920`，35B 两芯粒 12 条流逐字节等于厂商）；calk-to-calisa 落握手；calvx-to-calk 收 CalVX 的 coll.*（整个视图读进、写出；16 芯粒的流 docl 与 calxt 逐字节相同；两核在轨迹里走完握手） |
| 量化 | `calq` | 一切量化归它：⭐ WxAx（w4 / w8 / w16 × a4 / a8 / a16，档里嵌编码；`WxAx::plan` 按 ISA 推 TU 输入、码的路径、系数位置）；q.u4 / fp8 / fp4tobf16、bf16tofp8 收、w4 / w8tobf16 与 bf16toi8 拒（`Coding`，calt 照它下降）；换类型的逐位参考（`Convert`） |
| ISA | `calisa` | 宽指令表（isa.yml 生成）+ 宽指令 / 标量程序 ⇒ 汇编 ⇒ ELF；calt 落指令、出 ELF |
| C920 出口 | `calxt` | xcaltask：ccrt / pld 命令是 riscvc 的扩展指令 |

⚠ 全部**没有上板的数值验证**，只验了编码、控制流与依赖收支（对拍台 / 轨迹解释器）。
例外（2026-10-28 npu1，OS 6.18 + devicert 0f1b8e6，dort `examples/kv_kernel`）：CalVX vadd（256 个 bf16，和都精确）逐位对 ——
a 给指针（低地址、CCU 视角过 4 GiB 的块）与 a 绑动态 KV 表项（`table:`，KvGrow 挪块、Shrink 清空后重分）都对。
⚠ `table:` 的参数寄存器里是表项的**标量视角**地址：标量核经程序区的标量 DDR 窗口看 DDR，比程序区低的 DDR 落进 VB / CSR ⇒ 表要分在程序区之上。

## CalVX 1.0（分支 `jw238/calvx-1.0`）

- 读入：1.0 的 .cvxo / .cvx / MLIR（calvxus 的语料全部解码）；kernel 参数 = 各 `mem.decl` 的基址（按声明次序，`ptr:shared`）+ 入口函数的参数
  （标量；rustc_codegen_cvx 的 `!calvx.ptr` 参数也是指针）。`calbin from-calvx` 按 mem.decl 在保留区里排地址（weights ⇒ 参数块的段、
  input / output ⇒ IO 张量、ram ⇒ SRAM，中转区自动切）；没有 layout.json，程序里没有的（保留区、上下文长度、网络名、入口标量）走命令行。
- calt：vec（含 scan / pack / unpack / transpose）、q.cvt、q.u4tobf16、q.i4toi8（calvxus 139 号，dm3 的 s4 ⇒ s8）、bf16 与 f32 的 q.*.approx（f32 照 calvxus SPEC §9 的序列）、m.*、
  mem.ram.load（标量核 sload）、for / if（常数条件）/ call、alloc_dyn、cores = 2 两核分算 + barrier.core.sync。
  vec.gather_rows（calvxus 138 号）⇒ 一条 dm0.embedding：表的行距不是 64 B 时行号先一条 v.muls 乘成 token；表元素先只收 bf16，
  表起址要证得出 64 B 对齐、不带 valid，行号块要在 VB 里紧排；表基址不为 0 的 dm0.embedding 还没上板。
  TU 的两种模式（没有开关，按写法定）：向量矩阵模式（m.gemm 字 0 b21 = 1）按行逐个算，npu-03 上 16 行一块 14.4 拍、1 行 0.9 … 1.3 拍；
  矩阵模式（b21 = 0）一块算满 16 行、0.9 拍。纯 m.cache 累加器（填、乘、存，2 … 16 行，bf16 两两或八位两两）走矩阵模式，不满 16 行的按 16 行开；
  后面紧跟 m.mma 的清零省掉（矩阵模式连补出来的行一起写满）；存进 vcache 的结果不排回，读它的按组下降，vec.store 按行发（每行一条从各组取这一行，DDR 里整行连续）。
  npu3 2026-11-09 仿 deepseek FP8 共享专家的循环（读回与向量模式逐字节相同）：4 / 8 / 16 行 × 128 列 0.137 ⇒ 0.134、0.144 ⇒ 0.126、0.229 ⇒ 0.212 ms，
  16 行 × 32 列 0.209 ⇒ 0.116 ms（11-06 的旧写法每个 t 清零一次、每组一条 DDR 写，4 行慢 13.6 %）。
  bf16 的部分和串走 calcc 出的矩阵乘那种 K 循环（部分和是一块零起点的 f32 vcache，每个 K 块读进累加器、m.mma、存回）：
  行数是 16 的倍数、每条 m.mma 都是 bf16 两两（k ≤ 1024）时整条串走矩阵模式——循环前起串的零乘、体里每 16 行一组一条（这一组的 lhs 排好进 GIB0 两个半区，rhs 各组共用）、
  循环后收尾的零乘；收尾后部分和从按组 dump 的 [n/16][16 行][16] 排回行主序（每组一条 dm2 进 L1B、每行一条 dm3 写回），后面读它的 op 照旧。
  起点不止一处、体里每轮重新填 0、循环后再接着加、首轮剥出循环、循环里还有别人碰部分和的，整串照向量模式。
  板上（2026-11-08，每作业设备时间的中位）：64 行一个 program 的预填充 qkv、o、gate_up、down 都快约 3 倍、读回与向量模式逐字节相同。16 行（一组）的串也走：
  npu3 2026-11-09 BLOCK_M = 16、N = K = 2048 快 11–20 %、读回逐字节相同（11-08 记的「慢约 1%」没复现）。
- calk：coll.all_gather / broadcast（docl 的握手，D2D 做不到原地的经 SRAM 中转）、all_reduce / reduce_scatter / all_to_all（拼在汇聚上）、
  coll.put / wait（⛔ 新原语：每颗芯粒一条 docl 的 `Move`，CCU 一侧用 docl 的 `Step` 拼；通道 ⇒ docl `Comm::channel` 的槽 6 … 19）。
- ⭐ npu2 上板逐位（2026-10-29，`crates/calt/tests/board.rs`）：单芯粒 vadd / q.cvt / mma K 循环 / 行内归约与广播 / cmp+select / SRAM 下标 /
  两核分行 / scan·pack·transpose / u4 展开 / f32 exp·log·rsqrt·recip·tanh .approx；两芯粒 all_gather / all_reduce / reduce_scatter / all_to_all / put+wait。
  ⚠ f32 sqrt.approx 512 个里 1 个差 1 ulp：VU 的 f32 加法在大数一方 E ≥ 1 时丢远处的 sticky 位（近半往 +∞），不完全是 rnu（见 board.rs 的 add_probe）。
- 还没有 / 拒：w4 / w8 / fp8 / fp4 的反量化与 bf16toi8 / bf16tofp8（两次舍入、f32 除法、非规格数没量过；原因在 calq 的 `QuantOp`）、运行时条件的 if、br / cond_br、
  barrier.core.signal / wait、coll.ready / flush / send / recv、put 的掩码是芯粒子集（没上板）、同形 kernel 共用一份代码（call 现在原地展开）。

## 约定

### 方言

- 每个方言**一个 `.td`**（唯一的声明处），**直接放在所属 crate 的 `src/` 下**（⛔ 嵌套目录）：
  `crates/calk/src/Calk.td`、`crates/calt/src/Calt.td`、`crates/cald/src/Cald.td`、`crates/calisa/src/Xcalculet.td`。CalVX 的 ODS 在 caltc，⛔ 在 docc 里：
  方言、虚拟指令表由 calvx-proto 给（`calvx::*` 转出），.cvx / .cvxo 的读入由 calvx-assembler 给。
- 生成文件 `src/<方言>.gen.rs` 由 mlirformat 0.5.1 的 tblgen 出（`cargo install mlirformat --version 0.5.1`，⛔ 手改）：
  `mlirformat tblgen crates/<crate>/src/<X>.td -I ../llvm-project/mlir/include -o crates/<crate>/src`。
- calisa 那一层：`xcalculet`（宽指令统一成 `xcalculet.wide {unit, group, func5}` + 六个槽，custom 字 `xt.*`、`rdcycle(h)`）是本仓的方言；
  玄铁 `xtheadsync` / `xtheadcmo` 用 riscvc 内置扩展的官方插件方言（`riscvc::feature::builtin::XTHEADSYNC` …），⛔ 本仓再声明。
  `Xcalculet::compile(&mut Body, …)` 把 mlirpass 的 IR 直接交给 riscvc（`Registry::import`，⛔ 打印成文本再读）。
- `docc_macros::dialect_ops!` 读生成文件：按名字转类型化 op 的 enum + `infos()`（固有属性进 properties、效果未知 ⇒ pass 不挪不删）。
- 带参数的类型（`!calvx.view<…>`、`!calk.ptr<…>`）tblgen 不出代码，所属 crate 自己读（calvx 的在 `crates/calvx/src/types.rs`）。
- 下降一律是 mlirpass（0.4.1）的 pass / 改写模式，由 `PassManager` 按流水线文本跑。

## 目录

| 目录 | 是什么 |
| --- | --- |
| `crates/calvx` | ⭐ CalVX 的读入、解码与入口合同（方言 / 虚拟指令表在 calvx-proto）；⭐ 各层共用的形状算术（`Shape` / `Strided`）与读属性（`AttrExt` / `Consts`） |
| `crates/calk` | ⭐ 跨芯粒（calk 方言，`Calk.td`；CalVX 前端待接；dod2d 并进来） |
| `crates/calt` | ⭐ 芯粒内的一切（calt 方言，`Calt.td`）：calvx-to-calt、片上原语、芯粒内同步 ⇒ 物理指令 ⇒ ELF |
| `crates/cald` | ⭐ 依赖（DPD）推断与时序：分段与段上的控制流、读写集合 ⇒ ON / BY、按硬件规则模拟（死锁、令牌收支）、循环流水的稳态与预置 / 排空、依赖 pass（`calt-dpd` = `cald::DpdPass<calt 的 Tiles>`，方言只实现 `cald::Dialect`） |
| `crates/calq` | ⭐ 一切量化：WxAx（权重一档 × 激活一档的嵌套枚举、`WxAx::plan` 按 ISA 推执行计划）、CalVX 换码 op 在 WxAx 里的位置与收拒（`Coding`）、换类型的逐位参考（`Convert`） |
| `crates/calisa` | ISA 层：`xcalculet` 方言（`Xcalculet.td`）与它在 riscvc 里的插件方言；宽指令表（`isa/isa.yml` ⇒ `docc gen` ⇒ `src/isa.gen.rs`）+ 宽指令与标量程序 ⇒ 汇编 ⇒ ELF（xcalculet / riscvc）；⭐ 硬件元素 `Element` 一张表（`elements!`：编码、字节数、MLIR 名，`FromStr` / `TryFrom<u32>`），⛔ 别处再写类型名 ⇒ 元素 / 字节数的映射 |
| `crates/calxt` | C920 执行计划的 riscvc 出口：xcaltask（dopamine-pcie-proto 的 ccrt / pld 命令）是 riscvc 的扩展指令，汇编出的字节就是 devicert 执行的命令流 |
| `crates/calbin` | calbin 容器格式的唯一实现（清单、地址、CCU 镜像、命令流、归档、比对；发到 calculet registry 给 dort） |
| `crates/kabi` | docc-kabi，kernel 参数 ABI（KABI）的唯一实现（`.note.docc.kabi` 的读写、R_ID 与 P0…P69 等 CSR 位置、实参的编码与发射前的核验）；零依赖、`no_std`，dort 与 dopeadapter 用它读 note、编实参（[crates/kabi/README.md](crates/kabi/README.md)；docc 的 calt 写 note、`docc elf kabi` 读回自检也用它） |
| `crates/macros` | docc 自己的过程宏（`dialect_ops!`、`named!`、`isa_*`） |
| `docc` | 命令行：`calbin`、`elf` 两组工具（中间层 calq / calt / calk ⛔ 有命令行） |
| `tests` | 批量对拍：`corpus/*.case` 的每份 CalVX，参考端（calvxus emu）算期望、docc 出的两核 ELF 上板读回，逐字节比（[tests/README.md](tests/README.md)） |
| `fuzz` | 模糊测试：按种子生成 CalVX 程序 ⇒ docc 出 ELF ⇒ 轨迹里跑完；查 docc 不 panic、不挂、拒收有原因、ELF 跑得完、坏程序不收（[fuzz/README.md](fuzz/README.md)） |

各目录的 README 写各自的细节；协作规范见超级仓根的 `AGENTS.md`。

## 构建与测试

⭐ 可复现：全部依赖钉死精确版本（`=x.y.z`，⛔ 路径依赖兄弟目录、⛔ `^` 区间），配合入仓的 Cargo.lock：新克隆后 `cargo build --locked` 即得同一份依赖。

```bash
cargo build --release -p docc                    # 命令行
cargo test --release --workspace                 # ⭐ 全部测试一次并行跑（用满多核）
cargo test --release -p <crate> --test <文件>     # 只跑一份
```

判据：每一步与已上板验过的产物逐条对（isel、厂商镜像与命令流）；
**数值以上板逐 token 为准**（部署 ≠ 成功）。
