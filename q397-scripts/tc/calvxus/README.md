# calculet-calvxus

CalVX 1.0（资源级虚拟指令集，规范见 [SPEC-1.0.md](SPEC-1.0.md)、决定见 [DESIGN.md](DESIGN.md)）的虚拟指令集、汇编器与参考执行器，由
calculet-calvx-proto 与 calculet-calvx-assembler 合并而来（两边的 git 历史都在），参考执行器并自 calculet-cvxo-emulator。**一条 CalVX op ⇔ 一条虚拟指令，op 的操作数 / 参数 ⇔ 指令的槽**；
**`.cvx` 是文本汇编（PTX 式），`.cvxo` 是二进制目标文件**，两者一一对应、无损互转，与 CalVX MLIR 只在边界互转。格式规格见 [CVX.md](CVX.md)。

| feature | 内容 | 缺省 |
|---|---|---|
| `proto` | 方言（类型化 op）、虚拟指令表（`Opcode` / `Shape` / `Param`）、MLIR 侧的 `Program` | 开 |
| `asm`   | 汇编器：`Object` ⇄ `.cvx` / `.cvxo` / `Program`（带上 `proto`） | 开 |
| `emu`   | 参考执行器（原 calculet-cvxo-emulator）：`Object::verify` 静态检查、`Machine` 逐位确定地执行（带上 `asm`；要 std） | 开 |
| `cli`   | 命令行 `calvx`（要 `proto`）、`cvx`（要 `asm`；`verify` / `run` 再要 `emu`）；std + clap | 开 |

只要库（no_std）：`default-features = false, features = ["proto"]`（或 `["asm"]`）；开 `emu` 就是 std。一切平铺在 crate 根（`calvxus::Opcode`、
`calvxus::Program`、`calvxus::Object` …）；MLIR 侧的块叫 `IrBlock`，`.cvxo` 侧的叫 `Block`。

## proto：虚拟指令集

```text
  td/*.td        ODS（规范源头，CalTC 是下游）：Base（方言、元素类型）、Enums、Types（ptr / view / vcache / mcache）、Attrs（程序合同）、Ops（指令）
        │  make gen
        ├── mlirformat tblgen ──────────────────▶ src/proto/ops.rs        每条 op 一个 #[mlir::op] 结构体 + CalvxDialect
        └── tblgen --dump-json ─▶ gen.py ───────▶ src/proto/isatbl.rs  每条 op 一条虚拟指令（isa! 展开成 Opcode + Shape）；
                                                                       枚举的名字（ENUMS）、numeric_env 的字段（NUMERIC_ENV）

  src/proto/isa.rs      Opcode（u16）/ Shape：结果、操作数、参数、区域、后继的槽；编号照 opcodes.txt（行号 = opcode，入仓）：
                        1.0 清表重编（按 ODS 定义名排序，0 … 134），此后只追加 —— ODS 新出现的 op 由 make gen 接在表尾，删掉的照旧占号（
                        Opcode::RESERVED）⇒ 已有的号永不变、旧 .cvxo 照旧解码
  src/proto/isa.rs      参数槽带立即数种类（Param：枚举标签、i32 / i64 / f32、字符串、单元 …）—— 汇编器按它读写不带名字的参数；
                        结果 / 操作数槽带 td 的类型约束（Kind：vec.cache、m.cache、view 及其组合，DDR / SRAM / 任一地址，标量、index、i1；
                        AnyType 不查）；每条指令带要同一类型的槽（same_type：AllTypesMatch、SameOperandsAndResultType）；标量收的元素
                        （SCALAR_ELEMS，td 的 CalVX_Scalar 展开）—— Object::verify 按它们查
  src/proto/program.rs  MLIR 侧：ir::Operation ⇄ Instr（SSA 名字、MLIR 类型 / 属性）；ir::Module ⇄ Program
  src/proto/syntax.rs   ODS 没给出 mlirformat 能推的格式的四条（module / func / s.constant / for），手写
  src/proto/rows.rs     vec.gather_rows 的合法性（A71）：rows::plan 与它的常数，verify、执行器、docc 的下降共用（no_std）
  src/bin/calvx/        命令行 calvx（feature `proto` + `cli`）：一层子命令一个目录 —— isa/
```

## asm：汇编器

```text
            cvx asm                 cvx as
  .mlir  ───────────▶  .cvx  ───────────▶  .cvxo        ⇐ docc（cvxo ⇒ ELF）、cvx run（emu）读这一份
  .mlir  ◀───────────  .cvx  ◀───────────  .cvxo
            cvx mlir                cvx dis

  src/asm/obj.rs  数据模型 Object / Inst（寄存器号、Ty / Imm）；obj/mlir.rs：proto 的 Program ⇄ Object；
                  Imm::check：三种读入按 td 查方言枚举的名字与 numeric_env 的字段；
                  Ty::check：三种读入与 Object::verify 共用，形状里没有负的维、元素个数放得进 i64、view 的行距与形状一维一个
  src/asm/cvx.rs  .cvx 文本 ⇄ Object
  src/asm/cvxo.rs .cvxo 字节 ⇄ Object（magic、版本、指令表指纹、类型 / 串 / 代码三节，LEB128）
  src/asm/scope.rs 引用合不合法（CVX.md §1、§2），三种读入与 Object::verify 共用：引用在定义之后、在定义所在区域之内、
                  受定义支配（同一区域里定义所在的块支配引用所在的块）、不在指令自己的区域里；后继是本区域的块、不是入口块（文件顶层也算一个区域）
  src/bin/cvx/    命令行 cvx（feature `asm` + `cli`）：一层子命令一个目录 —— asm/、mlir/、as/、dis/、verify/、run/
```

库：`Object::try_from(Program)` / `Program::from(Object)`（⇄ MLIR）、`Object::decls()`（静态存储声明）、
`Object::parse` / `Display`（⇄ `.cvx`）、`Object::decode` / `encode`（⇄ `.cvxo`）。

### `.cvx` 一个函数

```text
.module
    mem.decl     x, input, 4096
    mem.decl     y, output, 4096
    .func main()
    .reg  r0: view ddr bf16[16,128] read
    .reg  r1: view ddr bf16[16,128] write
    .reg  r2: vcache bf16[16,128]
    .reg  r3, r4: vcache f32[16,128]
    .reg  r5: vcache f32[16,1]
        view.bind    r0 = @x, 0
        view.bind    r1 = @y, 0
        vec.cache    r2
        vec.cache    r3
        vec.cache    r4
        vec.cache    r5
        vec.load     r2, r0
        q.cvt        r3, r2, rne
        vec.reduce   r5, r3, max, 1          // 参数全按 ODS 位置，不写参数名
        vec.sub      r4, r3, r5, [0, 1]
        q.exp.approx r4, r4
        q.cvt        r2, r4, rne
        vec.store    r1, r2
        return
    .endfunc
.endmodule
```

## 命令行

```bash
calvx isa  [助记符片段]                # 虚拟指令表：opcode、槽位（? 可缺、* 多个）
cvx asm  <file.mlir>        [-o out.cvx]    # CalVX MLIR ⇒ .cvx 汇编
cvx as   <file.cvx>         -o out.cvxo     # .cvx ⇒ .cvxo 二进制
cvx dis  <file.cvxo>        [-o out.cvx]    # .cvxo ⇒ .cvx
cvx mlir <file.cvx|.cvxo>   [-o out.mlir]   # ⇒ CalVX MLIR
cvx verify <file.cvx|.cvxo>                 # 静态检查，不算数（feature emu）
cvx run    <file.cvx|.cvxo> …               # 先 verify，再在参考执行器上真跑（feature emu；见下）
```

## emu：参考执行器

```text
  src/emu/num.rs      数：位编码 ⇄ 数值、舍入（rne / rtz / rtp / rtn / rnu / rmm）、浮点格式（f32 / bf16 / fp8 / fp4 / e8m0）
  src/emu/verify.rs   Object::verify：合同（entry / invocations / chiplets / numeric）、符号（call / view.bind / mem.addr）、
                      寄存器与后继块（同三种读入，asm/scope.rs，文件顶层也查）、每块的终结、func / mem.decl 只在模块级、
                      结果与操作数的类型（照 td 的约束，Slot::kind：tile / view、地址的空间、标量（元素照 td：计算元素、i64、index）、index、i1）、
                      td 要同一类型的槽同类型（Shape::same_type）、结果类型形状良好（同三种读入，Ty::check）、
                      元素个数 / 广播 / 归约维 / 转置 / m.mma 形状、vec.cache.rows 取整行且不换元素、子视图不越界（subview_dyn 一维一个偏移）且行距 / 空间 / 占用方式同源、
                      view.bind / mem.addr / view.bind_ptr 与所绑的同空间、mem.ram.copy 一边 DDR 一边 SRAM 且同形同元素、
                      m.cache.tile 的块坐标一维一个、view.bind_ptr_dyn 的 strides 一个 `?` 一个且 valid 不给或一维一个、numeric_env / rounding；
                      执行器不支持的（barrier.core.signal / wait、f32 的 sin / cos .approx）记警告
  src/emu/machine/    Machine（函数表、寄存器编号、mem.decl 基址、芯粒存储、Fabric；一个线程出错或 panic 都叫醒等在会合点上的其他线程）
    core.rs           控制流（for / if / br / call）、标量、地址与 view（位地址越出 2^64、s.ptradd 越出 [0, 2^64) 字节 ⇒ 报错，不回绕；
                      mem.load / store、view.bind 照指令的空间）、coll.*（字节数 / 元素个数是负的、各成员不一、元素不足一个字节都报错，
                      recv 与 send 同字节数）、mem.alloc_dyn（内存给不出 ⇒ ok = 0，下一块的起址不动）、barrier.core.sync
    tile.rs           vec.* / m.*（cache、子块（行号 / 块坐标出了源、乘加溢出 ⇒ 报错）、搬运、逐元素、归约、排序、换形、m.mma）
    gather.rs         vec.gather_rows（先查完全部行号再写；起址、valid、越界报错）
    scatter.rs        vec.scatter（先查完全部下标再写；越界、重复报错；类型规则与静态检查共用）
    q.rs              q.cvt、超越函数（正确舍入 / SPEC §9 的 .approx）、反量化与在线量化
    aligned.rs        m.mma 的 aligned16（KS1 TU，上板逐位）
    mem.rs            可寻址存储（段、文件的写时复制映射）
```

```bash
cvx run prog.cvx [--entry @f] [--cores 2] [--sys past=5,cur=1] \
    --seg 0:ddr:0xc0000000=a.bin --seg 0:ddr:0xc8000000:4096 \
    --arg ddr:0xc0000000 --arg ddr:0xc8000000 --dump 0:ddr:0xc8000000:4096=y.bin
# 整步程序：mem.decl 自动放好（DDR 从 0x1_0000_0000、SRAM 从 0x0800_0000，按声明次序 1 MiB 对齐）
#   --map 0:@w=param_blk0.bin（写时复制映射）、--set 0:@x=x.bin（写进声明）、--dump-decl 0:@y=y.bin（跑完写出）
# LLM 逐 token 解码：给了 --prompt 就每步写 @in_input_ids / @in_position_ids、读芯粒 0 的 @out_outputs_0（bf16）取 argmax
cvx run step.cvxo --map 0:@w=param_blk0.bin --map 1:@w=param_blk1.bin --prompt 9707,11 --gen 8 [--dump-logits dir]
# grid：calcc 入口追加的隐藏末尾标量参数（program_id / num_programs）按下标指给 --grid-arg，按 x 最快、z 最慢逐个
# program 跑同一个 entry；--grid-programs 覆盖 num_programs 槽的值（缺省 = --grid 的各维个数）
cvx run grid.cvxo --grid 4,2 --grid-arg px=1 --grid-arg nx=3 --arg ddr:0xc0000000 --arg index:0 --arg index:0
```

多芯粒：程序合同的 `chiplets` 颗，每颗、每个核（`--cores`）各一个线程；伪 collective 与 barrier.core 按「同一组里第几次」会合。

数值（KS1 合同）：

- 逐元素：在 f64 里算一次，按数值环境（指令的 `numeric_env`，否则程序的 `numeric`）的舍入落到目的元素；整数按位宽回绕。
- `m.mma`：`accumulation = aligned16` ⇒ K 每 16 一块，块内各积对齐到块内最大积舍入，各块与 acc 精确相加，末了舍一次；否则 K 升序每步舍。
- f32 的 `.approx`：SPEC-1.0 §9 的序列逐步 rnu；bf16 的 `.approx` 是硬件表：rsqrt 已按板上读出的表入库、逐位（f32 的 recip / rsqrt / sqrt / tanh 的起步值也用它，`tests/ks1_rsqrt` 对上板读回），
  exp / exp2 / sqrt / log2 的表还没入库 ⇒ 暂按 f64 参照舍成 bf16，只作近似对照。
- f32 VU 在 NaN、inf、零符号上的行为照板上读出的规则（`src/emu/machine/vu.rs`，SPEC-1.0 §9，`tests/ks1_f32_special` 对 15 个运算逐位）：加减乘遇 NaN 或无效运算 ⇒ +0、结果是零一律 +0，取大取小遇 NaN ⇒ 带 NaN 符号的零，
  取负 / 取绝对值与 f32 ⇄ bf16 的换类型遇 NaN ⇒ 零，`.approx` 序列的每一步套这些规则；VU 的 f32 运算从不产生 NaN（`finite_only` 之外的输入「结果未规定」，这里取 KS1 的实际行为）。
  f32 的乘积落在次正规范围时舍两次（先按 rnu 舍成 24 位有效数字、再就近偶到 2^−149），非零乘积下溢成零时保留符号（`tests/ks1_f32_mul` 对 7808 个 lane 逐位）。
  f32 的 `vec.reduce` / `vec.scan` 每一步就是这里的加、乘、取大取小（calvxus#18）。
  bf16 的 `vec.fma`（KS1 的 v.ma）：积在 f32 里精确，加法同 f32 的加（固定 rnu），再 rne 舍成 bf16，不看 numeric_env（calvxus#19：
  2026-11-07 KS1 板上 W4 kernel 的 65536 个元素；零号、次正规、溢出、NaN 与 inf、同形编码没量）。
  没量过的（标量 s.*、bf16 与整数的 reduce / scan、f32 的 fma、bf16 的 VU 运算）仍是 IEEE。
- ⚠ 未建模：没量过的运算（标量 s.*、bf16 与整数的 reduce / scan、f32 的 fma、bf16 的 VU 运算）仍是 IEEE。
  `vec.reduce` 的 f32 sum：docc 下降成 acc 从 −0 起、每步一条 v.add（acc 在第一个源操作数）；这里每一步是同一条加法（acc 也在第一个源操作数），
  但从第一个元素起：只有一个元素的行、scan 的第一个元素是元素本身，docc 那边要是 +0 就差在这里。bf16 经 DDR 搬运把 NaN、−0 写成 +0（npu-03 实测）这里也没有。
- 整步回放（DS4.1 Flash 的 REAL6 记录：1428 次 kernel 调用、59 个 kernel，lower10 出的 1.0 文本；calBLAS `examples/deepseek_v41_flash/gen/replay10.py`）：
  0.1.11 的每个输出与 KS1 板上读回逐位相同（1428 / 1428；这批读回与 c16 上跑同一份 kit 的 1.0 ELF 逐位相同，`GATE B2: ✓1428 / 1428`），
  `tests/ds41_real6` 挑了其中 3 次小调用当金样。这份证据咬得住逐元素的 rnu 与 m.mma 的 aligned16：换成 rne、换成逐步舍，
  726 次便宜的调用里分别有 131、171 次变。咬不住 f32 加减的对阶网格规则、`vec.reduce` 的求和、整数 `vec.fma` 的大积：
  去掉网格规则、reduce 换成上面 docc 的那条路，抽查的 747 次调用（59 个 kernel 都有）一次都不变；fma 换成 64 位精确乘加，便宜的 726 次一次都不变。
  改求和次序、改拆法之前，这几条要另有板上证据。

## 生成与测试

`tests/cvx/*.cvx`、`tests/cvxo/*.cvxo`：`tests/data`（CalVX 1.0 测试程序，规范源头）每段一份。入仓当且仅当
`.cvxo` 经 `cvx dis` 逐字节回到 `.cvx`、由 `.cvxo` 转回的 MLIR 再汇编回同一份 `.cvx`。

```bash
cargo install mlirformat --version 0.5.0                # tblgen 0.5：字段名、角色由结构体自己说
make gen MLIR_INCLUDE=<llvm-project>/mlir/include     # 重生成 src/proto/ops.rs 与 src/proto/isatbl.rs
make check                                            # 生成物与入仓的一致
make md DEFINITION=../calvx-definition               # 指令集定义（Markdown）⇒ 纯文档仓库 complier/calvx-definition（要 nightly）
make cvxo                                             # 重出汇编器语料 tests/cvx、tests/cvxo
make dist [TARGET=aarch64-unknown-linux-gnu]          # 发布包 dist/calvxus-<版本>-<arch>-linux.tar.zst：bin/cvx、bin/calvx
cargo test                                            # proto：tests/data 经 Program 往返、每条指令至少用到一次；opcode 编号稠密
                                                      # asm：MLIR ⇒ .cvx / .cvxo ⇒ MLIR 往返，== tests/cvx、tests/cvxo；mem.decl 读得出
                                                      # ks1_tu（emu）：m.mma aligned16 / rnu 对上板读回逐位（tests/ks1_tu/<例>：prog.cvx + a / b ⇒ c，
                                                      #   原 cvxo-emulator 的 golden ks1_tu_*，npu1 / npu3 2026-10-28）
```

## ref/cvxo-ks1：DS4.1 16 芯粒线的旧参照

`ref/cvxo-ks1/` 是 cvxo-emulator（已退役，并进本仓 `src/emu` 之前的那个仓）`feat/attn` 分支一个提交的整棵源码树，不带历史，
树上已经打了 KS1 加法器补丁（VU 的 f32 加减与 TU 每加一块：大的加数 ≥ 2 时先按 rnu 舍到 2⁻³⁰ 的整数倍）；补丁原样另存在
`ref/cvxo-ks1.ks1-vu-add.diff`，给出处核对用。
它只读 CalVX 0.3.x，是 calBLAS `examples/deepseek_v41_flash` 的 0.3.x 对拍与 16 芯粒线上板记录的参照（那边的 `CVXO`）。
它是独立的 cargo 包，不在本 crate 里（`Cargo.toml` 的 `exclude`），本仓的构建、测试、发布包都不碰它。

```bash
cargo +1.99.1 build -j 4 --release --offline --locked --manifest-path ref/cvxo-ks1/Cargo.toml   # ⇒ ref/cvxo-ks1/target/release/cvxo
python3 -I ref/cvxo-ks1.provenance.py <cvxo-emulator.bundle>   # 子树 = 原提交的树 + 补丁（比 git tree id）；--raw 比打补丁之前那一步
python3 -I ref/cvxo-ks1.check.py                              # 新编 = 现用的 cvxo-ks1 = 板上读回（几次 REAL6 调用、一例板上包、一例合成）
```

- bundle 在团队知识库的上游代码副本里；提交号、bundle 与补丁的 sha256 写在 `provenance.py` 里，由它核，不在这里抄。
- 原提交自带的 `cargo test` 里 `golden` 一例本来就红（`vec_math` 与 calvx-eval 有几个元素不同），打不打补丁都一样，没改它。
- `check.py` 的参照有三种，各例写明是哪一种：DS4.1 REAL6 记录（它自己就是 cvxo-ks1 重造的，只能判「没跑偏」）、16 芯粒卡的一份板上读回（看得见补丁的 VU 一半）、
  一例合成输入钉住的输出（看得见补丁的 TU 一半）。补丁没打或改坏，后两例会红。

## 发布

主仓 gitea.dopamine 的 **complier/calvxus**（origin）。版本号只在 `Cargo.toml`：测试全过 ⇒ 提交 `release: <版本>`、打 tag `v<版本>`、推 origin ⇒
`cargo publish --registry calculet` ⇒ `make dist` 与 `make dist TARGET=aarch64-unknown-linux-gnu` 的包挂到 complier/calvxus 的 release。
