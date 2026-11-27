# CalVX 的汇编 `.cvx` 与目标文件 `.cvxo`

**`.cvx` 是文本汇编（PTX 式），`.cvxo` 是二进制目标文件**，两者一一对应、可互转、无损。它们是 CalVX 的交付格式，
不是 MLIR：类型、立即数都有自己的写法与编码；caltc 的 `calvx` MLIR 方言只在边界上互转。

```text
            cvx asm                 cvx as
  .mlir  ───────────▶  .cvx  ───────────▶  .cvxo
  .mlir  ◀───────────  .cvx  ◀───────────  .cvxo
            cvx mlir                cvx dis
```

一条 CalVX op ⇔ 一条指令；指令的槽次序 = ODS 的声明次序（proto 的 `Shape`：结果、操作数、后继、参数、区域）。

## 1. 值：寄存器

- 每个函数一个寄存器空间。**寄存器 = SSA 值**，按定义次序编号 `r0, r1, …`：先是函数参数，然后按程序次序
  每个块参数、每条指令的每个结果各占一个号（嵌套区域里定义的接着编）。
- 指令结果的类型由函数开头的 `.reg` 声明；块参数的类型写在块标签上；操作数的类型就是它所引用寄存器的类型。
- 一个寄存器只定义一次；引用要在定义之后、在定义所在区域之内（SSA 支配）：同一区域里，从入口块到引用所在的块（引用在
  嵌套区域里就按它在这一层的祖先块算）每条路都要经过定义所在的块；一条指令的结果不能在它自己的区域里引用。三种读入与
  `cvx verify` 都按这条查。

## 2. 控制流：基本块 + 嵌套区域

- 文件顶层（`.module` 之外）当作一个只有一块、没有标签的区域，同 MLIR 把一个文件读成隐式的 module：`module`、`func`、`mem.decl`
  可以写在顶层，`br` / `cond_br` 在顶层没有块可跳（块号查不到块，入口块又不能有前驱），三种读入与 `cvx verify` 都拒。
- 函数体是一个区域；区域是基本块的序列，块按次序标 `L0, L1, …`，入口块是 `L0`。入口块没有前驱：后继不能是 `L0`（同 MLIR 的
  verifier，`entry block of region may not have predecessors`），三种读入与 `cvx verify` 都按这条查。
- 块以终结指令结尾：`br` / `cond_br`（后继 = 本区域里的块号，块参数由操作数传）、`return`、`yield`。
- `for` / `if` 的区域用 `.region` … `.end` 包住（块号从 `L0` 重新编），`yield` 结束它们的区域。

## 3. 类型

| `.cvx` | 含义 | MLIR 对照 |
| --- | --- | --- |
| `bf16` `f16` `f32` `f64` | 浮点 | 同名 |
| `f4E2M1FN` `f6E2M3FN` `f6E3M2FN` `f8E5M2` `f8E4M3` `f8E4M3FN` `f8E5M2FNUZ` `f8E4M3FNUZ` `f8E4M3B11FNUZ` `f8E3M4` `f8E8M0FNU` `tf32` `f80` `f128` | 别的浮点（立即数只写十六进制原始位） | 同名 |
| `i1` `i8` … `i64` | 无符号性整数（按有符号读） | `i8` … |
| `s8` … / `u4` `u8` `u16` `u32` | 有符号 / 无符号整数 | `si8` / `ui8` … |
| `index` | 64 位下标 | `index` |
| `ptr ddr`，`ptr ram` | 地址（标量寄存器） | `!calvx.ptr<ddr>` |
| `view ddr bf16[256,128] read`，`view ram f32[16,64] stride[128,1] write`，`view ddr f32[16,64] stride[?,1] read` | view：空间、元素、形状；行距（元素）是行主序紧排的就不写；行距的一维可以写 `?`（运行期才给，见 `view.bind_ptr_dyn`；形状里没有 `?`）；占用方式 read / write / read_write | `!calvx.view<ddr, [256, 128], bf16, strides = [128, 1], read>`，`!calvx.view<ddr, [16, 64], f32, strides = [?, 1], read>` |
| `vcache f32[16,128]` | 向量 tile | `!calvx.vcache<[16, 128], f32>` |
| `mcache bf16[128,128]` | 矩阵 tile | `!calvx.mcache<[128, 128], bf16>` |
| `(t, …) -> (t, …)` | 函数类型 | `(…) -> (…)` |

## 4. 立即数

| 写法 | 含义 |
| --- | --- |
| `7`，`1:i64`，`-1:i32`，`5:index` | 整数（`:元素` 给类型） |
| `0.125:f32`，`1.0:bf16`，`-inf:f32`，`0x7FC00000:f32` | 浮点（十六进制 = 原始位，NaN 这样写） |
| `true` `false` | 布尔 |
| `"text"` | 字符串 |
| `@kernel` | 符号 |
| `predicate.lt` | 方言枚举（标签.取值） |
| `static_std_v1` | 记录字段里的裸词（无标签的枚举取值） |
| `[a, b]` | 列表 |
| `[1, 0]:i64` | 整数数组（`array<i64: 1, 0>`） |
| `#calvx.numeric_env{rounding_mode = rne, finite_only = true}`，`#calvx.version{1, 0}` | 记录（方言结构属性；字段有名或按位置） |
| `{k = v, …}` | 字典 |
| `!f32`，`!(seg[512]) -> (event)` | 类型属性 |
| `unit` | 单元值 |
| `$0` | 文件头 `.config` 段的第 0 条 |

参数槽里，槽的**立即数种类**（proto 的 `Param`）定得出的类型或标签都不写：

| 槽的种类 | 写法 | 例 |
| --- | --- | --- |
| 枚举（带标签） | 取值的裸词 | `lt`（`#calvx<predicate lt>`） |
| `I32` / `I64` / `F32` | 不带类型的数 | `1`、`0.0`、`-inf` |
| `Ints` | `[…]` | `[16, 256]` |
| `Str` | 裸词或 `"…"` | `sum`、`to_scalar` |
| `Unit` | 参数名本身 | `saturate`、`reverse` |
| `Type` | 类型 | `(seg[512]) -> (event)` |
| 其余 | 通用写法（上表） | `0.0:f32`、`@kernel`、`true` |

方言的词按 td 查，三种读入（`.cvx`、`.cvxo`、MLIR）都一样，表由 `make gen` 照 td 生成：

- `标签.名字`（MLIR `#calvx<标签 名字>`）：标签是 td/Attrs.td 的 EnumAttr（space、access、mem_kind、rounding_mode、
  predicate、reduction_kind、coll_order、query），名字在 td/Enums.td 它的表里。`#calvx.标签{名字}` 恰好一个名字。
- 枚举参数槽只收这个标签的这两种写法。
- `#calvx.numeric_env{…}` 的字段都写名字，同一字段不许写两次，只能是 td 的 NumericEnv 定义的三个：`rounding_mode` 必填，
  `accumulation`（sequential / aligned16）、`finite_only`（true / false）可缺。别的字段都拒，包括 CalVX 1.0 的 td 删掉的
  `allows_reassociation`、`uses_fma`。

## 5. `.cvx` 文本

```text
.config
    $0 = #calvx.program{
        profile = static_std_v1,
        entry = @gemm,
        …
    }
    $1 = #calvx.numeric_env{rounding_mode = rne}
.endconfig
.module
.attr calvx.program = $0
    .func kernel(r0: seg[512], r1: seg[512], r2: seg[1024]) -> event
    .reg  r3, r4: view bf16[16,16]
    .reg  r5: view f32[16,16]
    .reg  r6, r7: bf16[16,16]
    .reg  r8: f32
    .reg  r9, r10: f32[16,16]
    .reg  r11: event
        view.bind    r3 = r0
        mem.load     r6 = r3
        s.constant   r8 = 0.0:f32
        vec.fill     r9 = r8
        m.mma        r10 = r6, r7, r9, $1
        mem.store    r10, r5
        event.ready  r11
        return       r11
    .endfunc
.endmodule
```

- 一行一条指令：`助记符  结果 = 操作数, 后继, 参数`。没有结果就不写 `=`；只有结果、右边什么都没有，也不写 `=`。
- **寄存器槽**（结果、操作数）：一组槽里非 One 的（Opt / Many）至多一个 ⇒ 按位置平铺，个数定出它拿几个
  （`for r5 = r1, r0, r2, r3`：下界、上界、步长，其余是 init_args）；不止一个 ⇒ 每槽一项，非 One 的写
  `(r3, r4)`（`view.dyn_subview r13 = r7, (r3), (r2), [-1, 0], [16, 256]`）。空着的 One 槽写 `()`。
- **后继**：`L1`；名为 `<后继名>_operands` 的操作数槽挂在后继上：`cond_br r2, L1(r0), L2`、`br L3(r1)`。
- **参数**：全按 ODS 次序按位置写，不写参数名：`dma.copy r2 = r0, r1, $0, $1, all_effects_complete`
  （第 5 个参数就是 level）。中间缺的写 `_`，末尾缺的省略（`coll.broadcast r54 = r0, _, 0`）；单元参数写参数名
  （`vec.convert.to r21 = r12, r13, rz, saturate`）。每条指令的参数次序见 proto 的指令表（`calvx isa`）。
- **配置段** `.config` … `.endconfig`（文件头）：参数与属性里的记录（`#calvx.…{…}`）都放这里，按头一次出现的次序
  编号 `$0, $1, …`，用处只写 `$号`（`.attr calvx.abi = $1`）。相同的记录只占一条。它只是文本的写法，`.cvxo` 里不存。
- 伪指令：`.module` / `.endmodule`；`.func 名(r0: 类型, …) [-> 类型 | -> (类型, …)]` / `.endfunc`；
  `.param 名 = 值`（func 的 arg_attrs / res_attrs）；`.attr 名 = 值`（ODS 之外的属性，附在前一条上）；
  `.reg rA, rB: 类型`；`.region` / `.end`。
- 块标签 `L1:`；带参数的块 `L1(r5: index, r6: f32):`。区域的入口块没有要写的参数（func 的入口块参数就是函数参数）、
  又有指令 ⇒ 不写标签。注释 `//`。
- 行宽 100：放不下的值按层拆开（记录一个字段一行、列表一项一行），放不下的 `.func` 头一个参数一行；
  括号没合上的行与下一行连着读。

## 6. `.cvxo` 二进制

全部整数用 LEB128（无符号 `u`、有符号 `s`）；字符串 = `u` 长度 + UTF-8；向量 = `u` 个数 + 元素。

```text
magic   00 63 76 78                       "\0cvx"
version u32 LE = 2                        格式版本（2 = CalVX 1.0）
isa     u32 LE                            指令表指纹：助记符表（按编号、换行分隔）某个前缀的 FNV-1a；解码方的表以它为前缀才收，否则拒
                                          写文件盖用到的最大编号所在的前缀，至少是 1.0 发布时的整表（136 条）；用到更新的指令（或只有它们才有的写法：view 类型行距里的 `?`）才盖更长的
section* : id u8, size u, payload
  1 types    vec(type)                    全部类型去重；别处按下标引用
  2 strings  vec(string)                  符号、属性名、枚举标签与取值、记录名去重（解码时借用输入的字节）
  3 code     vec(instr)                   顶层指令（module / func …）
```

| 编码 | 内容 |
| --- | --- |
| type | 种类 u8 + 字段：0 标量（元素）、1 地址（空间 u8：0 ddr、1 ram）、2 view（空间 u8、元素、`vec(s)` 维、`vec(s)` 行距——运行期才给的那一维（`?`）编成 −2⁶³（MLIR 的 kDynamic）、占用 u8：0 read、1 write、2 read_write）、3 vcache（元素、维）、4 mcache（元素、维）、5 函数（`vec(u)` 入、`vec(u)` 出，类型号） |
| 元素 | 0 bf16、1 f32、2 index、3 f16、4 f64、5 … 18 上表「别的浮点」依次（f4E2M1FN … f128）、0x10+宽 无符号性整数、0x50+宽 有符号、0x90+宽 无符号 |
| instr | opcode `u`；结果 `vec(u 类型)`（依次分配寄存器）；每个操作数槽：One `u` 寄存器、Opt `u`（0 = 缺，否则寄存器 + 1）、Many `vec(u)`；每个后继槽同理（块号）；每个参数槽：0 = 缺 / 1 + imm；每个区域槽 `vec(region)`；附加属性 `vec((u 名字, imm))` |
| region | `vec(block)`；block = `vec(u 参数类型)`（依次分配寄存器）+ `vec(instr)` |
| imm | 种类 u8：0 单元、1 布尔（u8）、2 整数（`s` + 元素 u8 或 0xFF 无类型）、3 浮点（元素 u8 + 原始位 `u`）、4 字符串（串号）、5 符号（串号）、6 枚举（标签串号、取值串号）、7 整数数组（元素 u8 + `vec(s)`）、8 列表（`vec(imm)`）、9 记录（名字串号、`vec((u8 有名 + 串号, imm))`）、10 类型（类型号） |

## 7. 静态存储声明

模块级的 `mem.decl 名字, 类别, 字节数[, double_buffer]` 是这份目标自己拥有、运行时在加载时预留的存储
（类别 input / output / weights / workspace / kv 在 DDR，ram 在 SRAM）。库里 `Object::decls()` 直接读出它们（[`Decl`]）。

## 8. 语料

`tests/cvx/*.cvx` 与 `tests/cvxo/*.cvxo`：tests/data（CalVX 1.0 测试程序）每段一份，`make cvxo` 重出；每份都要
`cvx as` ⇒ `cvx dis` 逐字节回到 `.cvx`、由 `.cvxo` 转回的 MLIR 再汇编回同一份 `.cvx`；cargo test 再查与 MLIR 逐项相等。
