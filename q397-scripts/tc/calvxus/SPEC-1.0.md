# CalVX 1.0 规范草稿

> 依据：DESIGN.md「已定」A0 – A67（2026-10-29 与用户逐条讨论）。本稿只是把已定的决定排成规范；标「待定」的是还没拍板的。
> 状态：已落地到 td（`td/*.td`，141 条，编号 0 … 140；1.0 发布时是 136 条，此后只追加）；写法以 td 为准，本稿与之同步。

## 0. 定位

- CalVX 是 **资源级虚拟指令集**（A0）：每个程序都带完整的存储规划。高层的张量写法属于 CalVX 之上（calkernel / 生成器），docc 吃规划好的程序、负责翻译成机器码。
- 规范源头 = calculet-calvxus 的 td；CalTC 是下游。
- 设计原则：
  1. **硬件约束在设计上消除**（A2）：每类指令只能从哪些存储读、往哪些存储写，在指令定义里写死；程序违反就是非法，不靠事后满足、不靠后端补救。
  2. **按程序次序执行**（A10），引擎之间的同步归下层；只有芯粒间通信（coll）是异步的（A26）。
  3. **伪指令是正式类别**（A20）：语义严格定义，实现方式归下层；下层翻译不了必须拒收。
  4. **底层资源不暴露**：同步寄存器只以 wait / barrier 出现（A38）；L1B 中转不暴露（A12）；cache 放在哪由下层推断（A13）。

## 1. 程序合同

### 1.1 芯粒（A53，⭐ 必须）

- 每个 `.cvxo` **预先声明需要几颗芯粒**（`chiplets`）。
- 它可以在芯粒数 ≥ `chiplets` 的任何设备上运行；**绑定哪几颗物理芯粒由运行时决定**。
- 程序里的一切芯粒编号都是**逻辑的** `0 … chiplets − 1`：`sys.query chip_rank / num_chips`、coll 的组、barrier。程序看不到物理芯粒号（chip_id = chip_rank）。
- host 只能经物理 chip0 对接：host 的输入输出经 chip0 进出，由运行时负责把它们送到逻辑芯粒上；这不改变上面任何一条。

### 1.2 芯粒内（A52）

- **静态**：`invocations` 声明「哪个函数在哪组核上跑、谁在谁之后」；只声明需要几个核，不绑物理核。
- **动态**：同一函数在一组核上 SPMD，用 `sys.query core_rank / num_cores` 切数据、加分支分工。
- 核之间交接只用 `barrier.core.*`（§6.2）。同一芯粒的多核看到同一块 mem，地址差异（CCU1 = CCU0 + 1 GiB 之类）由下层处理（A49）。

### 1.3 静态存储的声明（A24、A34 – A36、A39、A42）

程序在合同里声明它需要的静态存储，由 devicert 在加载时预留：

| 类别 | 内容 | 基址 | 说明 |
|---|---|---|---|
| 输入输出 | host 给的输入、读回的输出 | 输入输出基址 | 可以声明成**双缓冲**（ping / pong，按阶段由下层自动选，A42） |
| 权重 | 模型参数 | 权重基址 | 多个子模型（prefill / decode）共享 |
| 工作区 | 放不进 cache 的激活、中间结果 | 工作区基址 | 子模型自己的 |
| KV | KV cache | — | 就是 mem（A41）；指针表、按需增长是运行时的事 |
| SRAM | 片上 L2 | — | 只有静态预留（A50） |

- 静态存储在程序里只出现 **基址类别 + 相对偏移**（A35），基址在程序启动时由运行时给出（类虚拟地址）。
- 级联（多个 kernel 串起来）时，下层可以把中间的输入输出缓冲优化掉（A25）。

## 2. 存储模型

与 PTX 的对应（A58）：global = DDR（mem.\*）、shared = SRAM（mem.ram.\*）、view ≈ TMA 的 tensor map（按块、按坐标搬）、
m.cache ≈ Blackwell 的 tensor memory（tcgen05.alloc / mma / ld / st）、vec.cache ≈ shared 上给向量单元用的操作数块。

### 2.1 两类存储（A6）

| | 可寻址存储 | tile 存储 |
|---|---|---|
| 物理对应 | DDR、SRAM | VB、TU 的 GIB / GOB（L1B 不暴露） |
| 怎么指代 | **地址**：标量、带空间（DDR / SRAM） | **cache**：不透明的对象，没有地址 |
| 标量能否碰 | 能，经地址读写 | 不能 |
| 能否 bind | 能（view.bind） | 不能（A15） |
| 谁能用 | mem / mem.ram、vec / m 的 load / store、coll | vec（vec.cache）、m（m.cache） |

### 2.2 可寻址存储：mem 与 mem.ram

- DDR 的操作是不带空间前缀的 `mem.*`；SRAM 是 `mem.ram.*`（A50）。
- 来源只有两种（A24）：静态（§1.3）和运行时的 `mem.alloc_dyn`（DDR）；`mem.free` 只释放 alloc_dyn 的。SRAM 没有运行时分配。
- 标量经地址读写：`mem.load` / `mem.store`（DDR）、`mem.ram.load` / `mem.ram.store`（SRAM）。
- 块搬运：`mem.ram.copy`（SRAM ⇄ DDR）。

### 2.3 view（A3、A5、A7 – A9）

- `view.bind @符号[字节偏移]` 或 `view.bind_ptr 地址` ⇒ view，类型 `!calvx.view<空间, [形状], 元素, strides = [行距], read | write | read_write>`；`view.unbind view`。
- bind … unbind 是这个 view 对那块存储的**占用期**：多个只读 view 可以同时占用，有写的必须独占（A8）。冲突在 CalVX 层检查。
- `view.unbind` 只是检查性质的声明，不生成机器码（A9）。复用前要等的东西，由程序次序保证（A10）。
- 同一块存储可以在一个 `.cvxo` 里反复 bind / unbind（A8）。
- 子视图：`view.subview`（静态偏移）、`view.subview_dyn`（运行时偏移）；形状由结果类型给。
- **运行期行距与尾块**：`view.bind_ptr_dyn 地址 strides(…) valid(…)` ⇒ view，类型里的 strides 允许写 `?`（形状仍静态）。
  - `strides(…)`：操作数个数 = 类型里 `?` 的个数，按维序对应；单位是元素，类型 index；值 ≥ 0，0 只许只读视图（只读广播：沿这一维每个下标读同一批元素）。
    换成字节的行距照 A62 是 32 B 的整数倍（静态行距在类型上查，运行期行距由程序对调用方的前置条件担保）。
  - `valid(…)`：0 个（整块有效）或恰好 rank 个 index；`valid[d]` 夹到 [0, shape[d]]。读：任一维下标 ≥ valid[d] 的元素读得 0；写：这些元素不写，存储保持原样。
  - 占用期、空间、读写同 `view.bind_ptr`。没有 `?`、也不带 valid 的绑定写 `view.bind_ptr`（此时 `view.bind_ptr_dyn` 与它等价，但不这样写）。
  - 行距带 `?` 的 view 可以取子视图，结果沿用源的行距（`?` 照旧写在结果类型里，不另取操作数）；带 valid 的 view 不再取子视图（`view.subview` / `view.subview_dyn` 的源不能是带 valid 的绑定）。
- 只有张量（大块存储）是 view；**标量是寄存器与地址**（A5）。

### 2.4 cache（A11 – A17、A23）

- `vec.cache 形状, 元素类型` ⇒ VB 上的一块；`m.cache 形状, 元素类型` ⇒ TU 上的一块。拿来就用，**不 bind、不释放**（A14、A15）。
- 放在哪由下层定（A11）；TU 的 cache 放 GIB 还是 GOB、哪个 bank，由下层按用法推断（A13）；同一块 m.cache 能否既当操作数又当累加器，看下层是否支持（A22）。
- 可以只用一部分：`vec.cache.slice` / `m.cache.slice`，**只允许按粒度对齐取**（整行、整块）（A16）。粒度问题由各指令操作数的形态避免（A17），粒度本身来自目标描述。
- cache 不做冲突检查（程序次序足够）；同一空间里 cache 的总量超过目标容量即非法（A23）。

## 3. 数据通路（A18、A19、A33）

```
                 vec.load                   m.load
 view(DDR/SRAM) ──────────▶ vec.cache ─────────────▶ m.cache ──(m.mma)──▶ m.cache
       ▲                     │  ▲  ▲ vec.copy（伪指令）                       │
       │      vec.store      │  │  └───────────────────────────────────────┤ m.store
       └─────────────────────┘  └──────────────────────────────────────────┘
       ▲   m.load（view → m.cache）、m.store（m.cache → view）
       └── q.*（view 或 cache ⇒ cache，带舍入的换类型、带 scale 的反量化）
```

| 指令 | 源 | 目的 | 备注 |
|---|---|---|---|
| `vec.load` | view | vec.cache | 中转（L1B）归下层 |
| `vec.store` | vec.cache | view | |
| `vec.gather_rows` | view（只 DDR）、vec.cache（行号） | vec.cache | 按行号取整行（A71）；中转（L1B）与行号换算归下层 |
| `vec.scatter` | vec.cache（源）、vec.cache（下标） | vec.cache | 按下标写元素（A73，待定）；下标次序的换算、dst 的大小上限归下层 |
| `vec.copy` | vec.cache | vec.cache | **伪指令**：表达意图，下层翻译（A19） |
| `m.load` | view、vec.cache | m.cache | 下层找路（VB → L1B → GIB 之类） |
| `m.store` | m.cache | view、vec.cache | 下层找路（GOB → VB 之类） |
| `q.*` | view、vec.cache | vec.cache、m.cache | 见 §5 |

⛔ 通用的 mem 搬运碰 cache（A18）。

## 4. 计算

### 4.1 元素类型

**焊死成 KS1 的一组**（A63）：可计算的 11 种 —— PRED、u8、i8、fp8 E4M3FN、fp8 E5M2、u16、i16、bf16、u32、i32、f32；只能存储、经 q 摄入的 —— u4 / i4、fp4 E2M1、E8M0。标量寄存器另可用 i64（标量一档：s.* 的运算、比较与选择，q.cvt.s，标量经地址读写的值，函数的标量参数）；tile 与 view 的元素仍只有上面这些。没有 f16 / f64 / tf32 / f6。整数按位宽回绕，有无符号由类型定。

### 4.2 vec（操作 vec.cache）

- 逐元素一元、二元、三元（fma）；比较、选择；归约、扫描（按下标升序，次序固定）；排序（稳定、浮点按 totalOrder）；iota、fill。⛔ 按元素取、DDR 里按下标写（A55：只按块搬）；按行号取整行进 vc 是 `vec.gather_rows`（A71），vc 里按下标写元素是 `vec.scatter`（A73，待定）。
- 按行号取整行（A71）：`vec.gather_rows` 把 DDR 表的 k 个整行按 vc 里的行号（i32 / ui32）取进 vc，位不动；行号全部读完才写；表与行号的规则见 §6.6；越界的行号（含负的 i32）是无效执行输入（DESIGN §5）：执行器报错，后端不查。单行、或不足 32 B 的行，仍可用标量读行号 + `view.bind_ptr` + `vec.load`（A55 的写法照旧合法，是参照写法）。
- 按下标写元素（A73，待定）：`vec.scatter dst, src, idx` 把 src 的第 k 个元素写到 dst 的第 idx[k] 格（src 与 idx 按行主序一一对应，dst 按行主序编号），位不动，没写到的格留原值；dst 与 src 同元素、32 位（i32 / ui32 / f32），下标 i32 / ui16，src 不多于 dst；下标与源全部读完才写（与 dst 共用存储也照读原来的数）。下标两两不同、都在 [0, M) 里：越界（含负的 i32）或重复是无效执行输入（DESIGN §5），执行器报错、dst 不动，后端不查；写的次序不规定。dst 能多大、下标表怎么排归后端，下降不了的照拒、报清楚。
- 操作数是 vec.cache（或其按粒度对齐的子块）与标量寄存器；结果写进目的 vec.cache。
- 「换个看法」类（reshape、bitcast、transpose、broadcast）：只要不改字节就是 cache 子块 / view 的事；改字节的做成伪指令。cache 子块不换元素类型，所以 vc 上同位宽的按位重解释（bitcast）另有伪指令 `vec.bitcast`（A70）。
- 数值：vec 只在它的元素类型里算；**换精度、舍入方式、超越函数的精度合同都归 q**（A54）。

### 4.3 m（操作 m.cache）

- `m.mma acc, lhs, rhs`：lhs / rhs / acc 都是 m.cache；累加次序与对齐由 numeric_env 定（sequential / aligned16）。
- 清零累加器 = 对 acc 的 fill（不另设 acc.init）。

### 4.4 s（标量寄存器）

- 标量运算、比较、选择、换类型。
- **地址**（照 PTX，A58）：带空间的标量类型，只有 ddr、ram 两种，⛔ generic、⛔ 跨空间转换；**只用在标量一档**（A56）：
  标量经地址读写（mem.load / mem.ram.load，相当于 ld.global / ld.shared）、动态偏移算术、作为 view.bind 的起点（相当于用全局地址建 tensor map）。
  块数据的搬运与计算一律经 view / cache，不经地址。
- 静态存储（合同里声明的输入输出、权重、工作区、SRAM 区）是**符号**；要地址时用一条指令取出（相当于 mov r, sym），基址由下层给（A35）。

## 5. q：量化（A27 – A33）

- **带舍入的换类型**是通用的 `q.cvt`（tile）/ `q.cvt.s`（标量）（A64 取代 A30 的按类型对命名）；参数含舍入、溢出（饱和 / 截断）、NaN、非规格数的处理，下层翻译成 vec 运算 + 写模式寄存器（A29）。
- **带 scale 的反量化**也属于 q（A31）：码 × 按组 scale（+ zero）；打包排布、组长、对称与否是这条指令定义的一部分。
- 输入是 view 或 cache，输出是 cache（A33）；源是 view 时，「摄入」（经 L1B、边搬边展开）归下层。
- **4 位码按符号展开成字节**是 `q.i4toi8`（A72）：只换类型、不带 scale。FP4（E2M1）码这样展开后，在 8 位道上 × 4、与 0x9C、同宽 bitcast 成 E4M3FN，值是原值 × 2⁻⁶（16 个码全精确，含 −0），可直接进 FP8 的矩阵乘。
- 在线量化（求 amax、算 scale）用 vec 写（A27）。
- 实现以后补，calq 的现状不是约束（A32）。

## 6. 并行与同步

### 6.1 coll：芯粒间（A21、A26、A37、A43 – A48）

操作对象是 **mem**（DDR、SRAM），不是 view。

**底层四条**

| 指令 | 语义 |
|---|---|
| `coll.put dst, src, bytes, peers, chan` | 本芯粒 mem `src` 的一段，按字节原样写到 peers 每颗芯粒上同一块 mem `dst` 的同一偏移；异步，发出即返回 |
| `coll.wait chan, n` | 等 chan 上累计到达 n 次 put；返回后这些数据可读 |
| `coll.ready dst, bytes, peers, chan` | 接收方声明 dst 已空出、可以被写；发送方的 put 等所有 peers ready 才开始。**显式、不强制**：不写出问题由程序负责（A44） |
| `coll.flush chan` | 发送方等自己在 chan 上的 put 全部搬完；返回后 src 可复用 |

- `peers` 是逻辑芯粒的集合；`chan` 是程序写的抽象通道号，下层映射到同步槽（A45、A38）。
- coll.* 是**芯粒级**的：成员是逻辑芯粒，一颗芯粒一次，与本调用有几颗核（`cores`）无关。多核时本芯粒各核都执行到它，下层会合各核、由一颗核做芯粒间交换、再会合（docc / docl 的握手），返回后各核都看得到结果；⛔ 当成每核一份成员。
- put 的偏移与长度粒度（KS1：1 KiB 对齐、64 B 整数倍）写进目标描述，在 CalVX 层检查（A2）。

**伪指令**（下层展开成底层四条 + vec；可以有多种次序，每种一条、次序写明，A46）：all_gather、broadcast、reduce_scatter、all_reduce（按组内 rank 升序；另有树形等变体）、all_to_all、send / recv。
可拼出 TP（切 N：all_gather；切 K：all_reduce 或 reduce_scatter + all_gather）、EP（all_to_all）、PP（send / recv）及其在子组上的混合。

### 6.2 barrier.core：芯粒内（A49、A51）

| 指令 | 语义 |
|---|---|
| `barrier.core.sync cores` | 同芯粒指定几个核全部到达；之前的效果对之后可见 |
| `barrier.core.signal cores, chan` / `barrier.core.wait chan` | 单向通知与等待（生产者 / 消费者交接） |

同步寄存器绝不暴露（A38）。

### 6.3 其他

`sys.query`（逻辑芯粒号 / 数、逻辑核号 / 数、阶段、序列长度 …）、`debug.*`、结构与控制流（module、func、call、for、if、br、cond_br、yield、return）照旧。

## 6.5 写法（A59 – A61）

### 静态存储（模块级符号）

```mlir
calvx.mem.decl @x  : input, bytes = 8192 double_buffer    // host 输入，ping / pong
calvx.mem.decl @y  : output, bytes = 4096 double_buffer   // host 输出
calvx.mem.decl @w  : weights, bytes = 33554432            // 权重，子模型间共享
calvx.mem.decl @ws : workspace, bytes = 1048576           // 工作区
calvx.mem.decl @kv : kv, bytes = 16777216                 // KV
calvx.mem.decl @l2 : ram, bytes = 262144                  // SRAM
```

类别决定空间（ram ⇒ SRAM，其余 DDR）与基址（下层给），双缓冲由下层按阶段选；这组声明就是 devicert 的预留清单。

程序合同挂在 `calvx.module` 上：

```mlir
calvx.module attributes {calvx.program = #calvx.program<version = #calvx.version<1, 0>, entry = @main,
    chiplets = 4, numeric = #calvx.numeric_env<rounding_mode = rne>,
    invocations = [#calvx.invocation<id = 0, callee = @main, cores = 2, after = array<i64>>]>} { … }
```

### 地址与 view

| 写法 | 含义 |
|---|---|
| `%p = calvx.mem.addr @w : !calvx.ptr<ddr>` | 符号取地址（只在非用不可时） |
| `%q = calvx.s.ptradd %p, %off : !calvx.ptr<ddr>` | 地址加字节偏移 |
| `%ok, %p = calvx.mem.alloc_dyn %bytes : !calvx.ptr<ddr>` / `calvx.mem.free %p : !calvx.ptr<ddr>` | 运行时分配 / 释放（只有 DDR） |
| `%x = calvx.mem.load %p : !calvx.ptr<ddr> -> i32` / `calvx.mem.ram.load` | 标量经地址读写 |
| `%v = calvx.view.bind @w[4096] : !calvx.view<ddr, [256, 128], bf16, strides = [128, 1], read>` | 符号 + 字节偏移直接 bind（常用） |
| `%u = calvx.view.bind_ptr %p : !calvx.ptr<ddr> -> !calvx.view<ddr, [16, 64], f32, strides = [64, 1], write>` | 地址 bind |
| `%v = calvx.view.bind_ptr_dyn %p strides(%s) valid(%rows, %cols) : !calvx.ptr<ddr> -> !calvx.view<ddr, [16, 64], f32, strides = [?, 1], write>` | 地址 bind，行距（每个 `?` 一个 index，元素）与尾块有效个数（每维一个 index）在运行期给；`strides(…)`、`valid(…)` 空着就省略 |
| `calvx.view.unbind %v : …` | 占用期结束（只做检查） |

### cache

```mlir
%a = calvx.vec.cache : !calvx.vcache<[64, 256], bf16>   // 一行占满 512 B
%b = calvx.vec.cache : !calvx.vcache<[64, 100], f32>    // 一行用 400 B，余下 112 B 是这块自己的补齐
%m = calvx.m.cache : !calvx.mcache<[128, 128], bf16>    // 按矩阵块粒度
%r = calvx.vec.cache.rows %a[%row] : !calvx.vcache<[64, 256], bf16> -> !calvx.vcache<[16, 256], bf16>   // 子块：只按行（起始行 index）
%t = calvx.m.cache.tile %m[%i, %j] : !calvx.mcache<[128, 128], bf16> -> !calvx.mcache<[16, 16], bf16>   // 子块：只按矩阵块（块坐标）
```

计算指令一律**目的地作第一个操作数**，没有结果值（没有张量值，A4）：

```mlir
calvx.vec.sub %t, %x, %m {broadcast_dims = array<i64: 0, 1>} : !calvx.vcache<[16, 128], f32>, !calvx.vcache<[16, 128], f32>, !calvx.vcache<[16, 1], f32>
calvx.q.exp.approx %t, %t : !calvx.vcache<[16, 128], f32>, !calvx.vcache<[16, 128], f32>
calvx.m.mma %acc, %lhs, %rhs : !calvx.mcache<[128, 128], f32>, !calvx.mcache<[128, 128], bf16>, !calvx.mcache<[128, 128], bf16>
```

每块 vec.cache 独占整行（A60），一行里没有邻居 ⇒「写不满一行清零邻居」在设计上不可能发生；代价是窄 cache 浪费容量。

## 6.6 焊死的目标常数（A61，没有配置）

CalVX 1.0 只有一个目标（KS1），下面这些是规范的一部分；验证器按它们查，程序不能改，也没有目标描述文件。

| 常数 | 值 | 依据 |
|---|---|---|
| 每芯粒核数 | 2（程序声明用几个，≤ 2） | CCU0 / CCU1 |
| vec.cache 行宽 | 512 B | VB 一行（上板：写不满一行会清零同行） |
| vec.cache 总容量 | 每核 512 KiB（VB）= 1024 行 × 512 B，全部可分配（A66） | 厂商 cal_hw_config；docc 上板按全量用 |
| m.cache 矩阵块 | bf16 16 × 16；fp8 32 × 16 | KS1 TU（上板） |
| m.cache 容量（每核） | 操作数：GIB0（lhs）64 KiB、GIB1（rhs）64 KiB；辅助（bias / scale）：GIB2 32 KiB；累加器：GOB 256 KiB；全部可分配（A66） | 同上 |
| m.cache 角色混用 | 不允许（GIB 只当操作数、GOB 只当累加器） | A22 + KS1 |
| DDR 每芯粒容量 | 由 devicert 池给，程序只声明需要多少 | |
| SRAM 容量（每芯粒，两核共享） | 物理 18 MiB；顶端 64 KiB 起是 CCU 栈（0x091F_0000），可声明量 ≤ 16 MiB（calbin 缺省） | 厂商 mem_map.h；calbin |
| coll.put 对齐 / 粒度 | 偏移 1 KiB 对齐、长度 64 B 整数倍；DDR 与 SRAM 都可 | devicert d2d 闸 |
| DDR / SRAM 侧 view | 每行字节数 32 B 整数倍、起点 32 B 对齐（A62，写进 view 类型） | 上板（dm2.vb2ddr） |
| q.cvt 的类型对 | 11 种可计算类型之间任意两种（v.dtypecvt） | ISA + calq::convert |
| vec.gather_rows 的表与行号 | 表只 DDR、read 或 read_write、至少两维；一行（第 1 维起）紧排、元素 1 / 2 / 4 B、32 B 的整数倍、32 … 65536 B；行距全静态（没有 `?`）、第 0 维的行距是 64 B 的整数倍且不小于一行；这行距与最后一行离第一行都不到 2³² 个 64 B；形状每一维至少是 1；起点 64 B 对齐、不带 valid；行号 i32 / ui32，1 … 16383 个（A71） | dm0.embedding：token = 64 B（u32）、token_num 14 位、行字节数 16 位、L1B 重复步长 32 B |

## 6.7 指令总表

记号：`V` = view（DDR / SRAM）、`vc` = vec.cache（或其行子块）、`mc` = m.cache（或其块子块）、`r` = 标量寄存器、`p` = 地址（!calvx.ptr<ddr|ram>）、
`M` = 静态符号或 alloc_dyn 得到的 mem。「伪」= 伪指令（A20：语义严格，实现归下层，翻不了就拒）。

### 结构与控制
`module` `func` `call` `return` `for`（含 iter_args）`if` `yield` `br` `cond_br`。

### s：标量
| 指令 | 操作数 | 说明 |
|---|---|---|
| `s.constant` | — | 任何元素类型 |
| `s.add` `sub` `mul` `div` `rem` `min` `max` | r, r | 整数回绕；除 0 无效 |
| `s.and` `or` `xor` `shl` `shr` `sra` | r, r | 整数；移位量对位宽取模 |
| `s.cmp` `s.select` | r, r | 谓词 eq ne lt le gt ge ord uno；整数按类型的有无符号，浮点 eq / lt / le / gt / ge 遇 NaN 为假、ne 为真 |
| `s.ptradd` | p, r | 地址加字节偏移；越出分配无效 |
| 标量换类型 | — | 归 q（`q.cvt.s`，A54） |

### sys / debug
`sys.query`（枚举：chip_rank、num_chips、core_rank、num_cores、phase、cur_seq_len、past_seq_len、max_cur_seq_len、cycle；全是逻辑的）、`debug.assert` `debug.stamp` `debug.trap`。

### mem：DDR / mem.ram：SRAM
| 指令 | 操作数 ⇒ 结果 | 说明 |
|---|---|---|
| `calvx.mem.decl @名 : 类别, bytes = n [double_buffer]` | 模块级 | 静态存储（A59）；类别 input / output / weights / workspace / kv / ram |
| `mem.addr` | @名 ⇒ p | 只在非用不可时 |
| `mem.alloc_dyn` / `mem.free` | r ⇒ (r ok, p) / p | 运行时分配（只 DDR） |
| `mem.load` / `mem.store` | p ⇒ r / r, p | 标量经地址（相当于 ld.global） |
| `mem.ram.load` / `mem.ram.store` | p ⇒ r / r, p | 标量经地址（相当于 ld.shared） |
| `mem.ram.copy` | V dst, V src（一个 DDR、一个 SRAM） | 按块 |

### view
`view.bind`（@名[字节偏移] ⇒ V）、`view.bind_ptr`（p ⇒ V；类型里带空间 / 形状 / 行距 / 元素 / 读写）、`view.bind_ptr_dyn`（p, strides(r…), valid(r…) ⇒ V；行距里有 `?` 或带尾块 valid，§2.3）、`view.unbind`、`view.subview`（静态偏移）、`view.subview_dyn`（运行时偏移，仍按块）。

### vec：向量（操作 vc）
| 指令 | 操作数 ⇒ 结果 | 说明 |
|---|---|---|
| `vec.cache` / `vec.cache.rows` | — ⇒ vc / vc, index ⇒ vc | 独占整行（A60）；子块只按行 |
| `vec.load` / `vec.store` | vc dst, V src / V dst, vc src | DDR、SRAM 都可；两端元素个数相同即可，按行主序一一对应（搬运途中换形状） |
| `vec.gather_rows` | vc dst, V src, vc idx | 按行号取整行：dst 的第 j 行 = src 的第 idx[j] 行（位不动）；dst 与 src 同元素，dst.shape[0] = 行号个数、其余维之积 = 一行的元素个数；src 只 DDR，规则见 §6.6；越界是无效执行输入（A71） |
| `vec.scatter` | vc dst, vc src, vc idx | 按下标写元素：dst 的第 idx[k] 格 = src 的第 k 个（位不动，按行主序），其余格不动；dst 与 src 同元素、32 位，下标 i32 / ui16、与 src 同个数、不多于 dst；越界或重复是无效执行输入（A73，待定） |
| `vec.copy` 伪 | vc ⇒ vc | 意图搬运（A19） |
| `vec.fill` `vec.iota` | vc dst, r / vc dst {dim} | |
| 一元 | vc ⇒ vc | neg abs sign round floor ceil trunc（超越函数在 q，A65） |
| 二元 | vc, vc|r ⇒ vc | add sub mul div rem mod min max and or xor shl shr sra copysign ldexp；广播按 broadcast_dims |
| `vec.fma` | vc, vc|r, vc|r ⇒ vc | f32 一次舍入；bf16 先在 f32 里算、再 rne 舍成 bf16（KS1 板上读出，见 §9「KS1 VU 的 f32 特殊值」） |
| `vec.cmp` / `vec.select` | 谓词, vc(i1) dst, vc, vc\|r / vc dst, vc(i1), vc\|r, vc\|r | 谓词同 s.cmp |
| `vec.reduce` `vec.scan` | 种类, vc dst, vc src {dim} | 下标升序、次序固定；种类 sum prod max min and or xor；reduce 的 dst 在 dim 上长 1；f32 的每一步同逐元素的 add / mul / max / min（KS1 VU 的规则，见 §9「KS1 VU 的 f32 特殊值」） |
| `vec.sort` `vec.sort_pairs` | vc dst, vc src / vc dk, vc dv, vc k, vc v | 每行（末维）；稳定、totalOrder |
| `vec.reshape` `vec.transpose` `vec.broadcast` `vec.pack` `vec.unpack` 伪 | vc dst, vc src | 改字节的形状变换；目的地作操作数（`vec.transpose %dst, %src [1, 0]`、`vec.unpack %even, %odd, %src`），形状 / 类型须与变换相符 |
| `vec.bitcast` 伪 | vc dst, vc src | 同形、元素同位宽：dst 的第 i 个元素是 src 第 i 个元素的位按 dst 的类型读；不改字节、不换值（A70） |
| 换类型（按值） | — | ⛔ 在 vec，归 q；按位重解释见 `vec.bitcast` |
| 按元素取、DDR 里按下标写 | — | ⛔（A55；按行号取整行见 `vec.gather_rows`，vc 里按下标写见 `vec.scatter`） |

### m：矩阵（操作 mc）
| 指令 | 操作数 ⇒ 结果 | 说明 |
|---|---|---|
| `m.cache` / `m.cache.tile` | — ⇒ mc / mc ⇒ mc | 放 GIB / GOB 由下层按用法推断；子块只按矩阵块 |
| `m.load` | mc dst, V\|vc src | 下层找路（A19）；形状可不同（元素个数相同、行主序一一对应：TU 分块的权重 / KV 块读成逻辑的 [K, N]） |
| `m.store` | V\|vc dst, mc src | 下层找路 |
| `m.fill` | mc dst, r | 清零累加器 |
| `m.mma` | mc acc, mc lhs, mc rhs | 累加次序由 numeric_env（sequential / aligned16） |
| `m.mma_scaled` 伪 | mc acc, mc lhs（fp8 码）, mc rhs（fp8 码）, mc sa（f32 [M, K/32]）, mc sb（f32 [K/32, N]） | DeepSeek 语义：K 每 32 一块，块内 f32 从 0 起 K 升序，× sa × sb，块按升序累加（A66） |

### q：换类型与量化（A27 – A33、A54）
| 指令 | 操作数 ⇒ 结果 | 说明 |
|---|---|---|
| `q.cvt` / `q.cvt.s` | vc dst, vc src / r ⇒ r | **通用换类型**（A64）：源、目标类型由操作数定（A63 的 11 种之间任意两种）；参数：`rounding`（rne 缺省 / rtz / rtp / rtn / rnu / rmm）、`saturate`（整数饱和而非回绕，浮点最大有限值而非 inf）、`nan_to_zero`（NaN ⇒ +0）、`ftz`（非规格数冲 0） |
| `q.u4tobf16` | vc dst, V src | 4 位展开（dm3） |
| `q.i4toi8` | vc dst（i8）, V src（i4） | 4 位码按符号展开成字节，−8 … 7（dm3 的 s4→s8）；不带 scale；两码一字节、偶下标在低 4 位；元素按行主序一一对应（A72） |
| `q.exp` `q.exp2` `q.log` `q.log2` `q.sqrt` `q.rsqrt` `q.recip` `q.sin` `q.cos` `q.tanh` … | vc ⇒ vc | 超越函数（A65），**正确舍入**：参照 = 数学值舍一次（按 rounding 参数，缺省 rne）；下层用什么实现都必须得到这个结果（A67） |
| 同上加 `.approx`（`q.exp.approx` …） | vc ⇒ vc | **硬件近似**：逐位确定（同输入同输出），合同给出每种类型的 ulp 上界与参照实现（KS1：bf16 用硬件查表；f32 用规范里写定的多项式 —— 乘加 + 2^n 拼指数），参照执行器逐位复现（A67） |
| `q.w4tobf16` | vc dst, V（ui4 码 [N, K]）, scale, zero（bf16 [N, K/group]，V\|vc）{group} | (码 − zero) × scale，f32 精确算、舍一次到 bf16；两码一字节、偶下标在低 4 位 |
| `q.w8tobf16` | vc dst, V（i8 码 [N, K]）, scale（f32 [N, 1]） | 对称，每输出通道一个 scale；舍一次到 bf16 |
| `q.fp8tobf16` | vc dst, V（E4M3FN 码 [N, K]）, scale（E8M0 [N/32, K/32]） | DeepSeek V4.1 官方格式；码 × 2^scale 舍一次到 bf16 |
| `q.fp4tobf16` | vc dst, V（E2M1 码 [N, K]）, scale（E8M0 [N, K/32]） | 同上 |
| `q.bf16tofp8` | vc 码, vc scales（E8M0）, vc src | 激活量化：每 32 个一块，scale = 2^⌈log2(amax / 448)⌉，amax 下限 1e-4，夹到 ±448 后 RNE |
| `q.bf16toi8` | vc dst（i8）, vc src, vc scale（f32 [1, 1] 或 [M, 1]） | 按整张 / 按行；x / scale 舍一次（rne）后夹到 [−128, 127] |

### coll：芯粒间（操作 M，A21）
操作数是地址（`!calvx.ptr<ddr|ram>`），不是 view；每颗芯粒跑同一程序，同一地址在各芯粒上指同一块存储。

| 指令 | 写法 |
|---|---|
| `coll.put` | `coll.put %dst, %src, %bytes {peers = array<i64: …>, chan = c}` |
| `coll.wait` | `coll.wait {chan = c, count = n}` |
| `coll.ready` | `coll.ready %dst, %bytes {peers, chan}` |
| `coll.flush` | `coll.flush {chan}` |
| `coll.all_gather` 伪 | `%dst, %src, %bytes {ranks?, chan}`：dst 的第 r 块 = 成员 r 的 src |
| `coll.broadcast` 伪 | `%buf, %bytes {root, ranks?, chan}` |
| `coll.all_reduce` 伪 | `种类, %dst, %src, %count {element_type, order = ascending（缺省）\| tree, ranks?, chan}` |
| `coll.reduce_scatter` 伪 | 同上；src 有组大小个块，成员 r 得第 r 块的合并 |
| `coll.all_to_all` 伪 | `%dst, %src, %bytes {ranks?, chan}`：成员 j 的 dst 块 i = 成员 i 的 src 块 j |
| `coll.send` / `coll.recv` 伪 | `%src, %bytes {peer, chan}` / `%dst, %bytes {peer, chan}`，成对 |

`ranks` 缺省 = 全部芯粒；伪 collective 返回时本成员那一份已完成（目的可读、源可复用）。

### barrier.core：芯粒内
`barrier.core.sync {cores?}`（缺省 = 本调用的全部核）、`barrier.core.signal {cores, chan}`、`barrier.core.wait {chan}`（§6.2）。

## 7. 编码与版本

- opcode 只追加（opcodes.txt），删掉的留保留号；已发布指令的槽位不改，要改就追加新指令。
- `.cvxo` 的指令表指纹是助记符表（按编号）某个前缀的指纹，解码方的表以它为前缀才收。写文件盖**用到的最大编号所在的前缀，至少是 1.0 发布时的整表（136 条）**：
  表追加了新指令之后，没用到它们的文件仍盖 1.0 的指纹（字节与以前写的相同，也还给只认 1.0 那张表的旧工具读）；
  用到新指令、或只有新指令才有的写法（行距里的 `?`）的文件盖更长的前缀，旧工具明确拒收，不会读错。
- 指令表指纹要盖到槽位形状（不只助记符），旧文件要么正确解码、要么明确拒收。
- **1.0 完全清表、重新编号**（A57）：0.x 的编号与保留号不延续；1.0 起执行只追加。

## 8. 与现行 calvx-proto（0.5.0 草案）的对照

| 现行 | 1.0 |
|---|---|
| 张量值（`tensor<…>`）上的 vec / m / quant / coll 共 67 条 | 改成操作 cache / mem 的形式；纯「换看法」的消失进 view / cache 子块 |
| `mem.load` / `mem.store` 整视图形式 | 消失；标量形式保留（经地址）；块数据走 vec.load / vec.store、m.load / m.store |
| `segment`、`mem.alloc`（memref）、`mem.alloc_dyn` | 静态存储由合同声明（基址类别 + 偏移）；运行时只有 alloc_dyn / free |
| `mem.copy` / `gather` / `scatter`（view ⇄ view） | DDR ⇄ SRAM 用 mem.ram.copy；进出 cache 用各族的 load / store；⛔ 按元素取、DDR 里按下标写（A55）；按行号取整行 = `vec.gather_rows`（A71）；vc 里按下标写 = `vec.scatter`（A73，待定） |
| `m.acc.init`、`m.transpose` | fill acc；transpose 归 cache 子块或伪指令 |
| `quant.*` | q.*（类型对命名、带 scale 的反量化） |
| `coll.*`（张量形式）、`coll.send.to`（view） | coll.put / wait / ready / flush + 伪指令（mem 形式） |
| `barrier.chiplet_group` / `core_group` / `local` | 芯粒间同步归 coll；芯粒内 barrier.core.* |
| 资源属性（resource_* / backing） | 由「合同里的静态存储声明 + view 的占用期 + cache」替代 |
| `calvx.program` 的 `chiplets` | 保留，并升级为必须声明（A53） |

## 9. `.approx` 的参照实现（f32，写定；bf16 待定）

f32 的 `q.*.approx` 由下面写死的序列定义：每一步都是一条 f32 运算，按 **rnu** 舍入（KS1 VU 的加减乘），`finite_only`；
参照执行器与后端逐位照它（KS1 的 VU 没有 f32 的超越函数，板上输出全 0；这些序列只用加减乘、取大取小、位运算与 bf16 的硬件 rsqrt）。
常数都按 f32 的十进制最短写法给出（同 IEEE 的就近解析）。

**exp.approx**（docc `crates/calt/tests/exp.calvx.mlir`，softmax 用）：
```text
x ← min(max(x, −87), 88)                        2ⁿ 保持规格数
s = x · 1.44269502 + 12583039                   12583039 = 1.5·2²³ + 127：s 的尾数低位 = n + 127，n = x·log₂e 就近取整（中间往 +∞）
n = s − 12583039                                精确
r = (x − n · 0.693359375) − n · (−2.12194442e−4)    Cody–Waite（ln2 分两段：0.693359375 只 9 位 ⇒ n·hi 与 x − n·hi 精确）
p = ((((((r·1.98412701e−4 + 1.38888892e−3)·r + 8.33333377e−3)·r + 4.16666679e−2)·r + 0.166666672)·r + 0.5)·r + 1)·r + 1
y = p · bitcast_f32(bitcast_i32(s) << 23)        (n + 127) << 23 就是 2ⁿ 的位型
```
**exp2.approx**：exp.approx(x · 0.693147182)。

**recip.approx**（d ≠ 0；政哥 `ks1.recip_ks1`）：a = |d|；r₀ = (f32(rsqrt_bf16(bf16_rne(a))))²；两步 r ← r · (2 − a·r)；结果带 d 的符号。

**rsqrt.approx**（v > 0；`ks1.rsqrt_ks1`）：y₀ = f32(rsqrt_bf16(bf16_rne(v)))；h = v · 0.5；两步 y ← y · (1.5 − (y·y)·h)。

**sqrt.approx**（p ≥ 0 的正规数；`ks1.sqrt_ks1`）：y = rsqrt.approx(p)；s = p · y；一步 s ← s + (p − s·s) · (0.5·y)。

**log.approx**（v > 0 的正规数；Cephes logf，`ks1.log_ks1`）：
```text
m₀ = bitcast_f32((bits(v) & 0x7FFFFF) | 0x3F800000)，k₀ = 指数(v) − 127
big = m₀ ≥ 1.41421356：x = (big ? m₀·0.5 : m₀) − 1，e = big ? k₀ + 1 : k₀
z = x·x
p = x · 7.0376836292e−2；依次 p = (p + c)·x，c = −1.1514610310e−1, 1.1676998740e−1, −1.2420140846e−1, 1.4249322787e−1,
    −1.6668057665e−1, 2.0000714765e−1, −2.4999993993e−1；p = p + 3.3333331174e−1
y = x · (z · p) + e · (−2.12194440e−4) + z · (−0.5)             （从左往右逐次加）
ln v = (x + y) + e · 0.693359375
```
**log2.approx**：log.approx(v) · 1.44269502。

**tanh.approx**：t = exp.approx(2·min(max(x, −9), 9))；tanh = 1 − 2 · recip.approx(t + 1)。

**sin / cos.approx**：f32 暂不提供（后端拒）。

**bf16**：bf16 的 `.approx` = KS1 硬件表（exp / exp2 / rsqrt / sqrt / log2 已在板上穷举过）；表要从板上逐值读出入库（65536 个输入），入库之前参照执行器按「f32 参照 ⇒ bf16 rne」算、只作近似对照。

**bf16 的 rsqrt.approx**（KS1 `v.multifunc` func_sel = 2）已按板上读出的表入库（2026-11-01 KS1 板上：65536 个位型各一遍，两核读回逐位相同；参照执行器 `src/emu/machine/rsqrt.rs`，`tests/ks1_rsqrt` 逐项对读回）：
- 正规数 x = 2^(e−127)(1 + m/128)（e 是指数字段）：输出只随（e 的奇偶，m）变——输入的指数每差 2，输出的码差 128（指数差 1），独立项只有 256 个。偶数 e（真指数 E = e − 127 为奇数）的一半是截断（朝零，板上值 − 精确值 ∈ (−1, 0] ulp），
  奇数 e（E 为偶数）的一半两边都有、没有固定偏置的舍入解释。与正确舍入的 1/√x 相比，32512 个正规数里 14097 项差一个码（−1 有 12700 项、+1 有 1397 项）。输出随输入单调不增。
- 特殊值：+0 ⇒ +inf，−0 ⇒ −inf；其余负数（含 −inf、负非正规数）⇒ +0（**不是 NaN**）；+inf 与 NaN（指数字段 255，正的）⇒ +0（NaN 不传播）；正非正规数按「前导 1 归一化后」当正规数查（不冲零）。
f32 的 recip / rsqrt / sqrt / tanh 的 `.approx` 以它为起步值 y₀（上面的序列）。bf16 的 exp / exp2 / sqrt / log2 的表还没读出入库，仍按「f32 参照 ⇒ bf16 rne」、只作近似对照。

**KS1 VU 的 f32 特殊值**（2026-11-01 KS1 板上读出：16 个特殊 f32 两两成对的 256 格，每个运算一遍，两核逐位相同；`tests/ks1_f32_special` 逐位对）。16 个运算的输出里**一个 NaN 也没有**：VU 的 f32 运算从不产生 NaN，无效输入静默变成零或 inf。规则：
- `add` / `sub` / `mul`：任一操作数是 NaN ⇒ +0；无效运算（inf − inf 同号、inf + (−inf)、0 × inf）⇒ +0；**精确结果是零一律 +0**（(−0) + (−0)、(−0) − (+0)、0 × 负数 板上都是 +0，IEEE 是 −0）；其余照 IEEE（溢出 ⇒ ±inf，非正规数照常）。
- f32 `mul` 的乘积落在次正规范围（精确乘积的绝对值 < 2^−126）：**舍两次**——先按 rnu 舍成 24 位有效数字，再就近偶舍到 2^−149；**非零乘积舍成零时保留符号**（负的得 −0）。
  2026-10-29 KS1 板上 `p2_addsubmul` 的 `v.mul` 7808 个 lane 逐位（`tests/ks1_f32_mul`）：一次 rnu 舍到 2^−149 错 14 个 lane（平局与贴着平局的格），下溢一律 +0 错 697 个。
- `max` / `min`：任一是 NaN ⇒ 零，符号取 NaN 的（两个都是 NaN 取第一个操作数的）；零按 +0 > −0 排。
- `neg`：NaN ⇒ 取负的带符号零（+NaN ⇒ −0，−NaN ⇒ +0）；`abs`：NaN ⇒ +0。
- `q.cvt` f32 ⇄ bf16：NaN ⇒ 带 NaN 符号的零；inf、非正规数、溢出照常。
- `.approx` 序列的每一步都套上面的规则，所以无效输入在序列里怎么走就怎么出：recip(±0) = ±inf（0 × inf = +0 之后 2 − 0 = 2）、recip(±inf) = ±0、recip(NaN) = ±inf（abs(NaN) = +0，结果取 NaN 的符号位）、
  sqrt 对 ±0、负数、±inf、NaN 一律 +0、rsqrt(±0) = ±inf、rsqrt(NaN) = ±inf、exp(NaN) = 1（取大取小把 NaN 夹成零）、log(−x) = log|x| + 256·ln2（序列在位型上逻辑右移 23 取指数，符号位成了指数的第九位）；
  推论：全 −inf 的 softmax 行（−inf − (−inf) = +0 ⇒ exp = 1）在板上得均匀分布、不是 NaN；依赖 NaN 传播来发现数值问题行不通。
- f32 的 `vec.reduce` / `vec.scan`：每一步就是上面的 add / mul / max / min（舍入照指令的 numeric_env），所以零结果一律 +0、NaN 进来得 +0（calvxus#18）。
  依据：下层把 f32 的归约拼成一串 VU 加法；板上证据到单条 VU 运算的读回为止，端到端的归约没单独上板。每行仍从第一个元素起，只有一个元素的行、scan 的第一个元素是元素本身。
- bf16 的 `vec.fma`（KS1 的 v.ma）：每个元素 = rne_bf16( f32_add( a·b, c ) )——两个 bf16 的积在 f32 里精确，加 c 同上面 f32 的 add、固定 rnu（平局朝 +inf），
  再按 rne 舍成 bf16；**不读 numeric_env**，不是一次舍入（calvxus#19）。2026-11-07 KS1 板上，W4 kernel 的行标量形 v.ma 共 65536 个元素（两核逐字节相同）：
  域外的 6144 格只有这个模型全中（一次舍入错 512 格；f32 那一步换成 rne 错 128 格）。零的符号、次正规、溢出、NaN 与 inf、同形编码的 v.ma 没量，照 f32 的 add / mul 走。
- 没量过的（仍是 IEEE）：标量核的 s.*、bf16 与整数的 vec.reduce / scan、f32 的 vec.fma、bf16 的 VU 运算；量过是 IEEE 的：vec.cmp / select（NaN 比较为假、ne 为真，按位选）、copysign（按位）。
- 以前的已知残差（1 / 1792 格）：`A × recip.approx(B)`，A = 最小非正规数、B = 2.0——A × 0.5 恰在 2^−149 的半格上，板上 +0；由上面「次正规乘积舍两次」解释，不再是残差。
