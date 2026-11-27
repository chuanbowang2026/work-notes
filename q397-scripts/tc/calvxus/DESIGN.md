# CalVX 1.0 设计稿

> 状态：草案。**下面「已定」一节优先于后文**；后文是 2026-10-29 的初稿，与已定冲突处以已定为准、待重写。

## 已定（2026-10-29，与用户讨论）

| # | 决定 | 用户原话 / 要点 |
|---|---|---|
| A0 | **CalVX 本身是资源级 IR**（选项 b）：每个程序都带完整的存储规划；高层张量写法属于 CalVX 之上（calkernel / 生成器），docc 吃规划好的程序 | 「资源模型是对的」「1 是 b」 |
| A1 | **存储空间是抽象空间**（像 PTX），不照搬 KS1 的物理空间；容量 / 对齐由目标描述给 | 「肯定是 a，抽象空间，因为底层 vu 只能走某些 ocm，那么 vec 操作逻辑上给 store 和 load 之类的就可以了，操作起来只能是 vec 在操作」 |
| A2 | **硬件约束在设计上消除**，不靠规划方事后满足、也不靠后端补救：规定「谁只能产出什么、谁只能接受什么」（每类指令能读哪些空间、能写哪些空间，类型上就写死） | 「从 calvx 设计上就应该避免这个问题，比如谁只能产出什么，谁只能接受什么」 |
| A3 | **存储用 alloc / free / bind / view 管理**：在抽象空间里显式分配与释放，view 绑在分配出的存储上，经 load / store 与计算交接 | 「肯定是用 alloc，free，bind，view 的操作 mem」 |
| A4 | **张量指令都不要了**：没有张量值；计算指令直接读写空间里的 view | 「张量指令都不要了」 |
| A5 | **mem 操作真实内存、生成与销毁 view；vec、m 只操作 view**。只有张量（大块内存）是 view；**标量都是寄存器与虚拟地址** | 「mem 是操作真是内存和生成 view 和销毁 view，vec 就是操作 view，m 也是操作 view。只有张量或者说大块内存是这样 view，标量都是寄存器和虚拟地址」 |
| A6 | **两类空间**：可随机寻址的（DDR，SRAM 若能随机寻址也算）有地址，地址是标量、**带空间**，标量可以经地址读写；**片上缓冲（L1B、VB 之类）没有地址的概念，是 tile**，标量不能操作（本来也不能），只有 vec / m / mem 经 view 操作 | 「比如 l1b，vb 之类的就没有地址的概念，而是 tile，这就不能让标量操作，本来也不能。ddr 可以，sram 如果也可以也行，这种本来就可以随机寻址的就没问题，带空间」 |
| A7 | **view.bind 绑定 alloc 出来的存储，view.unbind 才声明这块空间没人用了**；冲突在 CalVX 层面避免（bind 到 unbind 之间是这个 view 对这块存储的占用期） | 「view.bind 绑定一个 alloc 出来的 mem，view.unbind 才能声明这个空间没人用了，在 calvx 层面避免冲突」 |
| A8 | **读可共享、写独占**：多个只读 view 可同时绑同一块存储，有写的 view 必须独占（bind 时声明读 / 写）。**一个 .cvxo 里存储与 view 都可以复用**：同一块 alloc 可反复 bind / unbind，不用重新 alloc | 「b，一个 cvxo 里面完全可以复用 view，不用重新 alloc」 |
| A9 | **view.unbind 只是检查性质的声明**，机器码里没有对应操作；它给 CalVX 层的冲突检查一个占用终点 | 「B2 是 b，实际机器码没有 unbind 操作，本就是一个检查性质的东西」 |
| A10 | **执行按程序次序**：vec / m / mem 读写 view 的先后由程序次序定，引擎之间的同步由后端负责 | 「T6 是 a」 |
| A11 | **tile 由程序声明有哪些、多大、生存期，放在哪由后端定**；且 **tile 由操作它的那类指令自己管**：TU 的 tile 由 m.* 管（如 m.cache），VB 的 tile 由 vec.* 管（如 vec.cache），不放进 mem | 「T1 最好是 a，但是我建议 tile 这个玩意让具体的操作去操作，比如 tu 就让 m. 来操作，vb 就让 vec 来操作，vec.cache，m.cache 这种」 |
| A12 | **L1B（搬运中转）最好不对程序暴露**：mem.copy 经不经它由后端定；做不到再退成 mem 自己管（mem.cache） | 「c1，能 b 最好，不能就 a」 |
| A13 | **TU 的 cache 是抽象的**：m.cache 不指明放在 GIB 还是 GOB、哪个 bank，由下层按用法推断放到哪里 | 「tu 的 cache 抽象让下层去猜放到哪里」 |
| A14 | **cache 出来的 tile 不需要释放**：它本来就在那块片上存储里，不存在释放过程 | 「释放不需要释放，因为那玩意实际就存在在那里面，不存在释放过程」 |
| A15 | **cache 与 view 都是直接的操作对象**：view 经 bind 绑在 mem（可寻址存储）上；cache 拿出来就直接用，**不能被 bind**（不可随机寻址） | 「cache 和 view 作为直接操作对象存在，view 可以 bind 一个 mem，cache 也可以直接拿出来用，cache 不可以被 bind，因为不可随机寻址」 |
| A16 | **cache 可以只用一部分**：有专门取 cache 子块的写法，只允许按粒度对齐的取法（整行、整块） | 「E1 b」 |
| A17 | **粒度问题由操作数的设计避免**：各指令操作数的形态本身就定成不会碰到粒度问题，不另设「cache 时要满足粒度」的规则 | 「E2 在设计上的操作数避免这个问题」 |
| A18 | **搬运归各指令族自己**：vec.load（view → vec.cache）/ vec.store（vec.cache → view）、m.load / m.store，不用通用的 mem.copy 碰 cache | 「E3 肯定是 b」 |
| A19 | **m.load 来自 view 或 vec.cache**；**m.store 去往 view 或 vec.cache**（下层自己找路，如 VB → L1B → GIB、GOB → VB）；**vec.cache 之间的搬运做成伪指令**（如 vec.copy），表达意图，由下层负责翻译 | 「F1 是 b，F2 是 b，F3 可以做假指令，相当于下层负责翻译意图」 |
| A20 | **伪指令是正式类别**：语义严格定义，实现方式（几条机器指令、走哪条通路）归下层；下层翻译不了必须拒收 | 「G1 是正式的」 |
| A21 | **coll 操作 mem，不是 view**（底层似乎不支持 view 形式） | 「coll 必须是 mem，不是 view（因为似乎底层不支持）」 |
| A22 | **m.cache 能否混用角色（操作数 / 累加器）看底层是否支持**：支持就收，不支持就拒 | 「G3 看底层是否支持」 |
| A23 | **cache 不做 bind 式冲突检查（程序次序即可），同一空间的 cache 总量超过目标容量即非法**——为了高性能 | 「G4 对的你说的对，要不然咋高性能」 |
| A24 | **可寻址存储两种来源**：mem.alloc 静态的（启动时给出）、mem.alloc_dyn 动态的（运行时给） | 「B5 有 alloc 静态启动时给出还有 alloc_dyn 动态给」 |
| A25 | **静态 alloc = 机器码加载时单独开好的一块缓冲**；级联（多个 kernel 串起来）时可以优化掉这块缓冲 | 「静态 alloc 就是直接在机器码加载的时候单独开一块缓存准备好，或者可以集联优化掉这个缓冲区」 |
| A26 | **coll 不保证强一致**：异步发出，要 coll.wait 才保证完成——为了高性能（通信与计算重叠） | 「coll 这个不保证强一致性，因为 coll.wait 还是要做的，为了高性能」 |
| A27 | **quant 改为 q.\***：明确的「量化摄入」操作（把量化数据——打包码与 scale——摄入计算），不再是通用的分组量化运算；在线量化本身用 vec 写 | 「那么 quant 改为 q. 作为明确的量化摄入操作」 |
| A28 | **静态 mem.alloc 只用于 host 的输入与输出**：要让 devicert 预留；除此之外没必要有 alloc（中间结果在 cache，或运行时 alloc_dyn） | 「只有 host 输入和输出理论上是 alloc 静态，需要让 devicert 预留，否则没必要 alloc 这个操作啊」 |
| A29 | **q.\* 是带舍入的换类型操作**（如 q.u8tobf16）：执行时下层转成 vec 运算 + 写模式寄存器（KS1 的 *_quant：舍入、溢出、NaN、非规格数） | 「舍入操作的执行，比如 q.u8tobf16 之类的，下面转化 vec + 写寄存器」 |
| A30 | **q 指令按类型对命名**，每对一条（q.u8tobf16、q.f32tobf16 …），语义与下层实现都具体 | 「K2 的 a 是对的」 |
| A31 | **带 scale 的反量化属于 q**（码 × 按组 scale）；K4（在哪执行、能否边搬边转）的细节以 docc 的 calq 为准 | 「K4 的细节在 calq 里应该有，K5 当然了」 |
| A32 | **先定 CalVX，再做实现**：calq 等现有实现不全，不作为设计的约束 | 「现在的 calq 实现也不全，先做 calvx 在做实现」 |
| A33 | **q 指令的输入输出就用 cache 与 view**（与别的指令族一样）：源可以是 view（从可寻址存储摄入）或 cache，目的是 cache；排布、组长由操作数的类型与指令定义表达，不另设机制 | 「L4 的输入和输出用之前的 cache 和 view 就行了」 |
| A34 | **修正 A28**：静态 alloc 不只给 host 输入输出，也包括权重、激活工作区、同步资源、KV 指针表——都由 devicert 预留（依据：calbin 的 ibuf / obuf、param_blk、dram_rsvd、sram_rsvd、sync_rsvd、kv_cache） | 「A28 修正」 |
| A35 | **静态 alloc 的地址 = 程序启动时给的起始地址 + 相对偏移**，做出类似虚拟地址的效果（程序里只有偏移，基址运行时给） | 「M2 应该是在程序启动时的起始地址的 offset 相对偏移，实现类似虚拟地址效果？」 |
| A36 | **输入输出的 ping / pong 双份要显式表达** | 「M3 当然」 |
| A37 | **coll 两层都要**：伪指令（all_reduce 等，下层展开成搬运 + vec 归约）和相对底层的指令（字节搬运） | 「M4 肯定是伪指令和相对底层指令都要有」 |
| A38 | **同步寄存器（锁槽）绝不直接暴露**，只以 wait、barrier 这类抽象出现 | 「M5 绝对不能直接暴露，但是可以做成 wait 和 barrier，这种不暴露底层」 |
| A39 | **静态基址按类别分**：权重一个（多个子模型共享）、激活工作区一个、输入输出一个 | 「N1，b」 |
| A40 | **SRAM 不放权重**：它理论上属于 L2 cache | 「Sram 不应该放权重，它属于 L2cache 理论上来说」 |
| A41 | **KV cache 就是 mem**（特殊的或普通的 mem 都行）：指针表、按需增长是运行时的事，CalVX 只当它是一块 mem | 「N3 就是特殊 mem，或者说他就是普通 mem」 |
| A42 | **ping / pong 用双缓冲 mem 类型表达**，下层按阶段自动选 | 「N4 是 b 是最好的」 |
| A43 | **coll 底层那一层由我设计**（见下方「coll 底层设计草案」） | 「N5 你设计一下就行了」 |
| A44 | **coll.ready 保持显式，但不强制**：程序可以不写，出问题由程序负责——这是留给性能优化的空间 | 「P1 保持显，允许他出问题，这是性能优化的空间」 |
| A45 | **通道号由程序写抽象编号**，下层映射到同步槽 | 「P2 肯定是 a 是最好的」 |
| A46 | **coll 伪指令可以多一些**（不只按组内 rank 升序一种归约次序，比如树形等，各自是一条伪指令、各自的次序写明） | 「P3 的伪指令可以更多一些」 |
| A47 | **SRAM 也归 mem 控制**；coll 能否用 SRAM 中转以底层为准 | 「P4 也属于 mem 控制，但是我记得 coll 不能用 sram 中转，你看底层」 |
| A48 | **SRAM 允许直接操作、直接传递**（coll 可以用 SRAM；D2D 硬件直连 SRAM，devicert 的 DMA 闸也不禁）；**设计 mem.ram.\* 一族 SRAM 操作**（mem.ram.load 之类），SRAM 也可以 view / bind | 「那肯定是允许直接操作和传递 sram 了，我建议设计 mem.ram.load 和之类的一系列 sram 操作，也可以 view 和 bind」 |
| A49 | **同一芯粒的多核看到同一块 mem，地址差异（CCU1 = CCU0 + 1 GiB 之类）由下层处理**；**芯粒内的调度与同步是 barrier.core.\* 一族，芯粒间是 coll** | 「地址差异由下层处理，对，barrier.core_group 对，甚至可以叫 barrier.core.xxx 做 chip 内调度，coll 做 chip 间」 |
| A50 | **DDR 不按空间分族**：DDR 用不带空间的 mem.\*，SRAM 单独 mem.ram.\*。mem.ram.\* 草案照收：mem.ram.load / store（标量经地址）、mem.ram.copy（SRAM ⇄ DDR 按块）；SRAM 地址可 view.bind，vec / m 的 load / store 与 coll.put 都能用 SRAM；SRAM 只有静态预留，没有运行时分配 | 「R2 是对的，ddr 不要分」 |
| A51 | **barrier.core.\* 按草案**：barrier.core.sync（同芯粒指定几个核全到）、barrier.core.signal / barrier.core.wait（单向通知与等待，CCU0 → CCU1 的生产者 / 消费者交接）。核内任务分配的写法（是否进这一族，还是 sys.query core_id 加分支）未定 | 「R3 就按你这样弄」 |
| A52 | **芯粒内的任务分配（我定）**：两层。① 静态：程序合同里的 invocations 声明「哪个函数在哪组核上跑、谁先谁后」（现有 groups / invocations 的形状，补齐定义），与芯粒数一样只声明需要几个核、不绑物理核；② 动态：同一函数在一组核上 SPMD，用 sys.query core_rank / num_cores 切数据、加分支做分工。核之间的交接只用 barrier.core.sync / signal / wait。不另设「任务分配」指令 | 「chip 内任务分配你自己考虑」 |
| A53 | **⭐ 每个 .cvxo 必须预先声明需要几颗芯粒**；可以在芯粒数 ≥ 它的任何设备上运行；绑定哪几颗物理芯粒是运行时决定的。虽然只有 chip0 能和 host 对接（host 的输入输出经 chip0 进出），这条也是必须的 | 「calvx 的定义，必须强调，所有 cvxo 要预先声明需要的 chip 数量，并可以在大于等于 chip 的设备上运行，绑定哪些物理 chip 是运行时决定的内容。虽然只有 chip0 可以和 host 对接，但是这件事是必须的」 |
| A54 | **数值的精度与舍入问题都归 q.\* 负责**：超越函数精度（D1）、rnu 下的 sqrt / 超越函数（D2）等不在 vec 上定，换精度、舍入的地方在 q（D3「是否清表」用户一并划给这条，含义待确认） | 「D1-D3 肯定是在 q. 里面负责」 |
| A55 | **不做按下标的搬运**，只按块搬（原 mem.gather / scatter、vec.gather / scatter 都不要）。2026-11-06 用户推翻其中按下标取整行的一半，改为一条指令（见 A71）；按下标写、按元素取仍照本条（vc 里按下标写元素另提了 A73，待定） | 「下标搬运本来就不太应该，应该按照块搬运」 |
| A56 | **地址尽可能少出现**：程序里尽量用 mem / view / cache 这些对象说话，裸地址只在不得不用处出现 | 「地址这个事情尽可能减少存在」 |
| A57 | **1.0 完全清表、重新编号**（D3）：0.x 的编号与保留号不延续，1.0 起再执行只追加 | 「D3 肯定是完全清表重新做」 |
| A58 | **照 PTX 对应**：PTX 的 global = DDR（mem.\*），shared = SRAM（mem.ram.\*），cache 按之前的设定（vec.cache ≈ shared 上的操作数块、m.cache ≈ Blackwell tensor memory）；view ≈ TMA 的 tensor map。按 PTX 默认（用户说参考 PTX，未单独回）：地址作为带空间的标量类型只留在标量一档（经地址读写、动态偏移算术、view.bind 的起点）；静态存储用符号，可以取出地址（同 mov r, sym）；不设 generic 地址 | 「global 就是 ddr，shared 就是 sram，cache 就按之前设定的」 |
| A59 | **静态存储用模块级符号声明**：`calvx.mem.decl @名字 : 类别, 空间, bytes = N, [double_buffer]`（类别 io<in> / io<out> / weights / workspace / kv / ram 决定基址）；`view.bind` 直接收「符号 + 偏移」，动态地址时才用 `!calvx.ptr<ddr|ram>`；读写方式写在 view 类型里 | 「1 可以」 |
| A60 | **cache 独占整行**：vec.cache 一行占满目标的一行，不满时补齐区归这块 cache 自己；子块只按行 / 块取；接受窄 cache 浪费容量的代价 | 「2 接受代价」 |
| A61 | **目标参数焊死在规范里，不存在配置**：行宽、矩阵块粒度、容量、coll 的对齐与粒度、核数等是 CalVX 定义的一部分（常数），不是可换的目标描述文件 | 「3 这个玩意应该是焊死的，不存在配置」 |
| A62 | **DDR 侧 view 的粒度在类型上写死**：每行字节数是 32 B 的整数倍、起点 32 B 对齐，不满足就不能 bind；形状不齐由上层补齐（⛔ 后端读回合并当常规手段） | 「1 选 a」 |
| A63 | **元素类型焊死成 KS1 的一组**：可计算的 11 种（PRED、u8、i8、fp8 E4M3FN、fp8 E5M2、u16、i16、bf16、u32、i32、f32）；只能存储、经 q 摄入的：u4 / i4、fp4 E2M1、E8M0；标量寄存器另可用 i64（11-07 修订：DS4.1 的 engram 哈希按 64 位整数算，标量核本来就是 64 位；tile 与 view 的元素不变）。⛔ f16 / f64 / tf32 / f6（取代 0.5 里「收任何元素类型」） | 「2 焊死」；i64：「改规范收 i64（推荐）」（11-07） |
| A64 | **普通换类型是一条通用指令**（如 q.cvt：源、目标类型由操作数定，舍入 / 溢出 / NaN / 非规格数是参数），**取代 A30 的「每个类型对一条」**；按格式的反量化 / 量化仍各一条（q.w4tobf16 …） | 「3 做通用转化」 |
| A65 | **超越函数整体搬进 q**（q.exp、q.exp2、q.log、q.log2、q.sqrt、q.rsqrt、q.recip、q.sin、q.cos、q.tanh …），精度合同写在 q；vec 不再有超越函数 | 「7 选 a」 |
| A66 | **其余按方案**：可分配量 = 实现容量（VB 512 KiB、GIB0 / 1 各 64 KiB、GIB2 32 KiB、GOB 256 KiB，每核），SRAM 每芯粒最多声明 16 MiB；量化格式表（w4 / w8 / fp8 32×32 E8M0 / fp4 每 32 E8M0 / 激活 fp8 量化）；`m.mma_scaled` 伪指令（K 每 32 一块，块内 f32 从 0 起 K 升序，× sa × sb，块按升序累加）；伪指令目的地作操作数（vec.transpose %dst, %src {perm}） | 「其他按方案」 |
| A67 | **q 的超越函数每条两个版本**：`q.exp` 等 = 正确舍入（参照 = 数学值舍一次，慢）；`q.exp.approx` 等 = 硬件近似（快），逐位确定（同输入同输出），合同里给出每种类型的 ulp 上界与参照实现（KS1 bf16 的查表、f32 的多项式），参照执行器逐位复现 | 「c」 |

未定（用户在想）：引擎与异步是否显式、核内并行（worker / task）、coll 在资源层的形式、规划由谁做、资源验证是否必过、已做的张量形式指令去留。

### 1.0 之后的追加（0.1.4 起）

编号接 A67。追加的指令、枚举取值只追加，已发布的槽位不动（A57）。
crate 版本 0.1.3 ⇒ 0.1.4，纯追加（不发 0.2.0）：追加了指令与新写法，没用到它们的文件指纹不变、旧工具照读；
用到的文件盖更长的前缀，只认旧表的工具明确拒收。没有删改任何已发布的槽位、枚举取值与 1.0 的字节；
往返见 `tests/dynamic.rs`（`.cvx` / `.cvxo` / MLIR 三处）与 `tests/data/mem.mlir` 追加的用例。

| # | 决定 | 要点 |
|---|---|---|
| A68 | **view 的行距可以在运行期给**：类型里 strides 允许写 `?`（形状仍静态）；新指令 `view.bind_ptr_dyn 地址 strides(…) valid(…)`（136 号）：每个 `?` 一个 index 操作数（元素，按维序），`valid` 0 个（整块有效）或 rank 个（尾块：读越界得 0、写越界不写） | 来自 kernel 整数实参的行距若只能是常数，同一个 kernel 要按取值各出一份程序；运行期行距把「取值」从程序挪到发射时。A62 对运行期行距变成程序对调用方的前置条件（类型上查不了了）；0 行距只许只读视图（只读广播）。全静态的绑定仍写 view.bind_ptr（一件事不写两种）；带 valid 的 view 先不许再取子视图（只收紧不放松：以后放开不会破坏已有的程序，现在放开了再收就会） |
| A69 | **`.cvxo` 的指令表指纹盖「用到的最大编号所在的前缀，至少是 1.0 的整表」** | 表追加之后：旧文件照收（解码方的表以它的指纹为前缀）；没用新指令的新文件仍盖 1.0 的指纹（解码再编码不改文件，只认 1.0 那张表的旧工具也读得了）；用到新指令或新写法（行距里的 `?`）的才盖更长的前缀，旧工具明确拒收。编号的意思永不变（A57）是它成立的前提 |
| A70 | **`vec.bitcast`（137 号，伪指令）：vc 之间同形、元素同位宽的按位重解释** | §4.2 把不改字节的换看法交给 cache 子块 / view，可 `vec.cache.rows` 不换元素类型，vc 上换个类型看同样的位就没有路：只能把块存进 DDR、按另一种类型绑个 view 读回来（DS41 的 MINI 每步解码约一百万次这样的来回）。不改字节、不换值（换值归 q.cvt）；只收同位宽（换位宽要定 lane 的次序，执行器按元素存）；后端可以就地换个看法。crate 版本照 A68 的做法出 patch 版，纯追加 |
| A71 | **按行号取整行（`vec.gather_rows`，138 号）：DDR 表的整行按 vc 里的行号取进 vc** | 用户 2026-11-06 答 Q-59「Q59做吧」：部分取代 A55「不做按下标的搬运」，只放开取整行进 vc 这一种；仍 ⛔：按下标写（scatter）、按元素取、DDR 到 DDR、SRAM 源、运行期才定的行数、行号放在 view 里。DS4.1 解码按 top-k 取 KV 行、取 embedding 与 Engram 的行，今天在主机上取好再上传；一条 dm0.embedding 就能在卡上取。表只收 DDR、行距全静态、行距是 64 B（一个 token）的整数倍且不小于一行、一行 32 B 的整数倍且 ≤ 64 KiB、行内紧排、起点 64 B 对齐、不带 valid；行号 i32 / ui32，1 … 16383 个，全部读完才写；越界（含负的 i32）是无效执行输入（§5 第 5 条）：执行器报错，后端不查。dst 与表同元素、dst.shape[0] = 行号个数、其余维之积 = 一行的元素个数（同 vec.load，搬运途中换形状）。规则只写在 `rows::plan` 一处，verify、执行器、docc 的下降都调它。真指令：一条 DDR ⇒ vc 的搬运，L1B 中转与行号换算归后端。crate 照 A68、A70 出 patch 版，纯追加 |
| A72 | **4 位码按符号展开成字节（`q.i4toi8`，139 号）：i4 view ⇒ i8 vc，−8 … 7** | DS4.1 的 FP4 路由专家：E2M1 码按符号展开成字节后，在 8 位道上 × 4、与 0x9C 就是 E4M3 码（值 × 2⁻⁶，并进块尺度），能直接进 FP8 × FP8 的矩阵乘，不用先解成 bf16。KS1 的 dm3 l1b2vb 有 s4→s8（convert_mode 3），1.0 只有 `q.u4tobf16`（u4 ⇒ bf16），写不出按符号展开成字节。只换类型、不带 scale（不是反量化，反量化归 q.*tobf16）；只收 i4 ⇒ i8，元素个数相同、按行主序一一对应；两码一字节、偶下标在低 4 位（同 `q.u4tobf16`）。摄入（L1B 中转、边搬边展开）与行距、对齐、每条的码数这类限制归下层，同 `q.u4tobf16`（后端照它能下降的拒，报清楚）。执行器也只收 i4 ⇒ i8。crate 照 A68、A70、A71 出 patch 版，纯追加 |
| A73（待定） | **按下标写元素（`vec.scatter`，140 号）：vc 之间 `dst[idx[k]] = src[k]`，32 位元素，下标 i32 / ui16** | 提议，还没拍板：部分取代 A55 余下的「按下标写」，只放开 vc 到 vc、逐元素的这一种；DDR 里按下标写、按元素取仍照 A55。来由是 MoE 路由在卡上做计数排序（moe_align）：每个（token，专家）对的目的格由前缀和算出，最后一步把对的序号写到目的格——这就是一次按下标写；不用它只能两两比较求名次（KS1 板上 128 个专家、256 个 token 要 12.5 ms）或回主机排。KS1 有现成的一条：dm2.indexop 模式 1 在 VB 里按下标表写（表项 0xFFFE 不写）。src 与 idx 同个数、按行主序一一对应，dst 任意形状、按行主序编号，dst 与 src 同元素且是 32 位（i32 / ui32 / f32），src 不多于 dst；没写到的格留原值；下标与源全部读完才写（源或下标与 dst 共用存储照读原来的数）。下标两两不同、都在 [0, M) 里：越界（含负的 i32）或重复是无效执行输入（§5 第 5 条）：执行器报错、dst 不动，后端不查；写的次序因此不必规定（dm2.indexop 读表的次序不是行主序）。dst 的大小上限（KS1 的表是 u16、0xFFFE 留作不写）、下标表的排法归后端，下降不了的照拒、报清楚。类型规则静态检查与执行器共用一个函数（emu 的 `scatter::rule`）。编号接在 0.1.18 的表尾；0.2.0 的 140 号是 cache.copy，用到本条的 `.cvxo` 盖的指纹与它对不上，0.2.0 照 A69 明确拒收，不会读错 |


## 0. 目标

CalVX 是 dopamine 的虚拟指令集（对标 PTX）：上层（calBLAS / calDNN 的生成器、calkernel）只写 CalVX，后端（docc ⇒ KS1）只吃 CalVX。
它要同时做到三件事：

1. **表达力**：上层语义能直写，不绕路（整数、fp8 / fp4、量化、广播、TP / EP / PP 并行）。
2. **确定性**：每条指令的结果逐位可定义（数值合同），参照执行器（cvxo）能逐位给出，板子能逐位对拍。
3. **可演进**：编号只追加，旧 `.cvxo` 要么正确解码、要么明确拒收，绝不读错。

## 1. 现状的结构问题（为什么要重做）

| # | 问题 | 例子 |
|---|---|---|
| P1 | 两套数据模型拼在一起 | 张量值模型（vec + mem.load/store）与 caltc 的资源模型（ResourceBacking / Worker / Domain / Task / Object / Program 属性、`static_resource_v2`、event 的四级 completion） |
| P2 | 两套内存抽象 | `mem.alloc` 是 memref，`segment` + view 是另一套；标量读写两边都能做 |
| P3 | 同类指令两套写法 | Core 与 calculet 扩展各一套 class：vec.add 的 rhs 收标量、vec.max 原来不收；vec.exp 的描述「for softmax」 |
| P4 | 字符串属性 | vec.scan / vec.permute 的 kind、sys.query、mem.fence 的 direction、barrier 的 phase |
| P5 | 归属错位 | m.transpose 是纯搬运却在 matrix 下；m.acc.init 就是 fill 0；s.cast 与 vec.convert 两套换类型语义 |
| P6 | 死定义 | MaskMode、DataTypeEnum、resource_* 属性没有指令用 |
| P7 | 编码不安全 | 指纹只盖助记符：改了槽位（convert 加 saturate、reduce 的 init）旧文件被**读错**而不是拒收 |
| P8 | 源头不清 | td 号称「改 caltc」，实际已分叉（bitcast、任意类型、新指令都只在本仓） |

## 2. 分层

```text
  高层（与硬件无关，描述「算什么」）
    core   module func call return for if br cond_br yield                结构与控制流
    s      标量运算（任何元素类型）
    vec    张量运算：逐元素、换类型、归约、扫描、排序、形状、下标          ← 纯值，无副作用
    view / segment / mem   存储：段、视图、读写（同步）、拷贝 / 按下标搬（异步，回 event）
  底层（细粒度，描述「怎么摆、怎么并行」：位排布、组、芯粒）
    m      矩阵乘加（只有 mma；累加次序 / 对齐由 numeric_env 定）
    quant  量化：分组、scale 编码、打包位序
    coll   跨芯粒：集合通信、点对点（逻辑芯粒、子组）
    event / barrier / mem.fence   同步
    sys / debug                    运行时查询、断言与打点
```

原则：**高层指令只说值的关系，不说放在哪**；底层指令才说位排布、分组、芯粒。后端可以把高层组合识别成底层快路径，但结果必须等于高层定义。

## 3. 类型

| 类型 | 写法 | 说明 |
|---|---|---|
| 元素 | 任意浮点（f32 bf16 f16 tf32 f64，f8E4M3FN / E5M2 / E8M0FNU …，f6、f4E2M1FN）、任意宽整数（signless / signed / unsigned，i1 … i64、i4 / ui4）、index | 所有指令收全部元素类型，除非该指令写明只收某一类（如超越函数只收浮点、位运算只收整数）——限制写在指令里，不写在类型系统里 |
| 标量 | 元素类型本身 | |
| 张量 | `tensor<…×E>`，静态形状（动态维只经 view.bind_dyn） | 纯值 |
| 掩码 | `tensor<…×i1>` | cmp 的结果、select / compact 的条件 |
| 段 | `!calvx.segment<N>` / `<?>` | 一块字节存储（参数、工作区、alloc_dyn） |
| 视图 | `!calvx.view<shape, E, strides, offset>` | 段上的类型化窗口；行距 0 = 广播读 |
| 事件 | `!calvx.event` | 异步操作的完成 |

整数语义统一：按位宽回绕；signless 与 signed 按有符号、unsigned 按无符号解释（只影响除、比较、max/min、右移、换类型）。
⛔ memref（P2）：删 `mem.alloc / mem.dealloc`，静态工作区就是 `calvx.segment`。

## 4. 值模型与内存模型

- **张量是值**（SSA，不可变），vec / s / m / quant 的结果都是新值；存储只经 view。
- **同步读写**：`mem.load`（整视图 ⇒ 张量，或带下标 ⇒ 标量）、`mem.store`（反过来）在程序次序上立即生效。
- **异步搬运**：`mem.copy / mem.gather / mem.scatter`、`coll.send.to` 回 event；目的的内容在 `event.await` 之后才可读，源与目的在完成前不得被别的写碰。
- **完成级别**：只留一个——event 完成 = 所有读写都已生效（删 completion_level 的其余三级与 `level` 参数，P1）。
- **可见性**：同一芯粒内，同步读写按程序次序；异步搬运按 event；标量核与引擎之间由 `mem.fence` 定（枚举 to_scalar / to_engines / all）。
- **视图别名**：同一段上的两个视图交叠时，写后读按上面的次序规则；交叠的异步源 / 目的是无效程序。

## 5. 统一的指令约定

1. **逐元素二元**（add sub mul div rem mod min max and or xor shl shr sra copysign ldexp）一个 class：`lhs` 张量；`rhs` 是同形张量、按 `broadcast_dims` 映射的低秩张量、或元素类型的标量；可选 `numeric_env`。
2. **逐元素一元**（neg abs sign recip sqrt rsqrt exp exp2 log log2 log1p sin cos tanh round floor ceil trunc）一个 class；收的元素类别写在每条里。
3. **属性全是类型化的**：枚举一律 EnumAttr（P4），数组一律 DenseI64ArrayAttr，常量带类型（`0.0 : f32`）。
4. **结果类型规则**写在每条指令里（形状怎么来、元素类型是否跟随），verifier 照它查。
5. **无效执行输入**（越界下标、整数除 0 …）：程序的行为未定义，参照执行器报错；后端不必检查。与「结果未规定」（finite_only 下的 NaN）区分。
6. **numeric_env 继承**：缺省取 `calvx.program` 的 numeric；指令上的覆盖它。

## 6. 数值合同

`numeric_env = <rounding_mode, accumulation, finite_only>`（td/Attrs.td 的 NumericEnv 只有这三个字段），按指令类作用：

| 指令类 | rounding_mode | finite_only | 其他 |
|---|---|---|---|
| add sub mul div fma recip、整数 ⇒ 浮点 convert、dequantize | 每个结果舍一次 | 有 NaN 时结果未规定 | — |
| sqrt（q.sqrt） | 正确舍入，按指令的 `rounding` 舍一次（缺省 rne），不读 numeric_env | — | — |
| 超越函数（q.exp q.log q.sin …） | 同 sqrt（`.approx` 见 SPEC §9） | — | — |
| reduce / scan / all_reduce | 每步舍一次 | 有 NaN 时结果未规定 | 次序固定，reduce / scan 按下标升序，all_reduce 按它的 order（缺省组内 rank 升序） |
| m.mma | 见 accumulation | — | sequential（升序 K、逐积逐和舍入）/ aligned16（KS1 TU） |
| max min neg abs copysign、搬运、round/floor/… | 不舍入（精确） | — | — |
| 整数 | 不适用（回绕） | — | — |

`finite_only` 的定义进文档（现在只在 td 注释里）。

## 7. 并行模型

- **逻辑芯粒**：`calvx.program` 的 `chiplets` = 要几颗；所有 rank 都是逻辑的 0 … chiplets − 1，运行时任挑 chiplets 颗物理芯片映射（16 片机器上的 1、2、6、7 可以组成一个 4 芯粒程序）。⛔ 程序看到物理编号（sys.query chip_id = chip_rank）。
- **组**：集合通信与 barrier 收 `ranks`（逻辑 rank 列表，缺省全体）；组内 rank = 列表位置；同一组的集合通信在各成员上按同一次序执行；不交的组互不影响。
- **原语**：all_gather、all_reduce、reduce_scatter、all_to_all、broadcast（集合）；send / recv（点对点，第 k 次 send 配第 k 次 recv）；send.to（视图形式，单边写远端）；barrier.chiplet_group。
- **可拼的切法**（4 芯粒 matmul 为例）：
  - TP 切 N：各算一段列 ⇒ all_gather(axis = N)
  - TP 切 K：各算部分和 ⇒ all_reduce(sum)，或 reduce_scatter + all_gather
  - EP：all_to_all(dispatch) ⇒ 本地专家 ⇒ all_to_all(combine)
  - PP：stage i 算完 send(i + 1)，stage i + 1 recv(i)
  - 2 × 2 混合：ranks = [0, 1] / [2, 3] 两组 TP，组间 PP
- **核内多核**（groups / invocations 的 ccu / cpu workers）：保留现有合同，补定义（同一芯粒内的 core 分工与 barrier.core_group）。

## 8. 程序合同

`calvx.program`：profile（只留 `static_std_v1`，删 `static_resource_v2`）、三个版本号、entry、numeric、accumulator_type、groups、invocations、**chiplets**。
入口 ABI（`calvx.abi` 的 `calvx.arg`）不变。⛔ resource_worker / domain / task / object / program / backing（P1、P6）。

## 9. 指令总目录（1.0）

### 保留（语义已定，见 calvx-definition）

core 11 条；s.* 17 条（s.cast 见下）；vec 的逐元素 / 换类型 / 归约 / 扫描 / 排序 / 形状 / 下标；view 4 条；segment；mem.load / store / fence / alloc_dyn / dealloc_dyn / copy / gather / scatter；m.mma；quant 2 条；coll 8 条；event 3 条；barrier 3 条；sys.query；debug 3 条。

### 改

| 现在 | 1.0 | 原因 |
|---|---|---|
| m.transpose | vec.transpose（追加），m.transpose 保留号 | 纯搬运，不属矩阵（P5） |
| m.acc.init | 删，用 vec.fill 0 | 同上 |
| s.cast（枚举 bf16_to_f32 …） | s.convert（追加，语义同 vec.convert：rounding、saturate），s.cast 保留号 | 两套换类型语义（P5） |
| vec.scan 的 kind（字符串） | reduction_kind 枚举 | P4 |
| vec.permute 的 kind、sys.query、mem.fence、barrier 的 phase | 各自的枚举 | P4 |
| mem.alloc / mem.dealloc（memref） | 删，用 calvx.segment | P2 |
| dma.copy / dma.layout / mem.copy 的 level | 只一级完成 | P1 |
| vec.exp（Core class） | 并进统一一元 class | P3 |

属性换形（字符串 ⇒ 枚举、删参数）都改变槽位 ⇒ 按 §10 走：要么追加新 op、旧号保留，要么在 1.0 一次性清表（D3）。

## 10. 编码与版本

- **规范源头 = 本仓 td**（P8）；CalTC 是下游消费者，跟不跟由它。README / 生成文件头的「改 caltc」改掉。
- **opcode 只追加**（opcodes.txt）；删掉的保留号。
- **指纹盖到槽位形状**（P7）：每条指令 = 助记符 + 各槽的元数与参数种类；`.cvxo` 只在文件指纹是当前表某个前缀时收 ⇒ 只追加时旧文件照收，槽位一改旧文件明确拒收。
- **槽位不改**：已发布指令的槽要改 ⇒ 追加新指令、旧的保留号；在 1.0 定版前可以一次性清表（D3）。
- 版本：calvxus 的版本 = 规范版本；calvx.program 的 dialect_version 对应它。

## 11. 待拍板

| # | 问题 | 选项（★ 推荐） |
|---|---|---|
| D1 | 超越函数的精度合同 | ★ 「确定性近似」：参照 = 正确舍入；目标可偏，但须给出每种元素类型的 ulp 上界并逐位确定（同输入同输出），写在目标描述里 / 只收正确舍入（KS1 做不到）/ 不规定 |
| D2 | rnu 下 sqrt / 超越函数 | ★ 只对「每结果舍一次」的指令有意义；超越函数跟 D1 / 拒收 rnu |
| D3 | 1.0 是否一次性清表（重新编号、去掉保留号与旧形） | ★ 清：0.x 没有对外发布过的 .cvxo 需要兼容，1.0 起再执行只追加 / 不清：全部按追加 + 保留号 |
| D4 | 删资源模型（§8）后 CalTC 怎么办 | ★ 不管，CalTC 自己跟 / 保留一个 resource profile 兼容 |
| D5 | vec 前缀是否改名（张量运算叫 vec 名不副实） | ★ 不改（改名成本大、语义已清楚）/ 改 t.* |
