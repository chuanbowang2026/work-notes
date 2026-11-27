# torch-dope

PyTorch 的 KS1 设备后端：注册之后可以用 `torch.device("dope")`、`Tensor.dope()` 与 `torch.dope.*`。走 PrivateUse1，
逐算子（eager）执行，未接管的算子回退到 CPU 计算；设备内存与设备层在核心仓 `dopeadapter`，本仓没有 Rust。
C++20 扩展 `torch_dope._C`（`csrc/`）是运行时层（Hooks、Guard、设备内存与锁页内存分配器、随机数生成器），
设备模块 `torch.dope`（`python/torch_dope/`）建在它上面。给要在 PyTorch 里直接使用 KS1 设备的使用者。

## 安装与依赖

Python 3.11 及以上；`torch==2.13.0`（`pyproject.toml` 精确钉）；核心的设备层 `dopeadapter`（尚未发包，按提交装，
要 Rust 工具链，见该仓 CONTRIBUTING 的「开发环境」一节）。构建 C++ 扩展还要 CMake 3.27 以上、C++20 编译器
（GCC 11.3、Clang 16、AppleClang 15 以上）与 `Python.h`；下限、精确钉与构建矩阵（torch 2.13 × Python 3.11 与 3.12 ×
macOS arm64 与 Linux x86_64，扩展不用 abi3、每个 Python 小版本一份）都在 `cmake/pins.cmake`。

```bash
uv venv --python 3.12 .venv
# Linux：CPU 轮子（不指定 +cpu 时 PyPI 给的是带 CUDA 的 torch，多几 GB）；macOS 没有 +cpu 版本，装 "torch==2.13.0"
uv pip install --python .venv/bin/python "torch==2.13.0+cpu" "pytest>=8.2" ruff \
    --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python <dopeadapter 的检出目录>    # 核心的设备层，按提交装
# 编扩展并以 editable 装本仓，顺带装 dev 依赖（cmake、ninja、clang-format、pytest、ruff、numpy、expecttest；numpy 与 expecttest 只是
# 测试依赖，运行时不要，官方设备通用测试与 OpInfo 要它们）。
# --no-build-isolation：构建要用上面装好的 torch（隔离构建在 Linux 上会去拉带 CUDA 的 torch）。
uv pip install --python .venv/bin/python -e ".[dev]" --no-build-isolation
```

装好之后 `torch.backends` 的入口就在环境里：`import torch` 会自动注册 dope 设备（`DOPE_AUTOLOAD=0` 只关本后端，
`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 关 torch 的全部设备后端自动加载）。测试的子进程缺省关掉自动加载
（`tests/pyrun.py`），所以全套测试在装过与没装过的环境里结果一样；测自动加载的用例自己用假的 dist-info。

构建还要核心的 C 头文件，取已装的核心包里的：核心的轮子把它放在包里，`dopeadapter.get_include()` 给出目录，头文件不入本仓，
也不用另外指。要用别处的头文件才设 `DOPE_CORE_INCLUDE`（给了就只信它、只核它）。C++ 测试另要核心的 C 接口静态库，由核心仓
构建出来、经环境变量指过去，没给就报错点名变量：

```bash
export DOPE_CORE_INCLUDE=<含 dopeadapter/eager_capi.h 的目录>   # 可省：缺省取已装的核心包里的；编扩展与 C++ 测试都要它
export DOPE_CORE_CAPI_LIB=<核心的 libdopeadapter_eager_capi.a>   # 只有 C++ 测试要：核心在测试进程里的另一份副本
```

静态库只给无 Python 的 C++ 测试链（经它的 `dope_get_api()` 取函数表，表里比 PyCapsule 版多 `open`、`close`）；扩展
`torch_dope._C` 绝不链它：全进程只有一个设备层，扩展只经 PyCapsule `dopeadapter._rt._C_API` 取核心门面手上的那一份
函数表（有源码扫描与二进制检查守着）。

没装 python3-dev 又不能 sudo 的 Linux 机器：把开发头解在家目录下（`apt-get download libpython3.12-dev`，再 `dpkg -x`），
构建前 `export DOPE_PYTHON_INCLUDE=<含 Python.h 的目录>:<含 pyconfig.h 的目录>`（构建驱动 `tools/cmake_build.py`
读它）。构建的版本断言有三层：驱动（装着的 torch 必须精确等于钉的版本）、CMake（`find_package(Torch … EXACT)`）、
头文件（`static_assert`）；运行时 `import torch_dope._C` 遇到别的 torch 版本抛 `ImportError`，点名钉的与实际的版本。
配置时 CMake 打印的 `library kineto not found` 是 torch 轮子自己的配置文件发的（轮子不带 kineto），无害。

## 最小用法

```python
import torch, torch_dope

torch_dope.register()  # 显式注册：import torch_dope 本身不注册
torch_dope.open_device()  # 打开设备层：由打开者做，用到设备时只附着，不替人开
torch_dope.fallback.set_mode(
    "allow"
)  # 仅为跑通这个示例（全放，只给调试）；缺省是严格，日常按算子放行，见下一节
x = torch.randn(4, 5).to("dope")  # 或 x.dope()
net = torch.nn.Linear(5, 3).to("dope")
y = net(x).relu().sum()
y.backward()  # autograd 照常
print(net.weight.grad.device, y.item())
```

**注册、打开、附着是三步，各有各的打开者：**

- 注册：`torch_dope.register()`。装了本包之后 `import torch` 也会经 `torch.backends` 入口自动注册；`DOPE_AUTOLOAD=0`
  只关本后端的自动加载（torch 自己的总开关是 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`）；自动加载失败只给 `RuntimeWarning`，
  不抛。一个进程只有一个 PrivateUse1 槽，被别的设备后端占了，`register()` 抛 `RuntimeError`。
- 打开：设备层由打开者开。脚本与测试夹具调 `torch_dope.open_device(**覆盖项)`，vLLM 的 Worker 直接用核心的门面
  `eager.open`。设备层没开就用设备，得到 `[dope:device_not_open]`，消息里说清由谁打开；`torch_dope.close_device()`
  关进程当前的设备层，关了可以再开。
- 附着：第一次用到 `dope` 设备（或调 `torch.dope.init()`）时，扩展经核心的 PyCapsule 取同一个设备层的函数表；
  全进程只有一个设备层。fork 出的子进程不能用设备，请用 spawn、在子进程里自己打开设备层。

打开设备层时读的环境变量（`open_device` 的覆盖项优先于它们）：`TORCH_DOPE_BACKEND` 缺省是 `fake`（核心的假后端，
在内存里仿真、不碰板子），`dort` 是真板（取值与核心门面 `eager.open` 的后端名一致）；`dort` 还必须给
`TORCH_DOPE_BOARD`（板号）与 `TORCH_DOPE_BOARD_LOCK`（板锁的写法），不替人默认；可省的有 `TORCH_DOPE_JOURNAL`
（发射日志目录）、`TORCH_DOPE_POOL_BYTES`（池区大小）与 `TORCH_DOPE_WAIT_S`（一次发射最多等多久，缺省 30 秒）。
名字、取值与校验见 `python/torch_dope/_options.py`。

设备内存经 torch 的设备分配器申请，池区在核心里：`torch.dope.mem_get_info()` 与 `torch.accelerator` 的内存统计
看到的是同一个池，已保留等于已分配，`total` 是池区大小。`torch.dope.max_free_block()` 报这个设备（一个芯粒一个设备）的池区
此刻最大的一块空闲：比空闲总量少的部分是夹在活着的块之间的洞，一次分得下多大的块要看它。

图录放（`torch.dope.DopeGraph`）录制里分配又放手的中间张量，缺省每张图各自钉住一份（实例化之后由核心挡着，图 reset 才还池）。
环境变量 `TORCH_DOPE_GRAPH_POOL_SHARE=1` 时，给了同一个非默认池标识（`graph_pool_handle()`，vLLM 给所有档位同一个）的几张图
共用这些中间量（同 CUDA 共用一个图内存池的语义：这些图一次只放一张）：钉住的是几张图里最大的那一份，不是每张一份；
共用这个池的图全 reset 之后才还池。账见 `torch_dope._C._graph_pool_stats()`，做法见 `csrc/runtime/graph.h` 的「共用池」。

板内张量并行（打开者给核心门面 `eager.open(…, tp=N)`，N 从 2 到核心允许的上限，用板上前 N 颗芯粒）时，N 颗芯粒合成一个逻辑设备
`dope:0`：`device_count()` 是 1，张量在 N 颗芯粒上同址各一份，容量是一颗芯粒的池区。主机写（`copy_`、`to("dope")`、`fill_`）只进
chip0，主机读读 chip0；设备上的算子缺省 N 颗芯粒同实参发（复制），读到主机刚写的输入由这个作业捎到其余各颗。要各颗芯粒各放各的
（权重的 1/N）用 `torch.dope.tp.scatter_(张量, [chip0 的那份, …, chip N−1 的那份])`，恰好 N 份；`torch.dope.tp.size()` 报 N。
按芯粒切的成组发射、芯粒之间的交换与广播、查每段内容的状态都在核心门面（`split`、`exchange`、`broadcast`、`tp_state`，按 `data_ptr()`
给地址）。

**异步重放**：核心开着异步提交（真板读环境变量 `DOPE_ASYNC_SUBMIT`，假后端由打开者给 `eager.open(…, async_submit=True)`；本包不另设开关）
时，图重放、逐次发射、主机写与推迟的读进核心设备层自己的队列、立刻返回，由它的工作线程按进队次序做。本包照 CUDA 的约定接上：
事件 `record` 记核心的号，`Event.query()` 问「号不大于它的各项做完没有」，`Event.synchronize()` 只等到这个号；
`Stream.query()` 问队列空没有，`Stream.synchronize()` 与 `torch.dope.synchronize()` 等队列空。设备到主机的 `non_blocking` 拷贝
（目标是锁页的 CPU 张量、两边同 dtype 同形状都连续）走核心的推迟读：返回时目标的内容还没定，要等一个同步点（事件
`synchronize` 或 `query` 见做完、流与设备的 `synchronize`、阻塞地读设备上的张量）之后才对，目标的存储在那之前由本包攥着；
别的拷贝照旧阻塞地做。开关关着（缺省）或核心没有异步提交时，事件恒为已完成、`non_blocking` 拷贝当场做完，与以前一样。

## 原生算子库（dopekern）

热路径 kernel 的主来源是 NPU 原生算子库 dopekern（运行时依赖、精确钉）：`libdopekern` 只出计划（两核 ELF、核心 ABI 记录 v2、实参），
`torch_dope/dopekern.py` 按 kernel 建一份内核镜像（形状是运行期实参，换形状不重建）、经设备层发射；核心的假后端上每个镜像登记
dopekern 自带的参照闭包。哪个算子、哪个形状走原生，查提供者表 `torch_dope/providers.py`：每族一个
`torch_dope/data/providers-<族>.json`，由 `tools/gen_providers.py` 从板上 A / B 的结果生成（带证据目录、dopekern 提交等出处），
不手写；表里没有的照旧走 Triton / FlagGems。表键里的形状档（tier）只有一份写法规则 `providers.TIERS`：`tier_for(族, 写法, 形状)`
按形状算档名（线性 `k{K}_n{N}`；注意力 `decode_q{qpkv}`、`prefill_q{qpkv}_bq{BQ}`、`kvwrite_c{C}`，qpkv 由切分后的 q 头数与 KV 头数算），
规划器起服务前按它预检原生库有没有这一档；查表可以直接给形状，读表与生成表时认不得的档名一律拒。

MoE 两处（`torch_dope/native_moe.py`）：vLLM 的 `topk_softmax` 由 vllm-dope 先问 `native_moe.route`（表键 `route_softmax_e{E}_k{k}`），
`dope::packed_moe` 的设备实现先问 `native_moe.experts`（表键 `experts_h{H}_i{I}_e{E}_k{k}`，解码按 token 数 1、2、4、8、16 分档，
值是配方名 `moe_dec_k{H}_i{I}`，换成 gate_up、down 两件）；两处的原生件与现行的 Triton 件逐字节相同，不走就照旧。

开关 `TORCH_DOPE_NATIVE`：`auto`（缺省，只在表里登记了的地方用原生）、`off`（一律不用，A / B 与二分排查）、`only`（表里登记了的
必须走原生，拿不到就报错，测覆盖）；别的取值报错。库认识却没出件、实参不对等错一律抛，不静默回退。

kernel 不收的形态（如采样时词表不到一块）由发射方落回主机算，落回要与设备上逐位相同，所以用 dopekern 里与 kernel 同一个参照：
上层（vLLM 插件）不直接 import dopekern（dopekern 的钉只在本包一处），经 `torch_dope.dopekern.host_entry(族, 名字)` 取，
只放行 `HOST_ENTRIES` 登记过的入口（现在是采样族的 `lane_table`、`threshold_host`、`bitmask_host`，与惩罚、偏置与停止词、坏词
三个处理器的 `penalty_lane_table`、`bias_ctrl`、`badwords_ctrl`）；dopekern 没装或版本里
没有这个入口就抛 `NativeUnavailable`。

## 严格回退与放行名单

设备上没有内核的算子，缺省**不**悄悄落到 CPU 上算：抛 `NotImplementedError`，第一行是
`[dope:fallback_refused] <算子>：…`，后面写原因与放行办法。要放行有这些办法（都可以叠加）：

- 环境变量：`TORCH_DOPE_FALLBACK=allow` 全放（只给调试用）；`TORCH_DOPE_FALLBACK_ALLOW=aten::sort.stable,@per_op_v0`
  放行指定算子，`@组名` 启用一个放行组；
- Python：`torch_dope.fallback.allowed("aten::sort.stable")`（块内放行）、`allow_group("per_op_v0")`、
  `set_mode("allow")`、`allowing_everything()`；`exclusive()` 块内放行名单置空并强制严格。

随包的放行名单在 `python/torch_dope/data/fallback_allowlist.toml`：`base` 组缺省启用（设备内拷贝经主机中转
`dope::d2d_host_bounce`，输出形状取决于数据的 `nonzero`、`masked_select`、`_unique2`、`bincount`，以及 f32 的
`sin`、`cos` 与它们的 `.out`：门卫只收 bf16，设备上 f32 的 sin/cos 先把角舍成 bf16、大角度错，交回退在主机上算），`per_op_v0`
组是限期的临时放行；`pending_device_v0` 组是设备内核还没到位的计算类算子，每项另写撤出方（`removed_by`），
设备内核一个个到位就一项项撤出。每一项写明类别、期限（`period1`…`period4`，空串表示不限期）与理由。
名单项对应的 FlagGems 入口、kernel、编译矩阵里是否出 ELF、板上是否已过，有一张脚本生成的对照表
`tools/data/pending_device_v0_table.md`（`tools/ops_evidence.py` 生成，名单变了测试会提醒重新生成）。
一步 decode 里每个算子调用几次、在设备还是回退，有 `tools/decode_census.py` 按整模型验收的覆盖账推出的统计
（`tools/data/decode_census.md`；算子搬上设备后要按新的覆盖账重新抽取）。

放行的算子在 CPU 上算、结果搬回 dope，并记账：首次放行发一条警告，次数、上下行字节与耗时在
`torch.dope.fallback_stats()`，进程退出时向 stderr 打一张按算子的汇总表。视图类（结果与输入共享内存）与通信类
（`c10d`、`_c10d_functional`）的算子任何模式都不回退。机制类算子（创建、视图、`resize_`、`_copy_from` 的四向拷贝、
取标量）在 C++ 里直接做，不经回退。

**线性层的两个不透明算子**：`dope::packed_linear`（`torch_dope/packed.py`：bf16 权重装载时按块面板预打包）与
`dope::fp8_linear`（`torch_dope/quantized.py`：FP8 检查点按 W8A16 算，码原样用、与 bf16 同一个块面板版式，每
128 × 128 一块的 scale 乘在每个 K 块的 f32 部分和上）。设备上只调 FlagGems 的厂商入口，缺了点名抛
（`PackedKernelMissing`、`QuantKernelMissing`），不退回主机；CPU 上是参照桩。fp8 张量在设备上只作存储与拷贝
（同 uint8、uint64）：能分配、能拷，不进任何计算的 kernel，计算类算子碰到它在严格模式下点名报错。

`dope::w4_linear`（`torch_dope/quantized_w4.py`）是 W4 权重（4 位码、每组一个 bf16 的 scale 与零点，MLX 的仿射格式）的线性层：矩阵单元看到的权重是 `bf16(q · s + z)` 舍一次，之后同 bf16 的合同；装载时原地转换、打包，设备上缺 FlagGems 的入口同样点名抛 `QuantKernelMissing`。

## 登记门卫与准入审计

计算类算子（FlagGems 与我方 kernel）不经 `flag_gems.enable()` 一把登记，而是经 `torch_dope.gate.install()`：
先审、再登记、核数、包壳、计数。数据文件在 `python/torch_dope/data/`：`registry.toml` 是人写的候选项，
`registry.lock.json` 是准入审计的结论（只由审计工具生成）。没有 lock 或没装 Triton（macOS）时登记表为空，
那些算子走严格回退。Python 一侧全仓只经 `torch_dope.registry.register_kernel` 登记 aten 内核，C++ 一侧只经
`csrc/runtime/register.h` 的 `register_kernel`（机制类），两处都明说不许覆盖。

入库的 lock 一批一批长：搬一批算子上设备，就审一批、把它们的行并进 lock（`--ops` 写全入库已有的加新增的）；
候选表里还没轮到的重载在 lock 里没有行，门卫不登记，调用走严格回退。已经登记的算子（现在有 `add`、`mul`、`sub`、`pow.Tensor_Scalar`、`silu`、`reciprocal`、`div`、`rsqrt`、
`cat`、`index_select`、`index.Tensor`、`gather`、`arange.start_out`、`argmax`）在放行名单里只留
门卫接不下的情形（任意步长、整型、编译链拒收的形态）一项，`out=` 形式没有设备内核、不再被放行。没装 Triton 的环境门卫什么也不登记，这些算子就是严格回退。
`x[下标]` 与 `arange` 另有组合算子（`torch_dope/composite.py`）管着：门卫接不下的先交给组合的那一份
（`composite.BEHIND_THE_GATE`：`x[下标]` 走回 `index.Tensor_out` 的组合取行，浮点序号走 calBLAS 的 iota），
它也接不下的才到回退入口，所以这两个在名单里的键仍是 `aten::index.Tensor_out`、`aten::arange.start_out`。

**已知差异**（设备上与 torch 不一致或没测过的地方）：`torch.rsqrt` 在非法输入（负数、NaN）上：KS1 硬件的 bf16 rsqrt 走种子表，对这两种输入给 +0、不给 NaN，所以与 torch 的 NaN 不保证一致，具体的值没测过；RMSNorm 这类 eps > 0 的正常用法碰不到。bf16 的 `torch.rsqrt` 还有一处舍入差，差 1 个 bf16 ulp：torch 的 CPU 实现按平台与内存版式在两种舍法之间摇摆——在 f32 里算完 1/sqrt 只舍一次，或者先把 sqrt 舍成 bf16 再取倒数（舍两次），所以 CPU 的结果不能当 bf16 `rsqrt` 的逐位参照，要么对着「精确值舍一次」，要么与设备拿到的同一种版式比。按下标取（`index_select`、`x[下标]`、`gather`）的设备 kernel 不能抛错、也不许读表外，越界的下标夹到首行（首个）或末行（末个），torch 是报 `IndexError`；合法的下标与 torch 逐位相同。

`aten::copy_` 是钩子类（`catalog.HOOK_OWNED`）：审计与 lock 照常，但门卫不把它登记成 aten 内核（那会顶掉 dope 上现成的
复合内核），而是装成 `_copy_from` 的设备到设备分支问的钩子（`torch_dope/_d2d.py`）：核心没有设备内拷贝的后端接口，
转 dtype 与带步长的拷贝原先下载到主机、在 CPU 上整理、再上传，现在两边都在 dope 上、版式在审计收下的范围里就发射
FlagGems 的拷贝 kernel（bf16、f32 互转，int32 同 dtype；连续、带行距、任意步长，其中预填充写 KV 的置换视图先按目标
的内存次序换维）；不收的（广播、带零行距的源、目标有重叠、转置这类 docc 不收的、未对齐、int64）仍走主机路径。
计数 `torch.d2d.plain`、`convert`、`strided`（按形态）、`kernel`（设备上做的）、`refused`（钩子不收）。

审计要 Linux x86 与 Triton：`python -m torch_dope.audit --out DIR`（`--check` 重跑入库 lock 里有的重载并整份比对，
`--check-entries` 只比条目：lock 守的合同是「条目（收或拒、原因）对现装的前端成立」，toolchain 的章只记「上次是哪一版审的」，
章与现装不同只提示一句、不算不一致，环境里认不出章也不报错）。
环境里要有带审计入口 `triton_dope.audit` 的 triton-dope、FlagGems 本地分支、核心的设备层，和锁钉的 TTIR 前端
（`DOPE_TOOLCHAIN_LOCK` 指的锁，见 triton-dope 的工具链锁：新锁钉 `calcc-triton`，是 complier/calcc 的 Python 轮子，
模块 `calcc_triton`，不需要 `DOPE_OPT`；老锁钉 `dope-opt`，要 `DOPE_OPT`）。lock 里工具链四项（triton、triton-dope 与
FlagGems 的提交、前端的来源提交，键叫 `calcc_triton`，新旧两种前端都记在这一项；旧 lock 里的 `captable`、
`dope_opt` 读到照收、忽略）取自环境，取不到就报错点名
（`--toolchain 键=值` 可以给），不编数据。退出码：0 成功，1 `--check` 不一致，2 整条跳过（没装 Triton 等，不生成任何文件），
3 做完但有工具链没能判的行（记成拒，lock 里 stage 是 `toolchain_fault`）。

## 测试

```bash
make check   # ruff 与 clang-format 的检查，编扩展与 C++ 测试，再跑 pytest
make ext     # 只编扩展 torch_dope._C（增量，原地放进 python/torch_dope/）
make cpp     # 编 C++ 测试并跑 ctest；make cpp-asan、make cpp-tsan 是插桩（ASan、TSan）后再跑一遍
make fmt     # 改完格式化（ruff format 与 clang-format）
```

测试用 `fake` 后端，不碰板子；对着源码树里编好的扩展跑，扩展没编或比源码旧时红（先 `make ext`），不是 skip。
没装 torch 或核心设备层的环境里，要它们的测试会 skip；每次运行都打印 skip 数与原因，skip 不是绿。
并行度取环境变量 `CMAKE_BUILD_PARALLEL_LEVEL`（缺省 4）。

## 目录

| 路径 | 内容 |
|---|---|
| `python/torch_dope/` | 包：`register()`、`open_device()`、设备模块 `torch.dope`、回退的放行名单与策略 `fallback`、登记门卫（`gate`、`registry`、`catalog`）与准入审计（`audit`）、原生算子库的接入 `dopekern` 与提供者表 `providers`（数据在 `data/providers-<族>.json`） |
| `csrc/runtime/` | C++20 运行时层（不含 `Python.h`，C++ 测试直接链它）：内核登记、机制类算子、拷贝与搬运、严格回退、设备内存 |
| `csrc/python/` | 扩展 `torch_dope._C` 的模块入口与绑定 |
| `CMakeLists.txt`、`cmake/` | 构建；钉（torch、C++20、CMake 与编译器的下限、构建矩阵）在 `cmake/pins.cmake` |
| `tests/` | Python 测试；`tests/cpp/` 是 C++ 测试（自带最小测试头，不引第三方框架） |
| `tools/` | 板上验收的驱动脚本；构建驱动 `cmake_build.py`；放行名单对照表的生成器 `ops_evidence.py`；一步 decode 的算子调用统计 `decode_census.py`（数据在 `tools/data/`）；提供者表的生成器 `gen_providers.py` |
| `Makefile` | `make fmt`、`lint`、`ext`、`cpp`、`test`、`check` |

## 许可

内部专有软件，见 `LICENSE`。
