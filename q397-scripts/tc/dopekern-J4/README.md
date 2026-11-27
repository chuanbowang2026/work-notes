# dopekern

dope 原生算子库：按 NPU 特性写的热路径 kernel，逐算子路线的主 kernel 来源。

- 写法：Rust 经 CalVX 后端出 CalVX，由 docc 编成每核 ELF，并给出核心发射用的 ABI 记录 v2 与假后端用的参照闭包。
- 契约：形状是运行期实参；随步变的元数据放设备缓冲；KV 用 vLLM 的分页布局；支持多序列；数值以与现行 Triton 版逐字节相同为先。全文见 [docs/CONTRACT.md](docs/CONTRACT.md)。
- 门禁：每个 kernel 上板前过参考执行器、ELF 层执行器、访存审计与变异核对。
- 分支：开发在 `jamesg_mm10` 与 `jamesg_<主题>` 上。

## 目录

| 路径 | 内容 |
| --- | --- |
| `crates/core` | `dopekern-core`：kernel 体内的片段宏（`rd!` / `wr!` / `stage!` / `meta!` / `lt01!` …）、编译期的拆法，主机侧的 kernel 声明 `KernelSpec` 与访问范围表达式 |
| `crates/kernels-<族>` | 一族一个 crate：`kernels-smoke`（烟测，走通流水与门禁用）、`kernels-linear`（线性层）、`kernels-attn`（注意力）、`kernels-sampling`（采样：语法 bitmask、min-p / top-k / top-p 合成的每行阈值）、`kernels-fused`（小算子：RMSNorm、q/k norm、RoPE、SiLU 乘门、取行）、`kernels-lfuse`（线性层融合：小算子并进相邻线性层，现有 qkv 带 q/k norm、旋转与 KV 写的尾段）、`kernels-moe`（MoE：路由 softmax 取前 k；专家部分解码的 gate_up 带 SiLU 乘门与 down 带加权求和、按专家去重，预填的设备排序、按位置收行的 gate_up、down、加权求和）、`kernels-mla`（MLA：DeepSeek-V2/V3、Kimi K2 的压缩 KV 上的吸收式解码注意力，与它前后两次每头小矩阵乘 W_UK、W_UV） |
| `crates/capi` | C 接口 `libdopekern`（`include/dopekern.h`）：只出计划（两核 ELF、ABI 记录 v2、实参与读写字节数），不碰设备；`dopekern-catalog` 打印全部声明 |
| `python/dopekern` | 库的绑定、kernel 目录、ABI 记录 v2、访问范围表达式、工具链锁、参照闭包框架（`refs/<族>.py` 按 kernel 名登记）、KS1 数值规则 |
| `tools/env` | 核本机工具链与 `toolchain.lock`；出 dopamine 工具链并记下来源（`dist.py`） |
| `tools/build` | 构建流水：各族 ⇒ CalVX ⇒ 两版 docc 出每核 ELF、kabi.json 与 ABI 记录 v2，三上限当场核，出件目录带 index.tsv 与 sha256 清单 |
| `tools/gates` | 五道门禁：参考执行器、ELF 层执行器（`elfexec/`）、访存审计、变异、核心守卫（`guard.py`，在装了核心的解释器里跑）；`run.py` 一键跑 |
| `tools/wheel` | 打轮子：Python 包加随带的 libdopekern，版本带提交，装上自检；别的平台用的源码包 |
| `tools/layerprog` | 层程序生成器：录下的一串发射（Triton 缓存与本仓出件两种 CalVX 来源）按段合成层程序（`lp/` 是 Python、`rs/` 是 lptool），出件、绑定表、A / B 包；`golden.py` 是回归金标准；录下的发射来自 `capture/capture_layer.py`（假后端上起引擎）或 vllm-dope 的导出（`python -m lp.steps` 转成同样的录图目录）；过了门禁的层程序由 `python -m lp.setdir` 写成 vllm-dope 选项 `layer_programs` 认的层程序目录（随发行件出） |
| `docs/CONTRACT.md` | kernel 契约 |
| `PROVENANCE.md` | 从别的仓复制进来的文件的来源 |

### 一个族怎么加 kernel

1. `crates/kernels-<族>/src/templates.rs` 写模板（`#[macro_export] macro_rules!`）：出一个 `#[npu::kernel]`，同时在主机侧出与 kernel 同名的模块，
   里面是 `pub const SPEC: dopekern_core::KernelSpec`（实参表与 kernel 入口一一对应；指针写访问方式与访问范围表达式，`family` 写 `$crate::FAMILY`）。
   写法照 `kernels-smoke` 的 `binary!`。从 calBLAS 迁来的文件在 `PROVENANCE.md` 记一行。
2. `src/tiers.rs` 一行一个特化（按档，不按模型形状），同时列进 `src/lib.rs` 的 `KERNELS`。
3. 参照、门禁用例与变异表写进 `python/dopekern/refs/<族>.py`：`@reference("kernel 名")` 登记参照，`@cases("kernel 名")` 登记门禁用例
   （每个指针给访问范围那么长的初值，写指针先铺一种没写到就看得出的位型；`judge` 缺省逐字节对参照，做不到逐字节的写 `ulp:<n>:bf16`
   或 `rowrel:<tol>:bf16:<每行元素数>`），`MUTANTS` 至少两处、至少一处落在边界上；新族在 `refs/__init__.py` 加一行导入。
4. `make check` 过（声明自洽、全部族编得出 CalVX），`make gates` 过（出件与五道门禁）。

kernel 名在全部族里唯一；比较取值用 `dopekern_core::lt01!`（契约第 5 节）。

## 构建与检查

工具链钉在 `toolchain.lock`：与本仓并排检出 `../rust`（npu 按路径取它），dopamine 工具链由同一个提交出。dopamine 的 rustc 自报的是
上游 rustc 的提交，认不出 dist 是哪个提交出的，所以工具链用 `make toolchain`（`tools/env/dist.py`）从锁里那个提交的干净检出出，
出完在 dist 里写 `dopekern-toolchain.json`（rust 提交与 dist 自己每个文件的 sha256）；设备遍、出件、门禁、打轮子都核它：没有记录、
提交不是锁里的、记录之后文件变了，都拒，清单里 `tools.rust` 记的就是这个提交（`tools.npu` 是检出的 HEAD）。docc、docc-check、cvx 由环境变量
`DOPEKERN_DOCC`、`DOPEKERN_DOCC_CHECK`、`DOPEKERN_CVX` 给路径；门禁第五道用的核心（锁里 core 那一行）由 `DOPEKERN_CORE_PY` 给装了它的 Python 解释器。

```bash
make toolchain                             # 从 ../rust（锁里的提交、没有改动）出 dopamine 工具链到 ../rust/dist/dopamine 并记下来源
make env                                   # 核本机工具链与锁
make check PY=<有 numpy、pytest、ruff 的 python>   # 快检：格式与静态检查、主机侧测试、各族的设备遍编得过
make cvxo                                  # 各族编成 CalVX：target/dopamine-unknown-none-cvx/npu/dopekern_kernels_<族>.cvxo
make artifacts                             # 出件（target/dopekern/artifacts）并嵌进 libdopekern
make gates                                 # 出件 + 五道门禁，结果 target/dopekern/gates/report.json
make layerprog-golden                      # 层程序生成器的回归金标准（仓里的小夹具；make gates 先跑它）
make layerprog-gates                       # 层程序的五道门（金标准那份 k10 包，约 25 分钟）：换 docc 的钉、改了生成器或 k10 包时跑
make wheel                                 # 在干净的提交上打本机平台的轮子（带 libdopekern，版本 0.1.0+g<提交>）并自检
make wheel-src                             # 别的平台用的源码包 target/wheels/dopekern-src-<提交>.tgz
```

轮子：`tools/wheel/build_wheel.py` 打（不靠 setuptools，同样的文件打出同样的字节；编进库里的构建机路径换成中性前缀、macOS 的
install_name 用 `@rpath`，出库后扫一遍，还带构建机路径就拒出），标签 `py3-none-<平台>`：macOS 按库的最低系统版本，
Linux 按库要的最新 GLIBC 符号版本（`manylinux_2_<n>_<架构>`）；要的 glibc 比 2.39 新就拒（CI 的容器是 Ubuntu 24.04，`--max-glibc` 可改）。
另一个平台的轮子（如 Linux x86_64）：本机 `make wheel-src` 出源码包（这个提交的源码、锁里那个提交的 npu、vendor 好的 crates.io 依赖、
本机出的件——件与平台无关），拷到那个平台上 `tar -xzf dopekern-src-<提交>.tgz && dopekern-src-<提交>/build.sh`：不要 dopamine 工具链、
不用通网，普通工具链（缺省 `RUSTUP_TOOLCHAIN=1.99.1`）编库，轮子出在 `dopekern-src-<提交>/wheels/` 并在那边装上自检。
库的字节跟源码解开的绝对路径有关（npu 是工作区外的路径依赖，它的绝对路径进了依赖它的 crate 的哈希）：轮子的身份认版本与
`_build.py` 里出件清单的 sha256；要逐字节复现，就解在同一个路径下编。

没有 dopamine 工具链的机器（如 Linux 虚拟机）只跑不要出件的几道：`python3 tools/gates/run.py --no-build --artifacts <别处出的件目录> --gates ref,elf,audit,guard`（旁边的 artifacts-check 也一起过；只给了出件版那一套时会打一行「对照版 docc 的件没跑」）；拿现成的件跑时先核件目录的出件记录（docc 版本、源码树、出件时刻），对不上就不跑
（guard 要 `DOPEKERN_CORE_PY` 指装了锁里 core 那一版核心的解释器；核心只是工具链，dopekern 的运行时代码不依赖它）。

### 工具链放哪、怎么指

dopamine 工具链按锁里的 rust 提交各放一份只读目录，目录名带提交（如 `rust-<提交前 11 位>/`）：

- 这个目录本身就是那个提交的 rust 检出（含 `npu/`），里面的 `dist/dopamine` 是在它上面 `make toolchain` 出的工具链，带来源记录；
- 出完把整个目录设成只读，之后不再改；锁换了 rust 提交就另起一份，旧的留着不动（旧提交的出件还能照原样复现）；
- 后端按路径取检出旁边的 `calvxus`（提交见锁里 cvx 那行），只在出工具链时用到。

每个 dopekern 检出旁边的 `rust` 都链到这份目录（`ln -s <工具链目录> ../rust`）：npu（`../rust/npu`）与工具链（Makefile 的 `TOOLCHAIN`
缺省 `../rust/dist/dopamine`）取的是同一份，`make env` 核两样都对得上锁。工具链放在别处时用 `TOOLCHAIN=<dist 目录>` 指。
换了工具链（哪怕同一个提交、只是换了目录），`make cvxo` 与构建流水会先清掉 `target/dopamine-unknown-none-cvx/` 重编：各个 dist 的
`rustc -vV` 一字不差，cargo 自己认不出，不清就会拿旧工具链编的 rlib 混着出件（或报 can't find crate）。

出一份新的：在目标位置放锁里那个提交的干净 rust 检出（可以只检出 `compiler/rustc_dopamine`、`compiler/rustc_codegen_cvx`、`npu`），
旁边放 calvxus 检出；把某个 dopekern 检出旁边的 `rust` 链过去，在那个检出里 `make toolchain`（约 6 分钟，macOS 的链接参数由脚本补上）；
出完删掉 `compiler/rustc_dopamine/target`，再把目录设成只读。`make toolchain` 会先删掉旧的 `dist/dopamine` 再出，别在有人正在用的目录上跑。

`TOOLCHAIN=<目录>` 指 dopamine 工具链（缺省 `../rust/dist/dopamine`；不取 rustup 里叫 `dopamine` 的链接：那是全机共用的，指到哪个 dist 由别人定），
`LINT_TOOLCHAIN` 是带 rustfmt 与 clippy 的普通工具链。
