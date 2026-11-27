# 来源记录

从别的仓复制进来、在本仓自己维护的文件，一个文件一行：来源仓、提交、原路径、原文件的 sha256（复制时那一版，核对用）与改动。
之后跟不跟来源的修复按需决定；跟的时候在这里加一行新的来源提交，写清合了什么。

calBLAS 的提交 `f8a82ca127d3` 在 complier/calBLAS 的 `hl/cbl-attn` 分支上（以上游 main `041914f` 为底，带注意力族与 `lt01!` 修复）；
同一棵树的正式提交是 `jamesg_cbl-attn` 分支的 `fc966c9`。
线性层的 calBLAS 提交 `32580da9056c` 在 complier/calBLAS 的 `hl/cbl-mm` 分支上（本机分支，以上游 main `041914f` 为底：`linear!` 的 `w = fgp` 一支与 cffi 的线性层接口）；
矩阵模式 `tile` 在 `jamesg_cbl-mmtu` 分支的 `2a842d6bb2c7`（本机分支，叠在 `32580da` 上），板上读数（11.88，L4 全过）后迁入；预填在 `jamesg_cbl-mmpf` 分支的 `cec2ff634bc4`（叠在 `2a842d6` 上），板上读数（11.88，L9）后迁入每个 m 块 16 行的一档。

ELF 层执行器（`tools/gates/elfexec/` 的 dpath、dtrace、isa 与两张板上读出的表）是 docc 线的本机工具，没有仓，按原文件的 sha256 记；
它自己的测试留在原处，本仓用各族的正对照与变异核它。

| 本仓文件 | 来源仓 | 提交 | 原路径 | 原文件 sha256 | 改动 |
| --- | --- | --- | --- | --- | --- |
| `crates/core/src/frag.rs` | complier/calBLAS | `f8a82ca127d3` | `src/frag.rs` | `476f611452cae1c4b00e7dc6bb73ed4017b12f6b119ce52bf73a907da3680a02` | 删掉 `score!` 只给名字的两支（展开成 calDNN 的 `Score`，本仓不依赖 calDNN）；其余照搬 |
| `crates/core/src/shape.rs` | complier/calBLAS | `f8a82ca127d3` | `src/shape.rs` | `0118a3efe90c5166540f0c90bdf077421d26d25fcac406e8f35f8e34e55413da` | 照搬 |
| `crates/kernels-smoke/src/templates.rs` | complier/calBLAS | `f8a82ca127d3` | `src/kernels/elementwise.rs` 的 `binary!` | `40e61967f0d0f0ccfe7c57466f1483fda0008795a4ffb3191f009ddca1b326f0` | 只取 `@run` / `@blk` 骨架与 `add`、`mul` 两种运算；元素数从编译期常数改成运行期块数 `blocks`（一块 16 × 256），两核改成各取一段连续的块；去掉 `desc!`，改出主机侧的 `KernelSpec` |
| `python/dopekern/ks1.py` | complier/calBLAS | `f8a82ca127d3` | `tools/ks1.py` | `a90c7c12c50f6d1ef0785424f27efa6b3eabbbbe7cf5b434a5f0a006618152b8` | 照搬 |
| `docs/CONTRACT.md` | complier/calBLAS | `f8a82ca127d3` | `docs/CONTRACT.md` | `7e0a7915c26ea3b3c8ba6a32cfdecac4a3211b0d7ca9c6d35a8183ab6d668c79` | 以它为底稿改写成九条（形状是运行期实参、元数据放设备缓冲、vLLM 分页 KV 块 64、多序列、数值、交换不进 kernel、参数字、参照闭包、门禁），加发射的硬约束与本仓的落实；删掉 calBLAS 自己的现状一节 |
| `tests/data/abi/abi_k_add.txt` | inference/dopeadapter | `fbb2b3c0e894` | `tests/data/eager/abi_k_add.txt` | `5dff72d6744612ac04f9ce628ddbc5e2d269045ac9635750e8b19518e6a4e360` | 照搬（核心 ABI 记录 v2 的黄金文本，写出端逐字节对它） |
| `tests/data/abi/abi_k_mixed.txt` | inference/dopeadapter | `fbb2b3c0e894` | `tests/data/eager/abi_k_mixed.txt` | `e2c3814c3fd5f4e5d77b844bdcfad24b01ae2829a4daad63976a9f2631c35ef9` | 照搬 |
| `tests/data/abi/abi_k_stride.txt` | inference/dopeadapter | `fbb2b3c0e894` | `tests/data/eager/abi_k_stride.txt` | `0dc448f5e04a53488ebf9f7b34a8559daae79f690fb37956849d12d94925a295` | 照搬 |
| `tools/gates/elfexec/dpath.py` | docc 线的执行器工具（无仓） | — | `dpath/dpath.py` | `b80bdf8c09f0e6115fe80e7117cabe400921ab457d32cf91964e50a71b7f83e8` | 三处文档串里 KS1 文档的节号改写成「KS1 的车道运算」（推送前扫描把节号符当指针拦）；`Exact`（TU 的累加）照板上读回改成依次累加进带档的寄存器（同 `ks1.tu_accumulate`：对到较高那一档的网格、放不下 [−2^64, 2^63) 格升档、相消变小档跟着降）；`dm2_indexop` 加下标模式 1（散写：表在 dst_index_tensor_base、读序同模式 0，照板上 6 例坐实，没量过的形态报 Unmodeled）；改到这一版的 sha256 `4c33dd80b3af416d8bb4d3386b7afa34f6d0b0c671ce28bbb467fc7bace01143` |
| `tools/gates/elfexec/dtrace.py` | 同上 | — | `dpath/dtrace.py` | `3c08d7379d14c9397b21b9a2de36c756206b2179261d4419137d0f408bd44e6f` | 照搬 |
| `tools/gates/elfexec/isa.py` | 同上 | — | `dpath/isa.py` | `37b7ad144fd666f71592bb6cd60bcffed86dd8688b8c0f37d803e10ab684b867` | 照搬 |
| `tools/gates/elfexec/rsqrt_bf16_table.bin` | 同上（板上逐值读出） | — | `dpath/rsqrt_bf16_table.bin` | `a0b95c8e03355767125ead3b25ebb084a4167cfda4f8c552a50bb2eb3f91a09c` | 照搬 |
| `tools/gates/elfexec/exp_bf16_table.bin` | 同上（板上逐值读出） | — | `dpath/exp_bf16_table.bin` | `fd6687945f4730e8a48608bef1cf2ab2d742e6b9addcf68ea952f8488b1ef6f0` | 照搬 |
| `tools/gates/elfexec/toolchain.py` | （本仓新写） | — | 替掉原目录的 `dpath/toolchain.py` | — | 只给 dtrace、isa 两样：docc 取环境变量 DOCC（门禁按锁核过再交），isa.gen.rs 取本目录的 |
| `tools/gates/elfexec/isa.gen.rs` | calculet/docc | `4181e906e478` | `crates/calisa/src/isa.gen.rs` | `c1bedb846a7e783e72c3e8a36f4e9d83049f39ead9f5020b2eda59fe905efee1` | 照搬（`588c1987183e`、`0a60ef2531b5`、`07245427ca58`、`efe3077d83d2`、`85d61be2e58f`、`be2bfc01255a`、`9e0037b1253a`、`b24063f31d0c`、`2adcbb118a47`、`3c8887f38d51`、`6757e1799cf8`、`b6d92f62b55e`、`f149f9b6c60c`、`66b64c558bd6`、`209f289040fb`、`d89679558f75`、`11ad43afc9d6` 的同一文件逐字节相同） |
| `tools/gates/elfexec/addr_audit.py` | 十六芯粒整程序的访存审计工具（无仓） | — | `addr_audit/addr_audit.py` | `509a510b572654c25d66dd46fdbfaf4004ecdd4f0dfca163c8a8e8721173f494` | 缺省路径改成本目录（dpath、isa.gen.rs）与环境变量（DOCC / DOPEKERN_DOCC、CVX / DOPEKERN_CVX），用法说明里一处本机脚本名换成说法；层程序的访存审计借它的解码与规则；dm2.indexop 的片上访存按下标模式分（模式 1 的表在 dst_index_tensor_base、源紧挨、目的随下标只核基址那一格） |
| `python/dopekern/ks1v.py` | complier/calvxus | `63f59c41635f` | `src/emu/machine/rsqrt.rs`（另照 `q.rs`、`vu.rs`、`aligned.rs`、`tile.rs` 的语义） | `1ddb4c74942a794ee664ef0f76fe6acd1dfd49c45929d05748b66629852e6488` | bf16 rsqrt 表（`ROWS`）照抄；f32 加减乘的粘滞位与特殊值规则、`exp` / `recip` 的 `.approx` 序列、aligned16、归约次序按同一提交的参考执行器改写成 numpy 向量版（与 `ks1.py` 的逐元素写法逐位相同，`python/tests/test_ks1v.py` 核）；aligned16 的累加（各块按 K 升序加进带档的寄存器、对到较高那一档的网格上）照板上读回改，与这一提交的参考执行器（精确相加）不同，`python/tests/test_tu_board.py` 核 |
| `crates/kernels-attn/src/templates.rs` | complier/calBLAS | `fc966c9f5a3f` | `src/kernels/paged.rs` 的 `kv_write!`、`paged_decode!`、`paged_prefill!` | `0e329d8b7b3801f30475f82a79ecb373a200f12eb17db2dab79b2f93801eae54` | 每一行的运算序列不动；KV 头数改成运行期实参 `kv_heads`（q 头数 = kv_heads · qpkv），编译期只留档（qpkv、解码一份几个 KV 头、两核按头宽切、预填的 q 块与 128 行一档、KV 写一次搬几个头，余下的头一个一个搬）；一次作业（去掉 job、programs，两核按份号轮转）；标量改 u32、加 `num_tokens`（行距仍是 usize：docc 只认 index 的 kabi 实参作对齐证明）；元数据夹取（请求边界到 num_tokens、序列长到块表一行、上下文长不下溢）、块号与槽位先取低 31 位再取模（CalVX 的 index 有符号）；解码末块的掩码改成整块 iota 与标量比（原来先比出 [64, 1] 的 bool 再广播成 [64, 头宽]，在新的布局下 ELF 层与参考执行器不符）；只迁因果的预填；出主机侧的 `SPEC`。切段与合并（`paged_decode_seg!`、`paged_reduce!`）：段数改成运行期实参 `num_segments`、只出一份一个 KV 头的档，暂存区排成 [token, 段, q 头, 头宽 + 16]（同一段的各头相邻，行距是常数），M、L 铺 8 个改成 1 · x（不用广播），合并的有效段与「总和为 0」改成整块与标量比（不用 bool 的列广播），序列长为 0 时每段块数按 1 算（不除零）；`paged_decode_seg!` 的段与 `@tile` 照旧。本仓另加：预填的 qpkv 不必是 2 的幂（行数另给、行号用乘法换整除、tile 上界照上游的 max_seq_prefix_len）；头宽改成档（64、96、128、256，声明里的字节数按头宽取字面量），解码收尾的倒数就地算（少开一块，头宽 256 时 VB 放得下；运算不变）；滑窗开关（`window = true`：块从窗起点那一块起，起点所在的块按下界掩 S、V 读成 0（变长多 token 改清 P 的列，窗外 V 有限时逐位相同，省 VB），切段的窗外段是空段，合并时不算；不开时各 kernel 逐字节不变）；softcap 与 sink 开关（S 乘 scale 之后 S ← (1 − 2 / (exp(2S / c) + 1)) · c；sink 是每行 M 的初值，从 [q 头数] 的缓冲按行铺开取对角线，切段只第 0 段带、窗外也写）；KV 写按块成段（每 64 个 token 一组，首槽位是块首且末 = 首 + 63 时按 token 次序写这一块的整段：每 token 一条读进片上、每组一条三维写，其余逐 token）；P = exp(S − M) 改成 S − M 舍成 bf16 查板上的 v.exp 表（bf16 的 P 直接进 P · V），行和改用矩阵单元算 P · 1（变长多 token、解码与切段解码都这样；切段的合并照旧） |
| `crates/kernels-mla/src/templates.rs` | inference/dopekern（本仓） | `e669f8a2ac6f` | `crates/kernels-attn/src/templates.rs` 的 `paged_decode!`、`umin!`、`meta_upto!` | `09f72672a5eb9b159d0715a86bb6d7a8c07f07e42adbfff185d42fe198156b4c` | 每块的运算序列照 `paged_decode!`（KS1 的 P = v.exp(bf16(S − m))、行和走矩阵单元 P · 1、α 与收尾的近似）；改成 MLA 的形状：KV 头只有一个、缓存 `[块, 64, L + R]`，K 宽 L + R、V 宽 L 且 V 取 K 那一行的前 L 维；Q · Kᵀ 按 64 维一段接着累加进同一块 f32、P · V 按 128 列一段，Q 与 acc 按段摆成整行窗口（不用列窗口）；一份 = 一个解码 token 的全部 q 头，行（token）各带自己的序列长与块表行，没有请求边界；序列长为 0 的行不写；末块位置 ≥ 序列长的 K 行先置 0 再经 vec.transpose 进矩阵单元（原件只在 S 上掩），V 行读成 0；块循环一个循环里用运行期 if 分末块；两个辅助宏改名 `mla_umin!`、`mla_meta_upto!` 照搬。 |
| `crates/kernels-linear/src/templates.rs` | complier/calBLAS | `32580da9056c` | `src/kernels/linear.rs` 的 `linear!`（`w = fgp(256)` 一支：`@run`、`@nblk`、`@kstep`、`@prep (fgp …)`、`@stage (fgp …)`） | `54f7a83e0daeebe77f8a526c73d756d3fd0b702c044f8b7856ea0eab49e0729c` | 每一个元素的运算序列不动（每 64 个 k 一条 m.mma 接着累加、末了 f32 ⇒ bf16），输出与 calBLAS 那一版逐字节相同；改的是实参与发射：K 与行数成档（模板的 `k = …`、`rows = …`），N 改成运行期实参 `n`（权重的 k 块行距 NP 由 n 现算，不再进视图的行距；y 一行一条写，行距 n 是运行期的），每核的块数改成只用加减乘的写法（不用比较取值），去掉别的权重格式与 bias、激活的各支；删掉 k 段数为奇数的尾巴（K 档都是 128 的倍数） |
| `crates/kernels-linear/src/templates.rs`（`linear_fgpt!`） | complier/calBLAS | `2a842d6bb2c7` | `src/kernels/linear.rs` 的 `linear!`（`w = fgp(256), tile` 一支：`@runm`、`@nblkm`） | `e978b989fecfdb3cb3bdd1808132a1c79802d33b768bf4483ad7ae16c67389cf` | 每一个元素的运算序列不动（每 64 个 k 一条 m.mma 接着累加、末了 f32 ⇒ bf16），输出与 calBLAS 那一版逐字节相同；改的是实参与发射，同 `linear_fgp!`：K 与行数成档（行数 12、16），N 改成运行期实参 `n`（k 块行距 NP 现算，y 一行一条写），每核块数只用加减乘；每一块 n 自己声明 lhs、rhs、累加器与结果块的写法（docc 认矩阵模式的条件）不动；去掉别的权重格式、bias 与激活各支 |
| `crates/kernels-linear/src/templates.rs`（`linear_fgpp!`） | complier/calBLAS | `cec2ff634bc4` | `src/kernels/linear.rs` 的 `linear!`（`w = fgp(256), prefill` 一支：`@runp`、`@pfeach`、`@pfarr`） | `24daf9d02f5cac7a05f2c57cb0e6e9fe30ed697770b483b7d1cf991eb210e3a3` | 每一个元素的运算序列不动（每 64 个 k 一条 m.mma 接着累加、末了 f32 ⇒ bf16），输出与 calBLAS 那一版及解码的 tile / 向量 kernel 逐字节相同；改的是实参与发射：K 成档（1024、2048、3072、4096；面板与 k 链按档展开），行数 rows（16 的倍数）与 N 是运行期实参（m 块数是循环界，面板的 k 块行距 NP 与 y 的行距由 n 现算，y 一行一条写），每核块数只用加减乘；去掉 KB = 2（128 个 k 一条）一支（数值只对噪声底、只快 3–5 %）与别的权重格式；m 块行数做成参数 `rb`（现在只放 16：出件版 docc 出不了 32 行的累加器） |

## tools/layerprog

层程序生成器整个目录从它的本机仓（无远端）main `1a0e0ce`（树 `daea367d536afdd93c7bcdbb3105324767ee9858`）搬来，之后跟到 `14ce16e`（CI 小夹具：`lp/fixture.py`、`tests/test_fixture.py`、`lp/cvxmap.py` 的对照表相对路径、`fixtures/cap2-l1/`），`lp/`、`rs/`、`tests/`、`capture/`、`k10/`、`repro/` 照搬，
语义归生成器那条线维护。没搬的：`env/` 的三个脚本与 `capture/run_capture.sh`（只认那台虚拟机的目录与通道的环境脚本）。搬进来时改的：

| 文件 | 改动 |
| --- | --- |
| `lp/runner.py`（新） | 外部工具在哪台机器上跑：缺省本机，`LP_RUN_PREFIX` 给了就加在命令前；docc 取 `DOPEKERN_DOCC` |
| `lp/dryrun.py`、`lp/mixed.py`、`lp/scale.py`、`lp/k10.py`、`lp/audit.py` | 写死的 docc、审计工具、isa.gen.rs 路径与「进虚拟机跑」的命令换成 `lp/runner.py` 与门禁的 `tools/gates/elfexec/`；一处指向本机调研的注释去掉 |
| `capture/docc_batch.py` | 耗时与峰值内存改用 Python 自己量（`os.wait4` 取这个子进程的 rusage），不靠 GNU 的 `/usr/bin/time -f`，macOS 也能跑 |
| `capture/trace_batch.py` | 用法说明里的解释器路径 |
| `lp/cvxmap.py`、`tests/test_inputs.py` | 加 `index_dopekern`：本仓出件目录（`manifest.json`）当原生库的 CalVX 来源，处理同 calBLAS；带测试 |
| `rs/Cargo.toml`、`rs/Cargo.lock`、`rs/rustfmt.toml` | calculet-calvxus 改从 cargo 包仓库取（=0.1.18，同 toolchain.lock 的 cvx），原来是路径依赖本机 vendor；自成一个工作区；rustfmt 用缺省宽度（原来的格式） |
| `golden.py`、`golden/cap2-l1.sha256`（新） | 回归金标准：录下的第 1 层（作业 12–22）重新生成层程序，两核 ELF、ABI 记录、绑定表逐字节对；金标准跟出件版 docc 走（`--record` 重录） |
| `fixtures/cap2-l1/meta.json`、`fixtures/cap2-l1/SHA256SUMS` | 录图 meta 里的本机路径（模型目录、命令行、环境变量里的路径）去掉、加一个 `sanitized` 说明，SHA256SUMS 里这一项跟着换；别的文件原样 |
| `golden.py`、`Makefile` | 金标准缺省就拿仓里的小夹具跑（`make layerprog-golden`），`make gates` 先跑它 |
