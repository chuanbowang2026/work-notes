# 在 docc 里干活的规矩

## 1. 改了下降就要对快照，ELF 必须逐字节不变

重构、改写、合并代码路径 —— 只要不是**有意**改输出，出件就得逐字节相同：

```bash
S=<scratchpad>; bash $S/snap.sh <标签>      # 45 个用例 / 904 个文件，出全部 ELF 与参数块再算 sha256
cmp $S/snap-<标签>.sha $S/snap-base.sha     # 要完全一样
cargo test --release -p calt -p calq -p calk -p cald --no-fail-fast
```

有意改输出的，提交信息里要写清**哪一类件变了、为什么**，并重出 `snap-base.sha`。

## 2. 整个程序是一份 `.cvx`，⛔ 要求上游拿脚本拼 MLIR

上游（calBLAS）现在用 `npu::decls!` + `#[npu::program]` 让设备遍一次编出整个模型：
`calvx.program` + `calvx.mem.decl` + 全部 kernel + 入口，都在一份 `.cvx` 里。docc 要收得下这一形：

- 模块里会带着**整个 crate 的 kernel**，其中很多入口根本不调 ⇒ 任何「扫全模块」的遍都要先按
  `calvx.program` 的 entry 取 `calvx.call` 的传递闭包（`calk` 的 `reachable_colls` 是现成的例子）。
  ⛔ `body.ops_in(module)` 一把抓：没被调到的 kernel 的指针是它自己的参数，本来就没有编译期地址。
- 入口的参数 = 各 `mem.decl` 的基址（按**声明次序**）再接入口自己的参数。

## 3. `cores = 2` 是常规路径

上游的整步程序常规就是 `cores = 2`（两核分算的 kernel 两核都调，其余包 `calvx.if core_rank == 0`）。
`cores = 1` 是高级手段，⛔ 让上游为了绕开 docc 的限制默认降到单核 —— 缺口要在 docc 这边补。

`Calt::core_elf` 现在的分法：`cores = 2` 两核都走完整管线；`cores = 1` 时 ccu1 走 `calt-sync-only` 只留同步。
⚠ `cores = 2` 配多芯粒（程序里有 `coll.*`）还没有上板验过，两核都发交换是不是对的也没有结论
（2026-11-01 的全零一度被归到这上面，后来证伪：`cores = 1` 同样全零）。要动这一块先拿真权重逐 token 验。

## 4. 拒收要点名

收不了的东西，错误信息里要有：哪个 op、哪个 kernel、为什么、调用方能怎么改。
是 docc 自己的缺陷（不是对 kernel 的拒收）就明说，免得上游当成「这个 kernel 编不了」去回退。

## 5. Rust 写法

仓库根的 `CLAUDE.md` 那几条（引用优先、宏优先、自由函数挂到类型上、少写单元测试、`into`/`from` 做转换、
⛔ 生产代码里的 `static`、私有 `mod` + `pub use` 平铺）在这里一样适用。
`crates/calt/src/lib.rs` 的 `ext!` 宏可以给外部类型（`mlirformat::Type` / `mlirpass::Body` …）挂方法，一份清单同时出 trait 与 impl。

## 6. 提交说明里写一行 `Feature:`

QA 每天 10 点汇总前一天的 feature，要说清「整条链往前走了哪几步」，要把分散在多个仓库、多天的提交归到同一件事上。走 PR 的提交靠分支名就能归，
直推 main 的提交只能靠提交说明里的这一行：正文末尾、署名之前写 `Feature: <这件事的名字>`。

- 名字用人话，2～8 个字；同一件事的所有提交写同一个名字，**跨仓库也用同一个**（如 `Feature: CalVX 1.0 换代`、`Feature: 两核发射`）。
  开一件新事时起名，之后沿用，⛔ 换说法。
- 一次提交一件事就写一行；同时改了两件事写两行。小修（笔误、格式、依赖升版）可以不写。
- 只给汇总脚本看，不影响 CI、不拦推送。各仓库同一写法。
