# 参与开发

本文是开发规矩的简短版：开发环境、提交前的检查、提交说明、分支与合入、推送边界。设计规格、计划与调研文档不进
本仓（`docs/` 被整目录忽略），写好的文档放在仓外。

## 开发环境

支持的平台见 README。检出要用 `git clone`，带 `.git`：
`make lint` 与几条守护测试按 git 索引取文件。venv 所在路径不要带空格。

```bash
make venv     # 首次：建 .venv、装开发依赖（constraints.txt 锁版本）、编 Rust 扩展
make ext      # 改了 Rust 源码或构建配置后重编扩展（make test、make check 会先自动做）
make wheel    # 打部署用的轮子到 dist/：二进制里的构建机路径换成中性前缀（开发构建不动，见 tools/build_wheel.py）
make fmt      # 格式化：ruff format、clang-format、cargo fmt
make require-rust-deps   # 只核依赖：本机这个平台要用的 Rust 依赖都在吗（离线）
make push-ready          # 推送前才跑：dort 的来源还是本机路径就失败（不在 make check 里）
```

Rust 工具链版本由 `rust-toolchain.toml` 钉死（装 [rustup](https://rustup.rs)，在仓里跑
`rustup toolchain install`）；PATH 里没有 cargo 时 make 退到 `~/.cargo/bin/cargo`，都没有就报错、不跳过。

Rust 依赖里有两样不在 crates.io 的东西，`Cargo.lock` 里都有：calculet 组 cargo 仓库里的包（calbin、docl、
dopamine-pcie-proto、moremath 等；dort 经它要的 docc-kabi 由根清单的 `[patch.calculet]` 落到仓内副本
`third_party/docc-kabi`）与 dort（git 依赖，钉到提交号）。`.cargo/config.toml` 声明的 cargo 仓库已改成
calculet（原来的 gitea 仓库停用），令牌变量名随之是 `CARGO_REGISTRIES_CALCULET_TOKEN`。这两样都是上游的
私有仓库，**凭据只经编译入口交给 cargo**（编译入口不在仓里），不进任何仓与文档，也不写进任何文件、不放进
命令行参数。新机器第一次要带凭据联网取一次（经编译入口跑 `cargo fetch --locked`），取过之后依赖都在本机，
不再要凭据，后面的 cargo 也不再联网。

dort 钉在**上游仓里的一个提交**：一般是上游 main 上的；我方改动还没进上游 main 时，钉上游仓里我方分支上的提交、不等合入
（钉着的期间那条分支要留着，cargo 才取得到这个提交），合入后再换钉到 main 上合入后的那个提交。根 `Cargo.toml` 里写上游地址加
40 位提交号，钉的是哪条分支上的什么改动写在它旁边的说明里（kernel 参数 ABI 从 dort 0.3.0 起由 docc 发的
docc-kabi 正本供应，`dort::jit::kabi` 就是它，与设备层用的仓内副本是同一个包）。取它与取别的私有依赖一样，要经编译入口带凭据
联网取一次。要换钉时，改 `rev`、`cargo update --workspace` 刷新锁，锁里只许动 dort 仓出的包（dort 与同仓的 dort-batch-plan）
的来源行，守护测试守着；新 dort 的依赖闭包跟着变的，先在 `tests/test_rt_build.py` 的 `ONE_TIME_TRANSITIONS` 里逐项写明。
上游合入我方补丁之前，开发期间可以临时钉到本机克隆（`file://` 路径加提交号）作过渡来源，推送前要换回上游地址；
来源不许写成本机路径推出去（`make push-ready` 查这一项）。

离线构建走 vendor：没有凭据、或内网解析不了的机器（Linux 编译测试机一类）用离线包，出包与用法见
`crates/backend-dort/src/lib.rs` 的 crate 文档。`make venv`、`make ext`、`make rust-test` 与 `make rust-lint`
先过依赖预检（`make require-rust-deps`，离线）：依赖在本机取不全就停下并说明怎么补，不让 cargo 自己那句「要配
凭证提供者」把人带偏。

## 提交前的检查

检查分三层，最终质量不降、不重复跑：

- **每个提交**：改动文件的格式与静态检查，加改动模块的测试（pytest 可并行），目标一分钟以内。
- **交付时**：分支头跑一次 `make check` 全套，必须全绿，不跳过、不用 `--no-verify`。全套包括 `test`（pytest，先按需重编扩展）、
  `lint`（ruff、clang-format）、`typecheck`（mypy）、`rust-test`、`rust-lint`（clippy 加 `-D warnings`、`cargo fmt --check`）。
  记下树哈希（`git rev-parse HEAD^{tree}`）与结果行。
- **合入时**：在变基后、合入后的那棵树上再跑一次全套；同一棵树已经跑过就不重跑。

- skip 不是绿：pytest 汇总里每条 skip 都带原因，逐条看。
- 先写测试并确认它红，再写实现到绿。不删测试、不绕 strict xfail（它标的是卡在外部的契约，实现了要摘标记）。
- 失败要显式带错误码，不静默降级；缺工具链就抛明确的异常，不造文件、不编数据。
- Rust 的 lint 不放宽：不往 `[workspace.lints]` 里加 `allow`；确要放过一处，写
  `#[expect(lint, reason = "…")]`。
- 新增运行时依赖、改任何版本钉（`constraints.txt`、`rust-toolchain.toml`、`Cargo.toml` 里钉的依赖与 `rev`）、
  改契约格式或错误语义，先问负责人。

## 提交说明

- conventional commits：`feat/fix/docs/test/refactor/chore/ci(scope): 说明`；scope 取 core、backend、py、
  cal_abi、cal_dev、sched、cpp、tools、contract、docs、ci、hooks、repo。
- 注释、文档与提交说明一律中文，术语首次出现给一句白话；写为什么，不只写做了什么。
- 纯格式或空白改动单独提交，说明里标 `NFC`（不改行为）。
- 说明里不写：内网地址、账号与权限、线上服务与机器的名字、本机路径，以及指向本地流程的字样（任务卡号、台账、
  评审编号一类）。
- 署名之前加一行 `Feature: <这件事的名字>`（2～8 个字，同一件事跨仓库用同一个名字），给 QA 每天 10 点的 feature 汇总归类用；
  小修可不写。写法与示例见 [AGENTS.md](AGENTS.md)。
- 末尾只留一行署名：`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。

## 分支与合入

分支名 `<type>/<scope>-<slug>`（type 同提交类型）。一个工作包一条分支、一份独立的 worktree，从最新 main 切出；
main 有了新提交，分支就变基。同一条分支上一次只做一个实现任务。分支短命：到一个可合入的点就交、当天合入。
合入后的树全套全绿，关键不变量（守卫与拒收判据、编码与地址计算、数值语义、并发与锁）有变异核对的记录，就在本地快进合入 main。

## 推送边界

**唯一合法远端是内网私有 Gitea，任何情况下不得推到外网或公开仓。** 推送一律先问负责人；凭证与本机资料不入库、
不推送。仓里没有推送钩子，推送前手动做下面的检查单：

1. `make check` 全绿：推出去的必须是绿的。
2. `make push-ready`：dort 的来源（`Cargo.toml` 与 `Cargo.lock`）还指着本机路径就失败，并点名要换回上游
   地址——`Cargo.toml` 里 dort 的 `git` 改成上游地址、`rev` 换成合入后的提交，`cargo update --workspace` 刷新锁
   （只该动 dort 的来源行），重跑 `make check`。它不在 `make check` 里：过渡期里钉在本机克隆上是常态，不该让
   日常检查变红。
3. 泄漏扫描（含全历史）：`make push-scan`，CI 也跑。
