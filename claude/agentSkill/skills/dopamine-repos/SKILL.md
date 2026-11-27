---
name: dopamine-repos
description: gitea.dopamine 上各代码仓库的全景：KS1 自研 NPU 的软件栈——推理框架接入（vllm-dope / torch-dope / triton-dope / dopeadapter / FlagGems）、编译器（calcc / calvxus / tritonpass / mlirpass / mlirformat / riscvc）、算子库（calDNN / calBLAS / npu rust）、性能工具（perfchart）和质量团队仓，包括各仓用途、上下游关系和工作约定。涉及这些仓库、KS1、CalVX、docc、MLIR/Triton 编译链或办公室代理规则时使用。
---

# Dopamine 代码仓库全景（2026-11-09 整理）

公司在做 **KS1 自研 NPU** 的完整软件栈：让 vLLM / PyTorch / Triton 上的模型（如 Qwen3-8B FP8、MiniMax-M3、DeepSeek-V4）跑在 KS1 板上。

- 登录 Tremble 后可见 23 个仓库，分布在组织 `complier`（注意拼写就是 complier）、`inference`、`quality` 和个人 `jw238` 下
- 文档里还提到 `calculet/*`（docc、dort、dopamine-pcie-proto、旧的 calvx-proto 等）和 `quality/kb`、`quality/ci`，**当前账号看不到**
- 大多数仓库根目录有 **AGENTS.md**：在某个仓库里干活前**先读它**，里面是该仓库的约定
- 仓库普遍是中文文档，风格是：版本精确锁定、和上游参照实现逐字节对比、自测首行写判定（PASS/FAIL/INCONCLUSIVE，退出码 0/1/2，2 不算过）、Python 用 `python3 -I` 运行
- clone：SSH `git@gitea.dopamine:<org>/<repo>.git`（本机 key 对 triton-dope、vllm-dope、quality 下的仓库**没有权限**），或 HTTP 带账号密码（见 dopamine-infra skill）

## 负责人（用户告知，2026-11-09）

- tritonpass：**郭伟杰**；mlirpass：**张铨**（自研 MLIR 下降体系）
- vllm-dope / dopeadapter / torch-dope / triton-dope / calcc 的主要提交者：James-G（Gitea 账号）；calBLAS：bitbi、Jabberwocky238
- libcalblas.so / libcaldnn.so 大家都能看、都能改

## 权限（Tremble 账号，2026-11-09 用 API 查的）

- **push**（直接改、直接发版）：complier/*（calBLAS、calDNN、calcc、calvxus、calvx-definition、perfchart、rust）、inference/*（dopeadapter、torch-dope、triton-dope、vllm-dope、FlagGems、toolchain-dist、calcc、mlirformat、mlirpass）
- **只读**（积累 patch 后提 PR，负责人合并）：jw238/*（**tritonpass**、**mlirpass**、mlirformat、moremath、riscvc、developer-clash-rules）、quality/dopamine-superagent-team
- **calculet/*（2026-11-09 晚开通）：push**——CalTC、calvx-assembler、calvx-proto、docc、docl、dopamine-deviceos、dopamine-devicert(-freertos)、dopamine-pcie-proto、dort、freertos；calculet 组织的 cargo 包（calbin、calcc、calculet-calvxus、docc-kabi、docl、dort、dort-kabi 等）可见，cargo 拉包要自己在 Gitea 生成带「读取包」的令牌
- 可在 **calculet、inference** 组织下新建仓库（complier 不行）；inference 下新出现 `inference/models`（push）
- 注意：本机 SSH key 对 triton-dope、vllm-dope 没有权限，push 这两个仓库用 HTTP

## 整体链路

```
 vLLM ── vllm-dope（平台插件）
 PyTorch ── torch-dope（PrivateUse1 设备 "dope"，逐算子执行，未接管的回退 CPU）
 FlagGems（补丁镜像）── 用 Triton 写的算子库
 Triton ── triton-dope（后端 "dope"，GPUTarget("dope","ks1",1)），四个阶段：
     ttir ─(calcc-triton 前端，通用 pass 在 tritonpass)→ 标准 MLIR
          ─(calcc)→ CalVX（.cvx/.cvxo，虚拟 ISA，相当于 PTX）
          ─(docc，相当于 ptxas，在 calculet 下，看不到)→ 每颗 CCU 一份 ELF + 参数 ABI
 上面三者都经过 dopeadapter（核心：设备 ABI、逐算子设备层、dort 真机后端 / fake 假后端）→ KS1 板
```
另一条路线是手写模型：npu（complier/rust 里）→ calDNN（图 API）→ calBLAS（引擎/kernel）→ dort 发射。

## inference 组织：推理框架接入

| 仓库 | 语言 | 作用 |
|---|---|---|
| **dopeadapter** | Rust+Python | **核心**。设备 ABI 与后端、逐算子设备层（crates：core/eager/backend-fake/backend-dort/py）。不依赖任何推理框架。`third_party/docc-kabi` 是副本，不手改，用 `tools/vendor_kabi.py` 同步 |
| **torch-dope** | C++20+Python | PyTorch 设备后端：`torch.device("dope")`、`torch.dope.*`；锁定 torch==2.13.0；用 uv 管理环境 |
| **triton-dope** | Python | Triton 后端插件，锁定 triton==3.7.1，只支持 Linux x86。工具链版本由 `triton_dope/toolchain.lock` 锁死，用 `DOPE_CALCC`/`DOPE_DOCC`/`DOPE_TOOLCHAIN_DIR` 指定，不搜索 PATH |
| **vllm-dope** | Python | vLLM 树外平台插件，接管硬件层。**还在建设中，目前还不能启动引擎生成** |
| **FlagGems** | Python | 上游 FlagGems 的补丁镜像，默认分支 `hl/m17-dope`（基于 `hl/m17-triton37`），改了什么见 DOPE-FORK.md；不接受通用功能的 PR |
| **toolchain-dist** | — | 只放发布物：calcc、docc 二进制和 dopeadapter 轮子，放在 Releases 附件里。**git 里只允许有说明文件**（读这个仓的人里有人没有源码权限） |
| calcc / mlirformat / mlirpass | Rust | 旧副本（10-28 之后没更新），以 complier/calcc 和 jw238 下的为准 |

## complier 组织：编译器与算子库

| 仓库 | 作用 |
|---|---|
| **calcc** | 标准 MLIR → CalVX 1.0（`.cvx` 汇编 / `.cvxo` 二进制），核心 pass 是 `convert-to-calvx`（`src/lower.rs`）；带 Python 扩展（被 triton-dope 当作前端在进程内调用）。⭐ calcc 和 docc 必须锁定**同一份** calvxus（.cvxo 头里有指令表指纹） |
| **calvxus** | CalVX 1.0 资源级虚拟指令集：ODS（td/）→ 带类型的 op 和指令表、汇编器、参考执行器（emu）、CLI `calvx`/`cvx`。规范见 SPEC-1.0.md、CVX.md、DESIGN.md。由 calvx-proto、calvx-assembler、cvxo-emulator 合并而来 |
| calvx-definition | 已废弃，只剩一句说明 |
| **calDNN** | 神经网络底层框架，仿照 cuDNN 的图 API：TensorDesc/Op/Graph → Engine → Plan → Job；算子集合对齐 docc doccgraph 的 30 个图算子 |
| **calBLAS** | calDNN 的引擎库（仿照 cuBLAS 分层：片段 / kernel 模板 / 引擎）；模型只放在 `examples/`；kernel 不能带泛型，只支持特化过的尺寸 |
| **rust** | Rust 编译器 fork（约 1GB），里面的 `npu/` 是 NPU 的 Rust 基础库（`#[npu::kernel]`、tile、Launch），calDNN/calBLAS 依赖它 |
| **perfchart** | KS1 推理性能图：Qwen3-8B FP8 decode 逐 kernel 对比理论、仿真、实测三组数；只用 Python 标准库，`python3 -I tool/perfchart.py <子命令>` |

## jw238：开源的 MLIR 基础栈（GitHub 有镜像 Jabberwocky238/*，都对齐 MLIR/LLVM 22.1.8）

依赖关系：moremath ← mlirformat ← mlirpass ← tritonpass；riscvc 可选依赖 mlirformat/mlirpass

| 仓库 | 版本 | 作用 |
|---|---|---|
| moremath | 0.2.1 | bf16/f16/tf32/u4 等数值类型、`bit!`/`pack!`/`pick!` 宏、ThreadMulti 执行器 |
| mlirformat | 0.6.5 | MLIR 语法层：文本 ⇄ IR ⇄ 带类型的 Rust op（`#[mlir::op]`），可以从 .td 生成 dialect |
| mlirpass | 0.8.11 | MLIR pass 层（约 172k 行）：重写、dialect conversion、pass manager、大量上游 lowering；7333 个 fixture 中 6741 个和 mlir-opt 一致 |
| tritonpass | 0.1.1 | Triton TTIR → 标准 MLIR（移植自 triton-shared），还比较早期 |
| riscvc | 0.2.16 | 纯 Rust 的 RV32 工具链（llc/as/ld/objdump/模拟器） |
| developer-clash-rules | — | 办公室代理（192.168.10.1，OpenWrt + mihomo）的分流规则，通过 Cloudflare Worker 发布；开发网站访问不了时改这里 |

## quality 组织

- **dopamine-superagent-team**：团队层发布物，**生成的，不手改**（正本在 quality/kb、quality/ci，看不到）。`team.tsv` 里的团队约定：
  - Gitea token 来自环境变量 `DOPA_GITEA_TOKEN` 或文件 `~/.config/dopamine/gitea.token`
  - issue 标签是 `agent`；关单门禁是 `qa-check / *`
  - 2026-11-21 起这些仓库受关单门禁约束：calculet/docc、calculet/dort、calculet/dopamine-pcie-proto、inference/vllm-dope、triton-dope、torch-dope、dopeadapter
