# DopeAdapter

推理框架与自研 NPU 软件栈之间的**核心**：设备 ABI 与后端、逐算子设备层。核心不依赖任何推理框架；
框架接入在 `vllm-dope`、`torch-dope`、`triton-dope` 三个接入仓。

## 目录

| 路径 | 内容 |
|---|---|
| `python/dopeadapter/` | Python 包：`eager.py`（Rust 核心的 Python 门面：逐算子设备层）、`window_kit.py`（上板窗口工具） |
| `crates/` | Rust 工作区：`core`（中立核心）、`eager`（逐算子设备层）、`eager-dlpack`、`backend-fake`（假设备，只给主机测试用）、`backend-dort`（经 dort 的真设备后端，设备壳只在 Linux 上编）、`py`（pyo3 扩展 `dopeadapter._rt`） |
| `python/dopeadapter/include/` | 随轮子装进包里的头文件（逐算子设备层的 C 接口 `dopeadapter/eager_capi.h`），`dopeadapter.get_include()` 返回这个目录 |
| `tests/` | pytest 测试与测试数据 |
| `tools/` | 判卷、推送前扫描、`third_party` 副本的同步与核对（`vendor_kabi.py`）等脚本 |
| `third_party/` | 仓内副本：`docc-kabi`（KABI，即 docc 编出的 kernel 怎么收参数，的正本；已发布的 `.crate` 解开，逐字，不手改） |
| `.gitea/` | CI 配置 |

`third_party/docc-kabi` 是副本，**不手改**：要改正本去 docc 仓，发了新版再用 `python3 tools/vendor_kabi.py <新的 .crate>` 重做副本与哈希清单（`tests/data/eager/docc-kabi.sha256`，幂等）。`python3 tools/vendor_kabi.py --check` 离线核副本与清单逐个相同（`make test` 里的 pytest 也跑它，改副本一个字节就红）；`--online` 对 registry 上发布的那一版，只在有网、有令牌的窗口里跑。它是工作区成员，不是 `exclude`：黄金向量、clippy 与 `cargo fmt --check` 都在本仓跑。
逐算子设备层（`crates/eager`）与假后端读 kernel 的参数说明、编实参、核发射前提都用它（路径依赖，`docc-kabi.workspace = true`，
路径只在根清单写一处）；根清单的 `[patch.calculet]` 让别的包经 registry 要的同名包也落到这份副本，依赖图里只有一个 `docc-kabi`。
`tests/test_rt_build.py` 守着这几处。

## 环境准备、构建与测试

Linux x86 与 macOS 上都能编译、跑测试（测试用假设备，不要板子）；经 dort 接真设备的后端只在 Linux x86 上编，
接 NPU 板卡也只能在 Linux x86 上。要 Python 3.10 及以上，与
`rust-toolchain.toml` 钉的 Rust 工具链（用 [rustup](https://rustup.rs) 装）；Rust 依赖里有内网的包，新机器
第一次要带凭据联网取一次，做法见 [CONTRIBUTING.md](CONTRIBUTING.md)。

```bash
make venv     # 首次：建 .venv、装开发依赖（constraints.txt 锁版本）、编 Rust 扩展
make ext      # 改了 Rust 源码后重编扩展（make test、make check 会先自动做）
make fmt      # 格式化：ruff format、clang-format、cargo fmt
make check    # 改动后必跑：test + lint + typecheck + rust-test + rust-lint
make push-ready   # 推送前才跑：dort 钉上游 main 的提交，开发期间临时钉到本机克隆的要换回去，来源还是本机路径就失败（不在 make check 里）
```

## 许可与文档

许可见 [LICENSE](LICENSE)。设计与计划文档不在仓里。
