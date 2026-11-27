"""crates/backend-dort/src/lib.rs 里写的离线 vendor 做法，照着做走得通：文档里那段规范化脚本真跑一遍。

为什么要有：dort 与 libdope 的依赖换到 calculet 注册表之后，libdope 0.3.5 发布的 `.crate` 自带的清单里，
`libdope-macros` 依赖的 `registry-index` 还写着旧站的索引。`cargo vendor` 出的目录是「目录源」，cargo 直接读
那份清单，于是去旧站的索引找 libdope-macros——源替换里没有它、锁里记的又是 calculet——
`--locked --offline` 下报 `no matching package named libdope-macros`；给旧站索引再补一段源替换也不行
（`--locked` 报 `cannot update the lock file`）。所以出包之后要多做一步：把清单里的旧索引串改成 calculet 的，
并把同目录 `.cargo-checksum.json` 里 `Cargo.toml` 的哈希换成改后文件的 sha256。crate 文档的「离线 vendor」一节
把这一步写成一段 python 脚本。

这里把那段脚本从文档里原样取出来，在一棵造出来的 vendor 目录上真跑一遍：文档与脚本不会各写各的，文档里的脚本
也不会悄悄坏掉（上一次文档就是照着做走不通）。整个 `cargo vendor` 加 `cargo metadata --locked --offline` 的
端到端做法要读 cargo 缓存里的包，不进日常检查；改这一节时手动照文档做一遍。
"""

import hashlib
import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIB = ROOT / "crates" / "backend-dort" / "src" / "lib.rs"

# libdope 0.3.5 发布的清单里，libdope-macros 依赖的 registry-index 写的就是这一串（旧站的索引）。
STALE_INDEX = "sparse+http://gitea/api/packages/dopamine/cargo/"


def crate_doc() -> list[str]:
    """lib.rs 的 crate 文档：`//!` 开头的行，去掉前缀与前缀后的一个空格（缩进原样留着）。"""
    lines = LIB.read_text(encoding="utf-8").splitlines()
    return [line.removeprefix("//!").removeprefix(" ") for line in lines if line.startswith("//!")]


def normalization_script() -> str:
    """文档里规范化那一段：`python3 -I - <vendor 目录> <<'PY'` 那一行之后、单独一行 `PY` 之前的脚本。"""
    doc = crate_doc()
    starts = [i for i, line in enumerate(doc) if line.startswith("python3 -I -") and line.endswith("<<'PY'")]
    assert len(starts) == 1, (
        "crate 文档的「离线 vendor」一节里要恰有一段规范化脚本："
        "`python3 -I - <vendor 目录> <<'PY'` 那一行、脚本、单独一行 `PY`"
    )
    assert "PY" in doc[starts[0] + 1 :], "规范化脚本没有以单独一行 `PY` 收尾"
    return "\n".join(doc[starts[0] + 1 : doc.index("PY", starts[0] + 1)]) + "\n"


def calculet_index() -> str:
    """`.cargo/config.toml` 里 calculet 注册表的索引串：锁里记的 source 就是它。"""
    config = (ROOT / ".cargo" / "config.toml").read_text(encoding="utf-8")
    found = re.search(
        r'^\[registries\.calculet\]\s*\n(?:[^\[]*\n)?index\s*=\s*"([^"]+)"', config, re.MULTILINE
    )
    assert found, ".cargo/config.toml 里读不到 [registries.calculet] 的 index"
    return found[1]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def manifest(name: str, *, macros_index: str | None) -> str:
    text = f'[package]\nname = "{name}"\nversion = "0.3.5"\n\n[dependencies.paste]\nversion = "1"\n'
    if macros_index:
        text += f'\n[dependencies.libdope-macros]\nversion = "=0.3.5"\nregistry-index = "{macros_index}"\n'
    return text


def build_vendor(vendor: pathlib.Path, crates: dict[str, str]) -> None:
    """按 cargo vendor 的样子造 vendor 目录：每个包一个子目录，有清单、一份源码与紧凑 JSON 的校验和文件。"""
    for directory, text in crates.items():
        crate = vendor / directory
        (crate / "src").mkdir(parents=True)
        (crate / "Cargo.toml").write_text(text, encoding="utf-8")
        source = f"// {directory}\n"
        (crate / "src" / "lib.rs").write_text(source, encoding="utf-8")
        checksums = {
            "$comment": "只防意外改动，不是安全机制。",
            "files": {"Cargo.toml": sha256(text), "src/lib.rs": sha256(source)},
            "package": sha256(f"package {directory}"),
        }
        (crate / ".cargo-checksum.json").write_text(
            json.dumps(checksums, separators=(",", ":")), encoding="utf-8"
        )


def snapshot(vendor: pathlib.Path) -> dict[str, bytes]:
    return {str(p.relative_to(vendor)): p.read_bytes() for p in sorted(vendor.rglob("*")) if p.is_file()}


def run_script(vendor: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-", str(vendor)],
        input=normalization_script(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


@pytest.mark.parametrize("stale_directory", ["libdope", "libdope-0.3.5"])
def test_the_documented_step_points_the_stale_index_at_calculet_and_keeps_the_checksums_consistent(
    tmp_path, stale_directory
):
    # 目录名两种写法都认：缺省是 libdope，`cargo vendor --versioned-dirs` 是 libdope-0.3.5。
    new_index = calculet_index()
    vendor = tmp_path / "vendor"
    build_vendor(
        vendor,
        {
            stale_directory: manifest("libdope", macros_index=STALE_INDEX),
            "calbin": manifest("calbin", macros_index=new_index),
            "paste": manifest("paste", macros_index=None),
        },
    )
    before = snapshot(vendor)
    done = run_script(vendor)
    assert done.returncode == 0, done.stdout + done.stderr
    after = snapshot(vendor)
    # 只动这一个包的清单与它的校验和文件；别的包一个字节不动。
    changed = {path for path in after if after[path] != before[path]}
    assert changed == {f"{stale_directory}/Cargo.toml", f"{stale_directory}/.cargo-checksum.json"}, changed
    fixed = after[f"{stale_directory}/Cargo.toml"].decode("utf-8")
    assert STALE_INDEX not in fixed
    assert f'registry-index = "{new_index}"' in fixed
    assert fixed == before[f"{stale_directory}/Cargo.toml"].decode("utf-8").replace(STALE_INDEX, new_index), (
        "清单里除了那一串索引，别处一字不许动"
    )
    # 校验和文件：Cargo.toml 的哈希换成改后文件的；别的项（别的文件的哈希、包本身的校验和、说明）原样。
    old_sums = json.loads(before[f"{stale_directory}/.cargo-checksum.json"])
    new_sums = json.loads(after[f"{stale_directory}/.cargo-checksum.json"])
    assert new_sums["files"]["Cargo.toml"] == sha256(fixed)
    assert new_sums["files"]["Cargo.toml"] != old_sums["files"]["Cargo.toml"]
    assert {**new_sums, "files": {**new_sums["files"], "Cargo.toml": ""}} == {
        **old_sums,
        "files": {**old_sums["files"], "Cargo.toml": ""},
    }, "校验和文件里除了 Cargo.toml 那一项，别处原样（含包本身的 package 校验和，它仍要与 Cargo.lock 一致）"
    assert after[f"{stale_directory}/.cargo-checksum.json"].decode("utf-8") == json.dumps(
        new_sums, separators=(",", ":")
    ), "仍写成紧凑的 JSON（cargo vendor 就是这样写的）"
    assert "改了 libdope" in done.stdout, "要说一声改了哪个包"
    assert "改了 1 个包" in done.stdout and "calbin" not in done.stdout and "paste" not in done.stdout, (
        "只数、只提真改了的包：没动的包不能算进去"
    )


def test_the_documented_step_is_idempotent_and_leaves_a_vendor_without_the_stale_index_alone(tmp_path):
    new_index = calculet_index()
    clean = tmp_path / "clean"
    build_vendor(
        clean,
        {
            "libdope": manifest("libdope", macros_index=new_index),
            "paste": manifest("paste", macros_index=None),
        },
    )
    before = snapshot(clean)
    done = run_script(clean)
    assert done.returncode == 0 and snapshot(clean) == before, done.stdout + done.stderr
    assert "改了 0 个包" in done.stdout and "改了 libdope" not in done.stdout, "没有要改的就明说一个也没改"

    stale = tmp_path / "stale"
    build_vendor(stale, {"libdope": manifest("libdope", macros_index=STALE_INDEX)})
    assert run_script(stale).returncode == 0
    once = snapshot(stale)
    again = run_script(stale)
    assert again.returncode == 0
    assert snapshot(stale) == once, "再跑一遍不该再动任何文件"
    assert "改了 0 个包" in again.stdout, "再跑一遍也要明说一个也没改"


def test_the_step_in_the_docs_writes_the_index_cargo_config_declares_everywhere():
    # 文档里写 calculet 索引串的每一处（源替换的模板、规范化脚本里的新索引）都与 .cargo/config.toml 里声明的
    # 是同一串：锁里记的 source 就是它，写成别的形式 `--locked` 对不上。旧站的索引串没有 calculet 字样，
    # 不在这里。
    found = set(re.findall(r'sparse\+http://[^\s"`\']*calculet[^\s"`\']*', LIB.read_text(encoding="utf-8")))
    assert found == {calculet_index()}, found


def test_the_crate_docs_say_why_the_step_is_needed_and_how_to_check_it_worked():
    text = "\n".join(crate_doc())
    for needle in (
        "registry-index",
        "libdope-macros",
        ".cargo-checksum.json",
        "no matching package named",
        "require-rust-deps",
    ):
        assert needle in text, f"crate 文档的「离线 vendor」一节要写到「{needle}」"
