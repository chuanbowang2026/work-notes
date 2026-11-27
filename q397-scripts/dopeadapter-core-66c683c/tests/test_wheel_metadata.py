"""轮子的元数据里不带构建机的本机路径：maturin 缺省给轮子写的 sbom 就带着，所以配置里关掉它。

maturin 1.x 打轮子时缺省按 cargo metadata 生成一份 CycloneDX 的 sbom，放在 `<dist-info>/sboms/` 里。
工作区里的各个 crate 是 path 依赖，sbom 里每一项的 `bom-ref` 就是
`path+file:///<构建机上仓的绝对路径>/crates/<crate>#…`，purl 里也有 `file://`：
本机路径跟着轮子一起发出去了（发到窗口机上，写进窗口记录）。这些路径是 cargo metadata 里的绝对路径，
maturin 不给去掉的开关，只能不生成：`pyproject.toml` 的 `[tool.maturin.sbom]` 把 `rust` 关掉。
dort 钉的提交不再靠读 sbom：核心自己报（`eager.build_info()`，tests/rt/test_build_info.py）。

真打一个轮子核「里面没有本机路径」在 tests/test_wheel_package.py（要 maturin 与 cargo）；
这里只核配置没被改回去，不需要工具链，哪台机器上都跑得了。
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def maturin_section(name: str) -> dict[str, str]:
    """pyproject.toml 里 `[tool.maturin.<name>]` 一节的键值（只认简单的 `键 = 值` 行，够用）。"""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(rf"^\[tool\.maturin\.{re.escape(name)}\]\n((?:(?!\[)[^\n]*\n?)*)", text, re.MULTILINE)
    assert match, f"pyproject.toml 里没有 [tool.maturin.{name}]"
    body = {}
    for line in match[1].splitlines():
        code = line.split("#", 1)[0].strip()
        if "=" in code:
            key, _, value = code.partition("=")
            body[key.strip()] = value.strip()
    return body


def test_the_rust_sbom_is_switched_off_because_it_carries_the_build_machines_paths():
    assert maturin_section("sbom").get("rust") == "false"


def test_nothing_in_the_repo_hands_maturin_an_sbom_to_include_by_other_means():
    for source in ("pyproject.toml", "Makefile"):
        assert "sbom-include" not in (ROOT / source).read_text(encoding="utf-8").replace(
            "sbom_include", "sbom-include"
        )
