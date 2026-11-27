"""轮子自报的 dort 钉的提交，测试这一侧怎么独立地算：读 Cargo.lock 里 dort 那一项。

不是测试文件，pytest 不收。
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEX40 = re.compile(r"[0-9a-f]{40}")


def locked_dort_commit() -> str:
    """Cargo.lock 里 dort 那一项 source 的提交（`#` 后面那 40 位），不靠被测的代码来读。"""
    lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    block = re.search(r'\[\[package\]\]\nname = "dort"\n(?:[^\[]*?)source = "([^"]+)"', lock)
    assert block, "Cargo.lock 里找不到 dort 这一项"
    match = re.search(r"#([0-9a-f]{40})$", block[1])
    assert match, block[1]
    return match[1]
