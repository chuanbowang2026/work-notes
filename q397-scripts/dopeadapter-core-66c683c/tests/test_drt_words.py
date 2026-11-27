"""已知的 DeviceRT 版本字只有一个来源：判卷与探针工具共用 `tools/drt_words.py`，与壳里的 Rust 常量对着比。

两处各有一份是不得已（Python 工具要在板机上单独拷走、不带 Rust 源码）；除这两处之外，工具里不许再有第三份：
哪个工具自己抄一份，改固件约定时就会漏改，这条测试就是守这个的。
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.append(str(TOOLS))

import drt_words  # noqa: E402
import judge_eager_common as common  # noqa: E402
import probe_judge  # noqa: E402

DRT_RS = ROOT / "crates" / "backend-dort" / "src" / "rules" / "drt.rs"

#: 已知版本字集：2.1、3.0、3.1（固件不由我们换，板上是哪个就用哪个，版本字进证据）。
AGREED = (0x0201_0100, 0x0300_0100, 0x0301_0101)


def rust_words() -> tuple[int, ...]:
    source = DRT_RS.read_text(encoding="utf-8")
    declared = re.search(r"KNOWN_DRT_WORDS: \[u32; (\d+)\] = \[([^\]]*)\]", source)
    assert declared, "drt.rs 里找不到 KNOWN_DRT_WORDS 的声明"
    words = tuple(int(word.strip().replace("_", ""), 16) for word in declared[2].split(",") if word.strip())
    assert int(declared[1]) == len(words), "数组长度写的与元素个数不符"
    return words


def test_the_python_set_is_the_rust_set():
    assert set(drt_words.KNOWN_DRT_WORDS) == set(rust_words())
    assert len(set(drt_words.KNOWN_DRT_WORDS)) == len(drt_words.KNOWN_DRT_WORDS), "有重复的版本字"


def test_the_set_is_the_three_agreed_words():
    assert set(drt_words.KNOWN_DRT_WORDS) == set(AGREED)


def test_the_judges_use_the_one_source_not_their_own_copy():
    assert common.KNOWN_DRT_WORDS is drt_words.KNOWN_DRT_WORDS
    assert probe_judge.KNOWN_DRT_WORDS is drt_words.KNOWN_DRT_WORDS


def test_no_other_tool_defines_its_own_copy():
    offenders = []
    for path in sorted(TOOLS.glob("*.py")):
        if path.name == "drt_words.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
            if any(isinstance(t, ast.Name) and t.id == "KNOWN_DRT_WORDS" for t in targets) and isinstance(
                getattr(node, "value", None), ast.Tuple | ast.List | ast.Set
            ):
                offenders.append(path.name)
    assert not offenders, f"{offenders} 自己写了一份已知版本字：改成 `from drt_words import KNOWN_DRT_WORDS`"


@pytest.mark.parametrize(
    ("word", "text"),
    [(0x0201_0100, "rt 2.1 / ABI 1.0"), (0x0300_0100, "rt 3.0 / ABI 1.0"), (0x0301_0101, "rt 3.1 / ABI 1.1")],
)
def test_decoding_matches_the_rust_display(word, text):
    assert drt_words.decode(word) == text
    # 与壳里 `DrtVersion` 的 Display 同一个写法（rt 主.次 / ABI 主.次）
    assert 'write!(\n            f,\n            "rt {}.{} / ABI {}.{}"' in DRT_RS.read_text(encoding="utf-8")


def test_describe_says_whether_the_word_is_known():
    assert drt_words.describe(0x0201_0100) == "0x02010100（rt 2.1 / ABI 1.0，已知版本）"
    assert drt_words.describe(0x0302_0101) == "0x03020101（rt 3.2 / ABI 1.1，不在已知集合里）"
    assert drt_words.describe(None) == "读不到"
