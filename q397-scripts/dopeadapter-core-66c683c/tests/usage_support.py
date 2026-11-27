"""脚本开头文档里的用法行：取出来、填上占位、原样跑一遍。

窗口计划会照抄脚本开头的用法行（判卷写成之后以脚本开头的说明为准）：用法行与命令行解析器对不上，窗内第一个
判卷关就 BLOCKED，演练不执行各关，查不出。所以测试把文档里的命令原样取出来，只把 `<占位>` 换成真东西、把
`[可选]` 里要的留下、不要的去掉，再跑；不是照着解析器另写一条命令。不是测试文件，pytest 不收。
"""

from __future__ import annotations

import re
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path


def usage_commands(doc: str) -> list[str]:
    """文档里「用法」之后第一个缩进代码块里的命令，一条一个字符串（续行并进上一条，行尾的反斜杠去掉）。

    命令行缩进 4 格；比它更深的行是上一条命令的续行。代码块到第一个不是 4 格缩进的行为止。
    """
    lines = doc.split("\n")
    start = next(i for i, line in enumerate(lines) if "用法" in line)
    body = lines[start + 1 :]
    while body and not body[0].strip():
        body = body[1:]
    commands: list[str] = []
    for line in body:
        if not line.startswith("    "):
            break
        text = line.strip().removesuffix("\\").strip()
        if line.startswith("        ") and commands:
            commands[-1] += " " + text
        else:
            commands.append(text)
    return commands


def usage_argv(
    command: str,
    fill: Mapping[str, object],
    keep: Mapping[str, str] | None = None,
    script: Path | None = None,
) -> list[str]:
    """把一条用法命令变成可跑的 argv。

    `fill`：占位（文档里写的样子，如 `<证据目录>`）换成什么；`keep`：`[可选]` 里要留下的，值是它换成的文字，
    没列的可选项去掉；`script`：命令里那个 `.py` 脚本换成哪一份（单拷到别处的副本）。
    解释器词（`python`、`python3`）换成当前解释器；`-I` 这样的开关原样留着，窗口里就是这么跑的。
    """
    keep = keep or {}

    def optional(match: re.Match[str]) -> str:
        return keep.get(match[0], "")

    text = re.sub(r"\[[^\]]*\]", optional, command)
    for key in sorted(fill, key=len, reverse=True):
        text = text.replace(key, shlex.quote(str(fill[key])))
    argv = shlex.split(text)
    leftover = [word for word in argv if re.search(r"<[^>]*>", word)]
    assert not leftover, f"用法行里还有没填的占位：{leftover}（{command!r}）"
    argv[0] = sys.executable
    if script is not None:
        index = next(i for i, word in enumerate(argv) if word.endswith(".py"))
        argv[index] = str(script)
    return argv
