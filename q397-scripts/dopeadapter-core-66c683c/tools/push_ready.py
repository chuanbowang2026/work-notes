#!/usr/bin/env python3
"""推送前才要满足的检查（`make push-ready`），不在 `make check` 里。

为什么单独成一项：dort 钉上游 main 的提交，开发期间可以临时钉到本机的一个克隆（根 `Cargo.toml` 里的 `file://`
路径加提交号）作过渡来源，别的机器解析不了，所以不能推送。可它不该让 main 的日常检查变红：开发里它可以是
这个样子。所以这一项只在推送前手动跑，来源还是本机路径就失败，并点名要换回上游地址。

核两处：
  - 根 `Cargo.toml` 里 dort 的声明：git 地址是本机路径（`file://`、绝对路径、`./` `../` 或 `~` 开头），
    或写成 path 依赖；读不到 dort 的声明也不放行（核不了，换了写法要先改这个检查）；
  - `Cargo.lock` 里来源在本机路径的包（dort 自己，与同一个仓里的 dort-batch-plan）：锁记的是清单的结果，清单
    换回了上游而锁没跟着换，推出去的锁里仍是本机路径。

用法：
    python3 tools/push_ready.py    过了退出码 0；没过列出每一项、退出码 1；
                                   读不到 Cargo.toml 或 Cargo.lock 退出码 2

只用标准库、不依赖仓里别的东西，不要求 venv（Makefile 直接 `python3` 跑它）。`dort_declaration` 与
`dort_lock_source` 也是 `tests/test_rt_build.py` 里钉 dort 的守护用的读法，只在这里写一份。
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

# 上游 dort 仓的地址：提示里点名要换回哪里，守护测试里认「换回上游地址」也认它；
# 检查本身只看「是不是本机路径」。
UPSTREAM_DORT = "http://gitea.dopamine/calculet/dort.git"

USAGE = "用法：python3 tools/push_ready.py（不带参数，在仓根的 Cargo.toml 与 Cargo.lock 上核）"


def dort_declaration(manifest: str) -> dict[str, str]:
    """根清单里 `dort = { … }` 那一行的各个字符串键（git、rev、branch、tag ……）；没有这一行就是空表。"""
    uncommented = re.sub(r"#.*", "", manifest)
    found = re.search(r"^dort\s*=\s*\{(?P<body>[^}]*)\}", uncommented, re.MULTILINE)
    return dict(re.findall(r'([\w-]+)\s*=\s*"([^"]*)"', found["body"])) if found else {}


def dort_lock_source(lock: str) -> str | None:
    """锁文件里 dort 那一项的来源；没有这一项、有好几项或没写来源时是 None。"""
    blocks = [
        block
        for block in re.split(r"^\[\[package\]\]\n", lock, flags=re.MULTILINE)
        if re.search(r'^name = "dort"$', block, re.MULTILINE)
    ]
    found = re.search(r'^source = "([^"]*)"$', blocks[0], re.MULTILINE) if len(blocks) == 1 else None
    return found[1] if found else None


def is_local_address(address: str) -> bool:
    """git 地址是不是本机路径：`file://`、绝对路径、`./` 或 `../` 开头的相对路径、`~` 开头。

    http(s)、ssh、git 协议与 scp 式的 `主机:路径` 都是远端。
    """
    return address.startswith(("file://", "/", "./", "../", "~"))


def local_lock_packages(lock: str) -> list[str]:
    """锁文件里来源在本机路径的包名，按出现次序。

    来源写成 `git+地址?rev=…#…`、`registry+地址` 一类：剥掉前缀与尾巴再看地址。
    """
    names: list[str] = []
    for block in re.split(r"^\[\[package\]\]\n", lock, flags=re.MULTILINE)[1:]:
        name = re.search(r'^name = "([^"]*)"$', block, re.MULTILINE)
        source = re.search(r'^source = "([^"]*)"$', block, re.MULTILINE)
        if name and source:
            address = source[1].partition("+")[2].split("?")[0].split("#")[0]
            if is_local_address(address):
                names.append(name[1])
    return names


def problems(manifest: str, lock: str) -> list[str]:
    """推送前不合规矩的地方，一条一句人话；空表示可以推。"""
    found: list[str] = []
    declared = dort_declaration(manifest)
    if not declared:
        found.append(
            "Cargo.toml：没读到 `dort = { … }` 那一行，核不了 dort 的来源"
            "（写法换了要先改 tools/push_ready.py，不能让它悄悄过）"
        )
    elif "path" in declared:
        found.append(f"Cargo.toml：dort 写成了 path 依赖（path = {declared['path']!r}），是本机路径")
    elif is_local_address(declared.get("git", "")):
        found.append(
            f"Cargo.toml：dort 的来源是本机路径 {declared['git']}"
            "（上游合入我方补丁之前的过渡来源，别的机器解析不了）"
        )
    local = local_lock_packages(lock)
    if local:
        found.append(f"Cargo.lock：来源在本机路径的包：{'、'.join(local)}")
    if found:
        found.append(
            f"要换回上游地址：把 Cargo.toml 里 dort 的 git 改成 {UPSTREAM_DORT}，rev 换成上游合入后的提交"
            "（40 位），再 `cargo update --workspace` 刷新锁（只该动 dort 的来源行），重跑 make check，"
            "然后再推送。"
        )
    return found


def main(argv: list[str], root: pathlib.Path = ROOT) -> int:
    if argv:
        print(USAGE, file=sys.stderr)
        return 2
    texts: dict[str, str] = {}
    for name in ("Cargo.toml", "Cargo.lock"):
        try:
            texts[name] = (root / name).read_text(encoding="utf-8")
        except OSError as error:
            print(f"推送前检查没法做：读不了 {name}（{error}）", file=sys.stderr)
            return 2
    found = problems(texts["Cargo.toml"], texts["Cargo.lock"])
    if found:
        print("推送前检查没过：", file=sys.stderr)
        for line in found:
            print(f"  - {line}", file=sys.stderr)
        return 1
    print("推送前检查通过：dort 的来源（Cargo.toml 与 Cargo.lock）不是本机路径")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
