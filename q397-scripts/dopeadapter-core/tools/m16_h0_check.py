#!/usr/bin/env python3
"""窗口前一天与预检关的核对（一期上板窗口）：不开设备、不碰板。

用法（窗口 venv 的解释器）::

    python tools/m16_h0_check.py wheel
    python tools/m16_h0_check.py env
    python tools/m16_h0_check.py images --manifest <清单文件>

一次一个核对、一个判定行：全过是 PASS，任何一项不合是 BLOCKED
`precondition`（没有发射任何东西；窗口开始之前预检就拒的不算故障，修好可直接重开）。
判定行之前逐项列出结果。

- `wheel`：上板用的是不带 `test-hooks` 的正式轮子。带钩子的构建里，扩展有 `_forge_state`、
  `_panic_for_test` 两个模块级函数，设备类上有一串 `_fake_*`（造故障、换版本字、登记参考闭包）：
  这些在正式轮子里一个也没有。有任何一个就拒——进程里的 Python 代码能毒化部署的锁、造出句柄，不能拿它上板。
  同时打出 `dopeadapter` 的位置与版本。
- `env`：环境里没有 `DORT_BOARD_LOCK`（板锁只走显式的绝对路径参数；环境里残留的值会无声地造出一把不排他的
  私有锁）、操作者的 shell 里没有 `DOPEADAPTER_BOARD_WINDOW`（窗口脚本只给开设备的关注入它）。
- `images`：清单里列的文件（镜像包、探针包、参照、缓存里要在的东西）逐个核 sha256；
  清单里列的产物包用 `kabi_bundle` 读一遍（ELF、记录 v2、kabi.json 互相核过），
  再核 `kernel_id` 与两核 ELF 的 FNV-1a 哈希等于清单窗前记下的。缓存预热的核对就是把预热过的缓存文件列进
  `files`：缓存未命中算前置不合，不在窗口里编。

（原来还有一个 `captable` 核对：能力表不再维护、核心也没有 `eager.captable()` 了，这个核对已去掉；
旧清单里的 `captable` 段读到忽略。）

清单是 JSON（随窗口计划钉 sha256，窗内不改）::

    {"root": ".", "files": {"refs/n5000.in0": "<sha256>"},
     "bundles": {"bundles/s2a": {"kernel_id": "0x1f3a9c07", "elf_hash": "0x… 0x…"}}}

`root` 缺省是清单所在的目录；`files`、`bundles` 里的路径相对它。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kabi_bundle  # noqa: E402
from dopeadapter import window_kit  # noqa: E402

Outcome = tuple[str, str, str]
HOOK_FUNCTIONS = ("_forge_state", "_panic_for_test")
SHELL_VARS = {
    "DORT_BOARD_LOCK": "板锁只走显式的绝对路径参数；环境里残留的值会无声地造出一把不排他的私有锁",
    "DOPEADAPTER_BOARD_WINDOW": "窗口脚本只给开设备的关注入它，操作者的 shell 里不能有",
}
LIMIT = 6


def hook_names(rt: Any) -> list[str]:
    """扩展里的测试钩子：模块级的两个函数，加设备类上以 `_fake` 开头的方法。正式轮子里一个也没有。"""
    found = [name for name in HOOK_FUNCTIONS if hasattr(rt, name)]
    device = getattr(rt, "EagerDevice", None)
    found += sorted(name for name in dir(device) if name.startswith("_fake")) if device is not None else []
    return found


def _finish(lines: list[str], problems: list[str], what: str) -> Outcome:
    for line in lines:
        print(line)
    if problems:
        shown = "；".join(problems[:LIMIT]) + (
            f"……（共 {len(problems)} 处）" if len(problems) > LIMIT else ""
        )
        return "BLOCKED", "precondition", f"{what}不合：{shown}"
    return "PASS", "ok", f"{what}：全部对上"


def check_wheel(rt: Any | None = None) -> Outcome:
    if rt is None:
        from dopeadapter import (
            _rt as rt,
        )  # 扩展编出来了才有；没有就是窗口 venv 没装好（BLOCKED script_error）
    import dopeadapter

    hooks = hook_names(rt)
    where = getattr(dopeadapter, "__file__", "未知")
    lines = [f"dopeadapter：{where}（{getattr(dopeadapter, '__version__', '版本未知')}）"]
    lines.append("测试钩子：" + ("、".join(hooks) if hooks else "没有（正式的轮子）"))
    problems = (
        [f"扩展带着测试钩子 {'、'.join(hooks)}：这是开发构建（make ext、test-hooks 特性），不是正式的轮子"]
        if hooks
        else []
    )
    return _finish(lines, problems, "正式轮子")


def check_env(environ: Mapping[str, str] | None = None) -> Outcome:
    environ = os.environ if environ is None else environ
    lines, problems = [], []
    for name, why in SHELL_VARS.items():
        if name in environ:
            lines.append(f"{name}：设了（{why}）")
            problems.append(f"环境里有 {name}")
        else:
            lines.append(f"{name}：没设")
    return _finish(lines, problems, "环境")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest(path: Path) -> tuple[dict[str, Any], Path]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(_usage_error(f"读不了清单 {path.name}：{error}")) from error
    return data, (path.parent / data.get("root", ".")).resolve()


def _usage_error(why: str) -> int:
    window_kit.finish("BLOCKED", "precondition", why)


def check_images(manifest: dict[str, Any], root: Path) -> Outcome:
    lines, problems = [], []
    for name, want in sorted(manifest.get("files", {}).items()):
        path = root / name
        if not path.is_file():
            problems.append(f"{name} 不在")
            lines.append(f"文件 {name}：缺")
            continue
        got = sha256_of(path)
        lines.append(f"文件 {name}：{'对' if got == want else '不同'}（{got[:16]}…）")
        if got != want:
            problems.append(f"{name} 的 sha256 是 {got[:16]}…，窗前记下的是 {want[:16]}…")
    for name, want in sorted(manifest.get("bundles", {}).items()):
        try:
            bundle = kabi_bundle.load_bundle(root / name)
        except kabi_bundle.BundleError as error:
            lines.append(f"产物包 {name}：读不通")
            problems.append(f"产物包 {name}：{error}")
            continue
        got_hash = f"0x{bundle.elf_hashes[0]:x} 0x{bundle.elf_hashes[1]:x}"
        same = bundle.kernel_id == int(want["kernel_id"], 16) and got_hash == want["elf_hash"].lower()
        mine = f"kernel_id 0x{bundle.kernel_id:x}，ELF 哈希 {got_hash}"
        lines.append(f"产物包 {name}：{mine}（{'与窗前记下的相同' if same else '不同'}）")
        if not same:
            recorded = f"kernel_id {want['kernel_id']}，ELF 哈希 {want['elf_hash']}"
            problems.append(f"产物包 {name} 的 {mine}，窗前记下的是 {recorded}")
    if not manifest.get("files") and not manifest.get("bundles"):
        problems.append("清单里没有 files 也没有 bundles：什么也没核")
    return _finish(lines, problems, "镜像包与参照")


def main(argv: Sequence[str] | None = None) -> Outcome:
    parser = argparse.ArgumentParser(
        prog="m16_h0_check.py", allow_abbrev=False, description="预检关的核对；末行是判定行。"
    )
    parser.add_argument("check", choices=("wheel", "env", "images"))
    parser.add_argument("--manifest", help="清单文件（images 要）")
    args = parser.parse_args(argv)
    if args.check == "wheel":
        return check_wheel()
    if args.check == "env":
        return check_env()
    if not args.manifest:
        return "BLOCKED", "precondition", f"{args.check} 要给 --manifest"
    manifest, root = _manifest(Path(args.manifest))
    return check_images(manifest, root)


if __name__ == "__main__":
    window_kit.run(lambda: main(sys.argv[1:]))
