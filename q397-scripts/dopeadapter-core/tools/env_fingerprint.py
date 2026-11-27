#!/usr/bin/env python3
"""版本指纹：把这套环境里会左右结果的版本与哈希打成固定形状的文字，每个上板关口与离线关口都记它的输出。

为什么要有这个：同一份判据脚本先在假后端上走通、再上板，两边跑的若是不同的 torch、Triton、核心提交或编译
工具，绿了也说明不了什么；出了事也要能回头看当时到底是哪一套。指纹把「跑的是哪套东西」落进证据，开窗前能
与上一次逐行对。整模型窗口另有一份指纹（提交、未提交改动、wheel 与依赖的校验和、框架版本、环境变量）；
这一份管逐算子路线用到的东西。

输出：每行一个字段，`字段=值`，次序固定。缺哪样，值就是 `absent`，不猜、不补默认值。字段：

  python、python.prefix       解释器的版本，与它所在环境的根目录（sys.prefix，venv 的根；用 python 还是
                              python3 起都一样，关口之间才对得上）
  torch、triton               装包元数据里的版本；不 import 它们（import 会触发自动加载的后端，也慢）
  dopeadapter                 装的是哪个提交。按提交装（`pip install 'dopeadapter @ git+…@<提交>'`）时，
                              装包记录（PEP 610 的 direct_url.json）里有；可编辑安装取检出处的 HEAD，已跟踪
                              的文件有未提交改动时加 `+dirty`；记录里读不出提交的（部署用的本地轮子就是），
                              取核心自己报的 `eager.build_info()["core_commit"]`（编扩展时仓的提交，40 位
                              小写十六进制；不开设备）；都读不出打 absent
  dopeadapter.source          上一行从哪里来：`install-record`（装包记录）、`editable-checkout`（可编辑安装的
                              检出）、`core-build-info`（核心自报）；读不出时是 `absent：<原因>`，原因写明
                              装包记录与核心自报各自为什么读不出（与 triton-dope 的 `dort.pin.source` 同做法）
  libdocc.sha256、calt.sha256 环境变量 DOCC_LIB、CALT_LIB 指的动态库文件（libdocc、calt 薄封装）的 sha256
  rustc、cargo                PATH 里找到的那一份的 `--version` 首行，是从当前目录看到的：rustup 的代理读当前
                              目录的 rust-toolchain.toml，所以在仓根跑，记的就是这个检出钉的那一版
  DOPE_EAGER 等               DOPE_* 与 TORCH_DOPE_* 环境变量：已知的八个各占一行，别的带这两个前缀的按名字
                              排序跟在后面；不带这两个前缀的一概不看

不打印任何令牌或口令：名字里带 TOKEN、KEY、PASSWORD 这类词，或值长得像凭据（令牌的常见前缀、`Bearer …`、
内嵌口令的 URL、一长串不透明字符）的变量，值一律打 `<redacted>`，宁可多遮。

只用标准库，也不依赖仓里别的东西，所以隔离模式就能跑：`python3 -I tools/env_fingerprint.py`。退出码恒为 0：
指纹只陈述事实，要不要拦由读它的人或脚本定。
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.parse
from collections.abc import Mapping

ABSENT = "absent"
REDACTED = "<redacted>"

#: 已知的八个环境变量：没设也占一行（值 absent）。
KNOWN_ENV = (
    "DOPE_EAGER",
    "TORCH_DOPE_BACKEND",
    "TORCH_DOPE_BOARD",
    "TORCH_DOPE_BOARD_LOCK",
    "TORCH_DOPE_JOURNAL",
    "TORCH_DOPE_POOL_BYTES",
    "TORCH_DOPE_WAIT_S",
    "TORCH_DOPE_FALLBACK",
)
ENV_PREFIXES = ("DOPE_", "TORCH_DOPE_")

# ---- 遮值：名字或值的形状像凭据，就不打值 ----

_SECRET_NAME = re.compile(r"TOKEN|SECRET|PASS|CREDENTIAL|PRIVATE|AUTH|COOKIE|BEARER|SESSION|KEY|PWD")
_SECRET_VALUES = (
    re.compile(r"(?i:bearer|basic|token)\s+\S{8,}"),  # 授权头的写法
    re.compile(r"://[^/\s@]+@"),  # URL 里内嵌的用户名或口令
    re.compile(  # 常见令牌的前缀
        r"(?<![A-Za-z0-9])(?:gh[pousr]_|github_pat_|gl[a-z]{2,4}-|xox[abprs]-|sk-|hf_|AKIA|AIza)[A-Za-z0-9_\-]{8,}"
    ),
    re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWT
    re.compile(r"-----BEGIN"),
)
_OPAQUE = re.compile(r"[A-Za-z0-9+/=_\-]{32,}")
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _oneline(text: str) -> str:
    """控制字符（含换行）转成 \\xNN：一个字段永远只占一行。"""
    return _CONTROL.sub(lambda match: f"\\x{ord(match.group()):02x}", text)


def _looks_secret(name: str, value: str) -> bool:
    if _SECRET_NAME.search(name.upper()):
        return True
    if any(pattern.search(value) for pattern in _SECRET_VALUES):
        return True
    # 一长串不透明的字符：路径（以 / ~ . 开头）不算，要有字母也要有数字
    opaque = _OPAQUE.fullmatch(value) and not value.startswith(("/", "~", "."))
    return bool(opaque and any(c.isalpha() for c in value) and any(c.isdigit() for c in value))


def env_rows(environ: Mapping[str, str]) -> list[tuple[str, str]]:
    """DOPE_* 与 TORCH_DOPE_* 环境变量：已知的八个先按固定次序，别的带前缀的按名字排序跟在后面。"""
    extra = sorted(name for name in environ if name.startswith(ENV_PREFIXES) and name not in KNOWN_ENV)
    rows = []
    for name in (*KNOWN_ENV, *extra):
        value = environ.get(name)
        if value is None:
            rows.append((name, ABSENT))
        else:
            rows.append((name, REDACTED if _looks_secret(name, value) else _oneline(value)))
    return rows


# ---- 各字段怎么取 ----


def package_version(name: str) -> str:
    """装包元数据里的版本；没装打 absent。不 import 那个包。"""
    try:
        return importlib.metadata.version(name) or ABSENT
    except importlib.metadata.PackageNotFoundError:
        return ABSENT


def _run(argv: list[str], environ: Mapping[str, str]) -> str | None:
    """跑一条只读命令，成功返回 stdout 去掉首尾空白的结果；找不到、跑不通、超时都返回 None。

    读指纹不许有副作用：rustup 的代理遇到「当前目录钉住的工具链没装」会联网自动装，所以子进程环境里
    把 RUSTUP_AUTO_INSTALL 定成 0（没装就报没装，打 absent）。
    """
    exe = shutil.which(argv[0], path=environ.get("PATH", ""))  # 只按 PATH 找：没有 PATH 就是找不到
    if exe is None:
        return None
    child_env = {**environ, "RUSTUP_AUTO_INSTALL": "0"}
    try:
        done = subprocess.run(
            [exe, *argv[1:]],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
            env=child_env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def tool_version(name: str, environ: Mapping[str, str]) -> str:
    """`<name> --version` 的首行；找不到或跑不通打 absent。"""
    out = _run([name, "--version"], environ)
    first = out.splitlines()[0].strip() if out else ""
    return _oneline(first) or ABSENT


def library_sha256(variable: str, environ: Mapping[str, str]) -> str:
    """环境变量 variable 指的文件的 sha256；没设、文件不在或读不了打 absent。"""
    path = environ.get(variable)
    if not path:
        return ABSENT
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return ABSENT
    return digest.hexdigest()


def _checkout_commit(url: str, environ: Mapping[str, str]) -> str:
    """可编辑安装指向的检出：HEAD 提交号，已跟踪的文件有未提交改动加 +dirty；取不到打 absent。"""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        return ABSENT
    # core.fsmonitor 关掉：`git status` 会执行检出自己配置的这个钩子，指纹只读检出，不替别人的配置跑命令
    git = [
        "git",
        "-c",
        "core.fsmonitor=false",
        "--no-optional-locks",
        "-C",
        urllib.parse.unquote(parsed.path),
    ]
    head = _run([*git, "rev-parse", "HEAD"], environ)
    changed = _run([*git, "status", "--porcelain", "--untracked-files=no"], environ)
    if head is None or changed is None or not _COMMIT.fullmatch(head):
        return ABSENT
    return head + ("+dirty" if changed else "")


def _core_commit() -> tuple[str | None, str]:
    """核心自己报的提交：`eager.build_info()["core_commit"]`，不开设备；读不出回（None，原因）。

    只收 40 位小写十六进制的字符串；没装核心、核心太老（门面没有 `build_info`）、函数抛错、回的不是字典、
    没有这一项、值是 `None`（没有 git 的构建树编的）、格式不对，都是读不出。
    """
    try:
        module = importlib.import_module("dopeadapter.eager")
    except Exception as error:  # noqa: BLE001 - 指纹只陈述事实：什么毛病都只当读不出，写明原因
        return None, f"导入核心的门面 dopeadapter.eager 失败（{type(error).__name__}）"
    function = getattr(module, "build_info", None)
    if not callable(function):
        return None, "核心太老：门面没有 build_info（要换带这个函数的构建）"
    try:
        info = function()
    except Exception as error:  # noqa: BLE001
        return None, f"build_info() 抛了 {type(error).__name__}"
    if not isinstance(info, dict):
        return None, "build_info() 回的不是字典"
    commit = info.get("core_commit")
    if isinstance(commit, str) and _COMMIT.fullmatch(commit):
        return commit, ""
    return None, "build_info() 的 core_commit 不是 40 位小写十六进制（没有 git 的构建树编的读不到是 None）"


def _record_commit(environ: Mapping[str, str]) -> tuple[str, str]:
    """装包记录（PEP 610）里的提交与来源；读不出是（absent，原因）。"""
    try:
        text = importlib.metadata.distribution("dopeadapter").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return ABSENT, "没有 dopeadapter 的装包元数据"
    try:
        record = json.loads(text) if text else None
    except ValueError:
        return ABSENT, "direct_url.json 不是 JSON"
    if not isinstance(record, dict):
        return ABSENT, "装包记录里没有 direct_url.json（不是按提交装的）"
    vcs = record.get("vcs_info")
    if isinstance(vcs, dict):
        commit = vcs.get("commit_id")
        if isinstance(commit, str) and _COMMIT.fullmatch(commit):
            return commit, "install-record"
        return ABSENT, "装包记录里的 commit_id 不像提交号"
    # 可编辑安装才说得上「装的就是检出处现在的样子」；非可编辑的本地目录装的是当时的拷贝，不取 HEAD
    info = record.get("dir_info")
    if isinstance(info, dict) and info.get("editable") is True:
        commit = _checkout_commit(str(record.get("url", "")), environ)
        return (commit, "editable-checkout") if commit != ABSENT else (ABSENT, "可编辑安装的检出读不出 HEAD")
    return ABSENT, "装包记录里没有提交（本地文件或目录装的，不记提交）"


def dopeadapter_commit_and_source(environ: Mapping[str, str]) -> tuple[str, str]:
    """装的 dopeadapter 是哪个提交，与这个值的来源。

    先看装包记录（按提交装的、可编辑安装），读不出再取核心自己报的（部署用的本地轮子靠它）；
    都读不出是（absent，`absent：<记录的原因>；<核心的原因>`）。记录里有的以记录为准，不去问核心。
    """
    commit, source = _record_commit(environ)
    if commit != ABSENT:
        return commit, source
    reported, why = _core_commit()
    if reported is not None:
        return reported, "core-build-info"
    return ABSENT, f"{ABSENT}：{source}；{why}"


def dopeadapter_commit(environ: Mapping[str, str]) -> str:
    """装的 dopeadapter 是哪个提交（来源见 `dopeadapter_commit_and_source`）；读不出就是 absent。"""
    return dopeadapter_commit_and_source(environ)[0]


def collect(environ: Mapping[str, str]) -> list[tuple[str, str]]:
    """全部字段，按输出的次序。"""
    return [
        ("python", platform.python_version()),
        # sys.prefix 在 venv 里要经 site 处理才指向 venv 的根（python -S 起则是基础安装）；-I 不影响它
        ("python.prefix", _oneline(sys.prefix) or ABSENT),
        ("torch", package_version("torch")),
        ("triton", package_version("triton")),
        *zip(("dopeadapter", "dopeadapter.source"), dopeadapter_commit_and_source(environ), strict=True),
        ("libdocc.sha256", library_sha256("DOCC_LIB", environ)),
        ("calt.sha256", library_sha256("CALT_LIB", environ)),
        ("rustc", tool_version("rustc", environ)),
        ("cargo", tool_version("cargo", environ)),
        *env_rows(environ),
    ]


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__, file=sys.stderr)
        return 2
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")  # 输出编码装不下的字符转义，不让指纹因路径崩掉
    print("\n".join(f"{name}={value}" for name, value in collect(os.environ)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
