#!/usr/bin/env python3
"""`third_party/docc-kabi` 的同步与核对：副本是 docc-kabi 已发布的 `.crate` 的内容，逐字，不手改。

为什么有这份副本：KABI（docc 编出的 kernel 怎么收参数）的正本是 docc 仓的 `docc-kabi`。逐算子设备层要读 note、
编实参，可核心不碰私有 registry、macOS 离线要能编，所以把发布的 `.crate` 解开放进仓里当工作区成员：它的黄金
向量与 lint 都在本仓跑。副本只许从 `.crate` 重做，不许手改；要改去 docc 仓，发新版之后用这个工具重做。

副本的内容：`.crate` 解开后去掉 cargo 打包时生成的三个文件（`.cargo_vcs_info.json`、`Cargo.toml.orig`、
`Cargo.lock`），其余原样。前两个只是打包的记录，第三个在工作区里没有意义（成员用根上的锁）。

用法：
    python3 tools/vendor_kabi.py <docc-kabi-x.y.z.crate>
        从这个 .crate 重做副本与清单。幂等：再跑一遍什么也不变（没变的文件连修改时间都不动）。
    python3 tools/vendor_kabi.py --check
        离线：副本的每个文件与清单 `tests/data/eager/docc-kabi.sha256` 逐个对上，
        多一个、少一个、改一个字节都不过。
    python3 tools/vendor_kabi.py --online [--index <索引地址>] [--save <文件>]
        联网：registry 上发布的那一版与副本逐个对上。只在有网的窗口里跑：索引与下载要 calculet 的令牌，
        令牌只经环境变量 CARGO_REGISTRIES_CALCULET_TOKEN（值写成 `Bearer <令牌>`），不进任何文件、不打印。
        `--save` 把下载的 .crate 存下来，接着用它重做副本。

输出首行是判定，后面是细节，退出码对应：
    PASS（0）    核过了，一致
    FAIL（1）    核过了，不一致
    BLOCKED（2） 没法核：读不了、不是合规的 .crate、联网不成、参数不对。2 不算过

只用标准库、不依赖仓里别的东西，不要求 venv。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import re
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]

CRATE = "docc-kabi"
COPY = pathlib.PurePosixPath("third_party/docc-kabi")
MANIFEST = pathlib.PurePosixPath("tests/data/eager/docc-kabi.sha256")
CARGO_CONFIG = pathlib.PurePosixPath(".cargo/config.toml")
REGISTRY = "calculet"
TOKEN_ENV = "CARGO_REGISTRIES_CALCULET_TOKEN"

# cargo 打包时生成的三个文件：不进副本（副本里出现它们也不过）。只认 .crate 顶层的同名文件。
GENERATED = frozenset({".cargo_vcs_info.json", "Cargo.toml.orig", "Cargo.lock"})

# 一个 .crate 里单个文件、整个解开后的字节上限：docc-kabi 不到 100 KiB，这两个数只防压缩炸弹。
MAX_FILE_BYTES = 8 << 20
MAX_TOTAL_BYTES = 32 << 20
NET_TIMEOUT_SECONDS = 30

MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  (\S.*)$")
PACKAGE_TABLE = re.compile(r"^\[package\](?P<body>.*?)(?=^\[|\Z)", re.MULTILINE | re.DOTALL)
NAME_LINE = re.compile(r'^name\s*=\s*"([^"]+)"\s*$', re.MULTILINE)
VERSION_LINE = re.compile(r'^version\s*=\s*"([^"]+)"\s*$', re.MULTILINE)

USAGE = (
    "用法：python3 tools/vendor_kabi.py <docc-kabi-x.y.z.crate> | --check | "
    "--online [--index <索引地址>] [--save <文件>]"
)


class Blocked(Exception):
    """没法判：输入读不了、不是合规的 .crate、联网不成。"""


@dataclass(frozen=True)
class Verdict:
    """一次核对的结论：首行判定加几行细节。"""

    state: str
    headline: str
    details: tuple[str, ...] = ()

    @property
    def code(self) -> int:
        return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[self.state]

    def show(self) -> None:
        print(f"{self.state} {self.headline}")
        for line in self.details:
            print(f"  {line}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ───────────────────────── .crate 解成「路径 → 字节」 ─────────────────────────


def clean_path(name: str) -> pathlib.PurePosixPath:
    """一个条目的路径：相对、用斜杠、没有 `.`、`..` 与空段；不干净就是没法收。"""
    parts = name.rstrip("/").split("/")
    if name.startswith("/") or "\\" in name or any(part in ("", ".", "..") for part in parts):
        raise Blocked(f"路径 {name!r} 不是干净的相对路径")
    return pathlib.PurePosixPath(*parts)


def package_fields(manifest: str) -> tuple[str, str]:
    """Cargo.toml 的 `[package]` 里的（name，version）。"""
    table = PACKAGE_TABLE.search(manifest)
    body = table["body"] if table else ""
    name, version = NAME_LINE.search(body), VERSION_LINE.search(body)
    if name is None or version is None:
        raise Blocked("Cargo.toml 的 [package] 里读不到 name 或 version")
    return name[1], version[1]


def crate_files(data: bytes) -> tuple[str, dict[str, bytes]]:
    """.crate（gzip 的 tar）解成（版本，{相对路径: 字节}），已去掉 cargo 生成的三个文件。

    只收普通文件与目录，符号链接、硬链接、设备一律拒。顶层只许一个目录，名字是 `docc-kabi-<版本>`，版本与里面
    `Cargo.toml` 的 `[package]` 一致。这个归档是外来的数据：不用 `extractall`，每个条目自己查、自己读，
    边读边累计字节数，超限就停。
    """
    files: dict[str, bytes] = {}
    top: str | None = None
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive:
                path = clean_path(member.name)
                if top is None:
                    top = path.parts[0]
                elif path.parts[0] != top:
                    raise Blocked(f"顶层不止一个目录：{top!r} 与 {path.parts[0]!r}")
                if member.isdir():
                    continue
                if not member.isreg() or len(path.parts) < 2:
                    raise Blocked(f"条目 {member.name!r} 不是顶层目录里的普通文件")
                total += member.size
                if member.size > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
                    raise Blocked(
                        f"条目 {member.name!r} 太大（单个上限 {MAX_FILE_BYTES}，合计上限 {MAX_TOTAL_BYTES}）"
                    )
                stream = archive.extractfile(member)
                relative = "/".join(path.parts[1:])
                if stream is None or relative in files:
                    raise Blocked(f"条目 {member.name!r} 读不出内容，或在归档里出现了两次")
                files[relative] = stream.read()
    except (tarfile.TarError, OSError, EOFError) as error:
        raise Blocked(f"不是合规的 .crate（gzip 的 tar）：{error}") from error
    if top is None or "Cargo.toml" not in files:
        raise Blocked("归档是空的，或顶层目录里没有 Cargo.toml")
    name, version = package_fields(files["Cargo.toml"].decode("utf-8", errors="replace"))
    if name != CRATE:
        raise Blocked(f"包名是 {name!r}，这个工具只管 {CRATE}")
    if top != f"{CRATE}-{version}":
        raise Blocked(f"顶层目录是 {top!r}，与 Cargo.toml 的版本对不上（应是 {CRATE}-{version}）")
    return version, {path: content for path, content in files.items() if path not in GENERATED}


# ───────────────────────── 清单与副本 ─────────────────────────


def manifest_text(files: Mapping[str, bytes]) -> str:
    """清单的文本：每个文件一行 `<sha256>  <相对路径>`，按路径排序，与 `shasum -a 256 -c` 通用。"""
    return "".join(f"{sha256(files[path])}  {path}\n" for path in sorted(files))


def read_manifest(text: str) -> dict[str, str]:
    """读清单成 {路径: sha256}。每一行都要合格、路径干净且不重复；有一行不合格就是没法核，不跳过。"""
    found: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), 1):
        match = MANIFEST_LINE.match(line)
        if match is None:
            raise Blocked(f"清单第 {number} 行不合格（要 `<64 位小写十六进制>  <路径>`）：{line!r}")
        digest, path = match.groups()
        clean_path(path)
        if path in found:
            raise Blocked(f"清单第 {number} 行：{path} 写了两遍")
        found[path] = digest
    if not found:
        raise Blocked("清单是空的")
    return found


def scan_copy(copy: pathlib.Path) -> tuple[dict[str, str], list[str]]:
    """副本目录里每个文件的 sha256（相对路径），与不该有的东西（符号链接、读不了的文件）。"""
    hashes: dict[str, str] = {}
    odd: list[str] = []
    for current, dirs, names in os.walk(copy, followlinks=False):
        here = pathlib.Path(current)
        for entry in (*dirs, *names):
            if (here / entry).is_symlink():
                odd.append(f"{(here / entry).relative_to(copy).as_posix()} 是符号链接")
        for name in names:
            path = here / name
            if path.is_symlink():
                continue
            try:
                hashes[path.relative_to(copy).as_posix()] = sha256(path.read_bytes())
            except OSError as error:
                odd.append(f"{path.relative_to(copy).as_posix()} 读不了：{error.strerror or error}")
    return hashes, odd


def differences(want: Mapping[str, str], have: Mapping[str, str], source: str) -> list[str]:
    """副本实际有的（`have`）与 `source`（清单、或发布的 .crate）该有的（`want`）的差别，一条一句话。"""
    found = [f"{path}：副本里没有，{source}有" for path in sorted(want.keys() - have.keys())]
    found += [f"{path}：副本里多了，{source}没有" for path in sorted(have.keys() - want.keys())]
    found += [
        f"{path}：内容变了（哈希不同）"
        for path in sorted(want.keys() & have.keys())
        if want[path] != have[path]
    ]
    return found


def check(root: pathlib.Path) -> Verdict:
    """离线：副本与清单逐个对上。"""
    copy = root / COPY
    try:
        listed = read_manifest((root / MANIFEST).read_text(encoding="utf-8"))
    except OSError as error:
        raise Blocked(f"读不了清单 {MANIFEST}：{error.strerror or error}") from error
    if not copy.is_dir():
        raise Blocked(f"没有副本目录 {COPY}")
    have, odd = scan_copy(copy)
    problems = [*odd, *differences(listed, have, "清单")]
    problems += [f"{path}：cargo 打包生成的文件不该在副本里" for path in sorted(GENERATED & have.keys())]
    if problems:
        return Verdict("FAIL", f"副本与清单对不上（{len(problems)} 处）", tuple(problems))
    return Verdict("PASS", f"{CRATE} 副本的 {len(have)} 个文件与清单逐个相同")


def make(root: pathlib.Path, crate: pathlib.Path) -> Verdict:
    """从 .crate 重做副本与清单。先读完、核完，才动磁盘；没变的文件不重写，修改时间不动。"""
    try:
        data = crate.read_bytes()
    except OSError as error:
        raise Blocked(f"读不了 {crate}：{error.strerror or error}") from error
    version, files = crate_files(data)
    copy = root / COPY
    if copy.exists() and (odd := scan_copy(copy)[1]):
        raise Blocked(f"副本目录里有不该有的东西，先清掉再重做：{'；'.join(odd)}")
    changed = removed = 0
    for path, content in sorted(files.items()):
        target = copy / path
        if target.is_file() and target.read_bytes() == content:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f".{target.name}.new")
        staging.write_bytes(content)
        staging.chmod(0o644)
        staging.replace(target)
        changed += 1
    for current, dirs, names in os.walk(copy, topdown=False):
        here = pathlib.Path(current)
        for name in names:
            if (here / name).relative_to(copy).as_posix() not in files:
                (here / name).unlink()
                removed += 1
        for entry in dirs:
            if not any((here / entry).iterdir()):
                (here / entry).rmdir()
    listing = root / MANIFEST
    text = manifest_text(files)
    if not listing.is_file() or listing.read_text(encoding="utf-8") != text:
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text(text, encoding="utf-8")
        changed += 1
    state = f"写了 {changed} 处、删了 {removed} 个文件" if changed or removed else "没有变化"
    return Verdict(
        "PASS",
        f"已重做 {COPY}：{CRATE} {version}，{len(files)} 个文件，{state}",
        (f".crate 的 sha256 是 {sha256(data)}",),
    )


# ───────────────────────── 联网核对 registry 上的那一版 ─────────────────────────


class _KeepTokenOnTheSameHost(urllib.request.HTTPRedirectHandler):
    """跟着跳转，但跳到别的主机时不带令牌。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            same = urllib.parse.urlsplit(newurl).netloc == urllib.parse.urlsplit(req.full_url).netloc
            if not same:
                redirected.headers.pop("Authorization", None)
                redirected.unredirected_hdrs.pop("Authorization", None)
        return redirected


def fetch(url: str, token: str | None) -> bytes:
    """GET 一个地址，回字节。只收 http(s)；令牌只放进请求头（只给同一个主机），报错里不带。"""
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise Blocked(f"地址 {url} 不是 http(s)")
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", token)
    opener = urllib.request.build_opener(_KeepTokenOnTheSameHost)
    try:
        with opener.open(request, timeout=NET_TIMEOUT_SECONDS) as response:
            body: bytes = response.read(MAX_TOTAL_BYTES + 1)
    except urllib.error.HTTPError as error:
        hint = f"（要令牌：设环境变量 {TOKEN_ENV}）" if error.code in (401, 403) else ""
        raise Blocked(f"GET {url} 回 {error.code}{hint}") from None
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise Blocked(f"GET {url} 不成：{getattr(error, 'reason', error)}") from None
    if len(body) > MAX_TOTAL_BYTES:
        raise Blocked(f"GET {url} 的内容超过 {MAX_TOTAL_BYTES} 字节")
    return body


def registry_index(root: pathlib.Path) -> str:
    """`.cargo/config.toml` 里 calculet 的稀疏索引地址（去掉 `sparse+`，以斜杠结尾）。"""
    try:
        text = (root / CARGO_CONFIG).read_text(encoding="utf-8")
    except OSError as error:
        raise Blocked(f"读不了 {CARGO_CONFIG}：{error.strerror or error}") from error
    section = re.search(rf"^\[registries\.{REGISTRY}\][ \t]*$(?P<body>.*?)(?=^\[|\Z)", text, re.M | re.S)
    uncommented = re.sub(r"#.*", "", section["body"]) if section else ""
    found = re.search(r'^index\s*=\s*"sparse\+([^"]+)"', uncommented, re.MULTILINE)
    if found is None:
        raise Blocked(f"{CARGO_CONFIG} 里没有 [registries.{REGISTRY}] 的 sparse 索引地址")
    return found[1] if found[1].endswith("/") else found[1] + "/"


def index_prefix(name: str) -> str:
    """稀疏索引里包的路径前缀：一、二个字母的是 `1`、`2`，三个的是 `3/首字母`，其余是 `头两个/次两个`。"""
    name = name.lower()
    if len(name) <= 2:
        return str(len(name))
    if len(name) == 3:
        return f"3/{name[0]}"
    return f"{name[:2]}/{name[2:4]}"


def download_url(config: Mapping[str, object], version: str, cksum: str) -> str:
    """按索引 config.json 里的 `dl` 拼 .crate 的下载地址：有标记就代入，没有就接 `/包名/版本/download`。"""
    template = config.get("dl")
    if not isinstance(template, str) or not template:
        raise Blocked("索引的 config.json 里没有 dl")
    prefix = index_prefix(CRATE)
    substitutions = {
        "{crate}": CRATE,
        "{version}": version,
        "{prefix}": prefix,
        "{lowerprefix}": prefix.lower(),
        "{sha256-checksum}": cksum,
    }
    if not any(marker in template for marker in substitutions):
        return f"{template}/{CRATE}/{version}/download"
    for marker, value in substitutions.items():
        template = template.replace(marker, value)
    return template


def published_record(
    base: str, version: str, token: str | None
) -> tuple[dict[str, object], Mapping[str, object]]:
    """索引里 `docc-kabi` 这一版的记录，与索引的 config.json。"""
    try:
        config = json.loads(fetch(base + "config.json", token))
    except ValueError as error:
        raise Blocked(f"索引的 config.json 不是 JSON：{error}") from error
    lines = (
        fetch(f"{base}{index_prefix(CRATE)}/{CRATE}", token).decode("utf-8", errors="replace").splitlines()
    )
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("vers") == version:
            return record, config
    raise Blocked(f"registry 的索引里没有 {CRATE} {version}（还没发布，或这不是那个索引）")


def online(
    root: pathlib.Path, index: str | None, save: pathlib.Path | None, environ: Mapping[str, str]
) -> Verdict:
    """registry 上发布的那一版与副本逐个对上：先核索引里的校验和等于下载的 .crate，再逐个文件比。"""
    try:
        _, version = package_fields((root / COPY / "Cargo.toml").read_text(encoding="utf-8"))
    except OSError as error:
        raise Blocked(f"读不了副本的 Cargo.toml：{error.strerror or error}") from error
    base = index if index is not None else registry_index(root)
    base = base if base.endswith("/") else base + "/"
    token = environ.get(TOKEN_ENV) or None
    record, config = published_record(base, version, token)
    cksum = record.get("cksum")
    if not isinstance(cksum, str) or not re.fullmatch(r"[0-9a-f]{64}", cksum):
        raise Blocked("索引里这一版没有合格的 cksum")
    data = fetch(download_url(config, version, cksum), token)
    if save is not None:
        save.write_bytes(data)
    if sha256(data) != cksum:
        return Verdict(
            "FAIL",
            f"下载的 .crate 与索引里的校验和对不上（{CRATE} {version}）",
            (f"索引记的 {cksum}", f"下载的 {sha256(data)}"),
        )
    published_version, published = crate_files(data)
    have, odd = scan_copy(root / COPY)
    problems = [*odd, *differences({p: sha256(c) for p, c in published.items()}, have, "发布的")]
    yanked = "（这一版已被 yank）" if record.get("yanked") else ""
    if problems:
        headline = (
            f"副本与 registry 上发布的 {CRATE} {published_version} 对不上（{len(problems)} 处）{yanked}"
        )
        return Verdict("FAIL", headline, tuple(problems))
    return Verdict(
        "PASS", f"{CRATE} 副本的 {len(have)} 个文件与 registry 上发布的 {published_version} 逐个相同{yanked}"
    )


# ───────────────────────── 入口 ─────────────────────────


def take_option(args: list[str], name: str) -> str | None:
    """取走 `name <值>`：没写回 None，写了没给值是用法错。"""
    if name not in args:
        return None
    at = args.index(name)
    if at + 1 >= len(args) or args[at + 1].startswith("--"):
        raise Blocked(f"{name} 后面要给一个值。{USAGE}")
    value = args[at + 1]
    del args[at : at + 2]
    return value


def run(argv: list[str], root: pathlib.Path, environ: Mapping[str, str]) -> Verdict:
    args = list(argv)
    if args == ["--check"]:
        return check(root)
    if args and args[0] == "--online":
        rest = args[1:]
        index, save = take_option(rest, "--index"), take_option(rest, "--save")
        if rest:
            raise Blocked(f"--online 不认识 {' '.join(rest)}。{USAGE}")
        return online(root, index, pathlib.Path(save) if save else None, environ)
    if len(args) == 1 and not args[0].startswith("--"):
        return make(root, pathlib.Path(args[0]))
    raise Blocked(USAGE)


def main(argv: list[str], root: pathlib.Path = ROOT, environ: Mapping[str, str] | None = None) -> int:
    try:
        verdict = run(argv, root, os.environ if environ is None else environ)
    except Blocked as stop:
        verdict = Verdict("BLOCKED", f"没法核：{stop}")
    except OSError as error:
        verdict = Verdict("BLOCKED", f"没法核：{error.strerror or error}")
    verdict.show()
    return verdict.code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
