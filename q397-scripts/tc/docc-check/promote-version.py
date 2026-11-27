#!/usr/bin/env python3
"""promote-version.py —— 批量改包版本：Cargo.toml 与 pyproject.toml（任何仓库都能用，只用标准库，Python ≥ 3.10）

    ./promote-version.py [选项] <新版本 | major | minor | patch>

    新版本      X.Y.Z（可带 -pre / +build）：选中的包一律改成它
    major       各包按自己现在的版本：X+1.0.0
    minor       X.Y+1.0
    patch       X.Y.Z+1
                （同 semver：带 -pre 的先「转正」—— 2.0.0-beta.3 的 patch / minor / major 都是 2.0.0，
                 1.2.3-rc.1 的 patch 是 1.2.3；+build 一律丢掉）

    -n          只看不改：打印每个文件的改动（unified diff）
    -p 名[,名…]  只改这几个包（Cargo 按 [package] name，工作区的 [workspace.package] 叫 workspace；
                独立的 Python 包按 [project] name）
    -C 目录     在哪个目录里找（默认：当前目录所在 git 仓库的根，不在 git 里就是当前目录）

改什么：
  * Cargo.toml：[package] / [workspace.package] 的 `version = "…"`；`version.workspace = true` 的包跳过（随 [workspace.package]）。
    别的 Cargo.toml 里依赖被改的包、且同一行写了 `path = …` 与 `version = "…"` 的：版本跟着改，保留前缀（^ = >= ~ …）；
    ⛔ 不碰 crates.io 上的依赖（没有 path 的那些）。
  * pyproject.toml：[project] 的 `version = "…"`（`dynamic` 里有 version 的跳过）。
    与 Cargo.toml 同目录的（maturin 绑定）⇒ 跟同目录那个 Rust 包的新版本走，wheel 与 crate 永远同版本；
    其余是独立的 Python 包，按上面的规则自己递增。
  * 改完在有 Cargo.lock 的目录跑 `cargo update --workspace --offline`，让锁文件跟上。

找哪些文件：git 仓库里是 `git ls-files` 认的（已跟踪 + 未跟踪但没被忽略；⛔ 子模块里的不算）；
不在 git 里就遍历目录，跳过 target/、.git/、.venv/、node_modules/。
"""
import argparse
import difflib
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)([-+][0-9A-Za-z.+-]+)?$")
SECTION = re.compile(r"^\s*\[([^\]]+)\]")
STRING = re.compile(r'"([^"]*)"')
SKIP_DIRS = {"target", ".git", ".venv", "venv", "node_modules", "__pycache__"}


@dataclass
class Package:
    """一个有版本的包：哪个文件、哪种（cargo / workspace / python）、名字、版本；`follows` = 跟着哪个 Cargo 包走（maturin 绑定）。"""

    file: Path
    kind: str
    name: str
    version: str
    follows: str | None = None
    new: str | None = None


class Bump:
    """目标：一个确切版本，或 major / minor / patch。"""

    def __init__(self, target: str):
        if target not in ("major", "minor", "patch") and not SEMVER.match(target):
            sys.exit(f"error: 版本要是 X.Y.Z（可带 -pre / +build），或 major / minor / patch：{target}")
        self.target = target

    def __call__(self, old: str) -> str:
        if self.target not in ("major", "minor", "patch"):
            return self.target
        major, minor, patch, tail = SEMVER.match(old).groups()
        major, minor, patch = int(major), int(minor), int(patch)
        pre = bool(tail) and tail.startswith("-")
        base = f"{major}.{minor}.{patch}"
        if self.target == "major":
            return base if pre and minor == 0 and patch == 0 else f"{major + 1}.0.0"
        if self.target == "minor":
            return base if pre and patch == 0 else f"{major}.{minor + 1}.0"
        return base if pre else f"{major}.{minor}.{patch + 1}"


class Manifest:
    """一个清单文件（行级读写，⛔ 不重排格式）。"""

    def __init__(self, root: Path, path: Path):
        self.path = path
        self.rel = path.relative_to(root)
        self.lines = path.read_text().splitlines(keepends=True)
        self.original = list(self.lines)

    def sections(self):
        """逐行带上所在的节：(下标, 节名, 行)。"""
        section = ""
        for i, line in enumerate(self.lines):
            m = SECTION.match(line)
            if m:
                section = m.group(1).strip()
            yield i, section, line

    @staticmethod
    def key(line: str) -> str | None:
        m = re.match(r"^\s*([A-Za-z0-9_.\"-]+)\s*=", line)
        return m.group(1).strip('"') if m else None

    def packages(self) -> list[Package]:
        """这个文件声明的包（版本是静态字符串的才算）。"""
        found, names, versions, dynamic = [], {}, {}, False
        for _, section, line in self.sections():
            key = self.key(line)
            if key == "name" and section in ("package", "project"):
                names[section] = STRING.search(line).group(1)
            elif key == "version" and section in ("package", "workspace.package", "project") and STRING.search(line):
                versions[section] = STRING.search(line).group(1)
            elif key == "dynamic" and section == "project" and '"version"' in line:
                dynamic = True
        if self.path.name == "Cargo.toml":
            if "package" in names and "package" in versions:
                found.append(Package(self.rel, "cargo", names["package"], versions["package"]))
            if "workspace.package" in versions:
                found.append(Package(self.rel, "workspace", "workspace", versions["workspace.package"]))
        elif "project" in versions and not dynamic:
            found.append(Package(self.rel, "python", names.get("project", self.rel.parent.as_posix()), versions["project"]))
        return found

    def set_own(self, kind: str, new: str):
        want = {"cargo": "package", "workspace": "workspace.package", "python": "project"}[kind]
        for i, section, line in self.sections():
            if section == want and self.key(line) == "version" and STRING.search(line):
                self.lines[i] = STRING.sub(f'"{new}"', line, count=1)
                return

    def set_deps(self, new_of: dict[str, str]):
        """依赖里写了 path + version、指向被改的 Cargo 包的：换版本，留前缀。"""
        if self.path.name != "Cargo.toml":
            return
        for i, section, line in self.sections():
            if not section.endswith("dependencies") or "path" not in line or not re.search(r'version\s*=\s*"', line):
                continue
            dep = self.key(line)
            renamed = re.search(r'package\s*=\s*"([^"]*)"', line)
            pkg = renamed.group(1) if renamed else dep
            if pkg in new_of:
                self.lines[i] = re.sub(r'(version\s*=\s*"[^0-9"]*)[^"]*"', lambda m: f'{m.group(1)}{new_of[pkg]}"', line, count=1)

    @property
    def changed(self) -> bool:
        return self.lines != self.original

    def diff(self) -> str:
        return "".join(difflib.unified_diff(self.original, self.lines, f"a/{self.rel}", f"b/{self.rel}"))

    def write(self):
        self.path.write_text("".join(self.lines))


class Repo:
    """一个目录树里的全部清单。"""

    def __init__(self, root: Path):
        self.root = root
        self.manifests = [Manifest(root, root / p) for p in self.find()]

    def find(self) -> list[str]:
        names = ("Cargo.toml", "pyproject.toml")
        git = subprocess.run(["git", "-C", str(self.root), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *(f"*{n}" for n in names)],
                             capture_output=True)
        if git.returncode == 0:
            files = {p for p in git.stdout.decode().split("\0") if p and Path(p).name in names}
            return sorted(p for p in files if (self.root / p).is_file())
        found = []
        for dirpath, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            found += [str(Path(dirpath, f).relative_to(self.root)) for f in files if f in names]
        return sorted(found)

    @staticmethod
    def toplevel(cwd: Path) -> Path:
        git = subprocess.run(["git", "-C", str(cwd), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
        return Path(git.stdout.strip()) if git.returncode == 0 else cwd

    def plan(self, bump: Bump, only: set[str] | None) -> list[Package]:
        """选出要改的包、算新版本；与 Cargo.toml 同目录的 pyproject 跟那个 Rust 包走。"""
        packages = [p for m in self.manifests for p in m.packages()]
        cargo_in = {p.file.parent: p.name for p in packages if p.kind == "cargo"}
        for p in packages:
            if p.kind == "python" and p.file.parent in cargo_in:
                p.follows = cargo_in[p.file.parent]
        for p in packages:
            if p.follows is None and (only is None or p.name in only):
                if not SEMVER.match(p.version):
                    print(f"skip {p.file}：{p.name} 的版本 \"{p.version}\" 不是 X.Y.Z", file=sys.stderr)
                    continue
                p.new = bump(p.version)
        new_of = {p.name: p.new for p in packages if p.kind == "cargo" and p.new}
        for p in packages:
            if p.follows in new_of:
                p.new = new_of[p.follows]
        if only:
            for name in sorted(only - {p.name for p in packages if p.follows is None}):
                print(f"warning: 没找到包 {name}", file=sys.stderr)
        return [p for p in packages if p.new and p.new != p.version]

    def apply(self, chosen: list[Package]) -> list[Manifest]:
        by_file = {m.rel: m for m in self.manifests}
        for p in chosen:
            by_file[p.file].set_own(p.kind, p.new)
        new_of = {p.name: p.new for p in chosen if p.kind == "cargo"}
        for m in self.manifests:
            m.set_deps(new_of)
        return [m for m in self.manifests if m.changed]

    def relock(self, touched: list[Manifest]):
        """每个改过的 Cargo.toml 往上找最近的 Cargo.lock，在那里跑一次 cargo update --workspace --offline。"""
        if not shutil.which("cargo"):
            return
        dirs = set()
        for m in touched:
            if m.path.name != "Cargo.toml":
                continue
            d = m.path.parent
            while True:
                if (d / "Cargo.lock").is_file():
                    dirs.add(d)
                    break
                if d == self.root or d == d.parent:
                    break
                d = d.parent
        for d in sorted(dirs):
            if subprocess.run(["cargo", "update", "--workspace", "--offline", "-q"], cwd=d).returncode != 0:
                print(f"warning: {d} 的 Cargo.lock 没更新上（cargo update --workspace --offline 失败），手动跑一次 cargo build", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", metavar="版本", help="X.Y.Z[-pre][+build] | major | minor | patch")
    parser.add_argument("-n", dest="dry", action="store_true", help="只看不改")
    parser.add_argument("-p", dest="only", help="只改这几个包（逗号分隔）")
    parser.add_argument("-C", dest="root", type=Path, help="在哪个目录里找")
    args = parser.parse_args()

    bump = Bump(args.target)
    root = (args.root or Repo.toplevel(Path.cwd())).resolve()
    repo = Repo(root)
    if not repo.manifests:
        sys.exit(f"error: {root} 下没有 Cargo.toml / pyproject.toml")
    chosen = repo.plan(bump, set(args.only.split(",")) if args.only else None)
    if not chosen:
        print("没有要改的版本")
        return
    for p in chosen:
        via = f"（跟 {p.follows}）" if p.follows else ""
        print(f"{str(p.file):40} {p.kind:9} {p.name:24} {p.version} → {p.new}{via}")
    touched = repo.apply(chosen)
    if args.dry:
        for m in touched:
            sys.stdout.write(m.diff())
        print("（-n：没有写文件）")
        return
    for m in touched:
        m.write()
    repo.relock(touched)
    print(f"改了 {len(touched)} 个文件。")


if __name__ == "__main__":
    main()
