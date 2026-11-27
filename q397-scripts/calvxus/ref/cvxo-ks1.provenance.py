#!/usr/bin/env python3
"""ref/cvxo-ks1 的出处核对：这棵树是不是 cvxo-emulator `feat/attn` 023fd8f 的原树，再加 KS1 加法器补丁。

cvxo-ks1 是 16 芯粒线的正确性基准。它的源（cvxo-emulator 023fd8f）已不在服务器上，历史只在本机的 git bundle 里，
所以整棵树（不带历史）放在本仓的 ref/cvxo-ks1/。本脚本从 bundle 还原 023fd8f，比两边的 git tree id：

  原树      023fd8f^{tree}
  加补丁    原树 + ref/cvxo-ks1.ks1-vu-add.diff（git apply --cached 套在原树的索引上，不碰任何工作树）

比 tree id 而不是比文件清单：它把路径、内容、权限一起钉住，多一个、少一个、差一个字节都对不上。
脚本放在子树外（ref/ 下），放进去会改变子树的 tree id。算工作树用的是临时索引和临时对象目录，本仓的索引与对象库不动。

  python3 ref/cvxo-ks1.provenance.py <bundle> [--raw] [--rev <提交>]

  bundle  cvxo-emulator.bundle 的路径；也可用环境变量 CVXO_EMULATOR_BUNDLE 给
  --raw   期望原树（打补丁之前的那一步）；缺省期望「原树 + 补丁」
  --rev   比这个提交里的 ref/cvxo-ks1；缺省比工作树里 git 会提交的那些文件（遵守 .gitignore，target/ 不算）

首行 `PROVENANCE: ref/cvxo-ks1 <id> = cvxo-emulator 023fd8f^{tree}[+ks1-vu-add.diff] <id> -> PASS|FAIL|UNVERIFIABLE`，
退出码 0 / 1 / 2。2 不算过：没有 bundle、bundle 里没有 023fd8f、缺补丁文件、不在 git 仓里、--rev 不是提交。只用标准库和 git。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

COMMIT = "023fd8f686c990737314eedcdb87a5f17694a1d4"
SUBTREE = "cvxo-ks1"
PATCH = "cvxo-ks1.ks1-vu-add.diff"
REPO_SELECTORS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_PREFIX")
EXIT = {"PASS": 0, "FAIL": 1, "UNVERIFIABLE": 2}


class Unverifiable(Exception):
    """缺输入，判不了。"""


def git(args: list[str], *, cwd: Path | None = None, **env: str) -> str:
    """跑一条 git，返回 stdout。换行符、全局排除文件不能影响 tree id，所以显式关掉；失败抛 RuntimeError。"""
    full_env = {k: v for k, v in os.environ.items() if k not in REPO_SELECTORS}
    full_env.update(env)
    cmd = ["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "-c", f"core.excludesFile={os.devnull}", *args]
    r = subprocess.run(cmd, cwd=cwd, env=full_env, capture_output=True, text=True, check=False)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {(r.stderr or r.stdout).strip()}")
    return r.stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_tree(bundle: Path, patch: Path | None, scratch: Path) -> str:
    """从 bundle 还原 023fd8f，返回它的 tree id；给了补丁就返回「套上补丁后」的 tree id。"""
    bare = scratch / "bundle.git"
    git(["init", "--bare", "-q", str(bare)])
    try:
        git(["--git-dir", str(bare), "fetch", "-q", str(bundle), "+refs/*:refs/bundle/*"])
    except RuntimeError as e:
        raise Unverifiable(f"git 读不了这个 bundle（{bundle}）：{str(e).splitlines()[-1]}") from e
    try:
        git(["--git-dir", str(bare), "cat-file", "-e", f"{COMMIT}^{{commit}}"])
    except RuntimeError as e:
        raise Unverifiable(f"bundle 里没有 {COMMIT[:7]}（{bundle}）") from e
    if patch is None:
        return git(["--git-dir", str(bare), "rev-parse", f"{COMMIT}^{{tree}}"])
    env = {"GIT_DIR": str(bare), "GIT_INDEX_FILE": str(scratch / "patched.idx")}
    git(["read-tree", COMMIT], **env)
    git(["apply", "--cached", str(patch)], **env)
    return git(["write-tree"], **env)


def actual_tree(root: Path, subpath: str, rev: str | None, scratch: Path) -> str | None:
    """本仓 subpath 这棵子树的 tree id；没有这棵树返回 None。"""
    if rev is not None:
        try:
            git(["rev-parse", "--verify", "-q", f"{rev}^{{commit}}"], cwd=root)
        except RuntimeError as e:
            raise Unverifiable(f"--rev {rev} 不是本仓的提交") from e
        try:
            return git(["rev-parse", f"{rev}:{subpath}"], cwd=root)
        except RuntimeError:
            return None
    if not (root / subpath).is_dir():
        return None
    (scratch / "work-obj").mkdir()
    env = {"GIT_INDEX_FILE": str(scratch / "work.idx"), "GIT_OBJECT_DIRECTORY": str(scratch / "work-obj")}
    git(["add", "-A", "--", subpath], cwd=root, **env)
    return git(["rev-parse", f"{git(['write-tree'], cwd=root, **env)}:{subpath}"], cwd=root, **env)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bundle", nargs="?", default=os.environ.get("CVXO_EMULATOR_BUNDLE"))
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--rev")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    patch = here / PATCH
    label = f"cvxo-emulator {COMMIT[:7]}^{{tree}}" + ("" if args.raw else "+ks1-vu-add.diff")
    try:
        if not args.bundle or not Path(args.bundle).is_file():
            raise Unverifiable(f"缺 bundle（{args.bundle or '没给路径'}）")
        if not args.raw and not patch.is_file():
            raise Unverifiable(f"缺补丁 {patch.name}")
        try:
            root = Path(git(["rev-parse", "--show-toplevel"], cwd=here)).resolve()
        except RuntimeError as e:
            raise Unverifiable("不在 git 仓里") from e
        subpath = (here.relative_to(root) / SUBTREE).as_posix()
        with tempfile.TemporaryDirectory(prefix="cvxo-ks1-provenance-") as tmp:
            scratch = Path(tmp)
            expected = expected_tree(Path(args.bundle), None if args.raw else patch, scratch)
            actual = actual_tree(root, subpath, args.rev, scratch)
    except Unverifiable as e:
        print(f"PROVENANCE: ref/{SUBTREE} 未核，{e} -> UNVERIFIABLE")
        return EXIT["UNVERIFIABLE"]
    result = "PASS" if actual == expected else "FAIL"
    print(f"PROVENANCE: {subpath} {actual or '不存在'} {'=' if actual == expected else '!='} {label} {expected} -> {result}")
    print(f"  bundle sha256 {sha256(Path(args.bundle))}；{'比提交 ' + args.rev if args.rev else '比工作树里 git 会提交的文件'}"
          + ("" if args.raw else f"；补丁 sha256 {sha256(patch)}"))
    return EXIT[result]


if __name__ == "__main__":
    sys.exit(main())
