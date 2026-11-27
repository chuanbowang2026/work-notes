"""tools/vendor_kabi.py：`third_party/docc-kabi`（KABI 正本 docc-kabi 已发布的 .crate 的副本）的同步与核对。

分两层：
  - 仓里真有的那份副本与清单对得上（`--check`）：副本改一个字节、多一个文件、少一个文件，这一条就红；
  - 工具本身的行为，在临时目录里造一份假的 .crate 与一棵小树来测：重做副本（去掉 cargo 生成的三个文件、
    幂等、清掉旧文件）、核对（改、多、少、清单漏项都抓）、拒收外来归档里不干净的条目、
    `--online` 对一个本机起的假 registry。
"""

import gzip
import hashlib
import http.server
import importlib.util
import io
import json
import pathlib
import re
import shutil
import socket
import sys
import tarfile
import threading

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
COPY = "third_party/docc-kabi"
MANIFEST = "tests/data/eager/docc-kabi.sha256"
GENERATED = (".cargo_vcs_info.json", "Cargo.toml.orig", "Cargo.lock")


def _tool():
    spec = importlib.util.spec_from_file_location("vendor_kabi", ROOT / "tools" / "vendor_kabi.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["vendor_kabi"] = module  # dataclass 要从 sys.modules 里找到定义它的模块
    spec.loader.exec_module(module)
    return module


TOOL = _tool()

CARGO_TOML = b'[package]\nname = "docc-kabi"\nversion = "0.1.0"\nedition = "2024"\n'
CRATE_FILES = {
    "Cargo.toml": CARGO_TOML,
    "README.md": b"# docc-kabi\n",
    "src/lib.rs": b"pub const ANSWER: u32 = 42;\n",
    "tests/golden.rs": b"#[test]\nfn it() {}\n",
    "tests/golden/cases.rs": b"// cases\n",
}
GENERATED_FILES = {
    "Cargo.toml.orig": b'[package]\nname = "docc-kabi"\n',
    "Cargo.lock": b"version = 4\n",
    ".cargo_vcs_info.json": b'{"git":{"sha1":"abc"}}',
}


def gzip_tar(members: list[tuple[tarfile.TarInfo, bytes]]) -> bytes:
    """gzip 的 tar。gzip 头里的时间戳写 0：同样的内容得到同样的字节。"""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as archive:
            for info, content in members:
                archive.addfile(info, io.BytesIO(content) if info.type == tarfile.REGTYPE else None)
    return buffer.getvalue()


def crate_bytes(files: dict[str, bytes], top: str = "docc-kabi-0.1.0") -> bytes:
    """按 `cargo package` 的样子造一份 .crate：gzip 的 tar，顶层一个 `名字-版本` 目录。"""
    return gzip_tar([(_regular(f"{top}/{name}", content), content) for name, content in files.items()])


def _regular(name: str, content: bytes) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = len(content)
    info.mode = 0o644
    return info


def fresh_tree(tmp_path: pathlib.Path, files: dict[str, bytes] | None = None) -> pathlib.Path:
    """一棵小树，里面用 .crate 重做好的副本与清单（含 cargo 生成的三个文件，重做时该被去掉）。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    crate = tmp_path / "docc-kabi-0.1.0.crate"
    crate.write_bytes(crate_bytes({**(files or CRATE_FILES), **GENERATED_FILES}))
    root = tmp_path / "tree"
    root.mkdir()
    assert TOOL.main([str(crate)], root=root) == 0
    return root


def snapshot(root: pathlib.Path) -> dict[str, tuple[bytes, int]]:
    """树里每个文件的（字节，修改时间），看有没有动过。"""
    return {
        p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def verdict(capsys: pytest.CaptureFixture[str]) -> tuple[str, str]:
    """工具打出的（首行，全部输出）。"""
    out = capsys.readouterr().out
    return out.splitlines()[0], out


# ───────────────────────── 仓里真有的那份副本 ─────────────────────────


def test_the_copy_in_the_repo_matches_its_manifest(capsys):
    assert TOOL.main(["--check"]) == 0, capsys.readouterr().out
    first, _ = verdict(capsys)
    assert first.startswith("PASS "), first


def test_the_copy_is_a_workspace_member_and_is_not_excluded():
    # 副本的黄金向量、clippy 与 cargo fmt --check 都要覆盖它：不能写成 exclude 把它挡在工作区外。
    manifest = re.sub(r"#.*", "", (ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    workspace = re.search(r"^\[workspace\]\n(?P<body>.*?)(?=^\[)", manifest, re.MULTILINE | re.DOTALL)
    assert workspace is not None
    members = re.search(r"^members\s*=\s*\[(?P<list>[^\]]*)\]", workspace["body"], re.MULTILINE)
    assert members is not None and f'"{COPY}"' in members["list"]
    assert "exclude" not in workspace["body"]


def test_the_copy_has_the_files_of_the_published_crate_and_none_the_packaging_adds():
    names = {p.relative_to(ROOT / COPY).as_posix() for p in (ROOT / COPY).rglob("*") if p.is_file()}
    assert not names & set(GENERATED), names & set(GENERATED)
    assert {"Cargo.toml", "src/lib.rs", "tests/golden.rs", "tests/golden/cases.rs"} <= names


# ───────────────────────── 重做副本 ─────────────────────────


def test_making_the_copy_drops_the_three_generated_files_and_keeps_the_rest_byte_for_byte(tmp_path, capsys):
    root = fresh_tree(tmp_path)
    for name, content in CRATE_FILES.items():
        assert (root / COPY / name).read_bytes() == content, name
    for name in GENERATED:
        assert not (root / COPY / name).exists(), name
    lines = (root / MANIFEST).read_text(encoding="utf-8").splitlines()
    assert lines == sorted(lines, key=lambda line: line.split("  ", 1)[1])
    want = [f"{hashlib.sha256(CRATE_FILES[name]).hexdigest()}  {name}" for name in sorted(CRATE_FILES)]
    assert lines == want
    capsys.readouterr()
    assert TOOL.main(["--check"], root=root) == 0


def test_making_the_copy_twice_changes_nothing_not_even_a_modification_time(tmp_path, capsys):
    root = fresh_tree(tmp_path)
    before = snapshot(root)
    capsys.readouterr()
    assert TOOL.main([str(tmp_path / "docc-kabi-0.1.0.crate")], root=root) == 0
    first, _ = verdict(capsys)
    assert "没有变化" in first
    assert snapshot(root) == before


def test_making_the_copy_from_a_newer_crate_rewrites_the_changed_files_and_removes_the_stale_ones(tmp_path):
    root = fresh_tree(tmp_path)
    before = snapshot(root)
    newer = {**CRATE_FILES, "src/lib.rs": b"pub const ANSWER: u32 = 43;\n"}
    del newer["README.md"]
    newer["src/extra.rs"] = b"// new\n"
    crate = tmp_path / "newer.crate"
    crate.write_bytes(crate_bytes(newer))
    assert TOOL.main([str(crate)], root=root) == 0
    after = snapshot(root)
    assert f"{COPY}/README.md" not in after
    assert after[f"{COPY}/src/lib.rs"][0] == b"pub const ANSWER: u32 = 43;\n"
    assert after[f"{COPY}/src/extra.rs"][0] == b"// new\n"
    assert after[f"{COPY}/Cargo.toml"] == before[f"{COPY}/Cargo.toml"], "没变的文件连修改时间都不动"
    assert TOOL.main(["--check"], root=root) == 0


@pytest.mark.parametrize(
    "crate",
    [
        pytest.param(lambda: b"not a tarball at all", id="不是 gzip"),
        pytest.param(lambda: crate_bytes({}), id="空归档"),
        pytest.param(lambda: crate_bytes({"src/lib.rs": b"x"}), id="没有 Cargo.toml"),
        pytest.param(
            lambda: crate_bytes(
                {"Cargo.toml": b'[package]\nname = "other"\nversion = "0.1.0"\n'}, "other-0.1.0"
            ),
            id="包名不是 docc-kabi",
        ),
        pytest.param(lambda: crate_bytes(CRATE_FILES, "docc-kabi-0.2.0"), id="顶层目录与版本对不上"),
        pytest.param(
            lambda: crate_bytes({"Cargo.toml": b'[package]\nname = "docc-kabi"\n'}),
            id="Cargo.toml 里读不到版本",
        ),
    ],
)
def test_a_crate_that_is_not_a_proper_docc_kabi_crate_is_refused_and_nothing_is_written(
    tmp_path, capsys, crate
):
    path = tmp_path / "bad.crate"
    path.write_bytes(crate())
    root = tmp_path / "tree"
    root.mkdir()
    assert TOOL.main([str(path)], root=root) == 2
    first, _ = verdict(capsys)
    assert first.startswith("BLOCKED "), first
    assert snapshot(root) == {}


def _member(
    name: str, kind: bytes = tarfile.REGTYPE, link: str = "", content: bytes = b"x"
) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = link
    info.size = len(content) if kind == tarfile.REGTYPE else 0
    return info, content


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param(lambda: _member("/etc/passwd"), id="绝对路径"),
        pytest.param(lambda: _member("docc-kabi-0.1.0/../../escape.rs"), id="带 .. 的路径"),
        pytest.param(lambda: _member("elsewhere/lib.rs"), id="在另一个顶层目录里"),
        pytest.param(
            lambda: _member("docc-kabi-0.1.0/link.rs", tarfile.SYMTYPE, "/etc/passwd"), id="符号链接"
        ),
        pytest.param(
            lambda: _member("docc-kabi-0.1.0/hard.rs", tarfile.LNKTYPE, "docc-kabi-0.1.0/Cargo.toml"),
            id="硬链接",
        ),
        pytest.param(lambda: _member("docc-kabi-0.1.0/dev", tarfile.CHRTYPE), id="设备文件"),
        pytest.param(lambda: _member("docc-kabi-0.1.0/src/lib.rs"), id="同一个文件两次"),
        pytest.param(lambda: _member("docc-kabi-0.1.0\\evil.rs"), id="反斜杠路径"),
    ],
)
def test_an_archive_with_an_unclean_entry_is_refused_before_anything_is_written(tmp_path, capsys, extra):
    good = [_member(f"docc-kabi-0.1.0/{name}", content=content) for name, content in CRATE_FILES.items()]
    path = tmp_path / "hostile.crate"
    path.write_bytes(gzip_tar([*good, extra()]))
    root = tmp_path / "tree"
    root.mkdir()
    assert TOOL.main([str(path)], root=root) == 2
    first, _ = verdict(capsys)
    assert first.startswith("BLOCKED "), first
    assert snapshot(root) == {}
    assert not (tmp_path / "escape.rs").exists()


def test_making_the_copy_refuses_a_copy_directory_that_has_a_symlink_in_it(tmp_path, capsys):
    root = fresh_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / COPY / "src" / "linked").symlink_to(outside)
    capsys.readouterr()
    assert TOOL.main([str(tmp_path / "docc-kabi-0.1.0.crate")], root=root) == 2
    assert not any(outside.iterdir()), "符号链接那头不许被写进东西"


# ───────────────────────── 核对：改、多、少、清单漏项，一个都不放过 ─────────────────────────


def _flip_a_byte(root: pathlib.Path) -> None:
    path = root / COPY / "src/lib.rs"
    data = bytearray(path.read_bytes())
    data[0] ^= 0x01
    path.write_bytes(bytes(data))


def _delete_a_file(root: pathlib.Path) -> None:
    (root / COPY / "tests/golden.rs").unlink()


def _add_a_file(root: pathlib.Path) -> None:
    (root / COPY / "src/extra.rs").write_bytes(b"// not in the crate\n")


def _manifest_forgets_a_file(root: pathlib.Path) -> None:
    path = root / MANIFEST
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(line for line in lines if not line.endswith("  src/lib.rs\n")), encoding="utf-8")


def _manifest_lists_a_missing_file(root: pathlib.Path) -> None:
    with (root / MANIFEST).open("a", encoding="utf-8") as handle:
        handle.write(f"{'0' * 64}  src/gone.rs\n")


def _manifest_has_a_wrong_hash(root: pathlib.Path) -> None:
    path = root / MANIFEST
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(text[:1], "0" if text[:1] != "0" else "1", 1), encoding="utf-8")


def _a_cargo_lock_comes_back(root: pathlib.Path) -> None:
    content = b"version = 4\n"
    (root / COPY / "Cargo.lock").write_bytes(content)
    with (root / MANIFEST).open("a", encoding="utf-8") as handle:
        handle.write(f"{hashlib.sha256(content).hexdigest()}  Cargo.lock\n")


def _a_symlinked_file(root: pathlib.Path) -> None:
    (root / COPY / "src/alias.rs").symlink_to(root / COPY / "src/lib.rs")


@pytest.mark.parametrize(
    "why, mutate, named",
    [
        ("改一个字节", _flip_a_byte, "src/lib.rs"),
        ("少一个文件", _delete_a_file, "tests/golden.rs"),
        ("多一个文件", _add_a_file, "src/extra.rs"),
        ("清单漏一项", _manifest_forgets_a_file, "src/lib.rs"),
        ("清单多一项", _manifest_lists_a_missing_file, "src/gone.rs"),
        ("清单里哈希错了", _manifest_has_a_wrong_hash, "Cargo.toml"),
        ("cargo 生成的 Cargo.lock 回到副本里（连清单也补上了）", _a_cargo_lock_comes_back, "Cargo.lock"),
        ("符号链接", _a_symlinked_file, "src/alias.rs"),
    ],
)
def test_the_check_goes_red_on_every_way_the_copy_and_the_manifest_can_drift_apart(
    tmp_path, capsys, why, mutate, named
):
    root = fresh_tree(tmp_path)
    capsys.readouterr()
    assert TOOL.main(["--check"], root=root) == 0
    mutate(root)
    capsys.readouterr()
    assert TOOL.main(["--check"], root=root) == 1, why
    first, out = verdict(capsys)
    assert first.startswith("FAIL "), first
    assert named in out, f"{why}：没点名 {named}：{out}"


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda good: "not a hash line\n", id="一行不合格"),
        pytest.param(lambda good: f"{'A' * 64}  src/lib.rs\n", id="哈希是大写"),
        pytest.param(lambda good: f"{'a' * 64}  src/lib.rs\n{'b' * 64}  src/lib.rs\n", id="路径写了两遍"),
        pytest.param(lambda good: f"{'a' * 64}  ../outside.rs\n", id="路径带 .."),
        pytest.param(lambda good: f"{'a' * 64}  /etc/passwd\n", id="绝对路径"),
        pytest.param(lambda good: "", id="清单是空的"),
        pytest.param(lambda good: good + "垃圾一行\n", id="好清单的末尾混进一行不合格的"),
        pytest.param(lambda good: good.replace(good[:64], good[:64].upper(), 1), id="一个文件的哈希写成大写"),
    ],
)
def test_a_manifest_that_cannot_be_read_strictly_is_blocked_not_skipped(tmp_path, capsys, bad):
    root = fresh_tree(tmp_path)
    good = (root / MANIFEST).read_text(encoding="utf-8")
    (root / MANIFEST).write_text(bad(good), encoding="utf-8")
    capsys.readouterr()
    assert TOOL.main(["--check"], root=root) == 2
    first, _ = verdict(capsys)
    assert first.startswith("BLOCKED "), first


def test_the_check_is_blocked_when_there_is_no_manifest_or_no_copy(tmp_path, capsys):
    root = fresh_tree(tmp_path)
    (root / MANIFEST).unlink()
    assert TOOL.main(["--check"], root=root) == 2
    root = fresh_tree(tmp_path / "second")
    shutil.rmtree(root / COPY)
    assert TOOL.main(["--check"], root=root) == 2
    assert capsys.readouterr().out.count("BLOCKED ") == 2


def test_the_usage_errors_are_blocked(tmp_path, capsys):
    for argv in ([], ["--nope"], ["a.crate", "b.crate"], ["--online", "--index"], ["--online", "stray"]):
        assert TOOL.main(argv, root=tmp_path) == 2, argv
    assert capsys.readouterr().out.count("BLOCKED ") == 5
    assert TOOL.main([str(tmp_path / "missing.crate")], root=tmp_path) == 2


# ───────────────────────── --online：对一个本机起的假 registry ─────────────────────────


class FakeRegistry:
    """一个最小的稀疏 registry：config.json、索引条目、.crate 下载。记下每个请求带的 Authorization。"""

    def __init__(
        self, crate: bytes, *, version: str = "0.1.0", cksum: str | None = None, yanked: bool = False
    ):
        self.seen: list[tuple[str, str | None]] = []
        self.routes: dict[str, bytes] = {}
        self.redirects: dict[str, str] = {}
        registry = self
        record = {
            "name": "docc-kabi",
            "vers": version,
            "deps": [],
            "cksum": cksum or hashlib.sha256(crate).hexdigest(),
            "yanked": yanked,
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                registry.seen.append((self.path, self.headers.get("Authorization")))
                if self.path in registry.redirects:
                    self.send_response(302)
                    self.send_header("Location", registry.redirects[self.path])
                    self.end_headers()
                    return
                body = registry.routes.get(self.path)
                self.send_response(200 if body is not None else 404)
                self.end_headers()
                self.wfile.write(body or b"")

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        self.routes["/config.json"] = json.dumps({"dl": f"{self.url}dl", "api": self.url}).encode()
        self.routes["/do/cc/docc-kabi"] = (
            json.dumps({**record, "vers": "0.0.9"}) + "\n" + json.dumps(record) + "\n"
        ).encode()
        self.routes[f"/dl/docc-kabi/{version}/download"] = crate
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@pytest.fixture(autouse=True)
def _no_proxy_for_loopback(monkeypatch):
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)


def _crate_for(tmp_path: pathlib.Path, files: dict[str, bytes] | None = None) -> tuple[pathlib.Path, bytes]:
    root = fresh_tree(tmp_path)
    return root, crate_bytes({**(files or CRATE_FILES), **GENERATED_FILES})


def test_online_passes_when_the_published_crate_is_the_copy(tmp_path, capsys):
    root, crate = _crate_for(tmp_path)
    with FakeRegistry(crate) as registry:
        capsys.readouterr()
        assert TOOL.main(["--online", "--index", registry.url], root=root, environ={}) == 0
    first, _ = verdict(capsys)
    assert first.startswith("PASS "), first


def test_online_reads_the_index_address_from_the_cargo_config(tmp_path, capsys):
    root, crate = _crate_for(tmp_path)
    with FakeRegistry(crate) as registry:
        index = registry.url.rstrip("/")
        (root / ".cargo").mkdir()
        (root / ".cargo/config.toml").write_text(
            '# 注释里的 index = "sparse+http://wrong.invalid/"\n'
            '[registries.other]\nindex = "sparse+http://other.invalid/"\n'
            f'[registries.calculet]\n# 下面这条是真的\nindex = "sparse+{index}"\n'
            'credential-provider = "cargo:token"\n',
            encoding="utf-8",
        )
        assert TOOL.main(["--online"], root=root, environ={}) == 0, capsys.readouterr().out


def test_online_reports_which_files_changed_when_the_published_crate_differs(tmp_path, capsys):
    root, _ = _crate_for(tmp_path)
    published = crate_bytes(
        {**CRATE_FILES, "src/lib.rs": b"pub const ANSWER: u32 = 43;\n", "src/new.rs": b"// n\n"}
    )
    with FakeRegistry(published) as registry:
        capsys.readouterr()
        assert TOOL.main(["--online", "--index", registry.url], root=root, environ={}) == 1
    first, out = verdict(capsys)
    assert first.startswith("FAIL "), first
    assert "src/lib.rs：内容变了" in out and "src/new.rs：副本里没有" in out
    assert "README" not in out and "Cargo.toml" not in out, "没变的文件不报"


def test_online_save_keeps_the_download_so_the_copy_can_be_remade_from_it(tmp_path, capsys):
    root, _ = _crate_for(tmp_path)
    published = crate_bytes({**CRATE_FILES, "src/lib.rs": b"pub const ANSWER: u32 = 43;\n"})
    saved = tmp_path / "published.crate"
    with FakeRegistry(published) as registry:
        assert (
            TOOL.main(["--online", "--index", registry.url, "--save", str(saved)], root=root, environ={}) == 1
        )
    assert saved.read_bytes() == published
    assert TOOL.main([str(saved)], root=root) == 0
    capsys.readouterr()
    assert TOOL.main(["--check"], root=root) == 0
    with FakeRegistry(published) as registry:
        assert TOOL.main(["--online", "--index", registry.url], root=root, environ={}) == 0


def test_online_fails_when_the_download_does_not_match_the_checksum_in_the_index(tmp_path, capsys):
    root, crate = _crate_for(tmp_path)
    with FakeRegistry(crate, cksum="0" * 64) as registry:
        capsys.readouterr()
        assert TOOL.main(["--online", "--index", registry.url], root=root, environ={}) == 1
    first, out = verdict(capsys)
    assert first.startswith("FAIL ") and "校验和" in first, first
    assert "0" * 64 in out


def test_online_is_blocked_when_it_cannot_judge(tmp_path, capsys):
    root, crate = _crate_for(tmp_path)
    capsys.readouterr()
    with FakeRegistry(crate, version="0.2.0") as registry:  # 索引里没有副本的这一版
        assert TOOL.main(["--online", "--index", registry.url], root=root, environ={}) == 2
    with FakeRegistry(crate) as registry:
        registry.routes.pop("/config.json")  # 索引不对：回 404
        assert TOOL.main(["--online", "--index", registry.url], root=root, environ={}) == 2
    with socket.socket() as closed:  # 没人听的端口
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    assert TOOL.main(["--online", "--index", f"http://127.0.0.1:{port}/"], root=root, environ={}) == 2
    assert TOOL.main(["--online", "--index", "file:///etc/"], root=root, environ={}) == 2
    assert capsys.readouterr().out.count("BLOCKED ") == 4


def test_online_sends_the_token_only_as_a_request_header_and_never_prints_it(tmp_path, capsys):
    root, crate = _crate_for(tmp_path)
    bearer = "Bearer s3cr3t-t0ken-value"
    with FakeRegistry(crate) as registry:
        capsys.readouterr()
        environ = {"CARGO_REGISTRIES_CALCULET_TOKEN": bearer}
        assert TOOL.main(["--online", "--index", registry.url], root=root, environ=environ) == 0
        assert TOOL.main(["--online", "--index", registry.url], root=root, environ={}) == 0
    out = capsys.readouterr().out
    assert "s3cr3t" not in out
    with_token = [auth for _, auth in registry.seen[: len(registry.seen) // 2]]
    without = [auth for _, auth in registry.seen[len(registry.seen) // 2 :]]
    assert with_token and all(auth == bearer for auth in with_token)
    assert without and all(auth is None for auth in without)


def test_online_error_text_does_not_carry_the_token_either(tmp_path, capsys):
    root, crate = _crate_for(tmp_path)
    bearer = "Bearer s3cr3t-t0ken-value"
    with FakeRegistry(crate) as registry:
        registry.routes.pop("/do/cc/docc-kabi")
        capsys.readouterr()
        assert (
            TOOL.main(
                ["--online", "--index", registry.url],
                root=root,
                environ={"CARGO_REGISTRIES_CALCULET_TOKEN": bearer},
            )
            == 2
        )
    assert "s3cr3t" not in capsys.readouterr().out


def test_online_does_not_send_the_token_to_another_host_after_a_redirect(tmp_path, capsys):
    root, crate = _crate_for(tmp_path)
    bearer = "Bearer s3cr3t-t0ken-value"
    with FakeRegistry(crate) as home, FakeRegistry(crate) as elsewhere:
        elsewhere.routes["/config.json"] = json.dumps({"dl": f"{home.url}dl"}).encode()
        home.redirects["/config.json"] = f"{elsewhere.url}config.json"
        capsys.readouterr()
        environ = {"CARGO_REGISTRIES_CALCULET_TOKEN": bearer}
        assert TOOL.main(["--online", "--index", home.url], root=root, environ=environ) == 0
    assert elsewhere.seen == [("/config.json", None)], "跳到别的主机的请求不带令牌"
    assert ("/do/cc/docc-kabi", bearer) in home.seen, "原来的主机照样带"
