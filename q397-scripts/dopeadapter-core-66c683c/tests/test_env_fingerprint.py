"""tools/env_fingerprint.py：版本指纹脚本的测试。

指纹每个上板关口与离线关口都记，所以守三件事：缺的字段照样占一行、值是 absent（不猜）；令牌与口令一个字
都不打出来；同一环境两次输出逐字相同（才能逐行对）。
子进程那几条按真实用法跑 `python -I`（隔离模式）；要造「什么都没装」的环境就再加 `-S`（不加载
site-packages），torch、Triton、dopeadapter 便都装不到，与这台机器上实际装了什么无关。
令牌形状的值在运行时拼，不以字面量写在源码里：推送前的泄漏扫描按文本匹配，写成字面量会把推送拦下。

**测试不执行刚写出来的可执行文件。** macOS 的 Gatekeeper（syspolicyd）对每个新写出来的可执行文件，
第一次执行时要扫一遍：联网查公证、再过 XProtect，这个队列全机共用（cargo 的构建脚本、
别的测试编出来的二进制都在里面排队），机器忙的时候一次要几秒到几十秒；指纹脚本查 `--version`
的超时是 30 秒，超了就记 absent，写个假 rustc 再立刻执行的测试便偶发失败（单跑几乎总过）。
所以这里的假工具不写文件，只做符号链接指到本来就在的程序（解释器、`false`）：
符号链接不是新的可执行文件，执行的是早被扫过的目标。要看「传给子进程的是什么」的，
截住 `subprocess.run` 看参数。
"""

import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import shutil
import stat
import subprocess
import sys
import types
import venv

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "env_fingerprint.py"

KNOWN_ENV = [
    "DOPE_EAGER",
    "TORCH_DOPE_BACKEND",
    "TORCH_DOPE_BOARD",
    "TORCH_DOPE_BOARD_LOCK",
    "TORCH_DOPE_JOURNAL",
    "TORCH_DOPE_POOL_BYTES",
    "TORCH_DOPE_WAIT_S",
    "TORCH_DOPE_FALLBACK",
]
FIELDS = [
    "python",
    "python.prefix",
    "torch",
    "triton",
    "dopeadapter",
    "dopeadapter.source",
    "libdocc.sha256",
    "calt.sha256",
    "rustc",
    "cargo",
    *KNOWN_ENV,
]
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _tool():
    spec = importlib.util.spec_from_file_location("env_fingerprint", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(env: dict[str, str], *flags: str) -> subprocess.CompletedProcess[str]:
    """按真实用法跑脚本：隔离模式；env 原样交给子进程，不继承当前环境。"""
    return subprocess.run(
        [sys.executable, "-I", *flags, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=120
    )


def _rows(stdout: str) -> list[tuple[str, str]]:
    rows = []
    for line in stdout.splitlines():
        name, sep, value = line.partition("=")
        assert sep, f"不是「字段=值」的形状：{line!r}"
        rows.append((name, value))
    return rows


def _install_record(site: pathlib.Path, name: str, version: str, direct_url: dict | None = None) -> None:
    """在 site 里造一份装包元数据（dist-info）；direct_url 给了就连同 PEP 610 的记录一起写。"""
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8"
    )
    if direct_url is not None:
        (info / "direct_url.json").write_text(json.dumps(direct_url), encoding="utf-8")


def _stock_tool(directory: pathlib.Path, name: str, target: str) -> pathlib.Path:
    """在 directory 里放一个叫 name 的符号链接，指到本来就在的程序 target（见模块文档）。"""
    link = directory / name
    link.symlink_to(target)
    return link


def _version_line(program: str) -> str:
    """`program --version` 的首行：被测脚本取的就是它（执行的是早被扫过的程序，不慢）。"""
    done = subprocess.run([program, "--version"], capture_output=True, text=True, check=True, timeout=120)
    return done.stdout.splitlines()[0].strip()


def _failing_program() -> str:
    """一个本来就在、`--version` 也以非 0 退出的程序：`false`（macOS 与 Linux 都有）。"""
    found = shutil.which("false")
    if found is None:  # 没有就是环境不对，不是测试可以绕过去的事
        pytest.fail("找不到 false：造不出「跑不通」的工具")
    return found


class _FakeSubprocess:
    """顶替被测脚本里的 `subprocess` 模块：`run` 不执行任何东西，记下命令行与环境，回一份给定的输出。"""

    SubprocessError = subprocess.SubprocessError

    def __init__(self, stdout: str, returncode: int = 0):
        self.stdout, self.returncode = stdout, returncode
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def run(self, argv: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), dict(kwargs["env"])))
        return subprocess.CompletedProcess(argv, self.returncode, stdout=self.stdout, stderr="")


def _git(repo: pathlib.Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    done = subprocess.run(
        ["git", "-C", str(repo), *identity, *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _token_shaped() -> dict[str, str]:
    """各种形状的凭据：名字带 TOKEN 的、值长得像令牌的、带口令的 URL；有的在前缀家族里，有的不在。"""
    return {
        "DOPE_REGISTRY_TOKEN": "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8",
        "TORCH_DOPE_PASSWORD": "hunter2-hunter2",
        "TORCH_DOPE_NOTE": "gl" + "pat-" + "Zy9Xw8Vu7Ts6Rq5Po4Nm",
        "DOPE_MIRROR": "https://" + "builder" + ":" + "pw-0123456789" + "@mirror.example.invalid/simple",
        "DOPE_OPAQUE": "x7Kq2" * 8,
        "CARGO_REGISTRIES_GITEA_TOKEN": "Bearer " + "c2VjcmV0LXRva2Vu0123456789abcdef",
    }


# ---- 三条必备 ----


def test_prints_every_field_even_when_absent():
    """空环境里每个字段都有一行；没有的是 absent，不是缺行，也不是猜出来的默认值。"""
    done = _run({}, "-S")
    assert done.returncode == 0, done.stderr
    rows = _rows(done.stdout)
    assert [name for name, _ in rows] == FIELDS
    values = dict(rows)
    assert values["python"] == platform.python_version()
    assert values["python.prefix"] != "absent"
    missing = [name for name in FIELDS if name not in ("python", "python.prefix", "dopeadapter.source")]
    assert {name: values[name] for name in missing} == dict.fromkeys(missing, "absent")
    assert values["dopeadapter.source"].startswith("absent：")  # 来源字段写明为什么读不出，不是裸的 absent


def test_never_prints_secret_values():
    """环境里放着形如令牌的变量，输出里没有它们的值；前缀家族里的留一行 <redacted>，家族外的连名字都不打。"""
    hidden = _token_shaped()
    env = {"PATH": os.environ.get("PATH", ""), "DOPE_EAGER": "1", **hidden}
    done = _run(env)
    assert done.returncode == 0, done.stderr
    shown = done.stdout + done.stderr
    for name, value in hidden.items():
        for piece in (value, value.split()[-1], value.split(":")[-1].split("@")[0]):
            assert piece not in shown, f"{name} 的值露出来了：{piece[:4]}…"
    rows = dict(_rows(done.stdout))
    assert rows["DOPE_EAGER"] == "1"
    for name in hidden:
        if name.startswith(("DOPE_", "TORCH_DOPE_")):
            assert rows[name] == "<redacted>"
        else:
            assert name not in rows


def test_output_does_not_depend_on_how_the_interpreter_is_spelled(tmp_path):
    """同一个环境，用 `python` 还是 `python3` 起，指纹逐字相同：关口之间要逐行对，不能因写法不同对不上。

    不加 `-S`：venv 的根（sys.prefix）要经 site 处理才指向它，加了 `-S` 看到的是基础安装；新造的 venv 里
    什么包也没装，所以 torch 等字段与这台机器上装了什么无关。
    """
    venv.EnvBuilder(with_pip=False, symlinks=True).create(tmp_path / "env")
    spellings = [tmp_path / "env" / "bin" / name for name in ("python", "python3")]
    assert all(path.exists() for path in spellings)
    outputs = [
        subprocess.run([str(path), "-I", str(SCRIPT)], env={}, capture_output=True, text=True, timeout=120)
        for path in spellings
    ]
    assert outputs[0].returncode == outputs[1].returncode == 0, outputs[0].stderr + outputs[1].stderr
    assert outputs[0].stdout == outputs[1].stdout
    assert dict(_rows(outputs[0].stdout))["python.prefix"] == str(tmp_path / "env")


@pytest.mark.parametrize("flags", [(), ("-S",)])
def test_output_is_stable(flags):
    """同一环境两次输出逐字相同：指纹要能逐行对，所以没有时间、进程号这类会变的东西。"""
    env = {"PATH": os.environ.get("PATH", ""), "DOPE_EAGER": "1", "TORCH_DOPE_BACKEND": "host", "DOPE_X": "y"}
    first, second = _run(env, *flags), _run(env, *flags)
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert first.stdout.strip()
    assert first.stdout == second.stdout


# ---- 各字段怎么取 ----


def test_known_variables_are_verbatim_and_other_prefixed_ones_follow_sorted():
    """已知的八个环境变量值原样打出；别的带这两个前缀的跟在后面按名字排序；不带这两个前缀的不看。"""
    env = {
        "DOPE_EAGER": "1",
        "TORCH_DOPE_POOL_BYTES": "1073741824",
        "TORCH_DOPE_JOURNAL": "/var/tmp/journal-0042",
        "TORCH_DOPE_ZETA": "z",
        "DOPE_ALPHA": "a",
        "DOPE_EMPTY": "",
        "DOPEADAPTER_BOARD_WINDOW": "yes",
        "UNRELATED": "x",
    }
    rows = _rows(_run(env, "-S").stdout)
    values = dict(rows)
    assert values["DOPE_EAGER"] == "1"
    assert values["TORCH_DOPE_POOL_BYTES"] == "1073741824"
    assert values["TORCH_DOPE_JOURNAL"] == "/var/tmp/journal-0042"
    assert values["TORCH_DOPE_BACKEND"] == "absent"
    assert [name for name, _ in rows][len(FIELDS) :] == ["DOPE_ALPHA", "DOPE_EMPTY", "TORCH_DOPE_ZETA"]
    assert values["DOPE_EMPTY"] == ""
    assert "DOPEADAPTER_BOARD_WINDOW" not in values and "UNRELATED" not in values


def test_a_value_with_a_newline_still_takes_exactly_one_line():
    """一个字段永远只占一行：值里的换行转成 \\x0a，伪造不出另一行「字段=值」。"""
    done = _run({"DOPE_NOTE": "first\nTORCH_DOPE_BACKEND=forged"}, "-S")
    assert done.returncode == 0, done.stderr
    rows = _rows(done.stdout)
    assert len(done.stdout.splitlines()) == len(FIELDS) + 1
    assert dict(rows)["DOPE_NOTE"] == "first\\x0aTORCH_DOPE_BACKEND=forged"
    assert dict(rows)["TORCH_DOPE_BACKEND"] == "absent"


@pytest.mark.parametrize("name", KNOWN_ENV)
def test_the_eight_known_variables_are_never_hidden_by_their_names(name):
    """名字里有没有「像凭据的词」是启发式的：核对要用的那八个变量，名字这一关永远放过去。"""
    assert dict(_tool().env_rows({name: "1"}))[name] == "1"


def test_library_fingerprints_are_the_sha256_of_the_files_the_environment_names(tmp_path):
    """libdocc 与 calt 薄封装：环境变量指到哪个文件就取哪个文件的 sha256；指不到就是 absent。"""
    docc, calt = tmp_path / "libdocc.so", tmp_path / "libcalt.so"
    docc.write_bytes(b"docc-bytes")
    calt.write_bytes(b"calt-bytes" * 100_000)
    rows = dict(_rows(_run({"DOCC_LIB": str(docc), "CALT_LIB": str(calt)}, "-S").stdout))
    assert rows["libdocc.sha256"] == hashlib.sha256(b"docc-bytes").hexdigest()
    assert rows["calt.sha256"] == hashlib.sha256(b"calt-bytes" * 100_000).hexdigest()
    gone = {"DOCC_LIB": str(tmp_path / "nowhere.so"), "CALT_LIB": str(tmp_path)}  # 不存在的文件、目录
    rows = dict(_rows(_run(gone, "-S").stdout))
    assert rows["libdocc.sha256"] == rows["calt.sha256"] == "absent"


def test_rust_toolchain_comes_from_path_and_failures_are_absent(tmp_path):
    """rustc 与 cargo 只按 PATH 找、取 --version 的首行；跑不通（退出码非 0）就是 absent。

    PATH 里的 rustc 是指到解释器的符号链接（`--version` 打一行版本、退出码 0），cargo 指到 `false`
    （退出码 1）。
    """
    _stock_tool(tmp_path, "rustc", sys.executable)
    _stock_tool(tmp_path, "cargo", _failing_program())
    rows = dict(_rows(_run({"PATH": str(tmp_path)}, "-S").stdout))
    assert rows["rustc"] == _version_line(sys.executable)
    assert rows["cargo"] == "absent"


def test_only_the_first_line_of_the_version_output_is_taken(tmp_path, monkeypatch):
    """`--version` 打好几行（编译器常这样）时只取首行；不真执行什么，截住 subprocess.run 给一份多行输出。"""
    tool = _tool()
    _stock_tool(tmp_path, "rustc", sys.executable)  # 要在 PATH 里找得到；run 被截住，不会真执行
    monkeypatch.setattr(
        tool, "subprocess", _FakeSubprocess(stdout="rustc 9.9.9 (fake 2026-01-01)\nhost: x\nrelease: 9.9.9\n")
    )
    assert tool.tool_version("rustc", {"PATH": str(tmp_path)}) == "rustc 9.9.9 (fake 2026-01-01)"


def test_a_tool_that_exits_nonzero_is_absent_even_if_it_printed_a_version(tmp_path, monkeypatch):
    """退出码非 0 就是 absent，哪怕它先打了一行像版本的东西；run 被截住，给「打了版本、退出码 1」。"""
    tool = _tool()
    _stock_tool(tmp_path, "cargo", sys.executable)
    monkeypatch.setattr(tool, "subprocess", _FakeSubprocess(stdout="cargo 9.9.9 (broken)\n", returncode=1))
    assert tool.tool_version("cargo", {"PATH": str(tmp_path)}) == "absent"


def test_asking_for_the_rust_version_never_lets_rustup_install_a_toolchain(tmp_path, monkeypatch):
    """读指纹不许有副作用：rustup 的代理遇到「钉住的工具链没装」会联网自动装，查版本时要把这条关掉。

    不真执行什么：截住 `subprocess.run`，看被测脚本交给子进程的命令行与环境。
    """
    tool = _tool()
    rustc = _stock_tool(tmp_path, "rustc", sys.executable)
    fake = _FakeSubprocess(stdout="rustc 9.9.9 (fake 2026-01-01)\n")
    monkeypatch.setattr(tool, "subprocess", fake)
    # 环境里即使有人设了 1，查版本时也按 0 来；调用方给的环境字典不被改
    environ = {"PATH": str(tmp_path), "RUSTUP_AUTO_INSTALL": "1"}
    assert tool.tool_version("rustc", environ) == "rustc 9.9.9 (fake 2026-01-01)"
    ((argv, env),) = fake.calls
    assert argv == [str(rustc), "--version"]
    assert env["RUSTUP_AUTO_INSTALL"] == "0" and env["PATH"] == str(tmp_path)
    assert environ == {"PATH": str(tmp_path), "RUSTUP_AUTO_INSTALL": "1"}


def test_a_missing_path_means_not_found_whatever_the_platform_default_is(tmp_path, monkeypatch):
    """没有 PATH 就是找不到：不退到平台默认的搜索目录，否则空环境里的结果会随机器而变。"""
    _stock_tool(tmp_path, "rustc", sys.executable)
    monkeypatch.delenv("PATH", raising=False)
    monkeypatch.setattr(os, "defpath", str(tmp_path))
    if hasattr(os, "confstr"):
        monkeypatch.setattr(os, "confstr", lambda name: str(tmp_path))
    assert _tool().tool_version("rustc", {}) == "absent"
    assert _tool().tool_version("rustc", {"PATH": str(tmp_path)}) == _version_line(sys.executable)


def test_versions_come_from_install_metadata_not_from_importing(tmp_path, monkeypatch):
    """torch 与 Triton 的版本读装包元数据：不 import 它们（import 会触发自动加载的后端）；没装是 absent。"""
    _install_record(tmp_path, "torch", "9.9.9+cpu")
    _install_record(tmp_path, "triton", "8.8.8")
    monkeypatch.syspath_prepend(str(tmp_path))
    tool = _tool()
    assert tool.package_version("torch") == "9.9.9+cpu"
    assert tool.package_version("triton") == "8.8.8"
    assert tool.package_version("no-such-distribution-installed-here") == "absent"


@pytest.mark.parametrize(
    ("direct_url", "expected"),
    [
        ({"url": "file:///x", "vcs_info": {"vcs": "git", "commit_id": COMMIT}}, COMMIT),
        ({"url": "file:///x", "vcs_info": {"vcs": "git", "commit_id": "main"}}, "absent"),  # 不是提交号
        (
            {"url": "file:///x.whl", "archive_info": {"hashes": {"sha256": "ab"}}},
            "absent",
        ),  # 轮子文件不记提交
        ({"url": "file:///x", "dir_info": {}}, "absent"),  # 非可编辑的本地目录：装的是当时的拷贝
        (None, "absent"),  # 没有 direct_url.json
    ],
)
def test_dopeadapter_commit_is_what_the_install_record_says(tmp_path, monkeypatch, direct_url, expected):
    """按提交装的，提交号取装包记录（PEP 610）里的；记录没有或不像提交号、核心也读不出，就是 absent。"""
    _install_record(tmp_path, "dopeadapter", "0.0.1", direct_url)
    monkeypatch.syspath_prepend(str(tmp_path))
    _fake_core(monkeypatch, None)  # 核心读不出自己的提交：只看装包记录
    assert _tool().dopeadapter_commit(os.environ) == expected


def test_reading_the_checkout_never_runs_a_hook_the_checkout_configures(tmp_path, monkeypatch):
    """`git status` 会执行检出自己配置的 core.fsmonitor 钩子：指纹只读检出，不能因此跑起别人写的命令。"""
    if shutil.which("git") is None:
        pytest.skip("没有 git，造不出检出")
    repo, site, marker = tmp_path / "checkout", tmp_path / "site", tmp_path / "hook-ran"
    repo.mkdir()
    site.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("1", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "x")
    hook = tmp_path / "hook.sh"
    hook.write_text(f'#!/bin/sh\ntouch "{marker}"\nprintf "\\0"\n', encoding="utf-8")
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    _git(repo, "config", "core.fsmonitor", str(hook))
    _install_record(site, "dopeadapter", "0.0.1", {"url": repo.as_uri(), "dir_info": {"editable": True}})
    monkeypatch.syspath_prepend(str(site))
    _fake_core(monkeypatch, None)
    assert _tool().dopeadapter_commit(os.environ) == _git(repo, "rev-parse", "HEAD")
    assert not marker.exists(), "检出里配置的钩子被执行了"


def test_dopeadapter_commit_of_an_editable_install_is_the_checkout_head(tmp_path, monkeypatch):
    """可编辑安装：取检出处的 HEAD；有未提交改动（已跟踪的文件）加 +dirty。"""
    if shutil.which("git") is None:
        pytest.skip("没有 git，造不出检出")
    repo, site = tmp_path / "checkout", tmp_path / "site"
    repo.mkdir()
    site.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("1", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "x")
    head = _git(repo, "rev-parse", "HEAD")
    _install_record(site, "dopeadapter", "0.0.1", {"url": repo.as_uri(), "dir_info": {"editable": True}})
    monkeypatch.syspath_prepend(str(site))
    _fake_core(monkeypatch, None)
    tool = _tool()
    assert tool.dopeadapter_commit(os.environ) == head
    (repo / "a.txt").write_text("2", encoding="utf-8")
    assert tool.dopeadapter_commit(os.environ) == head + "+dirty"
    # 同一个检出，装包记录却不是可编辑的（本地目录装进去的是当时的拷贝）：现在的 HEAD 说明不了它，不取
    copied = tmp_path / "copied-site"
    copied.mkdir()
    _install_record(copied, "dopeadapter", "0.0.1", {"url": repo.as_uri(), "dir_info": {}})
    monkeypatch.syspath_prepend(str(copied))
    assert tool.dopeadapter_commit(os.environ) == "absent"


def _fake_core(monkeypatch, info):
    """顶替核心的门面 `dopeadapter.eager`：`build_info()` 回 info；info 是 None 就是没有这个函数。"""
    module = types.ModuleType("dopeadapter.eager")
    if info is not None:
        module.build_info = lambda: info
    monkeypatch.setitem(sys.modules, "dopeadapter.eager", module)


def _fake_core_raising(monkeypatch, error):
    module = types.ModuleType("dopeadapter.eager")

    def build_info():
        raise error

    module.build_info = build_info
    monkeypatch.setitem(sys.modules, "dopeadapter.eager", module)


CORE = {"version": "0.0.1", "core_commit": COMMIT, "dort_commit": "f" * 40, "dort_linked": True}


@pytest.mark.parametrize(
    "direct_url",
    [
        {
            "url": "file:///x.whl",
            "archive_info": {"hashes": {"sha256": "ab"}},
        },  # 部署用的本地轮子：记录里没有提交
        {"url": "file:///x", "dir_info": {}},  # 非可编辑的本地目录
        {"url": "file:///x", "vcs_info": {"vcs": "git", "commit_id": "main"}},  # 不像提交号
        None,  # 没有 direct_url.json
    ],
)
def test_an_install_record_without_a_commit_falls_back_to_what_the_core_reports_about_itself(
    tmp_path, monkeypatch, direct_url
):
    """部署的轮子是文件装的、装包记录里没有提交：取核心自报的 `build_info()["core_commit"]`，来源字段写明。"""
    _install_record(tmp_path, "dopeadapter", "0.0.1", direct_url)
    monkeypatch.syspath_prepend(str(tmp_path))
    _fake_core(monkeypatch, CORE)
    tool = _tool()
    assert tool.dopeadapter_commit(os.environ) == COMMIT
    assert dict(tool.collect(os.environ))["dopeadapter.source"] == "core-build-info"


def test_the_core_is_asked_even_when_no_distribution_record_exists_at_all(tmp_path, monkeypatch):
    """装包元数据整个没有（从源码树直接 import 的）：核心自己报的提交照样取。"""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError(name)),
    )
    _fake_core(monkeypatch, CORE)
    tool = _tool()
    assert tool.dopeadapter_commit(os.environ) == COMMIT
    assert dict(tool.collect(os.environ))["dopeadapter.source"] == "core-build-info"


def test_the_install_record_wins_over_the_core_and_says_where_it_came_from(tmp_path, monkeypatch):
    """装包记录里有提交（按提交装的）就用它，不去问核心；来源字段写 install-record。"""
    other = "fedcba9876543210fedcba9876543210fedcba98"
    _install_record(
        tmp_path,
        "dopeadapter",
        "0.0.1",
        {"url": "file:///x", "vcs_info": {"vcs": "git", "commit_id": COMMIT}},
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    _fake_core(monkeypatch, {**CORE, "core_commit": other})
    tool = _tool()
    assert tool.dopeadapter_commit(os.environ) == COMMIT
    assert dict(tool.collect(os.environ))["dopeadapter.source"] == "install-record"


def test_an_editable_install_reads_the_checkout_and_says_so(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("没有 git，造不出检出")
    repo, site = tmp_path / "checkout", tmp_path / "site"
    repo.mkdir()
    site.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("1", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "x")
    _install_record(site, "dopeadapter", "0.0.1", {"url": repo.as_uri(), "dir_info": {"editable": True}})
    monkeypatch.syspath_prepend(str(site))
    _fake_core(monkeypatch, {**CORE, "core_commit": "e" * 40})
    tool = _tool()
    assert tool.dopeadapter_commit(os.environ) == _git(repo, "rev-parse", "HEAD")
    assert dict(tool.collect(os.environ))["dopeadapter.source"] == "editable-checkout"


@pytest.mark.parametrize(
    ("info", "why"),
    [
        (None, "没有 build_info"),  # 核心太老：门面没有这个函数
        ({**CORE, "core_commit": None}, "core_commit"),  # 没有 git 的构建树读不到
        ({**CORE, "core_commit": "abc123"}, "core_commit"),  # 短的
        ({**CORE, "core_commit": COMMIT.upper()}, "core_commit"),  # 大写
        ({**CORE, "core_commit": COMMIT + "\n"}, "core_commit"),  # 带换行
        ({**CORE, "core_commit": 12345}, "core_commit"),  # 不是字符串
        ({"version": "0.0.1"}, "core_commit"),  # 没有这一项
        (["not", "a", "dict"], "不是字典"),
    ],
)
def test_a_core_that_cannot_report_a_proper_commit_leaves_the_field_absent_with_the_reason(
    tmp_path, monkeypatch, info, why
):
    _install_record(tmp_path, "dopeadapter", "0.0.1", {"url": "file:///x.whl", "archive_info": {}})
    monkeypatch.syspath_prepend(str(tmp_path))
    _fake_core(monkeypatch, info)
    tool = _tool()
    rows = dict(tool.collect(os.environ))
    assert rows["dopeadapter"] == "absent"
    assert rows["dopeadapter.source"].startswith("absent：") and why in rows["dopeadapter.source"]


def test_a_failing_or_missing_core_facade_is_absent_with_the_reason_never_a_crash(tmp_path, monkeypatch):
    _install_record(tmp_path, "dopeadapter", "0.0.1", None)
    monkeypatch.syspath_prepend(str(tmp_path))
    _fake_core_raising(monkeypatch, RuntimeError("boom"))
    rows = dict(_tool().collect(os.environ))
    assert rows["dopeadapter"] == "absent" and "RuntimeError" in rows["dopeadapter.source"]
    monkeypatch.setitem(sys.modules, "dopeadapter.eager", None)  # 导入就失败（没装核心）
    rows = dict(_tool().collect(os.environ))
    assert rows["dopeadapter"] == "absent" and rows["dopeadapter.source"].startswith("absent：")


@pytest.mark.parametrize(
    ("name", "value", "hidden"),
    [
        ("DOPE_EAGER", "1", False),
        ("TORCH_DOPE_BACKEND", "board", False),
        ("TORCH_DOPE_BOARD_LOCK", "/run/lock/board.lock", False),
        ("TORCH_DOPE_JOURNAL", "/var/tmp/journal/2026-10-26T10-00-00-run-0042", False),
        ("TORCH_DOPE_NOTE", "two words and a (paren)", False),
        ("DOPE_API_KEY", "1", True),
        ("DOPE_TOKEN", "1", True),
        ("TORCH_DOPE_PASSWD", "1", True),
        ("TORCH_DOPE_AUTH", "1", True),
        ("DOPE_NOTE", "Bearer abcdefgh12345678", True),
        ("DOPE_NOTE", "https://" + "u" + ":" + "p" + "@host/path", True),
        ("DOPE_NOTE", "https://" + "tokenonly" + "@host/path", True),
        ("DOPE_NOTE", "hf" + "_" + "AbCdEfGhIjKlMnOp", True),
        ("DOPE_NOTE", "0123456789abcdef" * 4, True),
    ],
)
def test_values_that_look_like_credentials_are_hidden_and_ordinary_ones_are_not(name, value, hidden):
    """遮值只看名字与值的形状：宁可多遮，但日常要核对的取值（路径、数字、开关）得原样留着。"""
    assert dict(_tool().env_rows({name: value}))[name] == ("<redacted>" if hidden else value)
