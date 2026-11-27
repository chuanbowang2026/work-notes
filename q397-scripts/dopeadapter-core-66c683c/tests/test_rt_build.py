"""Python 门面的 Rust 扩展的构建配置守护：只读配置文件，不依赖扩展本身。

扩展没编出来、加载不了或过期时，tests/rt 被它自己的 conftest 挡在收集之外、只留一条红的守护（说怎么补），
`pytest tests` 里这个文件与别的目录的测试照常跑——所以它们必须不依赖扩展。

钉的是几条「改了就会悄悄变味」的约束：
  - wheel 不得 `panic = "abort"`：Rust 的 panic 要变成 Python 的 PanicException，不能带走整个解释器
    （vLLM 的引擎核心进程里一次 panic 不该就是进程暴毙）；
  - 门面 crate 里没有手写的 unsafe（输出拷一次给 Python，不做零拷贝，
    也就没有缓冲区协议的 unsafe）；
  - pyo3 精确钉在工作区、abi3-py310（Python 下界不动），各 crate 不另写版本；
    maturin 在 dev 依赖与 constraints.txt 里精确钉，两处同一个版本；
  - 编出来的 .so 不入库；CI 先装 Rust 再装包（装包要编扩展）；
  - import dopeadapter 不加载扩展（旧子包在没编扩展的环境里照样能 import）；
  - cargo 的几道门都带 `--locked`，并且之前先过一道离线的依赖预检（`require-rust-deps`）：workspace 的锁里
    有 Gitea cargo 仓库的包，新机器的缓存冷、又没有令牌时，没有这一道，
    人只会看到 cargo 那句难懂的报错；
  - 逐算子设备层的三个 crate（eager、eager-dlpack、eager-capi）：工作区成员的清单是钉死的；eager 只依赖
    thiserror、核心与 KABI 的正本 docc-kabi（它只经仓内副本 third_party/docc-kabi 进依赖图）；
    关守卫的特性 `unguarded` 只在 eager 里声明、不在它的默认特性里，没有任何产品依赖能
    开它；eager-dlpack 不设 Rust 测试目标；eager 的源码里没有 unsafe（放 DLPack capsule 里 unsafe 的只有
    eager-dlpack，放 C 接口里 unsafe 的只有 eager-capi），这两个 crate 里每一处 unsafe 的前一行都有
    `// SAFETY:` 说明不变量；eager-capi 自己的几条（依赖面、特性 c-symbols、每个入口都接住 panic）在
    tests/test_capi_build.py；
  - 核心钉的 dort：钉 40 位全长提交号、锁文件里 dort 的来源与清单一致；换钉那一步锁里只有 dort 仓出的包
    （dort 与同仓的 dort-batch-plan）的 `source` 行变，地址不变或在本机克隆与上游地址之间换——新 dort 的
    依赖闭包跟着变的那几步是明文记下的一次性过渡例外（`ONE_TIME_TRANSITIONS`），之后仍是这一条；dort 钉在
    上游 main 上，开发期间临时钉到本机克隆（过渡来源）的推送前由 `make push-ready` 查（不在 make check 里，见
    tests/test_push_ready.py）；backend-dort 对 dort 只开 `jit` 特性（根上不带 features）。
  - 守卫的开关：关守卫的 `Device::set_guard` 与存开关的字段 `guard_off` 只在 `unguarded` 特性后面，字段只在
    `set_guard` 里被写，产品代码里没有第二处能改它，也没有读环境变量的后门（扫 eager 的非测试源码）。
  - 开设备的入口：`facade::open_eager_device` 在门面里至多一次（接上门面之后恰好一次）；直接开会话的写法
    进不了门面；逐算子入口与壳里开会话、核状态、读版本字各有固定的次序；门面里 `eager.open("dort")` 的
    Linux 一臂也有固定的次序：参数与配置、窗口闸、问有没有已开的设备层，之后才建后端。

每条守护都写成对文本的纯函数，另有用例拿「写法不同、意思一样」的违规版本喂它，确认它红得起来
（只测标准写法的守护，换个等价写法就放过去了）；守卫开关这一条的违规版本用例只写了读环境变量那一支，
关守卫开关本身的几支暂时没有写，只有守护本身。
"""

import dataclasses
import difflib
import importlib.util
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import textwrap

import pytest
from test_core_dependencies import _code, _depth_change, declared_dependencies

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _load_tool(name: str):
    """按路径载入 tools/<名字>.py（tools 不是包）。"""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 读 dort 声明、读锁里 dort 的来源、上游地址：推送前检查（tools/push_ready.py）也用，
# 只在那里写一份，这里取来用。
_PUSH_READY = _load_tool("push_ready")
dort_declaration = _PUSH_READY.dort_declaration
dort_lock_source = _PUSH_READY.dort_lock_source
UPSTREAM_DORT = _PUSH_READY.UPSTREAM_DORT


def _cargo_tomls() -> list[pathlib.Path]:
    found = [ROOT / "Cargo.toml", *sorted(ROOT.glob("crates/*/Cargo.toml"))]
    assert len(found) >= 8, found  # 根、core、backend-fake、backend-dort、py、eager、eager-dlpack、eager-capi
    return found


def sets_panic_abort(text: str) -> bool:
    """文本里有没有把 panic 设成 abort。

    去掉注释、空白与引号再找 panic=abort：点号键、内联表、profile 表、rustflags 的各种写法都抓得住，
    注释里写的不算。
    """
    flat = re.sub(r"[\s\"']", "", re.sub(r"#.*", "", text))
    return "panic=abort" in flat


def test_the_panic_abort_check_catches_every_way_of_writing_it():
    for bad in (
        '[profile.release]\npanic = "abort"\n',
        '[profile.dev]\npanic="abort"\n',
        'profile.release.panic = "abort"\n',
        '[profile]\nrelease = { panic = "abort", lto = true }\n',
        '[build]\nrustflags = ["-C", "panic=abort"]\n',
        "[build]\nrustflags = ['-C panic=abort']\n",
        '[target.x]\nrustflags = ["-Cpanic=abort"]  # 链接用\n',
    ):
        assert sets_panic_abort(bad), bad
    for good in (
        '[profile.release]\npanic = "unwind"\n',
        '# panic = "abort" 不许设\n[profile.release]\nlto = true\n',
        "",
    ):
        assert not sets_panic_abort(good), good


def test_no_cargo_manifest_or_cargo_config_sets_panic_abort():
    files = [*_cargo_tomls(), *ROOT.glob(".cargo/config*")]
    for path in files:
        assert not sets_panic_abort(path.read_text(encoding="utf-8")), (
            f"{path.relative_to(ROOT)} 把 panic 设成了 abort："
            "wheel 里的 Rust panic 要变成 PanicException，不能带走进程"
        )


def uses_unsafe(source: str) -> bool:
    """Rust 源码里有没有 unsafe（去掉行注释与块注释，文档里提到这个词不算）。"""
    code = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.search(r"\bunsafe\b", re.sub(r"//.*", "", code)) is not None


def test_the_unsafe_check_sees_every_form_and_ignores_comments():
    for bad in (
        "fn f() { unsafe { g() } }",
        "#[unsafe(no_mangle)]\nfn f() {}",
        "unsafe impl Send for T {}",
        "/* 块注释 */ unsafe fn f() {}",
    ):
        assert uses_unsafe(bad), bad
    for good in (
        "// 没有 unsafe\nfn f() {}",
        "//! 不用 unsafe\n",
        "/* unsafe */ fn f() {}",
        "fn unsafely() {}",
    ):
        assert not uses_unsafe(good), good


def test_the_facade_crate_has_no_handwritten_unsafe():
    # crates/py 下的所有 Rust 源码，不只是 src/：build.rs 也算。
    sources = sorted((ROOT / "crates" / "py").rglob("*.rs"))
    assert sources, "crates/py 下没有源文件"
    for path in sources:
        assert not uses_unsafe(path.read_text(encoding="utf-8")), (
            f"{path.relative_to(ROOT)} 里有 unsafe（门面 crate 不该有）"
        )


LINUX_ONLY_DEPENDENCIES = "target.'cfg(target_os=\"linux\")'.dependencies"


def sections_declaring(manifest: str, name: str) -> list[str]:
    """清单里哪些表声明了依赖 `name`（去掉注释与空白；`[dependencies.name]` 与行内写法都算）。"""
    found: list[str] = []
    header = ""
    for raw in re.sub(r"#.*", "", manifest).splitlines():
        line = re.sub(r"\s", "", raw)
        if match := re.fullmatch(r"\[([^\[\]]+)\]", line):
            header = match.group(1)
            if header.endswith(f".{name}") and "dependencies" in header:
                found.append(header.removesuffix(f".{name}"))
        elif header.endswith("dependencies") and re.match(rf"{re.escape(name)}(\.|=)", line):
            found.append(header)
    return found


def test_the_section_check_sees_every_way_of_declaring_a_dependency():
    linux = "[target.'cfg(target_os = \"linux\")'.dependencies]\n"
    assert sections_declaring(linux + 'x = { path = "." }\n', "x") == [LINUX_ONLY_DEPENDENCIES]
    assert sections_declaring("[dependencies]\nx.workspace = true\n", "x") == ["dependencies"]
    assert sections_declaring("[dependencies.x]\npath = '.'\n", "x") == ["dependencies"]
    assert sections_declaring('[dev-dependencies]\nx = "1"\n', "x") == ["dev-dependencies"]
    assert sections_declaring("[target.'cfg(unix)'.dependencies]\nx = '1'\n", "x") == [
        "target.'cfg(unix)'.dependencies"
    ]
    assert sections_declaring("[dependencies]\n# x = '1'\nxy = '1'\n", "x") == []


def test_the_facade_depends_on_backend_dort_only_on_linux_and_never_on_dort_itself():
    # dort 在 macOS 上编不过：门面对 backend-dort 的依赖只许写在 Linux 的 target 依赖表里，
    # cfg 与 backend-dort 自己对 dort、libdope 的写法一字不差（两处一致）；
    # 门面自己不直接依赖 dort、libdope、calbin、docl，一切经 backend-dort 的 facade；calbin
    # （新 dort 的 `Address`、`Physical` 是它的类型）同样只在 backend-dort 的 Linux 依赖表里。
    facade = _read("crates/py/Cargo.toml")
    assert sections_declaring(facade, "dopeadapter-backend-dort") == [LINUX_ONLY_DEPENDENCIES]
    for name in ("dort", "libdope", "calbin", "docl"):
        assert sections_declaring(facade, name) == [], f"门面不该直接依赖 {name}"
    backend = _read("crates/backend-dort/Cargo.toml")
    for name in ("dort", "calbin"):
        assert sections_declaring(backend, name) == [LINUX_ONLY_DEPENDENCIES], name


# 类型实参（turbofish）：`Session::<X>::open` 与 `Session::<CalrtPcieDevice<Board>>::open` 都认。
# 里面可以嵌套尖括号，所以不能写 `<[^>]*>`（遇到第一个 `>` 就收）；不跨语句（`;`、花括号），懒匹配。
TURBOFISH = r"<[^;{}]*?>"


def _code_only(source: str) -> str:
    """去掉整行注释（`//` 开头的行），字符串原样留着：要在字符串里找东西的扫描用它（`"yes"`、`name = "_x"`）。

    次序检查不能用它：行尾注释、块注释、字符串里提到某一步，它都当成代码——用 [`_rust_code`]。
    """
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("//"))


# 注释（整行、行尾、块）与字符串字面量，一次扫出来：字符串先开头就整个吃掉（里面的 `//` 不是注释），
# 注释先开头就整行吃掉（里面的引号不是字符串）。
_RUST_NOISE = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"', re.DOTALL)


def _rust_code(source: str) -> str:
    """Rust 源码去掉注释（整行、行尾、块）与字符串字面量里的内容：换成空格、换行留着，位置与行号不变。

    次序检查要的是真正的代码，即「去掉注释与字符串之后」的部分。步骤的文字只剩在行尾注释、
    块注释或字符串里，那一步其实已经没有了，检查不能放过。限制：不认块注释的嵌套、字符字面量里的引号（`'"'`）与原始字符串
    （`r#"…"#`）；被扫的源码里现在没有这几种写法，哪天用到了先把这里补上（`tests/test_eager_gil_guard.py` 的
    `code_only` 认块注释嵌套，另有一份）。
    """
    return _RUST_NOISE.sub(lambda found: re.sub(r"[^\n]", " ", found.group(0)), source)


# 注释（整行、行尾、块）去掉、字符串字面量原样留着：要认字符串里的文件名（`"abi.txt"`）的次序检查用它。
_RUST_COMMENTS = re.compile(r'("(?:\\.|[^"\\])*")|/\*.*?\*/|//[^\n]*', re.DOTALL)


def _rust_without_comments(source: str) -> str:
    """Rust 源码只去掉注释（整行、行尾、块；换成空格、换行留着，位置不变），字符串字面量里的内容原样留着。"""
    return _RUST_COMMENTS.sub(lambda found: found.group(1) or re.sub(r"[^\n]", " ", found.group(0)), source)


def _squash(text: str) -> str:
    """去掉所有空白：次序检查不依赖 rustfmt 怎么折行（链式调用折成几行、参数拆成几行，都是同一段代码）。"""
    return re.sub(r"\s+", "", text)


def _braced(squashed_code: str, marker: str) -> str | None:
    """`marker` 之后第一个 `{` 与和它配对的 `}` 之间的文本（输入已去掉注释与空白；按花括号的深度数）。"""
    start = squashed_code.find(marker)
    if start < 0:
        return None
    open_at = squashed_code.find("{", start)
    if open_at < 0:
        return None
    depth = 0
    for index in range(open_at, len(squashed_code)):
        match squashed_code[index]:
            case "{":
                depth += 1
            case "}":
                depth -= 1
                if depth == 0:
                    return squashed_code[open_at + 1 : index]
    return None


def _order_problems(body: str, steps: list[str], where: str, wanted: str) -> list[str]:
    """`steps` 在 `body`（已去空白）里都有、各恰好一次、而且就是这个先后次序；返回问题清单。"""
    found: list[str] = []
    places = [body.find(_squash(step)) for step in steps]
    for step, place in zip(steps, places, strict=True):
        if place < 0:
            found.append(f"{where}里没有 {step}")
        elif body.count(_squash(step)) != 1:
            found.append(f"{where}里 {step} 出现了 {body.count(_squash(step))} 次，要恰好一次")
    if min(places) >= 0 and places != sorted(places):
        found.append(f"{where}的次序要是：{wanted}（现在各步的位置是 {places}）")
    return found


def eager_entry_problems(facade_rs: str, shell_rs: str) -> list[str]:
    """逐算子开设备入口的次序（源码结构）：返回问题清单，空表示对。

    `open_eager_device`：窗口闸、板占用登记、开会话；壳的 `open`：核等待上限（`Session::attach` 不核它）、
    取板锁、开板子（`CalrtPcieDevice::open`）、把设备接成会话（`attach_session`：它在设备还在手上时读每芯粒的
    DDR 定池区窗口，再 `Session::attach`；`Session::open` 摊开成这两步）；开板子与 `Session::attach`
    在整个壳里各恰好一处、不许有 `Session::open`；壳的 `open_with`：整段在 `catch_unwind` 里，先开会话、
    再查 `status()`、最后才读版本字（`NoDevice` 的会话一碰设备就 panic，所以不是 `Success` 就要先拒）。
    只看代码，不看注释与折行。
    """
    found: list[str] = []
    facade = _squash(_rust_code(facade_rs))
    entry = _braced(facade, _squash("pub fn open_eager_device("))
    if entry is None:
        found.append("facade.rs 里找不到 open_eager_device 函数")
    else:
        found += _order_problems(
            entry,
            ["window.gate()", "claim_board(plan.board)", "DortEagerBackend::open("],
            "open_eager_device",
            "先核窗口闸、再登记板号、再开会话",
        )
    shell = _squash(_rust_code(shell_rs))
    for name, steps, wanted in (
        (
            "pub fn open_with(",
            [
                "catching_open(",
                "open()?",
                "session.allow_sync_slots(false);",
                "check_status(",
                ".read_drt_version()",
            ],
            "整段在 catch_unwind 里：开会话、把会话的锁槽放行设回不放（会话自己读过一遍环境变量，"
            "不认那一读）、查 status()、读版本字",
        ),
        (
            "pub(crate) fn open(",
            [
                "rules::check_job_wait(",
                "Self::open_with(",
                "acquire_board_lock(",
                "CalrtPcieDevice::open(",
                "attach_session(",
                "backend.allow_sync_slots(sync_slots.allowed());",
            ],
            "核等待上限、open_with 的闭包里取板锁、开板子、把设备接成会话，"
            "开出来之后按门面读到的锁槽开关放不放行",
        ),
    ):
        body = _braced(shell, _squash(name))
        if body is None:
            found.append(f"eager.rs 里找不到 {name}")
        else:
            where = "壳的 " + name.removeprefix("pub(crate) fn ").removeprefix("pub fn ").removesuffix("(")
            found += _order_problems(body, steps, where, wanted)
    fields = _braced(shell, _squash("pub struct DortEagerBackend<")) or ""
    if not 0 <= fields.find("session:") < fields.find("_claim:"):
        found.append("DortEagerBackend 里会话要声明在登记之前：先丢会话（放板锁）、后放登记")
    boards = re.findall(rf"CalrtPcieDevice::(?:{TURBOFISH}::)?open\(", shell)
    attaches = re.findall(rf"Session::(?:{TURBOFISH}::)?attach\(", shell)
    if len(boards) != 1 or len(attaches) != 1 or re.search(rf"Session::(?:{TURBOFISH}::)?open\(", shell):
        found.append(
            "eager.rs 里开板子（CalrtPcieDevice::open( ）与开会话（Session::attach( ）各只许恰好一处、"
            "不许 Session::open(：次序只在 open_with 里守，池区窗口要在 attach_session 里设备还在手上时读"
        )
    return found


def test_the_dort_device_is_wired_in_the_right_order():
    found = eager_entry_problems(_read("crates/backend-dort/src/facade.rs"), _read(SHELL))
    assert not found, "\n".join(found)


def _cut(text: str, pattern: str, after: str = "") -> tuple[str, str]:
    """剪掉 `after`（某个函数的开头：同样的语句在别处也有）之后第一处匹配 `pattern` 的整段。"""
    found = re.compile(pattern, re.DOTALL).search(text, text.index(after) if after else 0)
    assert found, f"变异的靶子不在源码里：{pattern}"
    return text[: found.start()] + text[found.end() :], found.group(0)


def _moved(text: str, what: str, anchor: str, after: str = "", *, behind: bool = False) -> str:
    """把 `what` 匹配到的整段挪到 `anchor` 匹配到的那段之前（`behind` 为真是之后）。"""
    rest, piece = _cut(text, what, after)
    found = re.compile(anchor, re.DOTALL).search(rest, rest.index(after) if after else 0)
    assert found, f"变异的靶子不在源码里：{anchor}"
    at = found.end() if behind else found.start()
    return rest[:at] + "\n" + piece + "\n" + rest[at:]


# 一步只剩「文字还在、代码已经没有」的三种写法：行尾注释、块注释、字符串。次序检查要认得出这一步其实没有了。
HOLLOWS = {"行尾注释": "line", "块注释": "block", "字符串": "string"}


def _hollowed(text: str, pattern: str, after: str, how: str) -> str:
    """把 `pattern` 匹配到的那一句（`after` 之后第一处）换成一句空话，原句只留在注释或字符串里。"""
    found = re.compile(pattern, re.DOTALL).search(text, text.index(after) if after else 0)
    assert found, f"变异的靶子不在源码里：{pattern}"
    piece = " ".join(found.group(0).split())
    assert '"' not in piece and "*/" not in piece, piece
    stub = {
        "line": f"let _hollow = (); // {piece}",
        "block": f"let _hollow = (); /* {piece} */",
        "string": f'let _hollow = "{piece}";',
    }[how]
    return text[: found.start()] + stub + text[found.end() :]


# 逐算子入口与壳里各步的靶子（点号跨行，不依赖 rustfmt 怎么折行），`after` 是它们所在函数的开头。
IN_ENTRY, IN_OPEN_WITH, IN_OPEN = "pub fn open_eager_device(", "pub fn open_with(", "pub(crate) fn open("
STEP_GATE = r"window\s*\.gate\(\)\s*\.map_err\([^;]*;"
STEP_CLAIM = r"let claim = claim_board\(plan\.board\)\?;"
STEP_ENTRY_OPEN = r"DortEagerBackend::open\([^)]*\)"
STEP_OPEN_SESSION = r"let AttachedSession \{[^}]*\} = open\(\)\?;"
STEP_CATCHING = r"let \(session, drt_word, window_end, chips\) = catching_open\("
STEP_CHECK_STATUS = r"check_status\([^;]*;"
STEP_READ_VERSION = r"let drt_word = drt_word_of\([^;]*;"
STEP_CHECK_WAIT = r"rules::check_job_wait\([^;]*;"
STEP_TAKE_LOCK = r"let lock = acquire_board_lock\([^;]*;"
STEP_RESET_SLOTS = r"session\.allow_sync_slots\(false\);"
STEP_SET_SLOTS = r"backend\.allow_sync_slots\(sync_slots\.allowed\(\)\);"


def test_the_wiring_check_catches_every_way_of_getting_the_order_wrong():
    facade_rs, shell_rs = _read("crates/backend-dort/src/facade.rs"), _read(SHELL)
    assert eager_entry_problems(facade_rs, shell_rs) == []
    # 逐算子的入口：窗口闸、板占用登记、开会话，次序固定；壳里开会话、核状态、读版本字也是。
    entry_cases = {
        "绕过窗口闸直接登记、开会话": _cut(facade_rs, STEP_GATE, IN_ENTRY)[0],
        "登记排在窗口闸之前": _moved(facade_rs, STEP_CLAIM, STEP_GATE, IN_ENTRY),
        "没有板占用登记": _cut(facade_rs, STEP_CLAIM, IN_ENTRY)[0],
        "先开会话、后登记": _moved(facade_rs, STEP_CLAIM, STEP_ENTRY_OPEN, IN_ENTRY, behind=True),
        "入口里直接开会话、绕过壳": facade_rs.replace("DortEagerBackend::open(", "Session::open("),
    }
    shell_cases = {
        "没有查会话状态": _cut(shell_rs, STEP_CHECK_STATUS, IN_OPEN_WITH)[0],
        "先读版本字、后查状态": _moved(shell_rs, STEP_READ_VERSION, STEP_CHECK_STATUS, IN_OPEN_WITH),
        "开会话在 catch_unwind 之外": _moved(shell_rs, STEP_OPEN_SESSION, STEP_CATCHING, IN_OPEN_WITH),
        "没核等待上限": _cut(shell_rs, STEP_CHECK_WAIT, IN_OPEN)[0],
        "开出来的会话没设回不放行锁槽": _cut(shell_rs, STEP_RESET_SLOTS, IN_OPEN_WITH)[0],
        "真板上没按锁槽开关放行": _cut(shell_rs, STEP_SET_SLOTS, IN_OPEN)[0],
        "取板锁排在核等待上限之前": _moved(shell_rs, STEP_TAKE_LOCK, STEP_CHECK_WAIT, IN_OPEN),
        "壳里另有一处开会话": shell_rs + "\nfn other() { let _ = Session::open(0, lock, None, wait); }\n",
        "壳里另有一处开板子": shell_rs + "\nfn other() { let _ = CalrtPcieDevice::open(0, lock); }\n",
        "壳里另有一处接会话": shell_rs + "\nfn other() { let _ = Session::attach(dev, None, wait); }\n",
        "壳里另有一处写成 Session::<X>::open": shell_rs
        + "\nfn other() { let _ = Session::<X>::open(0, lock, None, wait); }\n",
        "壳里另有一处写成嵌套泛型的 Session::<A<B>>::open": shell_rs
        + "\nfn other() { let _ = Session::<CalrtPcieDevice<Board>>::open(0, lock, None, wait); }\n",
        "壳里另有一处写成嵌套泛型的 Session::<A<B>>::attach": shell_rs
        + "\nfn other() { let _ = Session::<CalrtPcieDevice<Board>>::attach(dev, None, wait); }\n",
        "登记声明在会话之前": shell_rs.replace("    session: Session<B>,\n", "").replace(
            "    _claim: BoardClaim,\n", "    _claim: BoardClaim,\n    session: Session<B>,\n"
        ),
    }
    for label, how in HOLLOWS.items():
        for step, name in ((STEP_GATE, "窗口闸"), (STEP_CLAIM, "板占用登记")):
            entry_cases[f"入口里的{name}只剩{label}"] = _hollowed(facade_rs, step, IN_ENTRY, how)
        for step, name, scope in (
            (STEP_CHECK_STATUS, "查会话状态", IN_OPEN_WITH),
            (STEP_CHECK_WAIT, "核等待上限", IN_OPEN),
            (STEP_TAKE_LOCK, "取板锁", IN_OPEN),
            (STEP_RESET_SLOTS, "设回不放行锁槽", IN_OPEN_WITH),
            (STEP_SET_SLOTS, "按锁槽开关放行", IN_OPEN),
        ):
            shell_cases[f"壳里的{name}只剩{label}"] = _hollowed(shell_rs, step, scope, how)
    for what, mutated in entry_cases.items():
        assert mutated != facade_rs, what
        assert eager_entry_problems(mutated, shell_rs), f"没抓住：{what}"
    for what, mutated in shell_cases.items():
        assert mutated != shell_rs, what
        assert eager_entry_problems(facade_rs, mutated), f"没抓住：{what}"


# 门面里 `eager.open("dort")` 在 Linux 上那一臂：开设备前各道关的次序。
EAGER_ARM = "crates/py/src/eager.rs"
IN_ARM = '#[cfg(target_os = "linux")]\nfn open_dort_here('
STEP_BOARD = r"let board = board_number\(board\)\?;"
STEP_VALIDATE = r"config\s*\.validate\(STATIC_WINDOW_END\)\s*\.map_err\([^;]*;"
STEP_WINDOW_GATE = r"window\.gate\(\)\?;"
STEP_PRECHECK = r"let opening = Opening::begin\(\)\?;"
STEP_EXIT_HOOK = r"register_exit_cleanup\(py\)\?;"
STEP_REGISTER_CURRENT = r"make_current_and_owned\(py, &object\);"
STEP_HAND_OVER = r"drop\(opening\);"
STEP_BUILD_BACKEND = r"let backend =\s*facade::open_eager_device\([^;]*;"


def eager_arm_problems(eager_rs: str) -> list[str]:
    """`eager.open("dort")` 在 Linux 上那一臂（`open_dort_here`）的次序（源码结构）：返回问题清单，空表示对。

    参数先于窗口闸（板号、`wait_s`、`plan_eager_open`、池区的配置，都不看环境），窗口闸先于登记退出时的收尾，
    它再先于「占正在开」（`Opening::begin`：原子地占住，别的线程已在开、或已有设备层开着就 `already_open`），
    占住又先于建后端（`facade::open_eager_device`：登记板号、取板锁、碰设备）与设备层开设备（`CoreDevice::open_shared`）；
    后两步在放开 GIL 的区段里（`py.detach`）。「占正在开」在建后端之前：后端一建就抢了板锁、碰了设备，
    被设备层拒了也收不回去；而且得是原子的占住，不是「看一眼再往下走」——两个线程同时开，看一眼都看到没有。
    占住要等设备登记成「当前」之后才放（`drop(opening)`），放早了，别的线程在这个空档里又能开。
    建后端与设备层开设备不只要排在 `py.detach(` 之后，还要真落在它的括号里面：先 `py.detach(|| ())` 放一下
    GIL、再在持着 GIL 的闭包里建后端，次序没错，板锁一等就是 10 秒、一直攥着 GIL。
    只看代码（去掉注释与字符串），不看折行。
    """
    body = _braced(_squash(_rust_code(eager_rs)), _squash(_rust_code(IN_ARM)))
    if body is None:
        return ["eager.rs 里找不到 Linux 的 open_dort_here"]
    problems = _order_problems(
        body,
        [
            "board_number(",
            "facade::plan_eager_open(",
            ".validate(STATIC_WINDOW_END)",
            "Window::read()",
            "window.gate()",
            "register_exit_cleanup(py)?",
            "let opening = Opening::begin()?",
            "py.detach(",
            "facade::open_eager_device(",
            "CoreDevice::open_shared(",
            "make_current_and_owned(py, &object)",
            "drop(opening)",
        ],
        "open_dort_here",
        "板号、wait_s 与计划、池区的配置、读窗口变量、窗口闸、登记退出时的收尾、原子地占「正在开」，"
        "再在放开 GIL 的区段里：建后端、设备层开设备，出来之后登记「当前」，最后才放「正在开」",
    )
    start = body.find("py.detach(")
    if start >= 0:
        depth, at = 1, start + len("py.detach(")
        while at < len(body) and depth:
            depth += {"(": 1, ")": -1}.get(body[at], 0)
            at += 1
        for call in ("facade::open_eager_device(", "CoreDevice::open_shared("):
            if call not in body[start:at]:
                problems.append(
                    f"open_dort_here 里 {call} 要落在 py.detach( 的括号里面：等板锁、开设备都要放着 GIL"
                )
    return problems


def test_the_eager_dort_arm_checks_in_the_right_order():
    found = eager_arm_problems(_read(EAGER_ARM))
    assert not found, "\n".join(found)


def test_the_eager_arm_check_catches_every_way_of_getting_the_order_wrong():
    eager_rs = _read(EAGER_ARM)
    assert eager_arm_problems(eager_rs) == []
    cases = {
        "没有原子地占「正在开」": _cut(eager_rs, STEP_PRECHECK, IN_ARM)[0],
        "占「正在开」排在建后端之后": _moved(
            eager_rs, STEP_PRECHECK, STEP_BUILD_BACKEND, IN_ARM, behind=True
        ),
        "占「正在开」只剩一句注释": _cut(eager_rs, STEP_PRECHECK, IN_ARM)[0].replace(
            "let backend = facade::open_eager_device(",
            "// let opening = Opening::begin()?;\n            let backend = facade::open_eager_device(",
            1,
        ),
        "「正在开」在登记「当前」之前就放了": _moved(eager_rs, STEP_HAND_OVER, STEP_REGISTER_CURRENT, IN_ARM),
        "没有放「正在开」": _cut(eager_rs, STEP_HAND_OVER, IN_ARM)[0],
        "没有登记退出时的收尾": _cut(eager_rs, STEP_EXIT_HOOK, IN_ARM)[0],
        "登记退出时的收尾排在窗口闸之前": _moved(eager_rs, STEP_EXIT_HOOK, STEP_WINDOW_GATE, IN_ARM),
        "窗口闸排在占「正在开」之后": _moved(eager_rs, STEP_WINDOW_GATE, STEP_PRECHECK, IN_ARM, behind=True),
        "池区的配置排在窗口闸之后": _moved(eager_rs, STEP_VALIDATE, STEP_WINDOW_GATE, IN_ARM, behind=True),
        "板号的范围没核": _cut(eager_rs, STEP_BOARD, IN_ARM)[0],
        "建后端与开设备不在放开 GIL 的区段里": re.sub(
            r"py\s*\.detach\(\|\| ->", "(|| ->", eager_rs.split(IN_ARM)[0]
        )
        + IN_ARM
        + re.sub(r"py\s*\.detach\(\|\| ->", "(|| ->", eager_rs.split(IN_ARM)[1], count=1),
    }
    early_detach = re.sub(
        r"(py\s*\n?\s*)\.detach\(\|\| -> Result<Arc<CoreDevice<AnyBackend>>, DortFailure> \{",
        r"py.detach(|| ());\n    let device = (|| -> Result<Arc<CoreDevice<AnyBackend>>, DortFailure> {",
        eager_rs.split(IN_ARM)[1],
        count=1,
    )
    cases["py.detach 在建后端之前就闭合（先放一下 GIL、再持着 GIL 开设备）"] = (
        eager_rs.split(IN_ARM)[0] + IN_ARM + early_detach
    )
    for label, how in HOLLOWS.items():
        for step, name in (
            (STEP_BOARD, "板号的范围"),
            (STEP_VALIDATE, "池区的配置"),
            (STEP_WINDOW_GATE, "窗口闸"),
            (STEP_EXIT_HOOK, "登记退出时的收尾"),
            (STEP_PRECHECK, "占「正在开」"),
            (STEP_BUILD_BACKEND, "建后端"),
            (STEP_REGISTER_CURRENT, "登记「当前」"),
            (STEP_HAND_OVER, "放「正在开」"),
        ):
            cases[f"{name}只剩{label}"] = _hollowed(eager_rs, step, IN_ARM, how)
    for what, mutated in cases.items():
        assert mutated != eager_rs, what
        assert eager_arm_problems(mutated), f"没抓住：{what}"


def opening_problems(eager_rs: str) -> list[str]:
    """「正在开」状态位与「当前」登记的写法（源码结构）：返回问题清单，空表示对。

    行为上钉得住的有：占住之后别的线程被拒（两个线程开、开与关撞上，见 tests/rt/test_eager_dort_linux.py）。
    钉不住的是「占住是原子的」：两个线程同时占，只有比较并交换才保证恰有一个成功；先 `load` 再 `store`
    在压测里也大概率过，哪天才出一次两个都进去。所以这里看写法：`Opening::begin` 里用 `compare_exchange`
    （或 `swap`）占住、不先读后写，占住之后才看「当前」有没有已开的（先看再占，两个线程同时看都看到没有）；
    守卫放掉时把状态位还回去。

    开与关撞上的那个空档靠「登记」守，不靠状态位：`close()` 把设备留在「当前」里，等设备层关完（名额放了）才清
    （经守卫 `Unregister`，出 `close()` 与 panic 的展开都清）；`one_is_open` 看的是登记着没有、不看已关标记，
    所以正在关的设备也算占着名额，这时 `open` 在建后端之前就拒。`close()` 不能一开头就清登记：
    那样登记空了、名额还占着，预检读到「没有」，后端就白建一次。
    """
    code = _squash(_rust_code(eager_rs))
    found: list[str] = []
    begin = _braced(code, _squash("fn begin() -> Result<Self, EagerFailure>"))
    if begin is None:
        found.append("eager.rs 里找不到 Opening::begin")
    else:
        take = re.search(r"OPENING\.(?:compare_exchange|swap|fetch_or)\(", begin)
        if take is None or "OPENING.load(" in begin:
            found.append(
                "Opening::begin 要用比较并交换（compare_exchange 或 swap）占住，不能先 load 再 store"
            )
        look = begin.find("one_is_open()")
        if look < 0:
            found.append("Opening::begin 里占住之后要看「当前」有没有已开的（one_is_open()）")
        elif take is not None and look < take.start():
            found.append("Opening::begin 要先占住、再看「当前」：先看再占，两个线程同时看都看到没有")
    drop = _braced(code, _squash("impl Drop for Opening"))
    if drop is None or "OPENING.store(false" not in drop:
        found.append("Opening 的 Drop 里要把状态位还回去（OPENING.store(false, …)）")
    open_ = _braced(code, _squash("fn one_is_open() -> bool"))
    if open_ is None:
        found.append("eager.rs 里找不到 one_is_open")
    elif "closed" in open_:
        found.append(
            "one_is_open 看的是「当前」登记着没有，不看已关标记：正在关的设备（登记还留着）也算占着名额"
        )
    close = _braced(code, _squash("fn close(&self, py: Python<'_>)"))
    if close is None:
        found.append("eager.rs 里找不到 EagerDevice::close")
    else:
        found += _order_problems(
            close,
            [
                "self.inner.closed.store(true",
                "let _unregister = Unregister(self)",
                "self.inner.device.close()",
            ],
            "close",
            "先置已关，再造「出了 close 就清登记」的守卫（要绑在名字上：`let _ = …` 与裸表达式"
            "当场就丢掉守卫，登记在 close 一开头就清了），再等设备层关完（名额放了）",
        )
        if "forget_if_current(" in close:
            found.append(
                "close 里不能直接调 forget_if_current：登记要留到设备层关完才清，"
                "经 Unregister 在出 close 时清"
            )
        if close.count("_unregister") != 1:
            found.append(
                "close 里 _unregister 这个名字只许出现一次（绑守卫的那句）：之后 drop、mem::drop、forget、"
                "挪给别的名字，守卫就在 close 中途丢了，登记提前清空——要留到设备层关完、出了 close 才清"
            )
    unregister = _braced(code, _squash("impl Drop for Unregister"))
    if unregister is None or "forget_if_current(" not in unregister:
        found.append("Unregister 的 Drop 里要清「当前」登记（forget_if_current）")
    else:
        found += _order_problems(
            unregister,
            ["dopeadapter_eager_capi::retract(", "forget_if_current("],
            "Unregister 的 Drop",
            "先把设备层从 C 接口撤下，再清「当前」登记（登记清了别的线程才开得了新的设备层，"
            "C 接口的登记里不能同时有两个）",
        )
    # 开成的设备层要登记给 C 接口（单副本：C++ 经函数表用的就是门面手上的这一个）：假后端一臂与 dort、
    # 桩设备共用的 `make_current_and_owned` 里都要调 `publish_to_capi`，而它登记的是设备层同一个 `Arc`。
    for marker in ("fn open_fake(", "fn make_current_and_owned("):
        body = _braced(code, _squash(marker))
        if body is None:
            found.append(f"eager.rs 里找不到 {marker}")
        elif "publish_to_capi(" not in body:
            found.append(
                f"{marker} 里要把开成的设备层登记给 C 接口（publish_to_capi）：C++ 经函数表要用同一个设备层"
            )
    publish = _braced(code, _squash("fn publish_to_capi("))
    if (
        publish is None
        or "dopeadapter_eager_capi::publish(&object.get().inner.device)" not in publish.replace(" ", "")
    ):
        found.append(
            "publish_to_capi 里要登记设备层同一个 Arc（dopeadapter_eager_capi::publish(&…inner.device)）"
        )
    return found


def test_the_opening_flag_is_taken_atomically_and_the_registration_outlives_close():
    found = opening_problems(_read(EAGER_ARM))
    assert not found, "\n".join(found)


def test_the_opening_check_catches_the_ways_it_goes_wrong():
    eager_rs = _read(EAGER_ARM)
    assert opening_problems(eager_rs) == []
    compare = r"OPENING\s*\.compare_exchange\([^)]*\)\s*\.map_err\(\|_\| already_open\(\)\)\?;"
    look_block = r"\n        if one_is_open\(\) \{\n            return Err\(already_open\(\)\);\n        \}"
    non_atomic = (
        "if OPENING.load(Ordering::Acquire) { return Err(already_open()); } "
        "OPENING.store(true, Ordering::Release);"
    )
    unregister = r"let _unregister = Unregister\(self\);"
    cases = {
        "先 load 再 store，不是原子的": re.sub(compare, non_atomic, eager_rs, count=1),
        "守卫放掉不还状态位": eager_rs.replace("OPENING.store(false, Ordering::Release);", ""),
        "占住之后不看「当前」": re.sub(look_block, "", eager_rs, count=1),
        "先看「当前」、后占住": _moved(
            eager_rs, look_block, compare, "fn begin() -> Result<Self, EagerFailure>"
        ),
        "one_is_open 看已关标记": re.sub(
            r"(fn one_is_open\(\) -> bool \{.*?)\.is_some\(\)",
            r"\1.as_ref().is_some_and(|device| !device.get().inner.closed.load(Ordering::Acquire))",
            eager_rs,
            count=1,
            flags=re.DOTALL,
        ),
        "close 一开头就清登记": re.sub(unregister, "forget_if_current(self);", eager_rs, count=1),
        "close 没有清登记的守卫": re.sub(unregister, "", eager_rs, count=1),
        "close 里守卫当场丢掉（let _ = …）": re.sub(
            unregister, "let _ = Unregister(self);", eager_rs, count=1
        ),
        "close 里守卫是裸表达式（Unregister(self);）": re.sub(
            unregister, "Unregister(self);", eager_rs, count=1
        ),
        "close 先造守卫、后置已关": _moved(
            eager_rs, unregister, r"self\.inner\.closed\.store\(true[^;]*;", "fn close(", behind=False
        ),
        "守卫放掉不清登记": re.sub(
            r"(impl Drop for Unregister<'_> \{.*?)forget_if_current\(self\.0\);",
            r"\1let _ = self.0;",
            eager_rs,
            count=1,
            flags=re.DOTALL,
        ),
        "守卫放掉不从 C 接口撤下": eager_rs.replace(
            "        dopeadapter_eager_capi::retract(&self.0.inner.device);\n", "", 1
        ),
        "守卫先清登记、后从 C 接口撤下": eager_rs.replace(
            "        dopeadapter_eager_capi::retract(&self.0.inner.device);\n"
            "        forget_if_current(self.0);",
            "        forget_if_current(self.0);\n"
            "        dopeadapter_eager_capi::retract(&self.0.inner.device);",
            1,
        ),
        "假后端一臂开成之后不登记给 C 接口": re.sub(
            r"(fn open_fake\(.*?)publish_to_capi\(&object\);",
            r"\1let _ = &object;",
            eager_rs,
            count=1,
            flags=re.DOTALL,
        ),
        "dort 与桩设备共用的登记里不登记给 C 接口": re.sub(
            r"(fn make_current_and_owned\(.*?)publish_to_capi\(object\);",
            r"\1let _ = object;",
            eager_rs,
            count=1,
            flags=re.DOTALL,
        ),
        "publish_to_capi 登记的不是设备层同一个 Arc": eager_rs.replace(
            "dopeadapter_eager_capi::publish(&object.get().inner.device);",
            "dopeadapter_eager_capi::publish(&std::sync::Arc::clone(&object.get().inner.device));",
            1,
        ),
        "close 里守卫之后又 drop(_unregister)（登记在 close 一开头就清了）": re.sub(
            unregister, "let _unregister = Unregister(self);\n        drop(_unregister);", eager_rs, count=1
        ),
        "close 里守卫之后又 mem::drop(_unregister)": re.sub(
            unregister,
            "let _unregister = Unregister(self);\n        std::mem::drop(_unregister);",
            eager_rs,
            count=1,
        ),
        "close 里守卫之后 mem::forget(_unregister)": re.sub(
            unregister,
            "let _unregister = Unregister(self);\n        std::mem::forget(_unregister);",
            eager_rs,
            count=1,
        ),
        "close 里守卫挪给别的名字再丢": re.sub(
            unregister,
            "let _unregister = Unregister(self);\n        let moved = _unregister;\n        drop(moved);",
            eager_rs,
            count=1,
        ),
    }
    for label, how in HOLLOWS.items():
        cases[f"close 里造守卫那句只剩{label}"] = _hollowed(eager_rs, unregister, "fn close(", how)
        cases[f"占住用的比较并交换那句只剩{label}"] = _hollowed(
            eager_rs, compare, "fn begin() -> Result<Self, EagerFailure>", how
        )
    for what, mutated in cases.items():
        assert mutated != eager_rs, what
        assert opening_problems(mutated), f"没抓住：{what}"


# 逐算子的 dort 壳：开会话（`Session::open`）只在这个文件里。
SHELL = "crates/backend-dort/src/eager.rs"

# （正则, 范围, 为什么不行）：
#   - "py" 只管门面（crates/py/src）；
#   - "all" 连 facade.rs 与壳（eager.rs）一起管；
#   - "door" 管门面与 facade.rs、不管壳：开会话本来就是壳的事，所以 `Session::open` 那一条不管壳；
#   - "read_once" 管除了 `crates/py/src/eager.rs` 以外的所有文件：读一次再传的那两个读环境变量的函数，
#     别处不许调。
BYPASS_PATTERNS = [
    (
        r"\bDortEagerBackend\s*::\s*open",
        "py",
        "直接开逐算子的 dort 后端（DortEagerBackend::open*）：只经 facade::open_eager_device，它先核窗口闸",
    ),
    (
        rf"\bSession\s*::\s*(?:{TURBOFISH}\s*::\s*)?(?:open|attach)\b",
        "door",
        "直接开 dort 会话（Session::open、attach）：开会话只在壳里，别处用 DortEagerBackend::open",
    ),
    (
        r"\b(?:env\s*::\s*var(?:_os)?|getenv)\b",
        "all",
        "自己读环境变量：读窗口变量、板锁变量、锁槽开关、成链开关与重放窗口开关只在 backend-dort 的 window.rs"
        "（WindowSetting::from_env、LockEnv::from_env、SyncSlotsSetting::from_env、"
        "ChainLinksSetting::from_env、ReplayWindowSetting::from_env）五处，持着 GIL 时读一次再传",
    ),
    (
        r"\b(?:WindowSetting|LockEnv|SyncSlotsSetting|ChainLinksSetting|ReplayWindowSetting)\s*::\s*from_env\b",
        "read_once",
        "再读一遍环境变量：窗口变量、板锁变量、锁槽开关、成链开关与重放窗口开关由持着 GIL 的门面读一次，"
        "往下传着用，"
        "放开了 GIL 的区段里不许再读",
    ),
    (r'"yes"', "all", "把窗口的暗号 yes 写在门面里：这条规矩只在 backend-dort 的 window.rs 写一处"),
]


READERS = ("crates/py/src/eager.rs",)


def _applies(scope: str, name: str) -> bool:
    """这条写法的范围管不管这个文件：见 `BYPASS_PATTERNS` 上面的说明。"""
    if scope == "all":
        return True
    if scope == "read_once":
        return name not in READERS
    return name != SHELL if scope == "door" else name.startswith("crates/py/")


def facade_bypass_problems(sources: dict[str, str]) -> list[str]:
    """门面（crates/py/src）、facade.rs 与壳里，有没有绕过唯一入口的写法（源码文本，不看注释）。

    开真设备只经 `facade::open_eager_device`，先核窗口闸，窗口变量只在 `WindowSetting::from_env` 读、
    板锁变量只在 `LockEnv::from_env` 读（持着 GIL 读一次再传，取板锁在放开了 GIL 的区段里，不能再
    `getenv`）：直接开设备或会话、自己读环境变量、写死暗号 `"yes"`，窗口闸就成了摆设。调用次数：
    至多一次，用到了它（或 `DortEagerBackend`）就恰好一次——门面的 dort 一臂接上之前是零次，
    接上之后自动要求恰好一次。
    """
    found: list[str] = []
    eager_calls = 0
    wired = False
    for name, source in sources.items():
        code_text = _code_only(source)
        for pattern, scope, why in BYPASS_PATTERNS:
            if _applies(scope, name) and re.search(pattern, code_text):
                found.append(f"{name}：{why}")
        if name.startswith("crates/py/"):
            squashed = _squash(code_text)
            eager_calls += squashed.count("facade::open_eager_device(")
            wired = wired or "open_eager_device" in squashed or "DortEagerBackend" in squashed
    if eager_calls > 1 or (wired and eager_calls != 1):
        found.append(
            f"门面里 facade::open_eager_device( 出现了 {eager_calls} 次：逐算子开设备的唯一入口，"
            "至多一次，用到了它就要恰好一次"
        )
    return found


def _bypass_sources() -> dict[str, str]:
    sources = {
        f"crates/py/src/{p.name}": p.read_text(encoding="utf-8")
        for p in sorted((ROOT / "crates/py/src").glob("*.rs"))
    }
    sources["crates/backend-dort/src/facade.rs"] = _read("crates/backend-dort/src/facade.rs")
    sources[SHELL] = _read(SHELL)
    return sources


def test_the_facade_has_no_way_around_the_one_door_that_opens_a_device():
    sources = _bypass_sources()
    assert {"crates/py/src/eager.rs", "crates/backend-dort/src/facade.rs", SHELL} <= set(sources), (
        sources.keys()
    )
    found = facade_bypass_problems(sources)
    assert not found, "\n".join(found)


def _before_the_facade_is_wired(sources: dict[str, str]) -> dict[str, str]:
    """门面（crates/py）里已经接上的逐算子入口与后端类型的名字改掉，得到「还没接上」的基线。

    下面的变异用例要的是「零次」这个起点：门面的 dort 一臂接上之后，真实源码里就有恰好一次，直接往上追加会算成
    两次，「接上之后恰好一次不报」「用到了却没调入口」两条就不再是原来的意思。所以变异都加在这份基线上，
    不管真实源码接没接上。
    """
    return {
        name: re.sub(r"\b(?:open_eager_device|DortEagerBackend)\b", "renamed", text)
        if name.startswith("crates/py/")
        else text
        for name, text in sources.items()
    }


def test_the_bypass_check_catches_every_way_around_it_and_ignores_comments():
    real = _bypass_sources()
    assert facade_bypass_problems(real) == []
    sources = _before_the_facade_is_wired(real)
    assert facade_bypass_problems(sources) == []
    # 门面里随便挑一个不是 eager.rs 的文件当靶子：eager.rs 是读一次再传环境变量的那一个（READERS），
    # 不能拿它当「别处又读了一遍」的靶子。
    py_src = "crates/py/src/errors.rs"
    facade = "crates/backend-dort/src/facade.rs"
    one_door = "fn f() { let _ = facade::open_eager_device(&p, &w, t); }"
    cases = {
        "门面里读环境变量": (py_src, 'fn f() { let _ = std::env::var("DOPEADAPTER_BOARD_WINDOW"); }'),
        "门面里读环境变量（var_os）": (py_src, "fn f() { let _ = env::var_os(NAME); }"),
        "facade.rs 里又去读环境变量": (facade, "fn f() { let _ = std::env::var(NAME); }"),
        "门面里 getenv": (py_src, "fn f() { unsafe_free_getenv(); getenv(); }"),
        "门面里写死 yes": (py_src, 'fn f(v: &str) -> bool { v == "yes" }'),
        "逐算子的入口调了两次": (py_src, one_door + "\n" + one_door),
        "门面直接开逐算子后端": (py_src, "fn f() { let _ = DortEagerBackend::open(0, &l, t, c); }"),
        "门面直接开 dort 会话": (py_src, "fn f() { let _ = Session::open(0, lock, None, t); }"),
        "门面直接接上会话（attach）": (py_src, "fn f() { let _ = Session :: attach(d, None, t); }"),
        "门面里写成嵌套泛型的 Session::<A<B>>::open": (
            py_src,
            "fn f() { let _ = Session::<CalrtPcieDevice<Board>>::open(0, lock, None, t); }",
        ),
        "facade.rs 里直接开会话、绕过壳": (facade, "fn f() { let _ = Session::open(0, lock, None, t); }"),
        "壳里自己读环境变量": (SHELL, "fn f() { let _ = std::env::var(NAME); }"),
        "门面里再读一遍板锁变量": (py_src, "fn f() { let _ = LockEnv::from_env(); }"),
        "门面里再读一遍窗口变量": (py_src, "fn f() { let _ = WindowSetting::from_env(); }"),
        "facade.rs 里再读一遍板锁变量": (facade, "fn f() { let _ = window::LockEnv::from_env(); }"),
        "门面里再读一遍锁槽开关": (py_src, "fn f() { let _ = SyncSlotsSetting::from_env(); }"),
        "壳里再读一遍锁槽开关": (SHELL, "fn f() { let _ = window::SyncSlotsSetting::from_env(); }"),
        "门面里别处再读一遍成链开关": (py_src, "fn f() { let _ = ChainLinksSetting::from_env(); }"),
        "门面里别处再读一遍重放窗口开关": (py_src, "fn f() { let _ = ReplayWindowSetting::from_env(); }"),
        "壳里再读一遍窗口变量": (SHELL, "fn f() { let _ = window::WindowSetting::from_env(); }"),
        "壳里写死 yes": (SHELL, 'fn f(v: &str) -> bool { v == "yes" }'),
        "用到了逐算子的后端却没调入口": (py_src, "fn f(_: DortEagerBackend) {}"),
    }
    for what, (name, extra) in cases.items():
        mutated = {**sources, name: sources[name] + "\n" + extra + "\n"}
        assert facade_bypass_problems(mutated), f"没抓住：{what}"
    # 接上逐算子的入口之后恰好调一次：不报（零次、一次都对，两次不对，用到了它却零次也不对）。
    wired = {**sources, py_src: sources[py_src] + "\n" + one_door + "\n"}
    assert facade_bypass_problems(wired) == []
    # 注释里写这些词不算。
    commented = {
        **sources,
        py_src: sources[py_src]
        + '\n// std::env::var 与 "yes" 与 getenv 在注释里提一提\n'
        + "/// Session::open 与 DortEagerBackend::open 也是\n",
    }
    assert facade_bypass_problems(commented) == []


BACKEND_SRC = "crates/backend-dort/src/"
FACADE_RS = BACKEND_SRC + "facade.rs"

# （正则, 允许出现的文件, 为什么不行）：backend-dort 非测试源码里开会话、开设备的写法只许出现在该在的地方。
OPEN_WAYS = [
    (
        rf"\bSession\s*::\s*(?:{TURBOFISH}\s*::\s*)?(?:open|attach)\b",
        {SHELL},
        "开会话只在壳里：别处直接开会话，窗口闸与板占用登记就绕过去了",
    ),
    (
        rf"\bCalrtPcieDevice\s*::\s*(?:{TURBOFISH}\s*::\s*)?open\b",
        {SHELL},
        "直接开 dort 的设备只在壳里（eager.rs，`Session::open` 摊开的第一步，要在设备在手上时读"
        "每芯粒的 DDR 定池区窗口）",
    ),
    (r"\bDortEagerBackend\s*::\s*open\b", {FACADE_RS}, "逐算子开设备只经 facade::open_eager_device"),
    (r"\bDortEagerBackend\s*::\s*open_with\b", set(), "open_with 只给测试接假设备：非测试源码里不许调"),
]


def _backend_sources(appended: dict[str, str] | None = None) -> dict[str, str]:
    """backend-dort 的非测试源码：`tests.rs` 与 `tests/` 目录里的不算。

    文件里只有 `#[cfg(test)] mod tests;` 这一句（测试放在别的文件里）算测试，把它去掉、其余原样留着：
    写在它之后的代码（往文件末尾追加函数是最常见的写法）照样要扫。别的 `#[cfg(test)]` 一律不许有：
    照「`#[cfg(test)]` 之后都不算」截掉的话，它之后的整段非测试源码都被放过去了。
    `appended` 是测试用的：在真实文件的末尾追加一段，再走同一个加载。
    """
    found: dict[str, str] = {}
    for path in sorted((ROOT / BACKEND_SRC).rglob("*.rs")):
        relative = path.relative_to(ROOT).as_posix()
        if path.name == "tests.rs" or "/tests/" in relative:
            continue
        raw = path.read_text(encoding="utf-8") + (appended or {}).get(relative, "")
        text = re.sub(r"#\[cfg\(test\)\]\s*mod\s+tests\s*;", "", raw)
        assert "#[cfg(test)]" not in text, (
            f"{relative}：`mod tests;` 之外还有 #[cfg(test)]，守护不能整段放过它之后的代码"
        )
        found[relative] = text
    return found


def dort_open_ways_problems(sources: dict[str, str]) -> list[str]:
    """backend-dort 的非测试源码里，开会话、开设备的写法是不是只在该在的地方（源码文本，不看注释）。

    窗口闸与板占用登记都在 `facade::open_eager_device` 这一个入口里：别处直接开会话、开设备，或在 facade.rs
    里另起第二个入口，闸与登记就绕过去了。所以：开会话只在壳里，直接开 dort 设备也只在壳里，
    这个入口在 facade.rs 里恰好调一次后端的 `open`；`open_with`（给测试接假设备的口）非测试源码里不许调。
    """
    found = []
    for name, source in sources.items():
        code = _code_only(source)
        for pattern, allowed, why in OPEN_WAYS:
            if name not in allowed and re.search(pattern, code):
                found.append(f"{name}：{why}")
    facade = _squash(_code_only(sources.get(FACADE_RS, "")))
    calls = facade.count("DortEagerBackend::open(")
    if calls != 1:
        found.append(
            f"facade.rs 里 DortEagerBackend::open( 出现了 {calls} 次，要恰好一次（开设备的唯一入口）"
        )
    return found


def test_nothing_in_the_dort_backend_opens_a_session_or_a_device_outside_the_one_door():
    found = dort_open_ways_problems(_backend_sources())
    assert not found, "\n".join(found)


def test_the_open_ways_check_catches_a_second_door_and_every_direct_open_and_ignores_comments():
    sources = _backend_sources()
    assert dort_open_ways_problems(sources) == []
    facade, window, lib = (f"{BACKEND_SRC}{name}.rs" for name in ("facade", "window", "lib"))
    second_door = (
        "pub fn open_eager_again(plan: &OpenPlan, wait: Duration) -> Result<DortEagerBackend, Refused> {\n"
        "    let claim = claim_for(plan.board, Retry::ReopenEager)?;\n"
        "    DortEagerBackend::open(plan.board, &plan.lock, wait, claim).map_err(|f| fail(&f))\n}"
    )
    cases = {
        "facade.rs 里另起第二个逐算子入口": (facade, second_door),
        "lib.rs 里直接 Session::open": (lib, "fn f() { let _ = Session::open(0, l, None, t); }"),
        "写成 Session::<X>::attach": (window, "fn f() { let _ = Session::<X>::attach(d, None, t); }"),
        "window.rs 里直接 DortEagerBackend::open": (
            window,
            "fn f() { DortEagerBackend::open(0, &l, t, c); }",
        ),
        "非测试源码里调 open_with": (window, "fn f() { DortEagerBackend::open_with(g, c); }"),
        "壳之外开 CalrtPcieDevice": (
            facade,
            "fn f() { let _ = CalrtPcieDevice::<Board>::open(0, l); }",
        ),
    }
    nested = {
        "嵌套泛型的 Session::<A<B>>::open": (
            lib,
            "fn f() { let _ = Session::<CalrtPcieDevice<Board>>::open(0, l, None, t); }",
        ),
        "嵌套泛型的 Session::<A, B<C>>::attach": (
            window,
            "fn f() { let _ = Session::<A, B<C>>::attach(d, None, t); }",
        ),
        "嵌套泛型的 CalrtPcieDevice::<A<B>>::open": (
            facade,
            "fn f() { let _ = CalrtPcieDevice::<Foo<Board>>::open(0, l); }",
        ),
    }
    for what, (name, extra) in {**cases, **nested}.items():
        mutated = {**sources, name: sources[name] + "\n" + extra + "\n"}
        assert dort_open_ways_problems(mutated), f"没抓住：{what}"
    # 写在文件末尾的 `#[cfg(test)] mod tests;` 之后的代码也要扫：
    # 对真实文件追加，走同一个加载（不是对加载好的字典追加）。
    after_mod_tests = {
        "facade.rs 里 mod tests; 之后另起第二个入口": (facade, second_door),
        "window.rs 里 mod tests; 之后嵌套泛型的 Session::<A<B>>::open": (
            window,
            "fn f() { let _ = Session::<CalrtPcieDevice<Board>>::open(0, l, None, t); }",
        ),
    }
    for what, (name, extra) in after_mod_tests.items():
        tail = (ROOT / name).read_text(encoding="utf-8").rstrip()
        assert tail.endswith("mod tests;"), f"{name} 不再以 `mod tests;` 收尾：这条要测的东西没了"
        found = dort_open_ways_problems(_backend_sources({name: "\n" + extra + "\n"}))
        assert found, f"没抓住：{what}"
    # `mod tests;` 之外的 #[cfg(test)]：整段放过它之后的代码，所以加载就拒。
    with pytest.raises(AssertionError, match="mod tests;"):
        _backend_sources({facade: "\n#[cfg(test)]\nfn helper() {}\n"})
    # 反过来，正则不能宽到把别的调用连起来算：类型实参不跨语句，`Session::<X>::foo(); bar::open(` 不是开会话。
    innocent = "fn g() { Session::<X>::foo(); bar::open(1); x.open(); Session::new(); y.attach(); }"
    assert dort_open_ways_problems({**sources, window: sources[window] + "\n" + innocent + "\n"}) == []
    commented = {
        **sources,
        window: sources[window]
        + "\n// Session::open 与 DortEagerBackend::open_with 在注释里提一提\n"
        + "/// CalrtPcieDevice::open 也是\n",
    }
    assert dort_open_ways_problems(commented) == []


OPEN_RS = BACKEND_SRC + "open.rs"


def board_lock_wait_problems(open_rs: str, shell_rs: str) -> list[str]:
    """取板锁最多等多久（源码结构）：返回问题清单，空表示对。

    取板锁固定等 dort 的默认时长（`DEFAULT_WAIT`，10 秒），与 `wait_s`（一次发射最多等多久）无关：两个数管的是
    两件事。把发射的等待上限拿去等板锁，线上服务没停干净时就不是「10 秒报板锁忙」，而是等 `wait_s`
    （缺省 30 秒、最长一天）。这一条靠构造保证：`acquire_board_lock` 没有等待时长的形参，里面取锁用
    `DEFAULT_WAIT`，逐算子的壳调用它时不传时长。10 秒这个数在 dort 里（`board_lock` 的默认等待），
    本仓离线核不到，所以钉的是「用的就是 dort 的默认值、调用方改不了」。只看代码（去掉注释与字符串）。
    """
    found: list[str] = []
    open_code = _squash(_rust_code(open_rs))
    head = re.search(r"fnacquire_board_lock\((?P<params>[^)]*)\)", open_code)
    body = _braced(open_code, _squash("fn acquire_board_lock("))
    if head is None or body is None:
        found.append("open.rs 里找不到 acquire_board_lock")
    else:
        if re.search(r"(?i)wait|Duration", head["params"]):
            found.append(
                f"acquire_board_lock 不许有等待时长的形参（现在是 {head['params']}）："
                "取板锁固定等 dort 的默认时长，与 wait_s 无关"
            )
        if "DEFAULT_WAIT" not in body:
            found.append("acquire_board_lock 里取锁要用 DEFAULT_WAIT（dort 的默认等待），不能自己定时长")
        if re.search(r"wait|Duration|from_secs|from_millis", body):
            found.append(
                "acquire_board_lock 里不许出现别的等待时长（wait、Duration、from_secs……）：只用 DEFAULT_WAIT"
            )
    # 调用处：逐算子的壳恰好一处。
    shell = _squash(_rust_code(shell_rs))
    in_shell = re.findall(r"acquire_board_lock\(([^)]*)\)", shell)
    if len(in_shell) != 1:
        found.append(f"取板锁的调用要恰好一处（逐算子的壳），现在是 {len(in_shell)} 处")
    for args in in_shell:
        if re.search(r"(?i)wait|Duration", args):
            found.append(f"调 acquire_board_lock 时传了等待时长（{args}）：取板锁等多久不由调用方定")
    return found


def test_the_board_lock_wait_is_dorts_default_and_never_the_launch_wait():
    found = board_lock_wait_problems(_read(OPEN_RS), _read(SHELL))
    assert not found, "\n".join(found)


def test_the_board_lock_wait_check_catches_every_way_of_tying_it_to_the_launch_wait():
    open_rs, shell_rs = _read(OPEN_RS), _read(SHELL)
    assert board_lock_wait_problems(open_rs, shell_rs) == []
    signature = (
        "pub(crate) fn acquire_board_lock(lock: &LockMode, env: &LockEnv) -> Result<BoardLock, OpenError> {"
    )
    take = "take_lock(&plan, DEFAULT_WAIT)"
    shell_call = "acquire_board_lock(lock, lock_env)?"
    for needle, source in (
        (signature, open_rs),
        (take, open_rs),
        (shell_call, shell_rs),
    ):
        assert needle in source, needle
    with_wait = (
        "pub(crate) fn acquire_board_lock(lock: &LockMode, env: &LockEnv, wait: Duration) -> "
        "Result<BoardLock, OpenError> {"
    )
    open_cases = {
        "acquire_board_lock 多一个等待时长的形参": open_rs.replace(signature, with_wait),
        "取锁用调用方给的时长": open_rs.replace(take, "take_lock(&plan, wait)"),
        "取锁自己定一个时长": open_rs.replace(take, "take_lock(&plan, Duration::from_secs(5))"),
        "取锁不用 DEFAULT_WAIT（只在注释里提）": open_rs.replace(
            take, "take_lock(&plan, Duration::ZERO) // take_lock(&plan, DEFAULT_WAIT)"
        ),
        "取锁不用 DEFAULT_WAIT（只在字符串里提）": open_rs.replace(
            take, 'take_lock(&plan, Duration::ZERO); let _doc = "take_lock(&plan, DEFAULT_WAIT)"'
        ),
    }
    for what, mutated in open_cases.items():
        assert mutated != open_rs, what
        assert board_lock_wait_problems(mutated, shell_rs), f"没抓住：{what}"
    other = "fn other(l: &LockMode, e: &LockEnv) { let _ = acquire_board_lock(l, e); }"
    shell_cases = {
        "壳里调用时传了发射的等待上限": shell_rs.replace(
            shell_call, "acquire_board_lock(lock, lock_env, wait)?"
        ),
        "壳里多一处取板锁": shell_rs + "\n" + other + "\n",
    }
    for what, mutated in shell_cases.items():
        assert mutated != shell_rs, what
        assert board_lock_wait_problems(open_rs, mutated), f"没抓住：{what}"
    # 注释里提这些词不算。
    commented = open_rs.replace(take, take + "  // 不是 wait_s：Duration 也不是")
    assert board_lock_wait_problems(commented, shell_rs) == []


JOURNAL_RS = "crates/eager/src/journal.rs"


def journal_write_problems(journal_rs: str) -> list[str]:
    """发射日志的落盘次序、写失败的收场与「写不了不许吞」（源码结构，单文件追加写格式）：返回问题清单，空表示对。

    日志是证据，落盘的次序就是它的崩溃一致性：`create_new_synced` 不覆盖地新建日志文件（`create_new`）、
    写文件头（成组落盘多一条「会话」记录）、`fdatasync`；`begin`、`jobs_begin`、`replay_begin` 都经
    `append_begin`：先记写之前的长度、追加「开始」一类记录、再 `after_begin`——逐次落盘（没有后台
    刷盘线程，`None`）在这里 `fdatasync`（`sync_now`），落盘在返回之前，碰设备前这次的输入已经在盘上；
    成组落盘只记「有没落盘的」交给后台刷盘线程（`mark_dirty`），发射路径不等盘，只有后台上一次落盘
    失败过才在这里同步落；落盘失败的，这条截掉（`cut_back`），错误往上报。`sync_now` 先 `fdatasync`，
    成了记进后台的账、不成记着没落，错误往上报。`write_end`（`finish`／`finish_rejected` 共用）、
    `write_jobs_end`、`write_replay_end` 只经 `append` 追加「结束」一类记录、再 `after_end`，**不**直接
    落盘：`after_end` 只在成组落盘、结局是故障或被拒时才落（`Some(_) if failed`），成组落盘别的结局交给
    后台，逐次落盘一律不落——结束记录靠下一次 `begin` 的落盘，或会话关闭时的 `Drop`，带下去。所有追加
    都经 `append`：日志作废了就拒；写成了才记新长度；写失败（可能只写进去半条）截回写之前的长度，截不回
    就作废日志（`cut_back`），所以坏的半条只会在文件尾。`open_with`
    先按名字查旧证据（`mem.txt`、`launches`，不覆盖）、再建目录、再新建日志文件、最后 `fsync` 目录。
    每一步的 I/O 错误都要往上报（`?`）。只看代码（去掉注释，字符串里的文件名留着）。
    """
    found: list[str] = []
    code = _squash(_rust_without_comments(journal_rs))

    def body_of(marker: str) -> str | None:
        found_body = _braced(code, _squash(marker))
        if found_body is None:
            found.append(f"journal.rs 里找不到 {marker}")
        return found_body

    if (body := body_of("fn create_new_synced(")) is not None:
        found += _order_problems(
            body,
            [
                ".append(true)",
                ".create_new(true)",
                ".open(path)?;",
                "let header = header_bytes(sync);",
                "file.write_all(&header)?;",
                "sync_and_probe(&file)?;",
            ],
            "create_new_synced",
            "不覆盖地新建（create_new）、写文件头（带 ?）、fdatasync（带 ?）",
        )
    for begin in ("pub fn begin(", "pub fn jobs_begin(", "pub fn replay_begin("):
        if (body := body_of(begin)) is not None:
            name = begin.removeprefix("pub fn ").rstrip("(")
            found += _order_problems(
                body,
                ["self.append_begin(&frame, &path)?;"],
                name,
                "经 append_begin 先写、再按模式落盘（带 ?）：逐次落盘碰设备前这次的输入要已经落盘",
            )
            if re.search(r"sync_and_probe|\.sync_data\(\)|write_or_injected_fault|self\.append\(", body):
                found.append(f"{begin} 绕过 append_begin 自己写或落盘：写失败要截回，落不落盘要按模式定")
    if (body := body_of("fn append_begin(")) is not None:
        found += _order_problems(
            body,
            [
                "let before = self.len.get();",
                "self.append(frame, path)?;",
                "self.after_begin(path).map_err(|rejected| self.cut_back(before, rejected))",
            ],
            "append_begin",
            "先记写之前的长度、再追加（带 ?）、再按模式落盘：落盘失败截掉这条，错误往上报",
        )
    if (body := body_of("fn append(")) is not None:
        found += _order_problems(
            body,
            [
                "if self.retired.get() { return Err(self.refuse(RETIRED)); }",
                "let before = self.len.get();",
                "match write_or_injected_fault(&self.file, frame) {",
                "Ok(()) => { self.len.set(before + byte_len(frame)); Ok(()) }",
                'Err(error) => Err(self.cut_back(before, self.fail("写", path, &error))),',
            ],
            "append",
            "作废了就拒；写成了才记新长度；写失败截回写之前的长度，错误往上报",
        )
    if (body := body_of("fn cut_back(")) is not None:
        found += _order_problems(
            body,
            [
                "match truncate_or_injected_fault(&self.file, len) {",
                "Ok(()) => { self.len.set(len); rejected }",
                "Err(error) => { self.retired.set(true);",
            ],
            "cut_back",
            "截回写之前的长度、记下它；截不回去就作废这份日志",
        )
    if (body := body_of("fn after_begin(")) is not None:
        for step in (
            "None => self.sync_now(path),",
            "Some(flusher) if flusher.failure().is_some() => self.sync_now(path),",
            "Some(flusher) => { flusher.mark_dirty(); Ok(()) }",
        ):
            if _squash(step) not in body:
                found.append(
                    f"after_begin 里没有 {step}：逐次落盘每条「开始」都要落；成组落盘交给后台、不等盘，"
                    "后台落盘失败过的才在这里同步落"
                )
        if body.count("sync_now") != 2:
            found.append(
                "after_begin 里 sync_now 要恰好两处（逐次落盘、后台落盘失败之后）：成组落盘的发射路径不等盘"
            )
    if (body := body_of("fn sync_now(")) is not None:
        found += _order_problems(
            body,
            [
                "sync_and_probe(&self.file)",
                "Ok(()) => { if let Some(flusher) = &self.flusher { flusher.synced_by_caller(); } Ok(()) }",
                "Err(error) => { if let Some(flusher) = &self.flusher { flusher.failed_for_caller(&error); }",
                'Err(self.fail("fdatasync", path, &error))',
            ],
            "sync_now",
            "先 fdatasync；成了记进后台的账（时刻、清「有没落盘的」），不成记着没落、错误往上报",
        )
    for end in ("fn write_end(", "fn write_jobs_end(", "fn write_replay_end("):
        if (body := body_of(end)) is not None:
            name = end.removeprefix("fn ").rstrip("(")
            found += _order_problems(
                body,
                ["self.append(&frame, &path)?;", "self.after_end(failed, &path)"],
                name,
                "经 append 先写（带 ?），再按模式与结局决定落不落",
            )
            if re.search(r"sync_and_probe|\.sync_data\(\)|sync_now|write_or_injected_fault", body):
                found.append(
                    f"{name} 不该直接写或落盘——写失败要经 append 截回；逐次落盘的结束记录要靠下一次 begin "
                    "或会话关闭时（Drop）的落盘带下去，成组落盘的故障结局由 after_end 落"
                )
    if (body := body_of("fn after_end(")) is not None:
        for step in (
            "Some(_) if failed => self.sync_now(path),",
            "Some(flusher) => { flusher.mark_dirty(); Ok(()) }",
            "None => Ok(()),",
        ):
            if _squash(step) not in body:
                found.append(
                    f"after_end 里没有 {step}：只有成组落盘、结局是故障或被拒才立即落，成组落盘别的交给后台，"
                    "逐次落盘不落"
                )
        if body.count("sync_now") != 1:
            found.append("after_end 里 sync_now 要恰好一处（成组落盘的故障结局），逐次落盘的结束记录不单独落")
    if (body := body_of("pub fn open_with(root")) is not None:
        found += _order_problems(
            body,
            [
                'for name in ["mem.txt", "launches"]',
                'fs::create_dir_all(root).map_err(|error| fail(root, "建目录", root, &error))?;',
                'create_new_synced(&path, sync).map_err(|error| fail(root, "建", &path, &error))?;',
                'sync_dir(root).map_err(|error| fail(root, "fsync 目录", root, &error))?;',
            ],
            "open_with",
            "先按名字查旧证据（mem.txt、launches）、再建目录、再新建日志文件、最后 fsync 目录",
        )
    return found


JOURNAL_FLUSH_RS = "crates/eager/src/journal/flush.rs"


def journal_flush_problems(flush_rs: str) -> list[str]:
    """成组落盘的后台刷盘线程（源码结构）：返回问题清单，空表示对。

    `run`：叫停就退；没有没落盘的就等；离上一次落盘不满一个间隔就等到点；动手之前先清「有没落盘的」
    （落盘期间追加的会把它重新置起，下一轮照落，不会漏）、放掉账的锁（发射路径照常追加、记账，不被
    这一次落盘拖住），再 `sync_data`；落完重新取锁、记时刻；失败的把「有没落盘的」置回、记下失败
    （交给下一条「开始」同步重落，不吞）。`mark_dirty` 只在原来没有时叫醒后台。`Drop`：fork 出来的
    子进程里什么也不碰（没有这条线程，锁也可能停在被持着的样子），不然先叫停、叫醒、再等线程退出。
    只看代码（去掉注释）。
    """
    found: list[str] = []
    code = _squash(_rust_without_comments(flush_rs))
    steps = {
        "fn run(&self) {": (
            [
                "if state.stop { return; }",
                "if !state.dirty {",
                "let due = (state.last_sync + self.interval)"
                ".max(state.dirty_since + QUIET.min(self.interval));",
                "if now < due {",
                "state.dirty = false;",
                "drop(state);",
                "self.file.sync_data()",
                "state = lock(&self.state); state.last_sync = Instant::now();",
                "Err(error) => { state.dirty = true; state.dirty_since = Instant::now(); "
                "state.failed = Some(error.to_string()); }",
            ],
            "叫停就退、没有没落的就等、不到点（离上一次满一个间隔、有了没落的之后再等一小会儿，不超过间隔）就等；"
            "先清「有没落盘的」、放锁，再落；落完取锁记时刻，失败置回、记下",
        ),
        "pub(super) fn mark_dirty(&self) {": (
            [
                "if !state.dirty { state.dirty = true; state.dirty_since = Instant::now(); "
                "self.shared.wake.notify_one(); }"
            ],
            "原来没有没落盘的才置起、叫醒后台",
        ),
        "impl Drop for Flusher {": (
            [
                "if std::process::id() != self.pid { return; }",
                "lock(&self.shared.state).stop = true;",
                "self.shared.wake.notify_one();",
                "let _ = thread.join();",
            ],
            "fork 出来的子进程里不碰；不然叫停、叫醒、等线程退出",
        ),
    }
    for marker, (wanted, why) in steps.items():
        body = _braced(code, _squash(marker))
        if body is None:
            found.append(f"flush.rs 里找不到 {marker}")
            continue
        found += _order_problems(body, wanted, marker.removeprefix("pub(super) ").split("(")[0], why)
    return found


def test_the_background_flusher_keeps_dirty_records_and_reports_its_failures():
    found = journal_flush_problems(_read(JOURNAL_FLUSH_RS))
    assert not found, "\n".join(found)


def test_the_flusher_check_catches_a_lost_record_a_held_lock_or_a_swallowed_failure():
    source = _read(JOURNAL_FLUSH_RS)
    assert journal_flush_problems(source) == []
    cleared = "            state.dirty = false;\n"
    released = "            drop(state);\n"
    failure = "                Err(error) => {\n                    state.dirty = true;"
    joined = "            let _ = thread.join();"
    quiet = "QUIET.min(self.interval)"
    child = "        if std::process::id() != self.pid {\n            return;\n        }\n"
    for needle in (cleared, released, failure, joined, child, quiet):
        assert needle in source, needle
    cases = {
        "动手之前不清「有没落盘的」（落完再清会吞掉落盘期间追加的）": source.replace(cleared, "", 1),
        "落盘时还持着账的锁（发射路径被这一次落盘拖住）": source.replace(released, "", 1),
        "后台落盘失败不置回「有没落盘的」": source.replace(
            failure, "                Err(error) => {\n                    let _ = &mut state.dirty;", 1
        ),
        "关的时候不等线程退出": source.replace(joined, "            drop(thread);", 1),
        "fork 出来的子进程里也去碰锁、等线程": source.replace(child, "", 1),
        "有了没落的之后等的那一小会儿可以超过间隔（至多丢一个间隔就不成立了）": source.replace(
            quiet, "QUIET", 1
        ),
    }
    for what, mutated in cases.items():
        assert mutated != source, what
        assert journal_flush_problems(mutated), f"没抓住：{what}"


def test_the_journal_is_written_in_the_documented_order_and_no_io_error_is_swallowed():
    found = journal_write_problems(_read(JOURNAL_RS))
    assert not found, "\n".join(found)


def test_the_journal_write_check_catches_every_way_of_breaking_the_order_or_swallowing_an_error():
    source = _read(JOURNAL_RS)
    assert journal_write_problems(source) == []
    append_true = ".append(true)"
    create_new = ".create_new(true)"
    begin_append = "self.append_begin(&frame, &path)?;"
    end_append = "self.append(&frame, &path)?;"
    append_then_sync = (
        "self.append(frame, path)?;\n"
        "        self.after_begin(path)\n"
        "            .map_err(|rejected| self.cut_back(before, rejected))"
    )
    sync_cut_back = ".map_err(|rejected| self.cut_back(before, rejected))"
    retired_check = "if self.retired.get() {\n            return Err(self.refuse(RETIRED));\n        }"
    written = "self.len.set(before + byte_len(frame));"
    write_failed = 'Err(error) => Err(self.cut_back(before, self.fail("写", path, &error))),'
    retire = "self.retired.set(true);"
    sync_now = "sync_and_probe(&self.file)"
    sync_error = 'Err(self.fail("fdatasync", path, &error))'
    each_syncs = "None => self.sync_now(path),"
    retry_after_background = (
        "            Some(flusher) if flusher.failure().is_some() => self.sync_now(path),\n"
    )
    handed_to_background = (
        "Some(flusher) => {\n                flusher.mark_dirty();\n                Ok(())\n            }"
    )
    group_fails = "Some(_) if failed => self.sync_now(path),"
    others_not = "None => Ok(()),"
    old_evidence_loop = 'for name in ["mem.txt", "launches"] {'
    create_dir_all = 'fs::create_dir_all(root).map_err(|error| fail(root, "建目录", root, &error))?;'
    open_sync = 'sync_dir(root).map_err(|error| fail(root, "fsync 目录", root, &error))?;'
    for needle in (
        append_true,
        create_new,
        begin_append,
        end_append,
        append_then_sync,
        retired_check,
        written,
        write_failed,
        retire,
        sync_now,
        sync_error,
        each_syncs,
        retry_after_background,
        handed_to_background,
        group_fails,
        others_not,
        old_evidence_loop,
        create_dir_all,
        open_sync,
    ):
        assert needle in source, needle
    reversed_begin = (
        "self.after_begin(path)\n"
        "            .map_err(|rejected| self.cut_back(before, rejected))?;\n"
        "        self.append(frame, path)?;\n"
        "        Ok(())"
    )
    cases = {
        "begin 绕过 append_begin 直接追加（不落盘）": source.replace(begin_append, end_append, 1),
        "begin 写或落盘的错误没往上报": source.replace(begin_append, begin_append[:-2] + ";", 1),
        "append_begin 先落盘再写（次序反了）": source.replace(append_then_sync, reversed_begin, 1),
        "开始记录落盘失败，这条不截掉（读成卡住的发射）": source.replace(sync_cut_back, "", 1),
        "追加写失败不截回写之前的长度（半条留在中段）": source.replace(
            write_failed, 'Err(error) => Err(self.fail("写", path, &error)),', 1
        ),
        "追加写的错误没往上报": source.replace(write_failed, "Err(_) => Ok(()),", 1),
        "写成了不记新长度（下一次截回会截错地方）": source.replace(written, "", 1),
        "截不回去也不作废日志": source.replace(retire, "", 1),
        "作废了照样写": source.replace(retired_check, "", 1),
        "结束记录绕过 append 直接写（写失败不截回）": source.replace(
            end_append,
            'write_or_injected_fault(&self.file, &frame).map_err(|error| self.fail("写", &path, &error))?;',
            1,
        ),
        "结束记录写的错误没往上报": source.replace(end_append, end_append[:-2] + ";", 1),
        "逐次落盘的「开始」不落盘": source.replace(each_syncs, "None => Ok(()),", 1),
        "成组落盘的「开始」在发射的线程上等盘": source.replace(
            handed_to_background, "Some(_) => self.sync_now(path),", 1
        ),
        "后台落盘失败过，下一条「开始」也不先同步落": source.replace(retry_after_background, "", 1),
        "fdatasync 的错误没往上报": source.replace(sync_error, "Ok(())", 1),
        "逐次落盘的结束记录也单独落了盘（白费单文件格式省下的那一次）": source.replace(
            others_not, "None => self.sync_now(path),", 1
        ),
        "成组落盘的故障结局没有立即落": source.replace(group_fails, "", 1),
        "日志文件不是「不存在才建」": source.replace(create_new, ".create(true)", 1),
        "新建文件漏了 append，写的位置就不保证总在末尾": source.replace(append_true, "", 1),
        "open 不查旧证据就直接建目录": source.replace(old_evidence_loop, "for name in [] as [&str; 0] {", 1),
        "open 建目录的错误没往上报": source.replace(create_dir_all, create_dir_all[:-2] + ";"),
        "open 里 fsync 目录的错误没往上报": source.replace(open_sync, open_sync[:-2] + ";"),
    }
    for what, mutated in cases.items():
        assert mutated != source, what
        assert journal_write_problems(mutated), f"没抓住：{what}"
    # 一步只剩行尾注释、块注释：不算数。
    for how in ("// ", "/* "):
        tail = " */" if how == "/* " else ""
        hollowed = how + sync_now + tail
        mutated = source.replace(sync_now, "Ok(()) " + hollowed, 1)
        assert journal_write_problems(mutated), f"没抓住：fdatasync 那一步只剩 {how.strip()} 注释"
    # 注释里提这些写法不算：加了照样不红。
    commented = source.replace(
        sync_now, sync_now + '  // 不是 sync_and_probe(&self.file) 也不是 for name in ["mem.txt"]', 1
    )
    assert journal_write_problems(commented) == []


def test_the_dort_backend_has_no_handwritten_unsafe():
    # 壳、门面的入口、纯逻辑层都靠类型与 `catch_unwind` 守规矩，没有手写的 unsafe；整个非测试源码树都没有。
    sources = _backend_sources()
    assert SHELL in sources and len(sources) >= 10, sorted(sources)
    for name, source in sources.items():
        assert not uses_unsafe(source), f"{name} 里有 unsafe（backend-dort 不该有）"


def pyo3_lines(manifest: str) -> list[str]:
    """清单里写 pyo3 依赖的行（去掉注释）。"""
    uncommented = re.sub(r"#.*", "", manifest)
    return [line.strip() for line in uncommented.splitlines() if re.match(r"\s*pyo3\b", line)]


def test_the_pyo3_check_catches_a_crate_that_pins_its_own_version():
    assert pyo3_lines("pyo3.workspace = true\n") == ["pyo3.workspace = true"]
    assert pyo3_lines('[dependencies]\npyo3 = { version = "0.30.1", features = ["abi3-py310"] }\n')
    assert pyo3_lines('pyo3 = "0.30"\n')
    assert pyo3_lines('# pyo3 = "0.1"\n') == []


def test_pyo3_is_pinned_exactly_once_in_the_workspace_on_the_stable_abi_for_python_3_10():
    workspace = _read("Cargo.toml")
    pinned = re.search(r"^pyo3\s*=\s*\{(?P<body>[^}]*)\}", workspace, re.MULTILINE)
    assert pinned, "[workspace.dependencies] 里没有 pyo3"
    assert re.search(r'version\s*=\s*"=\d+\.\d+\.\d+"', pinned["body"]), "pyo3 要精确钉（=x.y.z）"
    assert '"abi3-py310"' in pinned["body"], "abi3 档位是 py310（requires-python 不动）"
    assert "abi3-py311" not in pinned["body"]
    # 各 crate 只许 `pyo3.workspace = true`：自己另写一个版本就绕开了上面的钉版。
    for path in sorted(ROOT.glob("crates/*/Cargo.toml")):
        for line in pyo3_lines(path.read_text(encoding="utf-8")):
            assert re.fullmatch(
                r"pyo3\.workspace\s*=\s*true|pyo3\s*=\s*\{\s*workspace\s*=\s*true\s*\}", line
            ), f"{path.relative_to(ROOT)}：{line}（pyo3 的版本与特性只在根 Cargo.toml 写一处）"
    assert "pyo3.workspace = true" in _read("crates/py/Cargo.toml")
    # extension-module 特性在 pyo3 0.29 已弃用，maturin ≥ 1.9.4 自己设 PYO3_BUILD_EXTENSION_MODULE：不开。
    for path in _cargo_tomls():
        uncommented = re.sub(r"#.*", "", path.read_text(encoding="utf-8"))
        assert "extension-module" not in uncommented, path


def test_the_extension_is_a_cdylib_named_rt_with_no_rust_test_targets():
    manifest = _read("crates/py/Cargo.toml")
    assert re.search(r'^name\s*=\s*"_rt"', manifest, re.MULTILINE)
    assert re.search(r'^crate-type\s*=\s*\["cdylib"\]', manifest, re.MULTILINE)
    # cdylib 链接不成集成测试；Python 的 tests/rt 就是它的测试。
    assert re.search(r"^test\s*=\s*false", manifest, re.MULTILINE)
    assert re.search(r"^doctest\s*=\s*false", manifest, re.MULTILINE)
    assert re.search(r"^workspace\s*=\s*true", manifest, re.MULTILINE), "[lints] workspace = true"
    assert WORKSPACE_MEMBERS in _read("Cargo.toml")  # 清单的钉法见文件末尾「逐算子设备层」一节


def test_maturin_builds_the_package_and_is_pinned_exactly_in_dev_and_constraints():
    pyproject = _read("pyproject.toml")
    assert 'build-backend = "maturin"' in pyproject
    assert re.search(r'requires\s*=\s*\["maturin>=1\.9\.4,<2"\]', pyproject)
    assert 'requires-python = ">=3.10"' in pyproject, "Python 下界不动"
    assert "[tool.setuptools" not in pyproject
    maturin = re.search(r"\[tool\.maturin\](?P<body>.*?)(?:\n\[|\Z)", pyproject, re.DOTALL)
    assert maturin, "没有 [tool.maturin]"
    for key, value in (
        ("python-source", "python"),
        ("module-name", "dopeadapter._rt"),
        ("manifest-path", "crates/py/Cargo.toml"),
    ):
        assert re.search(rf'^{key}\s*=\s*"{re.escape(value)}"', maturin["body"], re.MULTILINE), key
    in_dev = re.search(r'"maturin==(\d+\.\d+\.\d+)"', pyproject)
    in_constraints = re.search(r"^maturin==(\d+\.\d+\.\d+)$", _read("constraints.txt"), re.MULTILINE)
    assert in_dev and in_constraints, "dev 依赖与 constraints.txt 都要精确钉 maturin"
    assert in_dev[1] == in_constraints[1], "两处钉的 maturin 版本要同一个"


def test_the_built_extension_is_not_checked_in():
    assert "python/dopeadapter/*.so" in _read(".gitignore").splitlines()


# ───────────────────────── 测试钩子在 Cargo 特性后面：正式的轮子不带 ─────────────────────────
# crates/py 导出几个下划线开头的测试钩子（如假后端上的 `_fake_touched`、`_fake_journal`：tests/rt 要
# 它们才能直接摆布假后端的内部状态）。它们都在 Cargo 特性 `test-hooks` 后面：默认不开，`make venv` 与
# `make ext` 编的开发构建才开（正式的轮子是 `maturin build` 或 `pip wheel` 出的，不带）。钉的是两件事：
# 特性存在、不在默认特性里、打包配置不替人开它；每个下划线开头的钩子的定义处都在特性后面（新加一个钩子
# 忘了门也会红）；开发构建的几条命令都开它，tests/rt 才拿得到钩子。

GATE = '#[cfg(feature = "test-hooks")]'


def feature_table(manifest: str) -> dict[str, str]:
    """清单里 `[features]` 表的内容：{特性名: 右边的文本}，去掉注释（只认一行一个特性的写法）。"""
    code = re.sub(r"#.*", "", manifest)
    table = re.search(r"^\[features\][ \t]*\n(.*?)(?=^\[|\Z)", code, re.DOTALL | re.MULTILINE)
    if table is None:
        return {}
    return {
        found[1]: found[2]
        for found in re.finditer(
            r'^[ \t]*"?([A-Za-z0-9_-]+)"?[ \t]*=[ \t]*(.*?)[ \t]*$', table[1], re.MULTILINE
        )
    }


def default_build_problems(crate_manifest: str, pyproject: str, other_manifests: dict[str, str]) -> list[str]:
    """默认的构建会不会把测试钩子带进正式的轮子：返回问题清单，空表示不会。"""
    found: list[str] = []
    features = feature_table(crate_manifest)
    if features.get("test-hooks") != "[]":
        found.append(f"crates/py/Cargo.toml 的 [features] 里要有 `test-hooks = []`，现在是 {features}")
    if "test-hooks" in features.get("default", ""):
        found.append(
            "默认特性（default）里不许有 test-hooks：正式的轮子（maturin build、pip wheel）会带上钩子"
        )
    maturin = re.search(r"\[tool\.maturin\](?P<body>.*?)(?:\n\[|\Z)", pyproject, re.DOTALL)
    body = re.sub(r"#.*", "", maturin["body"]) if maturin else ""
    if re.search(r"^\s*(features|all-features)\s*=", body, re.MULTILINE):
        found.append("pyproject.toml 的 [tool.maturin] 不许开特性：它管所有构建，正式的轮子也会带上钩子")
    for name, text in other_manifests.items():
        if "test-hooks" in re.sub(r"#.*", "", text):
            found.append(f"{name} 提到了 test-hooks：特性只在 crates/py 自己声明，别处不许替它开")
    return found


def test_the_test_hooks_have_a_cargo_feature_that_the_default_build_does_not_turn_on():
    py_manifest = ROOT / "crates" / "py" / "Cargo.toml"
    others = {
        str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in _cargo_tomls() if p != py_manifest
    }
    found = default_build_problems(py_manifest.read_text(encoding="utf-8"), _read("pyproject.toml"), others)
    assert not found, "\n".join(found)


def test_the_default_build_check_catches_every_way_of_shipping_the_hooks():
    py_manifest, pyproject = _read("crates/py/Cargo.toml"), _read("pyproject.toml")
    assert default_build_problems(py_manifest, pyproject, {}) == []
    cases = {
        "特性没有了": py_manifest.replace("test-hooks = []", ""),
        "特性被改成依赖别的": py_manifest.replace("test-hooks = []", 'test-hooks = ["dopeadapter-core/x"]'),
        "默认特性里开着它": py_manifest.replace(
            "test-hooks = []", 'test-hooks = []\ndefault = ["test-hooks"]'
        ),
    }
    for what, mutated in cases.items():
        assert mutated != py_manifest, what
        assert default_build_problems(mutated, pyproject, {}), f"没抓住：{what}"
    on_in_packaging = pyproject.replace("[tool.maturin]\n", '[tool.maturin]\nfeatures = ["test-hooks"]\n', 1)
    assert on_in_packaging != pyproject
    assert default_build_problems(py_manifest, on_in_packaging, {}), "没抓住：打包配置替人开了特性"
    assert default_build_problems(
        py_manifest, pyproject, {"Cargo.toml": 'x = { features = ["test-hooks"] }'}
    ), "没抓住：别的清单替它开了特性"
    # 注释里提到它不算。
    assert (
        default_build_problems(py_manifest, pyproject, {"Cargo.toml": "# test-hooks 只在 crates/py 里\n"})
        == []
    )


# 钩子是方法（`#[pymethods]` 里的 `#[pyo3(name = "_x")]`，eager.rs 里的 `_fake_*`），属性还可以折成多行
# （`#[pyo3(` 换行 `name = "_x",` 换行 `signature = (…)` 换行 `)]`）。按「属性」认：crates/py/src/ 下每个
# 源码文件里，凡 `#[pyo3(…)]` 里写了 `name = "_x"` 的那一项，属性里都要有 `#[cfg(feature = "test-hooks")]`。
# 方法上的钩子不经 lib.rs 导出，只查定义处；模块级的钩子（`#[pyfunction]`）现在没有下划线开头的（都是
# 公开接口），加了的话这里也认得出——钩子不分模块级还是方法级，都用同一套「属性里有没有门」来判。


def _balanced_end(code: str, start: int) -> int:
    """`code[start]` 是 `[` 或 `(` 时，与它配对的闭括号之后的位置（只数这两种括号）；不配对就到文本末尾。"""
    depth = 0
    for index in range(start, len(code)):
        depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(code[index], 0)
        if depth == 0:
            return index + 1
    return len(code)


def hook_items(source: str) -> list[tuple[str, str, bool]]:
    """源码里的钩子：[(Python 名字, Rust 函数名, 属性里有没有 test-hooks 的门)]。

    钩子是 `#[pyo3(…)]` 里写了 `name = "_x"` 的项，单行或折成几行都认；它的属性是从上一项的结尾
    （`;`、`{`、`}`）到 `fn` 之间的全部文本，去掉空白再找门。只看代码、不看整行注释。
    """
    code = _code_only(source)
    found = []
    for attribute in re.finditer(r"#\[pyo3\(", code):
        end = _balanced_end(code, attribute.start() + 1)
        named = re.search(r'name="(_[A-Za-z0-9_]+)"', _squash(code[attribute.start() : end]))
        if named is None:
            continue
        function = re.search(r"\bfn\s+(\w+)", code[end:])
        if function is None:
            found.append((named[1], "?", False))
            continue
        boundary = max(code.rfind(mark, 0, attribute.start()) for mark in ";{}")
        item = code[boundary + 1 : end + function.start()]
        found.append((named[1], function[1], _squash(GATE) in _squash(item)))
    return found


def method_hook_problems(source: str, name: str) -> list[str]:
    """`name` 这个源码文件里没有门的钩子，一条一句人话；空表示都在 `test-hooks` 特性后面。"""
    return [
        f"{name} 里的钩子 {python}（{rust}）没有 {GATE}：它会随正式的轮子发出去"
        for python, rust, gated in hook_items(source)
        if not gated
    ]


def _extension_sources() -> dict[str, str]:
    paths = sorted((ROOT / "crates" / "py" / "src").glob("*.rs"))
    # build_info、eager、eager_errors、eager_fake、eager_image、eager_launch、errors、lib
    assert len(paths) >= 8, paths
    return {path.name: path.read_text(encoding="utf-8") for path in paths}


def test_every_hook_in_every_extension_source_is_behind_the_test_hooks_feature():
    sources = _extension_sources()
    found = [line for name, text in sources.items() for line in method_hook_problems(text, name)]
    assert not found, "\n".join(found)
    # 检查不能空转：eager.rs 里（含折成几行的属性）的钩子都认得出来。
    eager = {python for python, _, _ in hook_items(sources["eager.rs"])}
    assert eager >= {"_fake_touched", "_fake_set_info", "_fake_journal"}, eager


def _in_impl(body: str) -> str:
    return "\nimpl X {\n" + body + "}\n"


def test_the_method_hook_gate_scan_catches_every_way_of_leaking_a_hook():
    eager = _read("crates/py/src/eager.rs")
    assert method_hook_problems(eager, "eager.rs") == [], "夹具：真源码里的钩子都有门"
    one_line = GATE + '\n    #[pyo3(name = "_fake_journal")]'
    folded = GATE + '\n    #[pyo3(\n        name = "_fake_set_info",'
    assert one_line in eager and folded in eager, "夹具：单行的属性与折成几行的属性都在"
    drop_gate = len(GATE) + len("\n    ")  # 去掉门这一行与它后面的换行缩进
    cases = {
        "单行属性的钩子没有门（删掉 _fake_journal 的门）": eager.replace(one_line, one_line[drop_gate:]),
        "折成几行的属性的钩子没有门": eager.replace(folded, folded[drop_gate:]),
        "门只剩一句整行注释": eager.replace(one_line, "    // " + one_line.lstrip()),
        "新加的钩子忘了门（折成几行的属性）": eager
        + _in_impl(
            '    #[pyo3(\n        name = "_new_hook",\n        signature = ()\n    )]\n'
            "    fn new_hook(&self) {}\n"
        ),
        "name 写在 signature 之后": eager
        + _in_impl('    #[pyo3(signature = (x), name = "_late")]\n    fn late(&self, x: u8) {}\n'),
        "上一项的门不算下一项的": eager
        + _in_impl(
            f'    {GATE}\n    #[pyo3(name = "_a")]\n    fn a(&self) {{}}\n'
            '    #[pyo3(name = "_b")]\n    fn b(&self) {}\n'
        ),
    }
    for what, mutated in cases.items():
        assert mutated != eager, what
        assert method_hook_problems(mutated, "eager.rs"), f"没抓住：{what}"
    # 下划线开头才是钩子：公开的方法没有门不算问题；门与别的属性隔着几行照样认。
    fine = eager + _in_impl(
        "    #[pyo3(signature = (x))]\n    fn public(&self, x: u8) {}\n"
        '    #[pyo3(name = "public_name")]\n    fn renamed(&self) {}\n'
        f"    {GATE}\n    #[allow(clippy::too_many_arguments)]\n"
        '    #[pyo3(\n        name = "_gated",\n    )]\n    fn gated(&self) {}\n'
    )
    assert method_hook_problems(fine, "eager.rs") == []


def test_the_development_builds_turn_the_test_hooks_on_so_tests_rt_can_get_at_them():
    # make ext（maturin develop）与 make venv 的装包（maturin 作 PEP 517 后端，经 MATURIN_PEP517_ARGS 传参数）
    # 都开 test-hooks：tests/rt 经编好的扩展去跑，扩展不带钩子，conftest 的守护就响亮地红。
    # 远端 CI 归 qa-check 管。
    makefile = _read("Makefile")
    ext = re.search(r"^\$\(EXT\):.*\n(?P<recipe>(?:\t.*\n)+)", makefile, re.MULTILINE)
    assert ext, "Makefile 里找不到 $(EXT) 的配方"
    assert re.search(r"maturin develop --release --features test-hooks\b", ext["recipe"]), ext["recipe"]
    venv = re.search(r"^venv:.*\n(?P<recipe>(?:\t.*\n)+)", makefile, re.MULTILINE)
    assert venv, "Makefile 里找不到 venv 的配方"
    wanted = 'MATURIN_PEP517_ARGS="--features test-hooks"'
    assert wanted in venv["recipe"], f"make venv 装包要带 {wanted}：{venv['recipe']}"
    # 开特性只许出现在开发构建里：Makefile 里别处（比如将来加的出轮子的目标）不许带它。
    mentions = [
        line for line in makefile.splitlines() if "test-hooks" in line and not line.lstrip().startswith("#")
    ]
    assert all(
        ("maturin develop" in line or "MATURIN_PEP517_ARGS" in line or "clippy" in line) for line in mentions
    ), mentions


def test_venv_and_ext_go_through_the_cargo_lookup_of_the_makefile():
    # 装包与重编扩展都要 cargo：venv 依赖 require-cargo（T9 的取法：PATH 里有就用，没有退到
    # ~/.cargo/bin/cargo，都没有明确失败），并把 cargo 所在目录前置进装包命令的 PATH——
    # pip 里的 maturin 靠 PATH 找 cargo。
    # 缺 cargo 的报错文案只有 require-cargo 那一份。
    makefile = _read("Makefile")
    assert re.search(r"^venv:\s*require-cargo\s*$", makefile, re.MULTILINE), "venv 要依赖 require-cargo"
    venv = re.search(r"^venv:.*\n(?P<recipe>(?:\t.*\n)+)", makefile, re.MULTILINE)
    assert venv and 'PATH="$(CARGO_PATH)"' in venv["recipe"], "装包命令要把 cargo 的目录前置进 PATH"
    assert makefile.count("没找到 cargo") == 1 and "缺 cargo" not in makefile, (
        "报错文案只留 require-cargo 一份"
    )


def test_test_depends_on_ext_so_check_cannot_pass_on_a_stale_extension():
    makefile = _read("Makefile")
    assert re.search(r"^test:\s*ext\s*$", makefile, re.MULTILINE), "test 要依赖 ext"
    assert re.search(r"^check:\s*test\b", makefile, re.MULTILINE), "check 要经 test 走到 ext"
    assert "tools/ext_freshness.py --list" in makefile, "输入清单只在 ext_freshness.py 里定义一处"


def test_the_build_environment_is_constrained_by_constraints_txt_too():
    # pip 的 -c 只管最终装进 venv 的包，不管为构建开的隔离环境里的 maturin：
    # 新版 pip 认 PIP_BUILD_CONSTRAINT，旧版认 PIP_CONSTRAINT（实测：只设其中一个，另一种 pip 就不钉）。
    # Makefile 的装包命令要两个一起设（远端 CI 归 qa-check 管）。
    for relative in ("Makefile",):
        text = _read(relative)
        assert "PIP_CONSTRAINT=constraints.txt" in text, relative
        assert "PIP_BUILD_CONSTRAINT=constraints.txt" in text, relative


# ───────────────────────── 在临时目录里真跑 make ─────────────────────────


def _repo_mirror(tmp_path: pathlib.Path, *, extension: str = "fresh") -> pathlib.Path:
    """一棵小仓：真的 Makefile 与 tools/ext_freshness.py，加几个假的 Rust 源码与一个假的 .so。

    extension：fresh（.so 比所有输入都新）、stale（有一个输入比 .so 新）、missing（没有 .so）。
    """
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copy(ROOT / "Makefile", root / "Makefile")
    (root / "tools").mkdir()
    shutil.copy(ROOT / "tools" / "ext_freshness.py", root / "tools" / "ext_freshness.py")
    old, new = 1_000_000_000, 1_000_000_100
    for name in (
        "crates/c/Cargo.toml",
        "crates/c/src/lib.rs",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "pyproject.toml",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # require-cargo 要读钉的版本：小仓里的 rust-toolchain.toml 得是真能读的样子（假 cargo 自报同一个）。
        path.write_text(
            toolchain_file(FAKE_TOOLCHAIN) if name == "rust-toolchain.toml" else "x", encoding="utf-8"
        )
        os.utime(path, ns=(old * 10**9,) * 2)
    if extension != "missing":
        so = root / "python" / "dopeadapter" / "_rt.abi3.so"
        so.parent.mkdir(parents=True)
        so.write_text("x", encoding="utf-8")
        os.utime(so, ns=(new * 10**9,) * 2)
    return root


def _make(
    root: pathlib.Path,
    *args: str,
    path: str,
    home: pathlib.Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    make = shutil.which("make")
    assert make, "本机没有 make"
    return subprocess.run(
        [make, "-C", str(root), *args],
        env={"PATH": path, "HOME": str(home), **(extra_env or {})},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",  # 输出里有乱码时让断言说清楚，而不是在解码处崩掉
        check=False,
    )


def _bin_with(tmp_path: pathlib.Path, *, cargo: bool) -> str:
    """一个只有 python3（Makefile 解析时要它列输入清单）的 PATH 目录，按需再放一个假的 cargo。"""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    if not (bin_dir / "python3").exists():
        (bin_dir / "python3").symlink_to(sys.executable)
    if cargo:
        _write_fake_cargo(bin_dir / "cargo")
    return str(bin_dir)


@pytest.mark.parametrize(
    "newer",
    [
        "crates/c/src/lib.rs",
        "crates/c/Cargo.toml",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "pyproject.toml",
    ],
)
def test_make_ext_rebuilds_when_any_input_is_newer_than_the_extension(tmp_path, newer):
    root = _repo_mirror(tmp_path)
    path, home = _bin_with(tmp_path, cargo=True), tmp_path / "home"
    home.mkdir()
    fresh = _make(root, "-n", "ext", path=path, home=home)
    assert fresh.returncode == 0, fresh.stderr
    assert "maturin" not in fresh.stdout, "没有输入比 .so 新，不该重编"

    os.utime(root / newer, ns=(1_000_000_500 * 10**9,) * 2)
    stale = _make(root, "-n", "ext", path=path, home=home)
    assert stale.returncode == 0, stale.stderr
    assert ".venv/bin/maturin develop --release" in stale.stdout, f"{newer} 比 .so 新，该重编"


def test_make_ext_builds_when_there_is_no_extension_at_all(tmp_path):
    root = _repo_mirror(tmp_path, extension="missing")
    home = tmp_path / "home"
    home.mkdir()
    result = _make(root, "-n", "ext", path=_bin_with(tmp_path, cargo=True), home=home)
    assert ".venv/bin/maturin develop --release" in result.stdout


# ───────────────────────── make ext 真跑一遍：.so 的修改时间 ─────────────────────────
# 为什么要真跑：「过期」靠 .so 与输入的修改时间比。maturin 在 macOS 上把 target/release/lib_rt.dylib 拷成 .so
# 时带着 dylib 的修改时间；cargo 没东西要重链（只改了 Rust 测试文件或 pyproject.toml）时 dylib 不动，
# 装出来的 .so 还是旧时间——make 与 conftest 会一直判它过期，而 make ext 清不掉。
# `make -n` 看不出这件事（它不跑配方），所以下面在临时小仓里用一个假的 maturin 真跑：
# 它做的事与 macOS 上的 maturin 一样（shutil.copy2 保留修改时间），所以在哪个系统上跑结果都一样。

SO = "python/dopeadapter/_rt.abi3.so"


def _real_path(tmp_path: pathlib.Path) -> str:
    """真跑 make 用的 PATH：假 cargo 在最前（require-cargo 要它），再加系统目录（配方里有 mkdir、touch）。"""
    return f"{_bin_with(tmp_path, cargo=True)}:/usr/bin:/bin"


def _old_dylib(root: pathlib.Path) -> pathlib.Path:
    """cargo 没东西要重链时留在 target/ 里的旧 dylib：修改时间比后来才改的输入旧。"""
    dylib = root / "target" / "release" / "lib_rt.dylib"
    dylib.parent.mkdir(parents=True)
    dylib.write_text("old dylib", encoding="utf-8")
    os.utime(dylib, ns=(1_000_000_100 * 10**9,) * 2)
    return dylib


def _fake_maturin(root: pathlib.Path, body: str) -> None:
    """装一个假的 .venv/bin/maturin（Python 脚本，在小仓根目录里跑）：body 就是它「编」的过程。"""
    script = root / ".venv" / "bin" / "maturin"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        f"#!{sys.executable}\nimport os, shutil, time\n{textwrap.dedent(body)}", encoding="utf-8"
    )
    script.chmod(0o755)


def _freshness_exit(root: pathlib.Path) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, str(root / "tools" / "ext_freshness.py"), str(root / SO)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout


def test_make_ext_leaves_the_extension_fresh_even_when_maturin_installs_an_old_dylib(tmp_path):
    root = _repo_mirror(tmp_path)
    dylib = _old_dylib(root)
    _fake_maturin(root, f"shutil.copy2({str(dylib)!r}, {SO!r})  # 与 maturin 一样保留 dylib 的修改时间")
    os.utime(root / "pyproject.toml", ns=(1_000_000_500 * 10**9,) * 2)  # 起点：有一个输入比 .so 新
    assert _freshness_exit(root)[0] == 1
    home = tmp_path / "home"
    home.mkdir()
    path = _real_path(tmp_path)

    built = _make(root, "ext", path=path, home=home)
    assert built.returncode == 0, built.stdout + built.stderr
    code, out = _freshness_exit(root)
    assert code == 0, f"make ext 之后扩展还是被判过期（提示里叫人做的这一步清不掉它）：{out}"
    assert _make(root, "-q", "ext", path=path, home=home).returncode == 0, "make 自己也还觉得它过期"
    again = _make(root, "-n", "ext", path=path, home=home)
    assert "maturin" not in again.stdout, "没有输入比 .so 新，不该再重编"


def test_an_input_saved_while_the_build_runs_still_counts_as_newer_than_the_extension(tmp_path):
    # .so 的时间要盖成「这次编译开始的时刻」，不是结束的时刻：构建进行中才存盘的输入没有被编进去，
    # 盖成结束时刻会把它漏过去，.so 就成了「看着新、其实旧」——正是过期检查要防的那种静默。
    root = _repo_mirror(tmp_path, extension="missing")
    dylib = _old_dylib(root)
    _fake_maturin(
        root,
        f"""
        t = time.time()
        os.utime("crates/c/src/lib.rs", (t, t))  # 构建进行中，有人存了一下源码
        time.sleep(0.05)  # 之后构建才结束、装出 .so
        os.makedirs("python/dopeadapter", exist_ok=True)
        shutil.copy2({str(dylib)!r}, {SO!r})
        """,
    )
    home = tmp_path / "home"
    home.mkdir()
    built = _make(root, "ext", path=_real_path(tmp_path), home=home)
    assert built.returncode == 0, built.stdout + built.stderr
    code, out = _freshness_exit(root)
    assert code == 1 and "crates/c/src/lib.rs" in out, f"构建进行中才存的输入被当成已经编进去了：{out!r}"


def test_make_ext_fails_loudly_when_maturin_leaves_no_extension_where_the_makefile_expects_it(tmp_path):
    root = _repo_mirror(tmp_path, extension="missing")
    # 目录有（真 maturin 总是先建好它），但扩展没装出来：
    # 没有这个目录的话 touch 自己就会报错，测不出配方里有没有核对。
    _fake_maturin(root, 'os.makedirs("python/dopeadapter", exist_ok=True)  # 跑完了，什么也没装')
    home = tmp_path / "home"
    home.mkdir()
    result = _make(root, "ext", path=_real_path(tmp_path), home=home)
    assert result.returncode != 0, "maturin 没装出扩展，make ext 却成功了"
    assert "_rt.abi3.so" in result.stderr, result.stderr
    assert not (root / SO).exists(), "不能留下一个空的 .so（touch 找不到文件会新建一个）"


def test_ext_and_venv_put_the_cargo_directory_first_on_path_only_when_cargo_is_a_fallback(tmp_path):
    root = _repo_mirror(tmp_path, extension="missing")
    home = tmp_path / "home"
    (home / ".cargo" / "bin").mkdir(parents=True)
    (home / ".cargo" / "bin" / "cargo").write_text("#!/bin/sh\n", encoding="utf-8")
    (home / ".cargo" / "bin" / "cargo").chmod(0o755)
    # PATH 里没有 cargo、只有 ~/.cargo/bin/cargo（推送钩子的环境）：
    # 目录前置进 PATH，maturin 与 pip 才找得到 cargo。
    fallback = _bin_with(tmp_path, cargo=False)
    for target in ("ext", "venv"):
        result = _make(root, "-n", target, path=fallback, home=home)
        assert result.returncode == 0, result.stderr
        assert f'PATH="{home}/.cargo/bin/:$PATH"' in result.stdout, (target, result.stdout)
    # PATH 里本来就有 cargo：不多此一举。
    on_path = _make(root, "-n", "ext", path=_bin_with(tmp_path, cargo=True), home=home)
    assert 'PATH="$PATH" .venv/bin/maturin' in on_path.stdout, on_path.stdout


def test_make_ext_without_cargo_or_without_a_venv_fails_loudly(tmp_path):
    root = _repo_mirror(tmp_path, extension="missing")
    home = tmp_path / "home"  # 空的：没有 ~/.cargo/bin/cargo 这条退路
    home.mkdir()
    no_cargo = _make(root, "ext", path=_bin_with(tmp_path, cargo=False), home=home)
    assert no_cargo.returncode != 0
    assert "没找到 cargo" in no_cargo.stderr and "rustup" in no_cargo.stderr, no_cargo.stderr
    # 有 cargo：假 cargo 在最前，再加系统目录（预检要 sed 取本机三元组，只放一个 bin 目录找不到它）。
    no_venv = _make(root, "ext", path=_real_path(tmp_path), home=home)
    assert no_venv.returncode != 0
    assert "make venv" in no_venv.stderr, no_venv.stderr  # 有 cargo、没 venv：告诉人先 make venv


def test_make_venv_without_cargo_fails_loudly_and_says_how_to_install_rust(tmp_path):
    # 真跑一遍，在临时的小仓里：PATH 里只有 python3、没有 cargo，HOME 指到空目录（否则会落到
    # ~/.cargo/bin/cargo 这条退路，真去建 venv）。venv 依赖 require-cargo，
    # 所以在它那一步停下、打出 rustup 的提示；
    # 没有这一步，失败只会是后面某个 command not found，不会提 rustup，也不会留下 .venv。
    root = _repo_mirror(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    result = _make(root, "venv", path=_bin_with(tmp_path, cargo=False), home=home)
    assert result.returncode != 0
    assert "没找到 cargo" in result.stderr and "rustup" in result.stderr, result.stderr
    assert not (root / ".venv").exists(), "缺 cargo 时不该已经建了 venv"


def test_importing_dopeadapter_does_not_load_the_extension():
    code = (
        "import sys, dopeadapter; "
        "bad = [m for m in ('dopeadapter._rt', 'dopeadapter.rt', 'dopeadapter.eager') if m in sys.modules]; "
        "assert not bad, bad"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python")}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# ───────────────────────── Rust 门：--locked 与离线的依赖预检 ─────────────────────────
# backend-dort 并进来之后，workspace 的锁里有 Gitea cargo 仓库的包与按提交号钉的 git 依赖：
# 新机器上 cargo 的缓存还冷、又没有令牌时，连 core 的 cargo test 都解析不了，
# 而 cargo 自己的报错只说「要配凭证提供者」，看不出该做什么。
# 所以 cargo 的几道门之前先有一道离线预检（目标 require-rust-deps），没过就停下、说怎么补；
# 门里的 cargo 都带 --locked：改了依赖却没提交 Cargo.lock 时报错，
# 不悄悄改写锁文件、让门绿着推上去一把旧锁。
# 下面在临时小仓里真跑 make，PATH 里放一个会记下每次调用的假 cargo：
# 钉的是 make 的行为，不是 Makefile 的某种写法。

CARGO_SAYS = "error: failed to get `libdope` as a dependency of package `dopeadapter-backend-dort`（假的）"


# 假 cargo 报的本机目标三元组：不是任何开发机的真值，才看得出预检用的是 cargo 自己报的那一个。
FAKE_HOST = "riscv64gc-unknown-linux-gnu"

# 小仓里 rust-toolchain.toml 钉的版本，假 cargo 默认自报同一个：不是仓里真钉的那一版，才看得出 Makefile 读的是
# 当前目录的 rust-toolchain.toml、不是把某个数写死了。
FAKE_TOOLCHAIN = "1.77.7"


def toolchain_file(channel: str) -> str:
    """一份 rust-toolchain.toml，写法与仓里真的那份一样（channel 一行、components 一行）。"""
    return f'[toolchain]\nchannel = "{channel}"\ncomponents = ["clippy", "rustfmt"]\n'


def _write_fake_cargo(
    path: pathlib.Path,
    *,
    calls: pathlib.Path | None = None,
    metadata_stderr: str | None = None,
    host: str | None = FAKE_HOST,
    version: str | None = FAKE_TOOLCHAIN,
) -> None:
    """写一个假的 cargo。

    像真的一样回答 `--version`（打一行 `cargo <版本> (…)`；version 给 None 就像 rustup 的代理没装钉住的
    工具链时那样，往 stderr 写一句报错、以 1 退出）与 `-vV`（打一行 `host: <三元组>`；host 给 None 就什么也
    不打，模拟取不到）；
    calls 给了，每被调用一次就把收到的参数记成一行；metadata_stderr 给了，`cargo metadata` 就把这句话写到
    stderr 并以 101（cargo 报错的退出码）退出，模拟依赖在本机取不全；别的子命令都成功。
    """
    lines = ["#!/bin/sh"]
    if calls is not None:
        lines.append(f'echo "$*" >> {shlex.quote(str(calls))}')
    if version is not None:
        said = f"cargo {version} (0123abcde 2026-01-01)"
        lines += ['if [ "$1" = --version ]; then', f"  echo {shlex.quote(said)}", "  exit 0", "fi"]
    else:
        said = f"error: toolchain '{FAKE_TOOLCHAIN}-{FAKE_HOST}' is not installed"
        lines += ['if [ "$1" = --version ]; then', f"  echo {shlex.quote(said)} >&2", "  exit 1", "fi"]
    if host is not None:
        lines += ['if [ "$1" = -vV ]; then', f"  echo {shlex.quote('host: ' + host)}", "  exit 0", "fi"]
    if metadata_stderr is not None:
        lines += [
            'if [ "$1" = metadata ]; then',
            f"  echo {shlex.quote(metadata_stderr)} >&2",
            "  exit 101",
            "fi",
        ]
    lines.append("exit 0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)


def _recording_cargo(
    tmp_path: pathlib.Path,
    *,
    metadata_stderr: str | None = None,
    host: str | None = FAKE_HOST,
    version: str | None = FAKE_TOOLCHAIN,
) -> tuple[str, pathlib.Path]:
    """真跑 make 用的 PATH，加上假 cargo 的调用记录文件（每行一次调用收到的参数）。"""
    bin_dir = pathlib.Path(_bin_with(tmp_path, cargo=False))
    calls = tmp_path / "cargo-calls.txt"
    _write_fake_cargo(
        bin_dir / "cargo", calls=calls, metadata_stderr=metadata_stderr, host=host, version=version
    )
    return f"{bin_dir}:/usr/bin:/bin", calls


def _cargo_calls(calls: pathlib.Path) -> list[str]:
    return calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []


def _empty_home(tmp_path: pathlib.Path) -> pathlib.Path:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return home


@pytest.mark.parametrize(
    ("target", "gates"),
    [
        ("rust-test", ["test --workspace --locked"]),
        (
            "rust-lint",
            [
                "clippy --workspace --all-targets --locked -- -D warnings",
                # 守卫的开关在 Cargo 特性 unguarded 后面：上面那一遍带着 --all-targets，把 eager 自己的
                # 开发依赖给自己开的这个特性合并开着，查的是带开关的样子；产品配置（不带特性的库）要单独
                # 再查一遍，不然 make check 里没有人对它跑 clippy，调用点漏了 cfg 之类要等到产品构建才发现。
                "clippy -p dopeadapter-eager --lib --locked -- -D warnings",
                # 测试钩子在 Cargo 特性后面：上面那一遍查的是默认构建（正式的轮子的样子），
                # 钩子的代码要再带着特性查一遍，不然 make check 里没有人对它跑 clippy。
                "clippy -p dopeadapter-py --all-targets --locked --features test-hooks -- -D warnings",
                "clippy -p dopeadapter-eager-capi --all-targets --locked --features c-symbols -- -D warnings",
                "fmt --all --check",
            ],
        ),
    ],
)
def test_the_rust_gates_run_the_dependency_preflight_first_and_lock_every_cargo_that_can_be(
    tmp_path, target, gates
):
    root = _repo_mirror(tmp_path)
    path, calls = _recording_cargo(tmp_path)
    result = _make(root, target, path=path, home=_empty_home(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    seen = _cargo_calls(calls)
    assert len(seen) == 3 + len(gates), seen
    assert seen[0] == "--version", f"最先核 cargo 的版本是不是 rust-toolchain.toml 钉的那一版：{seen}"
    assert seen[1] == "-vV", f"预检先问 cargo 本机的目标三元组：{seen}"
    preflight = seen[2].split()
    assert preflight[0] == "metadata", f"门之前先要有依赖预检（cargo metadata）：{seen}"
    assert "--locked" in preflight and "--offline" in preflight, f"预检要 --locked --offline：{seen[2]}"
    assert "--filter-platform" in preflight, f"预检要按本机平台过滤，与门里的 cargo 一样严：{seen[2]}"
    assert seen[3:] == gates, f"门里的 cargo 命令（fmt 不收 --locked，别的都带）：{seen}"


@pytest.mark.parametrize("target", ["rust-test", "rust-lint"])
def test_a_failing_preflight_stops_the_rust_gates_and_says_how_to_get_the_dependencies(tmp_path, target):
    root = _repo_mirror(tmp_path)
    path, calls = _recording_cargo(tmp_path, metadata_stderr=CARGO_SAYS)
    result = _make(root, target, path=path, home=_empty_home(tmp_path))
    assert result.returncode != 0, "依赖取不全，门却过了"
    called = {c.split()[0] for c in _cargo_calls(calls)}
    assert called == {"--version", "-vV", "metadata"}, (
        f"预检没过，cargo test、clippy、fmt 一个都不该跑（它们会在同一个地方撞出更绕的错）：{called}"
    )
    for needle in (
        CARGO_SAYS,  # cargo 的原话照样给人看
        "CARGO_REGISTRIES_CALCULET_TOKEN",  # 令牌只经环境变量
        "不写进任何文件",
        "cargo fetch --locked",  # 新机器第一次联网取一次
        "之后全程离线",  # 取过一次之后不再联网、不再要令牌
        # 主机名 gitea.dopamine 解析不了、没有令牌时的出路在这份 crate 文档里
        "crates/backend-dort/src/lib.rs",
        "Cargo.lock",  # 另一种原因：改了依赖没提交锁（说法与命令见下一条用例）
    ):
        assert needle in result.stderr, (needle, result.stderr)
    # dort 现在钉在本机的克隆上（上游合入我方补丁之前的过渡来源），不吃注册表令牌，也不要别的凭据：要的是这台
    # 机器上有那个克隆、克隆里有 rev 写的提交；怎么回事、推送前怎么换回上游地址只在 CONTRIBUTING 的
    # 「开发环境」一节写一份，提示里点名并指过去（不重复细节）。
    for needle in ("过渡来源", "CONTRIBUTING.md「开发环境」"):
        assert needle in result.stderr, (needle, result.stderr)
    for stale in ("内网公开", "不要令牌", "私有仓", "SSH 钥匙", "CARGO_REGISTRIES_GITEA_TOKEN"):
        assert stale not in result.stderr, f"提示里不该再有旧说法（旧站注册表、旧副本的取法）：{stale}"
    assert "依赖预检通过" not in result.stdout


def test_the_stale_lock_hint_quotes_cargo_1_99_1_and_names_a_command_that_does_not_upgrade(tmp_path):
    # 钉住的 cargo 1.99.1 在 --locked 下发现锁对不上，原话是 `cannot update the lock file … because --locked
    # was passed`（「needs to be updated」是老版本的说法）。补锁的命令：cargo update --workspace 只按
    # Cargo.toml 的改动补条目、不动别的包；cargo update -p <新依赖> 会报「没有叫这个名字的包」。
    # 这三处（原话、--workspace 只补条目、-p 新依赖报错）都在真 cargo 1.99.1 上离线实测过。
    root = _repo_mirror(tmp_path)
    path, _ = _recording_cargo(tmp_path, metadata_stderr=CARGO_SAYS)
    result = _make(root, "require-rust-deps", path=path, home=_empty_home(tmp_path))
    assert result.returncode != 0
    for needle in ("cannot update the lock file", "cargo update --workspace"):
        assert needle in result.stderr, (needle, result.stderr)
    for stale in ("needs to be updated", "cargo update -p"):
        assert stale not in result.stderr, f"提示里不该再有老版 cargo 的说法或会报错的命令：{stale}"


def test_a_passing_preflight_says_so_in_one_line_and_names_the_platform_intact(tmp_path):
    # UTF-8 的区域设置下，macOS 的 /bin/sh（bash 3.2）会把紧跟在 $host 后面的全角括号的头几个字节
    # 当成变量名的一部分：变量展开成空、后面的字也成了乱码。所以用 C.UTF-8 跑，并核对三元组与前后的字都完整。
    root = _repo_mirror(tmp_path)
    path, _ = _recording_cargo(tmp_path)
    result = _make(
        root,
        "require-rust-deps",
        path=path,
        home=_empty_home(tmp_path),
        extra_env={"LC_ALL": "C.UTF-8"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("依赖预检通过") == 1, result.stdout
    assert f"本机平台（{FAKE_HOST}）要用的依赖都在" in result.stdout, repr(result.stdout)
    assert result.stderr == ""


@pytest.mark.parametrize("host", [FAKE_HOST, "aarch64-apple-darwin"])
def test_the_preflight_only_wants_the_packages_of_the_triple_cargo_reports(tmp_path, host):
    # 预检不能比门里的 cargo 更严：cargo build、test、clippy 只取本机这个平台要用的包，缓存里没有只在
    # Windows 才用的 windows-sys 之类，门照样过；不加 --filter-platform 的 cargo metadata 却会因此红，
    # 把靠 cargo test 顺带填缓存、没跑过 cargo fetch 的机器误拦在门外（提示还叫人联网，
    # 在连不上 gitea 的网络里就是错的）。
    # 三元组取自 cargo 自己（cargo -vV 的 host: 行）；用两个不同的值各跑一遍，写死哪一个都过不了。
    root = _repo_mirror(tmp_path)
    path, calls = _recording_cargo(tmp_path, host=host)
    result = _make(root, "require-rust-deps", path=path, home=_empty_home(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    metadata = next(c.split() for c in _cargo_calls(calls) if c.startswith("metadata"))
    assert metadata.count("--filter-platform") == 1, metadata
    assert metadata[metadata.index("--filter-platform") + 1] == host, metadata
    assert "--locked" in metadata and "--offline" in metadata, "过滤平台不能换掉 --locked 与 --offline"


def test_the_preflight_stops_clearly_when_cargo_reports_no_host_triple(tmp_path):
    # 取不到本机三元组就没法按平台核：停下并说原因，不悄悄退回不过滤（那样会更严，又变回误拦），
    # 也不把空值交给 cargo（它只会说 target was empty）。
    root = _repo_mirror(tmp_path)
    path, calls = _recording_cargo(tmp_path, host=None)
    result = _make(root, "require-rust-deps", path=path, home=_empty_home(tmp_path))
    assert result.returncode != 0
    assert _cargo_calls(calls) == ["--version", "-vV"], "没有三元组，cargo metadata 不该跑"
    assert "目标三元组" in result.stderr and "host:" in result.stderr, result.stderr
    assert "依赖预检通过" not in result.stdout


def test_the_preflight_without_any_cargo_fails_with_the_cargo_message_not_a_cargo_command_not_found(tmp_path):
    root = _repo_mirror(tmp_path)
    result = _make(
        root, "require-rust-deps", path=_bin_with(tmp_path, cargo=False), home=_empty_home(tmp_path)
    )
    assert result.returncode != 0
    assert "没找到 cargo" in result.stderr and "rustup" in result.stderr, result.stderr


# ───────────────────────── cargo 的版本要与 rust-toolchain.toml 钉的一致 ─────────────────────────
# 为什么要核：rust-toolchain.toml 只有 rustup 的 cargo 会读。PATH 里若是别处装的 cargo（Homebrew、发行版
# 自带的），它不读这个文件，钉的版本就悄悄失效——门是绿的，跑的却是别的编译器。所以 require-cargo 找到
# cargo 之后，拿 `cargo --version` 的版本与 rust-toolchain.toml 的 channel 比，不一样就停下并说怎么办。
# 系统自带的 cargo 恰好是钉的那一版（线上宿主机不装 rustup）照样放行。


def _pin_mirror(root: pathlib.Path, channel: str) -> None:
    (root / "rust-toolchain.toml").write_text(toolchain_file(channel), encoding="utf-8")


def _bin_without_cargo(tmp_path: pathlib.Path) -> str:
    """只有 python3 与 sed 的 PATH 目录：不带任何 cargo，也不会漏进系统目录里碰巧装着的 cargo。"""
    bin_dir = pathlib.Path(_bin_with(tmp_path, cargo=False))
    sed = shutil.which("sed")
    assert sed, "本机没有 sed"
    if not (bin_dir / "sed").exists():
        (bin_dir / "sed").symlink_to(sed)
    return str(bin_dir)


@pytest.mark.parametrize("channel", [FAKE_TOOLCHAIN, "1.99.1", "2.0.0"])
def test_require_cargo_lets_the_pinned_version_through_and_reads_the_pin_from_the_toolchain_file(
    tmp_path, channel
):
    # 三个不同的钉法各跑一遍：把某个版本号写死在 Makefile 里的实现，至少有两个过不了。
    root = _repo_mirror(tmp_path)
    _pin_mirror(root, channel)
    path, calls = _recording_cargo(tmp_path, version=channel)
    result = _make(root, "require-cargo", path=path, home=_empty_home(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert _cargo_calls(calls) == ["--version"], "核版本只该问 cargo 一句 --version"
    assert result.stderr == ""


def test_the_real_toolchain_file_is_one_the_makefile_can_read(tmp_path):
    # 仓里真的 rust-toolchain.toml 要在 require-cargo 手里读得出来：写法一变（引号、等号两边的空格……），
    # 这条先红，而不是等到某台机器上 require-cargo 说「取不到 channel」。
    found = re.search(r'^channel\s*=\s*"([^"]+)"', _read("rust-toolchain.toml"), re.MULTILINE)
    assert found, 'rust-toolchain.toml 里没有 channel = "…" 这一行'
    # require-cargo 只认确切版本：把 channel 与 cargo --version 说的版本号逐字比。写成 stable、beta 或
    # 只写两段，真有 rustup 的机器上也一律过不了；假 cargo 自报同一个 channel，下面的 make 照样放行，
    # 所以单独钉。
    assert re.fullmatch(r"\d+\.\d+\.\d+", found[1]), (
        f"channel 写成 {found[1]}：要是 1.99.1 这样 x.y.z 形式的确切版本号，require-cargo 只认确切版本"
    )
    root = _repo_mirror(tmp_path)
    shutil.copy(ROOT / "rust-toolchain.toml", root / "rust-toolchain.toml")
    path, _ = _recording_cargo(tmp_path, version=found[1])
    result = _make(root, "require-cargo", path=path, home=_empty_home(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "reported",
    [
        "1.88.0",
        "1.99.1",  # 仓里真钉的那一版，对着小仓钉的 FAKE_TOOLCHAIN 也是不对的
        "1.77.70",  # 以钉的那串开头
        "11.77.7",  # 以钉的那串结尾
        "1.77.7-beta.1",  # 带后缀
        "1.77",  # 钉的那串的前缀
    ],
)
def test_require_cargo_stops_when_cargo_is_not_the_pinned_version(tmp_path, reported):
    # 后四个是按子串、前缀、后缀比的实现会放过去的版本号。
    root = _repo_mirror(tmp_path)
    path, calls = _recording_cargo(tmp_path, version=reported)
    result = _make(root, "require-cargo", path=path, home=_empty_home(tmp_path))
    assert result.returncode != 0, f"cargo {reported} 不是钉的 {FAKE_TOOLCHAIN}，却放行了"
    assert _cargo_calls(calls) == ["--version"], "版本不对，别的 cargo 命令一个都不该跑"
    for needle in (
        reported,
        FAKE_TOOLCHAIN,
        "版本与仓里钉的不一致",  # 说得出版本号、只是不对：标题是这一句，不是「没说出版本号」
        "rust-toolchain.toml",
        "~/.cargo/bin",
        "rustup toolchain install",
    ):
        assert needle in result.stderr, (needle, result.stderr)
    assert "没说出版本号" not in result.stderr


@pytest.mark.parametrize("channel", ["stable", "beta", "nightly-2026-01-01", "1.99"])
def test_require_cargo_says_the_check_only_takes_an_exact_version_when_the_pin_is_not_one(tmp_path, channel):
    # 钉的不是 x.y.z 的确切版本号：cargo --version 报的是确切版本号，永远比不出相等，
    # 真有 rustup 的机器上也一律过不了。那就直说「这个核对只认确切版本」；
    # 不能说成「别处装的 cargo 不读钉的版本」——rustup 读了，是这个核对不认这种写法。
    root = _repo_mirror(tmp_path)
    _pin_mirror(root, channel)
    path, calls = _recording_cargo(tmp_path, version="1.99.1")  # rustup 的 cargo 报的就是这样的确切版本
    result = _make(root, "require-cargo", path=path, home=_empty_home(tmp_path))
    assert result.returncode != 0, f"钉的是 {channel}，cargo 报的是确切版本号，不可能相等，却放行了"
    assert _cargo_calls(calls) == ["--version"], "版本不对，别的 cargo 命令一个都不该跑"
    for needle in (channel, "只认确切版本", "x.y.z", "cargo 1.99.1"):
        assert needle in result.stderr, (needle, result.stderr)
    assert "别处装的 cargo" not in result.stderr, "把原因说成了「别处装的 cargo 不读」，与事实相反"


def test_require_cargo_stops_when_cargo_cannot_say_its_version(tmp_path):
    # rustup 的代理在没装钉住的工具链时，`cargo --version` 本身就报错、没有版本号：停下，并把它的原话给人看。
    # 标题要对症：说「没说出版本号」，不能说成「版本与仓里钉的不一致」（根本没有版本号可比）。
    root = _repo_mirror(tmp_path)
    path, calls = _recording_cargo(tmp_path, version=None)
    result = _make(root, "require-cargo", path=path, home=_empty_home(tmp_path))
    assert result.returncode != 0
    assert _cargo_calls(calls) == ["--version"]
    for needle in ("is not installed", FAKE_TOOLCHAIN, "rust-toolchain.toml", "rustup toolchain install"):
        assert needle in result.stderr, (needle, result.stderr)
    assert "没说出版本号" in result.stderr, result.stderr
    assert "版本与仓里钉的不一致" not in result.stderr, "cargo 没有版本号可比，不能说成「版本不一致」"


@pytest.mark.parametrize(
    "content",
    [
        '[toolchain]\ncomponents = ["clippy"]\n',
        "[toolchain]\nchannel = '1.99.1'\n",  # 单引号：读不出来；提示要说清写法，不能说没有这一行
        "[toolchain]\nchannel = 1.99.1\n",  # 没加引号
        None,
    ],
)
def test_require_cargo_says_so_when_the_toolchain_file_names_no_channel(tmp_path, content):
    # 读不到钉的版本（没有 channel 一行、写法不是双引号括起来的版本号，或整个文件不在）：停下并这么说，
    # 点明该写成什么样，不拿空串去比、再说成「版本不一致」。
    root = _repo_mirror(tmp_path)
    if content is None:
        (root / "rust-toolchain.toml").unlink()
    else:
        (root / "rust-toolchain.toml").write_text(content, encoding="utf-8")
    path, _ = _recording_cargo(tmp_path, version=None)  # cargo 也说不出版本：两边都是空，空串比空串会相等
    result = _make(root, "require-cargo", path=path, home=_empty_home(tmp_path))
    assert result.returncode != 0, "读不到钉的版本，却放行了"
    assert "取不到钉的工具链版本" in result.stderr, result.stderr
    assert "双引号" in result.stderr and "确切版本号" in result.stderr, f"提示里要点明写法：{result.stderr}"
    assert "没有 channel 那一行" not in result.stderr, "单引号、没加引号的写法下 channel 那一行是有的"


@pytest.mark.parametrize("target", ["venv", "ext", "fmt", "rust-test", "rust-lint", "require-rust-deps"])
def test_every_target_that_needs_cargo_stops_at_the_version_check(tmp_path, target):
    root = _repo_mirror(tmp_path, extension="missing")
    maturin_ran = tmp_path / "maturin-ran.txt"
    _fake_maturin(root, f"open({str(maturin_ran)!r}, 'a').close()")
    path, calls = _recording_cargo(tmp_path, version="1.88.0")
    result = _make(root, target, path=path, home=_empty_home(tmp_path))
    assert result.returncode != 0, f"make {target}：cargo 版本不对，却成功了"
    assert _cargo_calls(calls) == ["--version"], f"make {target}：版本不对，之后一个 cargo 命令都不该跑"
    assert "rust-toolchain.toml" in result.stderr, result.stderr
    assert not maturin_ran.exists(), "版本不对，maturin 不该跑"
    assert not (root / ".venv" / "pyvenv.cfg").exists(), "版本不对，不该已经建了 venv"


@pytest.mark.parametrize(("version", "passes"), [(FAKE_TOOLCHAIN, True), ("1.88.0", False)])
def test_the_cargo_in_cargo_home_is_version_checked_too(tmp_path, version, passes):
    # PATH 里没有 cargo、退到 ~/.cargo/bin/cargo（推送钩子的环境）：它也要过版本核对，对的放行、错的停下。
    root = _repo_mirror(tmp_path)
    home = _empty_home(tmp_path)
    (home / ".cargo" / "bin").mkdir(parents=True)
    _write_fake_cargo(home / ".cargo" / "bin" / "cargo", version=version)
    result = _make(root, "require-cargo", path=_bin_without_cargo(tmp_path), home=home)
    assert (result.returncode == 0) is passes, result.stdout + result.stderr
    if not passes:
        assert version in result.stderr and FAKE_TOOLCHAIN in result.stderr, result.stderr


def test_a_cargo_on_path_that_is_not_the_pinned_version_is_not_rescued_by_one_in_cargo_home(tmp_path):
    # PATH 里的 cargo 排在 ~/.cargo/bin 前面（Makefile 一直是这个次序）：PATH 里是 Homebrew 的旧版、
    # ~/.cargo/bin 里的 rustup 是对的，也停下——悄悄换一个去用，人就不知道 PATH 里摆着个错的；提示里说怎么摆。
    root = _repo_mirror(tmp_path)
    home = _empty_home(tmp_path)
    (home / ".cargo" / "bin").mkdir(parents=True)
    _write_fake_cargo(home / ".cargo" / "bin" / "cargo")
    bin_dir = pathlib.Path(_bin_without_cargo(tmp_path))
    _write_fake_cargo(bin_dir / "cargo", version="1.88.0")
    result = _make(root, "require-cargo", path=str(bin_dir), home=home)
    assert result.returncode != 0
    assert "1.88.0" in result.stderr and "~/.cargo/bin" in result.stderr, result.stderr


# ───────────────────── 说到取 dort 源码的地方，口径与 CONTRIBUTING 的「开发环境」一致 ─────────────────────
# dort 现在钉在本机的一个克隆上（`Cargo.toml` 里是 `file://` 路径加提交号）：这是上游合入我方补丁之前的过渡
# 来源，别的机器解析不了、不能推送，推送前由 `make push-ready` 查（它不在 make check 里，见
# tests/test_push_ready.py）。说到取 dort 源码的地方要如实写这件事：点明是过渡来源、点明推送前的那道检查，
# 取法与换回上游地址的做法指到 CONTRIBUTING（只在「开发环境」一节写一份，这些地方不重复）；并且不再有旧说法
# ——「内网公开、取源码不要令牌」，与旧站上我方副本的取法「私有仓、要 SSH 钥匙」（现在的来源不是它，照着做的
# 人会卡在一个已经不用的地址上）。
# 预检失败的提示由上面的用例管；下面管入库的文字。

DORT_SOURCE_DESCRIBED_IN = ["Cargo.toml", "crates/backend-dort/src/lib.rs"]


@pytest.mark.parametrize("relative", DORT_SOURCE_DESCRIBED_IN)
def test_the_dort_source_is_described_as_transitional_and_how_to_get_it_is_left_to_contributing(relative):
    text = _read(relative)
    for stale in ("内网公开", "不要令牌", "私有仓", "SSH 钥匙", "highlevel/dort"):
        assert stale not in text, f"{relative}：旧说法「{stale}」不能再有（dort 现在是本机克隆上的过渡来源）"
    for needle in ("过渡", "push-ready", "CONTRIBUTING"):
        assert needle in text, f"{relative}：说到取 dort 源码，要写明「{needle}」"


# ───────────────── 核心钉的 dort：钉全长提交号；换钉只动锁里 dort 的来源行；设备壳只开 jit ─────────────────
# 核心经根 Cargo.toml 里的一行 git 依赖取 dort（上游最新加我方本地补丁），钉到提交号；backend-dort 对它开
# `jit` 特性（设备壳要的只读访问器在 `dort::jit` 里）。下面三件事「改了就会悄悄变味」，各有一条守护：
#   - 钉的是 40 位小写十六进制的全长提交号（不是分支、标签或短号），锁文件里 dort 那一项的来源与清单逐字对应；
#   - 换钉那一步，锁文件里只有 dort 的来源行变。来源行指 dort 仓里出的包（dort 自己，与同仓的
#     dort-batch-plan）的 `source`：它们一起从一个（地址，提交）换成另一个；地址不变，或在两种已知的
#     来源之间换——本机克隆（`file://…/dort`，上游合入前的过渡）与上游地址（换回去那一步）。别的行跟着动，
#     多半是随手跑了会升级别的包的 cargo 命令，或新提交里 dort 的依赖变了，两样都得停下来看清楚、问过再收。
#     **唯一的例外**是明文记下的一次性过渡（`ONE_TIME_TRANSITIONS`）：dort 的依赖闭包整个换了的那几步
#     （从旧站我方副本换到上游最新加本地补丁、退役 libdope、换到 docc-kabi 与地址表），新进锁的包、拿掉的包、
#     换来源的包逐项写在表里，多一项少一项都红；每一条只对写明的那一对（旧提交，新提交）生效，之后每次换钉
#     仍是上面那条；
#   - backend-dort 对 dort 只开 `jit` 这一个特性；根上的 `dort` 不带 features（带了，用到它的 crate 都开）。
# 第二条要比换钉前后的锁，所以读 git 历史：换钉还没提交时比 HEAD 与工作区，已提交时比换钉那个提交的父与
# 它自己；取不到历史就 skip 并写明原因（skip 不是绿）。每条判断都是对文本的纯函数，另有用例拿各种违规的
# 写法喂它；读历史的那一小段另用一个临时的小仓库验（已提交、没提交、没有历史三种）。
# 读 dort 声明与读锁里 dort 来源的两个函数在 tools/push_ready.py（推送前检查也用，只写一份），文件开头取来用。

FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
# 锁里 dort 仓出的包的来源：`git+地址?rev=提交#全长提交`；地址只认以 dort 或 dort.git 收尾的（不写死主机）。
DORT_SOURCE = re.compile(r"git\+(?P<url>[^?#]*/dort(?:\.git)?)\?rev=(?P<rev>[0-9a-f]+)#(?P<full>[0-9a-f]+)")


def dort_address_kind(url: str) -> str | None:
    """dort 来源地址属于哪一种已知的：`upstream`（上游地址）、`local`（本机克隆，`file://`）；别的是 None。"""
    if url == UPSTREAM_DORT:
        return "upstream"
    return "local" if url.startswith("file://") else None


def lock_dort_rev(lock: str) -> str | None:
    """锁里 dort 那一项的提交（全长）；没有这一项、或来源不是 dort 仓的 git 来源时是 None。"""
    source = dort_lock_source(lock)
    found = DORT_SOURCE.fullmatch(source) if source else None
    return found["full"] if found else None


def dort_pin_problems(manifest: str, lock: str) -> list[str]:
    """dort 的钉哪里不合规矩，一条一句人话；空表示合规。"""
    declared = dort_declaration(manifest)
    if "git" not in declared:
        return ["根 Cargo.toml 里没读到 `dort = { git = …, rev = … }`：dort 要按提交号钉我方副本"]
    problems = [
        f"dort 写了 {key}：钉只用 rev，分支与标签会自己往前走" for key in ("branch", "tag") if key in declared
    ]
    rev = declared.get("rev", "")
    if not FULL_COMMIT.fullmatch(rev):
        problems.append(
            f"dort 的 rev 要是 40 位小写十六进制的全长提交号，写的是 {rev!r}"
            "（短号 cargo 也认，但锁里记的与清单就对不上）"
        )
    want = f"git+{declared['git']}?rev={rev}#{rev}"
    if (got := dort_lock_source(lock)) != want:
        problems.append(f"Cargo.lock 里 dort 的来源是 {got!r}，按清单应是 {want!r}：锁没跟着清单走")
    return problems


def test_the_dort_pin_is_a_full_length_commit_and_the_lockfile_records_the_same_one():
    problems = dort_pin_problems(_read("Cargo.toml"), _read("Cargo.lock"))
    assert not problems, "\n".join(problems)


def test_the_dort_pin_check_catches_every_way_of_pinning_loosely_or_letting_the_lock_drift():
    git = "http://git.example.invalid/x/dort.git"
    a, b = "a" * 40, "b" * 40

    def manifest(**keys: str) -> str:
        body = ", ".join(f'{key} = "{value}"' for key, value in keys.items())
        return f"[workspace.dependencies]\ndort = {{ {body} }}\n"

    def lock(rev: str, full: str | None = None, extra: str = "") -> str:
        source = f'source = "git+{git}?rev={rev}#{full or rev}"\n'
        return f'[[package]]\nname = "dort"\nversion = "0.2.5"\n{source}{extra}'

    assert dort_pin_problems(manifest(git=git, rev=a), lock(a)) == []
    # 注释里写的 dort 不算数，真的那一行才算。
    assert dort_pin_problems('# dort = { git = "x", rev = "y" }\n' + manifest(git=git, rev=a), lock(a)) == []
    cases = {
        "短号（锁里记着全长，与清单对不上）": (manifest(git=git, rev=a[:7]), lock(a[:7], full=a)),
        "大写的十六进制": (manifest(git=git, rev=a.upper()), lock(a.upper())),
        "没写 rev": (manifest(git=git), lock(a)),
        "写了分支": (manifest(git=git, rev=a, branch="main"), lock(a)),
        "锁落在清单后面": (manifest(git=git, rev=b), lock(a)),
        "锁里没有 dort": (manifest(git=git, rev=a), '[[package]]\nname = "libdope"\nversion = "0.3.5"\n'),
        "锁里有两个 dort": (manifest(git=git, rev=a), lock(a) + "\n" + lock(a)),
        "锁里的 dort 没有来源": (manifest(git=git, rev=a), '[[package]]\nname = "dort"\nversion = "0.2.5"\n'),
        "清单里没有 dort 这一行": ('[workspace.dependencies]\nthiserror = "=2.0.21"\n', lock(a)),
        "dort 改成了注册表依赖": (manifest(version="=0.2.5", registry="gitea"), lock(a)),
    }
    for what, (manifest_text, lock_text) in cases.items():
        assert dort_pin_problems(manifest_text, lock_text), f"没抓住：{what}"


@dataclasses.dataclass(frozen=True)
class LockPackage:
    """锁文件里的一个 `[[package]]` 块。"""

    name: str
    version: str
    source: str | None
    dependencies: tuple[str, ...]
    text: str  # 块的原文（到下一个块之前，含末尾的空行）

    @property
    def key(self) -> tuple[str, str]:
        return (self.name, self.version)


def _lock_field(block: str, key: str) -> str | None:
    found = re.search(rf'^{key} = "([^"]*)"$', block, re.MULTILINE)
    return found[1] if found else None


_DEPENDENCY_LIST = re.compile(r'^dependencies = \[\n(?P<body>(?: "[^"]*",\n)*)\]\n', re.MULTILINE)


def parse_lock(lock: str) -> tuple[str, list[LockPackage]]:
    """锁文件 → （头，各包按出现次序）。头是第一个 `[[package]]` 之前的全部（注释与格式版本）。"""
    head, *blocks = re.split(r"^\[\[package\]\]\n", lock, flags=re.MULTILINE)
    packages = []
    for block in blocks:
        listed = _DEPENDENCY_LIST.search(block)
        packages.append(
            LockPackage(
                name=_lock_field(block, "name") or "",
                version=_lock_field(block, "version") or "",
                source=_lock_field(block, "source"),
                dependencies=tuple(re.findall(r' "([^"]*)",', listed["body"])) if listed else (),
                text=block,
            )
        )
    return head, packages


def lock_closure(packages: list[LockPackage], root: str) -> set[tuple[str, str]]:
    """从名叫 `root` 的包出发、沿依赖能走到的包（含它自己），按（名字，版本）。

    锁里的依赖写成 `名字`、`名字 版本` 或 `名字 版本 (来源)`：有版本的按版本认，没有的按名字认。
    """
    by_name: dict[str, list[LockPackage]] = {}
    for package in packages:
        by_name.setdefault(package.name, []).append(package)
    seen: set[tuple[str, str]] = set()
    todo = list(by_name.get(root, []))
    while todo:
        package = todo.pop()
        if package.key in seen:
            continue
        seen.add(package.key)
        for dependency in package.dependencies:
            name, _, rest = dependency.partition(" ")
            version = rest.split(" ")[0] if rest else None
            todo += [other for other in by_name.get(name, []) if version in (None, other.version)]
    return seen


CALCULET_INDEX = "sparse+http://gitea.dopamine/api/packages/calculet/cargo/"
OLD_SITE_INDEX = "sparse+http://gitea/api/packages/dopamine/cargo/"
CRATES_IO_INDEX = "registry+https://github.com/rust-lang/crates.io-index"


def source_label(source: str | None) -> str:
    """包的来源归成一个标签（一次性例外的表里用）：dort 仓、crates.io、calculet 注册表、旧站注册表、路径依赖。

    别的来源原样返回。
    """
    if source is None:
        return "路径依赖"
    if DORT_SOURCE.fullmatch(source):
        return "dort 仓"
    return {CRATES_IO_INDEX: "crates.io", CALCULET_INDEX: "calculet", OLD_SITE_INDEX: "旧站注册表"}.get(
        source, source
    )


@dataclasses.dataclass(frozen=True)
class Transition:
    """一次性的过渡例外：dort 的钉从 `old_rev` 换到 `new_rev` 这一步，锁里除 dort 来源行之外允许的改动。

    逐项写明，多一项少一项都红。它只对写明的这一对提交生效（见 `ONE_TIME_TRANSITIONS`）；
    之后每次换钉仍只许动 dort 的来源行。
    """

    old_rev: str
    new_rev: str
    # 从锁里拿掉的包：（名字，版本）。
    removed: frozenset[tuple[str, str]] = frozenset()
    # 新进锁的包：（名字，版本，来源标签）。新进锁的包还得在新锁里 dort 的依赖闭包里：
    # 是新 dort 带来的，不是别的命令顺手加的。
    added: frozenset[tuple[str, str, str]] = frozenset()
    # 版本不变、只换来源串的包：（名字，版本）→（旧来源，新来源）；块里别处一字不许动。
    resourced: dict[tuple[str, str], tuple[str, str]] = dataclasses.field(default_factory=dict)
    # 工作区成员多出的依赖：成员名 → 多出的依赖名；块里别处一字不许动。
    member_gains: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    # 工作区成员少掉的依赖：成员名 → 少掉的依赖名（dort 退役一个依赖、我方也跟着去掉时）；块里别处一字不许动。
    member_loses: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    # dort 自己的块在换来源行的同时多出的依赖（新 dort 拆出同仓的新包时）；块里别处一字不许动。
    dort_gains: frozenset[str] = frozenset()
    # dort 自己的块在换来源行的同时少掉的依赖（新 dort 退役一个依赖时）；块里别处一字不许动。
    dort_loses: frozenset[str] = frozenset()


def _without_source_line(text: str) -> str:
    return re.sub(r'^source = "[^"]*"\n', "", text, flags=re.MULTILINE)


def _without_dependency_list(text: str) -> str:
    return _DEPENDENCY_LIST.sub("", text)


def _changed_lines(before: str, after: str) -> str:
    """两个块之间变了的行（最多列几行），给失败信息用。"""
    changed = [
        line
        for line in difflib.unified_diff(before.splitlines(), after.splitlines(), n=0, lineterm="")
        if line[:1] in ("+", "-") and not line.startswith(("+++", "---"))
    ]
    return "；".join(changed[:6]) + ("……" if len(changed) > 6 else "")


def lock_changes_beyond_the_dort_source(
    before: str, after: str, transition: Transition | None = None
) -> list[str]:
    """两份 Cargo.lock 之间，dort 来源行（dort 仓出的包的 `source`）之外变了什么，一条一句；空表示再没有别的。

    比的是包，不是行：每个包按（名字，版本）对上，块的原文逐字相同才算没变。允许的只有一样：dort 仓出的几个包
    （dort 自己、同仓的 dort-batch-plan）的 `source` 一起从一个（地址，提交）换成另一个，地址不变或在两种
    已知的来源之间换。`transition` 给了，再放行它逐项写明的那一次性过渡，多一项少一项都算问题。别的包升了
    版本或校验和、包被加上或拿掉、`source` 换成别的来源、包的次序、锁的头（格式版本），都在这里现形。
    """
    spec = transition or Transition("", "")
    problems: list[str] = []
    head_before, old = parse_lock(before)
    head_after, new = parse_lock(after)
    if head_before != head_after:
        problems.append("锁的头（说明与格式版本）变了")
    olds, news = {p.key: p for p in old}, {p.key: p for p in new}
    if len(olds) != len(old) or len(news) != len(new):
        return [*problems, "锁里有同名同版本的两个包：守护只认每个（名字，版本）一项，这种锁要先扩守护"]

    def named(key: tuple[str, ...]) -> str:
        return " ".join(key[:2])

    removed, added = set(olds) - set(news), set(news) - set(olds)
    problems += [f"拿掉了 {named(key)}" for key in sorted(removed - spec.removed)]
    problems += [f"例外表写着要拿掉 {named(key)}，锁里没拿" for key in sorted(spec.removed - removed)]
    wanted = {(name, version): label for name, version, label in spec.added}
    problems += [f"多了 {named(key)}" for key in sorted(added - wanted.keys())]
    problems += [f"例外表写着要多出 {named(key)}，锁里没有" for key in sorted(wanted.keys() - added)]
    closure = lock_closure(new, "dort")
    for key in sorted(added & wanted.keys()):
        package = news[key]
        if (label := source_label(package.source)) != wanted[key]:
            problems.append(f"{named(key)} 的来源是 {label}，例外表写的是 {wanted[key]}")
        if key not in closure:
            problems.append(
                f"{named(key)} 是新进锁的，却不在新锁里 dort 的依赖闭包里："
                "不是新 dort 带来的，像是别的命令顺手加的"
            )
        if label == "dort 仓":
            found = DORT_SOURCE.fullmatch(package.source or "")
            if found and found["full"] != spec.new_rev:
                problems.append(f"{named(key)} 的提交是 {found['full']}，例外表写的新钉是 {spec.new_rev}")
            if found and dort_address_kind(found["url"]) is None:
                problems.append(
                    f"{named(key)} 的地址 {found['url']} 不是已知的两种来源（本机克隆、上游地址）"
                )

    if [p.key for p in old if p.key in news] != [p.key for p in new if p.key in olds]:
        problems.append("包的次序变了（cargo 总是按名字排好；手改过，或换了工具）")
    moved: list[tuple[str, str, str, str]] = []  # dort 仓出的包：换前与换后的来源，及各自的地址
    resourced: set[tuple[str, str]] = set()
    gained: set[str] = set()
    lost: set[str] = set()
    dort_gained = False
    for key in (p.key for p in old if p.key in news):
        a, b = olds[key], news[key]
        if a.text == b.text:
            continue
        only_source = _without_source_line(a.text) == _without_source_line(b.text)
        old_match, new_match = DORT_SOURCE.fullmatch(a.source or ""), DORT_SOURCE.fullmatch(b.source or "")
        if only_source and old_match and new_match:
            moved.append((old_match[0], new_match[0], old_match["url"], new_match["url"]))
        elif (
            a.name == "dort"
            and (spec.dort_gains or spec.dort_loses)
            and old_match
            and new_match
            and set(b.dependencies) == (set(a.dependencies) - spec.dort_loses) | spec.dort_gains
            and not set(a.dependencies) & spec.dort_gains
            and spec.dort_loses <= set(a.dependencies)
            and _without_dependency_list(_without_source_line(a.text))
            == _without_dependency_list(_without_source_line(b.text))
        ):
            moved.append((old_match[0], new_match[0], old_match["url"], new_match["url"]))
            dort_gained = True
        elif only_source and spec.resourced.get(key) == (a.source, b.source):
            resourced.add(key)
        elif (
            (extra := spec.member_gains.get(a.name)) is not None
            and set(b.dependencies) == set(a.dependencies) | extra
            and not set(a.dependencies) & extra
            and _without_dependency_list(a.text) == _without_dependency_list(b.text)
        ):
            gained.add(a.name)
        elif (
            (extra := spec.member_loses.get(a.name)) is not None
            and set(a.dependencies) == set(b.dependencies) | extra
            and not set(b.dependencies) & extra
            and _without_dependency_list(a.text) == _without_dependency_list(b.text)
        ):
            lost.add(a.name)
        else:
            problems.append(f"{named(key)} 的块变了，不只是 dort 的来源行：{_changed_lines(a.text, b.text)}")
    problems += [
        f"例外表写着 {named(key)} 要换来源，锁里没换" for key in sorted(spec.resourced.keys() - resourced)
    ]
    problems += [
        f"例外表写着成员 {name} 要多出依赖，锁里没有" for name in sorted(spec.member_gains.keys() - gained)
    ]
    problems += [
        f"例外表写着成员 {name} 要少依赖，锁里没少" for name in sorted(spec.member_loses.keys() - lost)
    ]
    if (spec.dort_gains or spec.dort_loses) and not dort_gained:
        problems.append(
            f"例外表写着 dort 要多出依赖 {sorted(spec.dort_gains)}、少掉依赖 {sorted(spec.dort_loses)}，"
            "锁里没有对应的变化（或块里别处也变了）"
        )

    if (
        len({before_source for before_source, *_ in moved}) > 1
        or len({after_source for _, after_source, *_ in moved}) > 1
    ):
        problems.append("dort 仓出的包没有一起换：换前或换后的来源不止一个")
    dort_sources = {p.source for p in new if p.source and DORT_SOURCE.fullmatch(p.source)}
    if len(dort_sources) > 1:
        problems.append(
            f"换钉之后 dort 仓出的包来源不一致：{sorted(dort_sources)}（与同仓的 dort-batch-plan 一起换）"
        )
    for *_, old_url, new_url in sorted(set(moved)):
        if old_url != new_url and not (dort_address_kind(old_url) and dort_address_kind(new_url)):
            problems.append(
                f"dort 的地址变了：{old_url} → {new_url}；地址只许不变，或在本机克隆与上游地址之间换"
            )
    return problems


# 一次性过渡：dort 从旧站我方副本（0.2.5，`6e6872e`）换到上游最新（`d2bf7c0`，已含 kabi 运行一半）加我方
# 本地补丁（0.2.6，`916390f`）。新 dort 带来 `calbin`、`dort-kabi` 与一串解析 yaml 的包，`docl`、
# `dopamine-pcie-proto` 升了版，注册表从旧站 `gitea` 换成 `calculet`（`libdope`、`libdope-macros` 版本与校验和
# 不变，只换来源串）；壳直接依赖 `calbin`。其余一个包没动。这是逐项写明的，多一项少一项都红；上游合入我方
# 补丁、dort 换回上游地址之后这张表留作历史，可以删。
OLD_PIN = "6e6872ec5a677c5e2b11ba9270b5379019c36aec"
NEW_PIN = "916390fb60acceea075822aacc8b45bd7ab4b0e8"
V2_OLD_PIN = "6e332186074558d8a299e59138a3dc504b958134"
V2_NEW_PIN = "b9ccd84cd261932f73cab2bc3270c40b7003b903"
BATCH_PIN = "bd032ea608d3ee04099c21bc0645982e318bde71"
# 上游合入我方补丁、换回上游地址之后，又走了几次「只换 dort 来源行」的普通换钉，到了这一版
# （批量提交收取故障分级）；再往后这一版是上游加开设备线协议闸的那次，带着 libdope 退役与
# 几个 calculet 包的版本升级。
LINE_PROTOCOL_OLD_PIN = "0fba5fb5fd89736e1fbc7a859704a9775ec8df9e"
LINE_PROTOCOL_NEW_PIN = "1d7e80c7cdc3f6976f71a2ced0458551ef877987"
# 又走了几次「只换 dort 来源行」的普通换钉（按芯粒分配与发射、chip k 的批量提交、锁槽），到了 dort 0.2.8 的
# 最后一版；再往后是 dort 0.3.0：KABI 改用 docc-kabi、地址表改取 pcie-proto 的 `map`，依赖闭包又变了一次。
KABI_OLD_PIN = "63b9cc4b697f31f2c7f40ff01e37a74c8d560006"
KABI_NEW_PIN = "dfe80eb9d77c161aeeef636f11d44b6409d70c9c"
# 再往后是 dort 0.4.0：钉 dopamine-pcie-proto 0.6.0（线协议第 2 版：rev 2 的主机照收 rev 1 的板子，
# 代推扩到 chip 15），calbin、docl 跟着升次版本；dort 自己也升了版本号。
WIRE_R2_OLD_PIN = KABI_NEW_PIN
WIRE_R2_NEW_PIN = "fdf1cc7de9225860eb26361a27d286dd82161746"
# 再往后是上游 main 91c346a：dort 0.4.1（主机写闸缺省拒写时钟与 PLL 寄存器：dopamine-pcie-proto
# 0.6.1、docl 0.4.2、calbin 0.8.1，moremath 改取 crates.io 的 0.2.1）之后合入的成对写（两核都写的
# CSR 相邻两条并成一条命令 21，上游 PR #17）。
CSR_PAIR_OLD_PIN = WIRE_R2_NEW_PIN
CSR_PAIR_NEW_PIN = "91c346a287cfe4d4bec3d631e5d3674fdae294c8"
ONE_TIME_TRANSITIONS = {
    (OLD_PIN, NEW_PIN): Transition(
        old_rev=OLD_PIN,
        new_rev=NEW_PIN,
        removed=frozenset(
            {("dort", "0.2.5"), ("docl", "0.1.7"), ("dopamine-pcie-proto", "0.1.0")},
        ),
        added=frozenset(
            {
                ("dort", "0.2.6", "dort 仓"),
                ("dort-kabi", "0.1.0", "dort 仓"),
                ("docl", "0.1.10", "calculet"),
                ("dopamine-pcie-proto", "0.3.6", "calculet"),
                ("dopamine-pcie-proto-macros", "0.3.6", "calculet"),
                ("calbin", "0.3.1", "calculet"),
                ("riscvc", "0.2.5", "crates.io"),
                ("yaml-rust2", "0.13.0", "crates.io"),
                ("hashlink", "0.12.2", "crates.io"),
                ("hashbrown", "0.17.1", "crates.io"),
                ("foldhash", "0.2.0", "crates.io"),
                ("encoding_rs", "0.8.35", "crates.io"),
                ("arraydeque", "0.5.1", "crates.io"),
            }
        ),
        resourced={
            ("libdope", "0.3.5"): (OLD_SITE_INDEX, CALCULET_INDEX),
            ("libdope-macros", "0.3.5"): (OLD_SITE_INDEX, CALCULET_INDEX),
        },
        member_gains={"dopeadapter-backend-dort": frozenset({"calbin"})},
    ),
    # 换到 dort 迁到 CalVX 1.0 的那一版（读 kabi note 版本 2）：dort 自己把 calbin 的要求升到 0.4.0，
    # docl、pcie-proto、riscvc 跟着它钉的版本走；dort-kabi 版本没变，只换来源行。
    (V2_OLD_PIN, V2_NEW_PIN): Transition(
        old_rev=V2_OLD_PIN,
        new_rev=V2_NEW_PIN,
        removed=frozenset(
            {
                ("dort", "0.2.6"),
                ("calbin", "0.3.1"),
                ("docl", "0.1.10"),
                ("dopamine-pcie-proto", "0.3.6"),
                ("dopamine-pcie-proto-macros", "0.3.6"),
                ("riscvc", "0.2.5"),
            }
        ),
        added=frozenset(
            {
                ("dort", "0.2.8", "dort 仓"),
                ("calbin", "0.4.0", "calculet"),
                ("docl", "0.1.11", "calculet"),
                ("dopamine-pcie-proto", "0.3.9", "calculet"),
                ("dopamine-pcie-proto-macros", "0.3.9", "calculet"),
                ("riscvc", "0.2.9", "crates.io"),
            }
        ),
    ),
    # 换到带 kabi 批量提交的那一版：dort 把批量计划拆成同仓的新包 dort-batch-plan，dort 的块多这一个依赖；
    # 别的包一个没动。
    (V2_NEW_PIN, BATCH_PIN): Transition(
        old_rev=V2_NEW_PIN,
        new_rev=BATCH_PIN,
        added=frozenset({("dort-batch-plan", "0.1.0", "dort 仓")}),
        dort_gains=frozenset({"dort-batch-plan"}),
    ),
    # 换到开设备线协议闸的那一版：dort 自己退役 libdope（`pick!` / `pack!` / `bf16` / `declare_error!`
    # 改经 moremath），我方的 backend-dort 跟着把 libdope 从依赖图里去掉；calbin、docl、
    # dopamine-pcie-proto(-macros) 跟着 dort 钉的版本升级；thiserror(-impl) 退到 calbin 新版精确钉的
    # 2.0.20（与我方自己的工作区精确钉撞车，退一个补丁版对齐）。
    (LINE_PROTOCOL_OLD_PIN, LINE_PROTOCOL_NEW_PIN): Transition(
        old_rev=LINE_PROTOCOL_OLD_PIN,
        new_rev=LINE_PROTOCOL_NEW_PIN,
        removed=frozenset(
            {
                ("calbin", "0.4.0"),
                ("docl", "0.1.11"),
                ("dopamine-pcie-proto", "0.3.9"),
                ("dopamine-pcie-proto-macros", "0.3.9"),
                ("libdope", "0.3.5"),
                ("libdope-macros", "0.3.5"),
                ("riscvc", "0.2.9"),
                ("thiserror", "2.0.21"),
                ("thiserror-impl", "2.0.21"),
            }
        ),
        added=frozenset(
            {
                ("calbin", "0.6.0", "calculet"),
                ("docl", "0.2.0", "calculet"),
                ("dopamine-pcie-proto", "0.4.0", "calculet"),
                ("dopamine-pcie-proto-macros", "0.4.0", "calculet"),
                ("moremath", "0.2.0", "calculet"),
                ("moremath-macros", "0.2.0", "crates.io"),
                ("riscvc", "0.2.10", "crates.io"),
                ("thiserror", "2.0.20", "crates.io"),
                ("thiserror-impl", "2.0.20", "crates.io"),
            }
        ),
        member_loses={"dopeadapter-backend-dort": frozenset({"libdope"})},
        dort_gains=frozenset({"moremath"}),
        dort_loses=frozenset({"libdope"}),
    ),
    # 换到 dort 0.3.0 的那一版：kernel 参数 ABI 改用 docc 发的 docc-kabi（dort 不再自带 dort-kabi，
    # 锁里那一项消失；它经 registry 要的 docc-kabi 由根清单的 `[patch.calculet]` 落到仓内副本，副本那一项
    # 不变，只是进了 dort 的依赖），板子的地址表改取 dopamine-pcie-proto 的 `map`；dort 自己升了版本号，
    # calbin、docl、dopamine-pcie-proto 跟着它钉的版本升级（macros 仍是 0.4.0，docl 0.3.0 多依赖 moremath）；
    # 我方的 backend-dort 多一个只给 Linux 测试用的开发依赖 dopamine-pcie-proto（壳里抄的地址逐项对账、
    # 假设备按 dort 读写的寄存器地址应答）。dort 自己换了版本号，所以它是拿掉一项、新进一项，
    # 不走「只换来源行」那一支。
    (KABI_OLD_PIN, KABI_NEW_PIN): Transition(
        old_rev=KABI_OLD_PIN,
        new_rev=KABI_NEW_PIN,
        removed=frozenset(
            {
                ("dort", "0.2.8"),
                ("dort-kabi", "0.1.0"),
                ("calbin", "0.6.0"),
                ("docl", "0.2.0"),
                ("dopamine-pcie-proto", "0.4.0"),
            }
        ),
        added=frozenset(
            {
                ("dort", "0.3.0", "dort 仓"),
                ("calbin", "0.7.0", "calculet"),
                ("docl", "0.3.0", "calculet"),
                ("dopamine-pcie-proto", "0.5.0", "calculet"),
            }
        ),
        member_gains={"dopeadapter-backend-dort": frozenset({"dopamine-pcie-proto"})},
    ),
    # 换到 dort 0.4.0 的那一版：线协议第 2 版（dopamine-pcie-proto 0.6.0）；dort 换了版本号
    # （拿掉一项、新进一项），calbin、docl、dopamine-pcie-proto 跟着它钉的版本升级（macros 仍是 0.4.0）；
    # 壳不用代推的判断，别的包一个没动。
    (WIRE_R2_OLD_PIN, WIRE_R2_NEW_PIN): Transition(
        old_rev=WIRE_R2_OLD_PIN,
        new_rev=WIRE_R2_NEW_PIN,
        removed=frozenset(
            {
                ("dort", "0.3.0"),
                ("calbin", "0.7.0"),
                ("docl", "0.3.0"),
                ("dopamine-pcie-proto", "0.5.0"),
            }
        ),
        added=frozenset(
            {
                ("dort", "0.4.0", "dort 仓"),
                ("calbin", "0.8.0", "calculet"),
                ("docl", "0.4.0", "calculet"),
                ("dopamine-pcie-proto", "0.6.0", "calculet"),
            }
        ),
    ),
    # 换到 dort 0.4.1 之上成对写的那一版：dort 换了版本号（拿掉一项、新进一项）；calbin、docl、
    # dopamine-pcie-proto 跟着它钉的版本升补丁版（macros 仍是 0.4.0）；moremath 从 calculet 的 0.2.0
    # 换成 crates.io 的 0.2.1（docl 0.4.1 起就取它，两份 moremath 解不到一起），moremath-macros 跟着
    # 到 0.2.1；riscvc 升到 calbin 0.8.1 钉的 0.2.16。dort-batch-plan 版本没变，只换来源行；壳与别的包
    # 一个没动。
    (CSR_PAIR_OLD_PIN, CSR_PAIR_NEW_PIN): Transition(
        old_rev=CSR_PAIR_OLD_PIN,
        new_rev=CSR_PAIR_NEW_PIN,
        removed=frozenset(
            {
                ("dort", "0.4.0"),
                ("calbin", "0.8.0"),
                ("docl", "0.4.0"),
                ("dopamine-pcie-proto", "0.6.0"),
                ("moremath", "0.2.0"),
                ("moremath-macros", "0.2.0"),
                ("riscvc", "0.2.10"),
            }
        ),
        added=frozenset(
            {
                ("dort", "0.4.1", "dort 仓"),
                ("calbin", "0.8.1", "calculet"),
                ("docl", "0.4.2", "calculet"),
                ("dopamine-pcie-proto", "0.6.1", "calculet"),
                ("moremath", "0.2.1", "crates.io"),
                ("moremath-macros", "0.2.1", "crates.io"),
                ("riscvc", "0.2.16", "crates.io"),
            }
        ),
    ),
}


def _git_environment() -> dict[str, str]:
    """跑 git 用的环境：GIT_*（git 钩子里会带着 GIT_DIR 等）先清掉，它们会把 git 引到别的仓去。"""
    return {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}


def _git(*args: str, root: pathlib.Path = ROOT) -> str | None:
    """在 root（缺省是仓根）跑 git，回标准输出；没有 git、不在检出里、没有这个对象或别的失败都是 None。"""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_git_environment(),
            check=False,
        )
    except OSError:
        return None
    return done.stdout if done.returncode == 0 else None


def dort_pin_change_locks(root: pathlib.Path = ROOT) -> tuple[str, str] | None:
    """换钉那一步前后的两份 Cargo.lock：(前, 后)。取不到（没有 git 或历史不全）是 None。

    换钉还没提交：前是 HEAD 里的锁，后是工作区的锁。已提交：沿主线往回找到把 rev 换成现值的那个提交，
    前后是它的父与它自己。之后别的提交再动锁（加成员、加依赖）与这一步无关，不会让它变红。
    """
    rev = dort_declaration((root / "Cargo.toml").read_text(encoding="utf-8")).get("rev")
    head_manifest = _git("show", "HEAD:Cargo.toml", root=root)
    if head_manifest is None:
        return None
    if dort_declaration(head_manifest).get("rev") != rev:
        before = _git("show", "HEAD:Cargo.lock", root=root)
        return None if before is None else (before, (root / "Cargo.lock").read_text(encoding="utf-8"))
    for commit in (_git("rev-list", "--first-parent", "HEAD", "--", "Cargo.toml", root=root) or "").split():
        parent_manifest = _git("show", f"{commit}^:Cargo.toml", root=root)
        if parent_manifest is None:  # 走到了根提交或浅克隆的边界，线索不全
            return None
        if dort_declaration(parent_manifest).get("rev") != rev:
            before = _git("show", f"{commit}^:Cargo.lock", root=root)
            after = _git("show", f"{commit}:Cargo.lock", root=root)
            return None if before is None or after is None else (before, after)
    return None


def test_only_the_dort_lines_change_in_the_lockfile():
    locks = dort_pin_change_locks()
    if locks is None:
        pytest.skip(
            "取不到换钉那一步前后的 Cargo.lock：没有 git，或这份检出的历史不全（浅克隆、解包出来的源码）；"
            "有完整历史的检出里才核得了（CI 用 fetch-depth: 0）"
        )
    before, after = locks
    assert dort_lock_source(before) != dort_lock_source(after), "换钉那一步没有把锁里 dort 的来源行换掉"
    transition = ONE_TIME_TRANSITIONS.get((lock_dort_rev(before), lock_dort_rev(after)))
    problems = lock_changes_beyond_the_dort_source(before, after, transition)
    assert not problems, (
        "换钉那一步在锁里还动了 dort 来源行以外的地方（开 jit 特性不增依赖、dort 自己的依赖也没动，"
        "不该有；一次性的过渡例外在 ONE_TIME_TRANSITIONS，只对写明的那一对提交生效）。停下来看清楚："
        "是不是跑了升级别的包的 cargo 命令，或新提交里 dort 的依赖变了；\n" + "\n".join(problems)
    )


def test_the_pin_change_is_found_in_a_small_history_committed_or_not(tmp_path):
    url, a, b, c = "http://git.example.invalid/x/dort.git", "a" * 40, "b" * 40, "c" * 40
    repo = tmp_path / "repo"
    repo.mkdir()

    def manifest(rev: str, extra: str = "") -> str:
        return f'[workspace.dependencies]\ndort = {{ git = "{url}", rev = "{rev}" }}\n{extra}'

    def lock(rev: str, extra: str = "") -> str:
        return f'[[package]]\nname = "dort"\nversion = "0.2.5"\nsource = "git+{url}?rev={rev}#{rev}"\n{extra}'

    def write(where: pathlib.Path, rev: str, extra: str = "") -> None:
        (where / "Cargo.toml").write_text(manifest(rev, extra), encoding="utf-8")
        (where / "Cargo.lock").write_text(lock(rev, extra), encoding="utf-8")

    def git(where: pathlib.Path, *args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(
            ["git", "-C", str(where), *identity, *args],
            check=True,
            capture_output=True,
            env=_git_environment(),
        )

    git(repo, "init", "-q")
    for rev, extra in ((a, ""), (b, ""), (b, "# 之后别的提交又动了清单与锁\n")):
        write(repo, rev, extra)
        git(repo, "add", "Cargo.toml", "Cargo.lock")
        git(repo, "commit", "-q", "-m", "commit")
    # 已提交：找的是换钉的那一步（把 rev 换成 b 的提交），不是最近一次动过锁的提交。
    assert dort_pin_change_locks(repo) == (lock(a), lock(b))
    # 换钉还没提交：HEAD 里的锁对工作区的锁。
    write(repo, c)
    assert dort_pin_change_locks(repo) == (lock(b, "# 之后别的提交又动了清单与锁\n"), lock(c))
    # 没有历史可查就取不到，不瞎猜：不是 git 仓；只有一个提交（没有换钉前的那一份）。
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    write(unpacked, a)
    assert dort_pin_change_locks(unpacked) is None
    single = tmp_path / "single"
    single.mkdir()
    git(single, "init", "-q")
    write(single, a)
    git(single, "add", "Cargo.toml", "Cargo.lock")
    git(single, "commit", "-q", "-m", "only")
    assert dort_pin_change_locks(single) is None


def test_the_dort_lines_check_catches_every_other_change_in_the_lockfile():
    url, old, new = "http://git.example.invalid/x/dort.git", "a" * 40, "b" * 40
    header = "# This file is automatically @generated by Cargo.\n# It is not intended for manual editing.\n"
    member = (
        '[[package]]\nname = "dopeadapter-backend-dort"\nversion = "0.0.1"\n'
        'dependencies = [\n "dort",\n "libdope",\n]\n'
    )
    libdope = (
        '[[package]]\nname = "libdope"\nversion = "0.3.5"\n'
        'source = "sparse+http://registry.example.invalid/cargo/"\n'
        f'checksum = "{"1" * 64}"\n'
    )

    def dort(rev: str, *, address: str = url) -> str:
        return (
            f'[[package]]\nname = "dort"\nversion = "0.2.5"\nsource = "git+{address}?rev={rev}#{rev}"\n'
            'dependencies = [\n "docl",\n "libdope",\n]\n'
        )

    def lock(*blocks: str) -> str:
        return header + "version = 4\n" + "".join("\n" + block for block in blocks)

    before = lock(member, dort(old), libdope)
    # 只换 dort 的来源行里的 rev（或什么也没变）：没有别的。
    assert lock_changes_beyond_the_dort_source(before, lock(member, dort(new), libdope)) == []
    assert lock_changes_beyond_the_dort_source(before, before) == []
    # 换钉之外再有任何一处变化，都要抓到；除末两条，都在换钉的同时发生：来源行的一减一加不许替它们遮掩。
    cases = {
        "别的包升了版本": lock(member, dort(new), libdope.replace("0.3.5", "0.3.6")),
        "别的包的校验和变了": lock(member, dort(new), libdope.replace("1" * 64, "2" * 64)),
        "别的包换了来源": lock(member, dort(new), libdope.replace("registry.example", "elsewhere.example")),
        "拿掉了一个包": lock(member, dort(new)),
        "多了一个包": lock(member, dort(new), libdope, '[[package]]\nname = "extra"\nversion = "1.0.0"\n'),
        "dort 自己升了版本": lock(member, dort(new).replace("0.2.5", "0.2.6"), libdope),
        "dort 多了依赖": lock(member, dort(new).replace(' "docl",\n', ' "docl",\n "extra",\n'), libdope),
        "锁的格式版本变了": lock(member, dort(new), libdope).replace("version = 4", "version = 3"),
        "块的次序变了": lock(dort(new), member, libdope),
        "dort 的来源换成了注册表": lock(member, dort(new).replace(f"git+{url}", "registry+x"), libdope),
        "dort 的来源拿掉了（改成路径依赖）": lock(
            member, dort(new).replace(f'source = "git+{url}?rev={new}#{new}"\n', ""), libdope
        ),
        "dort 的来源换成别的仓": lock(member, dort(new).replace("x/dort.git", "x/other.git"), libdope),
        "dort 的地址变了（同名仓，别的组或换成 SSH 地址）": lock(
            member, dort(new, address="ssh://git@h/x/dort.git"), libdope
        ),
        "只动别处、不换钉": lock(member, dort(old), libdope.replace("0.3.5", "0.3.6")),
    }
    for what, changed in cases.items():
        assert changed != before, what
        assert lock_changes_beyond_the_dort_source(before, changed), f"没抓住：{what}"


# 下面几条的小锁：一个个包按 cargo 的写法拼出来（名字、版本、来源、校验和、依赖），再按名字排好。
LOCK_HEAD = (
    "# This file is automatically @generated by Cargo.\n"
    "# It is not intended for manual editing.\n"
    "version = 4\n"
)


def lock_block(
    name: str,
    version: str,
    *,
    source: str | None = None,
    checksum: str | None = None,
    dependencies: tuple[str, ...] = (),
) -> str:
    lines = ["[[package]]", f'name = "{name}"', f'version = "{version}"']
    lines += [f'source = "{source}"'] if source else []
    lines += [f'checksum = "{checksum}"'] if checksum else []
    lines += ["dependencies = [", *(f' "{dep}",' for dep in dependencies), "]"] if dependencies else []
    return "\n".join(lines) + "\n"


def lock_of(*blocks: str) -> str:
    return LOCK_HEAD + "".join("\n" + block for block in blocks)


def test_a_repin_moves_all_dort_packages_together_and_may_switch_between_the_two_known_addresses():
    local, upstream = "file:///home/dev/forks/dort", UPSTREAM_DORT
    rev_a, rev_b = "a" * 40, "b" * 40

    def lock(address: str, rev: str, *, kabi_address: str | None = None, kabi_rev: str | None = None) -> str:
        return lock_of(
            lock_block("dort", "0.2.6", source=f"git+{address}?rev={rev}#{rev}", dependencies=("dort-kabi",)),
            lock_block(
                "dort-kabi",
                "0.1.0",
                source=f"git+{kabi_address or address}?rev={kabi_rev or rev}#{kabi_rev or rev}",
            ),
            lock_block("libdope", "0.3.5", source=CALCULET_INDEX, checksum="1" * 64),
        )

    for what, (before, after) in {
        "同一个地址，换提交（dort 与 dort-kabi 一起）": (lock(local, rev_a), lock(local, rev_b)),
        "本机克隆换回上游地址（推送前那一步）": (lock(local, rev_a), lock(upstream, rev_b)),
        "上游地址换到本机克隆（上游又没合入、要再打补丁）": (lock(upstream, rev_a), lock(local, rev_b)),
        "两个本机克隆（路径不同的两台机器）": (lock(local, rev_a), lock("file:///other/place/dort", rev_b)),
        "地址换了、提交没换": (lock(local, rev_a), lock(upstream, rev_a)),
    }.items():
        assert lock_changes_beyond_the_dort_source(before, after) == [], what
    for what, (before, after) in {
        "dort-kabi 没跟着 dort 换（提交）": (lock(local, rev_a), lock(local, rev_b, kabi_rev=rev_a)),
        "dort-kabi 没跟着 dort 换（地址）": (lock(local, rev_a), lock(upstream, rev_b, kabi_address=local)),
        "换成别的主机上的同名仓": (
            lock(local, rev_a),
            lock("http://elsewhere.example.invalid/x/dort.git", rev_b),
        ),
        "上游地址的 SSH 写法": (
            lock(upstream, rev_a),
            lock("ssh://git@gitea.dopamine:2333/calculet/dort.git", rev_b),
        ),
        "旧站的地址换到上游（不在两种已知来源里，要例外表点名）": (
            lock("http://gitea/highlevel/dort.git", rev_a),
            lock(upstream, rev_b),
        ),
    }.items():
        assert lock_changes_beyond_the_dort_source(before, after), f"没抓住：{what}"


def test_the_one_time_transition_lets_exactly_its_own_changes_through_and_nothing_else():
    old_rev, new_rev = "a" * 40, "b" * 40
    old_address, local = "http://old.example.invalid/x/dort.git", "file:///home/dev/forks/dort"
    old_index, new_index = (
        "sparse+http://old.example.invalid/cargo/",
        "sparse+http://new.example.invalid/cargo/",
    )

    def git_source(address: str, rev: str) -> str:
        return f"git+{address}?rev={rev}#{rev}"

    def before_lock(*extra: str) -> str:
        return lock_of(
            lock_block("docl", "0.1.7", source=old_index, checksum="1" * 64),
            lock_block(
                "dort", "0.2.5", source=git_source(old_address, old_rev), dependencies=("docl", "libdope")
            ),
            *extra,
            lock_block("libdope", "0.3.5", source=old_index, checksum="2" * 64),
            lock_block("member", "0.0.1", dependencies=("dort", "libdope")),
        )

    def after_lock(**changes: object) -> str:
        options = {
            "dort_address": local,
            "dort_rev": new_rev,
            "kabi_address": local,
            "kabi_rev": new_rev,
            "libdope_version": "0.3.5",
            "libdope_source": new_index,
            "libdope_checksum": "2" * 64,
            "calbin_source": new_index,
            "member_dependencies": ("calbin", "dort", "libdope"),
            "extra": (),
            **changes,
        }
        return lock_of(
            lock_block(
                "calbin",
                "0.3.1",
                source=options["calbin_source"],
                checksum="3" * 64,
                dependencies=("libdope",),
            ),
            lock_block("docl", "0.1.10", source=new_index, checksum="4" * 64),
            lock_block(
                "dort",
                "0.2.6",
                source=git_source(options["dort_address"], options["dort_rev"]),
                dependencies=("calbin", "docl", "dort-kabi", "libdope"),
            ),
            lock_block("dort-kabi", "0.1.0", source=git_source(options["kabi_address"], options["kabi_rev"])),
            *options["extra"],
            lock_block(
                "libdope",
                options["libdope_version"],
                source=options["libdope_source"],
                checksum=options["libdope_checksum"],
            ),
            lock_block("member", "0.0.1", dependencies=options["member_dependencies"]),
        )

    spec = Transition(
        old_rev=old_rev,
        new_rev=new_rev,
        removed=frozenset({("docl", "0.1.7"), ("dort", "0.2.5")}),
        added=frozenset(
            {
                ("calbin", "0.3.1", new_index),
                ("docl", "0.1.10", new_index),
                ("dort", "0.2.6", "dort 仓"),
                ("dort-kabi", "0.1.0", "dort 仓"),
            }
        ),
        resourced={("libdope", "0.3.5"): (old_index, new_index)},
        member_gains={"member": frozenset({"calbin"})},
    )
    stray = lock_block("stray", "1.0.0", source=new_index, checksum="5" * 64)

    # 例外表写明的那一步：放行；没有例外表就是一大串问题。
    assert lock_changes_beyond_the_dort_source(before_lock(), after_lock(), spec) == []
    assert len(lock_changes_beyond_the_dort_source(before_lock(), after_lock())) >= 8
    # 例外表之外多一点少一点、换一点，都要抓到。
    cases = {
        "多了一个表里没有的包": (before_lock(), after_lock(extra=(stray,)), spec),
        "拿掉了一个表里没有的包": (before_lock(stray), after_lock(), spec),
        "无关的包升了版本": (before_lock(), after_lock(libdope_version="0.3.6"), spec),
        "换了来源的包还改了校验和": (before_lock(), after_lock(libdope_checksum="9" * 64), spec),
        "表里写着要换来源的包没换": (before_lock(), after_lock(libdope_source=old_index), spec),
        "成员多出了表里没有的依赖": (
            before_lock(),
            after_lock(member_dependencies=("calbin", "dort", "extra", "libdope")),
            spec,
        ),
        "成员没多出表里写的依赖": (before_lock(), after_lock(member_dependencies=("dort", "libdope")), spec),
        "新进锁的包来自别的来源": (before_lock(), after_lock(calbin_source=old_index), spec),
        "dort 的提交不是例外表写的新钉": (
            before_lock(),
            after_lock(dort_rev="c" * 40, kabi_rev="c" * 40),
            spec,
        ),
        "dort 与 dort-kabi 不在同一个提交上": (before_lock(), after_lock(kabi_rev="c" * 40), spec),
        "dort 的地址是别的主机": (
            before_lock(),
            after_lock(dort_address="ssh://git@h/x/dort.git", kabi_address="ssh://git@h/x/dort.git"),
            spec,
        ),
        "表里写了、却不在新 dort 的依赖闭包里的包（像是别的命令顺手加的）": (
            before_lock(),
            after_lock(extra=(stray,)),
            dataclasses.replace(spec, added=spec.added | {("stray", "1.0.0", new_index)}),
        ),
        "表里写着要拿掉、锁里没拿的包": (
            before_lock(),
            after_lock(),
            dataclasses.replace(spec, removed=spec.removed | {("never-there", "1.0.0")}),
        ),
    }
    for what, (before, after, with_spec) in cases.items():
        assert lock_changes_beyond_the_dort_source(before, after, with_spec), f"没抓住：{what}"


def test_a_transition_may_let_dort_gain_exactly_the_split_out_package_from_its_own_repository():
    old_rev, new_rev = "a" * 40, "b" * 40
    local = "file:///home/dev/forks/dort"

    def git_source(rev: str) -> str:
        return f"git+{local}?rev={rev}#{rev}"

    def lock(rev: str, dort_dependencies: tuple[str, ...], *extra: str) -> str:
        return lock_of(
            lock_block(
                "calbin", "0.4.0", source="sparse+http://new.example.invalid/cargo/", checksum="3" * 64
            ),
            lock_block("dort", "0.2.8", source=git_source(rev), dependencies=dort_dependencies),
            *extra,
            lock_block("dort-kabi", "0.1.0", source=git_source(rev)),
        )

    plan = lock_block("dort-batch-plan", "0.1.0", source=git_source(new_rev))
    before = lock(old_rev, ("calbin", "dort-kabi"))
    after = lock(new_rev, ("calbin", "dort-batch-plan", "dort-kabi"), plan)
    spec = Transition(
        old_rev=old_rev,
        new_rev=new_rev,
        added=frozenset({("dort-batch-plan", "0.1.0", "dort 仓")}),
        dort_gains=frozenset({"dort-batch-plan"}),
    )

    assert lock_changes_beyond_the_dort_source(before, after, spec) == []
    cases = {
        "没有例外表": (after, None),
        "dort 还多了表里没写的依赖": (
            lock(new_rev, ("calbin", "dort-batch-plan", "dort-kabi", "extra"), plan),
            spec,
        ),
        "表里写着 dort 要多出依赖，锁里没多": (
            lock(new_rev, ("calbin", "dort-kabi"), plan),
            spec,
        ),
        "dort 多出依赖，块里别处也变了（多了校验和行）": (
            lock(new_rev, ("calbin", "dort-batch-plan", "dort-kabi"), plan).replace(
                'name = "dort"\nversion = "0.2.8"', 'name = "dort"\nversion = "0.2.8"\nchecksum = "x"'
            ),
            spec,
        ),
    }
    for what, (changed, with_spec) in cases.items():
        assert lock_changes_beyond_the_dort_source(before, changed, with_spec), f"没抓住：{what}"


def test_the_real_transition_is_only_for_the_pair_of_commits_it_names():
    # 例外表按（旧提交，新提交）查：换钉的另一对提交取不到它，走的是上面那条「只许动 dort 来源行」。
    assert set(ONE_TIME_TRANSITIONS) == {
        (OLD_PIN, NEW_PIN),
        (V2_OLD_PIN, V2_NEW_PIN),
        (V2_NEW_PIN, BATCH_PIN),
        (LINE_PROTOCOL_OLD_PIN, LINE_PROTOCOL_NEW_PIN),
        (KABI_OLD_PIN, KABI_NEW_PIN),
        (WIRE_R2_OLD_PIN, WIRE_R2_NEW_PIN),
        (CSR_PAIR_OLD_PIN, CSR_PAIR_NEW_PIN),
    }
    for (old, new), transition in ONE_TIME_TRANSITIONS.items():
        assert (transition.old_rev, transition.new_rev) == (old, new)
        assert FULL_COMMIT.fullmatch(old) and FULL_COMMIT.fullmatch(new)
    for old, new in (
        (OLD_PIN, NEW_PIN),
        (V2_OLD_PIN, V2_NEW_PIN),
        (V2_NEW_PIN, BATCH_PIN),
        (LINE_PROTOCOL_OLD_PIN, LINE_PROTOCOL_NEW_PIN),
    ):
        assert ONE_TIME_TRANSITIONS.get((old, "c" * 40)) is None
        assert ONE_TIME_TRANSITIONS.get((new, old)) is None
    assert ONE_TIME_TRANSITIONS.get((OLD_PIN, V2_NEW_PIN)) is None


def _logical_lines(manifest: str) -> list[str]:
    """清单去掉注释与空白后的逻辑行：折成几行的行内表与数组并回一行（靠括号的层数认出续行）。"""
    lines: list[str] = []
    pending, depth = "", 0
    for raw in manifest.splitlines():
        code = _code(raw)
        if not code.strip():
            continue
        pending += re.sub(r"\s", "", code)
        depth += _depth_change(code)
        if depth <= 0:
            lines.append(pending)
            pending, depth = "", 0
    return lines


def declared_features(manifest: str, name: str) -> list[list[str]]:
    """清单里每处声明依赖 `name` 时开的特性：一处一份，没写 features 的是空表。

    三种写法都认：行内表 `name = { …, features = [...] }`、点号键 `name.features = [...]`（常与
    `name.workspace = true` 并排写）、单独成表 `[….dependencies.name]` 里的 `features = [...]`；
    折成几行的也认。注释里提到的、名字只是前缀相同的（`dortcli`、`xdort`）不算。
    """
    found: dict[str, list[str]] = {}  # 声明所在的表头 → 它开的特性

    def names(text: str) -> list[str]:
        return re.findall(r"""["']([^"']*)["']""", text)

    header = ""
    for line in _logical_lines(manifest):
        if table := re.fullmatch(r"\[([^\[\]]+)\]", line):
            header = table[1]
            if header.endswith(f".{name}") and "dependencies" in header:  # 单独成表
                found.setdefault(header, [])
            continue
        key, _, value = line.partition("=")
        if header.endswith(f".{name}") and "dependencies" in header:
            if key == "features":
                found[header] = names(value)
        elif header.endswith("dependencies"):
            bare = key.strip("\"'")
            if bare == name:  # 行内表，或不是表的写法（版本字符串）
                inline = re.search(r"features=\[([^\]]*)\]", value)
                found[header] = names(inline[1]) if inline else []
            elif bare == f"{name}.features":
                found[header] = names(value)
            elif bare.startswith(f"{name}."):
                found.setdefault(header, [])
    return list(found.values())


def test_backend_dort_enables_the_jit_feature_only():
    # 设备壳要 `dort::jit::Session` 的只读访问器：backend-dort 对 dort 开 `jit`，也只开它。开在根上
    # （`[workspace.dependencies]` 的 dort 里写 features）会让用到 dort 的每个 crate 都跟着开，所以根上不写。
    assert declared_features(_read("crates/backend-dort/Cargo.toml"), "dort") == [["jit"]]
    assert declared_features(_read("Cargo.toml"), "dort") == [[]], "根上的 dort 不带 features"
    for path in sorted(ROOT.glob("crates/*/Cargo.toml")):
        if path.parent.name != "backend-dort":
            assert declared_features(path.read_text(encoding="utf-8"), "dort") == [], (
                f"{path.relative_to(ROOT)} 直接依赖了 dort：一切经 backend-dort"
            )


def test_the_jit_feature_check_sees_every_way_of_declaring_the_dependency():
    linux = "[target.'cfg(target_os = \"linux\")'.dependencies]\n"
    cases = {
        "行内表": (linux + 'dort = { workspace = true, features = ["jit"] }\n', [["jit"]]),
        "点号键": (linux + 'dort.workspace = true\ndort.features = ["jit"]\n', [["jit"]]),
        "点号键、特性写在前": (linux + 'dort.features = ["jit"]\ndort.workspace = true\n', [["jit"]]),
        "单独成表": (
            "[target.'cfg(unix)'.dependencies.dort]\nworkspace = true\nfeatures = [\"jit\"]\n",
            [["jit"]],
        ),
        "行内表折成几行": (linux + 'dort = { workspace = true, features = [\n  "jit",\n] }\n', [["jit"]]),
        "开发依赖也算一处": (
            '[dev-dependencies]\ndort = { workspace = true, features = ["jit"] }\n',
            [["jit"]],
        ),
        "多开了一个": (
            linux + 'dort = { workspace = true, features = ["jit", "extra"] }\n',
            [["jit", "extra"]],
        ),
        "一个也没开（点号键）": (linux + "dort.workspace = true\n", [[]]),
        "一个也没开（行内表）": (linux + "dort = { workspace = true }\n", [[]]),
        "两处都写": (
            "[dependencies]\ndort.workspace = true\n"
            + linux
            + 'dort = { workspace = true, features = ["jit"] }\n',
            [[], ["jit"]],
        ),
        "注释里提到的不算": (linux + '# dort = { features = ["jit"] }\nlibdope.workspace = true\n', []),
        "名字只是前缀相同的不算": (linux + 'dortcli = { features = ["x"] }\nxdort.features = ["y"]\n', []),
        "别的表里的 dort 不算": ('[package]\ndort = "x"\n[features]\ndort.features = ["jit"]\n', []),
    }
    for what, (manifest, wanted) in cases.items():
        assert declared_features(manifest, "dort") == wanted, what


# ───────────── 内网注册表里的依赖：精确钉、同一个注册表、清单与配置与锁三处对得上 ─────────────
# 根清单里写了 `registry = "…"` 的依赖（calbin，来自内网 Gitea 的 calculet 组；曾经还有 libdope，
# dort 退役它之后我方也跟着从依赖图里去掉，这张表不再护它）：
#   - 版本精确钉（`=x.y.z`）：dort 自己钉的就是同样的精确版本，两边差一个补丁版本，依赖图里就并存两份；
#   - 都用同一个注册表，而且 `.cargo/config.toml` 里声明了它：不跟着 dort 换注册表，图里就并存两份同名同版本、
#     来源不同的包；
#   - 配置里的索引串与锁里这些包的 `source` 逐字一致（锁记的就是它，写成别的形式 `--locked` 对不上）；
#   - 旧站注册表（gitea）已经不用：配置里、清单里都不许再有它。
# 清单与配置都是对文本的纯函数；这张表里的名字必须在，哪个悄悄改成别的来源都要红。

INTERNAL_REGISTRY_DEPENDENCIES = ("calbin",)


def declared_registries(config: str) -> dict[str, str]:
    """`.cargo/config.toml` 里声明的注册表：名字 → 索引串（`[registries.名字]` 表里的 `index`；注释不算）。"""
    found: dict[str, str] = {}
    name: str | None = None
    for raw in re.sub(r"#.*", "", config).splitlines():
        line = raw.strip()
        if table := re.fullmatch(r"\[([^\[\]]+)\]", line):
            name = table[1].removeprefix("registries.") if table[1].startswith("registries.") else None
        elif name and (index := re.fullmatch(r'index\s*=\s*"([^"]*)"', line)):
            found[name] = index[1]
    return found


def registry_dependencies(manifest: str) -> dict[str, dict[str, str]]:
    """根清单里写了 `registry = "…"` 的依赖（行内表写法）：名字 → 它的各个字符串键；注释不算。"""
    found: dict[str, dict[str, str]] = {}
    uncommented = re.sub(r"#.*", "", manifest)
    for entry in re.finditer(r"^(?P<name>[\w-]+)\s*=\s*\{(?P<body>[^}]*)\}", uncommented, re.MULTILINE):
        keys = dict(re.findall(r'([\w-]+)\s*=\s*"([^"]*)"', entry["body"]))
        if "registry" in keys:
            found[entry["name"]] = keys
    return found


def registry_dependency_problems(manifest: str, config: str, lock: str) -> list[str]:
    """内网注册表里的依赖哪里不合规矩，一条一句人话；空表示合规。"""
    deps, registries = registry_dependencies(manifest), declared_registries(config)
    problems = [
        f'根 Cargo.toml 里没有来自内网注册表的 {name}（`{name} = {{ version = "=…", registry = "…" }}`）'
        for name in INTERNAL_REGISTRY_DEPENDENCIES
        if name not in deps
    ]
    for name, keys in deps.items():
        if not re.fullmatch(r"=\d+\.\d+\.\d+", keys.get("version", "")):
            problems.append(f"{name} 的版本要精确钉（=x.y.z），写的是 {keys.get('version')!r}")
        if keys["registry"] not in registries:
            problems.append(f"{name} 用的注册表 {keys['registry']} 在 .cargo/config.toml 里没声明")
    used = {keys["registry"] for keys in deps.values()}
    if len(used) > 1:
        problems.append(f"内网注册表的依赖用了不止一个注册表：{sorted(used)}（图里会并存两个 libdope）")
    if "gitea" in used | registries.keys():
        problems.append("旧站注册表 gitea 已经不用：.cargo/config.toml 与 Cargo.toml 里都不该再有它")
    _, packages = parse_lock(lock)
    for name, keys in deps.items():
        index = registries.get(keys["registry"])
        problems += [
            f"Cargo.lock 里 {name} {package.version} 的来源是 {package.source!r}，"
            f"配置里该注册表的索引是 {index!r}"
            for package in packages
            if package.name == name and package.source != index
        ]
    return problems


def test_the_internal_registry_dependencies_are_exact_pins_from_the_one_declared_registry():
    problems = registry_dependency_problems(
        _read("Cargo.toml"), _read(".cargo/config.toml"), _read("Cargo.lock")
    )
    assert not problems, "\n".join(problems)


def test_the_registry_check_catches_every_way_of_drifting():
    index = "sparse+http://gitea.example.invalid/api/packages/x/cargo/"
    config = f'[registries.x]\nindex = "{index}"\ncredential-provider = "cargo:token"\n'
    libdope = 'libdope = { version = "=0.3.5", registry = "x" }\n'
    calbin = 'calbin = { version = "=0.3.1", registry = "x" }\n'
    manifest = f"[workspace.dependencies]\n{libdope}{calbin}"
    lock = lock_of(
        lock_block("calbin", "0.3.1", source=index, checksum="1" * 64),
        lock_block("libdope", "0.3.5", source=index, checksum="2" * 64),
    )
    assert registry_dependency_problems(manifest, config, lock) == []
    # 注释里的行不算，名字只是前缀相同的不算。
    assert registry_dependency_problems("# 说明\n" + manifest + "# gitea 不用了\n", config, lock) == []
    other = '\n[registries.y]\nindex = "sparse+http://other.example.invalid/cargo/"\n'
    cases = {
        # libdope 不是「必须在」的那张名单（`INTERNAL_REGISTRY_DEPENDENCIES`）里的名字了：这里只是借它当
        # 第二个内网注册表依赖的例子，检查精确钉、同一注册表这些规矩对它也管——「必须在却不见了」只有
        # calbin 一个要测。
        "libdope 的版本不是精确钉": (manifest.replace('"=0.3.5"', '"0.3.5"'), config, lock),
        "calbin 的版本写成范围": (manifest.replace('"=0.3.1"', '">=0.3.1"'), config, lock),
        "calbin 不见了": (f"[workspace.dependencies]\n{libdope}", config, lock),
        "只剩注释里的 calbin": (f"[workspace.dependencies]\n{libdope}# {calbin}", config, lock),
        "用的注册表没声明": (manifest, config.replace("[registries.x]", "[registries.z]"), lock),
        "两个依赖用了两个注册表": (
            manifest.replace('registry = "x"\n}', 'registry = "y"\n}').replace(
                'calbin = { version = "=0.3.1", registry = "x" }',
                'calbin = { version = "=0.3.1", registry = "y" }',
            ),
            config + other,
            lock,
        ),
        "旧站注册表还在配置里": (
            manifest,
            config + '\n[registries.gitea]\nindex = "sparse+http://gitea/api/packages/dopamine/cargo/"\n',
            lock,
        ),
        "锁里的来源与配置的索引对不上": (
            manifest,
            config,
            lock.replace(index, "sparse+http://elsewhere.example.invalid/"),
        ),
    }
    for what, (manifest_text, config_text, lock_text) in cases.items():
        assert registry_dependency_problems(manifest_text, config_text, lock_text), f"没抓住：{what}"


def test_check_reaches_the_preflight_before_it_builds_the_extension_and_before_the_cargo_gates(tmp_path):
    # check 要么先经 test 走到 ext（扩展要重编），要么直接走到 rust-test、rust-lint：两条路上预检都在前面。
    # dry-run 打出的命令次序就是真跑的次序（配方里的 $(MAKE) 那几行 dry-run 也会走一遍子 make，
    # 所以预检的文字也在里面）。
    path, _ = _recording_cargo(tmp_path)
    home = _empty_home(tmp_path)

    (tmp_path / "missing").mkdir()
    missing = _make(
        _repo_mirror(tmp_path / "missing", extension="missing"),
        "-n",
        "check",
        path=path,
        home=home,
    )
    assert missing.returncode == 0, missing.stderr
    preflight = missing.stdout.find("metadata --locked --offline")
    assert preflight != -1, "make check 里没有依赖预检"
    assert preflight < missing.stdout.index("maturin develop"), "扩展要重编时，预检要排在编扩展之前"

    (tmp_path / "fresh").mkdir()
    fresh = _make(_repo_mirror(tmp_path / "fresh"), "-n", "check", path=path, home=home)
    assert fresh.returncode == 0, fresh.stderr
    out = fresh.stdout
    preflight = out.find("metadata --locked --offline")
    assert preflight != -1, "扩展不用重编时，预检要在 cargo 的门之前出现"
    assert "maturin" not in out, "没有输入比 .so 新，不该重编"
    # check 里两道门都在（缺了哪道，make check 绿了也没验过 Rust）。
    assert preflight < out.index("test --workspace --locked"), "预检要排在 cargo test 之前"
    assert out.index("test --workspace --locked") < out.index("clippy --workspace --all-targets --locked")
    assert "fmt --all --check" in out


def test_ext_and_venv_stop_at_the_preflight_when_the_dependencies_are_missing(tmp_path):
    # 装包（venv）与重编扩展（ext）都要 cargo 解析整个 workspace：缓存冷时也该先在预检这里停下并说清楚，
    # 而不是让 pip 或 maturin 里的 cargo 抛一句难懂的错。
    path, calls = _recording_cargo(tmp_path, metadata_stderr=CARGO_SAYS)
    home = _empty_home(tmp_path)

    (tmp_path / "ext-case").mkdir()
    ext_root = _repo_mirror(tmp_path / "ext-case", extension="missing")
    maturin_ran = tmp_path / "maturin-ran.txt"
    _fake_maturin(ext_root, f"open({str(maturin_ran)!r}, 'a').close()")
    ext = _make(ext_root, "ext", path=path, home=home)
    assert ext.returncode != 0
    assert "cargo fetch --locked" in ext.stderr and CARGO_SAYS in ext.stderr, ext.stderr
    assert not maturin_ran.exists(), "预检没过，maturin 不该跑"

    (tmp_path / "venv-case").mkdir()
    venv_root = _repo_mirror(tmp_path / "venv-case")
    venv = _make(venv_root, "venv", path=path, home=home)
    assert venv.returncode != 0
    assert "cargo fetch --locked" in venv.stderr and CARGO_SAYS in venv.stderr, venv.stderr
    assert not (venv_root / ".venv").exists(), "预检没过，不该已经建了 venv"
    assert {c.split()[0] for c in _cargo_calls(calls)} == {"--version", "-vV", "metadata"}, (
        "只有版本核对与预检碰过 cargo"
    )


def test_every_cargo_command_in_the_makefile_except_fmt_is_locked():
    # 新加的 cargo 命令忘了 --locked，改了依赖没提交 Cargo.lock 时就会悄悄改写锁文件。fmt 没有这个选项；
    # `cargo -vV`（问本机目标三元组）不是子命令，也没有这个选项，正则只认以字母开头的子命令。
    checked = []
    for line in _read("Makefile").splitlines():
        found = re.search(r"\$\(CARGO\)\s+([a-z][a-z-]*)", line)
        if line.lstrip().startswith("#") or not found or found[1] == "fmt":
            continue
        checked.append(found[1])
        assert "--locked" in line, f"Makefile 里的这条 cargo 命令没带 --locked：{line.strip()}"
    assert {"metadata", "test", "clippy"} <= set(checked), checked


# ───────────────────── 逐算子设备层的两个 crate：成员、依赖面、守卫开关与 unsafe 的边界 ─────────────────────
# `crates/eager`（逐算子设备层）与 `crates/eager-dlpack`（它的 DLPack 出口）是核心之上加的两个 crate。
# 钉的是七件「改了就会悄悄变味」的事：
#   - 工作区成员的清单：原有的四个（核心、两个后端、门面），后接这两个；
#   - eager 只依赖 thiserror、核心与 KABI 的正本 docc-kabi（不引 toml、serde、sha2、anyhow：哈希手写）。
#     核心有自己的守护（test_core_dependencies.py，只读 crates/core 的清单、没有按 crate 的名单可加），
#     所以 eager 的在这里另守；
#   - docc-kabi 只经仓内副本 third_party/docc-kabi 进依赖图：根清单的 [workspace.dependencies] 与
#     [patch.calculet] 都是指向它的路径，各 crate 只许写 `docc-kabi.workspace = true`
#     （不写 registry 版本、git、别处的路径、也不改名）；
#   - 守卫是设备层的一部分，产品代码里没有关它的开关。关它的特性 `unguarded` 只在 eager 里声明、不在
#     它的默认特性里，没有任何 crate 的产品依赖能开它，开发依赖里只有 backend-fake 与 eager 自己开得
#     （设备层自己的测试要写「守卫不拦」的变体，证明测试测得出病）；
#   - eager-dlpack 依赖 pyo3，不设 Rust 测试目标（理由写在它的清单里）；
#   - eager 的源码里没有 unsafe：全进程放 DLPack capsule 里 unsafe 的只有 eager-dlpack；门面 crates/py
#     的「零手写 unsafe」守护（上面那条）不动；
#   - eager-dlpack 里每一处 unsafe 的前一行都有 `// SAFETY:` 说明不变量（capsule 与 DLManagedTensor
#     的生命周期、shape 住在哪、deleter 恰好一次），而且 unsafe 不能一处也没有（那样守护在查空气）。

EAGER = "crates/eager/Cargo.toml"
EAGER_DLPACK = "crates/eager-dlpack/Cargo.toml"

# 仓根 Cargo.toml 里 members 那一行：原有的四个（核心、两个后端、门面），后接逐算子设备层的三个，
# 最后是仓内副本 `third_party/docc-kabi`（KABI 的正本，tools/vendor_kabi.py 管它）。副本是成员、不是 exclude：
# 它的黄金向量、clippy 与 `cargo fmt --check` 都要覆盖它。
WORKSPACE_MEMBERS = (
    'members = ["crates/core", "crates/backend-fake", "crates/backend-dort", "crates/py", '
    '"crates/eager", "crates/eager-dlpack", "crates/eager-capi", "third_party/docc-kabi"]'
)


def test_workspace_members_include_the_eager_crates():
    # 清单是钉死的：多一个、少一个、换了次序都红，改它得是有意为之。
    assert WORKSPACE_MEMBERS in _read("Cargo.toml")
    # 包名是 `cargo test -p …` 一类命令与别的 crate 的依赖行认的名字。
    for manifest, package in (
        (EAGER, "dopeadapter-eager"),
        (EAGER_DLPACK, "dopeadapter-eager-dlpack"),
        ("crates/eager-capi/Cargo.toml", "dopeadapter-eager-capi"),
    ):
        assert re.search(rf'^name\s*=\s*"{package}"\s*$', _read(manifest), re.MULTILINE), manifest


# 一份合规的 eager 清单：下面两组「变异用例」都在它上面改。
EAGER_GOOD = """\
[package]
name = "dopeadapter-eager"

[features]
unguarded = []

[dependencies]
docc-kabi.workspace = true
dopeadapter-core.workspace = true
thiserror.workspace = true

[lints]
workspace = true
"""

EAGER_DEPENDS_ON = frozenset({"thiserror", "dopeadapter-core", "docc-kabi"})


def eager_dependency_problems(manifest: str) -> list[str]:
    """eager 的清单里依赖对不对，一条一句人话；空表示 `[dependencies]` 恰为 thiserror、核心与 docc-kabi。

    也查：没有构建依赖；依赖不许用 `package = …` 改名（改了名，写在左边的名字就不是真正的包了）。
    按目标平台分开写的依赖表同样算 `[dependencies]`。开发依赖不在这里管：它们只对 eager 自己的测试成立。
    """
    declared = [found for found in declared_dependencies(manifest) if found[0] != "dev-dependencies"]
    problems = [
        f'[{kind}] 里的 {name} 用 package = "{package}" 改了名：改了名就核不出真正的包是谁'
        for kind, name, package in declared
        if package is not None
    ]
    problems += [
        f"[build-dependencies] 里有 {name}：eager 没有构建依赖"
        for kind, name, _ in declared
        if kind == "build-dependencies"
    ]
    names = {name for kind, name, _ in declared if kind == "dependencies"}
    problems += [
        f"[dependencies] 里多了 {name}：eager 只许依赖 {sorted(EAGER_DEPENDS_ON)}，要加先问负责人"
        for name in sorted(names - EAGER_DEPENDS_ON)
    ]
    problems += [f"[dependencies] 里少了 {name}" for name in sorted(EAGER_DEPENDS_ON - names)]
    return problems


def test_eager_depends_only_on_thiserror_the_core_and_docc_kabi():
    found = eager_dependency_problems(_read(EAGER))
    assert not found, f"{EAGER} 的依赖不对：\n" + "\n".join(found)


def test_the_eager_dependency_check_catches_every_way_of_adding_or_hiding_a_dependency():
    assert eager_dependency_problems(EAGER_GOOD) == []
    both = "docc-kabi.workspace = true\ndopeadapter-core.workspace = true\nthiserror.workspace = true"
    cases = {  # {写法: (改过的清单, 报错里该点名的名字)}
        "点号键": (EAGER_GOOD.replace(both, both + "\nserde.workspace = true"), "serde"),
        "行内表": (EAGER_GOOD.replace(both, both + '\nsha2 = { version = "0.10" }'), "sha2"),
        "单独成表": (EAGER_GOOD + '\n[dependencies.anyhow]\nversion = "1"\n', "anyhow"),
        "按目标平台分开写": (EAGER_GOOD + "\n[target.'cfg(unix)'.dependencies]\ntoml = \"0.8\"\n", "toml"),
        "构建依赖": (EAGER_GOOD + '\n[build-dependencies]\ncc = "1"\n', "cc"),
        "改名藏起来": (
            EAGER_GOOD.replace(
                "thiserror.workspace = true", 'thiserror = { package = "serde", version = "1" }'
            ),
            "serde",
        ),
        "少了核心": (EAGER_GOOD.replace("dopeadapter-core.workspace = true\n", ""), "dopeadapter-core"),
        "少了 docc-kabi": (EAGER_GOOD.replace("docc-kabi.workspace = true\n", ""), "docc-kabi"),
        "少了 thiserror": (EAGER_GOOD.replace("thiserror.workspace = true\n", ""), "thiserror"),
    }
    for what, (manifest, culprit) in cases.items():
        assert manifest != EAGER_GOOD, what
        found = eager_dependency_problems(manifest)
        assert any(culprit in line for line in found), f"没抓住或没点名 {culprit}：{what}：{found}"
    # 开发依赖与注释里提到的名字不算。
    dev = '\n[dev-dependencies]\ndopeadapter-backend-fake = { path = "../backend-fake" }\n'
    assert eager_dependency_problems(EAGER_GOOD + dev) == []
    commented = EAGER_GOOD.replace(both, '# serde = "1"  不许加\n' + both)
    assert commented != EAGER_GOOD
    assert eager_dependency_problems(commented) == []


# docc-kabi（KABI 的正本）只经仓内副本进依赖图：副本是工作区成员、路径依赖，核心不碰私有 registry，
# macOS 离线照样编。钉的是三处：根的 [workspace.dependencies]、根的 [patch.calculet]（dort 经私有 registry
# 要的同名包也落到这份副本，不然依赖图里有两个同名同版本的包，类型对不上）都恰是指向副本的一行路径；
# 各 crate 要它只许写 `docc-kabi.workspace = true`，路径只在根上写一处。
# tools/vendor_kabi.py 管副本的内容，这里管「谁指向它」。
DOCC_KABI = "docc-kabi"
VENDORED_DOCC_KABI = "third_party/docc-kabi"
VENDORED_SPEC = f'{DOCC_KABI}={{path="{VENDORED_DOCC_KABI}"}}'  # 去掉空白之后的一行
DOCC_KABI_ROOT_TABLES = ("workspace.dependencies", "patch.calculet")


def _flat_lines(manifest: str):
    """清单里每个非空行：（所在的表头，去掉注释与空白的一行）。"""
    header = ""
    for raw in re.sub(r"#.*", "", manifest).splitlines():
        line = re.sub(r"\s", "", raw)
        if not line:
            continue
        if table := re.fullmatch(r"\[\[?([^\[\]]+)\]\]?", line):
            header = table[1]
        else:
            yield header, line


def docc_kabi_source_problems(manifests: dict[str, str]) -> list[str]:
    """docc-kabi 有没有绕开仓内副本，一条一句人话；空表示三处都对。

    manifests 是 {相对仓根的清单路径: 清单文本}，要含根清单与每个 crate 的。只读文本：折成几行的写法不查
    （行内表要写在一行里，同本文件别的守护），单独成表（`[workspace.dependencies.docc-kabi]`）、按目标平台分开写、
    开发依赖、构建依赖、`package = "docc-kabi"` 改名的各种写法都抓；注释里提到不算。
    """
    found: list[str] = []
    root = manifests.get("Cargo.toml", "")
    for table in DOCC_KABI_ROOT_TABLES:
        lines = [line for header, line in _flat_lines(root) if header == table and line.startswith(DOCC_KABI)]
        tabled = any(header == f"{table}.{DOCC_KABI}" for header, _ in _flat_lines(root))
        if tabled or lines != [VENDORED_SPEC]:
            shown = "单独成表" if tabled else (lines or "没有这一行")
            want = f'docc-kabi = {{ path = "{VENDORED_DOCC_KABI}" }}'
            found.append(f"Cargo.toml 的 [{table}] 里 docc-kabi 要恰好是一行 `{want}`，现在是 {shown}")
    for path, text in manifests.items():
        if path == "Cargo.toml":
            continue
        for header, line in _flat_lines(text):
            declared = header.endswith("dependencies") and re.match(rf"{DOCC_KABI}(=|\.)", line)
            tabled = "dependencies" in header and header.endswith(f".{DOCC_KABI}")
            if (declared and line != f"{DOCC_KABI}.workspace=true") or tabled:
                found.append(
                    f"{path} 的 [{header}] 里 docc-kabi 写成了 `{line}`："
                    "只许 `docc-kabi.workspace = true`，路径只在根清单写一处"
                )
        found += [
            f'{path} 的 [{kind}] 里 {name} 用 package = "{DOCC_KABI}" 改了名：改了名就核不出它指向哪里'
            for kind, name, package in declared_dependencies(text)
            if package == DOCC_KABI
        ]
    return found


def test_docc_kabi_reaches_the_dependency_graph_only_through_the_vendored_copy():
    manifests = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in _cargo_tomls()}
    found = docc_kabi_source_problems(manifests)
    assert not found, "docc-kabi 绕开了仓内副本：\n" + "\n".join(found)
    # 钉得住的前提：副本真的在、并且是工作区成员（成员清单另有一条钉死的）。
    assert (ROOT / VENDORED_DOCC_KABI / "Cargo.toml").is_file()
    assert any(DOCC_KABI in text for path, text in manifests.items() if path != "Cargo.toml"), (
        "没有任何 crate 依赖 docc-kabi：守护在查空气"
    )


def test_the_lock_has_exactly_one_docc_kabi_and_it_is_the_vendored_path_package():
    """依赖图里只有仓内副本那一个 docc-kabi：Cargo.lock 里恰有一项，且没有来源行（路径包）。

    清单的文本守护按行读，带引号的键（`"docc-kabi" = { path = "…" }`）与带引号的表名
    （`[dependencies."docc-kabi"]`）它认不出。真把依赖指到别处时锁会变：多出一个 docc-kabi
    （别处的路径包，版本不同才能与成员并存），或带上来源行（registry、git）。所以从锁上核，写法再怎么变也逃不掉。
    """
    entries = [
        block
        for block in _read("Cargo.lock").split("[[package]]")
        if re.search(rf'^name = "{DOCC_KABI}"$', block, re.MULTILINE)
    ]
    assert len(entries) == 1, (
        f"Cargo.lock 里有 {len(entries)} 个 docc-kabi：依赖图里只许有 {VENDORED_DOCC_KABI} 那一个\n"
        + "".join(entries)
    )
    assert not re.search(r"^source = ", entries[0], re.MULTILINE), (
        f"Cargo.lock 里的 docc-kabi 带来源行，不是 {VENDORED_DOCC_KABI} 那个路径包：{entries[0]}"
    )


def _docc_kabi_world() -> dict[str, str]:
    """一组合规的清单：根上两处都指向副本，eager 与假后端各用 `docc-kabi.workspace = true`。"""
    return {
        "Cargo.toml": (
            '[workspace]\nmembers = ["crates/eager", "third_party/docc-kabi"]\n\n'
            '[workspace.dependencies]\ndocc-kabi = { path = "third_party/docc-kabi" }\n\n'
            '[patch.calculet]\ndocc-kabi = { path = "third_party/docc-kabi" }\n'
        ),
        EAGER: EAGER_GOOD,
        "crates/backend-fake/Cargo.toml": "[dependencies]\ndocc-kabi.workspace = true\n",
    }


def test_the_docc_kabi_source_check_catches_every_way_of_pointing_elsewhere():
    world = _docc_kabi_world()
    assert docc_kabi_source_problems(world) == []
    spec = 'docc-kabi = { path = "third_party/docc-kabi" }'
    root = world["Cargo.toml"]
    head = root.split("[patch.calculet]")[0]  # 补丁表之前的全部
    fake = "crates/backend-fake/Cargo.toml"
    ok = world[fake]  # 合规的那份：只有 `[dependencies]` 与 `docc-kabi.workspace = true`
    cases = {  # {写法: (改哪个清单, 改成的全文)}
        "根的依赖表改成 registry 版本": ("Cargo.toml", root.replace(spec, 'docc-kabi = "=0.1.0"', 1)),
        "根的依赖表改成 registry 加版本": (
            "Cargo.toml",
            root.replace(spec, 'docc-kabi = { version = "=0.1.0", registry = "calculet" }', 1),
        ),
        "根的依赖表指到别处的路径": (
            "Cargo.toml",
            root.replace(spec, 'docc-kabi = { path = "../docc/crates/kabi" }', 1),
        ),
        "根的依赖表指到 git": (
            "Cargo.toml",
            root.replace(spec, 'docc-kabi = { git = "https://example.invalid/docc.git" }', 1),
        ),
        "根的依赖表没有这一行": ("Cargo.toml", root.replace(spec + "\n\n[patch", "\n[patch", 1)),
        "根的依赖表单独成表": (
            "Cargo.toml",
            root.replace(spec, '[workspace.dependencies.docc-kabi]\npath = "third_party/docc-kabi"', 1),
        ),
        "根的依赖表多写一个键": (
            "Cargo.toml",
            root.replace(spec, 'docc-kabi = { path = "third_party/docc-kabi", version = "=0.1.0" }', 1),
        ),
        "补丁表没有": ("Cargo.toml", head),
        "补丁表指到别处的路径": (
            "Cargo.toml",
            head + '[patch.calculet]\ndocc-kabi = { path = "../docc/crates/kabi" }\n',
        ),
        "补丁表改成 registry 版本": ("Cargo.toml", head + '[patch.calculet]\ndocc-kabi = "=0.1.0"\n'),
        "crate 自己写路径": (
            fake,
            f'[dependencies]\ndocc-kabi = {{ path = "../../{VENDORED_DOCC_KABI}" }}\n',
        ),
        "crate 自己写版本": (fake, '[dependencies]\ndocc-kabi = "=0.1.0"\n'),
        "crate 单独成表": (fake, "[dependencies.docc-kabi]\nworkspace = true\n"),
        "crate 的开发依赖写路径": (
            fake,
            f'{ok}\n[dev-dependencies]\ndocc-kabi = {{ path = "../../{VENDORED_DOCC_KABI}" }}\n',
        ),
        "crate 按目标平台分开写版本": (
            fake,
            f"{ok}\n[target.'cfg(unix)'.dependencies]\ndocc-kabi = \"=0.1.0\"\n",
        ),
        "crate 改名藏起来": (
            fake,
            f'{ok}kabi = {{ package = "docc-kabi", version = "=0.1.0" }}\n',
        ),
        "eager 自己写路径": (
            EAGER,
            EAGER_GOOD.replace(
                "docc-kabi.workspace = true", f'docc-kabi = {{ path = "../../{VENDORED_DOCC_KABI}" }}'
            ),
        ),
    }
    for what, (path, manifest) in cases.items():
        mutated = world | {path: manifest}
        assert mutated != world, what
        found = docc_kabi_source_problems(mutated)
        assert any(path in line for line in found), f"没抓住或没点名 {path}：{what}：{found}"
    # 注释里写的路径、别的依赖的路径不算。
    commented = world | {fake: '# docc-kabi = "=0.1.0"  不许写\n[dependencies]\ndocc-kabi.workspace = true\n'}
    assert docc_kabi_source_problems(commented) == []


UNGUARDED_ENABLERS = ("crates/backend-fake/Cargo.toml", EAGER)  # 开发依赖里许开 unguarded 的两家
UNGUARDED_KEY = re.compile(r"""^["']?unguarded["']?\s*=""")
UNGUARDED_MENTION = re.compile(r"""["'/]unguarded["']|^["']?unguarded["']?\s*=""")


def _table_kind(header: str) -> str:
    """表头属哪一类：`features`、`dev`（开发依赖）、`product`（别的依赖表）或 `other`。

    `product` 含构建依赖、按目标平台分开写的依赖表、`[workspace.dependencies]` 与单独成表的
    `[dependencies.名字]`。表名里引号括起来的部分（`cfg(…)` 之类）先抹掉再按点号切。
    """
    parts = re.sub(r"""\"[^\"]*\"|'[^']*'""", "Q", re.sub(r"\s", "", header)).split(".")
    if parts == ["features"]:
        return "features"
    for part in parts:
        if part in ("dev-dependencies", "dev_dependencies"):
            return "dev"
        if part in ("dependencies", "build-dependencies", "build_dependencies"):
            return "product"
    return "other"


def _unguarded_line_problems(path: str, header: str, line: str) -> list[str]:
    kind = _table_kind(header)
    if kind == "features" and UNGUARDED_KEY.match(line):
        return [] if path == EAGER else [f"{path} 在 [features] 里声明了 unguarded：只许 {EAGER} 声明"]
    if kind == "features":
        return [f"{path} 的 [features] 里有一行转发了 unguarded（{line}）：默认特性与别的特性都不许带上它"]
    if kind == "dev":
        if path in UNGUARDED_ENABLERS:
            return []
        return [f"{path} 的 [{header}] 里开了 unguarded：开发依赖里只有 backend-fake 与 eager 自己许开"]
    return [
        f"{path} 的 [{header}] 里提到了 unguarded（{line}）：产品依赖与别的表都不许碰它，没有关守卫的开关"
    ]


def unguarded_problems(manifests: dict[str, str]) -> list[str]:
    """`unguarded`（关守卫的特性）的声明与启用有没有越界，一条一句人话；空表示没有。

    manifests 是 {相对仓根的清单路径: 清单文本}，要含根清单与每个 crate 的。只读文本：行内表、折成几行、
    单独成表（`[dependencies.名字]`）、按目标平台分开写、构建依赖、`[workspace.dependencies]`、别的特性
    转发（`"某依赖/unguarded"`）各种写法都抓；注释里提到不算。eager 自己还要真声明了 `unguarded = []`。
    """
    found: list[str] = []
    for path, text in manifests.items():
        header = ""
        for raw in re.sub(r"#.*", "", text).splitlines():
            line = raw.strip()
            if table := re.fullmatch(r"\[\[?([^\[\]]+)\]\]?", line):
                header = table[1]
            elif UNGUARDED_MENTION.search(line):
                found += _unguarded_line_problems(path, header, line)
    eager = manifests.get(EAGER)
    if eager is None:
        found.append(f"没有 {EAGER}：unguarded 要由它声明")
    elif (declared := feature_table(eager).get("unguarded")) != "[]":
        found.append(f"{EAGER} 的 [features] 里要有 `unguarded = []`（默认关），现在是 {declared}")
    return found


def test_unguarded_feature_is_declared_only_by_eager():
    manifests = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in _cargo_tomls()}
    found = unguarded_problems(manifests)
    assert not found, "unguarded（关守卫的特性）越界了：\n" + "\n".join(found)


def _unguarded_world() -> dict[str, str]:
    """一组合规的清单：eager 声明 unguarded，backend-fake 在开发依赖里给 eager 开它，门面与根清单跟它无关。"""
    return {
        "Cargo.toml": '[workspace]\nmembers = ["crates/eager"]\n\n[workspace.dependencies]\nx = "1"\n',
        EAGER: EAGER_GOOD,
        "crates/backend-fake/Cargo.toml": (
            '[dependencies]\ndopeadapter-eager = { path = "../eager" }\n\n'
            '[dev-dependencies]\ndopeadapter-eager = { path = "../eager", features = ["unguarded"] }\n'
        ),
        "crates/py/Cargo.toml": (
            '[features]\ntest-hooks = []\n\n[dependencies]\ndopeadapter-eager = { path = "../eager" }\n'
        ),
    }


def test_the_unguarded_check_catches_every_way_of_turning_the_guard_off():
    world = _unguarded_world()
    assert unguarded_problems(world) == []
    py = "crates/py/Cargo.toml"
    enabling = 'dopeadapter-eager = { path = "../eager", features = ["unguarded"] }'
    cases = {  # {写法: (改哪个清单, 改成的全文)}
        "门面的产品依赖开它（行内表）": (py, f"[dependencies]\n{enabling}\n"),
        "单独成表": (py, '[dependencies.dopeadapter-eager]\npath = "../eager"\nfeatures = ["unguarded"]\n'),
        "折成几行": (
            py,
            '[dependencies]\ndopeadapter-eager = { path = "../eager",\n'
            '  features = [\n    "unguarded",\n  ] }\n',
        ),
        "按目标平台分开写": (py, f"[target.'cfg(unix)'.dependencies]\n{enabling}\n"),
        "构建依赖": (py, f"[build-dependencies]\n{enabling}\n"),
        "门面的开发依赖开它": (py, f"[dev-dependencies]\n{enabling}\n"),
        "门面的特性转发它": (py, '[features]\nforward = ["dopeadapter-eager/unguarded"]\n'),
        "门面另声明同名特性": (py, "[features]\nunguarded = []\n"),
        "同名特性写成带引号的键": (py, '[features]\n"unguarded" = []\n'),
        "根清单的 workspace.dependencies 开它": ("Cargo.toml", f"[workspace.dependencies]\n{enabling}\n"),
        "eager 的默认特性里带上它": (
            EAGER,
            EAGER_GOOD.replace("unguarded = []", 'default = ["unguarded"]\nunguarded = []'),
        ),
        "eager 的默认特性经别的特性带上它": (
            EAGER,
            EAGER_GOOD.replace(
                "unguarded = []", 'default = ["testing"]\ntesting = ["unguarded"]\nunguarded = []'
            ),
        ),
        "eager 不再声明它": (EAGER, EAGER_GOOD.replace("unguarded = []\n", "")),
        "eager 把它声明成转发别的特性": (
            EAGER,
            EAGER_GOOD.replace("unguarded = []", 'unguarded = ["dopeadapter-core/x"]'),
        ),
    }
    for what, (path, manifest) in cases.items():
        mutated = world | {path: manifest}
        assert mutated != world, what
        found = unguarded_problems(mutated)
        assert any(path in line for line in found), f"没抓住或没点名 {path}：{what}：{found}"
    assert unguarded_problems({k: v for k, v in world.items() if k != EAGER}), "没抓住：没有 eager 的清单"
    # eager 自己在开发依赖里开它、注释里提到它，都不算。
    own = EAGER_GOOD + '\n[dev-dependencies]\ndopeadapter-eager = { path = ".", features = ["unguarded"] }\n'
    assert unguarded_problems(world | {EAGER: own}) == []
    commented = (
        '# features = ["unguarded"] 不许开\n[dependencies]\n'
        'dopeadapter-eager = { path = "../eager" }  # 不带 "unguarded"\n'
    )
    assert unguarded_problems(world | {py: commented}) == []


def lib_table_problems(manifest: str) -> list[str]:
    """清单的 `[lib]` 表有没有把 Rust 测试目标关掉，一条一句人话；空表示两个开关都关了。

    要有 `test = false` 与 `doctest = false`。只看 `[lib]` 表本身（写在别的表里不算），去掉注释；
    等号两边的空白不论。
    """
    code = re.sub(r"#.*", "", manifest)
    table = re.search(r"^\[lib\][ \t]*\n(.*?)(?=^\[|\Z)", code, re.DOTALL | re.MULTILINE)
    if table is None:
        return ["没有 [lib] 表"]
    return [
        f"[lib] 里没有 `{key} = false`"
        for key in ("test", "doctest")
        if not re.search(rf"^[ \t]*{key}[ \t]*=[ \t]*false[ \t]*$", table[1], re.MULTILINE)
    ]


def test_eager_dlpack_lib_has_no_rust_tests():
    # 依赖 pyo3 的 rlib 在没有共享 libpython 的 Linux 上，`cargo test --workspace` 链接测试可执行文件
    # 那一步会失败；行为靠 Python 一侧的 tests/rt 经扩展来测，与 crates/py 一样。
    found = lib_table_problems(_read(EAGER_DLPACK))
    assert not found, f"{EAGER_DLPACK}：\n" + "\n".join(found)


def test_the_lib_check_catches_a_lib_table_that_still_has_rust_tests():
    good = '[package]\nname = "x"\n\n[lib]\ntest = false\ndoctest = false\n\n[dependencies]\n'
    assert lib_table_problems(good) == []
    assert lib_table_problems("[lib]\ntest=false\ndoctest   =   false  # 为什么\n") == []
    cases = {
        "没有 [lib] 表": '[package]\nname = "x"\n',
        "test 是 true": "[lib]\ntest = true\ndoctest = false\n",
        "doctest 是 true": "[lib]\ntest = false\ndoctest = true\n",
        "只写了 test": "[lib]\ntest = false\n",
        "只写了 doctest": "[lib]\ndoctest = false\n",
        "写在别的表里": '[lib]\nname = "x"\n\n[package]\ntest = false\ndoctest = false\n',
        "只写在注释里": "[lib]\n# test = false\n# doctest = false\n",
    }
    for what, manifest in cases.items():
        assert lib_table_problems(manifest), f"没抓住：{what}"


# 逐算子设备层新加的 crate：全进程放 DLPack capsule 里 unsafe 的只有 eager-dlpack（capsule 的所有权随它
# 交出，pyo3 的安全 capsule 接口会在 capsule 析构时二次释放），放 C 接口里 unsafe 的只有 eager-capi
# （入口收 C 的裸指针）。门面 crates/py 的零手写 unsafe 另有守护
# （test_the_facade_crate_has_no_handwritten_unsafe），不在这里重复：函数表装进 PyCapsule 走 pyo3 的安全
# 接口，所以门面里仍没有 unsafe。
NEW_CRATES = ("eager", "eager-dlpack", "eager-capi")
UNSAFE_CRATES = ("eager-dlpack", "eager-capi")


def test_no_unsafe_outside_the_two_unsafe_crates_among_the_new_crates():
    # 新 crate 里除 eager-dlpack 与 eager-capi 之外，所有 Rust 源码（tests/、build.rs 也算）都不许有 unsafe。
    for crate in NEW_CRATES:
        sources = sorted((ROOT / "crates" / crate).rglob("*.rs"))
        assert sources, f"crates/{crate} 下没有源文件"
        if crate in UNSAFE_CRATES:
            continue
        for path in sources:
            allowed = ", ".join(f"crates/{c}" for c in UNSAFE_CRATES)
            assert not uses_unsafe(path.read_text(encoding="utf-8")), (
                f"{path.relative_to(ROOT)} 里有 unsafe（新 crate 里只有 {allowed} 许放）"
            )


SAFETY_COMMENT = re.compile(r"//[ \t]*SAFETY:")
# 一处 unsafe：`unsafe` 这个词，除去函数指针类型里的那种（`unsafe fn(`、`unsafe extern "C" fn(`：后面紧跟
# `(`、没有名字）。骨架里字符串的内容已被抹成空格，所以 ABI 字符串写成什么都认。
UNSAFE_SITE = re.compile(r'\bunsafe\b(?!\s+(?:extern\s+"[^"]*"\s+)?fn\s*\()')


def unsafe_without_safety(source: str) -> tuple[int, list[int]]:
    """`unsafe` 出现在几行里、其中哪几行的前一行没有 `// SAFETY:` 说明：返回 (出现的行数, 没有说明的行号)。

    「前一行有说明」是这样读的：紧挨着这一行的上面，先跳过属性行（`#[…]`），再有一段连续的 `//` 注释行
    （含 `///`），这一段里有一行以 `// SAFETY:` 开头（恰好两个斜杠、大写、带冒号）。写在行尾、隔着空行、
    隔着别的代码、写成块注释，都不算；一条说明只管紧跟着的那一行，不管后面的第二处。注释与字符串里提到的
    `unsafe` 不算出现；函数指针**类型**里的 `unsafe`（`unsafe extern "C" fn(…)`，后面紧跟 `(`、没有函数名）
    不是一处不安全的操作，只是类型的写法，同样不算——函数的**定义**（`unsafe extern "C" fn 名字(…)`）照算。
    """
    _, skeleton = blank_rust(source)
    # 按 "\n" 切，与 line_of 数行的口径一致：str.splitlines() 还把 VT、FF、NEL、U+2028 一类字符当换行，
    # 前面任何一行里混进一个，这里的下标就与 line_of 给的行号对不上，「前一行」取偏。
    lines = source.split("\n")
    sites = sorted({line_of(skeleton, found.start()) for found in re.finditer(UNSAFE_SITE, skeleton)})
    missing = []
    for number in sites:
        above = number - 2  # 上一行的下标（行号从 1 起）
        while above >= 0 and lines[above].strip().startswith("#["):
            above -= 1
        block = []
        while above >= 0 and lines[above].strip().startswith("//"):
            block.append(lines[above].strip())
            above -= 1
        if not any(SAFETY_COMMENT.match(line) for line in block):
            missing.append(number)
    return len(sites), missing


def test_the_unsafe_safety_check_catches_every_way_of_leaving_it_out():
    good = {
        "一条说明": "// SAFETY: 为什么\nunsafe { g() }\n",
        "说明写了好几行": "// SAFETY: 为什么\n//   接着写\nunsafe { g() }\n",
        "说明在属性行上面": '// SAFETY: 为什么\n#[unsafe(no_mangle)]\nextern "C" fn f() {}\n',
        "文档注释夹在说明上面": '/// 文档\n// SAFETY: 为什么\nunsafe extern "C" fn f() {}\n',
        "绑定": "// SAFETY: 为什么\nlet x = unsafe { g() };\n",
        "每处各一条": "// SAFETY: 一\nunsafe { a() };\n// SAFETY: 二\nunsafe { b() };\n",
        # 行号数的是 "\n"（line_of），切行也要是 "\n"：str.splitlines() 还把 \x0c 一类字符当换行，更早的一行里
        # 混进一个，后面所有行的下标都偏一位，「前一行」取错，这里就误报缺说明。
        "更早的注释里有 \\x0c": (
            "// 分页符 \x0c 在更早的注释里\nlet a = 1;\n// SAFETY: 紧贴\nunsafe { g() }\n"
        ),
    }
    for what, source in good.items():
        assert unsafe_without_safety(source) == (source.count("unsafe"), []), what
    # 注释与字符串里提到 unsafe 不算出现：一处也没有，就没有什么要说明的。
    assert unsafe_without_safety('// unsafe 的说明\nlet s = "unsafe";\n/* unsafe */\n') == (0, [])
    # 函数指针类型里的 unsafe 只是类型的写法，不是不安全的操作：不算出现（写成几种样子都一样）。
    for pointer_type in (
        'type F = unsafe extern "C" fn(u64) -> u32;\n',
        "type F = unsafe fn();\n",
        'struct S { f: Option<unsafe extern "C" fn(*mut u8)> }\n',
        'let _: unsafe  extern   "system"  fn (u8) = g;\n',
    ):
        assert unsafe_without_safety(pointer_type) == (0, []), pointer_type
    # 函数的定义、块、impl、属性里的 unsafe 照算：函数指针类型的豁免不能把它们放过去。
    for definition in (
        'unsafe extern "C" fn name(x: u8) {}\n',
        "unsafe fn name() {}\n",
        'pub(crate) unsafe extern "C" fn name() {}\n',
        "unsafe impl Send for T {}\n",
        "let a = unsafe { g() };\n",
        '#[unsafe(no_mangle)]\npub extern "C" fn f() {}\n',
    ):
        assert unsafe_without_safety(definition)[0] == 1, definition
        assert unsafe_without_safety(definition)[1], f"定义没有说明却没被抓住：{definition}"
    bad = {
        "一条说明也没有": "fn f() { unsafe { g() } }\n",
        "注释里没有 SAFETY": "// 这里很安全\nunsafe { g() }\n",
        "小写的 safety": "// safety: 为什么\nunsafe { g() }\n",
        "没带冒号": "// SAFETY 为什么\nunsafe { g() }\n",
        "三个斜杠的文档注释当说明": "/// SAFETY: 为什么\nunsafe { g() }\n",
        "块注释当说明": "/* SAFETY: 为什么 */\nunsafe { g() }\n",
        "隔着空行": "// SAFETY: 为什么\n\nunsafe { g() }\n",
        "隔着代码": "// SAFETY: 为什么\nlet a = 1;\nunsafe { g() }\n",
        "写在行尾": "unsafe { g() } // SAFETY: 为什么\n",
        "一条说明管了两处": "// SAFETY: 为什么\nunsafe { a() };\nunsafe { b() };\n",
        "说明在 unsafe 下面": "unsafe { g() }\n// SAFETY: 为什么\n",
        "前面的注释里有 U+2028，说明隔着一行代码": (
            "// 分隔符 \u2028 在注释里\n// SAFETY: 只管紧挨着的下一行\nlet a = 1;\nunsafe { g() }\n"
        ),
    }
    for what, source in bad.items():
        sites, missing = unsafe_without_safety(source)
        assert sites > 0 and missing, f"没抓住：{what}"
    # 行号口径：str.splitlines() 认作换行的字符（VT、FF、FS、GS、RS、NEL、U+2028、U+2029、单独的 CR），
    # 混进任何一行都不能让守护的行下标与 line_of 对不上。两个方向各一个例子：
    # 说明隔着一行代码，要报第 4 行缺；说明紧贴，要放过。
    for separator in ("\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029", "\r"):
        gap = f"// 注释里有 {separator} 这个字符\n// SAFETY: 说明\nlet a = 1;\nunsafe {{ g() }}\n"
        assert unsafe_without_safety(gap) == (1, [4]), f"漏报：{separator!r}"
        tight = f"// 注释里有 {separator} 这个字符\nlet a = 1;\n// SAFETY: 说明\nunsafe {{ g() }}\n"
        assert unsafe_without_safety(tight) == (1, []), f"误报：{separator!r}"


@pytest.mark.parametrize("crate", UNSAFE_CRATES)
def test_every_unsafe_in_the_unsafe_crates_has_a_safety_comment(crate):
    sources = sorted((ROOT / "crates" / crate).rglob("*.rs"))
    assert sources, f"crates/{crate} 下没有源文件"
    total, problems = 0, []
    for path in sources:
        sites, missing = unsafe_without_safety(path.read_text(encoding="utf-8"))
        total += sites
        problems += [
            f"{path.relative_to(ROOT)}:{number}：这一行的 unsafe 前一行要有 `// SAFETY:` 说明不变量"
            for number in missing
        ]
    # 这个 crate 就是为放 unsafe 建的：一处也没有，说明守护在查空气（改名、挪走、整个删了都会这样）。
    assert total, f"crates/{crate} 里一个 unsafe 也没有：这条守护什么也没查"
    assert not problems, "\n".join(problems)


# ─────────────── 逐算子设备层：守卫的开关只在 unguarded 特性后面，没有第二处能改它 ───────────────
# 守卫是设备层的一部分，产品代码里没有关它的开关。关它的函数 `Device::set_guard` 与存开关的字段
# `guard_off` 都在 `#[cfg(feature = "unguarded")]` 后面：产品构建里它们根本不存在，只有开着这个特性的
# 测试够得着：本 crate 自己的测试（它的开发依赖给自己开着特性），或哪天在开发依赖里给 eager 开了特性的
# backend-fake（开发依赖里许开的只有这两家，见上面的清单守护）。这里扫 `crates/eager/src` 的非测试源码，
# 钉六件事：
#   - `fn set_guard` 恰好一个，前一行是那条 cfg；
#   - 存开关的字段的声明与初始化前一行也是那条 cfg；
#   - 这个字段只在 `set_guard` 里被写：其余的出现只能是声明、初始化、读（`.load(`）；
#   - 读开关的 `guard_is_off` 的定义与调用，前一行也是那条 cfg（产品配置在 make check 里没有谁单独编：
#     工作区的检查把特性合并开着，调用点漏了 cfg 要等到产品构建才会发现）；
#   - 产品代码里没有任何地方提到 `set_guard`，只有它自己的定义；
#   - 设备层的非测试源码里不读环境变量（`std::env`、`env::var`、`option_env!`、`env!(`）：守卫没有环境开关，
#     配置都经 `Config` 显式给。
# 注释与字符串里的字样不算，`#[cfg(test)]` 的测试模块不算产品代码。

EAGER_SRC = "crates/eager/src"
GUARD_CFG = '#[cfg(feature = "unguarded")]'
GUARD_FLAG = "guard_off"
TEST_MODULE = re.compile(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?mod\s+\w+\s*([{;])")


def blank_rust(text: str) -> tuple[str, str]:
    """返回两份与原文等长的文本：一份抹掉注释，一份再抹掉字符串与字符字面量的内容（换行与引号保留）。

    等长，所以在一份里找到的位置在另一份里是同一个位置。注释先于字符串判断，字符串里的 `//` 不是注释。
    """
    code, skeleton = list(text), list(text)
    size = len(text)

    def blank(buffers: tuple[list[str], ...], start: int, end: int) -> None:
        for buffer in buffers:
            for k in range(start, end):
                if buffer[k] != "\n":
                    buffer[k] = " "

    i = 0
    while i < size:
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = size if end == -1 else end
            blank((code, skeleton), i, end)
            i = end
        elif text.startswith("/*", i):
            depth, end = 1, i + 2
            while end < size and depth:
                if text.startswith("/*", end):
                    depth, end = depth + 1, end + 2
                elif text.startswith("*/", end):
                    depth, end = depth - 1, end + 2
                else:
                    end += 1
            blank((code, skeleton), i, end)
            i = end
        elif raw := re.match(r'b?r(#*)"', text[i : i + 80]):
            close = '"' + raw[1]
            end = text.find(close, i + raw.end())
            end = size if end == -1 else end + len(close)
            blank((skeleton,), i + raw.end(), end - len(close))
            i = end
        elif text[i] == '"':
            end = i + 1
            while end < size and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            blank((skeleton,), i + 1, end)
            i = end + 1
        elif text[i] == "'":
            if text[i + 1 : i + 2] == "\\":
                end = text.find("'", i + 3)
                end = size if end == -1 else end
                blank((skeleton,), i + 1, end)
                i = end + 1
            elif text[i + 2 : i + 3] == "'":
                blank((skeleton,), i + 1, i + 2)
                i += 3
            else:  # 生命周期，不是字符字面量
                i += 1
        else:
            i += 1
    return "".join(code), "".join(skeleton)


def matching_brace(skeleton: str, open_at: int) -> int:
    """`open_at` 处是 `{`，返回与它配对的 `}` 的位置；配不上返回文本末尾。"""
    depth = 0
    for k in range(open_at, len(skeleton)):
        if skeleton[k] == "{":
            depth += 1
        elif skeleton[k] == "}":
            depth -= 1
            if depth == 0:
                return k
    return len(skeleton)


def non_test_views(text: str) -> tuple[str, str]:
    """`blank_rust` 的两份文本，再把 `#[cfg(test)]` 的测试模块整个抹掉。"""
    code, skeleton = blank_rust(text)
    while found := TEST_MODULE.search(skeleton):
        end = found.end() if found[1] == ";" else matching_brace(skeleton, found.end() - 1) + 1
        blanks = " " * (end - found.start())
        code = code[: found.start()] + blanks + code[end:]
        skeleton = skeleton[: found.start()] + blanks + skeleton[end:]
    return code, skeleton


def previous_line(code: str, at: int) -> str:
    """`at` 所在行之前、第一条非空行（去掉首尾空白）。文档与注释已被抹掉，所以它们不算。"""
    for line in reversed(code[:at].rsplit("\n", 1)[0].splitlines()):
        if line.strip():
            return line.strip()
    return ""


def line_of(text: str, at: int) -> int:
    return text.count("\n", 0, at) + 1


def set_guard_problems(sources: dict[str, str]) -> list[str]:
    """守卫的开关有没有越界，一条一句人话；空表示没有。

    sources 是 {路径: 源码}，只看非测试代码。`set_guard` 恰好一个（没有就是改了名，这条守护成了摆设），
    它与存开关的字段都要在 cfg 后面，字段只在 `set_guard` 里被写，别处不许提到 `set_guard`。
    """
    found: list[str] = []
    views = {path: non_test_views(text) for path, text in sources.items()}

    defs = [
        (path, m.start())
        for path, (_, skeleton) in views.items()
        for m in re.finditer(r"\bfn\s+set_guard\b", skeleton)
    ]
    if len(defs) != 1:
        found.append(
            f"非测试源码里有 {len(defs)} 个 fn set_guard，要恰好一个（没有就是改了名，这条守护成了摆设）"
        )
    body = None  # (路径, 函数体的起, 止)
    for path, at in defs:
        code, skeleton = views[path]
        if previous_line(code, at) != GUARD_CFG:
            found.append(f"{path}:{line_of(code, at)}：fn set_guard 的前一行要是 {GUARD_CFG}")
        open_at = skeleton.find("{", at)
        body = (path, open_at, matching_brace(skeleton, open_at))

    flag = rf"\b{GUARD_FLAG}\b"
    declared = [
        (path, m.start())
        for path, (_, skeleton) in views.items()
        for m in re.finditer(rf"{flag}\s*:\s*AtomicBool\s*,", skeleton)
    ]
    if len(declared) != 1:
        found.append(f"非测试源码里存守卫开关的字段 {GUARD_FLAG} 声明了 {len(declared)} 次，要恰好一次")
    for path, (code, skeleton) in views.items():
        for m in re.finditer(flag, skeleton):
            where = f"{path}:{line_of(skeleton, m.start())}"
            tail = skeleton[m.end() :]
            if re.match(r"\s*:\s*AtomicBool\s*,", tail) or re.match(r"\s*:\s*AtomicBool::new\(", tail):
                if previous_line(code, m.start()) != GUARD_CFG:
                    found.append(f"{where}：{GUARD_FLAG} 的声明与初始化前一行要是 {GUARD_CFG}")
            elif re.match(r"\s*\.load\(", tail):
                continue  # 读
            elif body and body[0] == path and body[1] < m.start() < body[2]:
                continue  # 在 set_guard 里
            else:
                found.append(
                    f"{where}：{GUARD_FLAG} 在 set_guard 之外被用到："
                    "只许声明、初始化、读，写只许在 set_guard 里"
                )
    for path, (code, skeleton) in views.items():
        for m in re.finditer(r"\bguard_is_off\b", skeleton):
            if previous_line(code, m.start()) != GUARD_CFG:
                found.append(
                    f"{path}:{line_of(skeleton, m.start())}：guard_is_off（读开关）的定义与调用"
                    f"前一行要是 {GUARD_CFG}"
                )
    for path, (_, skeleton) in views.items():
        for m in re.finditer(r"\bfn\s+set_guard\b|\bset_guard\b", skeleton):
            if not m[0].startswith("fn"):
                found.append(
                    f"{path}:{line_of(skeleton, m.start())}：产品代码里提到了 set_guard，"
                    "只有它自己的定义许出现"
                )
    # 守卫没有环境开关：设备层的非测试源码里不读环境变量（配置都经 Config 显式给）。
    for path, (_, skeleton) in views.items():
        env_read = r"\bstd::env\b|\bstd::\{[^;]*\benv\b|\benv::var(?:_os)?\b|\boption_env!|\benv!\s*\("
        for m in re.finditer(env_read, skeleton):
            found.append(
                f"{path}:{line_of(skeleton, m.start())}：设备层的非测试源码里读了环境变量，守卫不许有环境开关"
            )
    return found


def test_set_guard_is_cfg_gated_and_is_the_only_writer_of_the_guard_flag():
    sources = {
        path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted((ROOT / EAGER_SRC).rglob("*.rs"))
        if "tests" not in path.relative_to(ROOT / EAGER_SRC).parts and path.name != "tests.rs"
    }
    assert sources, f"{EAGER_SRC} 下没有源文件"
    found = set_guard_problems(sources)
    assert not found, "守卫的开关越界了：\n" + "\n".join(found)


def env_read_problems(source: str) -> list[str]:
    """一份假的非测试源码里，读环境变量那一条守护报了哪几处。"""
    found = set_guard_problems({f"{EAGER_SRC}/x.rs": source})
    return [line for line in found if "读了环境变量" in line]


def test_the_env_read_check_catches_every_way_of_reading_the_environment():
    for bad in (
        'fn a() { let _ = std::env::var("X"); }\n',
        "use std::env;\n",
        "use std::{env, fmt};\n",
        "use std::{collections::{BTreeMap, HashMap}, env, fmt};\n",
        'fn a() { let _ = env::var_os("X"); }\n',
        'const X: Option<&str> = option_env!("X");\n',
        'const X: &str = env!("X");\n',
        'const X: &str = env!  ("X");\n',
    ):
        assert env_read_problems(bad), bad
    for good in (
        '// std::env::var("X") env!("X")\nfn a() {}\n',
        "/// 读 std::env::var 与 env::var_os\nfn a() {}\n",
        'fn a() { let _ = "std::env::var env::var option_env! env!("; }\n',
        'fn a() { let _ = r#"std::env::var"#; }\n',
        '#[cfg(test)]\nmod tests {\n    fn t() { let _ = std::env::var("X"); }\n}\n',
        "fn a() { my_env!(1); }\n",
        # 分组导入那一支只在同一条 use 语句里找：分号之后的 env（这里是个函数名）不算。
        "use std::{fmt, io};\nfn env() {}\n",
    ):
        assert not env_read_problems(good), good
