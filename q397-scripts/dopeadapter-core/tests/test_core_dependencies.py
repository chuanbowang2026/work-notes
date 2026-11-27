"""核心 crate 只依赖 thiserror：靠测试守，不靠自觉。

项目约定「中立核心除 thiserror 外没有别的依赖，要加先问
负责人」：核心不依赖任何后端、推理框架，也不依赖私有 registry，所以在 macOS 上不联网也编得过、测得了。
这条以前只有文字，往 `crates/core/Cargo.toml` 的 `[dependencies]` 里多写一行，没有任何东西会红。

守的是 `crates/core/Cargo.toml` 里**核心自己用的依赖**：`[dependencies]`、`[build-dependencies]`，以及它们
按目标平台分开写的 `[target.'cfg(…)'.dependencies]` 一类；名字只许是 thiserror。`[dev-dependencies]` 不算
（它们只对核心自己的测试成立，不进核心的依赖）；注释里提到的名字不算。依赖的几种写法都认：`名字 = …`、点号键
（`名字.workspace = true`）、行内表（可以折成几行）、`[dependencies.名字]` 单独成表；用 `package = "…"`
改名也要抓（改了名，写在左边的名字就不是真正的包了）。

为什么手写解析、不用 `tomllib`：本仓的 Python 下界是 3.10，标准库的 `tomllib` 到 3.11 才有，另装一个
TOML 库是新增依赖（要先问负责人）。清单里这几种写法有限，手写的解析配着下面逐种写法的用例，红得起来就行。

只读清单文本，不依赖编好的扩展，也不联网。
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE_MANIFEST = ROOT / "crates" / "core" / "Cargo.toml"

# 核心许依赖的 crate：只有这一个。
ALLOWED = frozenset({"thiserror"})

# 依赖表的种类：cargo 也认带下划线的旧写法（dev_dependencies、build_dependencies），归一成短横线再比。
KINDS = ("dependencies", "build-dependencies", "dev-dependencies")
# 不算核心依赖的种类：开发依赖只对核心自己的测试成立。
IGNORED_KINDS = frozenset({"dev-dependencies"})

HEADER = re.compile(
    r"""^\[\s*
        (?:target\s*\.\s*(?P<target>.+?)\s*\.\s*)?          # 按目标平台分开写：target.'cfg(…)'.
        (?P<kind>dependencies|build[-_]dependencies|dev[-_]dependencies)
        (?:\s*\.\s*(?P<name>"[^"]+"|'[^']+'|[A-Za-z0-9_-]+))?   # 单独成表：[dependencies.名字]
        \s*\]$""",
    re.VERBOSE,
)
KEY = re.compile(r"""^(?P<name>"[^"]+"|'[^']+'|[A-Za-z0-9_-]+)\s*(?P<rest>[.=].*)$""")
PACKAGE = re.compile(r"""(?:^|[\s{,.])package\s*=\s*(?P<value>"[^"]*"|'[^']*')""")


def _code(line: str) -> str:
    """去掉行尾注释：`#` 之后的不要，引号里的 `#` 不算注释。"""
    quote = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
        elif quote:
            if quote == '"' and char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#":
            return line[:index]
    return line


def _depth_change(text: str) -> int:
    """这段文本里括号（方括号与花括号）净多开了几层：引号里的括号不算。折成几行的行内表与数组靠它认出续行。"""
    depth = 0
    quote = None
    escaped = False
    for char in text:
        if escaped:
            escaped = False
        elif quote:
            if quote == '"' and char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
    return depth


def _unquote(name: str) -> str:
    return name[1:-1] if len(name) >= 2 and name[0] == name[-1] and name[0] in "\"'" else name


def declared_dependencies(manifest: str) -> list[tuple[str, str, str | None]]:
    """清单里声明的依赖：[(种类, 左边写的名字, package 改成的真名或 None)]，种类取 KINDS 里的写法。

    只认依赖表里的内容：`[dependencies]` 一类里每个顶层的键是一个依赖，`[dependencies.名字]` 单独成表的是
    一个依赖；折成几行的行内表与数组里的续行不是新的依赖（靠括号的层数认出来）。别的表（`[package]`、
    `[lints]` ……）里的键一概不看。
    """
    found: list[tuple[str, str, str | None]] = []
    kind: str | None = None  # 当前表是不是依赖表、什么种类
    table_name: str | None = None  # 当前表是 [dependencies.名字] 时，那个名字
    table_package: str | None = None
    depth = 0
    for raw in manifest.splitlines():
        line = _code(raw).strip()
        if not line:
            continue
        if depth == 0 and line.startswith("["):
            if kind is not None and table_name is not None:
                found.append((kind, table_name, table_package))
            header = HEADER.match(line)
            kind = header["kind"].replace("_", "-") if header else None
            table_name = _unquote(header["name"]) if header and header["name"] else None
            table_package = None
            continue
        if kind is None:
            continue
        if table_name is not None:
            # [dependencies.名字] 里的键是这个依赖的属性；只有 package 要看。
            if depth == 0 and (renamed := PACKAGE.search(line)):
                table_package = _unquote(renamed["value"])
        elif depth == 0 and (key := KEY.match(line)):
            renamed = PACKAGE.search(key["rest"]) if "package" in key["rest"] else None
            found.append((kind, _unquote(key["name"]), _unquote(renamed["value"]) if renamed else None))
        depth += _depth_change(line)
    if kind is not None and table_name is not None:
        found.append((kind, table_name, table_package))
    return found


def core_dependency_problems(manifest: str) -> list[str]:
    """核心的清单里不该有的依赖，一条一句人话。空表示只依赖 thiserror。"""
    problems: list[str] = []
    counted = [
        (kind, name, package)
        for kind, name, package in declared_dependencies(manifest)
        if kind not in IGNORED_KINDS
    ]
    for kind, name, package in counted:
        if package is not None:
            problems.append(
                f'[{kind}] 里的 {name} 用 package = "{package}" 改了名：核心的依赖不许改名，'
                "改了名这里就核不出真正的包是谁"
            )
        elif name not in ALLOWED:
            problems.append(f"[{kind}] 里有 {name}：核心只许依赖 {sorted(ALLOWED)}，要加先问负责人")
    if not any(name in ALLOWED and package is None for _, name, package in counted):
        problems.append(
            "没在核心的依赖里读到 thiserror：要么核心不再用它（那就改这里的 ALLOWED），要么解析空转了，"
            f"读到的是 {[name for _, name, _ in counted]}"
        )
    return problems


def test_the_core_crate_depends_on_nothing_but_thiserror():
    found = core_dependency_problems(CORE_MANIFEST.read_text(encoding="utf-8"))
    assert not found, "crates/core/Cargo.toml 的依赖破了「核心只依赖 thiserror」：\n" + "\n".join(found)


GOOD = """\
[package]
name = "dopeadapter-core"

[dependencies]
thiserror.workspace = true

[lints]
workspace = true
"""


def test_the_check_really_reads_thiserror_out_of_the_real_manifest():
    # 解析本身不能悄悄空转：真清单里读得到 thiserror，种类是 dependencies。开发依赖等别的条目怎么变都不碍事
    # （它们不算核心的依赖）：这里不数条数，只认 thiserror 在。
    assert ("dependencies", "thiserror", None) in declared_dependencies(
        CORE_MANIFEST.read_text(encoding="utf-8")
    )
    assert declared_dependencies(GOOD) == [("dependencies", "thiserror", None)]
    assert core_dependency_problems(GOOD) == []


def test_the_check_sees_every_way_of_declaring_a_dependency_the_core_must_not_have():
    # 每一种写法都要红，而且红在点名那个依赖上：只测标准写法的守护，换个等价写法就放过去了。
    cases = {
        "[dependencies] 里多一行字符串版本": GOOD.replace(
            "thiserror.workspace = true", 'thiserror.workspace = true\nlibc = "0.2"'
        ),
        "点号键写法": GOOD.replace(
            "thiserror.workspace = true", "thiserror.workspace = true\nlibc.workspace = true"
        ),
        "行内表": GOOD.replace(
            "thiserror.workspace = true",
            'thiserror.workspace = true\nlibc = { version = "0.2", default-features = false }',
        ),
        "路径依赖（后端）": GOOD.replace(
            "thiserror.workspace = true",
            'thiserror.workspace = true\ndopeadapter-backend-fake = { path = "../backend-fake" }',
        ),
        "名字带引号": GOOD.replace(
            "thiserror.workspace = true", 'thiserror.workspace = true\n"libc" = "0.2"'
        ),
        "行内表折成几行": GOOD.replace(
            "thiserror.workspace = true",
            'thiserror.workspace = true\nlibc = { version = "0.2",\n        features = ["std"] }',
        ),
        "数组折成几行的特性": GOOD.replace(
            "thiserror.workspace = true",
            'thiserror.workspace = true\nlibc = { version = "0.2", features = [\n  "std",\n  "extra",\n] }',
        ),
        "单独成表": GOOD + '\n[dependencies.libc]\nversion = "0.2"\n',
        "单独成表、名字带引号": GOOD + '\n[dependencies."libc"]\nversion = "0.2"\n',
        "按目标平台分开写": GOOD + '\n[target.\'cfg(target_os = "linux")\'.dependencies]\nlibc = "0.2"\n',
        "按目标平台、单独成表": GOOD + "\n[target.'cfg(unix)'.dependencies.libc]\nversion = \"0.2\"\n",
        "目标三元组": GOOD + '\n[target.x86_64-unknown-linux-gnu.dependencies]\nlibc = "0.2"\n',
        "构建依赖": GOOD + '\n[build-dependencies]\ncc = "1"\n',
        "构建依赖的下划线旧写法": GOOD + '\n[build_dependencies]\ncc = "1"\n',
        "构建依赖单独成表": GOOD + '\n[build-dependencies.cc]\nversion = "1"\n',
        "thiserror 之外还把 thiserror 的一个特性依赖写成别的包": GOOD.replace(
            "thiserror.workspace = true",
            'thiserror.workspace = true\nserde = { version = "1", optional = true }',
        ),
    }
    for what, manifest in cases.items():
        assert manifest != GOOD, what
        found = core_dependency_problems(manifest)
        assert found, f"没抓住：{what}"
        names = ("libc", "cc", "serde", "dopeadapter-backend-fake")
        assert any(name in line for line in found for name in names), (
            f"{what}：红了，但没点名那个依赖：{found}"
        )


def test_the_check_catches_a_dependency_renamed_to_hide_what_it_really_is():
    # 左边写的是 thiserror，package 指的却是别的包：名字对得上、真身不是。反过来也一样。
    cases = {
        "thiserror 其实是别的包（行内表）": GOOD.replace(
            "thiserror.workspace = true", 'thiserror = { package = "libc", version = "0.2" }'
        ),
        "别的名字其实是 thiserror（行内表）": GOOD.replace(
            "thiserror.workspace = true",
            'thiserror.workspace = true\nthis = { package = "thiserror", version = "2" }',
        ),
        "thiserror 其实是别的包（点号键）": GOOD.replace(
            "thiserror.workspace = true", 'thiserror.workspace = true\nthiserror.package = "libc"'
        ),
        "单独成表里改名": GOOD + '\n[dependencies.this]\npackage = "thiserror"\nversion = "2"\n',
    }
    for what, manifest in cases.items():
        found = core_dependency_problems(manifest)
        assert found and any("改了名" in line or "package" in line for line in found), (
            f"没抓住：{what}：{found}"
        )


def test_dev_dependencies_and_comments_do_not_count():
    # 开发依赖只对核心自己的测试成立，不算核心的依赖；注释里提到的名字也不算。
    allowed = {
        "开发依赖（字符串）": GOOD + '\n[dev-dependencies]\nlibc = "0.2"\n',
        "开发依赖（路径，如 backend-fake）": GOOD
        + '\n[dev-dependencies]\ndopeadapter-backend-fake = { path = "../backend-fake" }\n',
        "开发依赖单独成表": GOOD + '\n[dev-dependencies.libc]\nversion = "0.2"\n',
        "开发依赖的下划线旧写法": GOOD + '\n[dev_dependencies]\nlibc = "0.2"\n',
        "按目标平台的开发依赖": GOOD + "\n[target.'cfg(unix)'.dev-dependencies]\nlibc = \"0.2\"\n",
        "注释里提到别的依赖": GOOD.replace(
            "thiserror.workspace = true",
            '# libc = "0.2"  不许加\nthiserror.workspace = true  # 唯一的依赖，不是 libc = "0.2"',
        ),
        "别的表里有同名的键": GOOD.replace(
            'name = "dopeadapter-core"', 'name = "dopeadapter-core"\nlibc = "x"'
        ),
        "[lints] 里的键": GOOD.replace(
            "[lints]\nworkspace = true", '[lints]\nworkspace = true\nlibc = "0.2"'
        ),
    }
    for what, manifest in allowed.items():
        assert manifest != GOOD, what
        assert core_dependency_problems(manifest) == [], (
            f"不该红：{what}：{core_dependency_problems(manifest)}"
        )


def test_a_dependency_table_that_follows_a_dev_dependency_table_is_still_counted():
    # 表的种类随表头走：开发依赖表后面紧跟的正式依赖表不能被「开发依赖不算」的规矩带过去。
    manifest = GOOD + '\n[dev-dependencies]\nlibc = "0.2"\n\n[build-dependencies]\ncc = "1"\n'
    found = core_dependency_problems(manifest)
    assert any("cc" in line for line in found) and not any("libc" in line for line in found), found


def test_the_check_notices_when_it_reads_no_thiserror_at_all():
    # 清单被改空、依赖表写坏读不出，不能悄悄变成「没有多余的依赖」：读不到 thiserror 就红。
    for what, manifest in {
        "没有依赖表": '[package]\nname = "dopeadapter-core"\n',
        "依赖表是空的": GOOD.replace("thiserror.workspace = true", ""),
        "thiserror 只在开发依赖里": '[package]\nname = "x"\n\n[dev-dependencies]\nthiserror = "2"\n',
    }.items():
        found = core_dependency_problems(manifest)
        assert any("thiserror" in line and "读到" in line for line in found), f"没抓住：{what}：{found}"
