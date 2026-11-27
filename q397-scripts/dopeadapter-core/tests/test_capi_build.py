"""eager-capi（C 接口）的构建与结构守护：只读配置与源码的文本，不依赖扩展。

钉的是几条「改了就会悄悄变味」的约束，每条都写成对文本的纯函数，另有用例拿写法不同、意思一样的违规版本喂它，
确认红得起来：
  - 清单：库类型是 rlib 加 staticlib；依赖只有核心、设备层与（可选的）假后端；不依赖 pyo3（依赖了它，
    Rust 的测试在没有共享 libpython 的 Linux 上链接不了）；特性 `c-symbols` 只在这里声明、不在默认特性里；
    别的清单不替它开特性（门面开了，共享库里就会导出 `dope_*` 符号，C++ 就可能绕开 PyCapsule 链到第二份）；
  - 每个导出的入口都接住 panic：`table.rs` 与 `lifecycle.rs` 里每个 `extern "C" fn` 的函数体都经
    `call`、`call_void` 或 `call_value`（panic 穿过 `extern "C"` 会中止进程；`last_error` 只读线程局部的
    地址，是唯一的例外）；
  - 符号：`#[no_mangle]` 一类只在 `exports.rs`、只有 `dope_get_api` 一个，`exports` 与 `lifecycle` 两个
    模块都在特性 `c-symbols` 后面；假后端只出现在 `lifecycle.rs`（产品构建里 C 接口不碰假后端）；
  - 门面一侧：PyCapsule 的名字与头文件里的 `DOPE_CAPSULE_NAME`、存根里的 `_C_API` 三处一致；
  - Makefile：`c-symbols` 特性下的 clippy 也要过（默认构建里那部分代码不存在，不另查就没有人对它跑 clippy）。
"""

from __future__ import annotations

import pathlib
import re

from test_core_dependencies import declared_dependencies
from test_rt_build import blank_rust, line_of, matching_brace, non_test_views

ROOT = pathlib.Path(__file__).resolve().parents[1]
CAPI = ROOT / "crates" / "eager-capi"
MANIFEST = CAPI / "Cargo.toml"
SRC = CAPI / "src"

ALLOWED_DEPENDENCIES = {"dopeadapter-core", "dopeadapter-eager", "dopeadapter-backend-fake"}
REQUIRED_DEPENDENCIES = {"dopeadapter-core", "dopeadapter-eager"}


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def _code(text: str) -> str:
    return re.sub(r"#.*", "", text)


def table_section(manifest: str, header: str) -> str:
    """`[header]` 表的内容（去掉注释）；没有就是空串。"""
    match = re.search(
        rf"^\[{re.escape(header)}\][ \t]*\n(.*?)(?=^\[|\Z)", _code(manifest), re.DOTALL | re.MULTILINE
    )
    return match[1] if match else ""


def manifest_problems(manifest: str) -> list[str]:
    """eager-capi 的清单对不对，一条一句人话；空表示都对。"""
    found: list[str] = []
    lib = re.sub(r"\s", "", table_section(manifest, "lib"))
    if 'crate-type=["rlib","staticlib"]' not in lib:
        found.append(
            '[lib] 里要有 `crate-type = ["rlib", "staticlib"]`：门面用 rlib，无 Python 的测试链 staticlib'
        )
    declared = declared_dependencies(manifest)
    normal = {name for kind, name, _ in declared if kind == "dependencies"}
    found += [
        f"[dependencies] 里多了 {name}：C 接口只许依赖 {sorted(ALLOWED_DEPENDENCIES)}"
        for name in sorted(normal - ALLOWED_DEPENDENCIES)
    ]
    found += [f"[dependencies] 里少了 {name}" for name in sorted(REQUIRED_DEPENDENCIES - normal)]
    found += [
        f'[{kind}] 里的 {name} 用 package = "{package}" 改了名：改了名就核不出真正的包是谁'
        for kind, name, package in declared
        if package is not None
    ]
    found += [
        f"[build-dependencies] 里有 {name}：C 接口没有构建依赖"
        for kind, name, _ in declared
        if kind == "build-dependencies"
    ]
    if any(name == "pyo3" for _, name, _ in declared):
        found.append(
            "依赖了 pyo3：PyCapsule 由门面（crates/py）用 pyo3 的安全接口造，这个 crate 不依赖它"
            "（Rust 测试要能在没有共享 libpython 的 Linux 上链接）"
        )
    dependencies = table_section(manifest, "dependencies")
    fake_line = next(
        (line for line in dependencies.splitlines() if line.strip().startswith("dopeadapter-backend-fake")),
        "",
    )
    if fake_line and not re.search(r"optional\s*=\s*true", fake_line):
        found.append(
            "[dependencies] 里的 dopeadapter-backend-fake 要是 optional = true：产品构建里 C 接口不带假后端"
        )
    features = {
        match[1]: match[2].strip()
        for match in re.finditer(
            r'^[ \t]*"?([A-Za-z0-9_-]+)"?[ \t]*=[ \t]*(.*?)[ \t]*$',
            table_section(manifest, "features"),
            re.MULTILINE,
        )
    }
    if re.sub(r"\s", "", features.get("c-symbols", "")) != '["dep:dopeadapter-backend-fake"]':
        found.append(
            '[features] 里要有 `c-symbols = ["dep:dopeadapter-backend-fake"]`，'
            f"现在是 {features.get('c-symbols')!r}"
        )
    if "c-symbols" in features.get("default", ""):
        found.append("默认特性（default）里不许有 c-symbols：扩展会带上 `dope_*` 符号与假后端")
    return found


def test_the_eager_capi_manifest_is_the_pinned_shape():
    found = manifest_problems(_read(MANIFEST))
    assert not found, f"{MANIFEST.relative_to(ROOT)}：\n" + "\n".join(found)


GOOD_MANIFEST = """\
[package]
name = "dopeadapter-eager-capi"

[lib]
crate-type = ["rlib", "staticlib"]

[features]
c-symbols = ["dep:dopeadapter-backend-fake"]

[dependencies]
dopeadapter-core = { path = "../core" }
dopeadapter-eager = { path = "../eager" }
dopeadapter-backend-fake = { path = "../backend-fake", optional = true }

[dev-dependencies]
dopeadapter-backend-fake = { path = "../backend-fake" }
"""


def test_the_manifest_check_catches_every_way_of_getting_it_wrong():
    assert manifest_problems(GOOD_MANIFEST) == []
    cases = {
        "库类型只剩 rlib": GOOD_MANIFEST.replace('["rlib", "staticlib"]', '["rlib"]'),
        "库类型多了 cdylib（会导出符号）": GOOD_MANIFEST.replace(
            '["rlib", "staticlib"]', '["rlib", "staticlib", "cdylib"]'
        ),
        "没有 [lib]": GOOD_MANIFEST.replace('[lib]\ncrate-type = ["rlib", "staticlib"]\n', ""),
        "依赖了 pyo3": GOOD_MANIFEST.replace(
            "[dev-dependencies]", "pyo3.workspace = true\n\n[dev-dependencies]"
        ),
        "依赖了别的包（点号键）": GOOD_MANIFEST.replace(
            "[dev-dependencies]", "serde.workspace = true\n\n[dev-dependencies]"
        ),
        "依赖了别的包（单独成表）": GOOD_MANIFEST + '\n[dependencies.anyhow]\nversion = "1"\n',
        "改名藏起来": GOOD_MANIFEST.replace(
            "[dev-dependencies]", 'thiserror = { package = "pyo3", version = "1" }\n\n[dev-dependencies]'
        ),
        "构建依赖": GOOD_MANIFEST + '\n[build-dependencies]\ncc = "1"\n',
        "少了核心": GOOD_MANIFEST.replace('dopeadapter-core = { path = "../core" }\n', ""),
        "假后端不是可选的": GOOD_MANIFEST.replace(", optional = true", ""),
        "特性没有了": GOOD_MANIFEST.replace('c-symbols = ["dep:dopeadapter-backend-fake"]\n', ""),
        "特性不再带假后端": GOOD_MANIFEST.replace(
            'c-symbols = ["dep:dopeadapter-backend-fake"]', "c-symbols = []"
        ),
        "默认特性里开着它": GOOD_MANIFEST.replace("[features]\n", '[features]\ndefault = ["c-symbols"]\n'),
    }
    for what, manifest in cases.items():
        assert manifest != GOOD_MANIFEST, what
        assert manifest_problems(manifest), f"没抓住：{what}"
    # 注释里提到的名字不算。
    commented = GOOD_MANIFEST.replace("[dev-dependencies]", '# pyo3 = "1"  不许加\n[dev-dependencies]')
    assert manifest_problems(commented) == []


def other_manifests_problems(manifests: dict[str, str]) -> list[str]:
    """别的清单有没有替 eager-capi 开特性或提到 c-symbols：特性只在 eager-capi 自己声明，扩展不开它。"""
    found = []
    for name, text in manifests.items():
        code = _code(text)
        if "c-symbols" in code:
            found.append(
                f"{name} 提到了 c-symbols：这个特性只在 crates/eager-capi 自己声明，"
                "别的清单不许替它开（扩展里会多出 `dope_*` 符号）"
            )
        for line in code.splitlines():
            if "dopeadapter-eager-capi" in line and "features" in line:
                found.append(f"{name} 给 dopeadapter-eager-capi 开了特性：{line.strip()}")
    return found


def test_no_other_manifest_turns_on_the_test_build_feature():
    manifests = {
        str(path.relative_to(ROOT)): _read(path)
        for path in [ROOT / "Cargo.toml", *sorted(ROOT.glob("crates/*/Cargo.toml"))]
        if path != MANIFEST
    }
    assert "crates/py/Cargo.toml" in manifests
    found = other_manifests_problems(manifests)
    assert not found, "\n".join(found)
    # 门面真的依赖了 C 接口（守护没有查空气）。
    assert re.search(
        r'dopeadapter-eager-capi\s*=\s*\{\s*path\s*=\s*"\.\./eager-capi"\s*\}',
        manifests["crates/py/Cargo.toml"],
    )


def test_the_other_manifests_check_catches_every_way_of_turning_the_feature_on():
    plain = 'dopeadapter-eager-capi = { path = "../eager-capi" }\n'
    assert other_manifests_problems({"py": plain, "root": "[workspace]\n"}) == []
    cases = {
        "行内开特性": 'dopeadapter-eager-capi = { path = "../eager-capi", features = ["c-symbols"] }\n',
        "点号键开特性": 'dopeadapter-eager-capi.features = ["c-symbols"]\n',
        "工作区依赖里开": (
            "[workspace.dependencies]\n"
            'dopeadapter-eager-capi = { path = "crates/eager-capi", features = ["c-symbols"] }\n'
        ),
        "自己的特性转发": '[features]\nwith-capi = ["dopeadapter-eager-capi/c-symbols"]\n',
        "开了别的特性": 'dopeadapter-eager-capi = { path = "../eager-capi", features = ["other"] }\n',
    }
    for what, text in cases.items():
        assert other_manifests_problems({"py": text}), f"没抓住：{what}"
    assert other_manifests_problems({"py": "# c-symbols 只在 eager-capi 里\n" + plain}) == []


# ---- 源码：每个入口接住 panic；符号与假后端只出现在该出现的地方 ----

# 骨架里字符串的内容已被抹成空格（`"C"` 成了 `" "`），所以 ABI 字符串写成什么都认。
ENTRY_DEFINITION = re.compile(r'\bextern\s+"[^"]*"\s+fn\s+(\w+)\s*\(')
EXEMPT_ENTRIES = {"last_error"}  # 只读线程局部存储的地址，没有 panic 的路径


WRAPPER_CALL = re.compile(r"(?:call|call_void|call_value)\s*\(")


def is_one_wrapped_call(skeleton: str, open_at: int, close_at: int) -> bool:
    """函数体（`skeleton[open_at]` 的 `{` 到 `skeleton[close_at]` 的 `}`）是不是恰好一个 `call*( … )` 表达式。

    包装前面或后面有任何别的语句都不算：那些语句 panic 了，包装罩不住，panic 穿过 `extern "C"` 进程就中止。
    所以入口的全部工作（参数转换、取设备层、调核心）都写在包装的闭包里。
    """
    inner_start, inner_end = open_at + 1, close_at
    inner = skeleton[inner_start:inner_end]
    start = inner_start + len(inner) - len(inner.lstrip())
    end = inner_end - (len(inner) - len(inner.rstrip()))
    wrapper = WRAPPER_CALL.match(skeleton, start)
    if wrapper is None:
        return False
    depth = 0
    for at in range(wrapper.end() - 1, end):
        if skeleton[at] == "(":
            depth += 1
        elif skeleton[at] == ")":
            depth -= 1
            if depth == 0:
                # 包装的右括号之后只许有一个收尾的分号（无返回值的入口写成 `call_void(…);`）。
                return skeleton[at + 1 : end].strip() in ("", ";")
    return False


def entry_problems(sources: dict[str, str]) -> list[str]:
    """`table.rs` 与 `lifecycle.rs` 里每个导出入口的函数体，是否恰好就是一个接住 panic 的包装调用。

    sources 是 {文件名: 源码}。
    """
    found: list[str] = []
    total = 0
    for name, text in sources.items():
        code, skeleton = non_test_views(text)
        for match in ENTRY_DEFINITION.finditer(skeleton):
            entry = match[1]
            total += 1
            open_at = skeleton.find("{", match.end())
            close_at = matching_brace(skeleton, open_at)
            if entry in EXEMPT_ENTRIES:
                continue
            if not is_one_wrapped_call(skeleton, open_at, close_at):
                found.append(
                    f"{name}:{line_of(skeleton, match.start())}：入口 {entry} 的函数体不是恰好一个 "
                    "call、call_void 或 call_value 调用：包装前后的语句罩不住，"
                    'panic 会穿过 extern "C"（进程中止）；全部工作都写进包装的闭包里'
                )
    if total == 0:
        found.append('一个 extern "C" 入口也没找到（检查本身空转了）')
    return found


def test_every_exported_entry_catches_panics():
    sources = {name: _read(SRC / name) for name in ("table.rs", "lifecycle.rs")}
    found = entry_problems(sources)
    assert not found, "\n".join(found)
    # 检查不能空转：函数表的主要入口都认得出来。
    names = {m[1] for text in sources.values() for m in ENTRY_DEFINITION.finditer(blank_rust(text)[1])}
    assert {"attach", "alloc", "free", "h2d", "d2h", "d2d", "open", "close", "last_error"} <= names, names


def test_the_entry_check_catches_an_entry_without_the_wrapper_and_ignores_comments_and_tests():
    wrapped = 'pub(crate) unsafe extern "C" fn a() -> Status {\n    call(|| Ok(()))\n}\n'
    assert entry_problems({"t.rs": wrapped}) == []
    cases = {
        "函数体里直接干活": 'pub(crate) unsafe extern "C" fn a() -> Status {\n    Status::Ok\n}\n',
        "包装只写在注释里": (
            'pub(crate) unsafe extern "C" fn a() -> Status {\n    // call(|| Ok(()))\n    Status::Ok\n}\n'
        ),
        "两个入口只有一个包装": wrapped + 'pub(crate) unsafe extern "C" fn b() {\n    work();\n}\n',
        "pub extern 也算": 'pub extern "C" fn a() -> u32 {\n    1\n}\n',
        # 包装出现过不够：包装之前的语句 panic 了，照样穿过 extern "C"（进程中止）。
        "包装之前有语句": (
            'pub(crate) unsafe extern "C" fn a() -> Status {\n'
            "    let name = text(ptr)?;\n    call(|| Ok(()))\n}\n"
        ),
        "包装之前有条件判断": (
            'pub(crate) unsafe extern "C" fn a() -> Status {\n'
            "    if env_flag() {\n        panic!();\n    }\n    call(|| Ok(()))\n}\n"
        ),
        "包装之后还有语句": (
            'pub(crate) unsafe extern "C" fn a() -> Status {\n'
            "    let status = call(|| Ok(()));\n    cleanup();\n    status\n}\n"
        ),
        "包装在分支里": (
            'pub(crate) unsafe extern "C" fn a() -> Status {\n'
            "    if quick() {\n        return Status::Ok;\n    }\n    call(|| Ok(()))\n}\n"
        ),
        "包装只罩了一半": (
            'pub(crate) unsafe extern "C" fn a() -> Status {\n    call(|| Ok(()));\n    work()\n}\n'
        ),
    }
    for what, text in cases.items():
        assert entry_problems({"t.rs": text}), f"没抓住：{what}"
    allowed = {
        "call_value 带默认值": 'unsafe extern "C" fn a() -> c_int {\n    call_value(0, || 1)\n}\n',
        "call_void 无返回值": 'unsafe extern "C" fn a(h: u64) {\n    call_void(|| work(h))\n}\n',
        "call_void 带收尾分号": 'unsafe extern "C" fn a(h: u64) {\n    call_void(|| work(h));\n}\n',
        "闭包里干很多活": (
            'unsafe extern "C" fn a(p: *const c_char) -> Status {\n'
            "    call(|| {\n        let name = text(p)?;\n        let done = go(name)?;\n"
            "        Ok(done)\n    })\n}\n"
        ),
    }
    for what, text in allowed.items():
        assert entry_problems({"t.rs": text}) == [], f"误报：{what}"
    assert (
        entry_problems({"t.rs": 'unsafe extern "C" fn last_error() -> *const u8 {\n    ptr()\n}\n'}) == []
    ), "last_error 是例外"
    assert (
        entry_problems({"t.rs": wrapped + '#[cfg(test)]\nmod tests {\n    extern "C" fn helper() {}\n}\n'})
        == []
    ), "测试模块不算"
    assert entry_problems({"t.rs": "fn nothing() {}\n"}), "一个入口也没有：检查空转"


EXPORT_ATTRIBUTE = re.compile(r"#\[\s*(?:unsafe\s*\(\s*)?(?:no_mangle|export_name)\b")


def symbol_problems(sources: dict[str, str], lib_rs: str) -> list[str]:
    """符号与假后端出现的位置。

    `#[no_mangle]` 一类只在 exports.rs、只一个；两个模块在特性后面；假后端只在 lifecycle.rs。
    """
    found: list[str] = []
    for name, text in sources.items():
        _, skeleton = non_test_views(text)
        exports = EXPORT_ATTRIBUTE.findall(skeleton)
        if name == "exports.rs":
            if len(exports) != 1 or not re.search(r'extern\s+"[^"]*"\s+fn\s+dope_get_api\s*\(', skeleton):
                found.append(
                    f"exports.rs 要恰好导出一个符号 dope_get_api（现在有 {len(exports)} 处导出属性）"
                )
        elif exports:
            found.append(
                f"{name} 里有 #[no_mangle]/export_name：导出符号只许在 exports.rs（特性 c-symbols 后面）"
            )
        if name != "lifecycle.rs" and re.search(r"\bFakeEagerBackend\b|dopeadapter_backend_fake", skeleton):
            found.append(f"{name} 里用到了假后端：只有 lifecycle.rs（特性 c-symbols 后面的 open）许用")
    for module in ("exports", "lifecycle"):
        declaration = re.search(
            rf"^(?P<above>(?:[ \t]*#\[[^\n]*\]\s*)*)[ \t]*mod\s+{module}\s*;", lib_rs, re.MULTILINE
        )
        if declaration is None:
            found.append(f"lib.rs 里没有 mod {module};")
        elif '#[cfg(feature = "c-symbols")]' not in re.sub(r"\s+", " ", declaration["above"]).replace(
            'feature="c-symbols"', 'feature = "c-symbols"'
        ):
            found.append(
                f'lib.rs 里的 mod {module}; 前面要有 #[cfg(feature = "c-symbols")]：产品构建里不能有它'
            )
    return found


def test_exported_symbols_and_the_fake_backend_only_exist_behind_the_test_build_feature():
    sources = {path.name: _read(path) for path in sorted(SRC.glob("*.rs"))}
    assert {"exports.rs", "lifecycle.rs", "table.rs", "abi.rs", "error.rs", "slot.rs", "lib.rs"} <= set(
        sources
    )
    found = symbol_problems(sources, sources["lib.rs"])
    assert not found, "\n".join(found)


def test_the_symbol_check_catches_every_way_of_leaking_a_symbol_or_the_fake_backend():
    exports = '#[unsafe(no_mangle)]\npub extern "C" fn dope_get_api() -> *const u8 {\n    p()\n}\n'
    lib = '#[cfg(feature = "c-symbols")]\nmod exports;\n#[cfg(feature = "c-symbols")]\nmod lifecycle;\n'
    sources = {
        "exports.rs": exports,
        "lifecycle.rs": "use dopeadapter_backend_fake::FakeEagerBackend;\n",
        "table.rs": "fn f() {}\n",
    }
    assert symbol_problems(sources, lib) == []
    cases = {
        "table.rs 里也导出": (
            {**sources, "table.rs": '#[no_mangle]\npub extern "C" fn dope_alloc() {}\n'},
            lib,
        ),
        "老式 export_name": (
            {**sources, "table.rs": '#[export_name = "dope_free"]\npub extern "C" fn f() {}\n'},
            lib,
        ),
        "exports.rs 多导出一个": ({**sources, "exports.rs": exports + exports}, lib),
        "exports.rs 改了名": ({**sources, "exports.rs": exports.replace("dope_get_api", "dope_api")}, lib),
        "table.rs 里用了假后端": ({**sources, "table.rs": "use dopeadapter_backend_fake::X;\n"}, lib),
        "exports 模块没有特性门": (
            sources,
            lib.replace('#[cfg(feature = "c-symbols")]\nmod exports;', "mod exports;"),
        ),
        "lifecycle 模块没有特性门": (
            sources,
            lib.replace('#[cfg(feature = "c-symbols")]\nmod lifecycle;', "mod lifecycle;"),
        ),
        "特性门被换成别的特性": (sources, lib.replace('feature = "c-symbols"', 'feature = "other"', 1)),
        "没有 lifecycle 模块": (sources, lib.replace("mod lifecycle;", "")),
    }
    for what, (case_sources, case_lib) in cases.items():
        assert symbol_problems(case_sources, case_lib), f"没抓住：{what}"
    # 注释里与测试模块里提到的不算。
    quiet = {
        **sources,
        "table.rs": (
            "// #[no_mangle] 只在 exports.rs\n#[cfg(test)]\nmod tests {\n"
            '    #[no_mangle]\n    extern "C" fn t() {}\n}\n'
        ),
    }
    assert symbol_problems(quiet, lib) == []


# ---- 门面一侧：capsule 的名字三处一致 ----


def test_the_capsule_name_is_the_same_in_the_facade_the_header_and_the_stub():
    header = _read(ROOT / "python" / "dopeadapter" / "include" / "dopeadapter" / "eager_capi.h")
    declared = re.search(r'#define\s+DOPE_CAPSULE_NAME\s+"([^"]+)"', header)
    assert declared, "头文件里没有 DOPE_CAPSULE_NAME"
    lib_rs = _read(ROOT / "crates" / "py" / "src" / "lib.rs")
    facade = re.search(r'const\s+C_API_NAME:\s*&std::ffi::CStr\s*=\s*c"([^"]+)"', lib_rs)
    assert facade, "crates/py/src/lib.rs 里没有 C_API_NAME"
    assert facade[1] == declared[1] == "dopeadapter._rt._C_API"
    attribute = declared[1].rsplit(".", 1)[1]
    assert f'module.add("{attribute}"' in lib_rs, "模块初始化里没有把 capsule 挂成这个属性"
    stub = _read(ROOT / "python" / "dopeadapter" / "_rt.pyi")
    assert re.search(rf"^{attribute}: object\s*$", stub, re.MULTILINE), f"存根 _rt.pyi 里没有声明 {attribute}"


# ---- Makefile：c-symbols 特性下的 clippy ----


def test_the_makefile_lints_the_code_behind_the_test_build_feature():
    makefile = _read(ROOT / "Makefile")
    lints = [
        line
        for line in makefile.splitlines()
        if "clippy" in line and "c-symbols" in line and not line.lstrip().startswith("#")
    ]
    assert len(lints) == 1, lints
    line = lints[0]
    for want in (
        "-p dopeadapter-eager-capi",
        "--all-targets",
        "--locked",
        "--features c-symbols",
        "-D warnings",
    ):
        assert want in line, f"{want} 不在 c-symbols 的 clippy 那一行里：{line.strip()}"
