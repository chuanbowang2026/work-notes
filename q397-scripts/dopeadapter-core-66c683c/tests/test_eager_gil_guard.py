"""等设备时放开 GIL 的机械守护（源码扫描）：门面里凡可能等会话锁、等后端的调用，都得在 `py.detach` 里。

为什么要有它：规则是「凡可能等会话锁的入口，先在持 GIL 时把参数转成 Rust 自己的值，再 py.detach 放开 GIL」
。放没放，行为上只有测「一个线程占着会话锁、另一个线程调另一个入口」才看得出：
让发射里的 Python 参考函数停在那里（它握着会话锁），别的入口去排队，看主线程还拿不拿得到 GIL——这些行为测试在
tests/rt/test_eager_fake_hooks.py 与 tests/rt/test_eager_launch.py。漏放的后果又很隐蔽：只是把别的 Python 线程
一起拖住，遇到 Python 参考函数（要在持着会话锁时拿 GIL）就是死锁。所以另有这道确定性的源码守护：行为测试挡
「放了但没放对」，这道挡「改了函数忘了放」，一个新入口没放，不必等到哪次死锁才发现。

怎么查：扫 crates/py/src/eager*.rs，去掉注释与字符串之后，找出所有「调设备层」的地方——`.device.<方法>(` 与
`CoreDevice::open(` / `CoreDevice::open_shared(`，以及假后端上要等内存锁、跑闭包的 `.launch(`——每一处都要落在
某个 `py.detach(` 的括号里面。
例外只有一张名单（LOCK_FREE）：只取池锁、几行记账、不等设备的入口，名单里每一项写明理由；名单之外新加的入口
默认要放，要么放、要么进名单并写理由。

再加一条：设备层只许以 `.device.<方法>(` 直接写出来（BARE_DEVICE）。存进局部变量、交给辅助函数、写成
`CoreDevice::info(&….device)`，之后的调用扫描看不见，写法本身就算问题。唯一的例外是把设备层的 `Arc` 登记
给 C 接口、从它撤下（CAPI_HANDOFF：`dopeadapter_eager_capi::publish(&….device)` 与 `retract(&….device)`）：
那两个函数只取登记的读写锁、克隆或比较指针，不调设备层的任何方法，等不到会话锁，也就没有要放的 GIL。

已知的限制：`code_only` 不认字符字面量里的引号（`'"'`）与原始字符串（`r#"…"#`），
它们会把后面的真调用一并抹掉；现在的源码都没有这两种写法，哪天要用，先把 `code_only` 补上。
"""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "crates" / "py" / "src").glob("eager*.rs"))

# 不用放 GIL 的设备层入口：只取池锁，几行记账，不等设备、不跨后端调用。
LOCK_FREE = {
    "alloc": "Device::alloc 只取池锁，几行记账，不等设备",
    "alloc_transient": "Device::alloc_transient 办法同 alloc（只从选中的空闲块高端切），只取池锁，不等设备",
    "alloc_on": "Device::alloc_on 同 alloc，只是在点名的那颗芯粒的池区里切：只取池锁，不等设备",
    "alloc_transient_on": "Device::alloc_transient_on 同 alloc_transient，点名芯粒：只取池锁，不等设备",
    "count": "Device::count 只取计数表的锁，几行记账，不碰后端、不取会话锁",
    "tp": "Device::tp 只读开设备时的配置（Config::tp），不取任何锁、不碰后端：split 据它核项数",
    "check_layers": (
        "Device::check_layers 只读开设备时的配置（Config::tp）与给的层程序个数，不取任何锁、不碰后端："
        "instantiate 取走录下的图之前先问能不能带层程序"
    ),
    "stats": "Device::stats 读原子数与池记账的快照，不碰后端、不取会话锁，发射在途时也立刻返回",
    "stats_on": (
        "Device::stats_on 同 stats，池的字段换成点名芯粒那一段：读原子数与池记账，不碰后端、不取会话锁"
    ),
    "take_profile": (
        "Device::take_profile 只取设备耗时摘要的那把锁（持着时不取别的锁），"
        "把摘要换成空的取走：不碰后端、不取会话锁、不等异步队列"
    ),
    "peek_profile": (
        "Device::peek_profile 同 take_profile，只拷一份不清零：只取摘要的锁，不碰后端、不取会话锁"
    ),
    "mark": "Device::mark 只读异步提交队列的计数，不取会话锁、不碰后端",
    "done": "Device::done 只看异步提交队列的计数、取走记下的错，不等队列、不取会话锁、不碰后端",
    "reset_peak": "Device::reset_peak 只取池锁，把三个峰值置成现值，几行记账，不碰后端",
    "reset_accumulated": "Device::reset_accumulated 只取池锁，把累计的五个计数清零，几行记账，不碰后端",
    "begin_close": (
        "Device::begin_close 只取池锁，把账本从「开着」改成「关闭中」，不等设备、不取会话锁、不碰后端；"
        "门面的 close 偏要在放开 GIL 之前调它，关的空档里别的线程才没有新操作进得来"
    ),
}

# 「调设备层」的几种写法：设备层的方法、开设备、假后端上会等内存锁并跑参考闭包的发射。
DEVICE_CALL = re.compile(
    r"\.device\s*\.\s*(\w+)\s*\(|\bCoreDevice\s*::\s*open(?:_shared)?\s*\(|\.launch\s*\("
)
DETACH = re.compile(r"\bpy\s*\.\s*detach\s*\(")
# 设备层只许以 `.device.<方法>(` 的直接写法出现：存进局部变量、当参数交给辅助函数、
# 写成 `CoreDevice::<方法>(&….device)`，之后的调用上面的扫描看不见，
# 所以这几种写法本身就算问题（新入口最可能写成的样子，正是它们）。
BARE_DEVICE = re.compile(r"\.device\b(?!\s*\.\s*\w+\s*\()")
# BARE_DEVICE 的唯一例外：把设备层的 `Arc` 登记给 C 接口、从它撤下。只认这两个函数、只认「`&` 加一串属性链
# （字段名或无参的方法调用）加 `.device`」的写法；交给别的函数，或者夹了别的表达式，照旧算问题。
CAPI_HANDOFF = re.compile(
    r"\bdopeadapter_eager_capi\s*::\s*(?:publish|retract)\s*\(\s*&\s*(?:\w+(?:\(\s*\))?\s*\.\s*)+device\s*\)"
)

# 设备层的 `Backend` 转发：门面把假后端与 dort 的壳装成同一个类型 `AnyBackend`，它实现 `Backend` 时
# 把调用原样转给里面那个后端（`self.0.launch(` 就是其中一句）。这些方法只被设备层调用，设备层的方法
# 在门面里已经逐个核过在 py.detach 里（见下面的检查），所以转发这一层自己不再放 GIL。
# 例外只认这一个 impl 块里的调用：别处写 `.launch(` 照旧要在 py.detach 里。
FORWARDER = re.compile(r"\bimpl\s+Backend\s+for\s+AnyBackend\s*\{")


def code_only(source: str) -> str:
    """去掉注释与字符串里的内容（换成空格，换行留着）：行号与位置不变，文档与报错文字里提到的名字不算。"""
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        two = source[i : i + 2]
        if two == "//":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif two == "/*":
            depth = 0
            while i < n:
                if source[i : i + 2] == "/*":
                    depth, i = depth + 1, i + 2
                    out.append("  ")
                elif source[i : i + 2] == "*/":
                    depth, i = depth - 1, i + 2
                    out.append("  ")
                    if depth == 0:
                        break
                else:
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
        elif source[i] == '"':
            out.append('"')
            i += 1
            while i < n and source[i] != '"':
                if source[i] == "\\" and i + 1 < n:
                    out.append(" ")
                    i += 1
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            out.append('"')
            i += 1
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def detach_spans(code: str) -> list[tuple[int, int]]:
    """每个 `py.detach(` 的括号从哪到哪（左闭右开）；括号对不上的算到文件末尾（编译就先过不去）。"""
    spans = []
    for found in DETACH.finditer(code):
        depth, i = 1, found.end()
        while i < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[i], 0)
            i += 1
        spans.append((found.end(), i))
    return spans


def forwarder_spans(code: str) -> list[tuple[int, int]]:
    """每个 `impl Backend for AnyBackend { … }` 的花括号从哪到哪（左闭右开）；花括号对不上的算到文件末尾。"""
    spans = []
    for found in FORWARDER.finditer(code):
        depth, i = 1, found.end()
        while i < len(code) and depth:
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        spans.append((found.end(), i))
    return spans


def gil_problems(source: str, name: str = "eager.rs") -> list[str]:
    """凡调设备层的地方不在 py.detach 里的，一条一句人话；空表示都放了。"""
    code = code_only(source)
    spans = detach_spans(code)
    forwarding = forwarder_spans(code)
    problems = []
    for call in DEVICE_CALL.finditer(code):
        method = call.group(1)
        if method in LOCK_FREE:
            continue
        if any(start <= call.start() < end for start, end in forwarding):
            continue
        inside = any(start <= call.start() < end for start, end in spans)
        if not inside:
            line = code.count("\n", 0, call.start()) + 1
            what = call.group(0).strip()
            problems.append(
                f"{name}:{line} 的 `{what}` 不在 py.detach 里：等会话锁或等后端的调用要先放开 GIL"
                f"（只取池锁的入口写进 LOCK_FREE 并说明理由）"
            )
    # 登记给 C 接口的那两种写法先抹掉（换成空格，位置不变），再找「设备层被交了出去」。
    without_handoff = CAPI_HANDOFF.sub(lambda found: " " * len(found.group(0)), code)
    for bare in BARE_DEVICE.finditer(without_handoff):
        line = code.count("\n", 0, bare.start()) + 1
        problems.append(
            f"{name}:{line} 把设备层存进了变量或交给了别处：之后的调用守护看不见，请直接写 `.device.<方法>(`"
        )
    return problems


def device_calls(source: str) -> int:
    """扫到的、需要放 GIL 的调用有几处（给「检查没有空转」用）：设备层转发那个 impl 里的不算。"""
    code = code_only(source)
    forwarding = forwarder_spans(code)
    return sum(
        1
        for call in DEVICE_CALL.finditer(code)
        if call.group(1) not in LOCK_FREE
        and not any(start <= call.start() < end for start, end in forwarding)
    )


def read(name: str) -> str:
    return (ROOT / "crates" / "py" / "src" / name).read_text(encoding="utf-8")


def test_every_entry_that_can_wait_for_the_device_releases_the_gil():
    assert SOURCES, "crates/py/src 里没有 eager*.rs：守护的范围写错了"
    found = [
        problem for path in SOURCES for problem in gil_problems(path.read_text(encoding="utf-8"), path.name)
    ]
    assert not found, "\n".join(found)


def test_the_scan_really_reads_the_entries_it_is_meant_to_guard():
    # 守护不能空转：eager.rs 里 upload、download、info、close、开设备、钩子里调设备层的地方都要被扫到。
    eager = read("eager.rs")
    assert device_calls(eager) >= 5, device_calls(eager)
    assert len(detach_spans(code_only(eager))) >= 5
    for needle in (
        "device.upload(",
        "device.download(",
        "device.info(",
        "device.close(",
        "CoreDevice::open_shared(",
    ):
        assert needle in code_only(eager).replace(" ", ""), f"eager.rs 里没有 {needle}：扫描的东西变了"


def test_every_py_detach_that_wraps_a_device_call_is_load_bearing():
    # 逐个把 eager.rs 里包着设备层调用的 py.detach 摘掉（只摘 py.detach 这个名字，闭包留着）：每一个摘掉之后，
    # 守护都要报。以后新加的入口自动进这一轮，不用再补用例。
    eager = read("eager.rs")
    assert gil_problems(eager) == [], "夹具：真源码要先是干净的"
    code = code_only(eager)
    wrapping = []
    for found in DETACH.finditer(code):
        close = next(end for start, end in detach_spans(code) if start == found.end())
        calls = [c for c in DEVICE_CALL.finditer(code, found.end(), close) if c.group(1) not in LOCK_FREE]
        if calls:
            wrapping.append(found)
    assert len(wrapping) >= 6, "upload、download、info、close、开设备与 _fake_journal 都包着设备层调用"
    for found in wrapping:
        broken = eager[: found.start()] + "identity" + eager[found.end() - 1 :]
        line = code.count("\n", 0, found.start()) + 1
        assert gil_problems(broken), f"没抓住：摘掉第 {line} 行的 py.detach"


def test_the_scan_catches_the_other_ways_of_forgetting_to_release_the_gil():
    eager = read("eager.rs")
    cases = {
        "新入口忘了放": "\nfn forgotten(inner: &Inner) { inner.device.launch(); }\n",
        "放开 GIL 的闭包已经结束、调用在它后面": (
            "\nfn wrong(py: Python<'_>, inner: &Inner) { py.detach(|| ()); inner.device.upload(); }\n"
        ),
        "假后端的发射忘了放": (
            "\nfn raw(inner: &Inner) { let mut backend = inner.fake.clone(); backend.launch(a, b); }\n"
        ),
        "开设备忘了放": "\nfn open(backend: B, config: C) { CoreDevice::open(backend, config); }\n",
        "开共享的设备层忘了放": (
            "\nfn open(backend: B, config: C) { CoreDevice::open_shared(backend, config); }\n"
        ),
        "等队列忘了放": "\nfn waits(inner: &Inner) { inner.device.wait(3); }\n",
        "同步点忘了放": "\nfn syncs(inner: &Inner) { inner.device.sync(); }\n",
        "设备层存进局部变量再调": "\nfn alias(inner: &Inner) { let d = &inner.device; d.upload_at(1, b); }\n",
        "设备层交给辅助函数": "\nfn via(inner: &Inner) { helper(&inner.device); }\n",
        "设备层的方法写成函数调用的样子": "\nfn ufcs(inner: &Inner) { CoreDevice::info(&inner.device); }\n",
        "设备层交给别处的 publish": "\nfn other(inner: &Inner) { elsewhere::publish(&inner.device); }\n",
        "登记给 C 接口时夹了别的表达式": (
            "\nfn mixed(inner: &Inner) { dopeadapter_eager_capi::publish(&wrap(inner.device)); }\n"
        ),
        "登记给 C 接口之外又存进变量": (
            "\nfn both(inner: &Inner) { dopeadapter_eager_capi::publish(&inner.device); "
            "let d = &inner.device; }\n"
        ),
    }
    for what, extra in cases.items():
        assert gil_problems(eager + extra), f"没抓住：{what}"
    # 放了的、与例外名单里的，不报。
    fine = eager + (
        "\nfn ok(py: Python<'_>, inner: &Inner) { py.detach(|| inner.device.upload()); }\n"
        "fn pool_only(inner: &Inner) { inner.device.alloc(8); }\n"
        "fn counters_only(inner: &Inner) { inner.device.count(n); inner.device.stats(); }\n"
        "fn marks_only(inner: &Inner) { inner.device.mark(); inner.device.done(3); }\n"
        "fn resets_only(inner: &Inner) { inner.device.reset_peak(); inner.device.reset_accumulated(); }\n"
        "fn register(object: &Obj) { dopeadapter_eager_capi::publish(&object.get().inner.device); }\n"
        "fn unregister(this: &Guard) { dopeadapter_eager_capi::retract(&this.0.inner.device); }\n"
    )
    assert gil_problems(fine) == []


def test_the_backend_forwarder_is_the_only_place_a_launch_call_may_sit_outside_py_detach():
    # 例外要窄：真源码里设备层转发的那个 impl 里有一句 `self.0.launch(`，靠它才过；
    # 去掉这个例外（把 impl 的名字改了）它就被报，别处的 `.launch(`（含同样写法的 `self.0.launch(`）照旧要报。
    eager = read("eager.rs")
    scanned = code_only(eager).replace(" ", "")
    assert "self.0.launch(" in scanned, "eager.rs 里没有转发的 launch：这条要测的东西没了"
    assert gil_problems(eager) == []
    renamed = eager.replace("impl Backend for AnyBackend", "impl Backend for SomethingElse")
    assert renamed != eager and gil_problems(renamed), "没抓住：去掉转发的例外之后，转发里的 .launch( 该被报"
    elsewhere = {
        "同样的写法写在别处": "\nfn sneaky(this: &Wrapper) { this.0.launch(a, b); }\n",
        "写在转发 impl 的后面、另一个 impl 里": (
            "\nimpl Other for AnyBackend { fn go(&mut self) { self.0.launch(a, b); } }\n"
        ),
        "转发 impl 只在注释里": (
            "\n// impl Backend for AnyBackend { }\nfn hide(b: &mut B) { b.launch(a, b); }\n"
        ),
    }
    for what, extra in elsewhere.items():
        assert gil_problems(eager + extra), f"没抓住：{what}"


def test_comments_and_strings_do_not_count_as_calls_or_as_releases():
    # 文档里写「self.inner.device.upload(」不算调用，报错文字里写「py.detach(」也不算放开。
    documented = (
        "/// 例如 self.inner.device.upload(target) 会等会话锁\n"
        "// py.detach(|| self.inner.device.info()) 这一行是注释\n"
        'fn doc() { let text = "inner.device.close() 与 py.detach("; }\n'
        "/* 块注释 inner.device.upload() 里 py.detach( 也不算 */\n"
    )
    assert gil_problems(documented) == []
    # 反过来：注释与字符串里的 py.detach( 不能把后面真的调用遮掩过去。
    covered = '// py.detach(\nfn bad(inner: &Inner) { let s = "py.detach("; inner.device.info(); }\n'
    assert gil_problems(covered)


@pytest.mark.parametrize("method", sorted(LOCK_FREE))
def test_every_exception_names_a_reason(method):
    assert LOCK_FREE[method].strip(), f"{method} 在例外名单里却没写理由"
