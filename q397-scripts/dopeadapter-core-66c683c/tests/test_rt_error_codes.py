"""错误码表的机械守护。

门面自己的码（声明在 `crates/py/src/errors.rs` 的 `mod code`）声明与使用对得上、backend-dort 的失败分类
（`RefusedKind`）与码一一对应、每个经门面到得了的码在 tests/rt 里有断言它的测试。

核心（crates/core）现在只剩设备边界的故障类型（`Fault`/`FaultLevel`），没有自己的错误码表：整模型协议
那一路（状态机、作业、部署）2026-10-28 起不再推进，已删（历史在 git 里），门面自己的这张码表（这个文件
守的）是唯一一张；每个码的意思写在 `errors.rs` 对应常量的文档注释里，不单独抄一份存文档串。
"""

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
FACADE_SRC = ROOT / "crates" / "py" / "src"
FACADE_ERRORS = FACADE_SRC / "errors.rs"
DORT_FACADE = ROOT / "crates" / "backend-dort" / "src" / "facade.rs"
DORT_FACADE_TESTS = ROOT / "crates" / "backend-dort" / "src" / "facade" / "tests.rs"
RT_TESTS = ROOT / "tests" / "rt"

CODE = r"[a-z][a-z0-9_]*"

# 离线造不出、只有真板上才会遇到的码：打开之后 status() 不是 Success（device_not_ready），或开设备时、
# 部署中途 dort 内部 panic（device_panicked）。分类（失败的种类对哪个码）在 backend-dort 的 facade
# 测试里逐种钉死（下面的测试核实它们真在那里）。
REAL_BOARD_ONLY = frozenset({"device_not_ready", "device_panicked"})


def facade_consts(text: str) -> list[tuple[str, str]]:
    """errors.rs 的 `mod code` 里的常量：[(常量名, 码)]。"""
    start = text.index("pub(crate) mod code {")
    body = text[start : text.index("\n}\n", start)]
    return re.findall(rf'pub const ([A-Z_]+): &str = "({CODE})";', body)


def _duplicates(items: list[str]) -> set[str]:
    return {item for item in items if items.count(item) > 1}


def _diff(left_name: str, left: set[str], right_name: str, right: set[str]) -> str:
    return f"只在{left_name}：{sorted(left - right)}；只在{right_name}：{sorted(right - left)}"


# ───────────────────────── 门面自己的码：声明与使用对得上 ─────────────────────────


def test_every_facade_refusal_names_a_declared_code_and_every_declared_code_is_used():
    # 门面的拒绝只有一种来路：Refusal::new(code::常量, …)。不许手写字符串码绕过 mod code，
    # 否则声明的常量就没人核对它是不是真被用到。
    declared = dict(facade_consts(FACADE_ERRORS.read_text(encoding="utf-8")))
    used: set[str] = set()
    calls = 0
    for path in sorted(FACADE_SRC.rglob("*.rs")):
        for first in re.findall(r"Refusal::new\(\s*([^,\s]+)\s*,", path.read_text(encoding="utf-8")):
            calls += 1
            constant = re.fullmatch(r"(?:crate::errors::)?code::([A-Z_]+)", first)
            assert constant, (
                f"{path.name}：Refusal::new 的第一个参数是 {first}，应当是 mod code 里的常量（code::…）"
            )
            used.add(constant.group(1))
    assert calls >= 8  # 防止这条检查悄悄空转
    assert used <= set(declared), f"用了没声明的常量：{sorted(used - set(declared))}"
    assert used == set(declared), f"声明了却没人用的门面码：{sorted(set(declared) - used)}"


# ───────────────────────── 失败分类（RefusedKind）与码一一对应 ─────────────────────────


def snake(name: str) -> str:
    """驼峰变体名 → snake_case：DeviceNotReady → device_not_ready。"""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


# 分类名与码的写法对不上的（码的名字是对外的，分类名是内部的）：
#   Unavailable → backend_unavailable：非 Linux 上的「只在 Linux 上可用」是门面里的另一支，用同一个码。
KIND_NAME_EXCEPTIONS = {"Unavailable": "backend_unavailable"}


def refusal_kinds(text: str) -> list[str]:
    """backend-dort 的 facade.rs 里 `pub enum RefusedKind` 的变体名（不含文档注释与属性）。"""
    start = text.index("pub enum RefusedKind {")
    body = text[start : text.index("\n}\n", start)]
    return re.findall(r"^    (\w+),\s*$", re.sub(r"^\s*(///.*|#\[.*\])$", "", body, flags=re.M), re.M)


def kind_arms(text: str) -> list[tuple[str, str]]:
    """errors.rs 里 `From<Refused> for Refusal` 的各个臂：[(分类名, 常量名)]。"""
    start = text.index("impl From<Refused> for Refusal {")
    body = text[start : text.index("\n}\n", start)]
    return re.findall(r"RefusedKind::(\w+)\s*=>\s*(?:\{\s*)?Refusal::new\(\s*code::([A-Z_]+)\s*,", body)


def kind_problems(
    kinds: list[str],
    arms: list[tuple[str, str]],
    consts: dict[str, str],
    exceptions: dict[str, str] = KIND_NAME_EXCEPTIONS,
) -> list[str]:
    """分类、臂与常量三者对不上的地方，一条一句人话。空表示对得上。"""
    found: list[str] = []
    arm_kinds = [kind for kind, _ in arms]
    if duplicates := _duplicates(arm_kinds):
        found.append(f"From<Refused> 里同一个分类写了两个臂：{sorted(duplicates)}")
    if set(kinds) != set(arm_kinds):
        found.append(
            "RefusedKind 的变体与 From<Refused> 的臂对不上："
            + _diff("变体", set(kinds), "臂", set(arm_kinds))
        )
    for kind, constant in arms:
        if constant not in consts:
            found.append(f"{kind} 对到了没声明的常量 code::{constant}")
            continue
        expected = exceptions.get(kind, snake(kind))
        if consts[constant] != expected:
            found.append(
                f"{kind} 对到 code::{constant}（码是 {consts[constant]!r}），"
                f"按命名约定该是 {expected!r}（驼峰变成 snake_case；例外见 KIND_NAME_EXCEPTIONS）"
            )
    return found


def _real_kinds():
    consts = dict(facade_consts(FACADE_ERRORS.read_text(encoding="utf-8")))
    return (
        refusal_kinds(DORT_FACADE.read_text(encoding="utf-8")),
        kind_arms(FACADE_ERRORS.read_text(encoding="utf-8")),
        consts,
    )


def test_every_refusal_kind_maps_to_exactly_one_code_named_after_it():
    kinds, arms, consts = _real_kinds()
    assert len(kinds) == 9 and len(arms) == 9, (kinds, arms)  # 防止解析悄悄空转
    found = kind_problems(kinds, arms, consts)
    assert not found, "\n".join(found)


def test_the_kind_to_code_comparison_catches_every_kind_of_drift():
    kinds, arms, consts = _real_kinds()
    assert kind_problems(kinds, arms, consts) == []
    swapped = [
        (kind, "DEVICE_PANICKED" if constant == "DEVICE_NOT_READY" else constant) for kind, constant in arms
    ]
    cases = {
        "分类加了、臂没加": (kind_problems([*kinds, "BrandNew"], arms, consts), "对不上"),
        "臂多了一个没有的分类": (kind_problems(kinds[:-1], arms, consts), "对不上"),
        "同一个分类写了两个臂": (kind_problems(kinds, [*arms, arms[0]], consts), "两个臂"),
        "臂对到了没声明的常量": (kind_problems(kinds, [(arms[0][0], "NOPE"), *arms[1:]], consts), "没声明"),
        "两个分类的码对调": (kind_problems(kinds, swapped, consts), "按命名约定"),
        "常量的码写错了": (
            kind_problems(kinds, arms, {**consts, "BAD_BOARD_LOCK": "bad_lock"}),
            "按命名约定",
        ),
        "例外表被去掉": (kind_problems(kinds, arms, consts, {}), "按命名约定"),
    }
    for what, (found, expected) in cases.items():
        assert found, f"没抓住：{what}"
        assert any(expected in line for line in found), f"{what}：红了，但不是红在 {expected!r}：{found}"


# ───────────────────────── tests/rt 对这些码真有断言 ─────────────────────────


def _python_test_literals() -> set[str]:
    """tests/rt 下所有测试代码里出现的字符串字面量。文档串不算；注释本来就不在语法树里。"""
    found: set[str] = set()
    for path in sorted(RT_TESTS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        found.update(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
        )
    return found


def test_every_facade_code_reachable_offline_is_asserted_by_a_python_test():
    declared = dict(facade_consts(FACADE_ERRORS.read_text(encoding="utf-8")))
    literals = _python_test_literals()
    expected = set(declared.values()) - REAL_BOARD_ONLY
    missing = sorted(expected - literals)
    assert not missing, (
        f"这些码经门面到得了、离线也造得出来，tests/rt 里却没有断言它们的测试：{missing}。"
        "补一个测试；要是确实只有真板上才遇到，把它列进 REAL_BOARD_ONLY，并写明理由"
    )
    # 防止悄悄空转：10 个门面码，去掉只有真板上才遇到的 2 个。
    assert len(expected) >= 8


def test_the_real_board_only_codes_kinds_are_pinned_in_the_facade_tests_and_not_yet_assertable_offline():
    # 它们离线造不出（要真的板子起不来、或 dort 内部真的 panic），分类就得在 backend-dort 的 facade 测试里
    # 逐种钉死：对应的分类名要出现在那里；tests/rt 里要是已经有断言它们的测试了，这份名单就过期了，
    # 该把它们挪出去、改走上面那条检查。
    kinds, arms, consts = _real_kinds()
    tests_text = DORT_FACADE_TESTS.read_text(encoding="utf-8")
    by_code = {consts[constant]: kind for kind, constant in arms}
    literals = _python_test_literals()
    for code in REAL_BOARD_ONLY:
        assert f"RefusedKind::{by_code[code]}" in tests_text, (
            f"{code} 的分类 {by_code[code]} 没有出现在 facade 的测试里"
        )
        assert code not in literals, f"tests/rt 里已经有断言 {code} 的测试了：把它从 REAL_BOARD_ONLY 里去掉"
