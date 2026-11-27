"""判卷的一条规矩：参照只能用喂给板子的那份字节算。

同一个种子在 macOS 与 Linux 上随机出来的位型可以不同（numpy、torch 的生成器，不同版本的 Python），所以判卷不许
按种子或计划重新生成输入再算参照：输入的字节只有一份，就是驱动在上传之前落盘进证据的那份，判卷从证据里读它、拿它算。
同一份证据在哪台机器上判，结论都一样。

守这条规矩两层：
- 静态：判卷脚本不 import 随机数库；探针判卷里按种子生成输入的函数只许出现在造自测证据的 `synthesize` 里；
- 行为：证据里的输入换成另一批（不是驱动那个种子生成的）、输出照新输入算出来，判卷照样 PASS；输出不照新输入
  算，判 FAIL numeric_mismatch——参照跟着证据里的字节走。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import judge_eager_common as common  # noqa: E402
import judge_eager_g1 as g1  # noqa: E402
import probe_desc  # noqa: E402
import probe_judge  # noqa: E402
import probe_refs  # noqa: E402
from eager_evidence_fixtures import Evidence, place, synth_driver  # noqa: E402

RANDOMNESS = {"random", "numpy", "torch", "secrets"}
EAGER_JUDGES = sorted(p.name for p in TOOLS.glob("judge_eager_*.py"))
TOY = ROOT / "tests" / "data" / "probes" / "_toy"
PROBE_OPTIONS = probe_judge.Options(
    require=("backend", "evidence", "launches", "inputs", "sentinels", "outputs")
)


def imported_names(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def calls_inside(path: Path, called: str) -> list[str | None]:
    """文件里每次调用名叫 called 的函数时，它所在的最内层函数名（模块层是 None）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str | None] = []

    def visit(node: ast.AST, scope: str | None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name == called:
                found.append(scope)
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, None)
    return found


# ---------------------------------------------------------------- 静态


def test_there_are_eager_judges_to_scan():
    assert "judge_eager_common.py" in EAGER_JUDGES and "judge_eager_k1.py" in EAGER_JUDGES


@pytest.mark.parametrize("name", EAGER_JUDGES)
def test_an_eager_judge_imports_no_source_of_randomness(name):
    banned = imported_names(TOOLS / name) & RANDOMNESS
    assert not banned, f"{name} 导入了随机数库 {sorted(banned)}：判卷不许自己生成输入"


def test_the_probe_judge_imports_no_source_of_randomness_itself():
    assert not imported_names(TOOLS / "probe_judge.py") & RANDOMNESS


def test_the_probe_judge_generates_inputs_from_the_seed_only_to_build_self_test_evidence():
    scopes = calls_inside(TOOLS / "probe_judge.py", "make_inputs")
    assert scopes == ["synthesize"], f"probe_judge 里按种子生成输入的地方：{scopes}（只许 synthesize）"


def test_the_static_scan_would_catch_a_judge_that_regenerates_inputs(tmp_path):
    sample = tmp_path / "judge_x.py"
    sample.write_text("import random\n\ndef _check(desc):\n    return make_inputs(desc)\n", encoding="utf-8")
    assert imported_names(sample) & RANDOMNESS == {"random"}
    assert calls_inside(sample, "make_inputs") == ["_check"]


# ---------------------------------------------------------------- 行为：加法类关口（驱动证据）


def refed_inputs(ev: Evidence, gate: common.Gate, shift: int) -> dict[str, tuple[bytes, bytes, bytes]]:
    """每个加法 case 的输入换成另一批有限的非次正规 bf16（不是夹具的种子生成的）：回 {名: (in0, in1, 和)}。"""
    new = {}
    for case in gate.cases:
        n = case.elements
        first = common.pack_words([0x3F80 + (3 * i + shift) % 0x40 for i in range(n)])
        second = common.pack_words([0x4000 + (5 * i + 7 * shift) % 0x40 for i in range(n)])
        want = common.pack_words(
            common.bf16_add_words(common.unpack_words(first), common.unpack_words(second))
        )
        new[case.name] = (first, second, want)
        ev.files[f"{case.name}.in0"], ev.files[f"{case.name}.in1"] = first, second
        ev.files[f"{case.name}.want"] = want
    return new


def test_the_reference_follows_the_bytes_in_the_evidence_not_a_seed(tmp_path):
    gate = g1.GATES["n1"]
    ev = synth_driver(gate)
    new = refed_inputs(ev, gate, shift=11)
    for name, (_, _, want) in new.items():
        ev.files[f"{name}.out"] = want  # 板上的结果就是新输入的和
    out = gate.run(place(ev, tmp_path), common.Options(require=gate.items))
    assert (out.code, out.cls) == (0, "ok"), out.note + "\n".join(out.lines)


def test_an_output_that_does_not_match_the_fed_bytes_is_a_mismatch_whatever_the_old_seed_gave(tmp_path):
    gate = g1.GATES["n1"]
    ev = synth_driver(gate)  # 夹具的输出是夹具那批输入的和
    refed_inputs(ev, gate, shift=11)  # 输入与 .want 换成新的，输出还是老的
    out = gate.run(place(ev, tmp_path), common.Options(require=gate.items))
    assert (out.code, out.cls) == (1, "numeric_mismatch"), out.note + "\n".join(out.lines)


# ---------------------------------------------------------------- 行为：探针判卷


def toy_with_seed(seed: int) -> probe_desc.ProbeDesc:
    text = (TOY / "probe.txt").read_text(encoding="utf-8")
    assert "seed=20261026" in text
    return probe_desc.parse(text.replace("seed=20261026", f"seed={seed}"))


def test_the_probe_judge_takes_its_reference_from_the_uploaded_inputs_not_from_the_seed():
    desc, other = toy_with_seed(20261026), toy_with_seed(7)
    assert probe_refs.make_inputs(desc)["a"] != probe_refs.make_inputs(other)["a"]  # 两个种子真的不同
    fed = probe_judge.synthesize(other)  # 板子吃的是另一个种子的输入，输出照它算
    out = probe_judge.judge(desc, fed, PROBE_OPTIONS)
    assert (out.code, out.cls) == (0, "ok"), "\n".join(out.lines)


def test_the_probe_judge_fails_an_output_that_was_computed_from_a_different_seed():
    desc, other = toy_with_seed(20261026), toy_with_seed(7)
    fed = probe_judge.synthesize(other)
    wrong = probe_judge.synthesize(desc)  # 老种子的输出
    fed.files["c.out.01"] = wrong.files["c.out.01"]  # 输入是新种子的，输出却是老种子的和
    out = probe_judge.judge(desc, fed, PROBE_OPTIONS)
    assert (out.code, out.cls) == (1, "numeric_mismatch"), "\n".join(out.lines)
