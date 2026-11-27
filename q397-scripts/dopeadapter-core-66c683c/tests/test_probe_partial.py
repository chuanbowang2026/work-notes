"""探针判卷的 `--partial`：末发卡板之后，前面几发完成的数据还能读出来。

用 P5 的真探针说明（17 发）造证据：合成的证据是「板上全对」，再按「卡在第 k + 1 发」删掉后面各发的输出文件。
不加 `--partial` 时行为不变（证据不齐就是 BLOCKED evidence_incomplete，不出每发的结论词）；加了以后，
完成的发射照常出结论词，没完成的写「未判」与原因；关口的判定行：判了的发射里必过项不对是 FAIL numeric_mismatch
（板上算错比证据不齐更强，不被盖掉），否则是 BLOCKED evidence_incomplete；都不会是 PASS。
"""

from __future__ import annotations

import pytest
from probe_support import (
    ALL_ARG,
    NO_NUMERIC,
    PROBES,
    RIGHT,
    UNJUDGED,
    WRONG,
    cli,
    flip,
    judge,
    probe_desc,
    probe_judge,
    verdict,
    write_evidence,
)

PROBE = PROBES / "p5"
BUFFERS = ("pre", "mask", "post")  # P5 的三块缓冲：每次发射各读回一份
TOTAL = 17


def p5():
    return probe_desc.load(PROBE)


def stuck_after(done: int, issued: int | None = None):
    """第 done + 1 发卡住：前 done 发的输出文件都在，其后各发的都没有。

    launch_delta 写已发出的条数，缺省含卡住的那一发。
    """
    ev = probe_judge.synthesize(p5())
    for k in range(done + 1, TOTAL + 1):
        for name in BUFFERS:
            del ev.files[f"{name}.out.{k:02}"]
    ev.meta["launch_delta"] = str(min(done + 1, TOTAL) if issued is None else issued)
    return ev


def launch_lines(out):
    return [line for line in out.lines if line.startswith("  发射 ")]


def test_partial_judges_the_completed_launches_and_the_gate_is_blocked_not_pass():
    desc = p5()
    out = judge(desc, stuck_after(16), partial=True)
    assert (out.code, out.cls) == (2, "evidence_incomplete")
    assert out.per_launch == (RIGHT,) * 16 + (UNJUDGED,)
    assert out.conclusion == UNJUDGED  # 判了的都对、却没判全：不能说「板上对」
    assert out.lines[1] == (  # 发射数对不上记成 FAIL；判过的两项照常写 PASS，不是 SKIP
        "检查项：backend PASS；evidence PASS；launches FAIL；inputs PASS；sentinels PASS；outputs PASS"
    )
    lines = launch_lines(out)
    assert len(lines) == TOTAL
    for k, line in enumerate(lines[:16], 1):
        assert line.startswith(f"  发射 {k:02}（csr 1 {k}，valid = {k}）：{RIGHT}"), line
    assert lines[16].startswith("  发射 17（csr 1 4294967295")
    assert UNJUDGED in lines[16]
    assert "缺" in lines[16]
    assert "mask.out.17" in lines[16]
    # 补充里写清完成了几发、共几发、各发的结论
    assert out.note.startswith(
        "证据不齐，只判了前 16 发（说明里共 17 发，发射计数的增量 17）：板上对 16 发；发射 17 起没判"
    )


def test_without_partial_the_same_evidence_is_refused_as_before():
    out = judge(p5(), stuck_after(16))
    assert (out.code, out.cls, out.conclusion, out.per_launch) == (2, "evidence_incomplete", UNJUDGED, ())
    assert "证据文件不齐或长度不对" in out.note
    out = judge(p5(), stuck_after(16), partial=False)  # 显式写 False 也一样
    assert (out.code, out.cls, out.per_launch) == (2, "evidence_incomplete", ())


def test_partial_all_right_plus_a_missing_last_launch_is_blocked():
    out = judge(
        p5(), stuck_after(16), tuple(probe_judge.ITEMS), partial=True
    )  # 数值项也是必过项，判了的却都对
    assert (out.code, out.cls) == (2, "evidence_incomplete")
    assert out.conclusion == UNJUDGED


def test_partial_one_wrong_launch_plus_a_missing_last_launch_is_fail():
    desc = p5()
    ev = stuck_after(16)
    flip(ev, "mask.out.03")  # valid = 3
    out = judge(
        desc, ev, tuple(probe_judge.ITEMS), partial=True
    )  # 板上算错比证据不齐更强：必过项不对仍是 FAIL
    assert (out.code, out.cls) == (1, "numeric_mismatch")
    assert out.per_launch == (RIGHT, RIGHT, WRONG) + (RIGHT,) * 13 + (UNJUDGED,)
    assert out.conclusion == WRONG
    assert "valid = 3" in launch_lines(out)[2]
    assert out.note.startswith(
        "必过项 outputs 不对：证据不齐，只判了前 16 发（说明里共 17 发，发射计数的增量 17）"
    )
    assert "板上不对 1 发（发射 03）" in out.note  # 点明哪几发不对
    assert "发射 17 起没判" in out.note


def test_partial_wrong_launch_is_only_a_conclusion_when_the_numeric_items_are_not_required():
    desc = p5()
    ev = stuck_after(16)
    flip(ev, "mask.out.03")
    out = judge(desc, ev, NO_NUMERIC, partial=True)  # P5 在窗口里的必过清单：没有数值项
    assert (out.code, out.cls) == (2, "evidence_incomplete")  # 不是 FAIL，也不是 PASS
    assert out.conclusion == WRONG  # 任一发不对，写法表的 M 行就是板上不对：已经定了
    assert out.per_launch == (RIGHT, RIGHT, WRONG) + (RIGHT,) * 13 + (UNJUDGED,)
    assert out.note.startswith("证据不齐，只判了前 16 发")
    assert "板上不对 1 发（发射 03）" in out.note


def test_partial_a_wrong_sentinel_is_a_required_numeric_failure_too():
    desc = p5()
    ev = stuck_after(16)
    flip(ev, "post.out.05")  # 哨兵被改
    out = judge(desc, ev, tuple(probe_judge.ITEMS), partial=True)
    assert (out.code, out.cls) == (1, "numeric_mismatch")
    assert out.note.startswith("必过项 sentinels 不对：证据不齐，只判了前 16 发")
    assert out.per_launch.index(WRONG) == 4
    assert "板上不对 1 发（发射 05）" in out.note


def test_partial_a_skipped_required_item_keeps_the_gate_blocked_even_with_a_wrong_launch():
    text = (PROBES / "_toy" / "probe.txt").read_text(encoding="utf-8")
    three = text.replace("layout = guard 32 sentinel\n", "").replace("sentinels = 0xA5\n", "")  # 没有哨兵缓冲
    three = three.replace("launches = csr 1 1\n", "launches = csr 1 1\n" * 3)
    desc = probe_desc.parse(three)
    ev = probe_judge.synthesize(desc)
    del ev.files["c.out.03"]  # 第 3 发没读回来
    ev.meta["launch_delta"] = "3"
    flip(ev, "c.out.01")
    blocked = judge(
        desc, ev, tuple(probe_judge.ITEMS), partial=True
    )  # sentinels 是必过项，却没有哨兵缓冲：被跳过
    assert (blocked.code, blocked.cls) == (2, "evidence_incomplete")
    assert "必过项被跳过：sentinels" in blocked.note
    required = tuple(item for item in probe_judge.ITEMS if item != "sentinels")
    out = judge(desc, ev, required, partial=True)  # 必过项里没有被跳过的了，第 1 发又不对：FAIL
    assert (out.code, out.cls) == (1, "numeric_mismatch")


def test_partial_ignores_the_files_of_a_launch_that_was_only_half_read_back():
    desc = p5()
    ev = stuck_after(16, issued=17)
    ev.files["pre.out.17"] = bytes(512)  # 第 17 发读回到一半：pre、mask 写了，post 没来得及
    ev.files["mask.out.17"] = bytes(512)
    out = judge(desc, ev, partial=True)
    assert out.per_launch == (RIGHT,) * 16 + (UNJUDGED,)
    last = launch_lines(out)[16]
    assert "post.out.17" in last
    assert "mask.out.17" not in last  # 缺的只有 post.out.17


def test_partial_stops_at_the_first_incomplete_launch_even_if_later_files_exist():
    desc = p5()
    ev = probe_judge.synthesize(desc)
    ev.files["mask.out.10"] = ev.files["mask.out.10"][:16]  # 第 10 发的输出写了一半：长度不对
    out = judge(desc, ev, partial=True)
    assert out.per_launch == (RIGHT,) * 9 + (UNJUDGED,) * 8  # 发射是顺序的：断了的证据，后面的齐全也不拿来判
    lines = launch_lines(out)
    assert "mask.out.10" in lines[9]
    assert all("前面的发射没完成" in line for line in lines[10:])
    assert "证据不齐，只判了前 9 发" in out.note


def test_partial_with_no_completed_launch_says_so():
    desc = p5()
    out = judge(desc, stuck_after(0), partial=True)
    assert (out.code, out.cls, out.conclusion) == (2, "evidence_incomplete", UNJUDGED)
    assert out.per_launch == (UNJUDGED,) * TOTAL
    assert "证据不齐，没有一发完成" in out.note
    assert "sentinels SKIP；outputs SKIP" in out.lines[1]  # 一发也没判：数值两项是 SKIP，不是 PASS


@pytest.mark.parametrize("issued", [16, 17])
def test_partial_accepts_a_launch_count_with_or_without_the_stuck_launch(issued):
    out = judge(p5(), stuck_after(16, issued=issued), partial=True)
    assert out.per_launch == (RIGHT,) * 16 + (UNJUDGED,)
    assert (out.code, out.cls) == (2, "evidence_incomplete")


@pytest.mark.parametrize(
    ("issued", "word"),
    [(10, "对不上"), (18, "多于预期")],
    ids=["fewer than the completed launches", "more than planned"],
)
def test_partial_refuses_a_launch_count_that_contradicts_the_files(issued, word):
    out = judge(p5(), stuck_after(16, issued=issued), partial=True)
    assert (out.code, out.cls, out.conclusion, out.per_launch) == (2, "evidence_incomplete", UNJUDGED, ())
    assert word in out.note


def test_partial_on_complete_evidence_is_the_same_as_not_asking_for_it():
    desc = p5()
    ev = probe_judge.synthesize(desc)
    plain, asked = judge(desc, ev), judge(desc, ev, partial=True)
    assert (
        (plain.code, plain.cls, plain.per_launch)
        == (asked.code, asked.cls, asked.per_launch)
        == (
            0,
            "ok",
            (RIGHT,) * TOTAL,
        )
    )
    flip(ev, "mask.out.05")
    plain, asked = judge(desc, ev), judge(desc, ev, partial=True)  # 点了数值项：齐全的证据里不对，照样是 FAIL
    assert (plain.code, plain.cls) == (asked.code, asked.cls) == (1, "numeric_mismatch")


def test_partial_still_needs_the_backend_the_inputs_and_the_meta():
    desc = p5()
    fake = stuck_after(16)
    fake.meta["backend"] = "fake"
    out = judge(desc, fake, partial=True)
    assert (out.code, out.cls) == (1, "backend_mismatch")  # 假后端的证据不因为 --partial 就收
    no_input = stuck_after(16)
    del no_input.files["mask.in"]
    out = judge(desc, no_input, partial=True)
    assert (out.code, out.cls) == (2, "evidence_incomplete")
    assert "mask.in" in out.note  # 上传的输入是先落盘的：连它都没有，什么也判不了
    no_meta = stuck_after(16)
    no_meta.meta.clear()
    out = judge(desc, no_meta, partial=True)
    assert (out.code, out.cls) == (2, "evidence_incomplete")


def test_partial_verdict_note_stays_within_the_limit_and_keeps_the_scope():
    desc = p5()
    ev = stuck_after(16)
    for k in range(1, 13):
        flip(ev, f"mask.out.{k:02}")  # 12 发都不对：逐发列出来写不下，补充要截断，结论范围一个字不丢
    out = judge(desc, ev, partial=True)
    assert (out.code, out.cls) == (1, "numeric_mismatch")  # 必过项不对：FAIL，补充照样守住上限
    assert len(out.note) <= probe_judge.NOTE_LIMIT
    assert out.note.endswith(
        f"结论 {desc.id}：{WRONG}；后端 dort；跳过 0 项；必过 {' '.join(probe_judge.ITEMS)}"
    )
    assert out.per_launch.count(WRONG) == 12


def test_partial_on_the_command_line_lists_every_launch_and_ends_with_blocked_or_fail(tmp_path):
    evidence = write_evidence(stuck_after(16), tmp_path / "ev")
    result = cli(PROBE, evidence, "--require", ALL_ARG, "--partial")
    assert verdict(result) == ("BLOCKED", "evidence_incomplete", 2)
    assert len([ln for ln in result.stdout.splitlines() if ln.startswith("  发射 ")]) == TOTAL
    assert "证据不齐，只判了前 16 发" in result.stdout.splitlines()[-1]
    plain = cli(PROBE, evidence, "--require", ALL_ARG)  # 不加 --partial：行为不变，不出每发的结论词
    assert verdict(plain) == ("BLOCKED", "evidence_incomplete", 2)
    assert not any(ln.startswith("  发射 ") for ln in plain.stdout.splitlines())
    ev = stuck_after(16)
    flip(ev, "mask.out.03")
    wrong = write_evidence(ev, tmp_path / "wrong")
    result = cli(
        PROBE, wrong, "--require", ALL_ARG, "--partial"
    )  # 数值项是必过项，判了的又有不对：FAIL，退出码 1
    assert verdict(result) == ("FAIL", "numeric_mismatch", 1)
    assert "板上不对 1 发（发射 03）" in result.stdout.splitlines()[-1]
    result = cli(PROBE, wrong, "--require", ",".join(NO_NUMERIC), "--partial")  # 数值项不是必过项：只是结论词
    assert verdict(result) == ("BLOCKED", "evidence_incomplete", 2)


def test_partial_cannot_be_combined_with_the_self_test():
    result = cli("--self-test", "--partial", PROBE)
    assert verdict(result)[:2] == ("BLOCKED", "precondition")
    assert "--partial 只用于判证据，不能与 --self-test 同用" in result.stdout


def test_the_help_text_explains_partial():
    result = cli("--help")
    assert result.returncode == 0
    text = "".join(result.stdout.split())  # argparse 会在中文中间折行：去掉空白再比
    assert "--partial" in text
    assert "必过项不对是FAILnumeric_mismatch，否则BLOCKEDevidence_incomplete，不会是PASS" in text
