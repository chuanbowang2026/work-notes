"""步骤 ④ 的计划文件：阶梯的几何（低处缓冲、指纹块、每阶的块）与计划里的 case 表怎么对上。

驱动（tools/m16_s4_ladder.py）与判卷（tools/judge_eager_k1.py）读同一份计划：几何只在计划加载处核一遍，
核不过是 PlanError（判 BLOCKED precondition），设备还没碰过。这里不开设备，也不要核心的扩展。
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))

import judge_eager_k1 as k1  # noqa: E402
import m16_s4_ladder as ladder  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
TOP_32G = 0x8_0A20_0000  # 每芯粒 32 GiB：容量 + 0x0A20_0000
RUNGS_32G = [
    0xC010_0000,
    0xFFFF_FF00,
    0x1_0001_0000,
    0x2_0000_0000,
    0x4_0000_0000,
    0x6_0000_0000,
    0x7_0000_0000,
    TOP_32G - MIB,
]


def plan_data(tmp_path: Path, top: int = TOP_32G) -> dict:
    """一份完整的 ④ 计划（K 计划的骨架加 ladder.plan_section 给的 case 表与 driver 段）。"""
    section = ladder.plan_section(pool_top=top)
    return {
        "gate": "s4",
        "kernel": "vadd",
        "dtype": "bf16",
        "expansion": "single",
        "recorded": {
            "kernel_id": "0x1f3a9c07",
            "elf_hash": "0x1 0x2",
            "kabi": {"version": 1, "max_words": 70, "ptr_end": "0x4000000000", "overlap": "writer_only"},
        },
        "sentinel": {"fill": "0xa5", "bytes": 512},
        **section,
    }


def load(tmp_path: Path, data: dict) -> k1.Plan:
    path = tmp_path / "plan-s4.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return k1.load_plan(path)


def rejected(tmp_path: Path, data: dict, needle: str) -> None:
    with pytest.raises(k1.PlanError) as caught:
        load(tmp_path, data)
    assert needle in str(caught.value), str(caught.value)


def test_the_default_section_for_a_32_gib_chiplet_is_the_ladder_in_the_plan_text(tmp_path):
    plan = load(tmp_path, plan_data(tmp_path))
    assert plan.ladder is not None
    assert [rung.addr for rung in plan.ladder.rungs] == RUNGS_32G
    assert not any(rung.beyond for rung in plan.ladder.rungs)
    assert plan.ladder.pool_base == 0xC000_0000 and plan.ladder.pool_top == TOP_32G
    # 每阶两个方向，由低到高、读在前写在后；case 名是方向加目标地址
    assert [case.name for case in plan.cases[:4]] == ["R_c0100000", "W_c0100000", "R_ffffff00", "W_ffffff00"]
    assert [(case.direction, case.rung) for case in plan.cases[-2:]] == [
        ("R", RUNGS_32G[-1]),
        ("W", RUNGS_32G[-1]),
    ]
    assert len(plan.cases) == 2 * len(RUNGS_32G)
    assert all(case.elements == 256 and case.extent == 512 and case.input == "t1" for case in plan.cases)


def test_the_fingerprints_are_one_per_gib_and_stay_a_mebibyte_away_from_every_block(tmp_path):
    plan = load(tmp_path, plan_data(tmp_path))
    assert plan.ladder is not None
    prints = plan.ladder.fingerprints
    assert len(prints) == 30 and prints[0] == 0xC100_0000 and prints[-1] == 0x8_0100_0000
    assert all(b - a == GIB for a, b in zip(prints, prints[1:], strict=False))
    blocks = plan.ladder.blocks(512)
    others = [block for block in blocks if block.role != "fingerprint"]
    for print_at in prints:
        for block in others:
            gap = max(block.start - (print_at + 512), print_at - (block.start + block.nbytes))
            assert gap >= MIB, (hex(print_at), block)


def test_the_cross_line_rung_is_one_8_kib_block_with_the_window_straddling_the_4_gib_line(tmp_path):
    plan = load(tmp_path, plan_data(tmp_path))
    assert plan.ladder is not None
    cross = plan.ladder.rungs[1]
    assert (cross.addr, cross.block_base, cross.block_bytes) == (0xFFFF_FF00, 0xFFFF_F000, 0x2000)
    assert cross.addr % 64 == 0 and cross.block_base < (1 << 32) < cross.addr + 512
    # 写那一半：c 的哨兵就是块里窗口之外的字节，前后各 0xF00
    write = plan.cases[3]
    assert (write.name, write.sentinel_lo, write.sentinel_hi) == ("W_ffffff00", 0xF00, 0xF00)
    # 普通的阶前后各 512 B；读那一半 c 在低处，哨兵取计划里的缺省
    normal = plan.cases[5]
    assert (normal.name, normal.sentinel_lo, normal.sentinel_hi) == ("W_100010000", 512, 512)
    assert plan.cases[2].sentinel_lo is None and plan.cases[2].sentinel_hi is None


def test_rungs_above_the_pool_top_are_listed_as_beyond_capacity_and_have_no_cases(tmp_path):
    top = 0x4_0A20_0000  # 每芯粒 16 GiB
    plan = load(tmp_path, plan_data(tmp_path, top))
    assert plan.ladder is not None
    by_addr = {rung.addr: rung.beyond for rung in plan.ladder.rungs}
    assert (
        by_addr[0x4_0000_0000] is False and by_addr[0x6_0000_0000] is True and by_addr[0x7_0000_0000] is True
    )
    assert by_addr[top - MIB] is False
    assert not any(case.rung in (0x6_0000_0000, 0x7_0000_0000) for case in plan.cases)
    assert len(plan.cases) == 2 * sum(not rung.beyond for rung in plan.ladder.rungs)


def test_a_case_for_a_rung_that_is_beyond_capacity_is_refused(tmp_path):
    data = plan_data(tmp_path, 0x4_0A20_0000)
    beyond = next(rung for rung in data["driver"]["ladder"]["rungs"] if rung.get("beyond"))
    data["cases"].append(
        {**data["cases"][-1], "name": f"R_{int(beyond['addr'], 16):x}", "rung": beyond["addr"]}
    )
    rejected(tmp_path, data, "case")


@pytest.mark.parametrize("capacity_gib", [8, 16, 24, 32, 48, 64])
def test_the_default_section_loads_for_every_board_size_and_the_top_rung_is_a_mebibyte_below_the_top(
    tmp_path, capacity_gib
):
    top = capacity_gib * GIB + 0x0A20_0000
    plan = load(tmp_path, plan_data(tmp_path, top))
    assert plan.ladder is not None
    runnable = [rung for rung in plan.ladder.rungs if not rung.beyond]
    assert runnable[-1].addr == top - MIB and runnable[0].addr == 0xC010_0000
    assert all(rung.addr > top - MIB for rung in plan.ladder.rungs if rung.beyond)
    assert plan.ladder.pool_bytes == top - 0xC000_0000 and plan.ladder.capacity_bytes == capacity_gib * GIB


def test_the_capacity_is_marked_as_an_estimate_unless_the_plan_says_it_was_read(tmp_path):
    plan = load(tmp_path, plan_data(tmp_path))
    assert plan.ladder is not None and plan.ladder.capacity_kind == "estimate"
    data = plan_data(tmp_path)
    data["driver"]["ladder"]["capacity"]["kind"] = "reading"
    assert load(tmp_path, data).ladder.capacity_kind == "reading"  # type: ignore[union-attr]
    data["driver"]["ladder"]["capacity"]["kind"] = "guess"
    rejected(tmp_path, data, "capacity")


def mutate(tmp_path: Path, edit) -> dict:
    data = plan_data(tmp_path)
    edit(data)
    return data


BAD = {
    "rungs not ascending": (
        lambda d: d["driver"]["ladder"]["rungs"].reverse(),
        "ladder.rungs 要按 addr 由低到高排",
    ),
    "a rung block overlaps the previous one": (
        lambda d: d["driver"]["ladder"]["rungs"][2].update(
            addr="0x100000100", block_base="0xfffff800", block_bytes="0x1000"
        ),
        "重叠",
    ),
    "window not inside its block": (
        lambda d: d["driver"]["ladder"]["rungs"][1].update(block_bytes="0xe00"),
        "窗口",
    ),
    "pointer not 64 aligned": (
        lambda d: d["driver"]["ladder"]["rungs"][2].update(addr="0x100000020"),
        "64",
    ),
    "block base not 512 aligned": (
        lambda d: d["driver"]["ladder"]["rungs"][2].update(block_base="0xfffffe20"),
        "块起址与长度要是 512",
    ),
    "a rung beyond the pool top that is not flagged": (
        lambda d: d["driver"]["ladder"]["rungs"].append({"addr": "0x900000000"}),
        "池区",
    ),
    "a rung flagged beyond that fits in the pool": (
        lambda d: d["driver"]["ladder"]["rungs"][3].update(beyond=True),
        "放得下",
    ),
    "fingerprint on top of a rung": (
        lambda d: d["driver"]["ladder"]["fingerprints"].__setitem__(1, "0x100000200"),
        "指纹",
    ),
    "fingerprint close to a rung but not on it": (
        lambda d: d["driver"]["ladder"]["fingerprints"].__setitem__(1, "0x100002000"),
        "至少要隔",
    ),
    "fingerprints repeat": (
        lambda d: d["driver"]["ladder"]["fingerprints"].__setitem__(
            1, d["driver"]["ladder"]["fingerprints"][0]
        ),
        "指纹",
    ),
    "fingerprint outside the pool": (
        lambda d: d["driver"]["ladder"]["fingerprints"].append("0x900000000"),
        "指纹",
    ),
    "fingerprint not 512 aligned": (
        lambda d: d["driver"]["ladder"]["fingerprints"].__setitem__(0, "0xc1000020"),
        "512",
    ),
    "pool base not the one the pool starts at": (
        lambda d: d["driver"]["ladder"].update(pool_bytes="0x100"),
        "池区",
    ),
    "a case for a rung that is not in the list": (
        lambda d: d["cases"].__setitem__(0, {**d["cases"][0], "rung": "0xc0200000", "name": "R_c0200000"}),
        "case",
    ),
    "a direction missing": (lambda d: d["cases"].pop(1), "case"),
    "cases out of order": (lambda d: d["cases"].reverse(), "case"),
    "a case name that is not direction plus target": (
        lambda d: d["cases"][0].update(name="read_low"),
        "case",
    ),
    "the cases are not the 512 byte vadd": (
        lambda d: [c.update(extent=1024) for c in d["cases"]],
        "extent",
    ),
    "a case without its direction": (lambda d: d["cases"][0].pop("dir"), "dir"),
}


@pytest.mark.parametrize("name", list(BAD))
def test_a_plan_whose_geometry_does_not_hold_together_is_refused_before_any_device_is_touched(tmp_path, name):
    edit, needle = BAD[name]
    rejected(tmp_path, mutate(tmp_path, edit), needle)


def test_the_other_gates_keep_their_plans_without_a_ladder_section(tmp_path):
    data = plan_data(tmp_path)
    data.pop("driver")
    for case in data["cases"]:
        for key in ("rung", "dir"):
            case.pop(key)
    data["cases"] = data["cases"][:2]
    data["cases"][0]["name"], data["cases"][1]["name"] = "a", "b"
    plan = load(tmp_path, data)
    assert plan.ladder is None and plan.cases[0].direction is None
    assert plan.cases[0].sentinel_lo is None  # 没有阶梯：哨兵取计划里统一的字节数


def test_the_printed_section_is_what_the_plan_loader_reads_and_prints_the_same_every_time(tmp_path, capsys):
    argv = ["--print-plan", "--pool-top", hex(TOP_32G)]
    assert ladder.main_print(argv) == 0
    first = capsys.readouterr().out
    assert ladder.main_print(argv) == 0
    assert capsys.readouterr().out == first
    section = json.loads(first)
    assert section == json.loads(json.dumps(ladder.plan_section(pool_top=TOP_32G)))
    data = plan_data(tmp_path)
    data.update(copy.deepcopy(section))
    assert len(load(tmp_path, data).cases) == 16
