"""模型 × N 的可行性表（`dopeadapter.planner.table` 与 `python -m dopeadapter.planner`）。

表由工具从真实 config 生成、不手写；表头写板型、功耗模式、限额、生成命令与每个输入的出处。
板上已经判卷过的格子（Qwen3-8B 的 tp=2、tp=4、tp=8）要判可行、可执行。
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

from dopeadapter.planner import device, plan, table
from planner_support import DATA

CONFIGS = DATA / "configs"
ROOT = pathlib.Path(__file__).resolve().parents[1]


def build(keys=None, chips=(1, 2, 4, 8, 16), board=None):
    models = table.load_configs([CONFIGS])
    if keys is not None:
        models = [m for m in models if m.key in keys]
    return table.build(
        models,
        board or device.board("ks1-8", ddr_mhz=6800, power_mode="unknown"),
        chips=chips,
        serve=plan.ServeLimits(max_model_len=32768, reserve=1536 << 20),
    )


def test_every_fixture_model_gets_a_row_without_raising():
    t = build()
    assert len(t.rows) == 22
    assert all(set(row.cells) == {1, 2, 4, 8, 16} or row.error for row in t.rows)


def test_the_cells_judged_on_the_board_are_feasible_and_executable():
    row = next(r for r in build(keys={"qwen3_8b"}).rows if r.key == "qwen3_8b")
    for n in (2, 4, 8):
        cell = row.cells[n]
        assert cell.plan.strategy == "tp" and cell.plan.executable, n
        assert cell.prediction is not None and cell.prediction.ms is not None
    eight = row.cells[8].prediction
    assert eight is not None and eight.ms is not None
    assert [name for name, *_ in eight.floors] == ["s1", "two_core"]
    assert 50 < eight.ms[0] < eight.ms[1] < 65


def test_chip_counts_past_the_board_are_design_coverage_on_a_generic_device():
    cell = next(r for r in build(keys={"qwen3_8b"}).rows if r.key == "qwen3_8b").cells[16]
    assert cell.plan.device.board == "generic" and cell.plan.executable
    assert cell.prediction is not None and cell.prediction.ms is None
    assert [name for name, *_ in cell.prediction.floors] == ["s1", "two_core"]  # 每颗的读带宽与芯粒数无关
    assert cell.coverage == "design"


def test_hybrids_are_named_not_planned():
    row = next(r for r in build(keys={"qwen3_next_80b"}).rows if r.key == "qwen3_next_80b")
    assert all(not cell.plan.executable for n, cell in row.cells.items() if n > 1)
    assert "不规划" in table.verdict(row.cells[8])


def test_markdown_carries_the_header_and_each_source():
    text = table.to_markdown(
        build(keys={"qwen3_8b", "qwen25_7b"}), command="python -m dopeadapter.planner table …"
    )
    assert (
        "ks1-8" in text
        and "DDR 6800" in text
        and "unknown" in text
        and "1536 MiB" in text
        and "32768" in text
    )
    assert "读权重下限" in text and "s1" in text and "两核" in text
    assert "python -m dopeadapter.planner table" in text
    assert "Qwen/Qwen3-8B@b968826d9c46" in text
    assert "qwen25_7b" in text and "attn" in text


def test_json_has_a_format_and_round_trips():
    data = table.to_json(build(keys={"qwen3_8b"}, chips=(2, 8)), command="x")
    assert (data["format"], data["version"]) == ("dopeadapter.feasibility_table", 1)
    json.loads(json.dumps(data, ensure_ascii=False))
    row = data["rows"][0]
    assert row["cells"]["8"]["plan"]["strategy"] == "tp"


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "dopeadapter.planner", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT / "python")},
        timeout=120,
    )


def test_the_cli_writes_a_table():
    done = run_cli(
        "table",
        "--configs",
        str(CONFIGS),
        "--board",
        "ks1-8",
        "--ddr-mhz",
        "6800",
        "--power-mode",
        "unknown",
        "--chips",
        "2,8",
        "--max-model-len",
        "4096",
    )
    assert done.returncode == 0, done.stderr
    assert "qwen3_8b" in done.stdout and "可行性表" in done.stdout


def test_the_cli_prints_one_plan_as_json():
    done = run_cli(
        "plan",
        "--config",
        str(CONFIGS / "qwen3_8b" / "config.json"),
        "--board",
        "ks1-8",
        "--ddr-mhz",
        "6800",
        "--power-mode",
        "unknown",
        "--chips",
        "8",
        "--max-model-len",
        "4096",
    )
    assert done.returncode == 0, done.stderr
    data = json.loads(done.stdout)
    assert data["format"] == "dopeadapter.parallel_plan" and data["strategy"] == "tp"
    assert data["prediction"]["ms"] is not None


def test_the_cli_rejects_an_unknown_board_by_name():
    done = run_cli("table", "--configs", str(CONFIGS), "--board", "ks1-99", "--power-mode", "unknown")
    assert done.returncode == 2
    assert "ks1-99" in done.stderr


def test_the_core_table_says_it_is_rule_level_and_marks_unchecked_capacity():
    t = build(keys={"qwen3_8b", "deepseek_v2_lite"}, chips=(1, 8))
    rows = {r.key: r for r in t.rows}
    assert table.verdict(rows["qwen3_8b"].cells[8]) == "规则可行（tp）"
    text = table.to_markdown(t, command="x")
    assert "执行侧" in text
    assert "容量没核" in text  # DeepSeek-V2-Lite 没有权重公式


def test_the_cli_refuses_a_board_kind_with_several_ddr_frequencies_when_not_told_which():
    done = run_cli("table", "--configs", str(CONFIGS), "--board", "ks1-8", "--power-mode", "unknown")
    assert done.returncode == 2
    assert "6800" in done.stderr and "4400" in done.stderr


def test_notes_about_the_board_are_said_once_in_the_header_not_in_every_cell():
    slow = device.board("ks1-8", ddr_mhz=4400, power_mode="low-power")
    assert slow.notes
    text = table.to_markdown(
        build(keys={"qwen3_8b", "llama31_8b"}, chips=(2, 8, 16), board=slow), command="x"
    )
    header, details = text.split("## 每格的问题与说明")
    for note in slow.notes:
        assert text.count(note) == 1 and note in header
    assert "通用设备" in header and "通用设备" not in details  # 设计覆盖那几列的设备说明也只说一次


def test_single_valued_numbers_are_printed_once_not_as_a_range():
    two_chip = device.board("ks1-2", power_mode="unknown")
    text = table.to_markdown(build(keys={"qwen3_8b"}, chips=(1, 2), board=two_chip), command="x")
    assert "s1 74.5 GB/s" in text and "74.5–74.5" not in text
    assert re.search(r"读权重下限 s1 \d+\.\d / 两核 \d+\.\d ms", text)
