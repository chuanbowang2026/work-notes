"""设备参数表（`dopeadapter.device_params`）的形状：每一项有类别、出处与说明，常量与表里的值一致，推得出的几项与来处一致。

数本身对不对另有两处核：核心自己定的（ELF 上限、作业数上限、指针对齐、网格）对设备层实际执行的，
见 tests/rt/test_device_params_runtime.py；docc 定的（片上缓冲、矩阵乘的字段宽度、带 mask 的块的行数）
对锁里钉的 docc 源码，那条测试在 triton-dope 里（锁钉的 docc 在那边）。
"""

import re
import subprocess
import sys

import pytest
from dopeadapter import device_params as dp

NAMES = [item.name for item in dp.PARAMS]


def test_the_table_has_the_items_the_adapters_read():
    # 接入层要的那几样，少一样就有人又去抄一份。
    wanted = {
        "vb_bytes",
        "gib0_bytes",
        "gib1_bytes",
        "gob_bytes",
        "cores_per_job",
        "max_elf_bytes",
        "ddr_read_align",
        "gemm_max_n_groups",
        "grid_axis_max",
        "job_device_us_empty",
        "masked_block_max_rows",
        "tile_max_elements",
        "ddr_block_bytes",
        "sram_bytes",
        "docc_stage_bytes",
    }
    assert wanted <= set(NAMES), sorted(wanted - set(NAMES))


def test_names_are_unique_snake_case_keys():
    assert len(NAMES) == len(set(NAMES)), [name for name in NAMES if NAMES.count(name) > 1]
    for name in NAMES:
        assert re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)*", name), name


@pytest.mark.parametrize("item", dp.PARAMS, ids=NAMES)
def test_every_item_is_a_module_constant_with_the_same_value(item):
    constant = item.name.upper()
    assert getattr(dp, constant) == item.value, constant
    assert constant in dp.__all__


@pytest.mark.parametrize("item", dp.PARAMS, ids=NAMES)
def test_every_item_has_a_positive_integer_value_a_unit_a_kind_a_source_and_a_note(item):
    assert type(item.value) is int and item.value > 0, item
    assert item.unit and item.unit.strip() == item.unit
    assert item.kind in dp.KINDS
    assert len(item.source) >= 10 and len(item.note) >= 10, item


@pytest.mark.parametrize("item", dp.by_kind(dp.MEASURED), ids=lambda item: item.name)
def test_a_measured_item_says_when_it_was_measured_and_what_was_seen(item):
    # 板上实测的要写明哪一次窗口（日期）、量到的数或现象，不是「据说」。
    assert re.search(r"20\d\d-\d\d-\d\d", item.source), item.source
    assert re.search(r"\d", item.source.split("：", 1)[-1]), item.source


@pytest.mark.parametrize("item", dp.by_kind(dp.COMPILER), ids=lambda item: item.name)
def test_a_compiler_item_points_at_the_compiler_source_or_is_derived_from_items_that_do(item):
    derived = re.fullmatch(r"([a-z0-9_]+) × ([a-z0-9_]+)", item.source)
    if derived:
        assert all(dp.param(name).kind == dp.COMPILER for name in derived.groups()), item.source
        return
    assert re.search(r"\b(docc|calcc|Triton)\b", item.source), item.source
    assert "crates/" in item.source or "calcc" in item.source, item.source


@pytest.mark.parametrize("item", dp.by_kind(dp.CONVENTION), ids=lambda item: item.name)
def test_a_convention_item_says_whose_convention_it_is(item):
    assert re.search(r"核心|FlagGems|triton-dope|torch-dope", item.source), item.source


def test_the_derived_items_agree_with_what_they_are_derived_from():
    assert dp.GEMM_MAX_N == dp.GEMM_MAX_N_GROUPS * dp.GEMM_N_GROUP_COLUMNS == 2032
    assert dp.GEMM_MAX_N_GROUPS == (1 << 7) - 1, "m.gemm 的 nn 是 7 位"
    assert dp.MAX_ELF_BYTES == (1 << 20) - (64 << 10) == 983040, "1 MiB 的槽减 64 KiB 的栈"
    assert dp.GIB1_SLOT_BYTES * 2 == dp.GIB1_BYTES, "GIB1 两个乒乓槽"
    assert dp.DDR_LINE_BYTES == 2 * dp.DDR_BLOCK_BYTES
    assert dp.GRID_AXIS_MAX == 2**31 - 1, "i32 的最大值"
    assert dp.DOCC_STAGE_BYTES < dp.SRAM_BYTES, "中转槽在 SRAM 里"
    # 块预算放得进 VB：即使整块按 f32 放，再加同样大的一份中间数组
    assert dp.TILE_MAX_ELEMENTS * 4 * 2 <= dp.VB_BYTES


def test_the_kinds_partition_the_table():
    parts = [dp.by_kind(kind) for kind in dp.KINDS]
    assert sum(len(part) for part in parts) == len(dp.PARAMS)
    assert {item.name for part in parts for item in part} == set(NAMES)
    assert all(part for part in parts), "三类都有"
    with pytest.raises(ValueError, match="measured"):
        dp.by_kind("guess")  # type: ignore[arg-type]


def test_param_looks_an_item_up_by_name_and_names_the_choices_when_it_is_missing():
    assert dp.param("vb_bytes").value == dp.VB_BYTES == 512 << 10
    with pytest.raises(KeyError) as caught:
        dp.param("vb_size")
    assert "vb_bytes" in str(caught.value) and "vb_size" in str(caught.value)


def test_items_are_frozen():
    with pytest.raises(AttributeError):
        dp.PARAMS[0].value = 1  # type: ignore[misc]


def test_all_lists_the_public_names_and_nothing_private():
    assert all(not name.startswith("_") for name in dp.__all__)
    assert len(dp.__all__) == len(set(dp.__all__))
    for name in dp.__all__:
        assert hasattr(dp, name), name


def test_importing_the_table_does_not_load_the_extension():
    # 接入层在编译期（没开设备、甚至没编核心扩展的环境）就要读它。
    code = (
        "import sys\n"
        "from dopeadapter import device_params\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('dopeadapter.'))\n"
        "assert loaded == ['dopeadapter.device_params'], loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
