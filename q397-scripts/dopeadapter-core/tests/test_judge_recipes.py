"""K 类判卷的「做法」：每个 kernel 的输入长度、有效前缀、参照、输入合同（tools/judge_recipes.py）。

登记的七个 kernel：

- 整块、每个 program 一段、带运行期 n 的 bf16 加（`add_block`、`add_grid`、`add_masked`）：与以前一样；
- f32 加（`add_masked_f32`）：KS1 的 VU 在 f32 上不是 IEEE，参照用核心的硬件位精确模型
  `dopeadapter.hwf32.hw_add`，不是主机的 float；
- `splat`：标量按 binary32 位型铺满，每行 `cols` 个，行间空隙保持哨兵字节，`.in0`、`.in1` 是空文件；
- `broadcast_kernel`：`y` 沿行方向铺成 M × N，`.in1` 只有 N 个元素；
- `where_kernel`：按 bool 条件（一元素一字节）选 f32 的位型，条件假取 +0.0。

判卷自己算参照，不调 triton-dope 的东西；这里每个参照都拿测试里**另一种写法**对一遍。
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))

import judge_eager_common as common  # noqa: E402
import judge_recipes as recipes  # noqa: E402
from dopeadapter import hwf32  # noqa: E402

FILL = 0xA5


def shape(kind, *, elements, extent=None, scalars=None, grid=(1, 1, 1), hint=None, name="c1"):
    return recipes.build_shape(
        kind,
        name=name,
        elements=elements,
        extent=extent if extent is not None else 1 << 20,
        scalars=scalars or {},
        grid=grid,
        hint=hint or {},
        fill=FILL,
    )


def f32(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def words32(data: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def bf16(*values: float) -> bytes:
    return b"".join(struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0])[2:] for v in values)


# ---- 哪个 kernel 用哪一种做法 ----


@pytest.mark.parametrize(
    ("kernel", "kind", "dtype"),
    [
        ("add_block", "add_bf16", "bf16"),
        ("add_grid", "add_bf16", "bf16"),
        ("add_masked", "add_bf16", "bf16"),
        ("add_masked_f32", "add_f32", "f32"),
        ("splat", "splat", "f32"),
        ("broadcast_kernel", "broadcast", "bf16"),
        ("where_kernel", "where", "f32"),
        (
            "vadd",
            "add_bf16",
            "bf16",
        ),  # 没登记的 kernel（②a 的 vadd、②b 与 ④ 的探针）：bf16 逐元素加，与以前一样
        ("probe", "add_bf16", "bf16"),
    ],
)
def test_each_registered_kernel_has_its_kind_and_the_others_are_plain_bf16_adds(kernel, kind, dtype):
    assert recipes.kind_of(kernel) == kind
    assert recipes.KIND_DTYPE[kind] == dtype


# ---- 长度与有效前缀（照 D 的做法表） ----


def test_add_files_are_two_equal_operands_of_the_element_width():
    for kind, width in (("add_bf16", 2), ("add_f32", 4)):
        s = shape(kind, elements=1040)
        assert (s.size_of("in0"), s.size_of("in1")) == (width * 1040, width * 1040)
        assert (s.size_of("want"), s.size_of("out"), s.valid) == (width * 1040,) * 3


def test_splat_has_empty_operands_and_a_valid_prefix_that_stops_after_the_last_rows_columns():
    # 8 行（grid 4 × 每个 program 2 行）× 512 列，行距 640：4 × ((8 − 1) × 640 + 512) = 19968 字节
    s = shape(
        "splat",
        elements=4096,
        scalars={"f32_val": 0x3F800000, "stride_row": 640},
        grid=(4, 1, 1),
        hint={"cols": 512},
    )
    assert (s.size_of("in0"), s.size_of("in1")) == (0, 0)
    assert s.valid == s.size_of("want") == s.size_of("out") == 19968


def test_broadcast_has_a_full_matrix_for_x_and_only_n_elements_for_y():
    s = shape("broadcast", elements=2048)  # 缺省 M = 32、N = 64
    assert (s.size_of("in0"), s.size_of("in1"), s.valid) == (2 * 2048, 2 * 64, 2 * 2048)
    t = shape("broadcast", elements=48 * 16, hint={"m": 48, "n": 16})  # 计划的 driver 段给的 M、N 不写死
    assert (t.size_of("in0"), t.size_of("in1"), t.valid) == (2 * 768, 2 * 16, 2 * 768)


def test_where_has_one_byte_per_condition_and_a_square_of_f32():
    s = shape("where", elements=1024)  # 缺省 BLOCK = 32
    assert (s.size_of("in0"), s.size_of("in1"), s.valid) == (32, 4 * 1024, 4 * 1024)
    t = shape("where", elements=16 * 16, hint={"block": 16})
    assert (t.size_of("in0"), t.size_of("in1"), t.valid) == (16, 4 * 256, 4 * 256)


# ---- 参照：判卷自己算，每个都拿另一种写法对一遍 ----


def test_bf16_add_is_what_it_always_was():
    s = shape("add_bf16", elements=3)
    a, b = bf16(1.0, 2.5, 100.0), bf16(0.5, 0.25, -100.0)
    assert s.reference(a, b) == bf16(1.5, 2.75, 0.0)


def test_f32_add_follows_the_hardware_model_not_the_host_float():
    s = shape("add_f32", elements=1)
    # 找一对 KS1 的 VU 与 IEEE 不同的操作数：f32 相加主机 float 与硬件模型不同，参照要跟硬件
    differs = None
    for exponent_gap in range(2, 30):
        a = 0x3F800000  # 1.0
        b = ((127 - exponent_gap) << 23) | 0x5A5A5A  # 比 1.0 小 2^-gap 量级、尾数满
        ieee = struct.unpack(
            "<I",
            struct.pack(
                "<f",
                struct.unpack("<f", struct.pack("<I", a))[0] + struct.unpack("<f", struct.pack("<I", b))[0],
            ),
        )[0]
        if hwf32.hw_add(a, b) != ieee:
            differs = (a, b, ieee)
            break
    assert differs is not None, "找不到硬件与 IEEE 不同的一对：换个搜法"
    a, b, ieee = differs
    got = words32(s.reference(struct.pack("<I", a), struct.pack("<I", b)))
    assert got == [hwf32.hw_add(a, b)] and got != [ieee]


def test_f32_add_without_the_core_package_is_blocked_not_replaced_by_something_else(monkeypatch):
    s = shape("add_f32", elements=1)
    monkeypatch.setitem(sys.modules, "dopeadapter", None)
    monkeypatch.setitem(sys.modules, "dopeadapter.hwf32", None)
    with pytest.raises(common.ReferenceUnavailable, match="hwf32"):
        s.reference(f32(1.0), f32(2.0))


def test_splat_rows_hold_the_scalar_bits_and_the_gap_between_rows_keeps_the_sentinel_byte():
    s = shape(
        "splat",
        elements=2 * 16 * 1,
        scalars={"f32_val": 0xC0490FDB, "stride_row": 32},
        grid=(1, 1, 1),
        hint={"cols": 16},
    )
    want = s.reference(b"", b"")
    value = struct.pack("<I", 0xC0490FDB)
    # 另一种写法：按字节位置逐个填
    expected = bytearray()
    for row in range(2):
        expected += value * 16
        if row == 0:
            expected += bytes([FILL]) * (4 * (32 - 16))  # 最后一行后面没有空隙：有效前缀到最后一行的最后一列
    assert want == bytes(expected) and len(want) == s.valid == 4 * ((2 - 1) * 32 + 16)


def test_splat_with_stride_equal_to_cols_has_no_gap():
    s = shape("splat", elements=2 * 16, scalars={"f32_val": 7, "stride_row": 16}, hint={"cols": 16})
    assert s.reference(b"", b"") == struct.pack("<I", 7) * 32


def test_broadcast_repeats_y_down_the_rows_and_ignores_x():
    s = shape("broadcast", elements=3 * 4, hint={"m": 3, "n": 4})
    x, y = bf16(*range(12)), bf16(9.0, 8.0, 7.0, 6.0)
    want = s.reference(x, y)
    assert want == b"".join(y for _ in range(3))
    assert s.reference(bf16(*([5.0] * 12)), y) == want  # x 不参与结果


def test_where_picks_a_where_the_condition_is_true_and_positive_zero_where_it_is_false():
    s = shape("where", elements=4 * 4, hint={"block": 4})
    cond = bytes([1, 0, 1, 0])
    data = f32(*[float(i + 1) for i in range(16)])
    want = words32(s.reference(cond, data))
    expected = [0] * 16
    for x in range(4):
        for y in range(4):
            if cond[y] == 1:
                expected[x * 4 + y] = words32(data)[x * 4 + y]
    assert want == expected
    assert all(word == 0 for index, word in enumerate(want) if cond[index % 4] == 0)  # 假：+0.0，位型是全 0


# ---- 输入合同 ----


def test_bf16_operands_must_be_finite_and_not_subnormal():
    s = shape("add_bf16", elements=2)
    assert s.operand_problems("c", bf16(1.0, 0.0), bf16(2.0, -0.0)) == []
    nan = struct.pack("<H", 0x7FC0) + bf16(1.0)
    problems = s.operand_problems("c", nan, bf16(1.0, 1.0))
    assert [p[:2] for p in problems] == [(2, "precondition")] and "nan" in problems[0][2]


def test_f32_operands_must_be_finite_and_not_subnormal():
    s = shape("add_f32", elements=2)
    assert s.operand_problems("c", f32(1.0, 0.0), f32(-3.5, 2.0)) == []
    subnormal = struct.pack("<I", 1) + f32(1.0)
    inf = struct.pack("<I", 0x7F800000) + f32(1.0)
    for bad, word in ((subnormal, "subnormal"), (inf, "inf")):
        problems = s.operand_problems("c", bad, f32(1.0, 1.0))
        assert [p[:2] for p in problems] == [(2, "precondition")] and word in problems[0][2]


def test_where_conditions_must_be_zero_or_one_bytes_and_the_data_finite():
    s = shape("where", elements=16, hint={"block": 4})
    assert s.operand_problems("c", bytes([0, 1, 1, 0]), f32(*range(16))) == []
    problems = s.operand_problems("c", bytes([0, 2, 1, 0]), f32(*range(16)))
    assert [p[:2] for p in problems] == [(2, "precondition")] and "条件" in problems[0][2]
    assert s.operand_problems("c", bytes([0, 1, 1, 0]), struct.pack("<I", 0x7FC00000) + f32(*range(15)))


def test_splat_has_no_operand_to_check():
    s = shape("splat", elements=32, scalars={"f32_val": 0, "stride_row": 16}, hint={"cols": 16})
    assert s.operand_problems("c", b"", b"") == [] and s.operand_floats(b"", b"") == []


def test_the_t1_contract_looks_at_the_float_operands_only():
    assert shape("add_bf16", elements=2).operand_floats(bf16(1.0, 2.0), bf16(3.0, 4.0)) == [
        [1.0, 2.0],
        [3.0, 4.0],
    ]
    assert shape("add_f32", elements=2).operand_floats(f32(1.0, 2.0), f32(3.0, 4.0)) == [
        [1.0, 2.0],
        [3.0, 4.0],
    ]
    w = shape("where", elements=4, hint={"block": 2})
    assert w.operand_floats(bytes([0, 1]), f32(1.0, 2.0, 3.0, 4.0)) == [[1.0, 2.0, 3.0, 4.0]]  # 条件字节不算
    b = shape("broadcast", elements=4, hint={"m": 2, "n": 2})
    assert b.operand_floats(bf16(1.0, 2.0, 3.0, 4.0), bf16(5.0, 6.0)) == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0]]


# ---- 差异的说法 ----


def test_a_difference_is_described_in_elements_of_the_kernels_own_width():
    s = shape("add_f32", elements=2)
    note = s.diff_note("case c", f32(1.0, 2.0), f32(1.0, 3.0))
    assert "下标 1" in note and "0x40000000" in note and "0x40400000" in note
    bf = shape("add_bf16", elements=2)
    assert "0x4000" in bf.diff_note("case c", bf16(1.0, 2.0), bf16(1.0, 3.0)) and "下标 1" in bf.diff_note(
        "case c", bf16(1.0, 2.0), bf16(1.0, 3.0)
    )
    assert "长度" in s.diff_note("case c", b"\0" * 4, b"\0" * 8)


# ---- 计划与做法对不上：用法类的毛病 ----

BAD = {
    "splat without cols": ("splat", dict(elements=32, scalars={"f32_val": 0, "stride_row": 16}), "cols"),
    "splat elements not a multiple of cols": (
        "splat",
        dict(elements=33, scalars={"f32_val": 0, "stride_row": 16}, hint={"cols": 16}),
        "elements 33 要是 cols 16 的整倍数",
    ),
    "splat grid does not match the rows": (
        "splat",
        dict(elements=32, scalars={"f32_val": 0, "stride_row": 16}, grid=(3, 1, 1), hint={"cols": 16}),
        "grid",
    ),
    "splat stride below cols": (
        "splat",
        dict(elements=32, scalars={"f32_val": 0, "stride_row": 8}, hint={"cols": 16}),
        "stride_row",
    ),
    "splat without its scalars": ("splat", dict(elements=32, hint={"cols": 16}), "f32_val"),
    "broadcast elements not M x N": ("broadcast", dict(elements=100), "M × N"),
    "where elements not block squared": ("where", dict(elements=100), "BLOCK"),
    "extent too small for the valid prefix": ("add_f32", dict(elements=100, extent=399), "extent"),
    "no elements": ("add_bf16", dict(elements=0), "elements"),
}


@pytest.mark.parametrize("name", list(BAD))
def test_a_case_that_does_not_fit_its_kernels_recipe_is_refused_naming_why(name):
    kind, kwargs, said = BAD[name]
    with pytest.raises(recipes.RecipeError, match=said):
        shape(kind, **kwargs)


def test_an_extent_that_just_fits_is_fine():
    shape("add_f32", elements=100, extent=400)
