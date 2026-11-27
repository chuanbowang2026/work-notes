"""f32 硬件位精确模型 `dopeadapter.hwf32` 对板上黄金的复现测试。

黄金是首个 f32 原语探针窗口里真板算出的结果（`tests/data/hwmodel/`，出处与校验和见 PROVENANCE）。每一行都是
「逐 lane 逐位相同」的断言；另有几条「改坏模型必须变红」的反例，证明这套黄金确实分得出模型对错；再有一组把
模型文档里的规则写成可读的例子（它们都被黄金覆盖，写出来是给读文档的人看的）。

参照只能用喂给板子的那份字节算：黄金的输入取自 `in.bin`，没有一处按种子重新生成。
"""

from __future__ import annotations

import hashlib
import re
import struct
from fractions import Fraction
from pathlib import Path

import hwmodel_golden as G
import pytest
from dopeadapter import hwf32 as H

DATA = Path(__file__).resolve().parent / "data" / "hwmodel"

EXPECTED_ROWS = {
    "v.add": 7808,
    "v.sub": 7808,
    "v.mul": 7808,
    "v.max": 1408,
    "v.min": 1408,
    "v.cmp f32→F32（12 变体）": 16896,
    "v.sel.vvm": 1408,
    "v.sel.vsm": 1408,
    "S8/U8 cmp → U1（outfmt 0，位打包）": 112,
    "S8/U8 cmp → PRED（outfmt 1，字节）": 112,
    "v.ldexp": 768,
    "v.dtypecvt f32→bf16": 512,
    "v.idiv（S32）": 896,
    "v.imod（S32）": 896,
    "v.multifunc 码 0（1/x，bf16 出）": 1024,
    "v.multifunc 码 2（1/√x，bf16 出）": 1024,
    "v.multifunc 码 0（混合符号，bf16 出）": 256,
    "p0_calib（加减乘，小整数）": 768,
    **{f"v.multifunc 码 {code} outfmt=F32 = bf16 展宽": 1024 for code in (0, 1, 2, 5)},
    **{
        f"ma_{form}": 1024
        for form in ("vvv_pp", "vvv_pn", "vvv_np", "vvv_nn", "s1_pp", "s1_np", "s2_pp", "s2_pn", "ss_pp")
    },
}


@pytest.fixture(scope="module")
def checks():
    return G.all_checks()


@pytest.fixture(scope="module")
def p8():
    return G.check_p8()


# ---------------------------------------------------------------- 黄金复现


def test_every_golden_row_is_reproduced_bit_for_bit(checks):
    bad = {name: (n - ok, bad[:3]) for name, (ok, n, bad) in checks.items() if ok != n}
    assert not bad, f"不符的行（不符 lane 数，例）：{bad}"


def test_no_golden_row_is_silently_dropped_or_shrunk(checks):
    """行的名字与每行的 lane 数都钉死：少读了一行、一行少读了几个 lane，复现率照样 100%，只有这一条分得出。"""
    assert {name: n for name, (_, n, _) in checks.items()} == EXPECTED_ROWS
    assert sum(EXPECTED_ROWS.values()) == 65632


def test_p8_composite_sequences_match_every_intermediate_register(p8):
    """软序列：几十条指令串起来，每个中间寄存器逐位相同。这批数据没有用来拟合模型，是独立验证。"""
    bad = {name: (n - ok, bad[:2]) for name, (ok, n, bad) in p8.items() if ok != n}
    assert not bad, bad
    assert len(p8) == 33 and all(n == 512 for _, n, _ in p8.values())  # 33 个寄存器 × 512 个 lane（4 行）


def test_residual_without_the_fit_rule_is_exactly_six():
    """关掉 m = 0 的拟合规则：p2 里恰 4 个、p8 里恰 2 个 lane 不符（全是 sub）。这 6 个是文档化的残差。"""
    p2 = G.residual_without_patch()
    assert len(p2) == 4 and all(row[0] == "sub" for row in p2)
    original = H.hw_add
    try:
        H.hw_add = lambda a, b, sub=False, patch=True: original(a, b, sub, patch=False)
        res = G.check_p8()
    finally:
        H.hw_add = original
    t4 = res["t4"]  # t4 = c − g：m = 0 的 sub，p8 里恰 2 个 lane 要靠拟合规则
    assert t4[1] - t4[0] == 2
    assert res["sqrt_out"][0] == res["sqrt_out"][1]  # 有效加减的 add 不受这条规则影响


# ---------------------------------------------------------------- 反例：黄金必须能抓住错的模型


def f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bits_of(x: float) -> int:
    """float 舍成 f32 位型（就近偶）；超出 f32 范围得 ±inf。"""
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000


def is_nan(bits: int) -> bool:
    return (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0


def ieee_add(a: int, b: int) -> int:
    """IEEE 754 的 f32 加：double 相加再舍成 f32 就是 f32 相加（53 位 ≥ 2 × 24 + 2，二次舍入无害）。"""
    return bits_of(f32(a) + f32(b))


def ieee_sub(a: int, b: int) -> int:
    return bits_of(f32(a) - f32(b))


def ieee_fused_ma(a: int, b: int, c: int) -> int:
    """融合乘加（a·b + c 一次舍入）：只用在下面那个三元组上，它的精确结果 2^−46 在 double 里是精确的。"""
    exact = Fraction(f32(a)) * Fraction(f32(b)) + Fraction(f32(c))
    return bits_of(float(exact))


@pytest.mark.parametrize("fn", ["add", "sub"])
def test_an_ieee_add_or_sub_is_caught(fn):
    """拿 IEEE 当模型：加、减各约 850 个 lane 与板不符（平局 505 + 尾巴 93 + …）。"""
    ieee = ieee_add if fn == "add" else ieee_sub
    bad = sum(1 for _, a, b, g in G.p2_lanes(fn) if ieee(a, b) != g and not is_nan(ieee(a, b)))
    assert bad > 800


def test_a_fused_multiply_add_is_caught_by_the_decisive_triple():
    a, b, c = 0x3F800001, 0x3F800001, 0xBF800002
    assert H.hw_ma("pp", a, b, c) == 0  # 板上 0
    assert ieee_fused_ma(a, b, c) == 0x28800000  # 融合得 2^−46
    board = [lane for lane in G.p1_lanes("ma_vvv_pp") if (lane[1], lane[2], lane[3]) == (a, b, c)]
    assert board and all(lane[4] == 0 for lane in board)  # 黄金里真有这个三元组，板上就是 0


def test_a_truncating_alignment_is_caught_by_p8():
    """对齐若改成向零截断，p8 的 sqrt 序列有 lane 不符。"""
    original = H.hw_add
    try:
        H.hw_add = lambda a, b, sub=False, patch=True: G.hw_add_variant(a, b, sub, "trunc", "trunc", True)
        res = G.check_p8()
    finally:
        H.hw_add = original
    assert res["sqrt_out"][1] - res["sqrt_out"][0] > 0


def test_fixed_guard_bits_are_caught():
    """保护位若固定 G = 8（不随指数低 5 位变），p2 的尾巴类有 > 100 个 lane 不符。"""
    original = H.window_guard_bits
    try:
        H.window_guard_bits = lambda x: 8
        bad = sum(
            1 for fn in ("add", "sub") for _, a, b, g in G.p2_lanes(fn) if H.hw_add(a, b, fn == "sub") != g
        )
    finally:
        H.window_guard_bits = original
    assert bad > 100


def test_the_fit_rule_needs_a_window_of_at_least_22_guard_bits():
    """拟合规则的窗口深度：数据只要求 G ≥ 22。20 就有 1 个 p2 的 lane 不符，22 与 40 都全吻合。"""

    def p2_mismatches(depth: int) -> int:
        return sum(
            G.hw_add_variant(a, b, fn == "sub", "rne", "rne", True, depth) != g
            for fn in ("add", "sub")
            for _, a, b, g in G.p2_lanes(fn)
        )

    assert (p2_mismatches(20), p2_mismatches(22), p2_mismatches(40)) == (1, 0, 0)


def test_a_model_that_returns_ieee_negative_zero_for_a_zero_product_is_caught():
    """乘的一条规则：有一个操作数是 ±0 一律 +0（IEEE 给 ±0）。改成 IEEE 的写法，有 96 个 lane 对不上。"""
    bad = 0
    for _, a, b, g in G.p2_lanes("mul"):
        if (a & 0x7FFFFFFF) == 0 or (b & 0x7FFFFFFF) == 0:
            ieee = bits_of(f32(a) * f32(b))
            bad += (not is_nan(ieee)) and ieee != g
    assert bad >= 96


# ---------------------------------------------------------------- 文档里的规则，写成可读的例子


ONE, TWO_M24 = 0x3F800000, 0x33800000  # 1.0、2^−24（正好是 1.0 与它的后继之间的平局）
NEG_ONE, NEG_TWO_M24 = 0xBF800000, 0xB3800000
QNAN, NEG_QNAN, NEG_ZERO = 0x7FC00000, 0xFFC00000, 0x80000000
INT_MAX, INT_MIN, NEG_ONE_I = 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF


def test_ties_round_toward_plus_infinity_not_to_even():
    assert H.hw_add(ONE, TWO_M24) == 0x3F800001  # IEEE 就近偶会得 1.0
    assert H.hw_add(NEG_ONE, NEG_TWO_M24) == NEG_ONE  # 负数的平局向零，同样是朝 +∞


def test_nan_operands_and_signed_zeros_give_positive_zero():
    assert H.hw_add(QNAN, ONE) == 0 and H.hw_sub(ONE, QNAN) == 0 and H.hw_mul(QNAN, ONE) == 0
    assert H.hw_mul(NEG_ZERO, ONE) == 0  # IEEE 会给 −0
    assert H.hw_add(NEG_ZERO, NEG_ZERO) == 0  # 从不产生 −0


def test_max_min_follow_ieee_for_numbers_and_give_a_signed_zero_for_nan():
    assert H.hw_max(0, NEG_ZERO) == 0 and H.hw_min(0, NEG_ZERO) == NEG_ZERO  # −0 < +0
    assert H.hw_max(QNAN, ONE) == 0 and H.hw_max(NEG_QNAN, ONE) == NEG_ZERO  # 取 NaN 的符号


def test_compare_keeps_nan_semantics_and_treats_the_two_zeros_as_equal():
    assert H.hw_cmp("ne", QNAN, ONE) and not H.hw_cmp("lt", QNAN, ONE)
    assert H.hw_cmp("eq", 0, NEG_ZERO)
    assert H.hw_cmp_f32out("lt", ONE, 0x40000000) == 0x3F800000  # 真是 1.0f，假是 0


def test_select_turns_a_chosen_nan_into_a_signed_zero():
    assert H.hw_sel(QNAN, ONE, 0) == 0 and H.hw_sel(NEG_QNAN, ONE, 0) == NEG_ZERO
    assert H.hw_sel(QNAN, ONE, 1) == ONE  # 没被选中的 NaN 不管


def test_ldexp_special_values():
    assert H.hw_ldexp(ONE, 1) == 0x40000000
    assert H.hw_ldexp(QNAN, 3) == 0  # IEEE 保 NaN
    assert H.hw_ldexp(ONE, INT_MAX) == 0  # 板测里唯一的单点特例（IEEE 应得 +inf）
    assert H.hw_ldexp(NEG_ONE, INT_MAX) == 0xFF800000


def test_integer_division_saturates_int_min_by_minus_one():
    assert H.hw_idiv(INT_MIN, NEG_ONE_I) == INT_MAX  # 不回绕
    assert H.hw_imod(INT_MIN, NEG_ONE_I) == 0
    assert H.hw_idiv(0xFFFFFFF9, 2) == 0xFFFFFFFD  # −7 / 2 = −3（向零截断）


def test_conversions_and_seeds():
    assert H.hw_f32_to_bf16(QNAN) == 0 and H.hw_f32_to_bf16(ONE) == 0x3F80  # NaN 得 0，不是 NaN
    assert H.hw_bf16_to_f32(0x3F80) == ONE
    assert H.hw_mf_rcp_bf16(0x4000) == 0x3F00  # 1 / 2
    assert H.hw_mf_rsqrt_bf16(0x4080) == 0x3F00  # 1 / √4


def test_mask_layouts():
    assert H.u1_layout([1, 0, 0, 0, 0, 0, 0, 0, 0, 1]) == bytes(
        [0x01, 0x02]
    )  # lane i = 第 i // 8 字节的第 i % 8 位
    assert H.pred_layout([1, 0, 1]) == bytes([1, 0, 1])


# ---------------------------------------------------------------- 黄金文件本身没被动过


def provenance_sums() -> dict[str, str]:
    table = {}
    for line in (DATA / "PROVENANCE").read_text(encoding="utf-8").splitlines():
        if match := re.fullmatch(r"([0-9a-f]{64})  (\S+)", line):
            table[match[2]] = match[1]
    return table


def test_the_golden_files_are_exactly_the_ones_provenance_lists_with_the_same_checksums():
    table = provenance_sums()
    on_disk = sorted(
        p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file() and p.name != "PROVENANCE"
    )
    assert sorted(table) == on_disk and len(on_disk) == 32
    for name, want in table.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == want, name


def test_no_golden_file_is_too_big_for_the_repo():
    assert max(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) < 2 * 1024 * 1024


def test_provenance_is_self_contained():
    """入库的文字不写本机路径、内网地址与账号。"""
    text = (DATA / "PROVENANCE").read_text(encoding="utf-8")
    for banned in ("/Users/", "/home/", ".cache", "192.168", "gitea", "npu0", "jamesg", "weijie"):
        assert banned not in text, banned
