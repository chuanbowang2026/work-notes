"""f32 硬件位精确模型 `dopeadapter.hwf32` 对第二次探针窗口板上读回的复现测试。

样本是 `tests/data/hwmodel/board_f2.bin`（出处、记录格式与校验和见同目录的 PROVENANCE）：
3085 条板上读回，来自 `v.add` / `v.sub` 的对齐平局、`v.ldexp` 溢出与 s32 ⇒ f32 的舍入、
`float_nan_mode` 为 1 与清 0 时各运算遇 NaN 的输出。模型要对每一条逐位复现；另有一组「变异必须变红」的测试：
把模型源码里决定某条规则的那一句改坏，样本就得抓得住，证明这批样本确实分得出模型对错，不是只会说「全过」。

参照只能用喂给板子的那份字节算：样本的输入就是板上读回记录里的输入，没有按种子重新生成。
"""

from __future__ import annotations

import hashlib
import inspect
import struct
import types
from collections import Counter
from pathlib import Path

import pytest
from dopeadapter import hwf32 as H

DATA = Path(__file__).resolve().parent / "data" / "hwmodel" / "board_f2.bin"
SOURCE = Path(H.__file__).read_text(encoding="utf-8")

#: 运算编号（PROVENANCE 里写的同一张表）。
ADD, SUB, LDEXP, S2F, F2BF, MUL, MAX, MIN, MA, FREXP = range(1, 11)

#: 每个（运算, float_nan_mode）的记录数：少读了一类、一类少读了几条，复现率照样 100%，只有这一条分得出。
EXPECTED = {
    (ADD, 0): 128,
    (ADD, 1): 640,
    (SUB, 0): 128,
    (SUB, 1): 640,
    (LDEXP, 0): 106,
    (LDEXP, 1): 234,
    (S2F, 1): 113,
    (F2BF, 0): 18,
    (F2BF, 1): 18,
    (MUL, 0): 128,
    (MUL, 1): 128,
    (MAX, 0): 128,
    (MAX, 1): 128,
    (MIN, 0): 128,
    (MIN, 1): 128,
    (MA, 0): 128,
    (MA, 1): 128,
    (FREXP, 0): 18,
    (FREXP, 1): 18,
}


def records() -> list[tuple[int, ...]]:
    """每条 28 字节：[运算, float_nan_mode, a, b, c, 板上的结果, 第二个结果]，七个小端 u32。"""
    data = DATA.read_bytes()
    assert len(data) % 28 == 0
    return [struct.unpack_from("<7I", data, 28 * i) for i in range(len(data) // 28)]


def run(module: types.ModuleType | object, record: tuple[int, ...]) -> tuple[int, int]:
    """模型（`module` 是 hwf32 或它的变异副本）对一条记录给出的（结果，第二个结果）。"""
    op, mode, a, b, c, _, _ = record
    m = module
    match op:
        case 1:
            return m.hw_add(a, b, nan_mode=mode), 0  # type: ignore[attr-defined]
        case 2:
            return m.hw_add(a, b, True, nan_mode=mode), 0  # type: ignore[attr-defined]
        case 3:
            return m.hw_ldexp(a, b, nan_mode=mode), 0  # type: ignore[attr-defined]
        case 4:
            return m.hw_s32_to_f32(a), 0  # type: ignore[attr-defined]
        case 5:
            return m.hw_f32_to_bf16(a, nan_mode=mode), 0  # type: ignore[attr-defined]
        case 6:
            return m.hw_mul(a, b, nan_mode=mode), 0  # type: ignore[attr-defined]
        case 7:
            return m.hw_max(a, b, nan_mode=mode), 0  # type: ignore[attr-defined]
        case 8:
            return m.hw_min(a, b, nan_mode=mode), 0  # type: ignore[attr-defined]
        case 9:
            return m.hw_ma("pp", a, b, c, nan_mode=mode), 0  # type: ignore[attr-defined]
        case 10:
            mantissa, exponent = m.hw_frexp(a, nan_mode=mode)  # type: ignore[attr-defined]
            return mantissa, exponent & 0xFFFFFFFF
    raise AssertionError(f"板上样本里没有这个运算：{op}")


def mismatches(module: types.ModuleType | object) -> list[tuple[int, ...]]:
    """模型与板上读回不符的记录。"""
    bad = []
    for record in records():
        want = (record[5], record[6] if record[0] == FREXP else 0)
        if run(module, record) != want:
            bad.append(record)
    return bad


def mutant(old: str, new: str, *, count: int = 1) -> types.ModuleType:
    """把模型源码里的一句改坏，当一个新模块跑：改不动（那一句不在了）就是测试自己出了毛病，不是模型没问题。"""
    assert SOURCE.count(old) >= 1, f"变异的锚点不在模型源码里了：{old!r}"
    module = types.ModuleType("hwf32_mutant")
    module.__dict__["__file__"] = H.__file__
    exec(compile(SOURCE.replace(old, new, count), "hwf32_mutant", "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------- 出处写在 PROVENANCE 里


def test_provenance_says_where_the_sample_came_from_and_how_to_read_it():
    text = (DATA.parent / "PROVENANCE").read_text(encoding="utf-8")
    for needle in (
        "board_f2.bin",
        "3085",
        "p19",
        "p21",
        "p22",
        "float_nan_mode",
        "[运算, float_nan_mode, a, b, c",
        "28 字节",
    ):
        assert needle in text, needle
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() in text  # 校验和表里有它


# ---------------------------------------------------------------- 复现


def test_the_sample_is_the_whole_second_window_readback_and_nothing_was_dropped():
    counts = Counter((record[0], record[1]) for record in records())
    assert dict(counts) == EXPECTED
    assert sum(EXPECTED.values()) == 3085


def test_the_model_reproduces_every_board_sample_bit_for_bit():
    bad = mismatches(H)
    shown = [
        f"运算 {r[0]} 模式 {r[1]}：a={r[2]:#010x} b={r[3]:#010x} c={r[4]:#010x} 板 {r[5]:#x}（{r[6]:#x}）"
        for r in bad[:8]
    ]
    assert not bad, f"{len(bad)} / 3085 条不符：\n" + "\n".join(shown)


@pytest.mark.parametrize("mode", [0, 1])
def test_each_nan_mode_is_reproduced_on_its_own(mode):
    """两种 float_nan_mode 各自逐位复现：只用其中一种的模型过不了另一种的样本。"""
    own = [r for r in records() if r[1] == mode]
    assert own and all(run(H, r) == (r[5], r[6] if r[0] == FREXP else 0) for r in own)


def test_nan_mode_defaults_to_one_everywhere_the_model_writes_a_nan_marker():
    """缺省 1：驱动开设备配成 1，序列都跑在模式 1；不给 nan_mode 的老调用方行为不变。"""
    for name in (
        "hw_add",
        "hw_sub",
        "hw_mul",
        "hw_ma",
        "hw_max",
        "hw_min",
        "hw_sel",
        "hw_ldexp",
        "hw_f32_to_bf16",
        "hw_frexp",
    ):
        parameter = inspect.signature(getattr(H, name)).parameters["nan_mode"]
        assert parameter.default == 1 and parameter.kind is inspect.Parameter.KEYWORD_ONLY, name
    assert H.hw_mul(0, H.INF) == 0 and H.hw_mul(0, H.INF, nan_mode=0) == H.QNAN


# ------------------------------------------ 第二次窗口定下的几条规则（单独断言，坏了一眼看出是哪条）


def test_f32_to_bf16_keeps_the_sign_of_a_nan():
    assert (H.hw_f32_to_bf16(0x7FC00000), H.hw_f32_to_bf16(0xFFC00000)) == (0x0000, 0x8000)
    assert (H.hw_f32_to_bf16(0x7FC00000, nan_mode=0), H.hw_f32_to_bf16(0xFFC00000, nan_mode=0)) == (
        0x7FC0,
        0xFFC0,
    )
    assert H.hw_f32_to_bf16(0x3F800000) == 0x3F80  # 不是 NaN 的照旧


def test_ldexp_of_a_positive_power_of_two_that_overflows_gives_plus_zero_for_a_large_n():
    one = 0x3F800000
    assert H.hw_ldexp(one, 1000) == 0 and H.hw_ldexp(one, 255) == H.INF  # n 大得 +0，n 小得 +inf
    assert H.hw_ldexp(0xBF800000, 1000) == 0xFF800000  # 负数得 −inf
    assert H.hw_ldexp(0x3FC00000, 1000) == H.INF  # 尾数不是恰为 1.0 的得 +inf
    assert H.hw_ldexp(one, 0x7FFFFFFF) == 0  # 老模型的单点特例（IEEE 应得 +inf）是这条规则的一个实例
    assert H.hw_ldexp(one, 1) == 0x40000000  # 没溢出的不受影响


def test_the_ldexp_threshold_is_pinned_by_the_samples_only_to_an_interval():
    """门限（biased 指数加 n）样本只定到 (509, 1001] 内：510 与 1001 都与全部样本相符，509 与 1002 不符。

    模型取 512；这条只核样本，要定下来就要再测一组 n 在 256 至 999 的。
    """
    assert H.LDEXP_ZERO_FROM == 512
    results = {}
    for threshold in (509, 510, 512, 1001, 1002):
        module = mutant(f"LDEXP_ZERO_FROM = {H.LDEXP_ZERO_FROM}", f"LDEXP_ZERO_FROM = {threshold}")
        results[threshold] = len(mismatches(module))
    assert results[509] > 0 and results[1002] > 0, results
    assert results[510] == results[512] == results[1001] == 0, results


def test_s32_to_f32_rounds_to_nearest_even():
    assert (
        H.hw_s32_to_f32(16777217) == 0x4B800000
    )  # 2^24 + 1 在正中间，取偶的 2^24（平局朝 +∞ 会得 2^24 + 2）
    assert H.hw_s32_to_f32(16777219) == 0x4B800002  # 2^24 + 3 也是平局，取偶得 2^24 + 4
    assert H.hw_s32_to_f32(0) == 0 and H.hw_s32_to_f32(0xFFFFFFFF) == 0xBF800000  # −1
    assert H.hw_s32_to_f32(0x80000000) == 0xCF000000  # INT_MIN 精确


def test_alignment_ties_round_toward_plus_infinity_with_a_four_sample_fit():
    # 小操作数为正 ⇒ 进一，为负 ⇒ 向零（p21 里 262 / 264 个平局如此）
    assert H.hw_add(0xA0618F4A, 0x13FF0000) == 0xA0618F49, "大操作数在源 1：板上进一"
    # m = 0、大操作数为负、小操作数为正的有效减法，板上不改大操作数：两格都是 32 边界上的修正（模型第 6 条，
    # 网格细一级）——加法这一格较大操作数在源 2，减法这一格较大操作数在源 1，门都开着
    assert H.hw_add(0x13FF0000, 0xA0618F4A) == 0xA0618F4A, "加法、大操作数在源 2：板上不改大操作数"
    assert H.hw_sub(0xC04A76A0, 0xB3FF0000) == 0xC04A76A0, "减法、大操作数在源 1：板上不改大操作数"


def test_frexp_gives_a_half_open_mantissa_and_the_exponent():
    assert H.hw_frexp(0x40000000) == (0x3F000000, 2)  # 2.0 = 0.5 · 2^2
    assert H.hw_frexp(0xC0A00000) == (0xBF200000, 3)  # −5.0 = −0.625 · 2^3
    assert (
        H.hw_frexp(0) == (0, 0)
        and H.hw_frexp(H.INF) == (H.INF, 0)
        and H.hw_frexp(0x00000001) == (0x3F000000, -148)
    )
    assert H.hw_frexp(H.QNAN) == (0, 0) and H.hw_frexp(H.QNAN, nan_mode=0) == (H.QNAN, 0)


def test_nan_markers_are_zero_in_mode_one_and_canonical_in_mode_zero():
    one, qnan, neg_qnan = 0x3F800000, H.QNAN, 0xFFC00000
    assert (H.hw_mul(0, H.INF), H.hw_max(neg_qnan, one), H.hw_sel(neg_qnan, one, 0)) == (
        0,
        0x80000000,
        0x80000000,
    )
    zero_mode = dict(nan_mode=0)
    assert H.hw_mul(0, H.INF, **zero_mode) == qnan
    assert H.hw_max(neg_qnan, one, **zero_mode) == neg_qnan and H.hw_min(qnan, one, **zero_mode) == qnan
    assert H.hw_sel(neg_qnan, one, 0, **zero_mode) == neg_qnan
    assert H.hw_add(qnan, one, **zero_mode) == qnan and H.hw_ma("pp", qnan, one, one, **zero_mode) == qnan
    assert H.hw_ldexp(qnan, 3, **zero_mode) == qnan


# ---------------------------------------------------------------- 变异必须变红


#: （名字, 源码里的原句, 改坏之后, 至少要有哪些运算不符）。锚点都是模型源码里决定那条规则的一句。
MUTANTS = [
    (
        "f32 ⇒ bf16 不保 NaN 的符号",
        "return ((x >> 16) & 0x8000) | (0 if nan_mode == 1 else 0x7FC0)",
        "return 0 if nan_mode == 1 else 0x7FC0",
        {F2BF},
    ),
    (
        "f32 ⇒ bf16 在模式 0 也给零",
        "return ((x >> 16) & 0x8000) | (0 if nan_mode == 1 else 0x7FC0)",
        "return (x >> 16) & 0x8000",
        {F2BF},
    ),
    ("ldexp 没有 +2^k 溢出得 +0 的规则", "LDEXP_ZERO_FROM = 512", "LDEXP_ZERO_FROM = 1 << 40", {LDEXP}),
    # 网格上的平局取偶与朝 +∞ 在结果上分不出（结果那一层的平局也朝 +∞，两层合起来是同一个结果），
    # 「平局取偶」是等价的写法，样本抓不住，这里不列；朝 −∞、一律进一、一律舍去都分得出。
    (
        "对齐的平局不分符号一律进一",
        "_rshift_tie(msml, shift, ssml == 0)",
        "_rshift_tie(msml, shift, True)",
        {ADD, SUB},
    ),
    (
        "对齐的平局一律舍去",
        "_rshift_tie(msml, shift, ssml == 0)",
        "_rshift_tie(msml, shift, False)",
        {ADD, SUB},
    ),
    ("没有 32 边界上的修正", "G += 32", "G += 0", {ADD, SUB}),
    ("没有 add 在 32 边界上的修正", "(xa >= xb if sub else xa < xb)", "(xa >= xb if sub else False)", {ADD}),
    (
        "32 边界修正不分大操作数在哪个源",
        "(xa >= xb if sub else xa < xb)",
        "True",
        {ADD, SUB},
    ),
    (
        "算术 NaN 标记不随 nan_mode 变",
        "return 0 if nan_mode == 1 else QNAN",
        "return 0",
        {ADD, SUB, MUL, MA, LDEXP, FREXP},
    ),
    (
        "保符号的 NaN 标记不随 nan_mode 变",
        "return (sign & SIGN) | (0 if nan_mode == 1 else QNAN)",
        "return sign & SIGN",
        {MAX, MIN},
    ),
    (
        "s32 ⇒ f32 平局朝 +∞",
        "return _round_rne(1 if v < 0 else 0, abs(v), 0)",
        "return pack_rnu(1 if v < 0 else 0, abs(v), 0)",
        {S2F},
    ),
    ("frexp 的指数差一", "(m & 0x7FFFFF), e + 24", "(m & 0x7FFFFF), e + 23", {FREXP}),
]


@pytest.mark.parametrize(("name", "old", "new", "ops"), MUTANTS, ids=[m[0] for m in MUTANTS])
def test_a_broken_rule_is_caught_by_the_board_sample(name, old, new, ops):
    bad = mismatches(mutant(old, new))
    assert bad, f"变异「{name}」没有被板上样本抓住"
    assert ops <= {record[0] for record in bad}, (name, sorted({record[0] for record in bad}))


def test_the_unmutated_copy_built_the_same_way_is_clean():
    """变异测试用的办法（改源码、当新模块跑）本身没毛病：一处不改拿到的副本逐位复现全部样本。"""
    module = types.ModuleType("hwf32_copy")
    exec(compile(SOURCE, "hwf32_copy", "exec"), module.__dict__)
    assert mismatches(module) == []
