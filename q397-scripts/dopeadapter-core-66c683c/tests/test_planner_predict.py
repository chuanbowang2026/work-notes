"""每步时间的预测（`dopeadapter.planner.predict`）：拆项照板内张量并行的性能模型。

T = T_mm + T_small + T_links + T_x + T_job + T_off + T_host，外加两个读权重的 DDR 下限（按 s1 探针带宽、
按两核同时搬的带宽）。

金样：
- 拆项的结构：八芯粒板 A 的单价、解码矩阵乘带宽取那块板性能模型脚本用的 92 GB/s 时，
  Qwen3-8B 解码批 1 短上下文 tp2 119.1–119.7、tp4 77.9–79.0、tp8 57.0–60.2 ms，与脚本逐档一致；
  板目录里的带宽改按本板实测折，不再借双芯粒板的 92；
- 双芯粒板：tp1 196.5、tp2 118.7（拆账标定，实测 204.55 与 121.65）；
- 读权重的下限：Qwen3-8B tp2 每颗每步读约 7.57 GB，双芯粒板按 s1 74.5 GB/s 是 101.6 ms，
  DDR 4400 的八芯粒板按 s1 55.8 GB/s 是 135.6 ms。
"""

from __future__ import annotations

import dataclasses

import pytest
from dopeadapter.planner import device, model, plan, predict
from dopeadapter.planner.device import Fact
from planner_support import config, headers

SPEC_8B = model.from_hf_config(config("qwen3_8b"))
READ_TP2 = 7570718720  # Qwen3-8B tp2 每颗每步读的线性层权重（chip0：多一个词表头面板）
READ_TP8 = 1895825408


def step(dev, chips, *, spec=SPEC_8B, weights=None):
    p = plan.plan(
        spec,
        dev,
        chips=chips,
        serve=plan.ServeLimits(max_model_len=4096),
        weights=headers("qwen3_8b") if weights is None and spec is SPEC_8B else weights,
    )
    return predict.predict(p)


def board_a(*, matmul=None):
    dev = device.board("ks1-8", ddr_mhz=6800, power_mode="unknown")
    if matmul is None:
        return dev
    assert dev.prices is not None
    prices = dataclasses.replace(
        dev.prices, matmul_gbps=Fact.of(matmul, "GB/s", "calibrated", "2026-11-18 脚本取的")
    )
    return dataclasses.replace(dev, prices=prices)


@pytest.mark.parametrize(("chips", "low", "high"), [(2, 119.1, 119.7), (4, 77.9, 79.0), (8, 57.0, 60.2)])
def test_the_breakdown_reproduces_the_eight_chip_performance_model(chips, low, high):
    s = step(board_a(matmul=92), chips)
    assert s.ms is not None
    assert s.ms[0] == pytest.approx(low, abs=0.06)
    assert s.ms[1] == pytest.approx(high, abs=0.06)


def test_board_a_reads_weights_at_its_own_bandwidth_not_the_two_chip_board_s():
    s = step(board_a(), 8)
    terms = {name: (lo, hi) for name, lo, hi, _ in s.terms}
    assert terms["T_mm"] == pytest.approx(
        (READ_TP8 / (76.5 * 92 / 74.5 * 1e6), READ_TP8 / (75.5 * 92 / 74.5 * 1e6))
    )
    assert terms["T_x"] == pytest.approx((145 * 0.036, 145 * 0.041))


def test_the_two_chip_board_calibration_brackets_the_model_numbers():
    one = step(device.board("ks1-2", power_mode="unknown"), 1)
    assert one.ms is not None and one.ms[0] == pytest.approx(196.5, abs=0.06) == one.ms[1]
    two = step(device.board("ks1-2", power_mode="unknown"), 2)
    assert two.ms is not None and two.ms[0] <= 118.7 <= two.ms[1]


def test_the_ddr_floors_of_reading_the_weights_once():
    two_chip = dict(
        (name, (lo, hi)) for name, lo, hi, _ in step(device.board("ks1-2", power_mode="unknown"), 2).floors
    )
    assert two_chip["s1"] == pytest.approx((READ_TP2 / 74.5e6,) * 2)  # 101.6 ms
    assert two_chip["two_core"] == pytest.approx((READ_TP2 / 97e6,) * 2)  # 78.0 ms
    b = device.board("ks1-8", ddr_mhz=4400, power_mode="low-power")
    slow = dict((name, (lo, hi)) for name, lo, hi, _ in step(b, 2).floors)
    assert slow["s1"] == pytest.approx((READ_TP2 / 55.9e6, READ_TP2 / 55.7e6))  # 135.4–135.9 ms
    assert slow["two_core"] == pytest.approx(
        (READ_TP2 / (55.9 * 97 / 74.5 * 1e6), READ_TP2 / (55.7 * 97 / 74.5 * 1e6))
    )


def test_floors_are_given_even_when_the_rest_cannot_be_predicted():
    sixteen = plan.plan(
        SPEC_8B,
        device.board("ks1-16", power_mode="unknown"),
        chips=16,
        serve=plan.ServeLimits(max_model_len=4096),
        weights=headers("qwen3_8b"),
    )
    s = predict.predict(sixteen)
    assert s.ms is None and s.missing  # 十六芯粒卡没有交换与作业的价
    assert [name for name, *_ in s.floors] == ["two_core"]  # 只有 ddrbw 的两核读数，没有 s1


def test_the_ddr_4400_board_predicts_with_borrowed_dispatch_prices_flagged():
    s = step(device.board("ks1-8", ddr_mhz=4400, power_mode="low-power"), 2)
    assert s.ms is not None
    kinds = {name: kind for name, _, _, kind in s.terms}
    assert kinds["T_job"] == kinds["T_host"] == "extrapolated"
    assert "外推" in s.basis


def test_a_power_mode_without_prices_predicts_nothing_and_says_why():
    s = step(device.board("ks1-8", ddr_mhz=6800, power_mode="performance"), 8)
    assert s.ms is None and s.floors == ()
    assert any("performance" in why for why in s.missing)


def test_a_quantized_model_reads_its_stored_bytes_and_is_labelled_extrapolated():
    fp8 = step(
        board_a(), 2, spec=model.from_hf_config(config("qwen3_8b_fp8")), weights=headers("qwen3_8b_fp8")
    )
    bf16 = step(board_a(), 2)
    assert fp8.ms is not None and bf16.ms is not None and fp8.ms[1] < bf16.ms[0]
    kinds = {name: kind for name, _, _, kind in fp8.terms}
    assert kinds["T_mm"] == kinds["T_small"] == kinds["T_links"] == "extrapolated"  # 量化 kernel 没标定
    assert "量化" in fp8.basis
    assert fp8.floors[0][1] < 0.6 * bf16.floors[0][1]


def test_other_models_are_labelled_as_extrapolated_from_the_qwen3_8b_calibration():
    llama = model.from_hf_config(config("llama31_8b"))
    s = step(board_a(), 8, spec=llama)
    assert s.ms is not None
    assert "推算" in s.basis and "Qwen3-8B" in s.basis


def test_chip_counts_without_a_calibration_take_the_nearest_lower_one_and_say_so():
    s = plan.plan(
        SPEC_8B,
        board_a(),
        chips=3,
        strategy="tp",
        serve=plan.ServeLimits(max_model_len=4096),
        weights=headers("qwen3_8b"),
    )
    # 3 颗切不开 8 个 KV 头：注意力整份；预测照样出，派发项按 N=2 的标定外推
    p = predict.predict(s)
    assert p.ms is not None
    assert "N=3" in p.basis
