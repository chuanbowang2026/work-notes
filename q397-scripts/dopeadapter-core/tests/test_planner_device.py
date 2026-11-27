"""设备模型（`dopeadapter.planner.device`）：

芯粒族常量；板目录（板型按 DDR 频率分开，每个数带类别、出处与功耗模式；受带宽支配的价按本板实测的带宽算、
不在板子之间借）；按 N 取单价；开设备后的核对。
"""

from __future__ import annotations

import re

import pytest
from dopeadapter.planner import device
from dopeadapter.planner.device import Fact

S1_NPU3, MATMUL_NPU3, TWO_CORE_NPU3 = 74.5, 92.0, 97.0


def test_a_fact_carries_kind_source_and_power_mode():
    fact = Fact.of(92, "GB/s", "calibrated", "某日某板的读数", power_mode="unknown")
    assert (fact.low, fact.high, fact.mid) == (92, 92, 92)
    with pytest.raises(ValueError, match="类别"):
        Fact.of(1, "µs", "guessed", "x")
    with pytest.raises(ValueError, match="功耗模式"):
        Fact.of(1, "µs", "measured", "x", power_mode="turbo")
    with pytest.raises(ValueError, match="出处"):
        Fact.of(1, "µs", "measured", "")
    with pytest.raises(ValueError, match="低"):
        Fact(5, 4, "µs", "measured", "x")


def test_the_ks1_chiplet_family_rules_are_the_d2d_ones():
    rules = device.KS1_D2D
    assert (rules.align, rules.granule, rules.receive_max) == (1024, 64, 0xFFFF)
    assert device.MAX_TP == 16


def test_the_catalog_has_the_three_board_kinds_split_by_ddr_frequency():
    assert set(device.boards()) >= {"ks1-2", "ks1-8", "ks1-16"}
    assert device.board_variants("ks1-2") == (6400,)
    assert device.board_variants("ks1-8") == (6800, 4400)
    a = device.board("ks1-8", ddr_mhz=6800, power_mode="unknown")
    assert (a.chips, a.chip_ddr_bytes, a.pool_bytes, a.ddr_mhz) == (8, 32 << 30, 31308382208, 6800)
    assert a.product == "KS1-CCL2-128-P"
    assert a.prices is not None and a.power_mode == "unknown"


def test_a_board_kind_with_several_ddr_frequencies_has_to_be_told_which():
    with pytest.raises(ValueError, match="6800.*4400"):
        device.board("ks1-8", power_mode="unknown")
    with pytest.raises(ValueError, match="5200"):
        device.board("ks1-8", ddr_mhz=5200, power_mode="unknown")
    assert device.board("ks1-2", power_mode="unknown").ddr_mhz == 6400  # 只有一种时不用给


def test_the_ddr_frequency_is_what_the_board_reported():
    for kind, ddr in (("ks1-2", 6400), ("ks1-8", 6800), ("ks1-8", 4400)):
        reported = dict(device.board_reported(kind)[ddr])
        fact = reported["ddr_mhz"]
        assert (fact.low, fact.kind) == (ddr, "reported")
        assert "ddr_frequency" in fact.source and re.search(r"20\d\d-\d\d-\d\d", fact.source)


def test_every_fact_says_when_and_measured_ones_say_under_which_firmware():
    for kind in device.boards():
        for (ddr, mode), facts in device.board_facts(kind).items():
            for name, fact in facts:
                assert fact.power_mode == mode, (kind, ddr, name)
                assert re.search(r"20\d\d-\d\d-\d\d", fact.source), (kind, ddr, name, fact.source)
                if fact.kind == "measured":
                    assert "固件" in fact.source or "DeviceRT" in fact.source, (kind, ddr, name, fact.source)


def test_bandwidth_prices_come_from_the_board_s_own_s1_reading_not_another_board():
    two = device.board("ks1-2", power_mode="unknown").prices
    assert (
        two is not None
        and two.ddr_gbps is not None
        and two.matmul_gbps is not None
        and two.two_core_gbps is not None
    )
    assert (two.ddr_gbps.low, two.matmul_gbps.low, two.two_core_gbps.low) == (
        S1_NPU3,
        MATMUL_NPU3,
        TWO_CORE_NPU3,
    )
    a = device.board("ks1-8", ddr_mhz=6800, power_mode="unknown").prices
    assert a is not None and a.matmul_gbps is not None and a.two_core_gbps is not None
    assert (a.matmul_gbps.low, a.matmul_gbps.high) == pytest.approx(
        (75.5 * MATMUL_NPU3 / S1_NPU3, 76.5 * MATMUL_NPU3 / S1_NPU3)
    )
    assert (a.two_core_gbps.low, a.two_core_gbps.high) == pytest.approx(
        (75.5 * TWO_CORE_NPU3 / S1_NPU3, 76.5 * TWO_CORE_NPU3 / S1_NPU3)
    )
    assert a.matmul_gbps.kind == "calibrated" and "本板" in a.matmul_gbps.source


def test_the_ddr_4400_board_prices_are_its_own_low_power_readings():
    b = device.board("ks1-8", ddr_mhz=4400, power_mode="low-power")
    p = b.prices
    assert p is not None
    assert p.ddr_gbps is not None and (p.ddr_gbps.low, p.ddr_gbps.high) == (55.7, 55.9)
    assert p.matmul_gbps is not None and p.matmul_gbps.low == pytest.approx(55.7 * MATMUL_NPU3 / S1_NPU3)
    assert [(n, (f.low, f.high)) for n, f in p.xchg_us] == [
        (2, (20.7, 23.7)),
        (3, (21.3, 23.0)),
        (4, (22.0, 24.4)),
        (8, (27.9, 35.1)),
    ]
    assert [(n, f.low) for n, f in p.job_probe_us] == [(2, 106.9), (3, 129.6), (4, 152.5), (8, 246.0)]
    assert p.gather0_us is not None and p.gather0_us.low == 19.2
    assert p.section_probe_us is not None and (p.section_probe_us.low, p.section_probe_us.high) == (
        28.2,
        28.5,
    )
    for _, fact in p.facts():
        assert fact.power_mode == "low-power"
        if fact.kind == "measured":
            assert "厂商工具读作 low-power" in fact.source and "我方 DRT 不切时钟" in fact.source
    assert any("31" in note and "带宽" in note for note in b.notes)


def test_dispatch_prices_borrowed_from_another_board_are_labelled_extrapolated():
    p = device.board("ks1-8", ddr_mhz=4400, power_mode="low-power").prices
    assert p is not None
    job = p.job_product(2)
    assert job is not None and job.kind == "extrapolated" and "双芯粒板" in job.source
    host = p.host_step_ms
    assert host is not None and host.kind == "extrapolated"


def test_prices_of_a_power_mode_nobody_measured_are_absent_not_borrowed():
    perf = device.board("ks1-8", ddr_mhz=6800, power_mode="performance")
    assert perf.prices is None
    assert any("performance" in note for note in perf.notes)


def test_the_sixteen_chip_card_has_a_two_core_reading_but_no_s1_one():
    sixteen = device.board("ks1-16", power_mode="unknown")
    p = sixteen.prices
    assert sixteen.ddr_mhz is None
    assert p is not None and p.ddr_gbps is None and p.matmul_gbps is None  # 方法不同（ddrbw），不折成 s1
    assert p.two_core_gbps is not None and (p.two_core_gbps.low, p.two_core_gbps.kind) == (89.3, "measured")


def test_exchange_prices_by_chip_count():
    prices = device.board("ks1-8", ddr_mhz=6800, power_mode="unknown").prices
    assert prices is not None
    two, four, eight = prices.xchg(2), prices.xchg(4), prices.xchg(8)
    assert two is not None and (two.low, two.high, two.kind) == (32, 32, "measured")
    assert four is not None and (four.low, four.high) == (31, 35)
    assert eight is not None and (eight.low, eight.high) == (36, 41)
    sixteen = prices.xchg(16)
    assert sixteen is not None and sixteen.kind == "extrapolated" and sixteen.low == sixteen.high == 41
    six = prices.xchg(6)
    assert six is not None and six.kind == "extrapolated" and (six.low, six.high) == (36, 41)


def test_job_prices_follow_the_probe_line_and_extrapolate_past_eight():
    prices = device.board("ks1-8", ddr_mhz=6800, power_mode="unknown").prices
    assert prices is not None
    for n, want in ((2, 245.0), (4, 245.0 + 197.8 - 138.4), (8, 245.0 + 312.8 - 138.4)):
        job = prices.job_product(n)
        assert job is not None and job.low == pytest.approx(want) and job.high == pytest.approx(want)
    sixteen = prices.job_probe(16)
    assert sixteen is not None and sixteen.kind == "extrapolated"
    assert sixteen.mid == pytest.approx(545.0, abs=1.0)  # 每多一颗约 29 µs，从 N=2/3/4/8 四点的直线外推


def test_a_generic_device_has_rules_and_capacity_but_no_prices():
    generic = device.generic(chips=8, pool_bytes=29 << 30)
    assert (generic.board, generic.chips, generic.pool_bytes, generic.prices, generic.ddr_mhz) == (
        "generic",
        8,
        29 << 30,
        None,
        None,
    )
    assert generic.d2d == device.KS1_D2D


def test_the_pool_can_be_overridden_by_the_deployment():
    eight = device.board("ks1-8", ddr_mhz=6800, power_mode="unknown").with_pool(20 << 30)
    assert eight.pool_bytes == 20 << 30


def test_check_live_names_every_mismatch():
    eight = device.board("ks1-8", ddr_mhz=6800, power_mode="unknown")
    ok = {
        "chips": 8,
        "pool_bytes": 31308382208,
        "remote_align": 1024,
        "remote_granule": 64,
        "chip_ddr_bytes": 32 << 30,
    }
    assert device.check_live(eight, ok, chips_needed=8) == []
    assert (
        device.check_live(eight, {"chips": 8, "pool_bytes": 31308382208}, chips_needed=8) == []
    )  # 旧核心不报 D2D：不核
    bad = {
        "chips": 4,
        "pool_bytes": 1 << 30,
        "remote_align": 512,
        "remote_granule": 64,
        "chip_ddr_bytes": 16 << 30,
    }
    problems = device.check_live(eight, bad, chips_needed=8)
    assert len(problems) == 4
    assert any("芯粒" in p and "4" in p for p in problems)
    assert any("池区" in p for p in problems)
    assert any("512" in p for p in problems)
    assert any("DDR" in p for p in problems)


def test_a_device_reports_itself_as_json():
    data = device.board("ks1-8", ddr_mhz=4400, power_mode="low-power").to_json()
    assert data["board"] == "ks1-8" and data["chips"] == 8 and data["power_mode"] == "low-power"
    assert data["ddr_mhz"] == 4400
    assert data["d2d"] == {"align": 1024, "granule": 64, "receive_max": 0xFFFF}


def test_the_two_chip_product_job_price_needs_no_probe_reading():
    two = device.board("ks1-2", power_mode="unknown").prices
    assert two is not None
    job = two.job_product(2)
    assert job is not None and (job.low, job.kind) == (245, "calibrated")
    assert two.job_product(4) is None  # 双芯粒板没有 N 颗探针的读数：四颗推不出来


def test_check_live_does_not_hold_single_chip_rules_against_a_one_chip_device():
    one = device.generic(chips=1, pool_bytes=1 << 30)
    info = {"chips": 1, "pool_bytes": 1 << 30, "remote_align": 1, "remote_granule": 1}
    assert device.check_live(one, info, chips_needed=1) == []
    assert device.check_live(one, info | {"chips": 2}, chips_needed=1) != []  # 多颗时规矩不对就点名
