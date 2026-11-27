"""并行规划器（`dopeadapter.planner.plan`）：

给模型与设备、芯粒数 N，出切法、交换、放置与容量，切不开或放不下的点名。

金样是 Qwen3-8B 在 N=2/4/8/16 上的切法与每颗的账，与现行板内张量并行的切分计划逐项相同。
- N=2、4、8 的切法在八芯粒板上判卷过；
- 每颗权重的字节，与八芯粒档位推的数一致（tp=2 8815994880 B，tp=8 3216599040 B）；
- N=16 只在设计上覆盖。
"""

from __future__ import annotations

import pytest
from dopeadapter.planner import device, model, plan, weights
from planner_support import config, headers

POOL = 31308382208
SPEC_8B = model.from_hf_config(config("qwen3_8b"))
HEADERS_8B = headers("qwen3_8b")


def tp(chips, *, spec=SPEC_8B, weights=HEADERS_8B, **kwargs):
    serve = kwargs.pop("serve", plan.ServeLimits(max_model_len=32768))
    return plan.plan(
        spec,
        device.generic(chips=16, pool_bytes=POOL),
        chips=chips,
        strategy="tp",
        serve=serve,
        weights=weights,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("chips", "q", "kv", "replicas", "qkv", "qkv_packed", "gate_up", "down", "head"),
    [
        (2, 16, 4, 1, 3072, 3072, (12,) * 2, (4,) * 2, (149, 148)),
        (4, 8, 2, 1, 1536, 1536, (6,) * 4, (2,) * 4, (75, 74, 74, 74)),
        (8, 4, 1, 1, 768, 1024, (3,) * 8, (1,) * 8, (38,) + (37,) * 7),
        (16, 2, 1, 2, 512, 512, (1,) * 8 + (2,) * 8, (0,) * 8 + (1,) * 8, (19,) * 9 + (18,) * 7),
    ],
)
def test_qwen3_8b_cuts_match_the_tensor_parallel_split_plan(
    chips, q, kv, replicas, qkv, qkv_packed, gate_up, down, head
):
    p = tp(chips)
    assert p.strategy == "tp" and p.executable and not p.problems
    t = p.tp
    assert t is not None
    assert t.families == ("mlp", "o_proj", "attn", "lm_head")
    assert t.attn is not None and {(c.q_heads, c.kv_heads) for c in t.attn} == {(q, kv)}
    assert t.kv_replicas == replicas
    assert (t.qkv_cols, t.qkv_packed_cols) == (qkv, qkv_packed)
    assert t.panels["gate_up"] == gate_up
    assert t.panels["down"] == down == t.panels["o_proj"]
    assert t.panels["lm_head"] == head
    assert t.exchanges_per_step == 36 * 4 + 1 == 145


@pytest.mark.parametrize(("chips", "weight_bytes"), [(2, 8815994880), (8, 3216599040), (16, 2683922432)])
def test_each_chip_pays_for_the_largest_share_of_every_split_buffer(chips, weight_bytes):
    capacity = tp(chips).capacity
    assert capacity is not None
    assert {load.weight_bytes for load in capacity.chips} == {weight_bytes}


@pytest.mark.parametrize(("chips", "kv"), [(2, 73728), (4, 36864), (8, 18432), (16, 18432)])
def test_kv_bytes_per_token_per_chip(chips, kv):
    capacity = tp(chips).capacity
    assert capacity is not None
    assert {load.kv_bytes_per_token for load in capacity.chips} == {kv}


def test_sixteen_chips_name_the_idle_chips_and_the_imbalance():
    t = tp(16).tp
    assert t is not None
    assert t.idle == {"down": tuple(range(8)), "o_proj": tuple(range(8))}
    assert t.imbalance["gate_up"] == pytest.approx(4 / 3)
    assert t.imbalance["down"] == pytest.approx(2.0) == t.imbalance["o_proj"]
    assert t.imbalance["lm_head"] == pytest.approx(19 / 18.5625)
    notes = " ".join(tp(16).notes)
    assert "没活" in notes and "KV 头复制 2 份" in notes


def test_the_attention_output_of_sixteen_chips_is_forced_into_blocks():
    sites = {site.site: site for site in tp(16).tp.exchanges}  # type: ignore[union-attr]
    assert (
        sites["X2"].layout == "blocked"
        and sites["X2"].pad_to == 1024
        and sites["X2"].row_bytes == (512,) * 16
    )
    assert sites["X3"].layout == "rows" and sites["X3"].row_bytes == (0,) * 8 + (1024,) * 8
    assert sites["X3"].rows_max == 0xFFFF // 8  # 没活的芯粒也要收全部 8 颗发方的段
    eight = {site.site: site for site in tp(8).tp.exchanges}  # type: ignore[union-attr]
    assert eight["X2"].layout == "rows" and eight["X2"].rows_max == 0xFFFF // 7


def test_steps_with_more_rows_than_the_counter_allows_must_use_blocks():
    p = tp(16, serve=plan.ServeLimits(max_model_len=32768, rows=8192))
    assert any("分块" in note and "8192" in note for note in p.notes)


def test_the_vocab_head_goes_to_chip0_when_sampling_on_the_host():
    p = tp(8, serve=plan.ServeLimits(max_model_len=32768, head_to="chip0"))
    head = next(site for site in p.tp.exchanges if site.site == "XH")  # type: ignore[union-attr]
    assert head.to == "chip0"


def test_families_the_executor_cannot_run_stay_replicated_and_say_why():
    llama = model.from_hf_config(config("llama31_8b"))
    p = tp(8, spec=llama, weights=None, families=("mlp", "o_proj", "lm_head"))
    assert p.executable and not p.problems
    assert p.tp is not None and "attn" not in p.tp.families
    assert dict(p.tp.replicated)["attn"] == "执行侧未接"


def test_attention_that_cannot_be_cut_stays_replicated_in_auto_and_is_refused_when_asked_for():
    qwen25 = model.from_hf_config(config("qwen25_7b"))
    auto = tp(2, spec=qwen25, weights=None)
    assert auto.tp is not None and "attn" in dict(auto.tp.replicated)
    assert "2 的幂" in dict(auto.tp.replicated)["attn"]
    asked = tp(2, spec=qwen25, weights=None, families=("attn",), require=("attn",))
    assert not asked.executable
    assert any(problem.level == "rule" and problem.what == "attn" for problem in asked.problems)


def test_capacity_shortfall_is_named_with_the_numbers():
    small = plan.plan(
        SPEC_8B,
        device.generic(chips=2, pool_bytes=8 << 30),
        chips=2,
        strategy="tp",
        serve=plan.ServeLimits(max_model_len=32768),
        weights=HEADERS_8B,
    )
    assert not small.executable
    problem = next(p for p in small.problems if p.level == "capacity")
    assert "8815994880" in problem.message


def test_more_chips_than_the_board_has_is_a_device_problem():
    p = plan.plan(
        SPEC_8B,
        device.generic(chips=8, pool_bytes=POOL),
        chips=16,
        serve=plan.ServeLimits(max_model_len=4096),
        weights=HEADERS_8B,
    )
    assert any(problem.level == "device" for problem in p.problems)


def test_auto_falls_back_to_layers_when_replicated_experts_do_not_fit():
    moe = model.from_hf_config(config("qwen3_30b_a3b"))
    p = plan.plan(
        moe,
        device.generic(chips=8, pool_bytes=POOL),
        chips=4,
        serve=plan.ServeLimits(max_model_len=4096, reserve=1 << 30),
        weights=headers("qwen3_30b_a3b"),
    )
    assert p.strategy == "layers" and p.executable
    assert [stage.layers for stage in p.stages] == sorted(stage.layers for stage in p.stages)
    assert sum(stage.layers[1] - stage.layers[0] for stage in p.stages) == 48
    assert p.experts is not None
    ep = dict((mode, ok) for mode, ok, _ in p.experts.alternatives)
    assert ep["ep"] is True  # 128 个专家能被 4 整除：专家并行规则上可行，执行侧没接


def test_hybrid_models_are_not_planned_in_v0_and_say_so():
    hybrid = model.from_hf_config(config("qwen3_next_80b"))
    p = plan.plan(
        hybrid,
        device.generic(chips=8, pool_bytes=POOL),
        chips=8,
        serve=plan.ServeLimits(max_model_len=4096),
    )
    assert not p.executable
    assert any(problem.level == "structure" for problem in p.problems)


def test_one_chip_is_the_single_strategy():
    p = plan.plan(
        SPEC_8B,
        device.generic(chips=2, pool_bytes=POOL),
        chips=1,
        serve=plan.ServeLimits(max_model_len=4096),
        weights=HEADERS_8B,
    )
    assert p.strategy == "single" and p.executable and p.tp is None


def test_the_context_limit_grows_the_reserve_with_the_positions():
    def reserve(positions: int) -> int:  # 每个位置 600 KB：上限由容量定，不是模型自己的位置数（40960）
        return (1 << 30) + positions * 600_000

    capacity = tp(2, serve=plan.ServeLimits(max_model_len=16384, reserve=reserve)).capacity
    assert capacity is not None and capacity.fits
    limit = capacity.max_positions
    assert limit is not None and limit % 64 == 0
    load = capacity.chips[0]
    free = POOL - load.weight_bytes - reserve(limit)
    assert ((free // load.kv_bytes_per_token) // 64 - 1) * 64 >= limit
    free = POOL - load.weight_bytes - reserve(limit + 64)
    assert ((free // load.kv_bytes_per_token) // 64 - 1) * 64 < limit + 64


def test_tp_plus_layers_is_planned_but_marked_not_executable():
    p = plan.plan(
        SPEC_8B,
        device.generic(chips=8, pool_bytes=POOL),
        chips=8,
        strategy="tp+layers",
        serve=plan.ServeLimits(max_model_len=4096),
        weights=HEADERS_8B,
        tp_group=4,
    )
    assert p.strategy == "tp+layers" and not p.executable
    assert [stage.chips for stage in p.stages] == [(0, 1, 2, 3), (4, 5, 6, 7)]
    assert any("前缀芯粒" in problem.message for problem in p.problems)


def test_shapes_list_what_each_chip_launches():
    shapes = {(s.site, s.n, s.k) for s in tp(8).shapes}
    assert ("qkv", 768, 4096) in shapes
    assert ("o_proj", 512, 4096) in shapes
    assert ("gate_up", 2 * 3 * 512, 4096) in shapes
    assert ("down", 512, 12288) in shapes
    assert ("lm_head", 38 * 512, 4096) in shapes and ("lm_head", 37 * 512, 4096) in shapes


def test_the_plan_is_json_with_a_format_and_version():
    data = tp(16).to_json()
    assert (data["format"], data["version"]) == ("dopeadapter.parallel_plan", 1)
    assert data["strategy"] == "tp" and data["chips"] == 16
    assert data["tp"]["idle"] == {"down": list(range(8)), "o_proj": list(range(8))}
    assert data["capacity"]["chips"][0]["weight_bytes"] == 2683922432


def test_the_required_context_is_capped_at_the_model_s_own_positions():
    gemma = model.from_hf_config(config("gemma2_9b"))  # 自己只到 8192 个位置
    p = plan.plan(
        gemma,
        device.generic(chips=1, pool_bytes=POOL),
        chips=1,
        serve=plan.ServeLimits(max_model_len=32768, reserve=1536 << 20),
    )
    assert p.capacity is not None and p.capacity.fits and p.capacity.max_model_len == 8192
    assert any("8192" in note for note in p.notes)


def test_layer_placement_reads_each_chip_s_own_layers():
    moe = model.from_hf_config(config("qwen3_30b_a3b"))
    four = plan.plan(
        moe,
        device.generic(chips=8, pool_bytes=POOL),
        chips=4,
        strategy="layers",
        serve=plan.ServeLimits(max_model_len=4096, reserve=1 << 30),
        weights=headers("qwen3_30b_a3b"),
    )
    one = plan.plan(
        moe,
        device.generic(chips=1, pool_bytes=1 << 40),
        chips=1,
        serve=plan.ServeLimits(max_model_len=4096),
        weights=headers("qwen3_30b_a3b"),
    )
    assert len(four.read_bytes_per_step) == 4 and all(four.read_bytes_per_step)
    assert sum(four.read_bytes_per_step) == one.read_bytes_per_step[0]


def test_structures_whose_reads_v0_does_not_model_carry_no_read_bytes():
    mla = model.from_hf_config(config("deepseek_v2_lite"))
    p = plan.plan(
        mla, device.generic(chips=1, pool_bytes=POOL), chips=1, serve=plan.ServeLimits(max_model_len=4096)
    )
    assert p.read_bytes_per_step == ()
    assert any("读量" in note for note in p.notes)


def _single(key):
    spec = model.from_hf_config(config(key))
    return spec, plan.plan(
        spec,
        device.generic(chips=1, pool_bytes=1 << 40),
        chips=1,
        serve=plan.ServeLimits(max_model_len=4096),
        weights=headers(key),
    )


@pytest.mark.parametrize("key", ["qwen3_8b", "qwen3_8b_fp8"])
def test_one_chip_reads_every_linear_weight_of_the_checkpoint_as_stored(key):
    spec, one = _single(key)
    stored = sum(
        weights.tensor_bytes(dtype, count, dtype_bytes=spec.dtype_bytes)
        for name, (dtype, count) in headers(key).items()
        if weights.family_of(name) is not None
    )
    assert one.read_bytes_per_step == (stored,)  # FP8 块量化：1 字节一个元素，加每块的比例


def test_a_quantized_checkpoint_saves_the_same_read_however_it_is_cut():
    _, bf16 = _single("qwen3_8b")
    _, fp8 = _single("qwen3_8b_fp8")
    saved = bf16.read_bytes_per_step[0] - fp8.read_bytes_per_step[0]
    assert saved > 6 << 30
    for chips in (2, 4, 8):
        a = tp(chips)
        b = tp(chips, spec=model.from_hf_config(config("qwen3_8b_fp8")), weights=headers("qwen3_8b_fp8"))
        assert sum(a.read_bytes_per_step) - sum(b.read_bytes_per_step) == saved, chips


def test_a_quantization_v0_does_not_model_gives_no_read_bytes_and_says_so():
    oss = model.from_hf_config(config("gpt_oss_20b"))
    p = plan.plan(
        oss, device.generic(chips=1, pool_bytes=1 << 40), chips=1, serve=plan.ServeLimits(max_model_len=4096)
    )
    assert p.read_bytes_per_step == ()
    assert any("mxfp4" in note and "读量" in note for note in p.notes)


def test_sliding_window_layers_are_flagged_as_an_upper_bound():
    gemma = model.from_hf_config(config("gemma2_9b"))
    p = tp(4, spec=gemma, weights=None)
    assert any("滑窗" in note for note in p.notes)
