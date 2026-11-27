"""模型规格（`dopeadapter.planner.model`）：从 HF 的 config 字典取规划要的结构，认不出的点名、不猜。

夹具是 19 个模型的真实 config.json（tests/data/planner/configs/<键>/，旁边的 SOURCE.json 记仓名、
钉住的修订与 sha256）。
"""

from __future__ import annotations

import json
import pathlib
from collections import Counter

import pytest
from dopeadapter.planner import model
from dopeadapter.planner.model import UnsupportedConfig

CONFIGS = pathlib.Path(__file__).parent / "data" / "planner" / "configs"


def config(key: str) -> dict:
    return json.loads((CONFIGS / key / "config.json").read_text(encoding="utf-8"))


def spec(key: str) -> model.ModelSpec:
    return model.from_hf_config(config(key))


def test_every_fixture_config_carries_its_source():
    keys = sorted(p.name for p in CONFIGS.iterdir() if p.is_dir())
    assert len(keys) == 22
    for key in keys:
        source = json.loads((CONFIGS / key / "SOURCE.json").read_text(encoding="utf-8"))
        assert source["repo"] and len(source["revision"]) == 40, key
        assert len(source["files"]["config.json"]["sha256"]) == 64, key


def test_qwen3_8b_is_a_dense_full_attention_decoder():
    s = spec("qwen3_8b")
    assert (s.architecture, s.model_type) == ("Qwen3ForCausalLM", "qwen3")
    assert (len(s.layers), s.hidden, s.vocab, s.tied, s.dtype) == (36, 4096, 151936, False, "bfloat16")
    assert (s.heads, s.kv_heads, s.head_dim, s.dense_intermediate) == (32, 8, 128, 12288)
    assert s.mixer_kinds() == Counter({"full": 36})
    assert s.structure == "dense"
    assert s.qk_norm and not s.attention_bias
    assert s.quant is None


def test_qwen3_32b_dims():
    s = spec("qwen3_32b")
    assert (len(s.layers), s.hidden, s.heads, s.kv_heads, s.head_dim, s.dense_intermediate) == (
        64,
        5120,
        64,
        8,
        128,
        25600,
    )


@pytest.mark.parametrize(
    ("key", "heads", "kv", "head_dim", "inter", "vocab"),
    [
        ("llama31_8b", 32, 8, 128, 14336, 128256),
        ("qwen25_7b", 28, 4, 128, 18944, 152064),
        ("qwen25_vl_7b", 28, 4, 128, 18944, 152064),
        ("glm4_9b", 32, 2, 128, 13696, 151552),
        ("phi35_mini", 32, 32, 96, 8192, 32064),
        ("qwen3_embedding", 32, 8, 128, 12288, 151665),
    ],
)
def test_dense_full_attention_dims(key, heads, kv, head_dim, inter, vocab):
    s = spec(key)
    assert (s.heads, s.kv_heads, s.head_dim, s.dense_intermediate, s.vocab) == (
        heads,
        kv,
        head_dim,
        inter,
        vocab,
    )
    assert s.mixer_kinds() == Counter({"full": len(s.layers)})
    assert s.structure == "dense"


def test_qwen2_with_use_sliding_window_off_is_full_attention():
    assert spec("qwen25_7b").mixer_kinds() == Counter({"full": 28})


def test_a_window_no_shorter_than_the_positions_is_full_attention():
    # Phi-3.5-mini：sliding_window 262144 不短于 max_position_embeddings 131072
    s = spec("phi35_mini")
    assert s.mixer_kinds() == Counter({"full": 32})
    assert any("sliding_window" in note for note in s.notes)


def test_mistral_is_sliding_window_on_every_layer():
    s = spec("mistral_7b")
    assert s.mixer_kinds() == Counter({"sliding": 32})
    assert {layer.mixer.window for layer in s.layers} == {4096}
    assert s.structure == "sliding"


def test_gemma2_alternates_sliding_and_full_and_ties_by_default():
    s = spec("gemma2_9b")
    assert [layer.mixer.kind for layer in s.layers[:4]] == ["sliding", "full", "sliding", "full"]
    assert s.mixer_kinds() == Counter({"sliding": 21, "full": 21})
    assert s.head_dim == 256
    assert s.tied is True
    assert any("tie_word_embeddings" in note for note in s.notes)


def test_qwen3_moe_has_experts_on_every_layer():
    s = spec("qwen3_30b_a3b")
    assert s.structure == "moe"
    assert {
        (m.kind, m.experts, m.top_k, m.expert_intermediate) for m in (layer.mlp for layer in s.layers)
    } == {("moe", 128, 8, 768)}
    assert (s.heads, s.kv_heads, s.head_dim) == (32, 4, 128)


def test_mixtral_experts_use_the_intermediate_size():
    s = spec("mixtral_8x7b")
    assert {
        (m.kind, m.experts, m.top_k, m.expert_intermediate) for m in (layer.mlp for layer in s.layers)
    } == {("moe", 8, 2, 14336)}


def test_glm45_air_has_one_dense_layer_then_experts_with_a_shared_one():
    s = spec("glm45_air")
    assert s.model_type == "glm4_moe"
    assert s.layers[0].mlp.kind == "dense" and s.layers[0].mlp.intermediate == 10944
    assert {
        (m.kind, m.experts, m.top_k, m.expert_intermediate, m.shared_intermediate)
        for m in (lay.mlp for lay in s.layers[1:])
    } == {("moe", 128, 8, 1408, 1408)}
    assert (s.heads, s.kv_heads, s.head_dim) == (96, 8, 128)
    assert s.attention_bias


def test_gpt_oss_is_sliding_and_moe_and_quantized():
    s = spec("gpt_oss_20b")
    assert s.mixer_kinds() == Counter({"sliding": 12, "full": 12})
    assert {layer.mixer.window for layer in s.layers if layer.mixer.kind == "sliding"} == {128}
    assert {(m.experts, m.top_k) for m in (layer.mlp for layer in s.layers)} == {(32, 4)}
    assert s.quant is not None and s.quant.method == "mxfp4"


def test_deepseek_v2_lite_is_mla_with_a_dense_first_layer():
    s = spec("deepseek_v2_lite")
    assert s.mixer_kinds() == Counter({"mla": 27})
    assert s.structure == "mla"
    assert s.layers[0].mlp.kind == "dense" and s.layers[1].mlp.kind == "moe"
    assert (s.layers[1].mlp.experts, s.layers[1].mlp.top_k, s.layers[1].mlp.shared_intermediate) == (
        64,
        6,
        2 * 1408,
    )
    mla = dict(s.layers[0].mixer.extra)
    assert (mla["kv_lora_rank"], mla["qk_rope_head_dim"]) == (512, 64)


def test_jamba_places_attention_every_eighth_layer_and_experts_every_other():
    s = spec("jamba_v01")
    kinds = [layer.mixer.kind for layer in s.layers]
    assert [i for i, k in enumerate(kinds) if k == "full"] == [4, 12, 20, 28]
    assert Counter(kinds)["mamba"] == 28
    assert [i for i, layer in enumerate(s.layers) if layer.mlp.kind == "moe"] == list(range(1, 32, 2))
    assert s.structure == "hybrid"


@pytest.mark.parametrize("key", ["qwen3_next_80b", "qwen36_35b_a3b"])
def test_gated_deltanet_hybrids_have_one_full_attention_layer_in_four(key):
    s = spec(key)
    kinds = [layer.mixer.kind for layer in s.layers]
    assert [i for i, k in enumerate(kinds) if k == "full"] == list(range(3, len(kinds), 4))
    assert set(kinds) == {"full", "linear"}
    assert s.structure == "hybrid"
    assert all(layer.mlp.kind == "moe" and layer.mlp.shared_intermediate == 512 for layer in s.layers)


def test_a_nested_text_config_is_what_gets_read():
    s = spec("qwen36_35b_a3b")
    assert s.model_type == "qwen3_5_moe_text"
    assert (len(s.layers), s.hidden, s.vocab) == (40, 2048, 248320)
    assert s.multimodal


def test_an_encoder_is_recognised_as_such():
    s = spec("bge_m3")
    assert s.structure == "encoder"


def test_an_unknown_model_type_is_named_not_guessed():
    raw = config("qwen3_8b") | {"model_type": "shiny_new_arch", "architectures": ["ShinyForCausalLM"]}
    with pytest.raises(UnsupportedConfig, match="shiny_new_arch"):
        model.from_hf_config(raw)


def test_a_missing_dimension_is_named():
    raw = {k: v for k, v in config("qwen3_8b").items() if k != "num_key_value_heads"}
    s = model.from_hf_config(raw)  # 没写 KV 头就是全 MHA（与 HF 的缺省一致），并记一笔
    assert s.kv_heads == s.heads
    raw = {k: v for k, v in config("qwen3_8b").items() if k != "hidden_size"}
    with pytest.raises(UnsupportedConfig, match="hidden_size"):
        model.from_hf_config(raw)


def test_the_serving_dtype_overrides_the_checkpoint_dtype():
    assert model.from_hf_config(config("qwen3_8b"), dtype="float16").dtype == "float16"


def test_kv_bytes_per_token_counts_only_layers_that_keep_a_kv_cache():
    s = spec("qwen3_8b")
    assert s.kv_bytes_per_token(kv_heads=8) == 2 * 8 * 128 * 2 * 36
    assert s.kv_bytes_per_token(kv_heads=1) == 18432
    hybrid = spec("qwen3_next_80b")
    assert hybrid.kv_bytes_per_token(kv_heads=2) == 2 * 2 * 256 * 2 * 12


def test_phi4_mini_ties_the_head_and_rotates_part_of_each_head():
    s = spec("phi4_mini")
    assert (s.model_type, len(s.layers), s.hidden, s.heads, s.kv_heads, s.head_dim) == (
        "phi3",
        32,
        3072,
        24,
        8,
        128,
    )
    assert s.tied is True and s.rotary_fraction == 0.75
    assert s.mixer_kinds() == Counter({"full": 32})  # 窗口 262144 不短于 131072 个位置


def test_qwen3_14b_dims():
    s = spec("qwen3_14b")
    assert (len(s.layers), s.hidden, s.heads, s.kv_heads, s.head_dim, s.dense_intermediate) == (
        40,
        5120,
        40,
        8,
        128,
        17408,
    )
