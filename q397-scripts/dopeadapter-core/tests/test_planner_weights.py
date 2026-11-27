"""权重字节（`dopeadapter.planner.weights`）：读检查点的头（精确），没有检查点时按 config 的公式推。

公式在 Qwen3 一族（稠密、专家、FP8 块量化）上与真实检查点的头逐个张量相同；别的稠密与专家类型是推算，
只核总量与公开的参数量差 3% 以内。
"""

from __future__ import annotations

import json
import struct

import pytest
from dopeadapter.planner import model, weights
from planner_support import config, headers


def write_safetensors(path, tensors):
    """造一个只有头、数据全零的 safetensors 文件（读头的用例用）。"""
    header, offset = {}, 0
    for name, (dtype, shape, size) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(offset))


def test_checkpoint_headers_are_read_across_shards(tmp_path):
    write_safetensors(tmp_path / "a.safetensors", {"x.weight": ("BF16", [4, 8], 64)})
    write_safetensors(
        tmp_path / "b.safetensors", {"model.layers.3.mlp.down_proj.weight": ("F8_E4M3", [2, 3], 6)}
    )
    assert weights.checkpoint_tensors(tmp_path) == {
        "x.weight": ("BF16", 32),
        "model.layers.3.mlp.down_proj.weight": ("F8_E4M3", 6),
    }


def test_a_directory_without_safetensors_is_named(tmp_path):
    with pytest.raises(ValueError, match="safetensors"):
        weights.checkpoint_tensors(tmp_path)


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("model.layers.0.self_attn.q_proj.weight", "attn"),
        ("model.layers.0.self_attn.qkv_proj.weight", "attn"),
        ("model.layers.0.self_attn.k_proj.bias", "attn"),
        ("model.layers.0.self_attn.o_proj.weight", "o_proj"),
        ("model.layers.0.mlp.gate_proj.weight", "mlp"),
        ("model.layers.0.mlp.gate_up_proj.weight", "mlp"),
        ("model.layers.0.mlp.down_proj.weight_scale_inv", "mlp"),
        ("lm_head.weight", "lm_head"),
        ("model.layers.0.mlp.experts.7.gate_proj.weight", None),
        ("model.layers.0.mlp.gate.weight", None),
        ("model.layers.0.self_attn.q_norm.weight", None),
        ("model.embed_tokens.weight", None),
        ("model.norm.weight", None),
    ],
)
def test_checkpoint_names_map_to_split_families(name, family):
    assert weights.family_of(name) == family


def test_layer_index_comes_from_the_name():
    assert weights.layer_of("model.layers.17.mlp.down_proj.weight") == 17
    assert weights.layer_of("lm_head.weight") is None


@pytest.mark.parametrize(
    ("config_key", "header_key"),
    [("qwen3_8b", "qwen3_8b"), ("qwen3_30b_a3b", "qwen3_30b_a3b"), ("qwen3_8b_fp8", "qwen3_8b_fp8")],
)
def test_the_formula_reproduces_real_qwen3_checkpoints_tensor_by_tensor(config_key, header_key):
    spec = model.from_hf_config(config(config_key))
    assert weights.inventory_from_spec(spec) == headers(header_key)


def test_byte_totals_cast_float_tensors_to_the_model_dtype():
    # 装载时浮点张量转成模型的 dtype；8 位浮点与整数照它自己的字节
    inventory = {"a": ("F32", 10), "b": ("F8_E4M3", 10), "c": ("I32", 10)}
    assert weights.total_bytes(inventory, dtype_bytes=2) == 10 * 2 + 10 * 1 + 10 * 4


def test_qwen3_8b_total_bytes_match_the_checkpoint():
    inventory = headers("qwen3_8b")
    assert weights.total_bytes(inventory, dtype_bytes=2) == 16381470720  # 张量数据字节（MANIFEST 核过的）


def test_layers_beyond_the_model_and_host_resident_tensors_are_left_out():
    inventory = {
        "model.embed_tokens.weight": ("BF16", 10),
        "model.layers.0.x": ("BF16", 1),
        "model.layers.5.x": ("BF16", 100),
    }
    assert weights.total_bytes(inventory, dtype_bytes=2, num_layers=1) == 22
    assert (
        weights.total_bytes(inventory, dtype_bytes=2, num_layers=1, host_resident=("model.embed_tokens.",))
        == 2
    )


@pytest.mark.parametrize(
    ("key", "params_b"),
    [
        ("llama31_8b", 8.0),
        ("qwen25_7b", 7.6),
        ("mistral_7b", 7.2),
        ("gemma2_9b", 9.2),
        ("phi35_mini", 3.8),
        ("glm4_9b", 9.4),
        ("mixtral_8x7b", 46.7),
        ("qwen3_8b", 8.2),
        ("qwen3_30b_a3b", 30.5),
    ],
)
def test_estimated_totals_are_within_three_percent_of_the_published_size(key, params_b):
    inventory = weights.inventory_from_spec(model.from_hf_config(config(key)))
    params = sum(count for _, count in inventory.values())
    assert abs(params / 1e9 - params_b) / params_b < 0.03, params


@pytest.mark.parametrize(
    "key", ["qwen3_next_80b", "qwen36_35b_a3b", "jamba_v01", "deepseek_v2_lite", "bge_m3", "gpt_oss_20b"]
)
def test_structures_without_a_formula_say_so(key):
    with pytest.raises(weights.NoFormula, match="公式"):
        weights.inventory_from_spec(model.from_hf_config(config(key)))
