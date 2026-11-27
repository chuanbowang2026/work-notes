"""板内张量并行切 MoE 的路由专家（`vllm_dope.tp_moe`）经真链在假后端上跑一层（Linux；真工具链齐备才跑，见 `tests/support/chain_env.py`；
要核心的 N 颗门面与带分段入口 `moe_segments` 的 FlagGems）。

同一层专家（同样的输入、路由与权重）跑两遍，各在一个子进程里开自己的假板：

- 单芯粒（tp=1）：专家权重原地打包（`pack_experts_` / `pack_experts_fp8_`），`dope::packed_moe(_fp8)` 一次算完（参照）；
- 切到 N 颗：主机上按每颗切、打包、每颗只写自己那份（`split_host_weights`），前向分两段、中间交换（`tp_moe.forward`）。

尺寸照 Qwen3.5-397B-A17B 每颗的份：N=16 是真维度（隐藏 4096、专家中间维 1024、512 选 10 缩成 32 选 10），每颗中间维 64（FP8 的块 scale
切到半个块，细分成 64 行）、隐藏宽 256；N=4 把隐藏与中间维缩到 1024、256，每颗的份同 N=16。解码（2 个 token）与预填（24 个 token：主机排序）
各强制走两条路（按路由直算、排序；两条路逐位相同），BF16 与 FP8；BF16 另走原生件那条（dopekern 切开的专家分段件，假后端上按参照闭包执行；
N=16 的形状有件，N=4 的缩小形状没有件、照旧走 FlagGems 并记原因）。核：

- 输出对单芯粒逐位相同，N 颗芯粒上的输出逐字节相同（状态是复制）；原生件那条对 KS1 的逐条路由直算逐位相同、对单芯粒的 FlagGems 件
  至多差一个 bf16 码（假后端上 Triton 件按 IEEE 舍入的通用参考闭包执行，原生件按 KS1 舍入的参照闭包执行）；
- 切开的权重每块都是「各芯粒各异」；
- 一层两次交换（XE1、XE2），自动补的交换与广播 0、经主机的拷贝 0；主机排序的那几张表显式广播（预填），解码不广播；
- 两处排回行主序都走 `tp_rows` 的 kernel，没有退回 `Tensor.copy_`。
"""

from __future__ import annotations

import functools

import numpy as np
from typing import Any

import pytest

from tests.support import chain_env
from tests.support.vllm_subprocess import run_in_vllm

pytestmark = [pytest.mark.needs_vllm, pytest.mark.needs_core, pytest.mark.xdist_group("tp-moe-chain")]

SOURCE = """
import hashlib

import torch
from dopeadapter import eager

from vllm_dope import device as dope_device

spec = ARGS
kind, chips = spec["kind"], spec["chips"]
tokens, experts, hidden, inter, top_k = (spec[k] for k in ("tokens", "experts", "hidden", "inter", "top_k"))

g = torch.Generator().manual_seed(spec["seed"])
x = (torch.randn((tokens, hidden), generator=g) * 0.5).to(torch.bfloat16)
top, ids = torch.topk(torch.randn((tokens, experts), generator=g).softmax(-1), top_k, dim=-1)
weights = (top / top.sum(-1, keepdim=True)).to(torch.float32)
ids = ids.to(torch.int32)
if kind == "bf16":
    w = {
        "w13": (torch.randn((experts, 2 * inter, hidden), generator=g) * 0.02).to(torch.bfloat16),
        "w2": (torch.randn((experts, hidden, inter), generator=g) * 0.02).to(torch.bfloat16),
    }
else:
    def codes(shape):
        return ((torch.rand(shape, generator=g) * 2 - 1) * 400).to(torch.float8_e4m3fn)

    def scales(shape):
        exponent = torch.randint(-14, -10, shape, generator=g).float()
        return (2.0**exponent) * (1 + torch.randint(0, 4, shape, generator=g).float() / 4)

    w = {
        "w13": codes((experts, 2 * inter, hidden)),
        "w2": codes((experts, hidden, inter)),
        "w13s": scales((experts, 2 * inter // 128, hidden // 128)),
        "w2s": scales((experts, hidden // 128, inter // 128)),
    }

pool = spec["pool_mib"] << 20
if chips == 1:
    layer = eager.open("fake", pool_bytes=pool, allow_pending=True)
else:
    layer = eager.open("fake", pool_bytes=pool, allow_pending=True, chips=chips, tp=chips)
device = torch.device(dope_device.attach_device(0))
dope_device.first_device_query(device)
xd, wd, idd = x.to(device), weights.to(device), ids.to(device)
result = {}
if chips == 1:
    if kind == "bf16":
        from torch_dope import packed

        t13, t2 = packed.pack_experts_(w["w13"].to(device)), packed.pack_experts_(w["w2"].to(device))
        out = torch.ops.dope.packed_moe(xd, t13, t2, wd, idd, None, None, 2 * inter, hidden)
    else:
        from torch_dope import quantized

        q13, s13 = quantized.pack_experts_fp8_(w["w13"].to(device), w["w13s"].to(device))
        q2, s2 = quantized.pack_experts_fp8_(w["w2"].to(device), w["w2s"].to(device))
        out = torch.ops.dope.packed_moe_fp8(xd, q13, s13, q2, s2, wd, idd, None, None, 2 * inter, hidden)
    data = out.cpu().contiguous().view(torch.uint8).numpy().tobytes()
else:
    import importlib

    from vllm_dope import tp_moe, tp_rows

    native = spec["path"] == "native"
    tp_moe.NATIVE = native
    tp_moe.reset_native_stats()
    if not native:
        importlib.import_module("_dope.ops.moe").FORCE_PATH = spec["path"]
    cut, why = tp_moe.expert_cut(experts, hidden, inter, chips)
    assert cut is not None, why
    split = tp_moe.split_host_weights(cut, kind, w, device_type="dope")
    result["weight_states"] = {
        name: sorted({s for _a, _n, s, _c in dope_device.tp_segments(int(b.data_ptr()), b.numel() * b.element_size())})
        for name, b in split.buffers().items()
    }
    names = [
        "core.tp_auto_exchanges", "core.tp_auto_broadcasts", "core.tp_exchanges", "core.tp_broadcasts",
        "core.d2d_host_bounce_bytes",
    ]
    tp_rows.reset()
    before = dope_device.named_counters(names)
    out = tp_moe.forward(split, xd, wd, idd)
    torch.accelerator.synchronize()
    after = dope_device.named_counters(names)
    result["counters"] = {name: after[name] - before[name] for name in names}
    nbytes = out.numel() * out.element_size()
    per_chip = [dope_device.tp_download(int(out.data_ptr()), nbytes, chip) for chip in range(chips)]
    result["chips_agree"] = all(each == per_chip[0] for each in per_chip)
    result["out_states"] = sorted({s for _a, _n, s, _c in dope_device.tp_segments(int(out.data_ptr()), nbytes)})
    result["tp_rows"] = tp_rows.stats()
    result["native"] = tp_moe.native_stats()
    from torch_dope import native_moe

    result["native_runs"] = native_moe.stats()["runs"]
    data = per_chip[0]
    if native and kind == "bf16" and chips == 16:
        # 原生件那条另对 KS1 的逐条路由直算（dopekern 参照闭包的那串：每 64 个 k 一条 m.mma、SiLU 乘门、k 升序加权求和）逐位比
        import numpy as np
        from dopekern import ks1v
        from dopekern.refs import moe as kmoe

        xv = x.double().numpy()
        want = np.zeros((tokens, hidden))
        ys = {}
        for e in sorted(set(ids.flatten().tolist())):
            w13e = w["w13"][e].double().numpy().reshape(2 * inter, hidden // 64, 64).transpose(1, 0, 2)
            gate, up = kmoe.chain(xv, w13e, 0, inter), kmoe.chain(xv, w13e, inter, inter)
            act = ks1v.bf16_bits_to_f64(ks1v.f64_to_bf16_bits(kmoe.silu_and_mul(gate, up)))
            w2e = w["w2"][e].double().numpy().reshape(hidden, inter // 64, 64).transpose(1, 0, 2)
            ys[e] = ks1v.bf16_bits_to_f64(kmoe.chain(act, w2e, 0, hidden))
        for t in range(tokens):
            acc = np.zeros(hidden)
            for kk in range(top_k):
                acc = ks1v.add(acc, ks1v.mul(ys[int(ids[t, kk])][t], float(weights[t, kk])))
            want[t] = ks1v.to_bf16(acc)
        ks1 = ks1v.f64_to_bf16_bits(want).astype("<u2").tobytes()
        result["ks1_digest"] = hashlib.sha256(ks1).hexdigest()
result["digest"] = hashlib.sha256(data).hexdigest()
result["data"] = data.hex()
result["nonzero"] = any(data)
dope_device.close_device_layer(layer)
emit(result)
"""

TOP_K = 10
#: （芯粒数，隐藏宽，专家中间维，专家数）：每颗中间维 64、隐藏宽 256（397B 切 16 颗的份）
SHAPES = {4: (1024, 256, 16), 16: (4096, 1024, 32)}
#: 解码 2 个 token（设备上排序）、预填 24 个 token（多于 16 个：主机排序）
TOKENS = {"decode": 2, "prefill": 24}


@functools.cache
def run(kind: str, chips: int, tokens: int, shape: int, path: str | None = None) -> dict[str, Any]:
    """一遍：`chips` 是 1 是单芯粒参照，否则切到 `chips` 颗（强制走 `path`）；尺寸取 `SHAPES[shape]`。"""
    hidden, inter, experts = SHAPES[shape]
    spec = {
        "kind": kind,
        "chips": chips,
        "tokens": tokens,
        "experts": experts,
        "hidden": hidden,
        "inter": inter,
        "top_k": TOP_K,
        "seed": 7,
        "pool_mib": 2048,
        "path": path,
    }
    return dict(run_in_vllm(SOURCE, args=spec, env=chain_env.CHAIN_ENV, timeout=3600.0).result)


CASES = [
    (kind, chips, phase, path)
    for kind in ("bf16", "fp8")
    for chips in (4, 16)
    for phase in ("decode", "prefill")
    for path in ("routes", "sorted", *(("native",) if kind == "bf16" else ()))
]


@pytest.mark.parametrize(("kind", "chips", "phase", "path"), CASES)
def test_a_layer_of_experts_cut_n_ways_is_the_single_chip_layer_bit_for_bit(
    kind: str, chips: int, phase: str, path: str
) -> None:
    chain_env.require()
    tokens = TOKENS[phase]
    single = run(kind, 1, tokens, chips)
    split = run(kind, chips, tokens, chips, path)
    assert single["nonzero"], "参照的输出全是零，比不出什么"
    native = path == "native" and chips == 16  # N=4 的缩小形状（隐藏 1024、中间维 256）没有原生件
    if native:
        # 原生件对 KS1 的逐条路由直算逐位相同；对单芯粒的 FlagGems 件至多差一个 bf16 码：假后端按通用参考闭包（IEEE 舍入）执行
        # Triton 件、按 dopekern 的参照闭包（KS1 的 m.mma 舍入）执行原生件，两者在个别元素上差一位（板上两边逐位相同，见 dopekern 的 A / B）
        assert split["digest"] == split["ks1_digest"], (kind, chips, phase, path)
        have = np.frombuffer(bytes.fromhex(split["data"]), "<i2").astype(np.int64)
        ref = np.frombuffer(bytes.fromhex(single["data"]), "<i2").astype(np.int64)
        assert int(np.abs(have - ref).max()) <= 1, (kind, chips, phase, path)
    else:
        assert split["digest"] == single["digest"], (kind, chips, phase, path)
    assert split["chips_agree"] and split["out_states"] == ["replicated"], split
    assert all(states == ["distinct"] for states in split["weight_states"].values()), split["weight_states"]
    counters = split["counters"]
    assert counters["core.tp_exchanges"] == 2, counters  # XE1、XE2
    assert counters["core.tp_auto_exchanges"] == 0 and counters["core.tp_auto_broadcasts"] == 0, counters
    assert counters["core.d2d_host_bounce_bytes"] == 0, counters
    # 主机排序（预填走排序那条、原生件的预填）的四张表显式广播；别的情形不广播
    # （N=4 原生件那条落回 FlagGems，24 个 token 它自己挑的也是排序那条）
    sorted_on_host = phase == "prefill" and path in ("sorted", "native")
    assert counters["core.tp_broadcasts"] == (4 if sorted_on_host else 0), counters
    assert split["tp_rows"]["runs"] == 2 and split["tp_rows"]["fell_back"] == 0, split["tp_rows"]
    if path != "native":
        return
    if native:
        assert split["native"] == {"native": 1, "fallback": 0, "reasons": {}}, split["native"]
        names = (
            ("moe_gu_r2_t10_k4096_i64", "moe_dn_r2_t10_k1024_n256")
            if phase == "decode"
            else ("moe_gup_k4096_i64", "moe_dnp_k1024_n256", "moe_comb_h256_k10")
        )
        assert split["native_runs"] == dict.fromkeys(names, chips), split["native_runs"]
    else:
        assert split["native"] == {"native": 0, "fallback": 1, "reasons": {"plan": 1}}, split["native"]
        assert split["native_runs"] == {}, split["native_runs"]
