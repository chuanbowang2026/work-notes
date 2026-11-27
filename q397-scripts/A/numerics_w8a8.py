"""A 路：W8A8 原生件的数值差评估（单层 MoE，真权重，CPU 上算）。
- ks1   ：KS1 逐位参照（dopekern refs/moe.py 的 W8A8 链：激活每 128 量化、每段 m.mma aligned16、(p·s_x)·s_w、按段加；板上件与它逐位相同）
- w8a8  ：PyTorch 的 W8A8 参照（vLLM per_token_group_quant_fp8 + w8a8_block_fp8_matmul 的语义，f32 里算，每个专家输出舍 bf16）
- w8a16 ：现行 W8A16 的语义（x 不量化，码 × scale 反量化后 f32 乘，每个专家输出舍 bf16）
- exact ：f64 的「真值」（x 不量化、权重反量化，f64 乘）
用法：python numerics_w8a8.py <检查点目录> <层号> [token 数] [种子]"""
import json, sys, pathlib
import numpy as np, torch
from safetensors import safe_open
from dopekern import ks1v
from dopekern.refs import moe as M

ck = pathlib.Path(sys.argv[1]); layer = int(sys.argv[2]); T = int(sys.argv[3]) if len(sys.argv) > 3 else 2; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
cfg = json.loads((ck / "config.json").read_text()); cfg = cfg.get("text_config", cfg)
H, I, E, TK = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["num_experts"], cfg["num_experts_per_tok"]
idx = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
pre = f"model.language_model.layers.{layer}.mlp.experts."
def get(name):
    with safe_open(ck / idx[name], "pt") as f:
        return f.get_tensor(name)
rng = np.random.default_rng(seed)
x = ks1v.bf16_bits_to_f64(ks1v.f64_to_bf16_bits(ks1v.to_bf16(rng.standard_normal((T, H)) * 0.5)))
ids = np.stack([rng.choice(E, TK, replace=False) for _ in range(T)])
wts = rng.random((T, TK)); wts = (wts / wts.sum(1, keepdims=True)).astype(np.float32).astype(np.float64)

def codes_scales(e, proj):
    w = get(f"{pre}{e}.{proj}.weight").view(torch.uint8).numpy()  # [N, K]
    s = get(f"{pre}{e}.{proj}.weight_scale_inv").float().numpy()  # [N/128, K/128]
    return w, s

def cols_scale(s, n, k):
    return np.repeat(s, 128, axis=0)[:n].T.astype(np.float64)  # [K/128, N]

def ks1_lin(xr, w, s):
    n, k = w.shape
    xq, sx = M.quant_rows(xr, k)
    wv = M.e4m3_values(w).T  # [K, N]
    return M.chain_w8(xq, sx, wv, cols_scale(s, n, k), 0, n)

def torch_w8a8_lin(xr, w, s):
    n, k = w.shape
    xt = torch.tensor(xr, dtype=torch.float32).reshape(-1, k // 128, 128)
    amax = xt.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    xs = amax / 448.0
    xq = (xt / xs).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    wv = torch.tensor(M.e4m3_values(w), dtype=torch.float32).reshape(n, k // 128, 128)
    ws = torch.tensor(s, dtype=torch.float32)  # [N/128, K/128]
    acc = torch.zeros(xr.shape[0], n)
    for kb in range(k // 128):
        dot = xq[:, kb] @ wv[:, kb].T
        acc += dot * xs[:, kb] * ws[:, kb].repeat_interleave(128)[:n]
    return acc.double().numpy()

def w8a16_lin(xr, w, s):
    n, k = w.shape
    wd = (M.e4m3_values(w) * np.repeat(np.repeat(s, 128, 0), 128, 1)[:n, :k]).astype(np.float32)
    return (xr.astype(np.float32) @ wd.T).astype(np.float64)

def exact_lin(xr, w, s):
    n, k = w.shape
    return xr @ (M.e4m3_values(w) * np.repeat(np.repeat(s, 128, 0), 128, 1)[:n, :k]).T

def bf(v):
    return ks1v.bf16_bits_to_f64(ks1v.f64_to_bf16_bits(ks1v.to_bf16(v)))

def silu_mul(g, u, exact=False):
    if exact:
        return g / (1 + np.exp(-g)) * u
    gb, ub = ks1v.f64_to_bf16_bits(ks1v.to_bf16(g)), ks1v.f64_to_bf16_bits(ks1v.to_bf16(u))
    return M.silu_and_mul(gb, ub)

out = {k: np.zeros((T, H)) for k in ("ks1", "w8a8", "w8a16", "exact")}
for t in range(T):
    for j in range(TK):
        e = int(ids[t, j])
        wg, sg = codes_scales(e, "gate_proj"); wu, su = codes_scales(e, "up_proj"); wd, sd = codes_scales(e, "down_proj")
        xr = x[t : t + 1]
        for name, lin in (("ks1", ks1_lin), ("w8a8", torch_w8a8_lin), ("w8a16", w8a16_lin), ("exact", exact_lin)):
            ex = name == "exact"
            a = silu_mul(lin(xr, wg, sg), lin(xr, wu, su), ex)
            if not ex: a = bf(a)
            y = lin(a, wd, sd)
            if not ex: y = bf(y)
            out[name][t] += wts[t, j] * np.asarray(y).reshape(-1)
    print(f"token {t} done", flush=True)
for k in out:
    if k != "exact": out[k] = bf(out[k])
def rel(a, b): return float(np.linalg.norm(a - b) / np.linalg.norm(b))
def cos(a, b): return float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))
rep = {}
for a, b in (("ks1", "w8a8"), ("ks1", "exact"), ("w8a8", "exact"), ("w8a16", "exact"), ("ks1", "w8a16")):
    rep[f"{a} vs {b}"] = {"rel_l2": rel(out[a], out[b]), "cos": cos(out[a], out[b]), "max_abs": float(np.abs(out[a] - out[b]).max())}
print(json.dumps({"layer": layer, "tokens": T, "seed": seed, "out_rms": float(np.sqrt((out["exact"] ** 2).mean())), "cmp": rep}, ensure_ascii=False, indent=1))
