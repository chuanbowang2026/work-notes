import sys
sys.argv = ["x", "/data/ssd1t/tremble-qwen397b/runs/ckpt-l2", "0", "1", "0"]
src = open("/home/tremble/workspace/qwen397b/perf/A/numerics_w8a8.py").read().split("out = {k:")[0]
exec(src)
e = int(ids[0, 0]); xr = x[0:1]
wg, sg = codes_scales(e, "gate_proj")
a = ks1_lin(xr, wg, sg); b = torch_w8a8_lin(xr, wg, sg); c = exact_lin(xr, wg, sg)
print("gate ks1 vs w8a8", np.linalg.norm(a - b) / np.linalg.norm(b), "w8a8 vs exact", np.linalg.norm(b - c) / np.linalg.norm(c))
# 量化本身
xq, sx = M.quant_rows(xr, 4096)
xt = torch.tensor(xr, dtype=torch.float32).reshape(1, 32, 128)
amax = xt.abs().amax(-1, keepdim=True).clamp(min=1e-10); xs = amax / 448.0
tq = (xt / xs).clamp(-448, 448).to(torch.float8_e4m3fn).float().reshape(1, 4096).numpy()
print("codes differ", int((xq != tq).sum()), "of 4096; sx rel", float(np.abs(sx[:, 0] - xs.reshape(-1).numpy()).max() / xs.max()))
d = np.nonzero(xq[0] != tq[0])[0][:5]; print(d, xq[0][d], tq[0][d], (xr[0][d] / np.repeat(xs.reshape(-1).numpy(), 128)[d]))
