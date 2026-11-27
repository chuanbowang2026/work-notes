import sys, pathlib, json, types, numpy as np
R = pathlib.Path("/tmp/q397/tc/dopekern-A")
sys.path[:0] = [str(R / "tools/gates"), str(R / "tools/gates/elfexec"), str(R / "python")]
import gatelib
from dopekern import ks1v
from dopekern.refs import moe as M
kname = "p8_e_m1d"; K, N = 1024, 128; KB = K // 128
d = pathlib.Path("/tmp/q397/A/kout") / kname
kabi = json.loads((d / "kabi.json").read_text())
rng = np.random.default_rng(1)
xb = ks1v.f64_to_bf16_bits(ks1v.to_bf16(rng.standard_normal((1, K)))).astype(np.uint16)
x = ks1v.bf16_bits_to_f64(xb)
wc = M.w8_codes(rng, (1, N, K)); s = M.w8_scales(rng, 1, N, K)
q, sb = M.w8a8_pack(wc, s)
w, sv = M.w8a8_unpack(q, sb, 1, N, K)
xq, sx = M.quant_rows(x, K)
ps = []
for kb in range(KB):
    ps.append(ks1v.mma_aligned16(np.zeros((1, N)), xq[:, kb*128:(kb+1)*128], w[0][kb*128:(kb+1)*128]))
co = [ks1v.mul(sv[0][kb][None, :], sx[kb][:, None]) for kb in range(KB)]
vs = [ks1v.mul(ps[kb], co[kb]) for kb in range(KB)]
acc = vs[0]
for v in vs[1:]: acc = ks1v.add(acc, v)
P = lambda n, a: types.SimpleNamespace(name=n, kind="ptr", access=a, extent=None, is_integer=False)
args = [P("x", "r"), P("w", "r"), P("ws", "r"), P("y", "w"), types.SimpleNamespace(name="reps", kind="i64", is_integer=True)]
k = types.SimpleNamespace(dir=d, kernel_id=int(kabi["kernel_id"], 16), spec=types.SimpleNamespace(args=args, name=kname), name=kname)
A = [gatelib.DDR0 + i * gatelib.SLOT for i in range(4)]
lay = gatelib.Layout(addrs=dict(zip("x w ws y".split(), A)), sizes={"x": 2 * K, "w": len(q), "ws": len(sb), "y": 512},
    initial={"x": xb.tobytes(), "w": q, "ws": sb, "y": bytes(512)}, values=A + [1], access={"x": "r", "w": "r", "ws": "r", "y": "w"})
elf = gatelib.run_elf(pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc"), k, lay)
print(elf["problems"])
got = np.frombuffer(elf["finals"]["y"], "<f4").astype(np.float64)
print("match", np.array_equal(got, acc[0]))
print("got ", got[:6]); print("want", acc[0][:6]); print("p0  ", ps[0][0][:6], "sx", sx[:,0])
