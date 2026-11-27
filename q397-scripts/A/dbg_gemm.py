"""调试：p8_f8_m1 / p8_f8（探针件）经 ELF 层执行器跑，对 numpy 的积。"""
import sys, pathlib, json, types, numpy as np
R = pathlib.Path("/tmp/q397/tc/dopekern-A")
sys.path[:0] = [str(R / "tools/gates"), str(R / "tools/gates/elfexec"), str(R / "python")]
import gatelib
from dopekern.refs import moe as M
kname = sys.argv[1]
d = pathlib.Path("/tmp/q397/A/kout") / kname
kabi = json.loads((d / "kabi.json").read_text())
rng = np.random.default_rng(1)
def codes(shape):
    # 小整数值的码，积精确、好认
    v = rng.integers(-3, 4, size=shape).astype(np.float64)
    return M.e4m3_codes(v), v
if kname == "p8_f8_m1":
    xc, xv = codes((1, 128)); wc, wv = codes((128, 128))  # w[k, n]
    buf = np.zeros(128 * 128, np.uint8)
    for k in range(128):
        for n in range(128):
            buf[(k // 16) * 512 + k % 16 + (n // 32) * 4096 + (n % 32) * 16] = wc[k, n]
    want = xv @ wv; ybytes = 512
else:  # p8_f8：x [16, 32]，w HF [N=32][K=32]
    xc, xv = codes((16, 32)); wc, wv = codes((32, 32))  # w[n, k]
    buf = wc.reshape(-1)
    want = xv @ wv.T; ybytes = 16 * 32 * 4
args = [types.SimpleNamespace(name=n, kind="ptr", access=a, extent=None, is_integer=False) for n, a in (("x", "r"), ("w", "r"), ("y", "w"))]
spec = types.SimpleNamespace(args=args, name=kname)
k = types.SimpleNamespace(dir=d, kernel_id=int(kabi["kernel_id"], 16), spec=spec, name=kname)
lay = gatelib.Layout(addrs={"x": gatelib.DDR0, "w": gatelib.DDR0 + gatelib.SLOT, "y": gatelib.DDR0 + 2 * gatelib.SLOT},
    sizes={"x": 4096, "w": len(buf), "y": ybytes}, initial={"x": xc.tobytes().ljust(4096, b"\0"), "w": buf.tobytes(), "y": bytes(ybytes)},
    values=[gatelib.DDR0, gatelib.DDR0 + gatelib.SLOT, gatelib.DDR0 + 2 * gatelib.SLOT], access={"x": "r", "w": "r", "y": "w"})
elf = gatelib.run_elf(pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc"), k, lay)
print(elf["problems"])
got = np.frombuffer(elf["finals"]["y"], "<f4").reshape(want.shape)
print("match", np.array_equal(got, want))
print("got ", got.reshape(-1)[:12]); print("want", want.reshape(-1)[:12])
np.save("/tmp/q397/A/dbg_got.npy", got); np.save("/tmp/q397/A/dbg_xv.npy", xv); np.save("/tmp/q397/A/dbg_wv.npy", wv)
