"""ELF 层执行器跑 linear_w8p_k4096 的 t17_n2048（0 号核），按次序记 wq、ws、x 的读与 y 的写（偏移），看哪一块的地址不对。
用法：python trace_w8.py <件目录> <输出 json>"""
import json, os, pathlib, sys
ROOT = pathlib.Path("/Users/tremblewang/Code/work/vllm/.q397/tc/dopekern-E")
sys.path[:0] = [str(ROOT / "tools/gates"), str(ROOT / "tools/gates/elfexec"), str(ROOT / "python")]
import gatelib, dpath, dtrace
from dopekern import reference
art = pathlib.Path(sys.argv[1])
k = next(x for x in gatelib.load_kernels(art) if x.name == "linear_w8p_k4096")
case = next(c for c in reference.default().case_list(k.name, seed=0) if c.name == "t17_n2048")
lay = gatelib.layout(k.spec, case)
names = {lay.addrs[n]: n for n in lay.addrs}
log = []
class D(dpath.Ddr):
    def _n(self, rw, addr, n):
        for base, data in self.segments.items():
            if base <= addr and addr + n <= base + len(data):
                log.append((rw, names[base], addr - base, n)); return
    def read(self, addr, n):
        out = super().read(addr, n)
        if not self.in_window(addr, n): self._n("r", addr, n)
        return out
    def write(self, addr, p):
        super().write(addr, p)
        if not self.in_window(addr, len(p)): self._n("w", addr, len(p))
ddr = D({lay.addrs[n]: lay.initial[n] for n in lay.addrs}, window=True)
docc = os.environ["DOCC"]
words = gatelib.param_words(k.spec, lay.values)
core = dpath.Core()
with dtrace.Stream(k.dir, k.kernel_id, words, 0, (dpath.WINDOW_LO, dpath.WINDOW_HI), docc=docc, timeout=1800) as st:
    dpath.run_events(st, ddr, core, st.reply)
json.dump(log, open(sys.argv[2], "w"))
import numpy as np
from dopekern.refs import linear as L
from dopekern import ks1v
y = np.frombuffer(bytes(ddr.segments[lay.addrs["y"]]), dtype="<u2").reshape(17, 2048)
x = np.frombuffer(case.buffers["x"], dtype="<u2").reshape(-1, 4096)[:17]
w = L.w8_values(case.buffers["wq"], 2048, 4096)
sc = np.frombuffer(case.buffers["ws"], dtype="<f4").reshape(32, -1)[:, :2048].astype(np.float64)
ref = L.chain_w8(ks1v.bf16_bits_to_f64(x), w, sc).astype(np.uint16)
np.save(sys.argv[2] + ".y.npy", y); np.save(sys.argv[2] + ".ref.npy", ref)
bad = (y != ref)
print("bad cols blocks", sorted({c // 256 for c in np.nonzero(bad.any(0))[0]}), "bad rows", sorted({int(r) for r in np.nonzero(bad.any(1))[0]}))
print(len(log))
