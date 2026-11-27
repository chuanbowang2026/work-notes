"""kout/<件> 的第 0 例在核 0 上的宽指令序列（数据相关的窗口照 ELF 层执行器回答）。用法：dbg_tr.py <件名> <起> <条数>"""
import sys, pathlib, json
R = pathlib.Path("/tmp/q397/tc/dopekern-A")
sys.path[:0] = [str(R / "tools/gates"), str(R / "tools/gates/elfexec"), str(R / "python")]
import gatelib, dpath, dtrace, isa
from dopekern import reference
name = sys.argv[1]; lo = int(sys.argv[2]); cnt = int(sys.argv[3])
k0 = [x for x in gatelib.load_kernels(R / "target/dopekern/artifacts") if x.name == name][0]
d = pathlib.Path("/tmp/q397/A/kout") / name
kabi = json.loads((d / "kabi.json").read_text())
case = reference.default().case_list(name, seed=0)[0]
lay = gatelib.layout(k0.spec, case)
words = gatelib.param_words(k0.spec, lay.values)
core = dpath.Core(); ddr = gatelib.recording_ddr(lay); ddr.core = 0
seq = []
with dtrace.Stream(d, int(kabi["kernel_id"], 16), words, 0, (dpath.WINDOW_LO, dpath.WINDOW_HI), docc=pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc")) as st:
    def gen():
        for ev in st:
            if ev[0] == "wide": seq.append(ev)
            yield ev
    class W:
        def __iter__(self): return gen()
    dpath.run_events(W(), ddr, core, st.reply)
g = [i for i, e in enumerate(seq) if isa.decode(e[2], e[3])["_mnemonic"] == "m.gemm"]
print("gemm", len(g), "first at", g[:3])
for e in seq[lo:lo + cnt]:
    x = isa.decode(e[2], e[3]); m = x["_mnemonic"]
    keys = {kk.split(".")[-1]: v for kk, v in x.items() if any(t in kk for t in ("addr", "exec_times", "stride", "mask")) and v}
    print(m, str(keys)[:220])
