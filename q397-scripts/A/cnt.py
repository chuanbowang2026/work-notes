import sys, pathlib, json, collections
R = pathlib.Path("/tmp/q397/tc/dopekern-A")
sys.path[:0] = [str(R / "tools/gates"), str(R / "tools/gates/elfexec"), str(R / "python")]
import gatelib, dpath, dtrace, isa
from dopekern import reference
name = sys.argv[1]
k0 = [x for x in gatelib.load_kernels(R / "target/dopekern/artifacts") if x.name == name][0]
case = reference.default().case_list(name, seed=0)[0]
lay = gatelib.layout(k0.spec, case)
words = gatelib.param_words(k0.spec, lay.values)
core = dpath.Core(); ddr = gatelib.recording_ddr(lay); ddr.core = 0
c = collections.Counter()
with dtrace.Stream(k0.dir, k0.kernel_id, words, 0, (dpath.WINDOW_LO, dpath.WINDOW_HI), docc=pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc")) as st:
    def gen():
        for ev in st:
            if ev[0] == "wide": c[isa.decode(ev[2], ev[3])["_mnemonic"]] += 1
            yield ev
    class W:
        def __iter__(self): return gen()
    dpath.run_events(W(), ddr, core, st.reply)
print(name, sum(c.values()), c.most_common(14))
