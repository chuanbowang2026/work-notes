exec(open("/tmp/q397/A/dbg_dn.py").read().split("outs = []")[0])
import dtrace, isa
words = gatelib.param_words(k.spec, lay.values)
# 静态轨迹拿不到数据相关的槽数；用 Stream 跑一遍，记事件
seq = []
orig_run = dpath.run_events
core = dpath.Core(); ddr = gatelib.recording_ddr(lay); ddr.core = 0
with dtrace.Stream(k.dir, k.kernel_id, words, 0, (dpath.WINDOW_LO, dpath.WINDOW_HI), docc=pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc")) as st:
    def tap():
        for ev in st:
            if ev[0] == "wide":
                seq.append(ev)
            yield ev
    class S: pass
    s = S(); s.__iter__ = None
    import itertools
    gen = tap()
    class W:
        def __iter__(self): return gen
        def reply(self, v): st.reply(v)
    dpath.run_events(W(), ddr, core, st.reply)
start = next(i for i, e in enumerate(seq) if isa.decode(e[2], e[3])["_mnemonic"] == "m.gemm")
for e in seq[start - 3:start + 40]:
    x = isa.decode(e[2], e[3]); m = x["_mnemonic"]
    keys = {kk.split(".")[-1]: v for kk, v in x.items() if any(t in kk for t in ("addr", "exec_times", "dst", "src1", "src2")) and v}
    print(m, str(keys)[:200])
