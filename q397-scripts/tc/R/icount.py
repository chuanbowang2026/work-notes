"""R 路探针（不进仓）：在 ELF 层执行器里跑某件的门禁用例，按核统计宽指令（按名字），另把指令序列（pc、名字）写出来供分析。

    python icount.py <出件目录> <件名> [用例名] [--seq out.json]
"""
import json
import pathlib
import sys

W = pathlib.Path(sys.argv[0]).resolve().parent
TREE = pathlib.Path(__import__("os").environ["DK_TREE"])
sys.path.insert(0, str(TREE / "tools/gates"))
sys.path.insert(0, str(TREE / "tools/gates/elfexec"))
sys.path.insert(0, str(TREE / "python"))
import gatelib  # noqa: E402
import dpath  # noqa: E402
from dopekern import reference  # noqa: E402

arts = pathlib.Path(sys.argv[1])
name = sys.argv[2]
want_case = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else None
seq_out = sys.argv[sys.argv.index("--seq") + 1] if "--seq" in sys.argv else None
ks = [k for k in gatelib.load_kernels(arts) if k.name == name]
assert ks, name
k = ks[0]
reg = reference.default()
cases = [c for c in reg.case_list(k.name, seed=0) if want_case is None or c.name == want_case]
seqs = {}
orig = dpath.run_line


def rec(pc, route, slots, ddr, core):
    orig(pc, route, slots, ddr, core)
    if core.ended_at is None:
        d = dpath.isa.decode(route, slots)
        seqs.setdefault(id(core), []).append((pc, d["_name"]))


dpath.run_line = rec
import os  # noqa: E402

docc = pathlib.Path(os.environ["DOPEKERN_DOCC"])
for c in cases[:1]:
    lay = gatelib.layout(k.spec, c)
    seqs.clear()
    res = gatelib.run_elf(docc, k, lay)
    print(c.name, "ok", res["ok_run"], res["problems"][:1], "wide", res["wide"], "window_loads", res["window_loads"])
    for i, (cid, s) in enumerate(seqs.items()):
        hist = {}
        for _, n in s:
            hist[n] = hist.get(n, 0) + 1
        print(f" core{i}: {len(s)} 条", sorted(hist.items(), key=lambda x: -x[1])[:25])
    if seq_out:
        pathlib.Path(seq_out).write_text(json.dumps([s for s in seqs.values()]))
