"""调试：一个件、一个用例：ELF 层执行器的终值对 Python 参照，按元素看差在哪。用法：dbg_elf.py <件名> [用例序号] [件目录]"""
import sys, pathlib, numpy as np
R = pathlib.Path("/tmp/q397/tc/dopekern-A")
sys.path[:0] = [str(R / "tools/gates"), str(R / "tools/gates/elfexec"), str(R / "python")]
import gatelib
from dopekern import reference
name = sys.argv[1]; ci = int(sys.argv[2]) if len(sys.argv) > 2 else 0
art = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else R / "target/dopekern/artifacts"
k = [x for x in gatelib.load_kernels(art) if x.name == name][0]
reg = reference.default()
case = reg.case_list(name, seed=0)[ci]
lay = gatelib.layout(k.spec, case)
mem = {lay.addrs[n]: bytearray(lay.initial[n]) for n in lay.addrs}
exp = {}
reg.run(k.spec, lay.values, read=lambda a, n: bytes(mem[a][:n]), write=lambda a, p: exp.__setitem__(a, bytes(p)))
elf = gatelib.run_elf(pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc"), k, lay)
print("problems", elf["problems"])
for n, data in elf["finals"].items():
    if lay.access[n] == "r": continue
    want = exp.get(lay.addrs[n])
    if want is None or want == data: print(n, "same" if want else "noexp"); continue
    if n == "tab":
        print(n, "diff"); continue
    g = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)
    w = (np.frombuffer(want, "<u2").astype(np.uint32) << 16).view(np.float32)
    d = np.nonzero(np.frombuffer(data, "<u2") != np.frombuffer(want, "<u2"))[0]
    print(n, "ndiff", len(d), "of", len(g), "first idx", d[:12])
    print(" got ", g[d[:8]]); print(" want", w[d[:8]])
