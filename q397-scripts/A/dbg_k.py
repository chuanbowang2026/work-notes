"""用 kout/<件> 的 ELF（不是出件目录的）跑 ELF 层对参照。用法：dbg_k.py <件名> [用例序号]"""
import sys, pathlib, json, numpy as np
R = pathlib.Path("/Users/tremblewang/Code/work/vllm/.q397/tc/dopekern-A")
sys.path[:0] = [str(R / "tools/gates"), str(R / "tools/gates/elfexec"), str(R / "python")]
import gatelib
from dopekern import reference, abi
name = sys.argv[1]; ci = int(sys.argv[2]) if len(sys.argv) > 2 else 0
k0 = [x for x in gatelib.load_kernels(R / "target/dopekern/artifacts") if x.name == name][0]
d = pathlib.Path("/Users/tremblewang/Code/work/vllm/.q397/A/kout") / name
kabi = json.loads((d / "kabi.json").read_text())
k = gatelib.Kernel(name=name, family="moe", dir=d, cvxo=k0.cvxo, kernel_id=int(kabi["kernel_id"], 16), kabi=kabi, spec=k0.spec)
reg = reference.default()
case = reg.case_list(name, seed=0)[ci]
lay = gatelib.layout(k.spec, case)
mem = {lay.addrs[n]: bytearray(lay.initial[n]) for n in lay.addrs}
exp = {}
reg.run(k.spec, lay.values, read=lambda a, n: bytes(mem[a][:n]), write=lambda a, p: exp.__setitem__(a, bytes(p)))
elf = gatelib.run_elf(pathlib.Path("/Users/tremblewang/Code/work/vllm/.q397/tc/docc-check/target/release/docc"), k, lay)
print(name, case.name, "problems", elf["problems"], "wide", elf["wide"])
for n, data in elf["finals"].items():
    if lay.access[n] == "r": continue
    want = exp.get(lay.addrs[n])
    print(" ", n, "SAME" if want == data else f"DIFF {sum(a != b for a, b in zip(data, want))} bytes")
