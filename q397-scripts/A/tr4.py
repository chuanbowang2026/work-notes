import json, sys, collections
from pathlib import Path
sys.path.insert(0, "/Users/tremblewang/Code/work/vllm/.q397/tc/dopekern-A/tools/gates/elfexec")
import dtrace, isa
d = Path(sys.argv[1])
kabi = json.loads((d / "kabi.json").read_text())
words = [0x1000_0000 + i * 0x100_0000 if w == "ptr" else 1 for i, w in enumerate(kabi["words"])]
tr = dtrace.trace(d, int(kabi["kernel_id"], 16), words, 0, docc="/Users/tremblewang/Code/work/vllm/.q397/tc/docc-check/target/release/docc")
c = collections.Counter()
seq = []
for pc, r, s in tr:
    if r == "end": continue
    m = isa.decode(r, s).get("_mnemonic", r)
    c[m] += 1
    seq.append(m)
print(c.most_common(30))
# 连续相同的段
runs = []
for m in seq:
    if runs and runs[-1][0] == m: runs[-1][1] += 1
    else: runs.append([m, 1])
print([f"{m}x{n}" for m, n in runs if n >= 8][:40])
