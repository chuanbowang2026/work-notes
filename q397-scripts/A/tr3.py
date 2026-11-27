import json, sys
from pathlib import Path
sys.path.insert(0, "/tmp/q397/tc/dopekern-A/tools/gates/elfexec")
import dtrace, isa
d = Path(sys.argv[1]); route = sys.argv[2]; n = int(sys.argv[3])
kabi = json.loads((d / "kabi.json").read_text())
words = [0x1000_0000 + i * 0x100_0000 if w == "ptr" else 1 for i, w in enumerate(kabi["words"])]
tr = dtrace.trace(d, int(kabi["kernel_id"], 16), words, 0, docc="/tmp/q397/tc/docc-check/target/release/docc")
for pc, r, s in [t for t in tr if t[1] == route][:n]:
    x = isa.decode(r, s)
    print(r, {k: v for k, v in x.items() if v})
