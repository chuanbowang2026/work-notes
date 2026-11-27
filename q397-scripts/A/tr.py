"""调试：trace 一个 kabi ELF 目录，统计宽指令的路由，打印 m.gemm 的格式字段。用法：tr.py <elf 目录> [核号]"""
import json, sys, collections
from pathlib import Path
sys.path.insert(0, "/tmp/q397/tc/dopekern-A/tools/gates/elfexec")
import dtrace, isa
d = Path(sys.argv[1]); core = int(sys.argv[2]) if len(sys.argv) > 2 else 0
kabi = json.loads((d / "kabi.json").read_text())
words = []
base = 0x1000_0000
for i, w in enumerate(kabi["words"]):
    words.append(base + i * 0x100_0000 if w == "ptr" else (int(sys.argv[3 + len(words)]) if len(sys.argv) > 3 + len(words) else 1))
tr = dtrace.trace(d, int(kabi["kernel_id"], 16), words, core, docc="/tmp/q397/tc/docc-check/target/release/docc")
c = collections.Counter(r for _, r, _ in tr)
print(c.most_common())
shown = 0
for pc, r, s in tr:
    if r.startswith("tu") and shown < 6:
        x = isa.decode(r, s)
        print(r, {k: v for k, v in x.items() if any(t in k for t in ("fmt", "mm", "kk", "nn", "vec_mat", "init_acc", "dump", "scale"))})
        shown += 1
