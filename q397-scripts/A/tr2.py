"""调试：按序打印宽指令（路由 + 关键字段）。用法：tr2.py <elf 目录> <核> <起> <止> [标量字...]"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/tmp/q397/tc/dopekern-A/tools/gates/elfexec")
import dtrace, isa
d = Path(sys.argv[1]); core = int(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4])
scal = [int(v) for v in sys.argv[5:]]
kabi = json.loads((d / "kabi.json").read_text())
words, si = [], 0
for i, w in enumerate(kabi["words"]):
    if w == "ptr":
        words.append(0x1000_0000 + i * 0x100_0000)
    else:
        words.append(scal[si] if si < len(scal) else 1); si += 1
tr = dtrace.trace(d, int(kabi["kernel_id"], 16), words, core, docc="/tmp/q397/tc/docc-check/target/release/docc")
print(len(tr), "条")
KEYS = ("fmt", "mm", "kk", "nn", "vec_mat", "init_acc", "dump", "len", "addr", "exec_times", "op", "mode", "acc")
for i, (pc, r, s) in enumerate(tr[lo:hi], lo):
    try:
        x = isa.decode(r, s)
    except Exception as e:
        x = {"?": str(e)[:40]}
    brief = {k.split(".")[-1]: v for k, v in x.items() if any(t in k for t in KEYS)}
    print(i, hex(pc), r, str(brief)[:230])
