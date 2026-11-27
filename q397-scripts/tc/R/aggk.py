"""K 路：日志时间线。python3 tl.py <journal.bin> [最小条目数]：找出成串的图重放（解码段），列相邻两次重放之间的逐次发射与主机耗时。"""
import sys, mmap, statistics, collections
from pathlib import Path
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else str(Path.home() / "workspace/qwen397b/perf/I2/vllm-dope"))
from tools import journal_summary as js
p = Path(sys.argv[1]); p = p / "journal.bin" if p.is_dir() else p
minent = int(sys.argv[2]) if len(sys.argv) > 2 else 100
f = open(p, "rb"); buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
sc = js._Scan(p, p.stat().st_size)
ev = []  # (t_submit, kind, name, jobs, total_ns, device_ns)
pend = {}
def kv(payload):
    d = {}
    for line in payload.split(b"\n"):
        if b" " in line:
            k, v = line.split(b" ", 1)
            k = k.decode("latin1")
            if k not in d: d[k] = v.decode("latin1", "replace")
    return d
for kind, seq, payload in js._iter_frames(buf, sc):
    if kind in (1, 5):
        d = kv(payload); pend[("L", seq)] = [int(d.get("submitted_unix_ns", 0)), "L", d.get("kernel", "?"), int(d.get("jobs", 1)), 0, 0, d.get("grid", "")]
    elif kind in (2, 6):
        d = kv(payload); e = pend.pop(("L", seq), None)
        if e:
            e[4] = int(d.get("total_ns", 0)); e[5] = int(d.get("device_ns", 0) or 0); ev.append(e)
    elif kind == 3:
        d = kv(payload); pend[("R", seq)] = [int(d.get("submitted_unix_ns", 0)), "R", f"replay{d.get('entries')}", int(d.get("jobs", 0)), 0, 0, ""]
    elif kind == 4:
        d = kv(payload); e = pend.pop(("R", seq), None)
        if e:
            e[4] = int(d.get("total_ns", 0)); e[5] = int(d.get("device_ns", 0) or 0); ev.append(e)
ev.sort()
# 按 kernel 汇总（逐次发射；重放单列）：次数、设备自报耗时、主机耗时；按「族」再并一层
def fam(n):
    for k, f in (("moe_gu", "moe_gu"), ("moe_dn", "moe_dn"), ("moe_route", "moe_route"), ("moe_", "moe_other"), ("linear_", "linear"),
                 ("mm_", "mm(Triton)"), ("attn", "attention"), ("gdn", "gdn"), ("conv", "gdn"), ("rms", "norm"), ("norm", "norm"),
                 ("rotary", "rotary"), ("rope", "rotary"), ("copy", "copy"), ("rows_from_blocks", "rows_from_blocks"), ("silu", "silu"),
                 ("sigmoid", "elementwise"), ("mul_", "elementwise"), ("add_", "elementwise"), ("exchange", "exchange"), ("xe", "exchange")):
        if k in n:
            return f
    return "other"
c = collections.defaultdict(lambda: [0, 0, 0])
for e in ev:
    k = e[2] if e[1] == "L" else "<" + e[2] + ">"
    c[k][0] += 1; c[k][1] += e[5]; c[k][2] += e[4]
steps = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
tot = sum(v[1] for v in c.values())
print(f"发射 {sum(v[0] for v in c.values())} 次，设备合计 {tot/1e6:.1f} ms（÷{steps:g} 步 = {tot/1e6/steps:.2f} ms/步）")
F = collections.defaultdict(lambda: [0, 0])
for k, v in c.items():
    F[fam(k)][0] += v[0]; F[fam(k)][1] += v[1]
for f, v in sorted(F.items(), key=lambda kv: -kv[1][1]):
    print(f"  族 {f:18s} {v[0]/steps:8.1f} 次/步  设备 {v[1]/1e6/steps:8.2f} ms/步  每次 {v[1]/max(v[0],1)/1e3:7.1f} us")
for k, v in sorted(c.items(), key=lambda kv: -kv[1][1])[:40]:
    print(f"  {k:46s} {v[0]/steps:8.1f} 次/步  设备 {v[1]/1e6/steps:8.2f} ms/步  每次 {v[1]/max(v[0],1)/1e3:7.1f} us  主机每次 {v[2]/max(v[0],1)/1e3:7.1f} us")
