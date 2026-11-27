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
import statistics as st
big = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
R = [i for i, e in enumerate(ev) if e[1] == "R" and int(e[2][6:] or 0) >= big]
print("大图重放", len(R), collections.Counter(ev[i][2] for i in R).most_common(4))
steps = []
for a, b in zip(R, R[1:]):
    dt = (ev[b][0] - ev[a][0]) / 1e6
    if dt > 2000: continue
    steps.append((dt, ev[a:b]))
steps = steps[len(steps) // 4:]
print("步数", len(steps), "步墙钟中位", round(st.median(x[0] for x in steps), 2), "ms")
agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
for dt, es in steps:
    for e in es:
        k = (e[1], e[2]); agg[k][0] += 1; agg[k][1] += e[4] / 1e6; agg[k][2] += e[5] / 1e6
n = len(steps)
tot_h = sum(v[1] for v in agg.values()) / n; tot_d = sum(v[2] for v in agg.values()) / n
print(f"每步：发射/重放主机 total 合计 {tot_h:.2f} ms，设备合计 {tot_d:.2f} ms，墙钟中位 {st.median(x[0] for x in steps):.2f} ms")
for k, v in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    print(f"  {k[0]} {k[1]:40s} {v[0]/n:6.2f} 次/步  host {v[1]/n:8.2f} ms  dev {v[2]/n:8.2f} ms")
dt, es = steps[len(steps) // 2]
t0 = es[0][0]; prev = t0
print(f"典型一步 {dt:.2f} ms：")
for e in es:
    print(f"  +{(e[0]-t0)/1e6:8.2f} gap {(e[0]-prev)/1e6:6.2f} {e[1]} {e[2]:36s} jobs {e[3]:4d} host {e[4]/1e6:7.2f} dev {e[5]/1e6:7.2f} ms")
    prev = e[0] + e[4]
