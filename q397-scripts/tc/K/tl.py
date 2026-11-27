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
# 解码段：连续的重放（条目数 >= minent），之间的逐次发射
R = [i for i, e in enumerate(ev) if e[1] == "R" and int(e[2][6:] or 0) >= minent]
print("重放数", len(R), "条目分布", collections.Counter(ev[i][2] for i in R).most_common(8))
# 按重放条目分组，找连续段
gaps = collections.defaultdict(list)
detail = []
for a, b in zip(R, R[1:]):
    if ev[a][2] != ev[b][2]: continue
    dt = (ev[b][0] - ev[a][0]) / 1e6
    if dt > 1000: continue
    mids = ev[a + 1:b]
    gaps[ev[a][2]].append((dt, ev[a][4] / 1e6, ev[a][5] / 1e6, mids, ev[a][0]))
for name, lst in gaps.items():
    print(f"\n== {name}：相邻重放 {len(lst)} 对")
    lst2 = lst[len(lst) // 4:]
    print(f"  步墙钟中位 {statistics.median(x[0] for x in lst2):.2f} ms，重放主机 total 中位 {statistics.median(x[1] for x in lst2):.2f}，设备 {statistics.median(x[2] for x in lst2):.2f}")
    nm = collections.Counter(len(x[3]) for x in lst2)
    print("  中间逐次发射个数分布", nm.most_common(5))
    # 典型一步的发射
    x = lst2[len(lst2) // 2]
    t0 = x[4]
    print(f"  典型一步：步 {x[0]:.2f} ms，重放 total {x[1]:.2f}")
    rend = t0 + int(x[1] * 1e6)
    prev = rend
    for e in x[3]:
        print(f"    +{(e[0]-t0)/1e6:8.2f} ms  gap {(e[0]-prev)/1e6:6.2f}  {e[2]:40s} jobs {e[3]:3d} grid {e[6]:10s} host {e[4]/1e6:6.2f} dev {e[5]/1e3:7.1f}us")
        prev = e[0] + e[4]
    print(f"    下一重放 +{x[0]:.2f}  gap {(t0 + x[0]*1e6 - prev)/1e6:.2f}")
    # 统计：各 kernel 在步间的平均次数与 host 耗时
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for x in lst2:
        for e in x[3]:
            a_ = agg[e[2]]; a_[0] += 1; a_[1] += e[4] / 1e6; a_[2] += e[5] / 1e6
    n = len(lst2)
    print("  每步平均：")
    for k, (c, h, d) in sorted(agg.items(), key=lambda t: -t[1][1]):
        print(f"    {k:40s} {c/n:5.2f} 次  host {h/n:6.2f} ms  dev {d/n:6.3f} ms")
    tot_h = sum(v[1] for v in agg.values()) / n
    print(f"  图外发射 host 合计 {tot_h:.2f} ms/步；步墙钟-重放 total = {statistics.median(x[0]-x[1] for x in lst2):.2f} ms")
