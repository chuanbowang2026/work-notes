"""把 journal.bin 里录完图之后、夹在图重放之间的逐次发射段（=预填步）逐段汇总：发射数、作业数、墙钟、设备时间、按 kernel。
python3 jprefill.py <vllm-dope 目录> <journal.bin> [段数上限]"""
import sys, mmap, struct, collections
sys.path.insert(0, sys.argv[1])
from tools import journal_summary as J
path = sys.argv[2]; limit = int(sys.argv[3]) if len(sys.argv) > 3 else 12
f = open(path, 'rb'); buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
scan = J._Scan(path=path, size=len(buf))
segs = []; cur = None; seen_replay = False; openk = {}
def new():
    return {"launches": 0, "jobs": 0, "t0": None, "t1": None, "dev": 0, "by": collections.Counter(), "byjobs": collections.Counter(),
            "bydev": collections.Counter(), "host": collections.Counter(), "ops": collections.Counter(), "hk": collections.Counter(), "gap": collections.Counter(), "last": None}
for kind, seq, payload in J._iter_frames(buf, scan):
    if kind == J.KIND_REPLAY_BEGIN:
        seen_replay = True
        if cur and cur["launches"]:
            segs.append(cur)
        cur = None
        continue
    if not seen_replay:
        continue
    if kind == J.KIND_BEGIN:
        h = J._begin_head(payload); k = h.get("kernel", "?"); jobs = int(h.get("jobs", "1")); t = int(h.get("submitted_unix_ns", "0"))
        n = 1
    elif kind == J.KIND_JOBS_BEGIN:
        (abi_len,) = struct.unpack_from("<I", payload, 0); at = 4 + abi_len
        (n,) = struct.unpack_from("<I", payload, at); at += 4
        jobs = 0; k = "?"; t = 0
        for i in range(n):
            (ln,) = struct.unpack_from("<I", payload, at); at += 4
            h = J._head(payload[at:at + ln]); jobs += int(h.get("jobs", "1"))
            if i == 0: k, t = h.get("kernel", "?"), int(h.get("submitted_unix_ns", "0"))
            at += ln
    elif kind in (J.KIND_END, J.KIND_JOBS_END):
        if cur is None: continue
        k = openk.pop(seq, "?")
        if kind == J.KIND_END:
            fl = dict(J._lines(payload))
        else:
            (cnt,) = struct.unpack_from("<I", payload, 0); (ln,) = struct.unpack_from("<I", payload, 4)
            fl = dict(J._lines(payload[8:8 + ln])); at = 8 + ln; d = 0
            for _ in range(cnt):
                (ol,) = struct.unpack_from("<I", payload, at); at += 4
                ff = dict(J._lines(payload[at:at + ol])); at += ol
                try: d += int(ff.get("device_ns", "x"))
                except ValueError: pass
            fl["device_ns"] = str(d)
        try:
            dn = int(fl.get("device_ns", "0")); cur["dev"] += dn; cur["bydev"][k] += dn
        except ValueError: pass
        for key, v in fl.items():
            if key in ("seq", "kernel", "result", "jobs", "jobs_done", "code", "message", "device_ns"): continue
            try: cur["host"][key] += int(v)
            except ValueError: pass
        try: cur["hk"][k] += int(fl.get("total_ns", "0"))
        except ValueError: pass
        continue
    else:
        continue
    if cur is None: cur = new()
    openk[seq] = k
    cur["launches"] += n; cur["jobs"] += jobs; cur["by"][k] += n; cur["byjobs"][k] += jobs; cur["ops"][k] += 1
    if t and cur["last"]:
        cur["gap"][cur["last"]] += 0  # placeholder
    if t:
        if cur.get("pt"): cur["gap"][k] += t - cur["pt"]
        cur["pt"] = t
    if t:
        cur["t0"] = cur["t0"] or t; cur["t1"] = t
if cur and cur["launches"]: segs.append(cur)
segs = [x for x in segs if x["launches"] >= 100]
print("段数(发射≥100)", len(segs))
for i, s in enumerate(segs[:limit]):
    wall = (s["t1"] - s["t0"]) / 1e9 if s["t0"] else 0
    print(f"== 段 {i}: 发射 {s['launches']} 作业 {s['jobs']} 首末提交跨度 {wall:.3f} s 设备 {s['dev']/1e6:.1f} ms 主机段 " +
          ", ".join(f"{k} {v/1e6:.0f}ms" for k, v in s["host"].most_common(6)))
    print(f"   提交次数 {sum(s['ops'].values())}；主机 total {sum(s['hk'].values())/1e6:.0f} ms；提交间隔和 {sum(s['gap'].values())/1e6:.0f} ms")
    for k, c in sorted(s["by"].items(), key=lambda kv: -s["gap"][kv[0]])[:45]:
        print(f"   {c:5d} 发射 {s['ops'][k]:5d} 次提交 设备 {s['bydev'][k]/1e6:8.2f} ms 主机 {s['hk'][k]/1e6:8.1f} ms 到此提交的间隔 {s['gap'][k]/1e6:8.1f} ms  {k}")
