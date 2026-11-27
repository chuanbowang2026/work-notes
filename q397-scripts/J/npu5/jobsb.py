"""J 路：日志里图重放的设备时间（device_ns），按顺序切成批 1/2/4/8/16 五段（drive 依次跑、每批重放数相同），各取后 2/3 的中位。
python3 jobsb.py <journal/mm> [批列表，缺省 1,2,4,8,16]"""
import sys, mmap, statistics
from pathlib import Path
sys.path.insert(0, str(Path.home() / "workspace/qwen397b/perf/G/vllm-dope"))
from tools import journal_summary as js
p = Path(sys.argv[1]); p = p / "journal.bin" if p.is_dir() else p
begin, reps = {}, []
with open(p, "rb") as f:
    buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    sc = js._Scan.__new__(js._Scan)
    try:
        sc.__init__()
    except TypeError:
        pass
    for kind, seq, payload in js._iter_frames(buf, sc):
        if kind == js.KIND_REPLAY_BEGIN:
            begin[seq] = dict(js._lines(payload))
        elif kind == js.KIND_REPLAY_END:
            reps.append((begin.get(seq, {}), dict(js._lines(payload))))
bs = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8,16").split(",")]
n = len(reps) // len(bs)
out = []
for i, bb in enumerate(bs):
    seg = reps[i * n:(i + 1) * n]
    dev = sorted(int(fl.get("device_ns", 0)) for _, fl in seg[n // 3:])
    tot = sorted(int(fl.get("total_ns", 0)) for _, fl in seg[n // 3:])
    out.append(f"b{bb}: 设备 {dev[len(dev)//2]/1e6:.2f} ms 总 {tot[len(tot)//2]/1e6:.2f} ms 条目 {seg[0][0].get('entries')}")
print(f"共 {len(reps)} 次重放；" + "；".join(out))
