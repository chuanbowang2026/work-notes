"""E 路（同 B 路 cmp.py）：比两次运行的 tokens 与每步摘要。用法：cmp.py <目录 a> <目录 b>；逐位相同退出 0。"""
import json, sys, pathlib
def load(d):
    d = pathlib.Path(d)
    r = json.loads((d / "run.json").read_text())
    dg = d / "run.evidence/runs/mm.digests.rank0.jsonl"
    digs = [json.loads(l)["digest"] for l in dg.read_text().splitlines()] if dg.exists() else []
    return [q.get("tokens") for q in r.get("requests", [])], digs, r.get("ok")
ta, da, oka = load(sys.argv[1]); tb, db, okb = load(sys.argv[2])
same_t = ta == tb and bool(ta); same_d = da == db and bool(da)
print(f"ok {oka}/{okb} tokens {'same' if same_t else 'DIFF'} digests {len(da)}/{len(db)} {'same' if same_d else 'DIFF'}")
sys.exit(0 if same_t and same_d else 1)
