"""J 路：比两次批量运行（drive_I2）每批每条的 token 与每步摘要；逐位相同退出 0。用法 cmpb.py <目录 a> <目录 b>"""
import json, sys, pathlib
def load(d):
    d = pathlib.Path(d)
    r = json.loads((d / "run.json").read_text())
    dg = d / "run.evidence/runs/mm.digests.rank0.jsonl"
    digs = [json.loads(l)["digest"] for l in dg.read_text().splitlines()] if dg.exists() else []
    return {b["batch"]: b["token_ids"] for b in r.get("batches", [])}, digs, r.get("ok")
ta, da, oka = load(sys.argv[1]); tb, db, okb = load(sys.argv[2])
per = " ".join(f"b{k}:{'same' if ta.get(k) == tb.get(k) else 'DIFF'}" for k in sorted(set(ta) | set(tb)))
same_t = ta == tb and bool(ta); same_d = da == db and bool(da)
first = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), None)
print(f"ok {oka}/{okb} tokens {per} digests {len(da)}/{len(db)} {'same' if same_d else f'DIFF（第 {first} 步起）'}")
sys.exit(0 if same_t and same_d else 1)
