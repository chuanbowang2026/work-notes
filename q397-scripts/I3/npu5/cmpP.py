"""P 路：比两次 drive_P 运行每批每条的 token 与每步摘要（按请求名对齐），打印各批首步凑齐情况。cmpP.py <a> <b>"""
import json, sys, pathlib, collections
def load(d):
    d = pathlib.Path(d); r = json.loads((d / "run.json").read_text())
    dg = d / "run.evidence/runs/mm.digests.rank0.jsonl"
    per = collections.defaultdict(list)
    if dg.exists():
        for l in dg.read_text().splitlines():
            x = json.loads(l); per[x["req_id"].split("-")[0]].append(x["digest"])
    return r, per
ra, da = load(sys.argv[1]); rb, db = load(sys.argv[2])
ok = True
for ba, bb in zip(ra["batches"], rb["batches"]):
    st = ba["token_ids"] == bb["token_ids"]
    ok &= st
    print(f"b{ba['batch']}: first_step {ba.get('first_step_outputs')}/{bb.get('first_step_outputs')} tokens {'same' if st else 'DIFF ' + str([i for i,(x,y) in enumerate(zip(ba['token_ids'], bb['token_ids'])) if x!=y])}")
diff = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
ok &= not diff and bool(da)
print(f"digests reqs {len(da)}/{len(db)} {'same' if not diff else 'DIFF ' + ' '.join(diff)}")
sys.exit(0 if ok else 1)
