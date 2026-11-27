"""M 路：两遍的 logits 摘要逐 token 比（drive 的 evidence/runs/*.digests.rank0.jsonl）。每个请求按出现次序排，验证步一行里几个摘要按生成次序展开。
python3 dig_M.py <参照 jsonl> <MTP jsonl>"""
import json, sys
def load(path):
    reqs = {}
    for line in open(path):
        r = json.loads(line)
        d = r["digest"]
        if d is None:
            continue
        seq = d if isinstance(d, list) else [x for x in str(d).replace(";", ",").split(",") if x]
        reqs.setdefault(r["req_id"].split("-")[0], []).extend(seq)
    return reqs
a, b = load(sys.argv[1]), load(sys.argv[2])
ok = True
for rid in a:
    x, y = a[rid], b.get(rid, [])
    n = min(len(x), len(y))
    first = next((i for i in range(n) if x[i] != y[i]), None)
    print(f"{rid}: 参照 {len(x)} 个、MTP {len(y)} 个，前 {n} 个{'逐位相同' if first is None else f'第 {first} 个起不同'}")
    ok &= first is None
print("ALL_SAME" if ok else "DIFF")
