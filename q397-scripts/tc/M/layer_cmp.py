"""M 路：逐层落盘对比——不开 MTP 的第 1 个解码步（1 行）对开 MTP 的第 1 个验证步（γ+1 行）的第 0 行。
python layer_cmp.py <k0 dump 目录> <kN dump 目录> <提示词 token 数> <验证行数>"""
import json, sys, torch
a, b, plen, vrows = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def index(d):
    recs = [json.loads(l) for l in open(f"{d}/layers.jsonl")]
    by = {}
    for r in recs:
        by.setdefault((r["name"], r["out"]), []).append(r)
    return by
A, B = index(a), index(b)
def pick(lst, rows):
    seen_pf = False
    for r in lst:
        n = r["shape"][0] if r["shape"] else 0
        if n == plen:
            seen_pf = True
        elif seen_pf and n == rows:
            return r
    return None
for key in A:
    if key not in B or key[0].startswith("model.layers"):
        continue
    ra, rb = pick(A[key], 1), pick(B[key], vrows)
    if ra is None or rb is None:
        print(f"{key[0]}.o{key[1]}: 没找到（{ra is None}，{rb is None}）"); continue
    ta = torch.load(f"{a}/{key[0]}.o{key[1]}.c{ra['call']}.pt")
    tb = torch.load(f"{b}/{key[0]}.o{key[1]}.c{rb['call']}.pt")
    x, y = ta[0], tb[0]
    same = torch.equal(x.view(torch.int16) if x.dtype == torch.bfloat16 else x, y.view(torch.int16) if y.dtype == torch.bfloat16 else y)
    diff = (x.float() - y.float()).abs().max().item()
    print(f"{key[0]}.o{key[1]}: {'逐位相同' if same else f'不同 maxdiff {diff:.3g}'}")
