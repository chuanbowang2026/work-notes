"""J 路：整模型两次运行（drive_I2）比 4 条短提示与各批每条的 token 是否逐个相同。"""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
s = ["short " + " ".join("same" if x.get("token_ids") == y.get("token_ids") else "DIFF" for x, y in zip(a.get("ttft", []), b.get("ttft", [])))]
for x, y in zip(a.get("batches", []), b.get("batches", [])):
    n = sum(p == q for p, q in zip(x["token_ids"], y["token_ids"]))
    s.append(f"b{x['batch']} {n}/{len(x['token_ids'])} same")
print("；".join(s))
