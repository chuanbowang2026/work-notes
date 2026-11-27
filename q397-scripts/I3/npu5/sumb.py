"""J 路：drive_I2 记录的批量结果一行一批（token/s、每步中位）。"""
import json, sys
r = json.load(open(sys.argv[1]))
print("ok", r.get("ok"), *(f"b{b['batch']}={b['tok_per_s']}({b['step_ms_median']}ms)" for b in r.get("batches", [])),
      ("error " + r["error"]["message"][:200]) if r.get("error") else "")
for k, v in (r.get("layers") or {}).items():
    print(k, v)
