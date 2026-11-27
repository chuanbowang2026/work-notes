#!/bin/bash
# 用 integ3 生成器在 J 路的 L4 录图上重出某一段并过门禁（验证生成器改动）：lp-try.sh <图> <层> <芯粒> <段>
Q=/Users/tremblewang/Code/work/vllm/.q397; I=$Q/I3
export LP_SEED_GEN=shake256-bf16-f8 DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
cd $I/dopekern/tools/layerprog
W=$I/lp-try/g$1L$2c$3s$4
$Q/venv/bin/python - <<PY
import json, pathlib
from lp import k10, lpgates
run = pathlib.Path("$Q/J/lp/run"); W = pathlib.Path("$W")
k10.build(run, $2, W / "work", W / "bundle", graph_id=$1, naming="content", chip=$3, segment=$4)
res = lpgates.run_all(run, W / "bundle", W / "work")
print({k: (res.get(k) or {}).get("ok") for k in ("ref", "elf", "audit", "mutate", "guard")})
for f in res.get("fails", [])[:6]: print("  ", str(f)[:300])
PY
