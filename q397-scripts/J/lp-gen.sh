#!/bin/bash
# J 层程序：npu5 j1 导出的 L4 各档（$W/steps/rank0，5 张图）+ triton 缓存 ⇒ 录图目录（--graph all）⇒ lpJ.py 出包、门禁、写目录 ⇒ $W/lp-l4
Q=/Users/tremblewang/Code/work/vllm/.q397; G=$Q/tc/dopekern-J; T=$G/target/J; W=$Q/J/lp
export LP_SEED_GEN=shake256-bf16-f8 DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
PY=$Q/venv/bin/python
cd $G/tools/layerprog
date
if [ ! -s $W/run/index/MANIFEST.json ] && [ ! -d $W/run/index ]; then
$PY -m lp.steps $W/steps/rank0 --out $W/run --graph all --triton-cache $W/triton-cache --unbound-zero || { echo steps-fail; exit 1; }
$PY - <<PYEOF || { echo index-fail; exit 1; }
import pathlib
from lp import cvxmap
W = pathlib.Path("$W"); run = W / "run"
tri = cvxmap.Index.load(run / "index")
dk = cvxmap.index_dopekern(pathlib.Path("$Q/I2/dopekern/target/dopekern/artifacts"), W / "dk-index")
cvxmap.Index.merge([tri, dk]).save(run / "index")
print("triton", len(tri.sources), "dopekern", len(dk.sources))
PYEOF
fi
nice -n 15 $PY $T/lpJ.py $W/run $W/work $W/lp-l4 --jobs ${JOBS:-3} ${GRAPHS:+--graphs $GRAPHS} > $W/lpJ.log 2>&1; echo lpJ_rc=$?
grep -v "^包 .* ok" $W/lpJ.log | cut -c1-300 | tail -40
date
