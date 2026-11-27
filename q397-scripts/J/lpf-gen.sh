#!/bin/bash
# J 路（integ3+R）：R 的 r3 整模型导出 steps-full-1126-1256（dopekern c3a2550）⇒ 录图 ⇒ 批 1/2/4 图（16/15/13）代表层出层程序 ⇒ $W/lp-full
Q=/Users/tremblewang/Code/work/vllm/.q397; G=$Q/tc/dopekern-J3; T=$G/target/J; W=$Q/J/lpf
export LP_SEED_GEN=shake256-bf16-f8 DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
PY=$Q/venv/bin/python
cd $G/tools/layerprog
date
if [ ! -d $W/run/index ]; then
$PY -m lp.steps $W/steps/rank0 --out $W/run --graph ${STEPGRAPHS:-all} --triton-cache $W/triton-cache --unbound-zero || { echo steps-fail; exit 1; }
$PY - <<PYEOF || { echo index-fail; exit 1; }
import pathlib
from lp import cvxmap
W = pathlib.Path("$W"); run = W / "run"
tri = cvxmap.Index.load(run / "index")
dk = cvxmap.index_dopekern(pathlib.Path("$Q/tc/dopekern-R3/target/dopekern/artifacts"), W / "dk-index")
cvxmap.Index.merge([tri, dk]).save(run / "index")
print("triton", len(tri.sources), "dopekern", len(dk.sources))
PYEOF
fi
nice -n 5 $PY $T/lpJ.py $W/run $W/work $W/${OUT:-lp-full} --jobs ${JOBS:-4} --graphs ${GRAPHS:-16,15,13} --layers ${LAYERS:-0,1,2,3,-1} --last-graphs ${LAST:-16,15,13} --split ${MAXW:+--max-wide $MAXW} > $W/lpJ${LOGSFX}.log 2>&1; echo lpJ_rc=$?
grep -E "门禁|写成|放行份数|拆段|出包用时" $W/lpJ${LOGSFX}.log | cut -c1-250 | tail -40
date
