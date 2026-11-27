#!/bin/bash
# integ4 层程序：npu5 I4 r1 整模型导出（$W/steps/rank0）+ npu5 I4 的 triton 缓存 ⇒ 录图（--graph all）⇒ lp.multigraph（integ4 dopekern 仓内版，
# J 的放行规矩：ref/elf/mutate 必过、审计只许同步道数多、守卫留给板上；--split；--max-wide 1.05）出批 1/2/4 三张图的代表层 ⇒ $W/lp-full
# 用法：GRAPHS=<批1,批2,批4 的图号> ./lp-gen.sh
Q=/Users/tremblewang/Code/work/vllm/.q397; I=$Q/I4; W=$I/lp
export LP_SEED_GEN=shake256-bf16-f8 DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
PY=$Q/venv/bin/python
cd $I/dopekern/tools/layerprog
date
if [ ! -d $W/run/index ]; then
$PY -m lp.steps $W/steps/rank0 --out $W/run --graph all --triton-cache $W/triton-cache --unbound-zero || { echo steps-fail; exit 1; }
$PY - <<PYEOF || { echo index-fail; exit 1; }
import pathlib
from lp import cvxmap
W = pathlib.Path("$W"); run = W / "run"
tri = cvxmap.Index.load(run / "index")
dk = cvxmap.index_dopekern(pathlib.Path("$I/dopekern/target/dopekern/artifacts"), W / "dk-index")
cvxmap.Index.merge([tri, dk]).save(run / "index")
print("triton", len(tri.sources), "dopekern", len(dk.sources))
PYEOF
fi
[ -n "$GRAPHS" ] || { echo "录图好了，给 GRAPHS 再出包"; exit 0; }
nice -n 5 $PY -m lp.multigraph $W/run $W/work $W/lp-full --jobs ${JOBS:-4} --graphs $GRAPHS --layers ${LAYERS:-0,1,2,3,-1} --last-graphs ${LAST:-$GRAPHS} --split --max-wide 1.05 > $W/lp.log 2>&1; echo lp_rc=$?
grep -E "门禁|写成|放行份数|拆段|出包用时" $W/lp.log | cut -c1-250 | tail -40
date
