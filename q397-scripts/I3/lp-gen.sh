#!/bin/bash
# integ3 层程序：npu5 r1 整模型导出的各档（$W/steps/rank0，批 1/2/4/8/16 五张图）+ npu5 I3 的 triton 缓存 ⇒ 录图目录（--graph all）
# ⇒ lpI3.py（J 路 lpJ.py 加 --layers：整模型各层同构，只出 LAYERS 那几层）出包、门禁（规矩同 G/J：ref/elf/mutate 必过，审计只许同步道数多）、写目录 ⇒ $W/lp-full
# 生成器用 integ3 的 dopekern（J 提速 + part + L 补种子），dopekern 件来源对照用 integ3 的出件目录。
Q=/Users/tremblewang/Code/work/vllm/.q397; I=$Q/I3; W=$I/lp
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
nice -n 15 $PY $I/lpI3.py $W/run $W/work $W/lp-full --jobs ${JOBS:-3} --layers ${LAYERS:-0,1,2,3,-1} ${GRAPHS:+--graphs $GRAPHS} ${LAST:+--last-graphs $LAST} ${SPLIT:+--split} > $W/lpI3.log 2>&1; echo lpI3_rc=$?
grep -v "^包 .* ok" $W/lpI3.log | cut -c1-300 | tail -60
date
