#!/bin/bash
# integ2 层程序：npu5 r1 导出的 4 层各步（$W/steps/rank0）+ triton 缓存 ⇒ 录图目录 ⇒ 出包（lpG.py --build-only）⇒ 门禁、写目录（lpG2.py）⇒ $W/lp-l4
# 生成器用 dopekern-G 的 tools/layerprog（integ2 里这部分与 G 相同），dopekern 件来源对照用 integ2 的出件目录。
Q=/Users/tremblewang/Code/work/vllm/.q397; G=$Q/tc/dopekern-G; T=$G/target/G; W=$Q/I2/lp
export LP_SEED_GEN=shake256-bf16-f8 DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
PY=$Q/venv/bin/python
cd $G/tools/layerprog
date
$PY -m lp.steps $W/steps/rank0 --out $W/run --graph 1 --triton-cache $W/triton-cache --unbound-zero || { echo steps-fail; exit 1; }
$PY - <<PYEOF || { echo index-fail; exit 1; }
import pathlib
from lp import cvxmap
W = pathlib.Path("$W"); run = W / "run"
tri = cvxmap.Index.load(run / "index")
dk = cvxmap.index_dopekern(pathlib.Path("$Q/I2/dopekern/target/dopekern/artifacts"), W / "dk-index")
cvxmap.Index.merge([tri, dk]).save(run / "index")
print("triton", len(tri.sources), "dopekern", len(dk.sources))
PYEOF
nice -n 15 $PY $T/lpG.py $W/run $W/work $W/unused --jobs 2 --build-only > $W/lpG.log 2>&1; echo build_rc=$?
nice -n 15 $PY $T/lpG2.py $W/run $W/work $W/lp-l4 > $W/lpG2.log 2>&1; echo gates_rc=$?
grep -v "^包 .* ok" $W/lpG2.log | cut -c1-300 | tail -30
date
