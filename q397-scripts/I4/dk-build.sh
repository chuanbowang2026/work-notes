#!/bin/bash
# integ4 dopekern（= H2 b64f61a〔R_i3 c3a2550 + 窄 FP8 线性件〕+ J_i3 lp.multigraph）：全量出件（两版 docc）+ 源码包；
# 门禁：R 改的 moe 族、H2 改的 linear 族（五道）；layerprog 测试
Q=/Users/tremblewang/Code/work/vllm/.q397; I=$Q/I4
cd $I/dopekern
export TOOLCHAIN=$Q/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=$Q/tc/rust/dist/dopamine DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
date
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=$Q/venv/bin/python > $I/dk-build.log 2>&1; echo wheel_rc=$?
grep -E "^BUILD|^BUNDLE" $I/dk-build.log
date
(cd tools/layerprog && $Q/venv/bin/python -m pytest -q -p no:cacheprovider tests > $I/lp-tests.log 2>&1; echo lptests_rc=$?; tail -2 $I/lp-tests.log)
$Q/venv/bin/python tools/gates/run.py --no-build --family moe linear --out $I/dk-gates > $I/dk-gates.log 2>&1; echo gates_rc=$?
grep '^GATE' $I/dk-gates.log
date
