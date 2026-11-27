#!/bin/bash
# M 路 dopekern：全量出件（两版 docc）+ 源码包，再对 gdn 族跑五道门禁
Q=/Users/tremblewang/Code/work/vllm/.q397; M=$Q/tc/M
cd $Q/tc/dopekern-M
export TOOLCHAIN=$Q/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=$Q/tc/rust/dist/dopamine DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
date
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=$Q/venv/bin/python > $M/dk-build.log 2>&1; echo wheel_rc=$?
grep -E "^BUILD|^BUNDLE" $M/dk-build.log
date
$Q/venv/bin/python tools/gates/run.py --no-build --family gdn --out $M/dk-gates > $M/dk-gates.log 2>&1; echo gates_rc=$?
grep '^GATE' $M/dk-gates.log
date
