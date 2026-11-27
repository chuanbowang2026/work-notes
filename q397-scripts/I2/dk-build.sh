#!/bin/bash
# integ2 dopekern：全量出件（两版 docc）+ 源码包，再对 linear 族跑门禁（E、H 改的件）
Q=/Users/tremblewang/Code/work/vllm/.q397; I=$Q/I2
cd $I/dopekern
export TOOLCHAIN=$Q/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=$Q/tc/rust/dist/dopamine DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
date
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=$Q/venv/bin/python > $I/dk-build.log 2>&1; echo wheel_rc=$?
grep -E "^BUILD|^BUNDLE" $I/dk-build.log
date
$Q/venv/bin/python tools/gates/run.py --no-build --gates ref,elf --family linear --out $I/dk-gates > $I/dk-gates.log 2>&1; echo gates_rc=$?
grep '^GATE' $I/dk-gates.log
date
