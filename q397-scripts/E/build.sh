#!/bin/bash
# E 路 dopekern：全量出件（两版 docc）+ 源码包（make wheel-src）
Q=/Users/tremblewang/Code/work/vllm/.q397; E=$Q/E
cd $Q/tc/dopekern-E
export TOOLCHAIN=$Q/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=$Q/tc/rust/dist/dopamine DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
date
make ${TARGET:-artifacts} TOOLCHAIN=$TOOLCHAIN PY=$Q/venv/bin/python > $E/build.log 2>&1; echo build_rc=$?
grep -E "^BUILD|^BUNDLE|linear_w8" $E/build.log
date
