#!/bin/bash
# B 路：出件 + 源码包 + W8A8 的四道门禁（不跑变异）
cd /tmp/q397/tc/dopekern-B
export TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine DOPEKERN_DOCC=/tmp/q397/tc/docc-as-locked DOPEKERN_DOCC_CHECK=/tmp/q397/tc/docc-check-as-locked DOPEKERN_CVX=/tmp/q397/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=/tmp/q397/corevenv/bin/python
date
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=/tmp/q397/venv/bin/python > /tmp/q397/B/wheel-src.log 2>&1; echo wheel_rc=$?
grep -E "BUILD|BUNDLE|fail|FAIL" /tmp/q397/B/wheel-src.log | tail -5
date
/tmp/q397/venv/bin/python tools/gates/run.py --no-build --gates ref,elf,audit,guard --kernels "$@" --out /tmp/q397/B/gates3 > /tmp/q397/B/gates3.log 2>&1; echo gates_rc=$?
date
grep '^GATE' /tmp/q397/B/gates3.log
