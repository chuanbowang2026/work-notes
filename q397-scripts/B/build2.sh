#!/bin/bash
# B 路：全量出件 + 线性族门禁。用法：build.sh [门禁的额外参数]
cd /tmp/q397/tc/dopekern-B
export TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine DOPEKERN_DOCC=/tmp/q397/tc/docc-as-locked DOPEKERN_DOCC_CHECK=/tmp/q397/tc/docc-check-as-locked DOPEKERN_CVX=/tmp/q397/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=/tmp/q397/corevenv/bin/python
date
make artifacts TOOLCHAIN=$TOOLCHAIN PY=/tmp/q397/venv/bin/python > /tmp/q397/B/build2.log 2>&1; echo build_rc=$?
date
grep -v '^ok ' /tmp/q397/B/build2.log | tail -20
/tmp/q397/venv/bin/python tools/gates/run.py --no-build --allow-other-source "$@" --out /tmp/q397/B/gates2 > /tmp/q397/B/gates2.log 2>&1; echo gates_rc=$?
date
grep '^GATE' /tmp/q397/B/gates2.log
