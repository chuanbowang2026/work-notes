#!/bin/bash
cd /tmp/q397/tc/dopekern
export TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine DOPEKERN_DOCC=/tmp/q397/tc/docc-as-locked DOPEKERN_DOCC_CHECK=/tmp/q397/tc/docc-check-as-locked DOPEKERN_CVX=/tmp/q397/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=/tmp/q397/corevenv/bin/python
date
make artifacts TOOLCHAIN=$TOOLCHAIN PY=/tmp/q397/venv/bin/python > /tmp/q397/moe-build.log 2>&1; echo build_rc=$?
date
grep -E '^(BUILD|fail|FAIL)' /tmp/q397/moe-build.log; grep -v '^ok ' /tmp/q397/moe-build.log | head -40
/tmp/q397/venv/bin/python tools/gates/run.py --no-build --allow-other-source --family moe --out /tmp/q397/moe-gates > /tmp/q397/moe-gates.log 2>&1; echo gates_rc=$?
date
grep '^GATE' /tmp/q397/moe-gates.log
