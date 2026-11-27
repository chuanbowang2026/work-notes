#!/bin/bash
cd /tmp/q397/tc/dopekern-B
export TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine DOPEKERN_DOCC=/tmp/q397/tc/docc-as-locked DOPEKERN_DOCC_CHECK=/tmp/q397/tc/docc-check-as-locked DOPEKERN_CVX=/tmp/q397/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=/tmp/q397/corevenv/bin/python
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=/tmp/q397/venv/bin/python > /tmp/q397/B/final-build.log 2>&1; echo wheel_rc=$?
grep -E "^BUILD|^BUNDLE" /tmp/q397/B/final-build.log
K=$(for k in 1024 4096 8192; do for m in 1 2 4 8; do echo -n "linear_w8_r${m}_k$k linear_f8k_r${m}_k$k "; done; echo -n "linear_w8p_k$k linear_f8kp_k$k "; done)
/tmp/q397/venv/bin/python tools/gates/run.py --no-build --gates ref,elf,audit,guard --kernels $K --out /tmp/q397/B/gates-final > /tmp/q397/B/gates-final.log 2>&1; echo gates_rc=$?
grep '^GATE' /tmp/q397/B/gates-final.log
rm -rf /tmp/q397/B/mut-final; /tmp/q397/venv/bin/python /tmp/q397/B/mut_only.py f8-,w8- /tmp/q397/B/mut-final > /tmp/q397/B/mut-final.log 2>&1; echo mut_rc=$?
tail -10 /tmp/q397/B/mut-final.log
