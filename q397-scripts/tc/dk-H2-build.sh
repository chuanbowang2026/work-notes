#!/bin/bash
# H 路 dopekern：全量出件（两版 docc）+ 源码包，再对新两件与同 K 的 linear_f8k_r1 跑门禁
Q=/Users/tremblewang/Code/work/vllm/.q397; W=$Q/tc/dopekern-H2; O=$Q/tc/dk-H2
mkdir -p $O; cd $W
export TOOLCHAIN=$Q/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=$Q/tc/rust/dist/dopamine DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
date > $O/out
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=$Q/venv/bin/python > $O/build.log 2>&1; echo wheel_rc=$? >> $O/out
grep -E "^BUILD|^BUNDLE" $O/build.log >> $O/out
$Q/venv/bin/python tools/gates/run.py --no-build --gates ref,elf,audit,guard --kernels linear_w8c64_r1_k4096 linear_w8c64_r2_k4096 linear_w8c64_r4_k4096 linear_w8c64_r8_k4096 linear_w8c64p_k4096 linear_w8c128_r1_k1024 linear_w8c128_r2_k1024 linear_w8c128_r4_k1024 linear_w8c128_r8_k1024 linear_w8c128p_k1024 --out $O/gates > $O/gates.log 2>&1; echo gates_rc=$? >> $O/out
grep '^GATE' $O/gates.log >> $O/out
date >> $O/out
