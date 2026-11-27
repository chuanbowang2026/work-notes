#!/bin/bash
# R 路：对给定件跑门禁（缺省 ref,elf,audit,guard，两版 docc）；GATES、OUTN 可改
source /Users/tremblewang/Code/work/vllm/.q397/tc/R/env.sh
cd $W; N=${OUTN:-gates}; date > $O/$N.out
K="${KERNELS:-$(for m in 1 2 4 8 16; do echo -n "moe_gu_w8t_r${m}_t10_k4096_i64 moe_dn_w8t_r${m}_t10_k1024_n256 "; done)}"
$PY tools/gates/run.py --no-build ${EXTRA:-} --gates ${GATES:-ref,elf,audit,guard} --kernels $K --out $O/$N > $O/$N.log 2>&1; echo rc=$? >> $O/$N.out
grep '^GATE' $O/$N.log >> $O/$N.out; date >> $O/$N.out
