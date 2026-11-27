#!/bin/bash
# Q 路 dopekern：全量出件（两版 docc），再对 8 个分组件与对照的按路由件跑门禁 ref,elf,audit,guard（mutate 另跑）
source /Users/tremblewang/Code/work/vllm/.q397/tc/Q/env.sh
cd $W; date > $O/build.out
[ "${NOBUILD:-0}" = 1 ] || $PY tools/build/build.py > $O/build.log 2>&1; echo build_rc=$? >> $O/build.out
grep -E "^BUILD" $O/build.log >> $O/build.out
K="moe_gu_w8g_r2_t10_k4096_i64 moe_gu_w8g_r4_t10_k4096_i64 moe_gu_w8g_r8_t10_k4096_i64 moe_gu_w8g_r16_t10_k4096_i64 moe_dn_w8g_r2_t10_k1024_n256 moe_dn_w8g_r4_t10_k1024_n256 moe_dn_w8g_r8_t10_k1024_n256 moe_dn_w8g_r16_t10_k1024_n256"
$PY tools/gates/run.py --no-build --allow-other-source --gates ${GATES:-ref,elf,audit,guard} --kernels $K --out $O/gates > $O/gates.log 2>&1; echo gates_rc=$? >> $O/build.out
grep '^GATE' $O/gates.log >> $O/build.out
date >> $O/build.out
