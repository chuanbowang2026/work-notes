#!/bin/bash
# Q 路 dopekern：干净提交上出源码包（含全量出件），再对 8 个分组件跑五道门禁（含变异）
source /Users/tremblewang/Code/work/vllm/.q397/tc/Q/env.sh
cd $W; date > $O/wheel.out
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=$PY > $O/wheel.log 2>&1; echo wheel_rc=$? >> $O/wheel.out
grep -E "^BUILD|^BUNDLE" $O/wheel.log >> $O/wheel.out
K="moe_gu_w8g_r2_t10_k4096_i64 moe_gu_w8g_r4_t10_k4096_i64 moe_gu_w8g_r8_t10_k4096_i64 moe_gu_w8g_r16_t10_k4096_i64 moe_dn_w8g_r2_t10_k1024_n256 moe_dn_w8g_r4_t10_k1024_n256 moe_dn_w8g_r8_t10_k1024_n256 moe_dn_w8g_r16_t10_k1024_n256"
$PY tools/gates/run.py --no-build --gates ref,elf,audit,guard,mutate --kernels $K --out $O/gates5 > $O/gates5.log 2>&1; echo gates5_rc=$? >> $O/wheel.out
grep '^GATE' $O/gates5.log >> $O/wheel.out
date >> $O/wheel.out
