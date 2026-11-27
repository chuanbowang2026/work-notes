#!/bin/bash
# R 路 dopekern：干净提交上出源码包（含全量出件，两版 docc），再对 w8t 十件跑五道门禁（含变异）
source /Users/tremblewang/Code/work/vllm/.q397/tc/R/env.sh
cd $W; date > $O/wheel.out
make wheel-src TOOLCHAIN=$TOOLCHAIN PY=$PY > $O/wheel.log 2>&1; echo wheel_rc=$? >> $O/wheel.out
grep -E "^BUILD|^BUNDLE" $O/wheel.log >> $O/wheel.out
GATES=ref,elf,audit,guard,mutate OUTN=gates5 $O/gates.sh
cat $O/gates5.out >> $O/wheel.out
date >> $O/wheel.out
