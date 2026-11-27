#!/bin/bash
# 等 npu5 board-hold.log 里 [I4] 出现匹配 $1 的新行（从现有行数之后），每 90 s 看一次
N=$(/Users/tremblewang/Code/work/vllm/.q397/I4/n5.sh 'wc -l < ~/workspace/qwen397b/board-hold.log')
while true; do
  sleep 90
  OUT=$(/Users/tremblewang/Code/work/vllm/.q397/I4/n5.sh "tail -n +$((N+1)) ~/workspace/qwen397b/board-hold.log | grep '\[I4\]'" 2>/dev/null)
  if echo "$OUT" | grep -qE "$1"; then echo "$OUT" | cut -c1-400; exit 0; fi
done
