#!/bin/bash
# 等 npu5 上别人的上板进程都退了、CmaFree 回到正常（≥ 36000 kB）再排 TAG=I3 的队（轮询 120 s 一次，复用一条 ssh）。用法：requeue.sh <脚本名>
S=$1
cd /Users/tremblewang/Code/work/vllm/.q397/I3
while true; do
  st=$(./n5.sh "c=\$(grep CmaFree /proc/meminfo | awk '{print \$2}'); n=\$(pgrep -fc '[h]3_serve|[i]mg_edit|[d]rive_|[b]oard-hold.sh' || true); echo \$c \$n" 2>/dev/null)
  c=${st% *}; n=${st#* }
  if [ -n "$c" ] && [ "$c" -ge ${CMA_Q:-36000} ] && [ "$n" = 0 ]; then
    ./n5.sh "cd ~/workspace/qwen397b && (TAG=I3 RUN_SCRIPT=\$HOME/workspace/qwen397b/perf/I3/$S AUTORUN=1 setsid nohup ./board-hold.sh >/dev/null 2>&1 </dev/null &); sleep 3; tail -2 board-hold.log"
    echo "queued $S at CmaFree $c $(date)"; exit 0
  fi
  sleep 120
done
