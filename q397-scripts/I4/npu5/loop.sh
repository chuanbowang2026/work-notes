#!/bin/bash
# 外层（不持锁）：主机静了（可用 ≥ 24 GB 且无 docc，持续 2 分钟）才经 board-hold.sh 排队，拿锁跑 <轮脚本>（可续跑），
# 放锁后没跑完就再等主机静、再排队；有 STOPPED（闸停）或跑完（ALLDONE）就退出。用法：RDIR=<运行目录> loop.sh <轮脚本>
. /data/ssd1t/tremble-qwen397b/perf/I4/common.sh
SCRIPT=$1; mkdir -p $RDIR
for n in $(seq ${TRIES:-8}); do
  [ -e $RDIR/ALLDONE ] && exit 0
  [ -e $D/STOPPED ] && exit 0
  quiet ${LWAIT:-21600} || { say "loop：6 小时内主机一直不静，不再排队（$(basename $RDIR)）"; exit 0; }
  say "loop：主机静了（可用 $(memav) kB），第 $n 次排队 $(basename $RDIR)"
  (cd $Q && RDIR=$RDIR TAG=I4 RUN_SCRIPT=$SCRIPT AUTORUN=1 ./board-hold.sh)
  sleep 60
done
say "loop：排了 ${TRIES:-8} 次仍没跑完 $(basename $RDIR)，停"
