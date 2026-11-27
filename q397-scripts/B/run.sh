#!/bin/bash
# B 路上板第 3 轮（查 W8A8 单芯粒与 TP16 不逐位）：① 单芯粒真宽与切开逐位、对 CPU 参照逐位 ② L2 单芯粒 W8A16（对改前单芯粒）③ L2 单芯粒 W8A8 重跑。跑完放锁。
Q=$HOME/workspace/qwen397b; B=$Q/perf/B; LOG=$Q/board-hold.log; TS=$(date +%m%d-%H%M); R=$Q/runs/full397b
PRIV=/data/ssd1t/tremble-qwen397b/perf/B/site
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-6h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
echo "$(date "+%F %T") [B] RUN 开始 $TS（第 3 轮：W8A8 单芯粒对 TP16；CmaFree $(cma) kB）" >> $LOG
dma_bad && { echo "$(date "+%F %T") [B] RUN 停：内核 DMA 报错，不上板" >> $LOG; exit 0; }
OUT=$B/runs/split-$TS; mkdir -p $OUT
( . $Q/activate.sh; export PYTHONPATH=$PRIV; DOPEADAPTER_BOARD_WINDOW=yes timeout 1200 python $B/split_f8.py $OUT > $OUT/split.log 2>&1; echo "exit $?" >> $OUT/split.log )
echo "$(date "+%F %T") [B] split 结束：$(tail -1 $OUT/split.log)；$(grep -c "False" $OUT/split.log) 处 False" >> $LOG
dma_bad && { echo "$(date "+%F %T") [B] RUN 停：内核 DMA 报错" >> $LOG; exit 0; }
P1="中国的首都是哪里？"; P2="1+1=?"
run() { N=$1; shift; echo "$(date "+%F %T") [B] RUN $N 开始（CmaFree $(cma) kB）" >> $LOG
  bash $B/probe_B.sh $N "$@"; echo "$(date "+%F %T") [B] RUN $N 结束：$(tail -1 $B/runs/$N/run.log)；CmaFree $(cma) kB" >> $LOG; }
export PROBE_MOE=route_b PROBE_GRAPH=decode MAX_TOKENS=8 TIMEOUT=1800 KV_MIB=64 MML=512 POOL_MIB=29858 MODEL=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2
( export DOPE_FP8_LAYOUT=kmj; run l2-single-kmj-$TS --prompt "$P1" --prompt "$P2" )
echo "$(date "+%F %T") [B] 对拍 kmj 单芯粒对改前单芯粒：$(python3 $B/cmp.py $R/l2-single-graph-1124-1943 $B/runs/l2-single-kmj-$TS 2>&1)" >> $LOG
dma_bad && { echo "$(date "+%F %T") [B] RUN 停：内核 DMA 报错" >> $LOG; exit 0; }
( export DOPE_FP8_LAYOUT=w8; run l2-single-w8-$TS --prompt "$P1" --prompt "$P2" )
echo "$(date "+%F %T") [B] 对拍 w8 单芯粒重跑对第 1 轮：$(python3 $B/cmp.py $B/runs/l2-single-w8-1124-2324 $B/runs/l2-single-w8-$TS 2>&1)" >> $LOG
echo "$(date "+%F %T") [B] 对拍 w8 单芯粒对 TP16：$(python3 $B/cmp.py $B/runs/l2-tp16-w8-1125-0003 $B/runs/l2-single-w8-$TS 2>&1)" >> $LOG
echo "$(date "+%F %T") [B] DONE $TS" >> $LOG
