#!/bin/bash
# A 路第二轮（占着锁时调）：① 按槽排 vs 按路由排的 W8A8 解码件板上 A/B（几十秒）；② 整模型 W8A8 录图（约 25 分钟）。
Q=$HOME/workspace/qwen397b; A=$Q/perf/A; LOG=$Q/board-hold.log; TS=$(date +%m%d-%H%M)
cma() { grep CmaFree /proc/meminfo | awk "{print \$2}"; }
dma_bad() { journalctl -k --since "-2h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
echo "$(date "+%F %T") [A] RUN 开始 r2-$TS（W8A8 按路由排的件 A/B + 整模型；CmaFree $(cma) kB）" >> $LOG
dma_bad && { echo "$(date "+%F %T") [A] RUN 停：内核 DMA 报错" >> $LOG; exit 0; }
OUT=/data/ssd1t/tremble-qwen397b/perf/A/ab2
( . $Q/.venv/bin/activate; export PYTHONPATH=/data/ssd1t/tremble-qwen397b/perf/A/site; cd $A
  DOPEADAPTER_BOARD_WINDOW=yes timeout 1800 python board_ab_a.py run --out $OUT --board 0 --board-lock external --repeat 5 > $OUT/run.log 2>&1; echo "exit $?" >> $OUT/run.log )
echo "$(date "+%F %T") [A] RUN ab2 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB" >> $LOG
dma_bad && { echo "$(date "+%F %T") [A] RUN 停：内核 DMA 报错" >> $LOG; exit 0; }
bash $A/run-full.sh
