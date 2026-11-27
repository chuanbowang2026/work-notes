#!/bin/bash
# J 路第 3 轮（L4 TP16，paused 提交）：查批 8/16 带层程序反而变慢——按段类型消融（每份只带批 4/8/16 图里一类段的层程序），
# 各跑批 4、8、16 计时；再测「只带批 1/2 图的层程序」各批。设备时间按日志重放拆批（jobsb.py）。
. $HOME/workspace/qwen397b/perf/J/common.sh
TS=$(date +%m%d-%H%M); R=$J/runs/j3-$TS; mkdir -p $R
S=$DJ/sub
say "RUN 开始 j3-$TS（CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE j3-$TS"; exit 0; }
[ "$(cma)" -lt 30000 ] && { say "RUN 停：CmaFree $(cma) kB 偏低，不上板"; say "DONE j3-$TS"; exit 0; }
dev() { say "  设备 $1：$(python3 $J/jobsb.py $R/$1/journal/mm $2 2>&1 | tail -1)"; }
BATCHES=4,8,16 DTOK=16 oneb $R nolp-4816; dev nolp-4816 4,8,16
for c in gdn route lin normlin rmsmm add; do
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE j3-$TS"; exit 0; }
  BATCHES=4,8,16 DTOK=16 oneb $R $c-4816 G_LAYER_PROGRAMS=$S/b4816-$c; dev $c-4816 4,8,16
done
DTOK=32 oneb $R b12-all G_LAYER_PROGRAMS=$S/b12; dev b12-all
say "DONE j3-$TS"
