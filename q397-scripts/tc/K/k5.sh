#!/bin/bash
# K2 上板（明天，npu5 修好之后；先核路径再排）：核心重放主机开销的 A/B。vllm-dope = perf/K/vllm-dope-K2（tremble_perfK2 = integ4 + K 修复），
# 轮子 = integ4 那一套（$SITE_I4），核心两份：原来的（venv 里的）与新的（$D/site-core-board，dopeadapter tremble_perfK2 d41d5ca）。
# ① L4 摘要：新核心对原核心逐位 ② L4 计时：原核心、新核心各一遍，都开 K_PHASES（每次重放的 Python 墙钟），新核心另开 DOPE_REPLAY_PHASES=1
# ③ 整模型批 1（与 integ4 同配置，MTP 照 integ4 缺省）新核心开分段计时。
. $HOME/workspace/qwen397b/perf/K/common.sh
SITE=${SITE_I4:?要先定 integ4 的轮子目录}; I=$Q/perf/K; CODE=$I/vllm-dope-K2; NEWCORE=$D/site-core-board
TS=$(date +%m%d-%H%M); R=$I/runs/k5-$TS; mkdir -p $R
say "RUN 开始 k5-$TS（$(cat $CODE/COMMIT)；新核心 $(cat $NEWCORE/COMMIT 2>/dev/null)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE k5-$TS"; exit 0; }
L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4
# one() 用 $I/vllm-dope；这一轮指到 K2 的代码
ln -sfn $CODE $I/vllm-dope-cur
MODEL=$L4 POOL=8192 MAXT=8 one $R l4-dig-old PROBE_DIGEST=on G_LAYER_PROGRAMS=$LP K_PHASES=$R/l4-dig-old/phases
MODEL=$L4 POOL=8192 MAXT=8 one $R l4-dig-new PROBE_DIGEST=on G_LAYER_PROGRAMS=$LP K_PHASES=$R/l4-dig-new/phases PYTHONPATH_PRE=$NEWCORE DOPE_REPLAY_PHASES=1
cmpr "L4 新核心对原核心" $R/l4-dig-old $R/l4-dig-new
MODEL=$L4 POOL=8192 MAXT=24 one $R l4-perf-old PROBE_DIGEST=off G_LAYER_PROGRAMS=$LP K_PHASES=$R/l4-perf-old/phases
MODEL=$L4 POOL=8192 MAXT=24 one $R l4-perf-new PROBE_DIGEST=off G_LAYER_PROGRAMS=$LP K_PHASES=$R/l4-perf-new/phases PYTHONPATH_PRE=$NEWCORE DOPE_REPLAY_PHASES=1
steps $R/l4-perf-old; steps $R/l4-perf-new
say "DONE k5-$TS"
