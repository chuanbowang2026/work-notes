#!/bin/bash
# K 路第 1 轮（只 L2/L4，约 10 分钟）：① L2 两边都关 MoE W8A8、主机输入核对模式：单芯粒对 TP16 逐位，各自对 I2 r1 基线逐位；
# ② L4 缺省配置带层程序：摘要对 I2 r2 l4-lp-dig 逐位；③ L4 计时（24 token）：新缺省、关图里 argmax、全关（VLLM_DOPE_HOST_INPUTS=0 VLLM_DOPE_GRAPH_ARGMAX=0）三遍。
. $HOME/workspace/qwen397b/perf/K/common.sh
TS=$(date +%m%d-%H%M); R=$I/runs/k1-$TS; mkdir -p $R
B1=$Q/perf/I2/runs/r1-1125-1710; B2=$Q/perf/I2/runs/r2-1125-1736
say "RUN 开始 k1-$TS（$(cat $I/vllm-dope/COMMIT)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE k1-$TS"; exit 0; }
L2=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2; L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4
CHIPS=1 MODEL=$L2 POOL=29858 MAXT=8 one $R l2-single-m0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0 VLLM_DOPE_HOST_INPUTS=check
MODEL=$L2 POOL=6144 MAXT=8 one $R l2-tp16-m0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0 VLLM_DOPE_HOST_INPUTS=check
cmpr "L2 W8A16 单芯粒对 TP16（K）" $R/l2-single-m0 $R/l2-tp16-m0
cmpr "L2 单芯粒 K 对 I2 基线" $B1/l2-single-m0 $R/l2-single-m0
cmpr "L2 TP16 K 对 I2 基线" $B1/l2-tp16-m0 $R/l2-tp16-m0
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE k1-$TS"; exit 0; }
MODEL=$L4 POOL=8192 MAXT=8 one $R l4-lp-dig PROBE_DIGEST=on G_LAYER_PROGRAMS=$LP
cmpr "L4 带层程序 K 对 I2 r2 l4-lp-dig" $B2/l4-lp-dig $R/l4-lp-dig
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE k1-$TS"; exit 0; }
MODEL=$L4 POOL=8192 MAXT=24 one $R l4-perf PROBE_DIGEST=off G_LAYER_PROGRAMS=$LP
steps $R/l4-perf
MODEL=$L4 POOL=8192 MAXT=24 one $R l4-perf-noarg PROBE_DIGEST=off G_LAYER_PROGRAMS=$LP VLLM_DOPE_GRAPH_ARGMAX=0
steps $R/l4-perf-noarg
MODEL=$L4 POOL=8192 MAXT=24 one $R l4-perf-off PROBE_DIGEST=off G_LAYER_PROGRAMS=$LP VLLM_DOPE_GRAPH_ARGMAX=0 VLLM_DOPE_HOST_INPUTS=0
steps $R/l4-perf-off
say "DONE k1-$TS"
