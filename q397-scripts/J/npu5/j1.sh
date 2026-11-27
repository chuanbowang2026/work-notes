#!/bin/bash
# J 路第 1 轮（L4 真权重 TP16，integ2 缺省配置，max-num-seqs 16 ⇒ 解码图档 1/2/4/8/16）：
# ① 导出 5 个档位的各步（出层程序用）+ 各批摘要（参照）；② 带 integ2 的批 1 层程序再跑一遍摘要（验可复现、批 1 换上）；③ 两样各测一遍各批速度。
. $HOME/workspace/qwen397b/perf/J/common.sh
TS=$(date +%m%d-%H%M); R=$J/runs/j1-$TS; mkdir -p $R
say "RUN 开始 j1-$TS（$(cat $I/vllm-dope/COMMIT | cut -c1-60)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE j1-$TS"; exit 0; }
oneb $R l4-exp PROBE_DIGEST=on G_LAYER_STEPS=$DJ/steps-$TS
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE j1-$TS"; exit 0; }
oneb $R l4-lpI2-dig PROBE_DIGEST=on G_LAYER_PROGRAMS=$D/lp-l4
cmpb "L4 带 I2 批 1 层程序 对 导出那遍" $R/l4-exp $R/l4-lpI2-dig
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE j1-$TS"; exit 0; }
DTOK=32 oneb $R l4-nolp-perf
DTOK=32 oneb $R l4-lpI2-perf G_LAYER_PROGRAMS=$D/lp-l4
say "DONE j1-$TS"
