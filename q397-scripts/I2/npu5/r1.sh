#!/bin/bash
# integ2 第 1 轮（L2/L4 真权重）：① L2 两边都关 MoE W8A8：TP16 对单芯粒须逐位；② 关预填 kmj 时对 E 路 L2 逐位；
# ③ L4 kmj、路由门不切：对 H 路终版（= 集成版 = G）逐位；④ L4 缺省配置（w8+预填 kmj、路由门切、MoE W8A8）导出各步出层程序、再计时一遍。
. $HOME/workspace/qwen397b/perf/I2/common.sh
TS=$(date +%m%d-%H%M); R=$I/runs/r1-$TS; mkdir -p $R
say "RUN 开始 r1-$TS（$(cat $I/vllm-dope/COMMIT)；$(head -1 $D/site/VERSIONS)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE r1-$TS"; exit 0; }
L2=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2; L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4
CHIPS=1 MODEL=$L2 POOL=29858 MAXT=8 one $R l2-single-m0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0
MODEL=$L2 POOL=6144 MAXT=8 one $R l2-tp16-m0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0
cmpr "L2 MoE W8A16 单芯粒对 TP16（缺省 w8+预填 kmj）" $R/l2-single-m0 $R/l2-tp16-m0
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE r1-$TS"; exit 0; }
MODEL=$L2 POOL=6144 MAXT=8 one $R l2-tp16-m0-p0 PROBE_DIGEST=on VLLM_DOPE_MOE_W8A8=0 VLLM_DOPE_FP8_PREFILL_KMJ=0
cmpr "L2 TP16 预填不走 kmj 对 E 路 l2-tp16-w8" $Q/perf/E/runs/l2-tp16-w8-1125-1453 $R/l2-tp16-m0-p0
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE r1-$TS"; exit 0; }
MODEL=$L4 POOL=8192 MAXT=8 one $R l4-kmj-r0 PROBE_DIGEST=on DOPE_FP8_LAYOUT=kmj VLLM_DOPE_TP_ROUTER=0
cmpr "L4 TP16 kmj 路由门不切 对 H 终版 H3-l4-Hn" $Q/perf/H/runs/H3-l4-Hn-dig-1125-1038 $R/l4-kmj-r0
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE r1-$TS"; exit 0; }
MODEL=$L4 POOL=8192 MAXT=8 one $R l4-I2-export PROBE_DIGEST=on G_LAYER_STEPS=$D/steps-$TS
cmpr "L4 TP16 缺省（只看 tokens）对 kmj" $R/l4-kmj-r0 $R/l4-I2-export
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE r1-$TS"; exit 0; }
MODEL=$L4 POOL=8192 MAXT=24 one $R l4-I2-perf PROBE_DIGEST=off
MODEL=$L4 POOL=8192 MAXT=24 one $R l4-kmj-perf PROBE_DIGEST=off DOPE_FP8_LAYOUT=kmj
say "DONE r1-$TS"
