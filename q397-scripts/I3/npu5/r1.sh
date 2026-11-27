#!/bin/bash
# integ3 第 1 轮（打包一次上板）：① L2 两边关 MoE W8A8：TP16 对单芯粒逐位，TP16 对 integ2（P 路 p1 的 l2-tp16-m0）逐位；
# ② L4 关 N 的预填切段（VLLM_DOPE_TP_MOE_PREFILL_CHUNKS=0）、K 的主机输入核对模式（VLLM_DOPE_HOST_INPUTS=check，多请求每步主机值对设备逐个比）对 integ2（P 路 p1 的 l4-paused-a）逐位；③ L4 缺省（第 2 轮带新层程序的参照）；
# ④ 整模型 TP16 不带层程序：导出各档（批 1/2/4/8/16 五张图）录下的各步（出层程序用）+ 4 条短提示 + 批 1/2/4/8/16 测速。
. $HOME/workspace/qwen397b/perf/I3/common.sh
TS=$(date +%m%d-%H%M); R=$I/runs/r1-$TS; mkdir -p $R
say "RUN 开始 r1-$TS（$(cat $I/vllm-dope/COMMIT | head -1)；$(head -1 $D/site/VERSIONS)；CmaFree $(cma) kB）"
gate || { say "DONE r1-$TS"; exit 0; }
MODEL=$L2 POOL=6144 BATCHES=1,2,4 oneb $R l2-tp16-m0 VLLM_DOPE_MOE_W8A8=0
MODEL=$L2 POOL=29858 BATCHES=1,2,4 CHIPS=1 oneb $R l2-single-m0 VLLM_DOPE_MOE_W8A8=0
cmpp "L2 关 MoE W8A8 单芯粒 对 TP16" $R/l2-single-m0 $R/l2-tp16-m0
cmpp "L2 关 MoE W8A8 TP16 I3 对 integ2（p1）" $P1/l2-tp16-m0 $R/l2-tp16-m0
gate || { say "DONE r1-$TS"; exit 0; }
oneb $R l4-c0 VLLM_DOPE_TP_MOE_PREFILL_CHUNKS=0 VLLM_DOPE_HOST_INPUTS=check
cmpp "L4 TP16 I3 关预填切段（K 主机输入核对模式）对 integ2（p1 l4-paused-a）" $P1/l4-paused-a $R/l4-c0
oneb $R l4-def
cmpp "L4 TP16 I3 缺省 对 关预填切段（N 改预填数值，预期可不同）" $R/l4-c0 $R/l4-def
gate || { say "DONE r1-$TS"; exit 0; }
full $R/full G_LAYER_STEPS=$D/steps-full-$TS
say "对拍 整模型 I3 不带层程序 对 integ2 r2（token）：$(python3 $I/cmpfull.py $I2FULL $R/full/run.json 2>&1 | tr "\n" " ")"
du -sh $D/steps-full-$TS 2>&1 | while read -r line; do say "  导出 $line"; done
say "DONE r1-$TS"
