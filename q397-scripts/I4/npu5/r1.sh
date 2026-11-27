#!/bin/bash
# integ4 第 1 轮（可续跑；loop.sh 外层排队）：
# ① L2 两边关 MoE W8A8：单芯粒 对 TP16 逐位（批 1/2/4）；
# ② L4 缺省（paused、摘要开，批 1–16）对 integ3+R（J j4 l4-nolp-dig）逐位；
# ③ 整模型 TP16 不带层程序：导出各档录下的各步（出层程序用，$R/full/steps）+ 4 条短提示 + 批 1/2/4/8/16，token 对 integ3+R（R r3）比；
# ④ MTP k=3 批 1 不带层程序（KV 640 MiB），对 ③ 短提示逐 token。运行目录 $R 由 loop.sh 给（RDIR）。
export START="$(date "+%F %T")"
. /data/ssd1t/tremble-qwen397b/perf/I4/common.sh
R=$RDIR; mkdir -p $R
say "RUN 开始/续 $(basename $R)（$(head -1 $CODE/COMMIT | cut -c1-60)…；已完成：$(cd $R && ls *.done 2>/dev/null | tr '\n' ' ')；CmaFree $(cma) kB、MemAvailable $(memav) kB）"
[ -e $D/STOPPED ] && { say "RUN 停：有 $D/STOPPED（闸停过），不上板"; exit 0; }
s_l2tp() { MODEL=$L2 POOL=6144 BATCHES=1,2,4 oneb $R l2-tp16-m0 VLLM_DOPE_MOE_W8A8=0; }
s_l2one() { MODEL=$L2 POOL=29858 BATCHES=1,2,4 CHIPS=1 oneb $R l2-single-m0 VLLM_DOPE_MOE_W8A8=0
  cmpp "L2 关 MoE W8A8 单芯粒 对 TP16（integ4）" $R/l2-single-m0 $R/l2-tp16-m0; }
s_l4() { oneb $R l4-def; cmpp "L4 TP16 integ4 对 integ3+R（J j4 l4-nolp-dig，paused）" $JL4 $R/l4-def; }
s_full() { full $R/full G_LAYER_STEPS=$R/full/steps
  say "对拍 整模型 integ4 不带层程序 对 integ3+R（R r3，token）：$(python3 $T/cmpfull.py $RFULL $R/full/run.json 2>&1 | tr "\n" " ")"
  du -sh $R/full/steps 2>&1 | while read -r line; do say "  导出 $line"; done; }
s_mtp() { mtp $R/mtp-k3-nolp $R/full/run.json; }
step l2-tp16-m0 s_l2tp
step l2-single-m0 s_l2one
step l4-def s_l4
step full s_full
step mtp-k3-nolp s_mtp
touch $R/ALLDONE; say "DONE $(basename $R)"
