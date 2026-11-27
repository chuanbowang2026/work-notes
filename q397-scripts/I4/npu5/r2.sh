#!/bin/bash
# integ4 第 2 轮（可续跑；loop.sh 外层排队），层程序 $LPD（本机用 lp.multigraph --max-wide 1.05 从 r1 整模型导出重出，批 1/2/4）：
# ① L4 带层程序 对 r1 l4-def（不带）逐位——不逐位就不上带层程序的整模型；
# ② 整模型 TP16 带层程序：4 条短提示 + 批 1/2/4/8/16，token 对 r1 整模型（不带）逐个比；
# ③ MTP k=3 批 1 带层程序（KV 640 MiB），对 ② 短提示、对 r1 MTP 不带层程序逐 token；
# ④ （MTP_ALL=1 时）同 ③ 加 VLLM_DOPE_MTP_DRAFT0_ROWS=all（起草第 0 步对全部行算 lm_head，看接受率）。环境：RDIR、R1DIR、LPD。
export START="$(date "+%F %T")"
. /data/ssd1t/tremble-qwen397b/perf/I4/common.sh
R=$RDIR; mkdir -p $R; R1=$R1DIR; LPD=${LPD:-$D/lp-full}
say "RUN 开始/续 $(basename $R)（$(head -1 $CODE/COMMIT | cut -c1-60)…；层程序 $LPD $(python3 -c "import json;print(len(json.load(open('$LPD/MANIFEST.json'))['programs']))") 份；已完成：$(cd $R && ls *.done 2>/dev/null | tr '\n' ' ')；CmaFree $(cma) kB、MemAvailable $(memav) kB）"
[ -e $D/STOPPED ] && { say "RUN 停：有 $D/STOPPED（闸停过），不上板"; exit 0; }
s_l4lp() { oneb $R l4-lp G_LAYER_PROGRAMS=$LPD
  python3 $T/cmpP.py $R1/l4-def $R/l4-lp > $R/l4-lp-cmp.txt 2>&1 && touch $R/l4-lp.bitwise
  say "对拍 L4 带新层程序 对 r1 不带：$(cat $R/l4-lp-cmp.txt | tr "\n" " ")；$(grep -h "换上" $R/l4-lp/lp-lines.txt | grep -o "换上 [0-9]* 处" | tr "\n" " ")"; }
s_full() { [ -e $R/l4-lp.bitwise ] || [ "${FORCE_FULL:-0}" = 1 ] || { say "L4 带层程序不逐位，整模型不带层程序"; return; }
  full $R/full-lp G_LAYER_PROGRAMS=$LPD
  say "对拍 整模型 带层程序 对 r1 不带（token）：$(python3 $T/cmpfull.py $R1/full/run.json $R/full-lp/run.json 2>&1 | tr "\n" " ")；$(grep -h "换上" $R/full-lp/lp-lines.txt | grep -o "换上 [0-9]* 处" | tr "\n" " ")"; }
s_mtp() { [ -e $R/l4-lp.bitwise ] || [ "${FORCE_FULL:-0}" = 1 ] || return
  mtp $R/mtp-k3-lp $R/full-lp/run.json G_LAYER_PROGRAMS=$LPD
  say "对拍 MTP 带层程序 对 r1 MTP 不带：$(python3 $T/cmp_M.py $R1/mtp-k3-nolp/run.json $R/mtp-k3-lp/run.json 2>&1 | tail -n +2 | tr "\n" " " | cut -c1-600)"; }
s_mtpall() { [ -e $R/l4-lp.bitwise ] || return
  mtp $R/mtp-k3-lp-all $R/full-lp/run.json G_LAYER_PROGRAMS=$LPD VLLM_DOPE_MTP_DRAFT0_ROWS=all; }
step l4-lp s_l4lp
step full-lp s_full
step mtp-k3-lp s_mtp
[ "${MTP_ALL:-0}" = 1 ] && step mtp-k3-lp-all s_mtpall
touch $R/ALLDONE; say "DONE $(basename $R)"
