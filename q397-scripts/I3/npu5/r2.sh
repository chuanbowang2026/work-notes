#!/bin/bash
# integ3 第 2 轮：新层程序（本机用 J 版生成器从 r1 整模型导出重出，只出批 1、2 两张图，$LPD）——① L4 带 对 r1 不带（l4-def）逐位；② L4 各批计时（带/不带）；
# ③ 整模型 TP16 带新层程序：4 条短提示 + 批 1/2/4/8/16（paused、固定 64 token、只数解码步去首步），token 对 r1 整模型（不带）逐个比；
# ④ MTP k=3 批 1（KV 640 MiB、max-num-seqs 2）不带与带新层程序各一遍：token/s、接受率、对 ③ 的短提示逐 token 比。环境：R1=第 1 轮运行目录、LPD、NO_MTP=1。
. $HOME/workspace/qwen397b/perf/I3/common.sh
TS=$(date +%m%d-%H%M); R=$I/runs/r2-$TS; mkdir -p $R
R1=${R1:-$(ls -d $I/runs/r1-* | tail -1)}
LPD=${LPD:-$D/lp-full}
export CMA_MIN=${CMA_MIN:-30000}
say "RUN 开始 r2-$TS（$(cat $I/vllm-dope/COMMIT | head -1)；层程序 $LPD $(python3 -c "import json;print(len(json.load(open('$LPD/MANIFEST.json'))['programs']))") 份；CmaFree $(cma) kB）"
gate || { say "DONE r2-$TS"; exit 0; }
oneb $R l4-lp G_LAYER_PROGRAMS=$LPD
python3 -c "import json,sys;sys.exit(0 if json.load(open('$R/l4-lp/run.json')).get('ok') else 1)" 2>/dev/null || { say "RUN 停：L4 带层程序那遍没跑起来（$(grep -ohE "device_not_ready|Failed to allocate DMA[^；]{0,60}|DeviceUnavailable" $R/l4-lp/run.log | head -1)），不往下跑"; say "DONE r2-$TS"; exit 0; }
OKLP=0; python3 $I/cmpP.py $R1/l4-def $R/l4-lp > $R/lp-cmp.txt 2>&1 && OKLP=1
say "对拍 L4 带新层程序 对 r1 不带：$(cat $R/lp-cmp.txt | tr "\n" " ")"
gate || { say "DONE r2-$TS"; exit 0; }
DTOK=32 oneb $R l4-nolp-perf PROBE_DIGEST=off
DTOK=32 oneb $R l4-lp-perf PROBE_DIGEST=off G_LAYER_PROGRAMS=$LPD
[ "$OKLP" = 1 ] || [ "${FORCE_FULL:-0}" = 1 ] || { say "L4 不逐位，不上整模型"; say "DONE r2-$TS"; exit 0; }
gate || { say "DONE r2-$TS"; exit 0; }
full $R/full G_LAYER_PROGRAMS=$LPD
say "对拍 整模型 带新层程序 对 r1 不带（token）：$(python3 $I/cmpfull.py $R1/full/run.json $R/full/run.json 2>&1 | tr "\n" " ")"
say "对拍 整模型 带新层程序 对 integ2 r2（token）：$(python3 $I/cmpfull.py $I2FULL $R/full/run.json 2>&1 | tr "\n" " ")"
[ "${NO_MTP:-0}" = 1 ] && { say "DONE r2-$TS"; exit 0; }
gate || { say "DONE r2-$TS"; exit 0; }
mtp() { NAME=$1; LPX=$2; OUT=$R/$NAME; mkdir -p $OUT
  NEED=24000000 memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB，不跑 $NAME"; return 1; }
  say "RUN $NAME 开始（KV 640 MiB、层程序 ${LPX:-无}；CmaFree $(cma) kB）"
  ( env_common; export PROBE_JOURNAL=$OUT/journal PROBE_DIGEST=off MTP_K=3
    [ -n "$LPX" ] && export G_LAYER_PROGRAMS=$LPX
    cd $I/vllm-dope
    { echo "MODEL=$FULL K=3"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|MTP_|PYTHONPATH|TRITON)" | sort; cat $I/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
    DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-7200} python $I/drive_M.py --model $FULL --out $OUT/run.json --mode strict \
      --pool-mib 29858 --kv-mib 640 --max-model-len 4096 --max-num-seqs 2 --prompts 4 --tokens 64 > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt )
  journalctl -k --since "-3h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  grep -E "换上|层程序" $OUT/run.log | cut -c1-400 | tail -40 > $OUT/lp-lines.txt
  python3 $I/cmp_M.py $R/full/run.json $OUT/run.json > $OUT/summary.txt 2>&1
  say "RUN $NAME 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行（对照：本轮整模型不开 MTP 的短提示）"
  while read -r line; do say "  $line"; done < $OUT/summary.txt; }
mtp mtp-k3-nolp "" || { say "DONE r2-$TS"; exit 0; }
gate || { say "DONE r2-$TS"; exit 0; }
mtp mtp-k3-lp $LPD
say "DONE r2-$TS"
