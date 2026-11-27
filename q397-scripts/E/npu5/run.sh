#!/bin/bash
# E 路上板（npu5，占着板锁时由 board-hold.sh 调）。ROUND=1：① diag_e.py（W8A8 线性件单芯粒宽 N 对 CPU 参照、整宽对切片、单件 w8/kmj 时间、路由门 N=512 对 N=64）
# ② L2 真权重 单芯粒 w8 对 TP16 w8（路由门切开）③ L2 TP16 kmj 路由门切开对不切（逐位）。ROUND=2：整模型（w8 缺省 + 路由门切开）。跑完放锁。
Q=$HOME/workspace/qwen397b; E=$Q/perf/E; D=/data/ssd1t/tremble-qwen397b/perf/E; LOG=$Q/board-hold.log; TS=$(date +%m%d-%H%M)
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
say() { echo "$(date "+%F %T") [E] $*" >> $LOG; }
ROUND=$(cat $E/ROUND 2>/dev/null || echo 1)
say "RUN 开始 E$ROUND-$TS（$(cat $E/vllm-dope/COMMIT 2>/dev/null)；$(head -1 $D/site/VERSIONS 2>/dev/null)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE E$ROUND-$TS"; exit 0; }
if [ "$ROUND" = 1 ]; then
  OUT=$E/runs/diag-$TS; mkdir -p $OUT
  ( . $Q/activate.sh; export PYTHONPATH=$D/site; cd $OUT
    DOPEADAPTER_BOARD_WINDOW=yes timeout 2400 python $E/diag_e.py $OUT --perf $Q/vllm-dope-full > $OUT/diag.log 2>&1; echo "exit $?" >> $OUT/diag.log )
  say "diag 结束：$(tail -1 $OUT/diag.log)；对参照不逐位 $(grep -c "'ref_same': False" $OUT/diag.log) 处、切片不逐位 $(grep -c "'slice_same': False" $OUT/diag.log) 处、重跑不同 $(grep -c "'repeat_same': False" $OUT/diag.log) 处；CmaFree $(cma) kB"
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE E$ROUND-$TS"; exit 0; }
  P1="中国的首都是哪里？"; P2="1+1=?"
  run() { N=$1; shift; say "RUN $N 开始（CmaFree $(cma) kB）"
    bash $E/probe_E.sh $N "$@"; say "RUN $N 结束：$(tail -1 $E/runs/$N/run.log)；CmaFree $(cma) kB"; }
  export PROBE_MOE=route_b PROBE_GRAPH=decode MAX_TOKENS=8 TIMEOUT=1800 KV_MIB=64 MML=512 MODEL=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2
  ( unset DOPE_FP8_LAYOUT; export POOL_MIB=29858; run l2-single-w8-$TS --prompt "$P1" --prompt "$P2" )
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE E$ROUND-$TS"; exit 0; }
  ( unset DOPE_FP8_LAYOUT; export POOL_MIB=6144 PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; run l2-tp16-w8-$TS --prompt "$P1" --prompt "$P2" )
  say "对拍 w8 单芯粒对 TP16（路由门切开）：$(python3 $E/cmp.py $E/runs/l2-single-w8-$TS $E/runs/l2-tp16-w8-$TS 2>&1)"
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE E$ROUND-$TS"; exit 0; }
  ( export DOPE_FP8_LAYOUT=kmj POOL_MIB=6144 PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe VLLM_DOPE_TP_ROUTER=0; run l2-tp16-kmj-r0-$TS --prompt "$P1" --prompt "$P2" )
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE E$ROUND-$TS"; exit 0; }
  ( export DOPE_FP8_LAYOUT=kmj POOL_MIB=6144 PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; run l2-tp16-kmj-r1-$TS --prompt "$P1" --prompt "$P2" )
  say "对拍 kmj TP16 路由门不切对切开：$(python3 $E/cmp.py $E/runs/l2-tp16-kmj-r0-$TS $E/runs/l2-tp16-kmj-r1-$TS 2>&1)"
  say "对拍 w8 TP16 对 kmj TP16（只看是否不同）：$(python3 $E/cmp.py $E/runs/l2-tp16-kmj-r1-$TS $E/runs/l2-tp16-w8-$TS 2>&1)"
  grep -h "路由门\|router\|XR\|rows_from_blocks_xr" $E/runs/l2-tp16-w8-$TS/run.log | head -5 > $E/runs/l2-tp16-w8-$TS/router.txt
fi
if [ "$ROUND" = 2 ]; then
  # 先 L2：单芯粒 w8 对 TP16 w8（路由门 8 层共用一块缓冲那一版），逐位才上整模型
  P1="中国的首都是哪里？"; P2="1+1=?"
  run() { N=$1; shift; say "RUN $N 开始（CmaFree $(cma) kB）"
    bash $E/probe_E.sh $N "$@"; say "RUN $N 结束：$(tail -1 $E/runs/$N/run.log)；CmaFree $(cma) kB"; }
  export PROBE_MOE=route_b PROBE_GRAPH=decode MAX_TOKENS=8 TIMEOUT=1800 KV_MIB=64 MML=512 MODEL=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2
  ( unset DOPE_FP8_LAYOUT; export POOL_MIB=6144 PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; run l2-tp16-w8s-$TS --prompt "$P1" --prompt "$P2" )
  REF=$(ls -d $E/runs/l2-single-w8-* 2>/dev/null | tail -1)
  CMP=$(python3 $E/cmp.py $REF $E/runs/l2-tp16-w8s-$TS 2>&1); RC=$?
  say "对拍 w8 单芯粒（$(basename $REF)）对 TP16（路由门共用缓冲）：$CMP"
  unset MODEL PROBE_MOE PROBE_GRAPH MAX_TOKENS TIMEOUT KV_MIB MML
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE E$ROUND-$TS"; exit 0; }
  if [ $RC = 0 ]; then bash $E/run-full.sh $TS; else say "L2 不逐位，不跑整模型"; fi
fi
say "DONE E$ROUND-$TS"
