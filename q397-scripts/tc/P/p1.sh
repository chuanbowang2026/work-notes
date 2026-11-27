#!/bin/bash
# P 路第 1 轮（board-hold.sh TAG=P 调）：多请求预填可复现性。代码 = I2 的 vllm-dope + 驱动 add_paused（perf/P/vllm-dope），私有 site 同 I2。
# ① L4 TP16 paused 两遍逐位（+ 摘要关、带 I2 批 1 层程序各一遍比 token）② stagger（第 0 条先单独预填）两遍逐位 ③ L2 关 MoE W8A8 单芯粒对 TP16。
Q=$HOME/workspace/qwen397b; I=$Q/perf/I2; P=$Q/perf/P; D=/data/ssd1t/tremble-qwen397b/perf/I2
LOG=$Q/board-hold.log; L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4; L2=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2
say() { echo "$(date "+%F %T") [P] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-16000000} ] && return 0; sleep 5; done; return 1; }
oneb() { R=$1; NAME=$2; shift 2; OUT=$R/$NAME; mkdir -p $OUT
  memok || { say "主机可用内存不够，跳过 $NAME"; return; }
  say "RUN $NAME 开始（CmaFree $(cma) kB）"
  ( . $Q/activate.sh
    export PYTHONPATH=$D/site:$P/vllm-dope:$Q/probe TRITON_CACHE_DIR=$D/triton-cache
    export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
    export PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1 PROBE_DIGEST=on
    if [ "${CHIPS:-16}" != 1 ]; then export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; fi
    export "$@"
    cd $P/vllm-dope
    { echo "MODEL=${MODEL:-$L4} CHIPS=${CHIPS:-16} BATCHES=${BATCHES:-1,2,4,8} DTOK=${DTOK:-12} POOL=${POOL:-8192}"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|P_|PYTHONPATH|TRITON)" | sort; cat $P/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
    DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-2400} python $P/drive_P.py --model ${MODEL:-$L4} --out $OUT/run.json --mode strict \
      --pool-mib ${POOL:-8192} --kv-mib 128 --max-model-len 512 --max-num-seqs 16 \
      --short 0 --batches ${BATCHES:-1,2,4,8} --decode-tokens ${DTOK:-12} > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log )
  journalctl -k --since "-1h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  say "RUN $NAME 结束：$(tail -1 $OUT/run.log)；首步条数 $(python3 -c "import json;print([(b['batch'],b['first_step_outputs']) for b in json.load(open('$OUT/run.json'))['batches']])" 2>&1)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"; }
cmpp() { say "对拍 $1：$(python3 $P/cmpP.py $2 $3 2>&1 | tr "\n" " ")"; }
TS=$(date +%m%d-%H%M); R=$P/runs/p1-$TS; mkdir -p $R
say "RUN 开始 p1-$TS（$(cat $P/vllm-dope/COMMIT)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE p1-$TS"; exit 0; }
[ "$(cma)" -lt 30000 ] && { say "RUN 停：CmaFree $(cma) kB 偏低，不上板"; say "DONE p1-$TS"; exit 0; }
BATCHES=1,2,4,8,16 oneb $R l4-paused-a P_SUBMIT=paused
BATCHES=1,2,4,8,16 oneb $R l4-paused-b P_SUBMIT=paused
cmpp "L4 paused 两遍" $R/l4-paused-a $R/l4-paused-b
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE p1-$TS"; exit 0; }
oneb $R l4-paused-lp P_SUBMIT=paused G_LAYER_PROGRAMS=$D/lp-l4
cmpp "L4 paused 带 I2 层程序 对 不带" $R/l4-paused-a $R/l4-paused-lp
oneb $R l4-paused-off P_SUBMIT=paused PROBE_DIGEST=off
cmpp "L4 paused 摘要关 对 开（只比 token）" $R/l4-paused-a $R/l4-paused-off
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE p1-$TS"; exit 0; }
oneb $R l4-stagger-a P_SUBMIT=stagger
oneb $R l4-stagger-b P_SUBMIT=stagger
cmpp "L4 stagger 两遍" $R/l4-stagger-a $R/l4-stagger-b
cmpp "L4 stagger 对 paused（预期第 0 条不同：解码与预填同一步走预填档）" $R/l4-paused-a $R/l4-stagger-a
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE p1-$TS"; exit 0; }
MODEL=$L2 POOL=6144 BATCHES=1,2,4 oneb $R l2-tp16-m0 P_SUBMIT=paused VLLM_DOPE_MOE_W8A8=0
MODEL=$L2 POOL=29858 BATCHES=1,2,4 CHIPS=1 oneb $R l2-single-m0 P_SUBMIT=paused VLLM_DOPE_MOE_W8A8=0
cmpp "L2 关 MoE W8A8 单芯粒 对 TP16（批 1/2/4）" $R/l2-single-m0 $R/l2-tp16-m0
say "DONE p1-$TS"
