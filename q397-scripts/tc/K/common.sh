# K 路上板公用（board-hold.sh 调的 k*.sh 来 source；不自己拿锁）。轮子与 I2 同一套（只读用 I2 的 site），vllm-dope 是 perf/K/vllm-dope
Q=$HOME/workspace/qwen397b; I=$Q/perf/K; D=/data/ssd1t/tremble-qwen397b/perf/K; SITE=/data/ssd1t/tremble-qwen397b/perf/I2/site
LP=/data/ssd1t/tremble-qwen397b/perf/I2/lp-l4
LOG=$Q/board-hold.log
say() { echo "$(date "+%F %T") [K] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-16000000} ] && return 0; sleep 5; done; return 1; }
P1="中国的首都是哪里？"; P2="1+1=?"
# one <运行目录> <名字> [环境 K=V ...]：L2/L4 一遍（MODEL、POOL、MAXT、CHIPS 由环境给；CHIPS=1 单芯粒）
one() { R=$1; NAME=$2; shift 2; OUT=$R/$NAME; mkdir -p $OUT
  memok || { say "主机可用内存不够，跳过 $NAME"; return; }
  say "RUN $NAME 开始（CmaFree $(cma) kB）"
  ( . $Q/activate.sh
    export PYTHONPATH=$I/trace:$SITE:$I/vllm-dope:$Q/probe TRITON_CACHE_DIR=$D/triton-cache
    export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
    export PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1
    if [ "${CHIPS:-16}" != 1 ]; then export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; fi
    export "$@"
    cd $I/vllm-dope
    { echo "MODEL=$MODEL CHIPS=${CHIPS:-16} POOL=$POOL MAXT=$MAXT"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|K_|PYTHONPATH|TRITON)" | sort; cat $I/vllm-dope/COMMIT; cat $SITE/VERSIONS; } > $OUT/run.txt
    DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-2400} python $I/drive_g.py --model $MODEL --out $OUT/run.json --mode strict \
      --pool-mib $POOL --kv-mib 64 --max-model-len 512 --max-tokens $MAXT --prompt "$P1" --prompt "$P2" > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log )
  journalctl -k --since "-1h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  say "RUN $NAME 结束：$(tail -1 $OUT/run.log)；$(grep -h "^\[full\] r" $OUT/run.log | cut -c1-70 | tr "\n" " ")；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"; }
cmpr() { say "对拍 $1：$(python3 $I/cmp.py $2 $3 2>&1)"; }
steps() { python3 $D/tl.py $1/journal/mm/journal.bin ${2:-50} $I/vllm-dope 2>&1 | grep -E "步墙钟|发射个数|图外发射" | head -6 | while read -r l; do say "  $(basename $1)：$l"; done; }
