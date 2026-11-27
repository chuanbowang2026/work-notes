# J 路上板公用（board-hold.sh 调的 j*.sh 来 source；不自己拿锁）。代码与私有 site 用 integ2 的（vllm-dope 3d70793、dopekern baafd2d、torch-dope 5a8eaf6）。
Q=$HOME/workspace/qwen397b; I=$Q/perf/I2; J=$Q/perf/J; D=/data/ssd1t/tremble-qwen397b/perf/I2; DJ=/data/ssd1t/tremble-qwen397b/perf/J
LOG=$Q/board-hold.log
L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4
say() { echo "$(date "+%F %T") [J] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-16000000} ] && return 0; sleep 5; done; return 1; }
# oneb <运行目录> <名字> [环境 K=V ...]：L4 TP16 批量（drive_I2.py：批 BATCHES 各一组、固定 DTOK 个 token、只数解码步去首步），MoE W8A8 缺省配置同 integ2 整模型
oneb() { R=$1; NAME=$2; shift 2; OUT=$R/$NAME; mkdir -p $OUT
  memok || { say "主机可用内存不够，跳过 $NAME"; return; }
  say "RUN $NAME 开始（CmaFree $(cma) kB）"
  ( . $Q/activate.sh
    export PYTHONPATH=$D/site:$Q/perf/P/vllm-dope:$Q/probe TRITON_CACHE_DIR=$D/triton-cache
    export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
    export PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1
    export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_DIGEST=off
    export "$@"
    cd $Q/perf/P/vllm-dope
    { echo "MODEL=${MODEL:-$L4} BATCHES=${BATCHES:-1,2,4,8,16} DTOK=${DTOK:-12}"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|PYTHONPATH|TRITON)" | sort; cat $Q/perf/P/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
    DOPEADAPTER_BOARD_WINDOW=yes P_SUBMIT=paused timeout ${TIMEOUT:-2400} python $Q/perf/P/drive_P.py --model ${MODEL:-$L4} --out $OUT/run.json --mode strict \
      --pool-mib ${POOL:-8192} --kv-mib ${KVM:-128} --max-model-len ${MML:-512} --max-num-seqs 16 \
      --short 0 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens ${DTOK:-12} > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt )
  journalctl -k --since "-1h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  say "RUN $NAME 结束：$(tail -1 $OUT/run.log)；$(python3 $J/sumb.py $OUT/run.json 2>&1 | tr "\n" " ")；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"; }
cmpb() { say "对拍 $1：$(python3 $J/cmpb.py $2 $3 2>&1 | tr "\n" " ")"; }
