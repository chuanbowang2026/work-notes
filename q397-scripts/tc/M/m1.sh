#!/bin/bash
# M 路上板（board-hold.sh 拿锁后调；不自己拿锁）：整模型 TP16，MTP 投机解码，KS 里每个 k 装一次模型，4 条短提示固定 64 token（批 1）。
# 环境：KS（如 "2" 或 "3 1"）、LP（层程序目录，缺省同 I2 的 lp-l4；NO_LP=1 不带）
Q=$HOME/workspace/qwen397b; M=$Q/perf/M; D=/data/ssd1t/tremble-qwen397b/perf/M
LOG=$Q/board-hold.log
say() { echo "$(date "+%F %T") [M] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-24000000} ] && return 0; sleep 5; done; return 1; }
TS=$(date +%m%d-%H%M); R=$M/runs/m1-$TS; mkdir -p $R
LP=${LP:-/data/ssd1t/tremble-qwen397b/perf/I2/lp-l4}; [ "${NO_LP:-0}" = 1 ] && LP=""
say "RUN 开始 m1-$TS（$(cat $M/vllm-dope/COMMIT)；$(head -1 $D/site/VERSIONS)；KS=${KS:-2}；层程序 ${LP:-无}；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE m1-$TS"; exit 0; }
MODEL=/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8
for K in ${KS:-2}; do
  OUT=$R/k$K; mkdir -p $OUT
  memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB"; break; }
  say "RUN k=$K 开始（CmaFree $(cma) kB）"
  (
    . $Q/activate.sh
    export PYTHONPATH=$D/site:$M/vllm-dope:$Q/probe TRITON_CACHE_DIR=/data/ssd1t/tremble-qwen397b/perf/I2/triton-cache
    export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
    export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
    export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill MTP_K=$K
    [ -n "$LP" ] && export G_LAYER_PROGRAMS=$LP
    cd $M/vllm-dope
    { echo "MODEL=$MODEL K=$K"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|MTP_|PYTHONPATH|TRITON)" | sort; cat $M/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
    DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-7200} python $M/drive_M.py --model $MODEL --out $OUT/run.json --mode strict \
      --pool-mib 29858 --kv-mib ${KV_MIB:-640} --max-model-len ${MML:-4096} --max-num-seqs ${SEQS:-2} --prompts 4 --tokens 64 > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt
  )
  journalctl -k --since "-3h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  python3 $M/cmp_M.py $Q/perf/I2/runs/r2-1125-1736/full/run.json $OUT/run.json > $OUT/summary.txt 2>&1
  say "RUN k=$K 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
  while read -r line; do say "  $line"; done < $OUT/summary.txt
  dma_bad && { say "RUN 停：内核 DMA 报错"; break; }
done
say "DONE m1-$TS"
