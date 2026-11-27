# integ3 上板公用（board-hold.sh 调的 r*.sh 来 source；不自己拿锁）。代码 perf/I3/vllm-dope（tremble_perf_integ3），私有 site $D/site。
# 批量一律 P 路的 paused 提交（drive_P.py P_SUBMIT=paused）。
Q=$HOME/workspace/qwen397b; I=$Q/perf/I3; D=/data/ssd1t/tremble-qwen397b/perf/I3
LOG=$Q/board-hold.log
L2=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2; L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4; FULL=/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8
I2FULL=$Q/perf/I2/runs/r2-1125-1736/full/run.json; P1=$Q/perf/P/runs/p1-1126-0206
say() { echo "$(date "+%F %T") [I3] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-16000000} ] && return 0; sleep 5; done; return 1; }
env_common() {
  . $Q/activate.sh
  export PYTHONPATH=$D/site:$I/vllm-dope:$Q/probe TRITON_CACHE_DIR=$D/triton-cache
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external
  export PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1
  if [ "${CHIPS:-16}" != 1 ]; then export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; fi
}
# oneb <运行目录> <名字> [K=V ...]：L2/L4 批量（MODEL、POOL、CHIPS、BATCHES、DTOK 由环境给），摘要缺省开
oneb() { R=$1; NAME=$2; shift 2; OUT=$R/$NAME; mkdir -p $OUT
  memok || { say "主机可用内存不够，跳过 $NAME"; return; }
  say "RUN $NAME 开始（CmaFree $(cma) kB）"
  ( env_common; export PROBE_JOURNAL=$OUT/journal PROBE_DIGEST=on
    export "$@"
    cd $I/vllm-dope
    { echo "MODEL=${MODEL:-$L4} CHIPS=${CHIPS:-16} BATCHES=${BATCHES:-1,2,4,8,16} DTOK=${DTOK:-12} POOL=${POOL:-8192}"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|P_|PYTHONPATH|TRITON)" | sort; cat $I/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
    DOPEADAPTER_BOARD_WINDOW=yes P_SUBMIT=paused timeout ${TIMEOUT:-2400} python $I/drive_P.py --model ${MODEL:-$L4} --out $OUT/run.json --mode strict \
      --pool-mib ${POOL:-8192} --kv-mib 128 --max-model-len 512 --max-num-seqs 16 \
      --short 0 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens ${DTOK:-12} > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log )
  journalctl -k --since "-1h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  grep -E "换上|layer_misses|层程序" $OUT/run.log | cut -c1-300 | tail -20 > $OUT/lp-lines.txt
  say "RUN $NAME 结束：$(tail -1 $OUT/run.log)；$(python3 $I/sumb.py $OUT/run.json 2>&1 | head -1)；StandInInvariant $(grep -c StandInInvariant $OUT/run.log) 处；首步 $(python3 -c "import json;print([(b['batch'],b['first_step_outputs']) for b in json.load(open('$OUT/run.json'))['batches']])" 2>&1)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"; }
cmpp() { say "对拍 $1：$(python3 $I/cmpP.py $2 $3 2>&1 | tr "\n" " ")"; }
# full <输出目录> [K=V ...]：整模型 TP16，4 条短提示（固定 64 token）+ 批 1/2/4/8/16 各固定 64 token（只数解码步、去首步），KV 缺省 1280 MiB
full() { OUT=$1; shift; mkdir -p $OUT
  NEED=24000000 memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB，不跑整模型"; return 1; }
  say "RUN full $(basename $(dirname $OUT))/$(basename $OUT) 开始（$*；CmaFree $(cma) kB）"
  ( env_common; export PROBE_JOURNAL=$OUT/journal PROBE_DIGEST=off
    export "$@"
    cd $I/vllm-dope
    { echo "MODEL=$FULL"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|P_|PYTHONPATH|TRITON)" | sort; cat $I/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
    DOPEADAPTER_BOARD_WINDOW=yes P_SUBMIT=paused timeout ${TIMEOUT:-10800} python $I/drive_P.py --model $FULL --out $OUT/run.json --mode strict \
      --pool-mib 29858 --kv-mib ${KVM:-1280} --max-model-len 8192 --max-num-seqs 16 \
      --short 4 --short-tokens 64 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens 64 > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt )
  journalctl -k --since "-4h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
  grep -E "换上|层程序|layer" $OUT/run.log | cut -c1-400 | tail -40 > $OUT/lp-lines.txt
  python3 - $OUT/run.json > $OUT/summary.txt 2>&1 <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("ok", r.get("ok"), "engine_up_s", r.get("engine_up_s"), "kv_tokens", r.get("kv_cache_size_tokens"), "rss_peak_MiB", (r.get("rss_peak") or 0) >> 20, "anon_peak_MiB", (r.get("anon_peak") or 0) >> 20)
for t in r.get("ttft", []):
    print(f"short ttft {t['ttft_s']} s ({t.get('prompt_tokens')} tok) decode {t['decode_tok_per_s']} tok/s | {t['prompt']} -> {t['text'][:120]!r}")
for b in r.get("batches", []):
    print(f"batch {b['batch']}: {b['tok_per_s']} tok/s, step median {b['step_ms_median']} ms ({b['steps_all_decoding']} steps) first_step {b.get('first_step_outputs')}")
if r.get("error"):
    print("error", r["error"]["type"], r["error"]["message"][:600])
PY
  say "RUN full 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
  while read -r line; do say "  $line"; done < $OUT/summary.txt; }
gate() { dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; return 1; }; [ "$(cma)" -lt ${CMA_MIN:-30000} ] && { say "RUN 停：CmaFree $(cma) kB 偏低（闸 ${CMA_MIN:-30000}），不上板"; return 1; }; return 0; }
