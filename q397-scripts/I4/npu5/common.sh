# integ4 上板公用（board-hold.sh 调的 r*.sh 来 source；不自己拿锁）。代码 $D/vllm-dope（tremble_perf_integ4），私有 site $D/site。
# 工具（drive_P.py、drive_M.py、cmp*.py、sumb.py）取 perf/I3 的（只读）。批量一律 P 路 paused 提交。
# 闸（11-26 板子偏弱）：只看本轮开跑以来的内核 DMA 报错（transfer interrupted / Failed to allocate DMA）与 CmaFree（< CMA_MIN 停）；
# 主机可用内存 ≥ 22 GB 才开整模型（别人的 docc 编译可占 14 GB）。
Q=$HOME/workspace/qwen397b; T=$Q/perf/I3; D=/data/ssd1t/tremble-qwen397b/perf/I4
CODE=$D/vllm-dope; SITE=$D/site; TC=$D/triton-cache
LOG=$Q/board-hold.log
L2=/data/ssd1t/tremble-qwen397b/runs/ckpt-l2; L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4; FULL=/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8
RFULL=/data/ssd1t/tremble-qwen397b/perf/R/i3/runs/r3-1126-1256/full/run.json      # integ3+R 整模型不带层程序
JL4=$Q/perf/J/runs/j4-1126-1446/l4-nolp-dig                                         # integ3+R L4 paused 摘要开
START=${START:-$(date "+%F %T")}
CMA_MIN=${CMA_MIN:-20000}
say() { echo "$(date "+%F %T") [I4] $*" >> $LOG; }
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_new() { journalctl -k --since "$START" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA"; }
memav() { grep MemAvailable /proc/meminfo | awk '{print $2}'; }
memok() { for i in $(seq ${MEMWAIT:-480}); do [ $(memav) -gt ${NEED:-16000000} ] && return 0; sleep 5; done; return 1; }
# 主机内存（11-26）：整模型装载期主机峰值约 27 GB；wzx 的 docc 编译（一个约 16 GB）在循环跑，同时在就 OOM（H 路 h2f 两次、I4 r1 第一次 L2 都是 EngineCore -9）。
# quiet [最多等几秒]：可用内存 ≥ 24 GB 且没有 docc 进程，连续 2 分钟才算静
quiet() { local t=0 ok=0 lim=${1:-300}; while [ $t -lt $lim ]; do
    if [ $(memav) -ge 24000000 ] && ! pgrep -x docc > /dev/null; then ok=$((ok+1)); [ $ok -ge 5 ] && return 0; else ok=0; fi
    sleep 30; t=$((t+30)); done; return 1; }
oom() { grep -q "'EngineCore': -9" $1 2>/dev/null; }
# gate <时机>：本轮起有新 DMA 报错或 CmaFree 低于闸就写 STOPPED、返回 1
gate() { local n=$(dma_new | wc -l) c=$(cma)
  if [ "$n" -gt 0 ] || [ "$c" -lt $CMA_MIN ]; then say "RUN 停（$1）：本轮起内核 DMA 报错 $n 行、CmaFree $c kB（闸 $CMA_MIN）"; dma_new | tail -3 | while read -r l; do say "  $l"; done; touch $D/STOPPED; return 1; fi
  say "  闸（$1）：本轮起 DMA 报错 0 行、CmaFree $c kB、MemAvailable $(memav) kB"; return 0; }
env_common() {
  . $Q/activate.sh
  export PYTHONPATH=$SITE:$CODE:$Q/probe TRITON_CACHE_DIR=$TC
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external
  export PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1
  if [ "${CHIPS:-16}" != 1 ]; then export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; fi
}
# oneb <运行目录> <名字> [K=V ...]：L2/L4 批量（MODEL、POOL、CHIPS、BATCHES、DTOK 由环境给），摘要缺省开
oneb() { R=$1; NAME=$2; shift 2; OUT=$R/$NAME; mkdir -p $OUT
  say "RUN $NAME 开始（CmaFree $(cma) kB）"
  ( env_common; export PROBE_JOURNAL=$OUT/journal PROBE_DIGEST=on
    export "$@"
    cd $CODE
    { echo "MODEL=${MODEL:-$L4} CHIPS=${CHIPS:-16} BATCHES=${BATCHES:-1,2,4,8,16} DTOK=${DTOK:-12} POOL=${POOL:-8192}"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|P_|PYTHONPATH|TRITON)" | sort; cat $CODE/COMMIT; cat $SITE/VERSIONS; } > $OUT/run.txt
    DOPEADAPTER_BOARD_WINDOW=yes P_SUBMIT=paused timeout ${TIMEOUT:-2400} python $T/drive_P.py --model ${MODEL:-$L4} --out $OUT/run.json --mode strict \
      --pool-mib ${POOL:-8192} --kv-mib 128 --max-model-len 512 --max-num-seqs 16 \
      --short 0 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens ${DTOK:-12} > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log )
  dma_new > $OUT/kernel-dma.txt
  grep -E "换上|layer_misses|层程序|合并交换走了|合并交换这一步" $OUT/run.log | cut -c1-300 | sort | uniq -c | tail -20 > $OUT/lp-lines.txt
  say "RUN $NAME 结束：$(tail -1 $OUT/run.log)；$(python3 $T/sumb.py $OUT/run.json 2>&1 | head -1)；StandInInvariant $(grep -c StandInInvariant $OUT/run.log) 处；首步 $(python3 -c "import json;print([(b['batch'],b['first_step_outputs']) for b in json.load(open('$OUT/run.json'))['batches']])" 2>&1)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"; }
cmpp() { say "对拍 $1：$(python3 $T/cmpP.py $2 $3 2>&1 | tr "\n" " ")"; }
summ() { python3 - $1 <<'PY'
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
}
# full <输出目录> [K=V ...]：整模型 TP16，4 条短提示（固定 64 token）+ 批 BATCHES 各固定 64 token（只数解码步、去首步），KV 缺省 1280 MiB
full() { OUT=$1; shift; mkdir -p $OUT
  say "RUN full $(basename $(dirname $OUT))/$(basename $OUT) 开始（$*；CmaFree $(cma) kB；MemAvailable $(memav) kB）"
  ( env_common; export PROBE_JOURNAL=$OUT/journal PROBE_DIGEST=off
    export "$@"
    cd $CODE
    { echo "MODEL=$FULL"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|P_|PYTHONPATH|TRITON)" | sort; cat $CODE/COMMIT; cat $SITE/VERSIONS; } > $OUT/run.txt
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
    DOPEADAPTER_BOARD_WINDOW=yes P_SUBMIT=paused timeout ${TIMEOUT:-10800} python $T/drive_P.py --model $FULL --out $OUT/run.json --mode strict \
      --pool-mib 29858 --kv-mib ${KVM:-1280} --max-model-len 8192 --max-num-seqs 16 \
      --short 4 --short-tokens 64 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens 64 > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt )
  dma_new > $OUT/kernel-dma.txt
  grep -E "换上|层程序|合并交换走了|合并交换这一步" $OUT/run.log | cut -c1-300 | sort | uniq -c | tail -40 > $OUT/lp-lines.txt
  summ $OUT/run.json > $OUT/summary.txt 2>&1
  say "RUN full 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
  while read -r line; do say "  $line"; done < $OUT/summary.txt
  python3 -c "import json,sys;sys.exit(0 if json.load(open('$OUT/run.json')).get('ok') else 1)" 2>/dev/null; }
# mtp <输出目录> <对照整模型 run.json> [K=V ...]：MTP k=3 批 1（KV 640 MiB、max-num-seqs 2），4 条提示 × 64 token
mtp() { OUT=$1; REF=$2; shift 2; mkdir -p $OUT
  say "RUN mtp $(basename $(dirname $OUT))/$(basename $OUT) 开始（$*；KV 640 MiB；CmaFree $(cma) kB；MemAvailable $(memav) kB）"
  ( env_common; export PROBE_JOURNAL=$OUT/journal PROBE_DIGEST=off MTP_K=3
    export "$@"
    cd $CODE
    { echo "MODEL=$FULL K=3"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|MTP_|PYTHONPATH|TRITON)" | sort; cat $CODE/COMMIT; cat $SITE/VERSIONS; } > $OUT/run.txt
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
    DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-7200} python $T/drive_M.py --model $FULL --out $OUT/run.json --mode strict \
      --pool-mib 29858 --kv-mib 640 --max-model-len 4096 --max-num-seqs 2 --prompts 4 --tokens 64 > $OUT/run.log 2>&1
    echo "exit $?" >> $OUT/run.log
    grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt )
  dma_new > $OUT/kernel-dma.txt
  grep -E "换上|层程序|合并交换走了|合并交换这一步" $OUT/run.log | cut -c1-300 | sort | uniq -c | tail -40 > $OUT/lp-lines.txt
  python3 $T/cmp_M.py $REF $OUT/run.json > $OUT/summary.txt 2>&1
  say "RUN mtp 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行（对照 $REF）"
  while read -r line; do say "  $line"; done < $OUT/summary.txt
  grep -h "MTP 起草" $OUT/run.log | tail -1 | cut -c60-220 | while read -r line; do say "  $line"; done
  python3 -c "import json,sys;sys.exit(0 if json.load(open('$OUT/run.json')).get('ok') else 1)" 2>/dev/null; }
# step <名字> <函数> [参数...]：可续跑的一项（运行目录 $R 里有 <名字>.done 就跳过）。开跑前主机不静（等 QWAIT 秒）就放锁退出、
# 由外层 loop.sh 等主机静了再排队；被主机 OOM 杀（EngineCore -9）就把这项的目录改名留档、放锁退出重排；跑完过闸才记 done。
step() { local name=$1; shift
  [ -e $R/$name.done ] && return 0
  quiet ${QWAIT:-300} || { say "  $name 开跑前主机不静（可用 $(memav) kB、docc $(pgrep -x docc | wc -l) 个），放锁等"; exit 0; }
  gate "$name 开跑前" || exit 0
  "$@"
  if grep -qs "'EngineCore': -9" $R/$name/run.log; then
    local keep=$R/$name-oom-$(date +%H%M%S); mv $R/$name $keep
    say "  $name 被主机 OOM 杀（EngineCore -9），留档 $(basename $keep)，放锁重排"; gate "$name OOM 之后" || exit 0; exit 0
  fi
  touch $R/$name.done
  gate "$name 之后" || exit 0; }
