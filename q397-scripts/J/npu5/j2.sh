#!/bin/bash
# J 路第 2 轮（批量一波暂停时加齐提交：P 路 drive_P.py P_SUBMIT=paused、perf/P/vllm-dope = integ2 + add_paused）：① L4 不带 / 带 J 的各档层程序（$DJ/lp-l4）各跑一遍各批摘要，逐位比；② L4 各批计时；
# ③ 逐位才上整模型 TP16（integ2 缺省配置 + J 层程序）：4 条短提示（固定 64 token）、批 1/2/4/8/16 decode token/s。环境：J1=第 1 轮运行目录。
. $HOME/workspace/qwen397b/perf/J/common.sh
TS=$(date +%m%d-%H%M); R=$J/runs/j2-$TS; mkdir -p $R
J1=${J1:-$(ls -d $J/runs/j1-* | tail -1)}
LPJ=${LPJ:-$DJ/lp-l4}
say "RUN 开始 j2-$TS（层程序 $LPJ $(python3 -c "import json;print(len(json.load(open('$LPJ/MANIFEST.json'))['programs']))") 份；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE j2-$TS"; exit 0; }
[ "$(cma)" -lt 30000 ] && { say "RUN 停：CmaFree $(cma) kB 偏低，不上板"; say "DONE j2-$TS"; exit 0; }
oneb $R l4-nolp-dig PROBE_DIGEST=on
cmpb "L4 不带层程序 本轮 对 j1 带 I2 批 1 层程序（j1 发现导出那遍批 2/4 的批量预填与别的几遍不同，查可复现性）" $J1/l4-lpI2-dig $R/l4-nolp-dig
oneb $R l4-lpJ-dig PROBE_DIGEST=on G_LAYER_PROGRAMS=$LPJ
grep -hE "换上|layer_misses|层程序" $R/l4-lpJ-dig/run.log | cut -c1-300 | tail -20 > $R/l4-lpJ-dig/lp-lines.txt
OKLP=0; python3 $J/cmpb.py $R/l4-nolp-dig $R/l4-lpJ-dig > $R/lp-cmp.txt 2>&1 && OKLP=1
say "对拍 L4 带 J 层程序 对 本轮不带：$(cat $R/lp-cmp.txt)"
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE j2-$TS"; exit 0; }
DTOK=32 oneb $R l4-lpJ-perf G_LAYER_PROGRAMS=$LPJ
[ "$OKLP" = 1 ] || [ "${FORCE_FULL:-0}" = 1 ] || { say "L4 不逐位，不上整模型"; say "DONE j2-$TS"; exit 0; }
[ "${NO_FULL:-0}" = 1 ] && { say "DONE j2-$TS"; exit 0; }
MODEL=/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8
OUT=$R/full; mkdir -p $OUT
NEED=24000000 memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB"; say "DONE j2-$TS"; exit 0; }
say "RUN full 开始（层程序 $LPJ；CmaFree $(cma) kB）"
(
  . $Q/activate.sh
  export PYTHONPATH=$D/site:$Q/perf/P/vllm-dope:$Q/probe TRITON_CACHE_DIR=$D/triton-cache
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
  export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill G_LAYER_PROGRAMS=$LPJ
  cd $Q/perf/P/vllm-dope
  { echo "MODEL=$MODEL"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|PYTHONPATH|TRITON)" | sort; cat $Q/perf/P/vllm-dope/COMMIT; cat $D/site/VERSIONS; } > $OUT/run.txt
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
  DOPEADAPTER_BOARD_WINDOW=yes P_SUBMIT=paused timeout ${TIMEOUT:-10800} python $Q/perf/P/drive_P.py --model $MODEL --out $OUT/run.json --mode strict \
    --pool-mib 29858 --kv-mib 1280 --max-model-len 8192 --max-num-seqs 16 \
    --short 4 --short-tokens 64 --batches 1,2,4,8,16 --decode-tokens 64 > $OUT/run.log 2>&1
  echo "exit $?" >> $OUT/run.log
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt
)
journalctl -k --since "-4h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
grep -E "换上|层程序" $OUT/run.log | cut -c1-400 | tail -40 > $OUT/lp-lines.txt
python3 - $OUT/run.json > $OUT/summary.txt 2>&1 <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("ok", r.get("ok"), "engine_up_s", r.get("engine_up_s"), "kv_tokens", r.get("kv_cache_size_tokens"), "rss_peak_MiB", (r.get("rss_peak") or 0) >> 20)
for t in r.get("ttft", []):
    print(f"short ttft {t['ttft_s']} s decode {t['decode_tok_per_s']} tok/s ({t.get('decode_steps')} 步) | {t['prompt']} -> {t['text'][:120]!r}")
for b in r.get("batches", []):
    print(f"batch {b['batch']}: {b['tok_per_s']} tok/s, step median {b['step_ms_median']} ms ({b['steps_all_decoding']} steps)")
if r.get("error"):
    print("error", r["error"]["type"], r["error"]["message"][:600])
PY
python3 $J/cmpfull.py $I/runs/r2-1125-1736/full/run.json $OUT/run.json > $OUT/cmp-base.txt 2>&1
say "RUN full 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行；对基线：$(cat $OUT/cmp-base.txt | tr "\n" " ")"
while read -r line; do say "  $line"; done < $OUT/summary.txt
say "DONE j2-$TS"
