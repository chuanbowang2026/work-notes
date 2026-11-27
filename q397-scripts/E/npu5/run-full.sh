#!/bin/bash
# E 路整模型（run.sh 的 ROUND=2 调）：集成版的整模型一次装载（4 条短提示 greedy、批 1/4/8/16 的 decode），换 E 路的代码与 site：
# FP8 线性层不设 DOPE_FP8_LAYOUT（缺省 w8 = W8A8，dopekern tremble_perfE 修了宽 N 的预填件）、路由门切开（VLLM_DOPE_TP_ROUTER 缺省开）。
# 用法：run-full.sh <时刻标签>；环境 FP8=kmj 时显式给 kmj（对照）、ROUTER=0 时路由门不切。
Q=$HOME/workspace/qwen397b; E=$Q/perf/E; D=/data/ssd1t/tremble-qwen397b/perf/E
LOG=$Q/board-hold.log; TS=${1:-$(date +%m%d-%H%M)}
MODEL=${MODEL:-/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8}
OUT=$E/runs/full-$TS; mkdir -p $OUT
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-24000000} ] && return 0; sleep 5; done; return 1; }
say() { echo "$(date "+%F %T") [E] $*" >> $LOG; }
memok || { say "RUN 停：主机可用内存 10 分钟都不到 $((${NEED:-24000000}/1000000)) GB"; exit 0; }

(
  . $Q/activate.sh
  export PYTHONPATH=$D/site:$E/vllm-dope:$Q/probe
  export VLLM_ENGINE_READY_TIMEOUT_S=14400
  export PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
  export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill
  [ -n "${FP8:-}" ] && export DOPE_FP8_LAYOUT=$FP8
  [ -n "${ROUTER:-}" ] && export VLLM_DOPE_TP_ROUTER=$ROUTER
  cd $E/vllm-dope
  { echo "MODEL=$MODEL"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_FP8|PYTHONPATH)" | sort; cat $E/vllm-dope/COMMIT; cat $D/site/VERSIONS
    python -c "import dopekern, torch_dope, torch_dope.native_fp8, torch_dope.native_moe as m, flag_gems; print(dopekern.__file__, getattr(dopekern, '__version__', '?')); print(torch_dope.__file__, m.__file__); print(flag_gems.__file__)" 2>&1 | grep -v Warn; } > $OUT/run.txt
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
  DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-10800} python $E/drive_integ.py --model $MODEL --out $OUT/run.json --mode strict \
    --pool-mib ${POOL_MIB:-29858} --kv-mib ${KV_MIB:-1280} --max-model-len ${MML:-8192} --max-num-seqs 16 \
    --short 4 --short-tokens ${SHORT_TOKENS:-64} --batches ${BATCHES:-1,4,8,16} --decode-tokens ${DECODE_TOKENS:-32} > $OUT/run.log 2>&1
  echo "exit $?" >> $OUT/run.log
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt
)
journalctl -k --since "-4h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
# 每颗内存：平台的装载与定块日志（每颗权重、空闲、KV）
grep -E "每颗|空闲|free|kv_cache|KV" $OUT/run.log | grep -v "^\s*$" | tail -40 > $OUT/mem-per-chip.txt
python3 - $OUT/run.json > $OUT/summary.txt 2>&1 <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print("ok", r.get("ok"), "engine_up_s", r.get("engine_up_s"), "block", r.get("block_size"), "kv_tokens", r.get("kv_cache_size_tokens"),
      "rss_peak_MiB", (r.get("rss_peak") or 0) >> 20)
for t in r.get("ttft", []):
    print(f"short ttft {t['ttft_s']} s ({t['prompt_tokens']} tok) decode {t['decode_tok_per_s']} tok/s | {t['prompt']} -> {t['text'][:160]!r}")
for b in r.get("batches", []):
    print(f"batch {b['batch']}: {b['tok_per_s']} tok/s, step median {b['step_ms_median']} ms ({b['steps_all_decoding']} steps)")
if r.get("error"):
    print("error", r["error"]["type"], r["error"]["message"][:600])
EOF
say "RUN full-$TS 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
while read -r line; do say "  $line"; done < $OUT/summary.txt
