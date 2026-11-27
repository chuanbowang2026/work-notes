#!/bin/bash
# integ2 第 2 轮：① L4 带新生成的层程序（$D/lp-l4）对 r1 的 l4-I2-export 逐位、计时；② 整模型 TP16（缺省：线性 w8 解码 + kmj 预填、路由门切、
# MoE W8A8、H 共享专家切法、F 批 16 档、G 长链 + 层程序）：4 条短提示（固定 64 token，新口径）、批 1/2/4/8/16 decode token/s、TTFT。
# 层程序在 L4 上不逐位时整模型不带层程序。环境：R1=第 1 轮运行目录。
. $HOME/workspace/qwen397b/perf/I2/common.sh
TS=$(date +%m%d-%H%M); R=$I/runs/r2-$TS; mkdir -p $R
R1=${R1:-$(ls -d $I/runs/r1-* | tail -1)}
say "RUN 开始 r2-$TS（$(cat $I/vllm-dope/COMMIT)；$(head -1 $D/site/VERSIONS)；层程序 $(ls $D/lp-l4 2>/dev/null | wc -l) 项；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE r2-$TS"; exit 0; }
L4=/data/ssd1t/tremble-qwen397b/runs/ckpt-l4
LP=""
if [ -s $D/lp-l4/MANIFEST.json ] && [ "${NO_LP:-0}" != 1 ]; then
  MODEL=$L4 POOL=8192 MAXT=8 one $R l4-lp-dig PROBE_DIGEST=on G_LAYER_PROGRAMS=$D/lp-l4
  if python3 $I/cmp.py $R1/l4-I2-export $R/l4-lp-dig > $R/lp-cmp.txt 2>&1; then LP=$D/lp-l4; fi
  say "对拍 L4 带层程序 对 r1 l4-I2-export：$(cat $R/lp-cmp.txt)；整模型$([ -n "$LP" ] && echo 带 || echo 不带)层程序"
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE r2-$TS"; exit 0; }
  MODEL=$L4 POOL=8192 MAXT=24 one $R l4-lp-perf PROBE_DIGEST=off G_LAYER_PROGRAMS=$D/lp-l4
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE r2-$TS"; exit 0; }
fi
MODEL=${MODEL_FULL:-/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8}
OUT=$R/full; mkdir -p $OUT
NEED=24000000 memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB"; say "DONE r2-$TS"; exit 0; }
say "RUN full 开始（层程序 ${LP:-无}；CmaFree $(cma) kB）"
(
  . $Q/activate.sh
  export PYTHONPATH=$D/site:$I/vllm-dope:$Q/probe TRITON_CACHE_DIR=$D/triton-cache
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
  export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill
  [ -n "$LP" ] && export G_LAYER_PROGRAMS=$LP
  [ -n "${EXTRA_ENV:-}" ] && export $EXTRA_ENV
  cd $I/vllm-dope
  { echo "MODEL=$MODEL"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|PYTHONPATH|TRITON)" | sort; cat $I/vllm-dope/COMMIT; cat $D/site/VERSIONS
    python -c "import dopekern, torch_dope.native_fp8 as f, torch_dope.native_moe as m, flag_gems, vllm_dope; print(dopekern.__file__, getattr(dopekern, '__version__', '?')); print(f.__file__, m.TP_ROWS_W8); print(flag_gems.__file__); print(vllm_dope.__file__)" 2>&1 | grep -v Warn; } > $OUT/run.txt
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
  DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-10800} python $I/drive_I2.py --model $MODEL --out $OUT/run.json --mode strict \
    --pool-mib ${POOL_MIB:-29858} --kv-mib ${KV_MIB:-1280} --max-model-len ${MML:-8192} --max-num-seqs 16 \
    --short 4 --short-tokens 64 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens 64 > $OUT/run.log 2>&1
  echo "exit $?" >> $OUT/run.log
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt
)
journalctl -k --since "-4h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
grep -E "余量|Graph capturing|抓不下来|档位|kv_cache|KV cache|每颗|空闲|层程序|换上" $OUT/run.log | cut -c1-500 | tail -60 > $OUT/mem-graph.txt
python3 - $OUT/run.json > $OUT/summary.txt 2>&1 <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("ok", r.get("ok"), "engine_up_s", r.get("engine_up_s"), "block", r.get("block_size"), "kv_tokens", r.get("kv_cache_size_tokens"),
      "rss_peak_MiB", (r.get("rss_peak") or 0) >> 20)
for t in r.get("ttft", []):
    print(f"short ttft {t['ttft_s']} s ({t['prompt_tokens']} tok) decode {t['decode_tok_per_s']} tok/s ({t.get('decode_steps')} 步) | {t['prompt']} -> {t['text'][:160]!r}")
for b in r.get("batches", []):
    print(f"batch {b['batch']}: {b['tok_per_s']} tok/s, step median {b['step_ms_median']} ms ({b['steps_all_decoding']} steps)")
if r.get("error"):
    print("error", r["error"]["type"], r["error"]["message"][:600])
PY
say "RUN full 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
while read -r line; do say "  $line"; done < $OUT/summary.txt
say "DONE r2-$TS"
