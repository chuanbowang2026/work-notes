#!/bin/bash
# K 路第 2 轮：整模型 TP16（缺省配置 = I2 r2 full：线性 w8 解码 + kmj 预填、路由门切、MoE W8A8、H、F、G 长链 + 层程序 lp-l4），代码换 K：
# 4 条短提示（固定 64 token）的 token 与 I2 r2 full 逐个比；批 1/2/4/8/16 decode token/s；最后批 1 再跑一遍开进程内采样（只诊断，不计速）。
. $HOME/workspace/qwen397b/perf/K/common.sh
TS=$(date +%m%d-%H%M); R=$I/runs/k2-$TS; mkdir -p $R
B=$Q/perf/I2/runs/r2-1125-1736/full
say "RUN 开始 k2-$TS（$(cat $I/vllm-dope/COMMIT)；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE k2-$TS"; exit 0; }
MODEL=/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8
OUT=$R/full; mkdir -p $OUT
NEED=24000000 memok || { say "RUN 停：主机可用内存 10 分钟都不到 24 GB"; say "DONE k2-$TS"; exit 0; }
say "RUN full 开始（CmaFree $(cma) kB）"
(
  . $Q/activate.sh
  export PYTHONPATH=$I/trace:$SITE:$I/vllm-dope:$Q/probe TRITON_CACHE_DIR=$D/triton-cache
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
  export VLLM_DOPE_MOE_W8A8=1 VLLM_DOPE_TP_MOE_NATIVE=decode,prefill G_LAYER_PROGRAMS=$LP K_SAMPLE=$OUT/sample
  [ -n "${EXTRA_ENV:-}" ] && export $EXTRA_ENV
  cd $I/vllm-dope
  { echo "MODEL=$MODEL"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|G_|K_|PYTHONPATH|TRITON)" | sort; cat $I/vllm-dope/COMMIT; cat $SITE/VERSIONS; } > $OUT/run.txt
  DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-10800} python $I/drive_K.py --model $MODEL --out $OUT/run.json --mode strict \
    --pool-mib ${POOL_MIB:-29858} --kv-mib ${KV_MIB:-1280} --max-model-len ${MML:-8192} --max-num-seqs 16 \
    --short 4 --short-tokens 64 --batches ${BATCHES:-1,2,4,8,16} --decode-tokens 64 > $OUT/run.log 2>&1
  echo "exit $?" >> $OUT/run.log
)
journalctl -k --since "-4h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
python3 - $OUT/run.json $B/run.json > $OUT/summary.txt 2>&1 <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
print("ok", r.get("ok"), "engine_up_s", r.get("engine_up_s"), "kv_tokens", r.get("kv_cache_size_tokens"), "rss_peak_MiB", (r.get("rss_peak") or 0) >> 20)
for t, u in zip(r.get("ttft", []), b.get("ttft", [])):
    same = t.get("token_ids") == u.get("token_ids")
    print(f"short ttft {t['ttft_s']} s decode {t['decode_tok_per_s']} tok/s（基线 {u['decode_tok_per_s']}）tokens {'same' if same else 'DIFF'} | {t['text'][:60]!r}")
bb = {x["batch"]: x for x in b.get("batches", [])}
for x in r.get("batches", []):
    y = bb.get(x["batch"], {})
    same = x.get("token_ids") == y.get("token_ids")
    print(f"batch {x['batch']}: {x['tok_per_s']} tok/s, step median {x['step_ms_median']} ms（基线 {y.get('tok_per_s')} / {y.get('step_ms_median')} ms）tokens {'same' if same else 'DIFF'}")
if r.get("sampled_batch1"):
    print("sampled batch1", r["sampled_batch1"])
if r.get("error"):
    print("error", r["error"]["type"], r["error"]["message"][:600])
PY
say "RUN full 结束：$(tail -1 $OUT/run.log)；CmaFree $(cma) kB；DMA 报错 $(wc -l < $OUT/kernel-dma.txt) 行"
while read -r line; do say "  $line"; done < $OUT/summary.txt
steps $OUT 100
say "DONE k2-$TS"
