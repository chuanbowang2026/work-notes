#!/bin/bash
# 集成版整模型上板（npu5，占着板锁时由 board-hold.sh 调；不自己拿锁）：Qwen3.5-397B-A17B-FP8 整模型 TP16 六族全切、decode 录图，
# A（W8A8 MoE，VLLM_DOPE_MOE_W8A8=1，decode 按路由排）+ B（FP8 线性 kmj = W8A16 k 主序原生件；W8A8 线性 w8 的预填件板上与切片不逐位，这轮不跑 w8）+ C（融合、原生路由，FlagGems f1d43158）
# + D（词嵌入留主机、按每颗页定块大小、录图档封顶）。先跑 W8A8 线性预填件的诊断（diag_w8.py）与 A 路第二轮的 W8A8 解码件板上 A/B；整模型一次装载里：4 条短提示 greedy（TTFT、decode token/s、回答），再批 1/4/8/16 的 decode 吞吐。
# 代码：vllm-dope $I/vllm-dope（COMMIT 文件记提交）；私有 site $D/site（dopekern 轮子、torch_dope 覆盖、flag_gems 覆盖）。
Q=$HOME/workspace/qwen397b; I=$Q/perf/integ; D=/data/ssd1t/tremble-qwen397b/perf/integ
LOG=$Q/board-hold.log; TS=$(date +%m%d-%H%M)
MODEL=${MODEL:-/data/ssd1t/tremble-qwen397b/Qwen3.5-397B-A17B-FP8}
OUT=$I/runs/full-$TS; mkdir -p $OUT
cma() { grep CmaFree /proc/meminfo | awk '{print $2}'; }
dma_bad() { journalctl -k --since "-3h" 2>/dev/null | grep -qE "transfer interrupted|Failed to allocate DMA"; }
memok() { for i in $(seq 120); do [ $(grep MemAvailable /proc/meminfo | awk '{print $2}') -gt ${NEED:-24000000} ] && return 0; sleep 5; done; return 1; }
say() { echo "$(date "+%F %T") [integ] $*" >> $LOG; }

say "RUN 开始 full-${TS}（$(cat $I/vllm-dope/COMMIT 2>/dev/null)；$(cat $D/site/VERSIONS 2>/dev/null | tr '\n' ' ')；CmaFree $(cma) kB）"
dma_bad && { say "RUN 停：内核 DMA 报错，不上板"; say "DONE full-$TS"; exit 0; }
[ -d "$MODEL" ] || { say "RUN 停：没有检查点 $MODEL"; say "DONE full-$TS"; exit 0; }
# ⓪ W8A8 线性预填件的诊断（B 路第 3 轮 split 的 3 处不逐位，几十秒）：整宽全部列对 CPU 参照，报错在哪几行、哪个核的列块
mkdir -p $OUT/diag
( . $Q/activate.sh; export PYTHONPATH=$D/site; cd $OUT/diag
  DOPEADAPTER_BOARD_WINDOW=yes timeout 1200 python $I/diag_w8.py $OUT/diag > $OUT/diag/diag.log 2>&1; echo "exit $?" >> $OUT/diag/diag.log )
say "RUN diag_w8 结束：$(tail -1 $OUT/diag/diag.log)；$(grep -c "'ref_same': False" $OUT/diag/diag.log) 处对 CPU 参照不逐位；CmaFree $(cma) kB"
dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE full-$TS"; exit 0; }
# ① A 路第二轮并进来的板上 A/B（几十秒）：W8A8 解码件按槽排（moe_*_w8_*）对按路由排（moe_*_w8t_*），用例由 deploy 时 board_ab_a.py prep 备在 $D/ab
if [ -s $D/ab/prep.log ] && [ "${SKIP_AB:-0}" != 1 ]; then
  ( . $Q/activate.sh; export PYTHONPATH=$D/site; cd $Q/perf/A
    DOPEADAPTER_BOARD_WINDOW=yes timeout 1800 python board_ab_a.py run --out $D/ab --board 0 --board-lock external --repeat 5 > $D/ab/run.log 2>&1; echo "exit $?" >> $D/ab/run.log )
  say "RUN ab 结束（板上 A/B，$D/ab/run.log）：$(tail -1 $D/ab/run.log)；CmaFree $(cma) kB"
  dma_bad && { say "RUN 停：内核 DMA 报错"; say "DONE full-$TS"; exit 0; }
else
  say "没有板上 A/B 的用例（$D/ab/prep.log），跳过 A/B"
fi
memok || { say "RUN 停：主机可用内存 10 分钟都不到 $((${NEED:-24000000}/1000000)) GB"; say "DONE full-$TS"; exit 0; }

(
  . $Q/activate.sh
  export PYTHONPATH=$D/site:$I/vllm-dope:$Q/probe
  export VLLM_ENGINE_READY_TIMEOUT_S=14400
  export PROBE_BOARD=0 PROBE_BOARD_LOCK=external PROBE_JOURNAL=$OUT/journal
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host PROBE_DIGEST=off
  export VLLM_DOPE_MOE_W8A8=1 DOPE_FP8_LAYOUT=kmj VLLM_DOPE_TP_MOE_NATIVE=decode,prefill
  cd $I/vllm-dope
  { echo "MODEL=$MODEL"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_FP8|PYTHONPATH)" | sort; cat $I/vllm-dope/COMMIT; cat $D/site/VERSIONS
    python -c "import dopekern, torch_dope, torch_dope.native_fp8, torch_dope.native_moe as m, flag_gems; print(dopekern.__file__, getattr(dopekern, '__version__', '?')); print(torch_dope.__file__, m.__file__); print(flag_gems.__file__)" 2>&1 | grep -v Warn; } > $OUT/run.txt
  grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
  DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-10800} python $I/drive_integ.py --model $MODEL --out $OUT/run.json --mode strict \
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
say "DONE full-$TS"
