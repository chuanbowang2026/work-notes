#!/bin/bash
# E 路：probe_full.sh 的副本（输出放 perf/E/runs，代码 perf/E/vllm-dope，私有 site 排最前）。用法：probe_E.sh <输出名> [drive_full 参数...]
. ~/workspace/qwen397b/activate.sh
NAME=${1:?输出子目录名}; shift
OUT=~/workspace/qwen397b/perf/E/runs/$NAME; mkdir -p $OUT
WT=${WT:-$HOME/workspace/qwen397b/perf/E/vllm-dope}
PRIV=/data/ssd1t/tremble-qwen397b/perf/E/site
export PYTHONPATH=$PRIV:$WT:$HOME/workspace/qwen397b/probe
export PROBE_HOOKS_SITE=$HOME/workspace/qwen397b/probe/hooks/sitecustomize.py
export VLLM_ENGINE_READY_TIMEOUT_S=14400
export PROBE_BOARD=0 PROBE_BOARD_LOCK=${PROBE_BOARD_LOCK:-external} PROBE_JOURNAL=$OUT/journal
cd $WT
MODEL=${MODEL:?MODEL}
{ echo "WT=$WT MODEL=$MODEL PLACEMENT=$PROBE_PLACEMENT SPLIT=$PROBE_TP_SPLIT MOE=$PROBE_MOE GRAPH=$PROBE_GRAPH DIGEST=$PROBE_DIGEST MODE=${MODE:-strict} FP8_LAYOUT=${DOPE_FP8_LAYOUT:-} TP_ROUTER=${VLLM_DOPE_TP_ROUTER:-} MOE_W8A8=${VLLM_DOPE_MOE_W8A8:-}";
  echo "pool=${POOL_MIB:-29858} kv=${KV_MIB:-256} mml=${MML:-2048} max_tokens=${MAX_TOKENS:-48}"; cat $WT/COMMIT 2>/dev/null;
  python -c "import dopekern, torch_dope.native_fp8 as n; print(dopekern.__version__ if hasattr(dopekern,'__version__') else dopekern.__file__, n.__file__)" 2>&1; } > $OUT/run.txt
grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-before.txt
DOPEADAPTER_BOARD_WINDOW=yes timeout ${TIMEOUT:-3600} python ~/workspace/qwen397b/probe/drive_full.py --model $MODEL \
  --out $OUT/run.json --mode ${MODE:-strict} --pool-mib ${POOL_MIB:-29858} --kv-mib ${KV_MIB:-256} --max-model-len ${MML:-2048} \
  --max-tokens ${MAX_TOKENS:-48} "$@" > $OUT/run.log 2>&1
echo "exit $?" >> $OUT/run.log
grep -E "CmaFree|MemAvailable" /proc/meminfo > $OUT/mem-after.txt
journalctl -k --since "-1h" 2>/dev/null | grep -E "transfer interrupted|Failed to allocate DMA" > $OUT/kernel-dma.txt
