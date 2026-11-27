#!/bin/bash
# P 路假后端：397B FP8 缩小版（e16、词表 16k、假权重）TP16 多请求预填可复现性。fake.sh <名字> [K=V ...]
V=$HOME/workspace/vllm-397b; P=$V/perf/P; WT=$V/wt/perfP
NAME=$1; shift; OUT=$P/runs/$NAME; mkdir -p $OUT
while pgrep -f "python .*[d]rive_(ext|P|I2|g)" >/dev/null || [ $(free -g | awk "/Mem:/{print \$7}") -lt ${NEEDG:-20} ]; do sleep 30; done
( . $V/activate.sh
  export PYTHONPATH=$V/perf/I2/site:$V/perf/C/FlagGems/src:$WT:$V/probe
  export PROBE_DUMMY=1 PROBE_MOE=route_b PROBE_DIGEST=on VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe
  export "$@"
  cd $WT
  { git log --oneline -1; git diff --stat | tail -1; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_|P_|PYTHONPATH)" | sort; } > $OUT/run.txt
  timeout ${TIMEOUT:-5400} python $P/drive_P.py --model ${MODEL:-$V/runs/tp-fp8/model-fp8-e16-v16k} --out $OUT/run.json --mode strict \
    --pool-mib ${POOL:-6144} --kv-mib 64 --max-model-len 512 --max-num-seqs 8 --short 0 --batches ${BATCHES:-1,2,4,8} --decode-tokens ${DTOK:-5} > $OUT/run.log 2>&1
  echo "exit $?" >> $OUT/run.log )
echo "$(date +%T) $NAME $(tail -1 $OUT/run.log)" >> $P/fake.txt
