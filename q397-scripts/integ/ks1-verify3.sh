#!/bin/bash
# 查单芯粒摘要与合并前基线（runs/probe-tp16/tpfp8-single-r2）不同出自哪一路：C 路分支单独跑单芯粒（site 照用集成版的；单芯粒不走 W8A8、kmj 与 FlagGems 逐位）
V=$HOME/workspace/vllm-397b; P=$V/perf/integ
cd $V
waitmem() { while pgrep -f "python .*[d]rive_ext" >/dev/null || [ $(free -g | awk '/Mem:/{print $7}') -lt ${1:-24} ]; do sleep 20; done; }
probe() { # probe <名字> <颗数> <DOPE_FP8_LAYOUT>
  NAME=$1 CH=$2 LAY=$3; WT=$V/wt/${WTN:-perfinteg}; OUT=$P/runs/$NAME; mkdir -p $OUT; waitmem 24
  ( . $V/activate.sh
    export PYTHONPATH=$P/site:$V/perf/C/FlagGems/src:$WT:$V/probe
    export PROBE_MOE=route_b VLLM_DOPE_MOE_W8A8=${MOE_W8A8:-1} DOPE_FP8_LAYOUT=$LAY
    if [ "$CH" != 1 ]; then export PROBE_PLACEMENT=tp:$CH PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; else unset PROBE_PLACEMENT PROBE_TP_SPLIT; fi
    cd $WT
    { echo "CHIPS=$CH LAYOUT=$LAY MOE_W8A8=${MOE_W8A8:-1} $(git log --oneline -1)"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_FP8|PYTHONPATH)" | sort; } > $OUT/run.txt
    timeout 3600 python $V/probe/drive_ext_tp16.py --model $V/runs/tp-fp8/model-fp8-e16-v16k --out $OUT/strict.json --mode strict \
      --pool-mib 6144 --kv-mib 64 --max-model-len 512 --max-tokens ${MAX_TOKENS:-3} --engine-arg language_model_only=true > $OUT/strict.log 2>&1
    echo "exit $?" >> $OUT/strict.log )
  echo "$NAME $CH $LAY $(grep -h '^{"ok' $OUT/strict.log | cut -c1-300) $(tail -1 $OUT/strict.log)" >> $P/verify.txt
}

MOE_W8A8=0 WTN=perfC probe perfC-single 1 kmj
MOE_W8A8=0 WTN=perfD probe perfD-single 1 flaggems
echo "PROBES3_DONE $(date)" >> $P/verify.txt
