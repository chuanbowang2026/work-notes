#!/bin/bash
# ks1-verify.sh 之后的对照轮：等第一轮四个探针跑完，再跑 MoE 不开 W8A8 的单芯粒与 TP16（与 pytest 并行，按主机可用内存等）
V=$HOME/workspace/vllm-397b; P=$V/perf/integ; WT=$V/wt/perfinteg
cd $V
waitmem() { while pgrep -f "python .*[d]rive_ext" >/dev/null || [ $(free -g | awk '/Mem:/{print $7}') -lt ${1:-24} ]; do sleep 20; done; }
probe() { # probe <名字> <颗数> <DOPE_FP8_LAYOUT>
  NAME=$1 CH=$2 LAY=$3; OUT=$P/runs/$NAME; mkdir -p $OUT; waitmem 24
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

until grep -q PROBES_DONE $P/verify.txt; do sleep 30; done
# 对照：MoE 不开 W8A8（单芯粒的 MoE 本来就不走 W8A8 件，只有切开的专家走），看 B、C、D 合进来之后单芯粒与 TP16 逐位
export MOE_W8A8=0
probe nomoew8-kmj-single 1 kmj
probe nomoew8-kmj-tp16 16 kmj
echo "PROBES2_DONE $(date)" >> $P/verify.txt
