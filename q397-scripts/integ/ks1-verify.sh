#!/bin/bash
# ks1-vm 上集成版的主机侧验证（假后端，不碰板）：① 397B FP8 缩小版单芯粒与 TP16 逐位对拍（W8A8 MoE + kmj 线性；再 W8A8 线性那档）
# ② vllm-dope 主机测试（-n 2）。私有目录 perf/integ：site（dopekern 轮子、torch_dope、flag_gems 覆盖），代码 wt/perfinteg，FlagGems 用 perf/C/FlagGems/src。
V=$HOME/workspace/vllm-397b; P=$V/perf/integ; WT=$V/wt/perfinteg
cd $V
waitmem() { while pgrep -f "python .*[d]rive_ext" >/dev/null || [ $(free -g | awk '/Mem:/{print $7}') -lt ${1:-24} ]; do sleep 20; done; }
probe() { # probe <名字> <颗数> <DOPE_FP8_LAYOUT>
  NAME=$1 CH=$2 LAY=$3; OUT=$P/runs/$NAME; mkdir -p $OUT; waitmem 24
  ( . $V/activate.sh
    export PYTHONPATH=$P/site:$V/perf/C/FlagGems/src:$WT:$V/probe
    export PROBE_MOE=route_b VLLM_DOPE_MOE_W8A8=1 DOPE_FP8_LAYOUT=$LAY
    if [ "$CH" != 1 ]; then export PROBE_PLACEMENT=tp:$CH PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe; else unset PROBE_PLACEMENT PROBE_TP_SPLIT; fi
    cd $WT
    { echo "CHIPS=$CH LAYOUT=$LAY $(git log --oneline -1)"; env | grep -E "^(PROBE_|VLLM_DOPE_|DOPE_FP8|PYTHONPATH)" | sort; } > $OUT/run.txt
    timeout 3600 python $V/probe/drive_ext_tp16.py --model $V/runs/tp-fp8/model-fp8-e16-v16k --out $OUT/strict.json --mode strict \
      --pool-mib 6144 --kv-mib 64 --max-model-len 512 --max-tokens ${MAX_TOKENS:-3} --engine-arg language_model_only=true > $OUT/strict.log 2>&1
    echo "exit $?" >> $OUT/strict.log )
  echo "$NAME $CH $LAY $(grep -h '^{"ok' $OUT/strict.log | cut -c1-300) $(tail -1 $OUT/strict.log)" >> $P/verify.txt
}
date >> $P/verify.txt
probe kmj-single 1 kmj
probe kmj-tp16 16 kmj
probe w8-single 1 w8
probe w8-tp16 16 w8
echo "PROBES_DONE $(date)" >> $P/verify.txt
waitmem 20
( . $V/activate.sh; export PYTHONPATH=$P/site:$V/perf/C/FlagGems/src:$WT; cd $WT
  timeout 14400 python -m pytest -n 2 -q -p no:cacheprovider tests/test_tensor_parallel*.py tests/test_tp_*.py tests/test_dummy_weights.py \
    tests/test_gemma_norm.py tests/test_slot_mapping.py tests/test_model_runner.py tests/test_parallel_plan.py > $P/pytest.log 2>&1
  echo "exit $?" >> $P/pytest.log )
echo "PYTEST_DONE $(tail -2 $P/pytest.log | head -1) $(date)" >> $P/verify.txt
