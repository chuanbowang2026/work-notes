#!/bin/bash
# 集成版 vllm-dope 主机测试（真链：DOPE_TOOLCHAIN_DIR、VLLM_DOPE_REQUIRE_CHAIN=1，同 runs/full397b/env.sh），-n 2；跑前等可用内存 ≥ 20 GB
V=$HOME/workspace/vllm-397b; P=$V/perf/integ; WT=$V/wt/perfinteg
while [ $(free -g | awk '/Mem:/{print $7}') -lt 20 ]; do sleep 30; done
. $V/activate.sh; cd $WT
export PYTHONPATH=$P/site:$V/perf/C/FlagGems/src:$WT
export DOPE_TOOLCHAIN_DIR=$V/.venv/lib/python3.12/site-packages/triton_dope/_bin VLLM_DOPE_REQUIRE_CHAIN=1
export VLLM_DOPE_REAL_CKPT=$V/ckpt/Qwen3.5-397B-A17B-FP8
free -g | sed -n 2p > $P/pytest.log
timeout 14400 python -m pytest -n 2 -q -p no:cacheprovider tests/test_tensor_parallel*.py tests/test_tp_*.py tests/test_dummy_weights.py \
  tests/test_gemma_norm.py tests/test_slot_mapping.py tests/test_model_runner.py tests/test_parallel_plan.py >> $P/pytest.log 2>&1
echo "exit $?" >> $P/pytest.log
