#!/bin/bash
# 集成版在 npu5 上就位（deploy_integ.sh 传完文件后在 npu5 上跑一次；不碰板）：
#   $D/site：dopekern 轮子（uv --target）、torch_dope（venv 那份拷一份，换集成分支改的 4 个文件）、flag_gems（venv 那份拷一份，换 f1d43158 改的 2 个文件）
#   $I/vllm-dope：vllm-dope tremble_perf_integ 的代码包；$I/run-integ.sh、$I/drive_integ.py、$I/kernels-ab.txt（A 路第二轮的板上 A/B 件表）
# 用法：stage-integ.sh <dopekern 轮子文件名> <vllm-dope 提交说明>
set -e
Q=$HOME/workspace/qwen397b; I=$Q/perf/integ; D=/data/ssd1t/tremble-qwen397b/perf/integ
WHL=$1; VD_COMMIT=$2
PY=$Q/.venv/bin/python
cd $D
SP=$($PY -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
# venv 里 torch_dope 的基线：集成分支只改 native_moe/dopekern/native_linear、新加 native_fp8；前两个要是 ff520fe 那份才换（native_linear 各机本有补丁，照 D 路直接换）
echo "venv torch_dope："; md5sum $SP/torch_dope/native_moe.py $SP/torch_dope/dopekern.py $SP/torch_dope/native_linear.py
echo "venv flag_gems："; md5sum $SP/flag_gems/ops/copy.py $SP/flag_gems/runtime/backend/_dope/device_params.py
OK_TD="e56ee640fbc14ca55094c5633eced18a bb982e53215d2e9072c55554c0627bc1"
OK_FG="0d5e4460b537c16dd2bc1642b159c8a2 330e2b8bbb496777881b89dcd30aa010"
GOT_TD="$(md5sum $SP/torch_dope/native_moe.py $SP/torch_dope/dopekern.py | awk '{print $1}' | tr '\n' ' ' | sed 's/ $//')"
GOT_FG="$(md5sum $SP/flag_gems/ops/copy.py $SP/flag_gems/runtime/backend/_dope/device_params.py | awk '{print $1}' | tr '\n' ' ' | sed 's/ $//')"
[ "$GOT_TD" = "$OK_TD" ] || echo "注意：venv 的 torch_dope 不是 ff520fe 那份（${GOT_TD}），照样换上集成分支的 4 个文件，上板前人工核一下"
[ "$GOT_FG" = "$OK_FG" ] || echo "注意：venv 的 flag_gems 两个文件不是 f1658424 那份（${GOT_FG}），照样换上 f1d43158 的"

mkdir -p site
export UV_CACHE_DIR=$Q/.cache/uv UV_LINK_MODE=copy
~/.local/bin/uv pip install -q --no-deps --reinstall --python $PY --target site $WHL
[ -e site/torch_dope ] && mv site/torch_dope site/torch_dope.prev.$$
cp -r $SP/torch_dope site/torch_dope
tar xzf td-integ.tgz -C site/torch_dope
[ -e site/flag_gems ] && mv site/flag_gems site/flag_gems.prev.$$
cp -r $SP/flag_gems site/flag_gems
cp fg/copy.py site/flag_gems/ops/copy.py
cp fg/device_params.py site/flag_gems/runtime/backend/_dope/device_params.py
find site/torch_dope site/flag_gems -name __pycache__ -prune -exec rm -r {} +
{ echo "dopekern $WHL"; echo "torch-dope tremble_perf_integ 9ea6d39（venv 的 torch_dope 换 native_moe/native_fp8/dopekern/native_linear）";
  echo "FlagGems-tpc tremble_perfC f1d43158（venv 的 flag_gems 换 ops/copy.py、_dope/device_params.py）"; } > site/VERSIONS

mkdir -p $I/runs
if [ -e $I/vllm-dope ]; then mv $I/vllm-dope $I/vllm-dope.prev.$$; fi
mkdir $I/vllm-dope && tar xzf vd-integ.tgz -C $I/vllm-dope && echo "$VD_COMMIT" > $I/vllm-dope/COMMIT
cp run-integ.sh drive_integ.py kernels-ab.txt diag_w8.py $I/ && chmod +x $I/run-integ.sh
[ -s $Q/perf/A/board_ab_a.py ] || echo "注意：没有 $Q/perf/A/board_ab_a.py，板上 A/B 会跳过"
cd $I/vllm-dope
PYTHONPATH=$D/site:$I/vllm-dope $PY -c "
import dopekern, torch_dope.native_fp8 as f, torch_dope.native_moe as m, flag_gems as c, vllm_dope.tp_moe as t, vllm_dope.tp_moe_block
print('dopekern', getattr(dopekern, '__version__', dopekern.__file__)); print('native_fp8', f.__file__, sorted(f.LAYOUTS))
print('native_moe w8 档', getattr(m, 'TP_ROWS_W8', None)); print('flag_gems', c.__file__); print('tp_moe', t.__file__, 'decode_blocks' in dir(t))
" 2>&1 | grep -v -i warn
cat $D/site/VERSIONS $I/vllm-dope/COMMIT
echo STAGED
