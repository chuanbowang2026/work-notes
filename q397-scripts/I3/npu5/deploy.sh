#!/bin/bash
# integ3 在 npu5 上的部署（不上板）：site = I2 的 site + dopekern b0da236（integ3）+ torch-dope native_gdn（integ3 4bf0233）；代码解到 perf/I3/vllm-dope。
# 用法（npu5 上）：bash deploy.sh <上传目录>
set -e
U=$1
Q=$HOME/workspace/qwen397b; I=$Q/perf/I3; D=/data/ssd1t/tremble-qwen397b/perf/I3
. $Q/activate.sh
mkdir -p $D $I
if [ ! -d $D/site ]; then
  cp -a /data/ssd1t/tremble-qwen397b/perf/I2/site $D/site
  rm -r $D/site/dopekern $D/site/dopekern-0.1.0+gbaafd2d.dist-info
  python -m zipfile -e $U/dopekern-0.1.0+gb0da236-py3-none-manylinux_2_34_x86_64.whl $D/whl
  mv $D/whl/dopekern $D/whl/dopekern-0.1.0+gb0da236.dist-info $D/site/ && rmdir $D/whl
  cp $U/native_gdn.py $D/site/torch_dope/native_gdn.py
  { echo "dopekern dopekern-0.1.0+gb0da236（tremble_perf_integ3 = integ2 baafd2d + J 生成器（含 L 补种子）+ M gdn 验证一步两件）"
    echo "torch-dope tremble_perf_integ3 4bf0233（integ2 5a8eaf6 + M native_gdn conv_spec/rec_spec）；其余同 I2"
    sed -n 3,9p /data/ssd1t/tremble-qwen397b/perf/I2/site/VERSIONS; } > $D/site/VERSIONS
fi
[ -d $D/triton-cache ] || cp -a /data/ssd1t/tremble-qwen397b/perf/I2/triton-cache $D/triton-cache
rm -rf $I/vllm-dope.new && mkdir -p $I/vllm-dope.new && tar -xzf $U/vd-I3.tgz -C $I/vllm-dope.new && cp $U/COMMIT $I/vllm-dope.new/COMMIT
if [ -d $I/vllm-dope ]; then rm -rf $I/vllm-dope.old; mv $I/vllm-dope $I/vllm-dope.old; fi
mv $I/vllm-dope.new $I/vllm-dope
cp $U/drive_P.py $U/drive_M.py $U/cmpP.py $U/cmpfull.py $U/cmp_M.py $U/sumb.py $U/common.sh $I/ 
for f in $U/r*.sh $U/m*.sh; do [ -f "$f" ] && cp "$f" $I/; done; chmod +x $I/*.sh
cd $I/vllm-dope && PYTHONPATH=$D/site:$I/vllm-dope python -c "import dopekern, torch_dope.dopekern as tk, torch_dope.native_gdn as g, vllm_dope.mtp, vllm_dope.runner.host_inputs; from tools import full_stack_driver as f; print(dopekern.__file__, tk.arity('gdn_rec_sp_hv4_hk1'), hasattr(g, 'rec_spec'), hasattr(f, 'add_paused'))" 2>&1 | grep -v -i warn
cat $D/site/VERSIONS; cat $I/vllm-dope/COMMIT
