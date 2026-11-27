#!/bin/bash
# integ4 在 npu5 上的部署（不上板）：site = H 路 site-h2 的拷贝（dopekern gb64f61a = integ4 的 kernel，torch-dope native_fp8 = integ4 52a9780）；
# triton 缓存拷 H 的；代码解到 $D/vllm-dope。用法（npu5）：bash deploy.sh <上传目录>
set -e
U=$1
Q=$HOME/workspace/qwen397b; D=/data/ssd1t/tremble-qwen397b/perf/I4
. $Q/activate.sh
mkdir -p $D/runs
if [ ! -d $D/site ]; then
  cp -a /data/ssd1t/tremble-qwen397b/perf/H/site-h2 $D/site.new
  ls $D/site.new && mv $D/site.new $D/site
  { echo "dopekern dopekern-0.1.0+gb64f61a（kernel 同 integ4 a4ff7e0 = H2 b64f61a〔R_i3 c3a2550 + 窄 FP8 线性件〕+ J_i3 lp.multigraph（只动 tools/layerprog））"
    echo "torch-dope tremble_perf_integ4 52a9780（integ3 4bf0233 + H2 native_fp8 8335de3、52a9780）"
    sed -n 3,9p /data/ssd1t/tremble-qwen397b/perf/H/site-h2/VERSIONS; } > $D/site/VERSIONS
fi
[ -d $D/triton-cache ] || cp -a /data/ssd1t/tremble-qwen397b/perf/H/triton-cache-h2 $D/triton-cache
mkdir -p $D/vllm-dope.new && tar -xzf $U/vd-I4.tgz -C $D/vllm-dope.new && cp $U/COMMIT $D/vllm-dope.new/COMMIT
ls $D/vllm-dope.new/vllm_dope > /dev/null
if [ -d $D/vllm-dope ]; then ls -d $D/vllm-dope.old 2>/dev/null && rm -r /data/ssd1t/tremble-qwen397b/perf/I4/vllm-dope.old; mv $D/vllm-dope $D/vllm-dope.old; fi
mv $D/vllm-dope.new $D/vllm-dope
cp $U/common.sh $U/r*.sh $D/; chmod +x $D/r*.sh
cd $D/vllm-dope && PYTHONPATH=$D/site:$D/vllm-dope python -c "import dopekern, torch_dope.native_fp8 as f8, vllm_dope.mtp as m, vllm_dope.tp_moe_block as tb; from tools import full_stack_driver as f; print(dopekern.__file__, hasattr(m, '_selector'), hasattr(f, 'add_paused'))" 2>&1 | grep -v -i warn
md5sum $D/site/torch_dope/native_fp8.py
cat $D/site/VERSIONS; cat $D/vllm-dope/COMMIT
