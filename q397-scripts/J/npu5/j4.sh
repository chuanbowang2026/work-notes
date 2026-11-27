#!/bin/bash
# J 路第 4 轮（integ3+R：vllm-dope perf/I3 tremble_perf_integ3、site = R 的 i3/site dopekern c3a2550；paused 提交）：
# 层程序从 R r3 整模型导出（steps-full-1126-1256）出、宽指令闸 1.05（去掉合成反而慢的路由段），批 1/2/4（LPF）。
# ① L4 不带 / 带 各跑各批摘要逐位比；② L4 各批计时（同一轮不带 / 带）；③ 逐位才上整模型带层程序，对 R r3（不带）比 token 与 token/s。
. $HOME/workspace/qwen397b/perf/I3/common.sh
J=$Q/perf/J; I3D=$D; D=/data/ssd1t/tremble-qwen397b/perf/R/i3; DJ=/data/ssd1t/tremble-qwen397b/perf/J
LPF=${LPF:-$DJ/lp-full-w}
say() { echo "$(date "+%F %T") [J] $*" >> $LOG; }
env_common() {
  . $Q/activate.sh
  export PYTHONPATH=$D/site:$I/vllm-dope:$Q/probe TRITON_CACHE_DIR=$I3D/triton-cache
  export VLLM_ENGINE_READY_TIMEOUT_S=14400 PROBE_BOARD=0 PROBE_BOARD_LOCK=external
  export PROBE_MOE=route_b PROBE_GRAPH=decode PROBE_EMBED=host VLLM_DOPE_TP_MOE_NATIVE=decode,prefill VLLM_DOPE_MOE_W8A8=1
  export PROBE_PLACEMENT=tp:16 PROBE_TP_SPLIT=mlp,o_proj,attn,lm_head,gdn,moe
}
TS=$(date +%m%d-%H%M); R=$J/runs/j4-$TS; mkdir -p $R
say "RUN 开始 j4-$TS（$(head -1 $D/site/VERSIONS)；层程序 $LPF $(python3 -c "import json;print(len(json.load(open('$LPF/MANIFEST.json'))['programs']))") 份；CmaFree $(cma) kB）"
grep -q "+gc3a2550" <(ls $D/site) || { say "RUN 停：$D/site 的 dopekern 不是 c3a2550"; say "DONE j4-$TS"; exit 0; }
gate || { say "DONE j4-$TS"; exit 0; }
dev() { say "  设备 $1：$(python3 $J/jobsb.py $R/$1/journal/mm $2 2>&1 | tail -1)"; }
oneb $R l4-nolp-dig
oneb $R l4-lp-dig G_LAYER_PROGRAMS=$LPF
OKLP=0; python3 $I/cmpP.py $R/l4-nolp-dig $R/l4-lp-dig > $R/lp-cmp.txt 2>&1 && OKLP=1
say "对拍 L4 带 J 层程序（整模型导出出的）对 不带：$(cat $R/lp-cmp.txt | tr "\n" " ")；$(grep -h "换上" $R/l4-lp-dig/lp-lines.txt | grep -o "换上 [0-9]* 处" | tr "\n" " ")"
gate || { say "DONE j4-$TS"; exit 0; }
DTOK=32 oneb $R l4-nolp-perf PROBE_DIGEST=off; dev l4-nolp-perf
DTOK=32 oneb $R l4-lp-perf PROBE_DIGEST=off G_LAYER_PROGRAMS=$LPF; dev l4-lp-perf
[ "$OKLP" = 1 ] || [ "${FORCE_FULL:-0}" = 1 ] || { say "L4 不逐位，不上整模型"; say "DONE j4-$TS"; exit 0; }
gate || { say "DONE j4-$TS"; exit 0; }
full $R/full G_LAYER_PROGRAMS=$LPF || { say "DONE j4-$TS"; exit 0; }
say "对拍 整模型 带 J 层程序 对 R r3（不带，token）：$(python3 $I/cmpfull.py /data/ssd1t/tremble-qwen397b/perf/R/i3/runs/r3-1126-1256/full/run.json $R/full/run.json 2>&1 | tr "\n" " ")；$(grep -h "换上" $R/full/lp-lines.txt | grep -o "换上 [0-9]* 处" | tr "\n" " ")"
say "DONE j4-$TS"
