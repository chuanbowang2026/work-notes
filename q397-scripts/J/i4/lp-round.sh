#!/bin/bash
# J 路 integ4 层程序一轮（本机跑；上板部分只经 npu5 的 jloop.sh → board-hold.sh 排队，不自己拿锁）：
#   ./lp-round.sh export            上板导出（jexp.sh：整模型不带层程序 + G_LAYER_STEPS），等跑完
#   ./lp-round.sh gen <导出目录>     从 npu5 拉导出（<导出目录>/rank0）与 integ4 的 triton 缓存 ⇒ 录图 ⇒ lp.multigraph 出批 1/2/4 ⇒ $W/lp-full
#   ./lp-round.sh subset <图号,..>  从 lp-full 挑几张图另写 lp-g<图号>（随 push 一起传；验证里某档带了反而慢就换它）
#   ./lp-round.sh push              层程序目录与上板脚本传到 npu5 $JD
#   ./lp-round.sh verify            上板验证（jver.sh：L4 逐位、L4 计时、整模型带层程序、MTP），等跑完、打印结果
#   ./lp-round.sh all [导出目录]     没给导出目录就先 export；然后 gen、push、verify 一轮做完
#   ./lp-round.sh graphs <导出目录>  列导出里各张图的号（lp.steps 的图号 = 行首数）与档位（MTP 那份导出挑验证步的图号给 GRAPHS）
# 环境：LPNAME（verify 用哪份目录，缺省 lp-full，可给 lp-g16-15-13）、GRAPHS（缺省 16,15,13 = 批 1/2/4）、LAYERS（0,1,2,3,-1）、MAXW（1.05）、JOBS（4）、TAG（本轮名，缺省日期）
set -u
Q=/Users/tremblewang/Code/work/vllm/.q397; G=$Q/tc/dopekern-J4; HERE=$Q/J/i4
TAG=${TAG:-$(date +%m%d)}; W=$HERE/lp-$TAG
JD=/data/ssd1t/tremble-qwen397b/perf/J/i4; I4D=/data/ssd1t/tremble-qwen397b/perf/I4
SSH=(ssh -o BatchMode=yes -o PreferredAuthentications=publickey -o ControlPath=$Q/ssh-%r@%h-%p -o ControlMaster=auto -o ControlPersist=15m tremble@192.168.11.16)
SCP=(scp -q -o BatchMode=yes -o PreferredAuthentications=publickey -o ControlPath=$Q/ssh-%r@%h-%p)
say() { echo "$(date "+%F %T") $*"; }
# 等 npu5 上一个运行目录跑完（ALLDONE）或闸停（STOPPED）；每 5 分钟看一次（sshd 罚封，别勤）
waitdone() { while true; do
    st=$("${SSH[@]}" "[ -e $1/ALLDONE ] && echo done; [ -e $I4D/STOPPED ] && echo stopped; pgrep -f \"[j]loop.sh\" >/dev/null || echo noloop" 2>/dev/null)
    case "$st" in *done*) return 0;; *stopped*) say "npu5 闸停（$I4D/STOPPED），不再排队"; return 1;; *noloop*) say "jloop 已退出但没跑完：看 npu5 board-hold.log"; return 1;; esac
    sleep 300; done; }
export_round() {
  R=$JD/runs/exp-$TAG-$(date +%H%M)
  "${SSH[@]}" "mkdir -p $JD/runs && cd $JD && (RDIR=$R setsid nohup ./jloop.sh $JD/jexp.sh >/dev/null 2>&1 </dev/null &)"
  say "导出轮排队：$R"; waitdone $R || exit 1; echo $R/full/steps > $HERE/last-export; say "导出好了：$R/full/steps"; }
gen() {
  EXP=${1:-$(cat $HERE/last-export)}
  mkdir -p $W/steps $W/triton-cache
  [ -s $W/steps/rank0/index.json ] || "${SSH[@]}" "cd $EXP && tar czf - rank0" | tar xzf - -C $W/steps
  [ -n "$(ls $W/triton-cache)" ] || "${SSH[@]}" "cd $I4D/triton-cache && tar czf - ." | tar xzf - -C $W/triton-cache
  export LP_SEED_GEN=shake256-bf16-f8 DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked
  export DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
  PY=$Q/venv/bin/python
  [ -x $G/tools/layerprog/rs/target/release/lptool ] || { say "缺 lptool：$G/tools/layerprog/rs/target/release/lptool"; exit 1; }
  cd $G/tools/layerprog
  if [ ! -d $W/run/index ]; then
    $PY -m lp.steps $W/steps/rank0 --out $W/run --graph all --triton-cache $W/triton-cache --unbound-zero || { say "录图转换失败"; exit 1; }
    $PY - "$W" "$Q/I4/dopekern/target/dopekern/artifacts" <<'PYEOF' || { say "对照表失败"; exit 1; }
import pathlib, sys
from lp import cvxmap
W = pathlib.Path(sys.argv[1]); run = W / "run"
tri = cvxmap.Index.load(run / "index")
dk = cvxmap.index_dopekern(pathlib.Path(sys.argv[2]), W / "dk-index")
cvxmap.Index.merge([tri, dk]).save(run / "index")
print("triton", len(tri.sources), "dopekern", len(dk.sources))
PYEOF
  fi
  say "出包、门禁（图 ${GRAPHS:-16,15,13}）"
  nice -n 5 $PY -m lp.multigraph $W/run $W/work $W/lp-full --jobs ${JOBS:-4} --graphs ${GRAPHS:-16,15,13} --layers ${LAYERS:-0,1,2,3,-1} \
    --last-graphs ${LAST:-${GRAPHS:-16,15,13}} --split --max-wide ${MAXW:-1.05} > $W/lp.log 2>&1 || { say "lp.multigraph 失败：$W/lp.log"; tail -5 $W/lp.log; exit 1; }
  grep -E "放行份数|写成|拆段|出包用时|门禁用时" $W/lp.log; }
# subset <图号,...>：从 $W/lp-full 原样挑这几张图的清单项另写 $W/lp-g<图号>（件逐字节相同；验证轮里某几档带了反而慢就用它）
subset() { python3 - "$W/lp-full" "$W/lp-g${1//,/-}" "$1" <<'PYEOF'
import copy, json, os, shutil, sys
src, out, gs = sys.argv[1], sys.argv[2], {int(x) for x in sys.argv[3].split(",")}
m = json.load(open(f"{src}/MANIFEST.json")); mm = copy.deepcopy(m)
mm["programs"] = [p for p in m["programs"] if p["graph"] in gs]
for p in mm["programs"]:
    for k in ("abi", "elf0", "elf1", "bind"):
        dst = f"{out}/{p[k]['file']}"; os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.path.exists(dst) or shutil.copy2(f"{src}/{p[k]['file']}", dst)
json.dump(mm, open(f"{out}/MANIFEST.json", "w"), ensure_ascii=False, indent=1)
print(out, len(mm["programs"]), "份")
PYEOF
}
push() {
  [ -s $W/lp-full/MANIFEST.json ] || { say "没有 $W/lp-full"; exit 1; }
  (cd $W && COPYFILE_DISABLE=1 tar czf lp-full.tgz lp-full lp-g*)
  "${SSH[@]}" "mkdir -p $JD/lp-$TAG"
  "${SCP[@]}" $W/lp-full.tgz tremble@192.168.11.16:$JD/lp-$TAG/
  "${SCP[@]}" -p $HERE/npu5/jcommon.sh $HERE/npu5/jexp.sh $HERE/npu5/jver.sh $HERE/npu5/jloop.sh $HERE/npu5/jobsb.py tremble@192.168.11.16:$JD/
  "${SSH[@]}" "cd $JD/lp-$TAG && tar xzf lp-full.tgz 2>/dev/null; python3 -c \"import json;print(len(json.load(open('lp-full/MANIFEST.json'))['programs']), '份')\"; chmod +x $JD/*.sh"; }
verify() {
  R=$JD/runs/ver-$TAG-$(date +%H%M)
  "${SSH[@]}" "cd $JD && (RDIR=$R LP=$JD/lp-$TAG/${LPNAME:-lp-full} setsid nohup ./jloop.sh $JD/jver.sh >/dev/null 2>&1 </dev/null &)"
  say "验证轮排队：$R"; waitdone $R
  "${SSH[@]}" "grep '\[J\]' ~/workspace/qwen397b/board-hold.log | sed -n '/$(basename $R)/,\$p' | grep -E '对拍|设备|batch|short|结束|停' | cut -c1-400"; }
case ${1:-} in
  export) "${SSH[@]}" "mkdir -p $JD"; "${SCP[@]}" -p $HERE/npu5/jcommon.sh $HERE/npu5/jexp.sh $HERE/npu5/jloop.sh $HERE/npu5/jobsb.py tremble@192.168.11.16:$JD/; export_round;;
  gen) gen "${2:-}";;
  push) push;;
  subset) subset "$2";;
  graphs) "${SSH[@]}" "python3 -c \"import json;i=json.load(open('${2}/rank0/index.json'));[print(k+1, g['file'], g['launches'], g['bucket']) for k, g in enumerate(i['graphs'])]\"";;
  verify) verify;;
  all) if [ -z "${2:-}" ]; then "${SSH[@]}" "mkdir -p $JD"; "${SCP[@]}" -p $HERE/npu5/jcommon.sh $HERE/npu5/jexp.sh $HERE/npu5/jloop.sh $HERE/npu5/jobsb.py tremble@192.168.11.16:$JD/; export_round; gen; else gen "$2"; fi; push; verify;;
  *) sed -n 2,9p $0; exit 1;;
esac
