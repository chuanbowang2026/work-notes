#!/bin/bash
# 集成版传到 npu5、就位、排板（本机跑；npu5 能用钥匙登录之后跑一次）。
# 传：dopekern Linux 轮子、A 路第二轮的板上 A/B 件表 kernels-ab.txt、torch-dope 覆盖（4 个文件）、FlagGems 覆盖（2 个文件）、vllm-dope 代码包、drive_integ.py、run-integ.sh、stage-integ.sh
#   ⇒ npu5 /data/ssd1t/tremble-qwen397b/perf/integ/；stage-integ.sh 装进私有 site、代码放 ~/workspace/qwen397b/perf/integ/，再排 board-hold.sh。
# 连接：先探一次（不重试，sshd 按来源 IP 罚封）；大文件单独开连接、一次 scp 传完；全程 3 条连接。
# 用法：deploy_integ.sh [--no-queue]
set -u
I=/Users/tremblewang/Code/work/vllm/.q397/integ
H=tremble@192.168.11.16; D=/data/ssd1t/tremble-qwen397b/perf/integ
O=(-o BatchMode=yes -o PreferredAuthentications=publickey -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=25)
WHL=$(cd $I && ls dopekern-0.1.0+g*-manylinux_*_x86_64.whl | tail -1)
VD_COMMIT="vllm-dope $(cat $I/vd-integ.commit)"
for f in $WHL vd-integ.tgz td-integ.tgz fg/copy.py fg/device_params.py drive_integ.py run-integ.sh stage-integ.sh kernels-ab.txt diag_w8.py; do
  [ -s $I/$f ] || { echo "缺 $I/$f"; exit 1; }
done
echo "轮子 ${WHL}；${VD_COMMIT}"
timeout 40 ssh -n "${O[@]}" $H "mkdir -p $D/fg ~/workspace/qwen397b/perf/integ && echo login-ok" || { echo "npu5 登不上，没传"; exit 1; }
cd $I
timeout 1800 scp -q "${O[@]}" $WHL vd-integ.tgz td-integ.tgz drive_integ.py run-integ.sh stage-integ.sh kernels-ab.txt diag_w8.py $H:$D/ || { echo scp-fail; exit 1; }
timeout 300 scp -q "${O[@]}" fg/copy.py fg/device_params.py $H:$D/fg/ || { echo scp-fail; exit 1; }
# 先在 CPU 上备板上 A/B 的用例（A 路 board_ab_a.py prep，几分钟），备完再排板；整条在 npu5 后台跑，本机不等
QUEUE='mkdir -p /data/ssd1t/tremble-qwen397b/perf/integ/ab; cd ~/workspace/qwen397b/perf/A && (PYTHONPATH=/data/ssd1t/tremble-qwen397b/perf/integ/site nohup ~/workspace/qwen397b/.venv/bin/python board_ab_a.py prep --kernels @$HOME/workspace/qwen397b/perf/integ/kernels-ab.txt --out /data/ssd1t/tremble-qwen397b/perf/integ/ab > /data/ssd1t/tremble-qwen397b/perf/integ/ab/prep.log 2>&1; cd ~/workspace/qwen397b && (TAG=integ RUN_SCRIPT=$HOME/workspace/qwen397b/perf/integ/run-integ.sh AUTORUN=1 setsid nohup ./board-hold.sh > /dev/null 2>&1 < /dev/null &)) > /dev/null 2>&1 < /dev/null & echo 已在后台备 A/B 用例、备完排板; sleep 2; ls ~/workspace/qwen397b/board-hold*.pid 2>/dev/null; tail -3 ~/workspace/qwen397b/board-hold.log'
[ "${1:-}" = "--no-queue" ] && QUEUE='echo 没排板（--no-queue）'
timeout 900 ssh -n "${O[@]}" $H "bash $D/stage-integ.sh $WHL '$VD_COMMIT' && { grep CmaFree /proc/meminfo; n=\$(journalctl -k --since '-3h' 2>/dev/null | grep -cE 'transfer interrupted|Failed to allocate DMA'); echo DMA 报错 \$n 行; [ \"\$n\" = 0 ] || { echo 有 DMA 报错，不排板; exit 0; }; $QUEUE; }"
