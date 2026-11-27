#!/bin/bash
# B 路：等 npu5 回来（每 15 分钟 ping 一次），通了就传第 3 轮的脚本与代码、排队，只排一次。
Q=/Users/tremblewang/Code/work/vllm/.q397/B
O="-o BatchMode=yes -o PreferredAuthentications=publickey -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=20"
until ping -c 2 -t 5 192.168.11.16 > /dev/null 2>&1 && ssh $O tremble@192.168.11.16 true 2>/dev/null; do sleep 900; done
scp $O $Q/run.sh $Q/split_f8.py $Q/cmp.py $Q/probe_B.sh tremble@192.168.11.16:workspace/qwen397b/perf/B/ || exit 1
scp $O $Q/vd-perfB.tgz tremble@192.168.11.16:/tmp/vd-perfB-B.tgz || exit 1
ssh $O tremble@192.168.11.16 'cd ~/workspace/qwen397b/perf/B/vllm-dope && tar xzf /tmp/vd-perfB-B.tgz && rm /tmp/vd-perfB-B.tgz && echo "tremble_perfB 2b9e980" > COMMIT; cd ~/workspace/qwen397b && (TAG=B RUN_SCRIPT=$HOME/workspace/qwen397b/perf/B/run.sh AUTORUN=1 setsid nohup ./board-hold.sh > /dev/null 2>&1 < /dev/null &) ; sleep 2; tail -2 board-hold.log'
echo "queued $(date)"
