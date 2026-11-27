#!/bin/bash
# npu5 单连接复用
exec ssh -o BatchMode=yes -o PreferredAuthentications=publickey -o ControlMaster=auto -o ControlPath=/Users/tremblewang/Code/work/vllm/.q397/ssh-Q-%r@%h-%p -o ControlPersist=1800 -o ConnectTimeout=20 tremble@192.168.11.16 "$@"
