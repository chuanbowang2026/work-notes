#!/bin/bash
# npu5 ssh（BatchMode、只 publickey、复用连接）
exec ssh -o BatchMode=yes -o PreferredAuthentications=publickey -o ControlPath=/Users/tremblewang/Code/work/vllm/.q397/ssh-%r@%h-%p -o ControlMaster=auto -o ControlPersist=15m tremble@192.168.11.16 "$@"
