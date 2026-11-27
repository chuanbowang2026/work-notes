#!/bin/bash
# M 路到 npu5 的 ssh（复用连接）
exec ssh -o BatchMode=yes -o PreferredAuthentications=publickey -o ControlMaster=auto -o ControlPath=/Users/tremblewang/Code/work/vllm/.q397/ssh-M-%r@%h-%p -o ControlPersist=900 tremble@192.168.11.16 "$@"
