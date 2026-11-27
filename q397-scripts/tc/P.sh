#!/bin/bash
exec ssh -o BatchMode=yes -o PreferredAuthentications=publickey -o ControlMaster=auto -o ControlPath=/Users/tremblewang/Code/work/vllm/.q397/ssh-P-%r@%h-%p -o ControlPersist=900 tremble@192.168.11.16 "$@"
