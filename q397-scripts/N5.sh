#!/bin/bash
exec ssh -o BatchMode=yes -o PreferredAuthentications=publickey -o ControlMaster=auto -o ControlPath=/Users/tremblewang/Code/work/vllm/.q397/cmN-%r@%h -o ControlPersist=900 tremble@192.168.11.16 "$@"
