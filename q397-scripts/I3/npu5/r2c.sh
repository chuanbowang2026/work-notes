#!/bin/bash
# 第 2 轮，CMA 闸降到 19000 kB（11-26 04:25 驱动重载/同事 h3_serve 之后 CmaFree 停在约 20 MB、无人上板；L4 TP16 先开板，开不了就不往下跑）
CMA_MIN=19000 exec $HOME/workspace/qwen397b/perf/I3/r2.sh
