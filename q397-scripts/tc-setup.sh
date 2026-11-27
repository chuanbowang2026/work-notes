#!/bin/bash
# 按 dopekern 上游 toolchain.lock 的新版本另搭一套工具链（不动 work/vllm 下现有的检出与 dist）。
set -e
V=/Users/tremblewang/Code/work/vllm
T=/tmp/q397/tc
mkdir -p $T
export CARGO_REGISTRIES_CALCULET_TOKEN="Basic $(printf 'Tremble:<Gitea密码>' | base64)"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.http://Tremble:<Gitea密码>@gitea.dopamine/.insteadOf" GIT_CONFIG_VALUE_0="http://gitea.dopamine/" CARGO_NET_GIT_FETCH_WITH_CLI=true
git -C $V/rust fetch -q origin a8423b3b137f15fb0e5b094c07151336931b070b 2>/dev/null || git -C $V/rust fetch -q origin
git -C $V/rust worktree add -q --no-checkout --detach $T/rust a8423b3b137f15fb0e5b094c07151336931b070b
git -C $T/rust sparse-checkout set compiler/rustc_dopamine compiler/rustc_codegen_cvx npu
git -C $T/rust checkout -q --detach a8423b3b137f15fb0e5b094c07151336931b070b
git -C $V/calvxus fetch -q origin
git -C $V/calvxus worktree add -q --detach $T/calvxus 75795ca5d1ba1c09fae465bed525dec6bee1a21e
git -C $V/docc fetch -q origin
git -C $V/docc worktree add -q --detach $T/docc 11ad43afc9d61dc260e62477f165e8e0f81c8895
git -C $V/docc worktree add -q --detach $T/docc-check 209f289040fb08f65ff0c99ff317e5d2366bf270
git -C $V/dopekern worktree add -q --detach $T/dopekern tremble_route_k10
(cd $T/calvxus && cargo build -q --release --bin cvx)
(cd $T/docc && cargo build -q --release -p docc)
(cd $T/docc-check && cargo build -q --release -p docc)
cd $T/dopekern && make toolchain PY=/tmp/q397/venv/bin/python
echo TC_DONE
