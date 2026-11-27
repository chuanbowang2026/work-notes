#!/bin/bash
# 快速出 MoE 的件：编 crate 的 CalVX，再过出件版 docc。用法：moeb.sh kernel...
cd /tmp/q397/tc/dopekern
export RUSTUP_TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine
cargo build --offline -q -p dopekern-kernels-moe --lib --target dopamine-unknown-none-cvx 2>&1 | grep -v '^\s*$' | head -30
for k in "$@"; do
  mkdir -p /tmp/q397/kout/$k
  /tmp/q397/tc/docc-as-locked elf kabi target/dopamine-unknown-none-cvx/npu/dopekern_kernels_moe.cvxo --kernel $k -o /tmp/q397/kout/$k 2>&1 | head -5
  echo "$k: $(ls /tmp/q397/kout/$k 2>/dev/null | tr '\n' ' ')"
done
