#!/bin/bash
# B 路：快速出线性族的件。用法：lb.sh kernel...
cd /tmp/q397/tc/dopekern-B
export RUSTUP_TOOLCHAIN=/tmp/q397/tc/rust/dist/dopamine
cargo build --offline -q -p dopekern-kernels-linear --lib --target dopamine-unknown-none-cvx 2>&1 | grep -v '^\s*$' | head -40
for k in "$@"; do
  mkdir -p /tmp/q397/B/kout/$k
  /tmp/q397/tc/docc-as-locked elf kabi target/dopamine-unknown-none-cvx/npu/dopekern_kernels_linear.cvxo --kernel $k -o /tmp/q397/B/kout/$k 2>&1 | head -5
  echo "$k: $(ls -la /tmp/q397/B/kout/$k 2>/dev/null | awk '/elf/{print $5}' | tr '\n' ' ')"
done
