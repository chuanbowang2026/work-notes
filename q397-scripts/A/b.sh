#!/bin/bash
# 快速出 MoE 的件（A 路）：编 crate 的 CalVX，再过出件版 docc。用法：b.sh kernel...
cd /Users/tremblewang/Code/work/vllm/.q397/tc/dopekern-A
export RUSTUP_TOOLCHAIN=/Users/tremblewang/Code/work/vllm/.q397/tc/rust/dist/dopamine
cargo build --offline -q -p dopekern-kernels-moe --lib --target dopamine-unknown-none-cvx 2>&1 | grep -v '^\s*$' | head -40
DOCC=${DOCC:-/Users/tremblewang/Code/work/vllm/.q397/tc/docc-as-locked}
for k in "$@"; do
  mkdir -p /Users/tremblewang/Code/work/vllm/.q397/A/kout/$k
  $DOCC elf kabi target/dopamine-unknown-none-cvx/npu/dopekern_kernels_moe.cvxo --kernel $k -o /Users/tremblewang/Code/work/vllm/.q397/A/kout/$k 2>&1 | head -8
  echo "$k: $(ls /Users/tremblewang/Code/work/vllm/.q397/A/kout/$k 2>/dev/null | tr '\n' ' ')"
done
