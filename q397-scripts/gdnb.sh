#!/bin/bash
# 快速出 GDN 一个件：编 crate 的 CalVX，再过出件版 docc。用法：gdnb.sh [kernel]
cd /Users/tremblewang/Code/work/vllm/dopekern
export RUSTUP_TOOLCHAIN=$PWD/../rust/dist/dopamine
k=${1:-gdn_rec_dec_hv4_hk1}
cargo build --offline -q -p dopekern-kernels-gdn --lib --target dopamine-unknown-none-cvx 2>&1 | grep -v '^\s*$' | head -5
rm -rf /tmp/q397/kout/$k && mkdir -p /tmp/q397/kout/$k
../docc/target/release/docc elf kabi target/dopamine-unknown-none-cvx/npu/dopekern_kernels_gdn.cvxo --kernel $k -o /tmp/q397/kout/$k 2>&1 | head -3
ls /tmp/q397/kout/$k 2>/dev/null | tr '\n' ' '; echo
