Q=/Users/tremblewang/Code/work/vllm/.q397; W=$Q/tc/dopekern-Q; O=$Q/tc/Q
export TOOLCHAIN=$Q/tc/rust/dist/dopamine RUSTUP_TOOLCHAIN=$Q/tc/rust/dist/dopamine DOPEKERN_DOCC=$Q/tc/docc-as-locked DOPEKERN_DOCC_CHECK=$Q/tc/docc-check-as-locked DOPEKERN_CVX=$Q/tc/calvxus/target/release/cvx DOPEKERN_CORE_PY=$Q/corevenv/bin/python
PY=$Q/venv/bin/python
# 只编 moe 族的 CalVX，再用出件版 docc 编给定的件：qk <件名...>
qk() { (cd $W && cargo build -q --offline -p dopekern-kernels-moe --lib --target dopamine-unknown-none-cvx) || return 1
  local cvxo=$W/target/dopamine-unknown-none-cvx/npu/dopekern_kernels_moe.cvxo
  for k in "$@"; do mkdir -p $O/qk/$k; /usr/bin/time -p $DOPEKERN_DOCC elf kabi $cvxo --kernel $k -o $O/qk/$k 2>&1 | tail -4; ls -la $O/qk/$k/ccu0.elf 2>/dev/null | awk '{print $5}'; done; }
