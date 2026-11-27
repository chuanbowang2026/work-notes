# 上游代码账本

本仓复制（含改写）过的上游代码，一个文件一节。规矩：凡是复制了上游代码，必须登记出处（上游仓与提交）、版本、
许可与 diff 命令，免得升版时没人知道哪段是抄来的、与上游差在哪。`tests/test_vendored_ledger.py` 守着这份账：每一节对应的
文件要在、版权行与许可文字要真在那个文件里、提交号要是 40 位、diff 命令要点名提交与两个文件、核摘要的命令要有；`vllm_dope/`、`tools/`
与 `tests/` 里任何带上游许可声明的文件，没在这里登记就红。

**许可与对外交付。** 登记的文件保留各自的上游许可，不受根 `LICENSE` 约束（根 `LICENSE` 管的是本仓自己写的部分）。上游是
Apache-2.0 的（本仓用到的上游都是），文件头的版权与许可声明原样留着、写明改过。**对外交付前须随附 Apache-2.0 全文**（本仓不在根 `LICENSE` 里替它们声明许可）。
取码时要核上游有没有 `NOTICE` 文件：有的话，要转抄的内容也登记在对应文件的那一节里；以后换了上游提交，重核一遍。

每一节的字段：

- `上游`：上游仓（与网址）；`上游文件`：它在上游仓里的路径；`上游提交`：取码时的 40 位提交号（写明那是主干上的提交还是别的）；
  `上游文件摘要`：取到的那份上游文件的 sha256 与行数（提交日后取不到了——分支删了、被改写——还能核对手里的是不是当时那一份）；
- `许可`：上游的许可；`版权行`：上游文件头里的版权行，原样留在本仓文件里（Apache-2.0 要求保留版权与许可声明、写明改过）；
- `改了什么`：本仓相对上游那一版的改动；`diff 命令`：直接能跑，输出就是本仓文件与上游那一版的差；
  `核摘要`：一条 `curl -fsSL <网址> | sha256sum`（网址与 diff 命令里的同一个），输出应与 `上游文件摘要` 里的 sha256 一致。

换上游提交（升版、上游合并了修复）时：重新取那个文件，对照 diff 逐处看上游改了什么、该不该跟，改本仓文件，再改这一节的
提交号与 diff 命令；本仓文件里「本仓改动」的说明同步更新。

**现状。** 现在登记的文件：`tests/support/ref_paged_attn.py`（测试夹具，一个函数，上游测试里的纯 torch 分页注意力参照）；`vllm_dope/attention/forward_jit.py`（产品代码，上游统一注意力内核 2D 一支的改写，一个 program 轮流算几份）。

## tests/support/ref_paged_attn.py

- 上游：vllm-project/vllm（https://github.com/vllm-project/vllm）
- 上游文件：tests/kernels/attention/test_triton_unified_attention.py
- 上游提交：5df63a7203cdb9328d824a27b682e77c7b9928be（上游标签 v0.32.0 指向的提交）
- 上游文件摘要：sha256 adfd4d07eabf69d6a8ca1ee15a9c198fe2e4c53a48b9504ea3f8b3746eef81e0（986 行）
- 许可：Apache-2.0
- 版权行：Copyright contributors to the vLLM project
- 改了什么：只留第 125 到 181 行的 `ref_paged_attn`（函数体逐字相同），上游文件里其余的内核测试与参数表都不要；文件头加了 Apache-2.0 的许可声明与一段改动说明，函数前加了一行 `# fmt: off`（格式化会改写函数体里的换行，所以不让它动）。取码时核过：上游仓没有 NOTICE 文件。
- diff 命令：
  ```
  diff <(curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm/5df63a7203cdb9328d824a27b682e77c7b9928be/tests/kernels/attention/test_triton_unified_attention.py | sed -n '125,181p') <(sed -n '/^def ref_paged_attn/,$p' tests/support/ref_paged_attn.py)
  ```
  （输出为空就是函数体逐字相同。）
- 核摘要：取到的上游那一份是不是当时登记的那一份：
  ```
  curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm/5df63a7203cdb9328d824a27b682e77c7b9928be/tests/kernels/attention/test_triton_unified_attention.py | sha256sum
  ```

## vllm_dope/attention/forward_jit.py

- 上游：vllm-project/vllm（https://github.com/vllm-project/vllm）
- 上游文件：vllm/v1/attention/ops/triton_unified_attention.py
- 上游提交：5df63a7203cdb9328d824a27b682e77c7b9928be（上游标签 v0.32.0 指向的提交）
- 上游文件摘要：sha256 a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1（1202 行）
- 许可：Apache-2.0
- 版权行：Copyright contributors to the vLLM project
- 改了什么：取上游第 178 到 694 行的 `kernel_unified_attention`（2D 与 3D 合在一个 kernel 里），改写成 `kernel_unified_attention_items`：只留 2D 一支与我们这组 constexpr 下还用得到的形参（IS_3D、USE_TD、USE_TD_QO、ALiBi、qq-bias、软上限、sink、滑动窗口、FP8、按 token 与头的量化尺度那些分支与形参删了，留下的语句与次序不动）；外面套一层「每个 program 按轮转算几份」的循环，份号拆成 q 块与 KV 头（上游取 `program_id(0)`、`program_id(1)`）；提前返回改成 `if` 包住其余语句；调上游辅助函数（`triton_attention_helpers` 里的，import 不复制）时 constexpr 形参直接写常量；`_cast_kv_tile` 在不量化时写成 `.to(Q.dtype)`；多两个形参 `num_items`、`NUM_KV_HEADS`；上游的形参 `USE_CAUSAL` 留下（constexpr；以前删了、恒按因果，现在块内双向的起草器用它的 False 一支），传给 `compute_tile_loop_bounds` 的就是它，按请求分因果（`USE_PER_SEQ_CAUSAL`）那一支照旧删着；因果掩码不调上游的 `compute_kv_seq_mask`，改写成同形状的比较（先做带广播的减法、再与 0 比），布尔值逐个相同，为什么见文件里那一处的注释；非因果的掩码照 `compute_kv_seq_mask` 在 `USE_CAUSAL=False` 时的那一句（`seq_offset[None, :] < seq_len`）；多三个编译期开关 `LEAN`、`ONE_SEQ`、`RECIP_EPILOGUE`，都关着时走的语句与加开关之前一字不差：`LEAN` 把上游 `softmax_step` 抄成一份两处取大用 NaN 传播的 max、S 不先填零、因果掩码写成「每行门槛（并进 query 掩码）且键在 tile 掩码内」，`ONE_SEQ` 在只有一条序列时不调 `resolve_seq_and_query_len`、照它在 seq_idx = 0 时的各句写，`RECIP_EPILOGUE` 把收尾的除法写成先求倒数再乘——各自为什么与上游逐位相同（倒数收尾在 IEEE 平台上差至多两个 ulp）见文件里的注释与 `forward_kernel` 模块文档「预填充那几档」。文件头加了 Apache-2.0 的许可声明与改动说明。与上游内核逐位相同由测试守（`tests/test_attention_forward_interpreter.py`、`tests/test_attention_items_chain.py`；非因果另有 `tests/test_attention_non_causal_chain.py`）。取码时核过：上游仓在这个提交没有 NOTICE 文件。
- diff 命令：
  ```
  diff <(curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/attention/ops/triton_unified_attention.py | sed -n '178,694p') <(sed -n '/^@triton.jit/,$p' vllm_dope/attention/forward_jit.py)
  ```
  （输出就是改写之处：删掉的分支与形参、外层循环、`if` 代替提前返回、辅助函数实参写成常量。）
- 核摘要：取到的上游那一份是不是当时登记的那一份：
  ```
  curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/attention/ops/triton_unified_attention.py | sha256sum
  ```
