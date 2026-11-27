# issue 草稿：bf16 反量化 fma 收「每个 16x16 块各自的行标量」

> 状态：草稿，未提交。补丁在同目录（calcc-fma-per-block.patch、docc-fma-per-block.patch），
> 对应 ks1-vm `~/workspace/llama-npu/toolchain-new/repos/{calcc,docc}` 的本地分支 `llama-dope/fma-per-block`（未推送）。
> 涉及仓库：complier/calcc（James-G）、calculet/docc。

## 需求

llama.cpp 的 KS1 后端（llama-dope）要在矩阵乘里在线反量化 GGUF 的 Q4_K 权重（Qwen3-8B Q4_K_M 的主要格式）。
Q4_K 每 **32** 个 K 一组 scale / min；按 FlagGems `mm_w4.py` 的写法，一步 64 个 K、码按矩阵单元的块序
`[K/64, N/16, 4, 16 n, 16 k]` 排，`tl.fma(w, s, z)` 把 scale 当「每行一个标量」。

现在的合同（calcc 5.5）只收 scale 的 indexing map 保留第 0 维与倒数第 2 维，即一个 64-K 块里 4 个 16-K 子块
**共用**一组 scale，所以组大小必须 >= 64（这也是 mm_w4 只收 64/128 的原因）。Q4_K、Q8_0 的 32 就编不过：

```
E-FORM math.fma：bf16 的 math.fma 只收反量化的行标量形（b、c 的 indexing map 要只保留第 0 维与第 2 维 ... 这里保留 [0, 1, 2]）
```

退回每步 32 个 K 能编，但步数翻倍，实测每步约 1.5 µs 的固定开销成了瓶颈。

## 改动（两处，各十几行）

- calcc `src/tile/generic.rs` `fma_rows`：除了现有形，另收 b、c 保留**除末维外的所有维**（`[r, …, 16]`，每个 16x16 块各自的
  16 个行标量），折成 `[r, …, 16, 1]` 交给 docc。
- docc `crates/calt/src/pass/calvx_to_calt.rs` `fma_bf16`：另收 second / addend 形状 `[r, …, 16, 1]`。实现上把前面几维并成组数，
  就是 `[r·…, 16, 16]` 上已有的行标量形，落成同一条 `v.ma`（stride_mode 2），不展开 scale。

## 验证（2026-11-09/10，ks1-vm 真板；新 docc 出的 ELF 用 c-direction 的旧 dopeadapter 运行时跑）

- `llama-dope/ggml/src/ggml-npu/kernels/mm_u4_bench.py`：4 位码 + 每 16-K 一份 bf16 scale/offset，结果与 numpy 参照相对误差约 1e-7～1e-6
- 每步 64 个 K 比 32 个 K 快约 30%；配合 bf16 激活缩到 1 行，8B 4096x4096（M=1）0.205 ms，bf16 权重 0.377 ms
- 端到端：Qwen3-8B Q4_K_M decode 250 -> 约 190 ms/token，32 token 贪心输出与 llama.cpp CPU 后端逐字相同
- 没跑 calcc / docc 自己的测试集（`cargo test --release --workspace`），提交前要补

## 想问的

1. 这个形状在 docc 里是否确实落成同一条 v.ma（我们读代码是这样理解的，板上结果也对），有没有遗漏的约束？
2. 合同 5.5 是否接受这个扩展；如果接受，我们补测试后提 PR，还是由你们来改？
3. 另外两点观察（不在本补丁里）：f32 激活 `.to(bf16)` 后喂 tl.dot 会生成满 16 行的 tile、缩不了行；以及新 dort 要求板上刷 DeviceRT 固件，ks1-vm 这块板现在是厂商 C920_main 固件。
