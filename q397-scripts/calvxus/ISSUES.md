一、上层被迫绕路的地方（证据来自生成器）

缺口: 张量元素类型太少
现行规范: 核心张量类型只有 bf16 / f32；整数张量只在 cmp / iota 里出现（i32 / i64 / index）；没有 fp8、i8、u8、ui4
生成器的绕法: FP8 的 E4M3 码和 E8M0 缩放码塞进 i32；E4M3 靠核内 256 项查表解码；ui4 / ui8 加宽用 dma.gather 查表
规模: 涉及 moe、attn 的所有 fp8 kernel
────────────────────────────────────────
缺口: 核心算术不收整数
现行规范: add / sub / mul / div / max / select / convert / reduce 只收 bf16 / f32
生成器的绕法: 整数加减乘写成 vec.fma；整数 max 写成 a + b − min(a, b)；整数 select 写成 b + m·(a − b)
规模: vec.fma 427 次
────────────────────────────────────────
缺口: 整数与浮点互转缺失
现行规范: vec.convert 只做 bf16 ↔ f32
生成器的绕法: f32 → i32 用"加 1.5·2²³ 再 bitcast 再减 0x4B400000"，只在 ±2²² 内正确；也没有 round / floor / ceil / trunc
规模: 24 / 48 个 kernel
────────────────────────────────────────
缺口: 没有广播和改形状
现行规范: 没有 broadcast / reshape
生成器的绕法: 标量或低维张量先存进临时段，再按行距 0 的视图读回；i1 要经 f32 转一圈
规模: vec.fill 861 次；docc 的 dhv.sample 就是在这里算错的
────────────────────────────────────────
缺口: 删掉的常用算子
现行规范: 0.3.0 删了 abs、recip、vec.gather / scatter
生成器的绕法: abs 写成 copysign(x, 1)，recip 写成 1 / x，gather 经暂存段走 dma.gather
规模: copysign 79 次

二、定义本身的问题

1. 枚举和描述对不上：
   - reduction_kind 只有 sum、max。
   - vec.scan 的描述却写着 sum | max | min | prod。
   - 生成器还在产出 reduce min，cvxo 和 docc 都照收了，等于在规范之外。
2. 28 条指令没有任何语义描述：包括 vec.fma、frexp、sort、sort_pairs、sqrt、rsqrt、sin、cos、tanh、log、pack、unpack、unique、compact、dma.gather、dma.scatter、coll.*、s.cmp、s.select 等。
   - 这次实现 sort_pairs 时，"稳定排序、f32 按 total order"是从 cvxo 源码里反推出来的。
3. 数值合同不完整：
   - 舍入模式与除法、超越函数：numeric_env 允许 rnu，但没说 div、sqrt、超越函数在 rnu 下什么意思。cvxo
     直接拒，而生成器写了 11 个 rnu 的 div。
   - 超越函数精度：没写要正确舍入还是有 ulp 界。KS1 硬件做不到正确舍入，规范需要能表达"确定性的近似"。
   - finite_only：遇到 NaN / inf 输入时，结果
   - 整数边界情况：
     - 张量整数运算是回绕还是饱和，没写；s.*
     - 移位量大于等于位宽时怎么算，没写。
     - vec.idiv 除以 0 写的是"由目标定义"，这
   - vec.max / vec.min 不对称：vec.max 写了 NaN 传播，vec.min 什么都没写；s.max 只收 f32。
4. 语义含糊、和别的算子重叠：
   - dma.layout 的"跨转置布局拷贝逻辑坐标"，以及刚删掉的 copy_nd。
   - dma.copy 与 mem.load / mem.store 功能重
   - quant.* 的 w4 / w8、group 的含义说不清。
   - compact / unique 的输出长度是运行时才知