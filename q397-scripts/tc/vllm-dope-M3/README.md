# vllm-dope

vLLM 的 KS1 平台插件，树外插件，不改 vLLM：请求调度、连续批处理、分块预填充、分页 KV、前缀缓存与 OpenAI 兼容 API 仍由 vLLM 负责，
插件接管硬件一层，让模型的每个算子经 torch 设备 `dope` 与 Triton 后端在设备上执行（逐算子）。
给要在 KS1 板上用 vLLM 跑模型的使用者；仅支持 Linux x86。

## 当前状态

逐算子平台在建设中，现在还不能起引擎生成。已有的：`register()`（钉 V2 运行器与 spawn、注册 torch 设备 `dope`）、平台类（设备类型与分布式后端等钩子、
配置期的检查与收紧——含限额、请求期的拒绝）、选项解析、采样参数支持面的检查、十七个间接取数内核的 torch 替身（基础路径九个、n-gram 投机解码八个）、V2 模型运行器（`DopeModelRunner`：带 `torch.cuda` 命名空间垫片，
并把块表的地址表登记给替身）、注意力后端（`DopeAttentionBackend`：继承 vLLM 的 Triton 注意力后端，首版用 torch 小算子实现注意力与 KV 写入，在 CPU 张量上对独立参照
与微型 Qwen3 前向验过）、判卷用的比较器；Worker（经核心门面开设备层、torch-dope 附着同一份、启用回退放行组 `per_op_v0` 与 `pending_device_v0`、起 gloo 分布式环境、取内存快照、建运行器；
收尾时写覆盖账并关设备层；KV 预算按设备窗口算或交给 vLLM 的剖析；内存池上下文与预热）与平台的内存钩子（设备名、总内存、当前用量）。
图：平台答静态图的两个钩子（`vllm_dope.graph.DopeGraphWrapper`）、`torch.cuda` 垫片把 V2 整图捕获写死的 `CUDAGraph`、`graph`、`graph_pool_handle` 映到 torch-dope 的 `DopeGraph`（抓不下来的档位退回逐次发射）、选项 `graph`（缺省 `off`；`decode` 把解码整图配成每个批大小一档）；注意力后端报 `UNIFORM_BATCH`（设备路是缺省，录图期间哪一部分要落回主机首版，那个档位就抓不下来），回退到 CPU 的算子录制期间被 torch-dope 拒，所以真模型的解码步要等这些算子上了设备才真抓下来；
判卷的一套（参照驱动、全栈驱动、判卷脚本、提示词集与记录格式，见下面「判卷」）；融合算子第一批 RMSNorm（见下面「融合算子」）；Worker 启用回退放行组要 torch-dope 的 `torch_dope.fallback`，没有它的 torch-dope 上 `init_device` 报清楚的错。
KV 缓存的块大小（页）没显式给 `--block-size` 时取 64，不取 vLLM 的 16：注意力 kernel 一个 tile 恰好一页（tile 跨页时页号成了按张量下标的间接读，编译链不收），
每一圈的代价大头是固定开销，按位置算页 64 比页 16 便宜约 2.7 倍（板上量的）；代价是前缀缓存只在整 64 个 token 上命中、每条序列最后一页最多空 63 个位置。
显式给的块大小要是 16 的倍数，注意力 kernel 收 16、32、64 三档，别的落回主机首版、计数（`vllm_dope/limits.py`、`vllm_dope/attention/forward_kernel.py`）。
设了 `VLLM_PLUGINS=dope` 时 vLLM 会加载本插件；选项写在 `additional_config["dope"]` 里，
全部键与取值见 `vllm_dope/options.py` 的头注。
vLLM 0.32.0 在 V2 运行器的配置校验里要求 `HAS_TRITON` 为真（`triton` 可导入、且 `triton.backends` 里恰好一个非 cpu 的 driver 活动）：
它由 triton-dope 的 driver 给出——torch-dope 把 `dope` 注册成 torch 设备，driver 就按「dope 设备可用」判活动；本插件不改写它，
也不靠 `CUDA_VISIBLE_DEVICES=""` 之类的宽松分支。所以 torch-dope 与 triton-dope 要装进同一个环境。

## 安装与依赖

精确钉（见 `pyproject.toml`）：`vllm==0.32.0`、`torch==2.13.0`，Python 3.11 及以上；Triton 装 3.7.1；与本仓这个头一起验过的上游提交与版本
记在 `upstream-verified.json`。

vLLM 用 empty 构建：`VLLM_TARGET_DEVICE=empty` 从 0.32.0 的源码包装，只装它的 Python 代码、不编任何设备内核（依赖只读它的
`requirements/common.txt`，版本串带 `+empty`；`==0.32.0` 的钉对它成立）。**不装** vLLM 的 CPU 或 CUDA 预编译包：它们带着 vLLM 自己的内核，
回退放行时会混进 CPU 上跑的内核，判卷就不干净；CPU 预编译包还把依赖钉在与 Triton 3.7.1 冲突的 triton-cpu 上。torch 装 CPU 构建。
下面是 Linux x86 上的装法：

```bash
python -m venv .venv
.venv/bin/pip install "torch==2.13.0" --index-url https://download.pytorch.org/whl/cpu    # CPU 构建，不要 PyPI 上带 CUDA 的
.venv/bin/pip install "triton==3.7.1"
curl -fsSL -o vllm-0.32.0.tar.gz https://files.pythonhosted.org/packages/source/v/vllm/vllm-0.32.0.tar.gz && tar xzf vllm-0.32.0.tar.gz
.venv/bin/pip install -r vllm-0.32.0/requirements/common.txt "setuptools>=77.0.3,<81" "setuptools-scm>=8" "setuptools-rust>=1.9" wheel
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.32.0+empty .venv/bin/pip install --no-build-isolation --no-deps ./vllm-0.32.0
.venv/bin/pip install -e ".[dev]"      # vllm、torch 的钉已被上面装的满足，这一步只装本仓与开发工具
```

还要装三个运行期必需的包：核心 `dopeadapter`（逐算子设备层，Linux 上带 dort 后端；Worker 将经它的 `eager` 门面开设备）、
`torch-dope`（`register()` 里导入它，把 `dope` 注册成 torch 设备）、`triton-dope`（Triton 的 `dope` 后端，它的 driver 让 `HAS_TRITON` 为真）。
三者都还没发包，所以**不在 `pyproject.toml` 的 `dependencies` 里**（版本号不随提交变，写 `==` 钉不住任何东西；没发包的名字写进依赖，
pip 会去公网索引找同名包），过渡期按提交装：在各自的仓里切到要用的提交，再装；`--no-deps`，免得 pip 去解析已经按上面装好的 vLLM、torch、Triton：

```bash
.venv/bin/pip install --no-deps <核心 dopeadapter 的检出目录>      # 带 Rust 扩展，要 cargo 与 maturin；也可以装别处编好的轮子
.venv/bin/pip install --no-deps <torch-dope 的检出目录>
.venv/bin/pip install --no-deps <triton-dope 的检出目录>
```

三者用哪个提交的组合，以各仓的说明为准；一个环境里只装一份。缺了哪个，建配置时（`EngineArgs.create_engine_config` 里最先调的平台钩子）就报一条
点名缺什么的错，不会等到引擎起来才冒出别的错。发包到内网包仓库之后，`dependencies` 里改成精确钉的版本号。

`VLLM_VERSION_OVERRIDE` 让版本不靠 git（源码包里没有 `.git`），并让 `vllm.__version__` 与 pip 看到的版本都是 `0.32.0+empty`。
Rust 前端（`vllm/vllm-rs`）是可选的：PATH 里没有 cargo 时 `setuptools-rust` 报「can't find Rust compiler」并跳过它，不影响本插件。
macOS 装不上 vLLM：它的 `setup.py` 在 macOS 上把设备改成 cpu，`VLLM_TARGET_DEVICE=empty` 不起作用。

## 融合算子

**第一批 RMSNorm**：经 vLLM IR 算子 `rms_norm` 与 `fused_add_rms_norm`（`vllm.ir.ops`）；本插件在这两个 IR 算子上登记提供者 `dope`（官方登记口 `register_impl`，平台的 `import_ir_kernels` 钩子引进来），
平台的 `get_default_ir_op_priority` 在选项 `fusion` 开着的批上排 `["dope", "native"]`（缺省就是开着的，所以缺省排 `["dope", "native"]`），`supports_args` 不收的形态自动落到 vLLM 的 native 实现。Qwen3-8B 每层四次调用
（`input_layernorm`、`post_attention_layernorm`、q 与 k 的分头归一化），native 把每次拆成十来个 aten 小算子，融合后一次调用一次发射。

设备上每个作业有约 115 µs 的固定开销（一个作业两个 program，各在两个核之一上跑；作业一个接一个跑），所以一次发射有几个 program 决定时间。RMSNorm 一次发射**至多两个 program**，
各取一半的 tile 或行，在运行期的次数里循环（q、k 的头宽 128 是窄行，走 tile kernel：一个 tile 是若干行乘一个块，一个 token 的头数整除 tile 的行数；hidden 的宽行 4096 一圈一行；
一个 token 的 q 或 k 是两个 tile，两个核都有活）。以前一个 program 取几个 tile 或几行按行数定，行数没有 2 的因子时（17 个 token）退到一行一个 program：17 个 token 的 q、k 与 hidden 各是 9 个作业，
33 个是 17 个，471 个是 236 个；现在 1、2、3、5、16、17、33、128、471 个 token 都是 1 个。一个 tile 的行数与一行的长度受向量缓冲限制（循环一圈的值要放得进它的四分之三，容量取核心的设备参数表），
所以一行最长 4096 个元素（更长的回 native）。行内两层求和的次序不变，结果逐位不变。
旋转编码与 `SiluAndMul` 一次发射至多两个 program（一个作业，两个核）：旋转编码的两个 program 各取一半的 token，`SiluAndMul` 的两个 program 各取每行的一半（两个核干一样多的活，奇数行也一样）；
program 里循环的次数是运行期的量（常数次的循环会被设备编译器展开、代码跟着涨），所以代码一份、作业数一个，不随 token 数涨；旋转编码奇数个也只一次发射
（两个窗口不重叠、末端对齐张量的末端，核心的发射前守卫认），`SiluAndMul` 的访问范围由循环定、没有窗口要认。一个 program 一个 token（旋转编码）或一个 chunk（`SiluAndMul`）时，
471 个 token 的预填充每层是 236 与 707 个作业，128 个 token 是 64 与 192 个，现在都是 1 个。

**第二批旋转位置编码、第三批 `SiluAndMul`**：没有对应的 IR 算子，走 `CustomOp.register_oot`（子类化上游的类、按原名登记，vLLM 按类名替换）；
`register_oot` 没有 IR 那种「按选项排优先级」的半道开关，开不开这一批由子类的 `forward_oot` 每次调用时查一个**进程级的开关**（`vllm_dope.layers.is_enabled`；
Worker 起设备时、参照驱动起模型之前各按选项 `fusion` 设一次，与 IR 算子的优先级同一个时机）。不把开关存进实例、也不去取「当前配置」：vLLM 的 `get_rope` 按
（头宽、位置数、base、dtype）缓存旋转编码的实例、键里没有配置，同一个进程里先后用两份配置建模型（融合报告、真实权重脚本都是先关后开地连跑）时，第二次
拿到的是第一次建的实例，存在实例里的开关会停在第一次的值；运行期的 `forward` 又不在 `set_current_vllm_config` 里，取不到当前配置。
两批都没有求和，设备结果与 CPU 上的 `forward_native` 本就该逐位相同，不必像 RMSNorm 那样另写一份「同序实现」；`SiluAndMul` 在 float32 下是例外（见下）。
Qwen3-8B 旋转编码一层一次调用（q、k 一起），native 拆成约十次 aten 小算子；`SiluAndMul` 一层一次调用，native 拆成几次。

- RMSNorm 设备张量走 FlagGems 的 dope 厂商目录里的行 kernel（`flag_gems.rms_norm`、`flag_gems.fused_add_rms_norm`：两个 program 各循环一半的行或 tile、整行写、行长是 constexpr；`[T, 头数, 128]` 的 q、k 视图原地读，
  不拷成连续）；带残差的就地更新。收的形态：行长是 2 的幂、32 B 到 4096 个元素，bf16 或 f32，权重同 dtype，指针 64 字节对齐（`vllm_dope/layers/forms.py`）。
- 旋转编码设备张量走 `flag_gems.rotary_embedding`（一个 program 循环若干个 token，q 与 k 的每个头一起转、整行写，就地）；收 neox 风格、`rotary_dim == head_size`、
  头数是 2 的幂、半头至少 32 B、bf16 或 f32（`vllm_dope/layers/rotary_embedding.py`）。`SiluAndMul` 走 `flag_gems.silu_and_mul_rows`（两个 program 各取每行的一半，循环行、再循环半行里的块，
  块长是半行宽 `d / 2` 的最大 2 的幂因子、封顶 2048、不少于 64 B，块数不限）；bf16 逐位，float32 不逐位——设备的 `exp`（标准库 `expf`）与 torch 自己的 `exp` 在约一成的随机输入上
  舍入不同，最坏量到 3 个 float32 步长，这是 FlagGems 既有的 `silu` 就有的差异，不是融合引入的，也不影响 Qwen3-8B 实际跑的 bfloat16
  （`vllm_dope/layers/silu_and_mul.py`，细节见 FlagGems 那边 `fused/silu_and_mul.py` 的头注）。
- 求和次序是设备的次序，不是 torch 的 `mean` 的次序：一行的平方和分两层求（一行 4096 个是 64 块、每块 64 个；`vllm_dope/layers/forms.py` 的 `sum_block` 写着怎么切），
  块内沿下标升序、再把各块的部分和升序，每一步舍入一次。整行一个一个加，bf16 的输入（模型里归一化吃的就是）平方和的误差是 f32 末位的三四十到八十个单位，
  两层求和压到一两个（torch 的 `mean` 是零点几到一），所以与未融合版只差舍入的最后几步（bf16 的结果最多差一两步，f32 的末位可以不同）。
  CPU 张量走 `vllm_dope/layers/host.py` 的同序实现：参照驱动（CPU 模式）用它，与设备上的融合 kernel 逐位相同（`tests/test_fusion_real_chain.py` 在假后端上逐位对拍）。
- 求和次序的差异会在逐层的 bf16 舍入里放大：隐藏 64 的微型模型上 logits 逐位相同；Qwen3-8B 尺寸（隐藏 4096、头宽 128）的随机权重小模型上 logits 相差 0.1 量级、贪心生成的 token 序列会分叉（随机权重的 logits 近乎平坦，比真实模型更容易分叉）。
  **判据③对改了求和次序的批（RMSNorm）是统计的、不是逐位**：融合对 float64 对照的偏差不大于未融合对对照的偏差，并且分叉只发生在近乎打平的地方（两边分歧的两个 token 的 logit 差都不超过一个 bf16 间距）；真实 Qwen3-8B 权重上核过：
  逐行最大偏差均值 0.2452 对 0.2423，配对符号检验 p = 0.56，自助法区间含 0，12 个首次分叉全在前两名差 0 格或 1 格处。没有求和的批（旋转编码、`SiluAndMul`）判据仍是逐位（设备 kernel 对 vLLM 自己的 native，穷举与极值对拍在真链测试里）。
  差异与读法用 `tools/fusion_report.py` 量：参照驱动在 CPU 上先关再开融合各跑一遍（`--control` 再加一遍对照），逐条逐步比 logits、核 token 序列，带对照时报告里 `reading` 给配对检验与分叉分类；它只报告，判卷的判据是参照与全栈同开同关、逐位相同。
- 选项 `fusion`（`additional_config["dope"]`）缺省**三批都开**（`DEFAULT_FUSION`：`rmsnorm`、`rotary`、`silu_and_mul`）；`[]` 全关，写几批就只开那几批。
  它们改变数值（RMSNorm 的求和次序、`SiluAndMul` 的 `exp`）：RMSNorm 用统计口径核过，旋转编码与 `SiluAndMul` 的 bfloat16 在板上逐位（float32 在板上的 `rsqrt` 与 `exp` 上有几个 ULP 的差、在相对误差之内），所以都进了缺省。
  开着时 Worker 起设备时核 FlagGems 带着对应的 dope 厂商 kernel，缺了抛清楚的错、不悄悄退回 native（所以装不了 FlagGems 的环境要显式写 `"fusion": []`）；
  一个形态被编译链拒收时那次调用落到 native、记下形态、不再试；设备层在发射前按这一次的实参拒收（对齐、步距、范围……）的那次调用也落到 native，但不记形态、下次照样试（拒的是实参，换一组可能就收；记住它的话一次不巧的实参会让整个进程里这个形态都落到 native），原因另记（`vllm_dope/layers/stats.py` 的 `rejected`、参照记录的 `meta.fusion_rejected_runs`）；覆盖账「融合批」写每批融合 kernel 跑的次数与落到 native 的次数。
  缺省开着时判卷要每一批在设备参照里有真跑过的证据（`meta.fusion_device_runs`）：模型的形态要是某一批不收（旋转编码的融合 kernel 收半头至少 32 B，bfloat16 是头宽至少 32），
  这一批没有设备上的运行，判卷会指名说没有证据——头宽 16 的小模型要显式写 `--fusion rmsnorm,silu_and_mul` 或 `none`，微型判卷模型用头宽 32（`tests/support/model_dir.py` 的 `write_micro_model`）。
- 判卷：融合改变求和次序、数值就变，所以参照驱动与全栈驱动要**同开同关**（`--fusion 批名,批名` 或 `--fusion none`，不给就是选项的缺省，即三批都开），记录的 `meta.fusion` 写着，判卷核两边一致、
  参照记录（设备参照）里有它在设备上真跑过融合 kernel 的证据（`meta.fusion_device_runs`）、账里开着的批真跑过；没有 `meta.fusion` 的旧参照当作全关，与开着融合的全栈记录比时被拒（每批融合都要重建参照）。
- 真实权重上的对比：`tools/fusion_real_weights.sh`（参照驱动在 CPU 上关融合、开融合、再加一遍把方差改在 float64 里求的对照，各跑 8 条 × 32 个 token，比 token 序列与 logits；只报告，报告里 `reading` 是上面的统计读法）。
  对照是「换一种合法的求和次序本身」的底噪，融合与 native 的差异要跟它比着看；随机权重上不行（logits 近乎平坦，36 层上对照也让每条序列分叉），要用真实的 Qwen3-8B。
  只在 CPU 上跑、不开设备、不碰板子；峰值常驻约 35 GB（匿名约 19 GB），一遍几分钟到十几分钟；用法与环境见脚本头注。

## MoE

vLLM 0.32.0 对树外平台不给未量化 MoE 的专家 kernel（选 `UnquantizedMoeBackend.OOT`，上游方法的 `is_monolithic` 在这条路上第一次前向就 `AttributeError`），
MoE 方法由平台自己给：`vllm_dope/layers/fused_moe_method.py` 经 `CustomOp.register_oot` 按原名替换 `UnquantizedFusedMoEMethod`，不是一体式——路由照旧由 vLLM 的路由器做
（Qwen3 一类经 `_moe_C` 的 `topk_softmax`，要另行登记上设备），再调方法的 `apply`；共享专家由 vLLM 的 MoE runner 在外面算。
专家计算现在是**路线 A**，只作数值参照：每层把这一步的专家号读回主机（覆盖账「主机读」里记在 `moe_route_a` 下），逐专家发稠密矩阵乘（gate_up → `SiluAndMul` → down），
每个 token 按 k 升序在 f32 里乘路由权重、累加，最后舍成 bf16 一次（同 vLLM 自己的 torch 参照 `torch_experts`）；用的都是设备上现成的算子，严格回退下一次回退也没有。
它每层读回主机，录图下用不了：MoE 模型配 `graph="decode"` 在配置期拒，录图期间调到它直接拒（不当成「抓不下来」退回逐次发射）。只收带门的 SiLU、不做专家并行。
数值对 vLLM 的 torch 参照与 HF 的 `Qwen3MoeSparseMoeBlock` 都在 vLLM 自己 MoE 测试的 bf16 容差内（`atol=2e-2, rtol=0`），假后端的设备上同样（`tests/test_moe_method_chain.py`）。

## 投机解码（n-gram）

只收 vLLM 自带的 n-gram 起草：`--speculative-config '{"method": "ngram", "num_speculative_tokens": 7}'`（可另给 `prompt_lookup_min`、`prompt_lookup_max`）。
每步草稿数只取 3、7、11（γ+1 是 4 的倍数：注意力按 ⌈(γ+1)/4⌉ 个 q 块涨；不超过 12：矩阵乘的行数过 13 有台阶），推荐 7；只在批 1–2 起草——平台把 vLLM 按批大小定草稿数的表
`num_speculative_tokens_per_batch_size` 写成批 1–2 起 γ 个、批 3 起 0 个，用户给了别的表就拒；接受规则只收标准的（贪心下逐位置比 argmax、接受最长的相同前缀、再加 1 个 bonus token）；
整图录放与投机一起拒（验证一步走逐次发射）。规则与理由在 `vllm_dope/speculative.py`。

验证一步（目标模型一步吃 γ+1 个 token）在设备上：对模型就是「同一序列多个 query」，注意力按这一步最长的 query 分档、矩阵乘按实际行数，不另写路径。
起草与接受在主机上：V2 运行器里 n-gram 起草器的两个内核与拒收采样器的五个内核（含展开映射）由替身在主机上算（`vllm_dope/standins/ngram.py`、`rejection.py`），
替身对原内核在 Triton 解释器下逐位相同；运行器在草稿表上的两处按行号读写经主机（`vllm_dope/runner/draft_table.py`），批 3 起草稿数为 0 时起草器整个跳过。
**贪心下开与不开投机生成的 token 逐位相同**，每个生成 token 那一行 logits 的判卷摘要也逐位相同（`tests/test_speculative_chain.py`：单请求、两条并发、
验证与分块预填充同一步、前缀缓存命中、批 3 不起草）。开投机时判卷摘要文件每行写一串 `digests`（这一步这个请求采到的每个 token 一个）；验证一步的累计计数
（验证步数、草稿数、接受数）由 Worker 的 `spec_state` 报。

## DFlash 缺省打开

平台选项 `speculative` 缺省 `auto`：配了 `drafter`（DFlash 起草器的目录）、用户没给投机配置时，平台在建引擎配置时补上
`{"method": "dflash", "model": drafter, "num_speculative_tokens": 7}`；补之前核起草器与目标配不配（隐藏宽、词表、目标层数与取的层、不量化）、放法收不收
（不与按层放置、张量并行同开），核不过退回不投机、打一行警告。开着 KV 换出（`--kv-offloading-size` 或 `kv_transfer_config`）也不补、打一行警告（投机与换出同开没核过，显式同开平台拒）。没配 `drafter` 什么也不补；要关写 `"speculative": "off"`；用户显式给的投机配置照用户的。
开了投机的配置只收贪心请求，带温度的请求在 `validate_request` 拒。规则在 `vllm_dope/default_speculative.py`。

## 量化（FP8 检查点）

HF 的 FP8 块量化检查点（`quant_method: fp8`、E4M3、每 128 × 128 一块的 scale、`activation_scheme: dynamic`，如 Qwen3-8B-FP8）由树外量化配置 `dope_fp8` 接管
（`vllm_dope/quant.py`）：不改 vLLM，只用它的树外注册口——入口点 `vllm.general_plugins` 的 `dope` 在前端、EngineCore 与 Worker 里各登记一次（平台的
`pre_register_and_update` 与 Worker 的 `init_device` 也各调一次，幂等），检查点自带的配置就会被认领，不用给 `--quantization`。平台的许可表只有 `dope_fp8`，
别的量化方法与格式不对的 FP8 都在建配置时点名拒。**W8A8 的检查点按 W8A16 跑**：激活不量化，与 GPU 上的 vLLM 不逐位一致，精度对照的基线是 bf16 原模型（接管时告警一次）。
线性层的方法 `DopeFp8LinearMethod` 照 vLLM 自己的 FP8 块量化建参数，装完权重经 torch-dope 的 `pack_fp8_` **原地**打包（码在原来那块设备内存上
换成原生块序，展开的 scale 另建；检查点的块 scale 留着——装载期间设备上只建不放，池区里不留洞，之后整块的 KV 才分得下），
前向是不透明算子 `dope::fp8_linear`；形状算不了的层、NaN 码、不是正数的 scale 在装载时点名哪一层拒（`vllm_dope/fp8_weights.py`）。跳过名单里的层照旧是未量化的方法、
照旧预打包。MoE 的专家层（Qwen3-30B-A3B-FP8 一类）用 `DopeFp8MoEMethod`（`vllm_dope/layers/fused_moe_method.py` 末节）：只走分组 GEMM
那一条路，要配 `moe='route_b'`（别的配置期点名拒）；装完权重经 torch-dope 的 `pack_experts_fp8_` 逐专家原地打包，前向是不透明算子
`dope::packed_moe_fp8`；检查点跳过名单里的路由 `mlp.gate` 照旧是 bf16 的线性层。设备上要 FlagGems 带着 FP8 的四个入口（MoE 另要
`moe_packed_fp8`），缺了在装载时由 torch-dope 抛缺 kernel 的错，不退回主机算。

## 测试

```bash
VLLM_DOPE_REQUIRE_VLLM=1 .venv/bin/pytest -q -rs    # Linux、装了 vLLM；缺 vLLM 时直接失败，不 skip
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy                                      # 类型检查（strict），要装了 vLLM
```

融合 RMSNorm 的真链测试（`tests/test_fusion_real_chain.py`：真工具链出 ELF、假后端按参考闭包执行）还要 Triton、FlagGems 的 dope 厂商分支（`PYTHONPATH` 带它的 `src`）、测试台（`dope_bench`）、`DOPE_TOOLCHAIN_DIR` 与 `LLVM_BINARY_DIR`；缺哪样 skip 并写明，装齐了的环境里设 `VLLM_DOPE_REQUIRE_CHAIN=1` 把 skip 改成失败。

跑要真 vLLM 的测试，环境里要把上面的三个包都装齐（缺了测试会失败、并点名缺什么，不 skip）。测试不碰设备。macOS 没有 vLLM：只装 `pytest`、`torch`、`numpy`、`ruff`，跑 `.venv/bin/pytest -q -rs`，
要真 vLLM 的测试自动 skip，`-rs` 逐条列出原因；skip 不是绿。

## 判卷

判的是生成结果与参照逐位相同：每条提示词每步采到的 token，加采样前那一行 logits 转 float32 的 SHA-256 摘要。三条（后端是 dort 的真板判卷另有第四条 R3，见下）：全栈对参照（R1：参照要跑在设备上，`meta.device` 是 `dope`，CPU 上的参照不当门）、调度不变（R2：并发、小块预填充、前缀缓存命中、打乱到达次序，每条都与单请求逐位相同）、覆盖账（八节都得有来源，缺一节就是不合格、不当成零；回退只许出现在放行名单里；每步发射数、替身状态、融合批、注意力与别的节互相核对；融合批要显式写「未开启」或「开启」加每批的计数，空表与 0 不收；注意力一节每一部分记 runs、fallback 与原因分类）。

```bash
# 参照：不经调度器与运行器，用 vLLM 的模型代码与同一份权重、同一个注意力实现，每条提示词单独做一次贪心生成。缺省跑在设备上（经核心门面开设备层，装法同 Worker；
# 微型提示词集在假后端上池区缺省 256 MiB，别的要给 --pool-mib），另在 CPU 上跑一遍写成同目录的 reference_cpu.json（设备对 CPU 的差异：真板 dort 的判卷把它当把关项 R3，假后端上只转述）
VLLM_PLUGINS=dope python -m tools.reference_driver --model <模型目录> --profile micro --out <证据目录>/reference.json
# 只在 CPU 上跑的（融合对比报告一类，判卷不认）要显式写 --device cpu
VLLM_PLUGINS=dope python -m tools.reference_driver --model <模型目录> --profile micro --device cpu --out <报告>.json
# 放行名单：照 torch-dope 随包名单与 Worker 启用的组导出（要在装了 torch-dope 的环境里跑）
python -m tools.export_allowlist --out <放行名单.json>
# 全栈：在假后端上起真引擎，跑单请求、并发、小块预填充、前缀缓存命中、打乱次序五种情形（各在自己的子进程里），写全栈那一半证据与合并后的覆盖账
VLLM_PLUGINS=dope python -m tools.full_stack_driver --model <模型目录> --evidence <证据目录> [--cases alone,concurrent] [--pool-mib N] [--allow-pending] [--allowlist <放行名单.json>]
# 模型要 vLLM 自己的配置项才建得起来的（如滑动窗口不短于上下文时的 disable_sliding_window）：两个驱动都带同样的 --engine-arg 名=JSON（可给多次），
# 参照写进记录的 meta.engine_args，全栈起跑前核两边一样；块大小、位置数、KV、投机解码与各情形的调度项另有参数或由情形定，不收
VLLM_PLUGINS=dope python -m tools.reference_driver --model <模型目录> --profile micro --out <证据目录>/reference.json --engine-arg disable_sliding_window=true
VLLM_PLUGINS=dope python -m tools.full_stack_driver --model <模型目录> --evidence <证据目录> --engine-arg disable_sliding_window=true
# 真板（只在上板窗口里：窗口脚本在开设备的那一步注入环境变量 DOPEADAPTER_BOARD_WINDOW=yes）：同一批情形，开真板的参数一个不替人默认
VLLM_PLUGINS=dope python -m tools.full_stack_driver --backend dort --yes-open-board --board N --board-lock <锁文件的绝对路径> --journal <日志基目录> --pool-mib N (--kv-mib N | --kv-budget window|profile) --cases alone,concurrent --model <模型目录> --evidence <证据目录> [--allowlist <放行名单.json>]
# 上板窗口第一步：开一次设备层、读它自己报的信息（status()、DeviceRT 版本字、窗口终点），定池区与 KV 的大小（权重进池 = 权重文件字节 + 旋转位置编码缓存，Qwen3-8B 的缓存 10 MiB），写 device-info.json；不发射一个作业
python -m tools.board_probe --model <模型目录> --out <证据目录>/device-info.json [--margin-mib 1024] [--batch-window N] [开设备的参数同全栈驱动]
# 发射日志（几个 GiB）的只读摘要：干净与否、发射数与作业数、按 kernel 的分布、每步多久（给覆盖账 ledger.json 就按「每步发射数」切步）
python -m tools.journal_summary <journal.bin 或所在目录> [--steps <证据目录>/ledger.json] [--json <输出>]
# 快判（关口失败之后马上要知道设备出过什么，不细读几 GiB）：只走帧头、细读最后 64 条，打一个词 device_fault｜stuck｜torn｜job_fault｜rejected｜clean｜none
python -m tools.journal_summary --state <日志或目录> [<日志或目录> …]
# 性能档（上板用：不跑 CPU 那一遍、不判卷，参照可以不跑）：发射日志成组落盘（--journal-sync group --journal-sync-ms 50，只用于计时与性能跑），没有参照记录时全栈驱动
# 用 --profile 造提示词集；写完按步汇总：每步墙钟、主机与设备时间（发射日志里的 total_ns 与 device_ns）、按 kernel 族拆的设备时间，解码按批大小、预填充按长度，并排比几个窗口深度
VLLM_PLUGINS=dope python -m tools.full_stack_driver --backend dort … --journal <日志基目录> --journal-sync group --journal-sync-ms 50 --batch-window 2 --profile qwen3-8b --cases alone,concurrent --model <模型目录> --evidence <证据目录>
python -m tools.perf_summary summarize --run <证据目录> --journals <日志基目录> --cases alone,concurrent --label bw2 --json <输出>.json --text <输出>.txt
python -m tools.perf_summary compare <bw2 的 JSON> <bw4 的 JSON> --text <并排>.txt
# 整图解码（M19 上板）：全栈驱动加 --graph decode（要同时给 --journal：重放次数从发射日志里数），参照照旧逐次发射；判卷加 --graph decode 多判 GRAPH
VLLM_PLUGINS=dope python -m tools.full_stack_driver --backend dort … --journal <日志基目录> --batch-window 2 --graph decode --cases alone,concurrent --model <模型目录> --evidence <证据目录>
python -m tools.accept_per_op judge <证据目录> --graph decode
# 权重预打包与 dort 启动流带（预打包上板）：平台选项 prepack 缺省开（linear），全栈驱动的 --prepack 缺省也是 linear，关要显式给 --prepack off（两档驱动都显式写进引擎配置）；
# 判卷加 --prepack linear|off 要求某一档并判 PREPACK（不给就按记录里的实测判）、--band on|off 多判 BAND（启动流带的环境变量 DORT_LAUNCH_BAND 由窗口给全栈进程）
VLLM_PLUGINS=dope python -m tools.full_stack_driver --backend dort … --prepack linear --cases alone,concurrent --model <模型目录> --evidence <证据目录>
python -m tools.accept_per_op judge <证据目录> --prepack linear --band off
# 词嵌入表留在主机（省设备内存）：平台选项 embed_table 缺省 device；全栈驱动加 --embed-table host 写进每个情形的引擎配置，记录的 meta.embed_table 写 Worker 报的
# 表字节（留在主机、设备上不占）、常驻输入缓冲字节、设备上量出来的权重与取行步数；参照照旧（表在设备上），取行是精确拷贝，R1 照现行判据逐位比
VLLM_PLUGINS=dope python -m tools.full_stack_driver --backend dort … --embed-table host --graph decode --cases alone,concurrent --model <模型目录> --evidence <证据目录>
# 判卷加 --embed-table host 多判 EMBED：各情形 Worker 报的 meta.embed_table；「主机读」里的 embed_table 按设计认下（不是回退），次数、字节与实测对得上；
# 表要恰好等于按模型配置算出的字节数（词表行数补到 64 的倍数 × 隐藏宽 × 元素字节数），设备上少的（探测 device-info.json 的权重进池减实测的设备权重、减常驻缓冲）
# 与它相差不超过 32 MiB。不给这个参数，判卷与以前一字不差
python -m tools.accept_per_op judge <证据目录> --embed-table host
# 按层放置（几颗芯粒的板）：平台选项 placement 缺省 off；全栈驱动加 --placement layers --placement-chips N（假后端照它建几颗芯粒的假板，真板上几颗芯粒由板子报、Worker 再核），
# 每颗芯粒的容量不给就取池区（可给 --placement-chip-mib），--placement-split 显式给每颗芯粒几层；没显式给上下文长度就取算出的上限（各情形的并发与一步的 token 数不同，上限也不同，
# 所以 KV 用 --kv-budget window 按芯粒算）；记录的 meta.placement 写 Worker 报的计划与实测（每层在哪颗芯粒、上下文上限与定了它的芯粒、各芯粒的计划、装模型时每颗芯粒上
# 多分配的字节、每颗芯粒上放了几层的 KV）；参照照旧，R1 照现行判据逐位比
VLLM_PLUGINS=dope python -m tools.full_stack_driver --backend dort … --kv-budget window --placement layers --placement-chips 2 --cases alone,concurrent --model <模型目录> --evidence <证据目录>
# 判卷加 --placement layers --placement-chips N 多判 PLACEMENT：各情形 Worker 报的 meta.placement；每颗芯粒上实际放了 KV 的层数与计划一致、至少用到两颗芯粒；
# 注意力一节所有部分零回退（不分芯粒，按全部判）；参照是单芯粒的（R1 照旧逐位）。不给这两个参数，判卷与以前一字不差
python -m tools.accept_per_op judge <证据目录> --placement layers --placement-chips 2
# 同一窗里第二遍复用第一遍的参照（条件写死、不同就重算）：先算输入，再复用或盖章
python -m tools.reference_reuse inputs --model <模型目录> --profile qwen3-8b --cases alone,concurrent --attention kernel --backend dort --cpu-report yes --stack <栈标识> --tree <提交> --out <inputs.json>
python -m tools.reference_reuse reuse --inputs <inputs.json> --runs-root <runs 目录> --ev <本次的 ev 目录> --current-run <本次的戳>
# 判卷：读证据目录（约定见 tools/accept_per_op.py 的头注），退出码 0 合格、1 不合格、2 用法出错
python -m tools.accept_per_op judge <证据目录> [--require-zero-fallbacks]
# 子集判卷：只判单请求加几个情形（首项必须是 alone），判决标 complete=false、列出未判的情形，不是全量验收
python -m tools.accept_per_op judge <证据目录> --cases alone,concurrent
```

参照驱动缺权重、缺配置、提示词放不进 `max_model_len`、平台插件没装，都明确报错，不编数据。判卷脚本只读文件，不需要 torch 与 vLLM。
提示词集有三种：`qwen3-8b`（长度到 128、每条 32 个 token）、`micro`（微型模型的）与 `qwen3-8b-short`（Qwen3-8B 的缩短版：长度 4 与 17、每条 4 个 token，不到完整版的九分之一的 token 步，
给真板上每一步要几秒到几十秒的头一个窗口先过一遍整条路用）；缩短版**不是板上首亮要的那一份（`qwen3-8b`）**，判卷只在显式 `--profile qwen3-8b-short` 时认它（没给就不收），判决里写明这一点。
参照驱动的缺省设备是 `dope`：R1 只认设备上的参照（逐元素算子在设备上与 CPU 逐位相同只是碰巧，归约类算子搬上设备后累加次序与 CPU 不同、差几个 ulp），
缺省是 cpu 的话每份没写设备的参照都会被 R1 拒；所以只在 CPU 上跑的调用方要显式写 `--device cpu`（Python 里 `run_reference(..., device="cpu")`）。设备模式开真板（`--backend dort`）
的参数、窗口闸与全栈驱动是同一份（`--board`、`--board-lock`、`--journal`、`--pool-mib`、`--batch-window`、`--yes-open-board` 加环境变量 `DOPEADAPTER_BOARD_WINDOW=yes`），两边的 `--allow-pending` 要给同样的值；
证据目录里 `reference_cpu.json` 带 `meta.vs_device`（token 序列是否相同、不同的行数、最大绝对与相对误差、最大 bf16 ulp，另有逐行统计、分叉处两个 token 在两行里的值差，与每一步两边各自的前 5 名，报告第 3 版）。
**R3（设备对 CPU，只在后端是 `dort` 的判卷里判）**：R1 比的是同一块板上的被测与参照，两边同用一份设备 kernel，kernel 错编时两边错得一模一样、R1 照样逐位相同，只有对 CPU 上同一份模型的结果才看得出来。判据：每个摘要不同的行，最大绝对差除以 CPU 那一行的最大绝对值不超过 3%；每条提示词第一次分叉处，设备选的 token 要在 CPU 那一步的前 5 名里、CPU 选的也要在设备那一步的前 5 名里（vLLM `check_logprobs_close`，取 5 个 logprobs；两个方向都要，分叉之后的行不比，两个 token 差几个 ulp 只作说明、不卡关）；超了不合格，原因写「设备与 CPU 偏差超界」并列出最坏的几行。判卷按两份记录里的 token 与摘要重算哪些行不同、哪里分叉，核名次表每一步的第 1 名就是选出来的 token，与报告对上才收；没有这份报告（`--no-cpu-report`）、报告格式不认、名次表缺了或对不上记录都不合格，不当作没有偏差（第 2 版的旧报告没有名次：没有分叉按行偏差判，有分叉判「证据不足」）。假后端上照旧只转述进说明行、不当门；`judge --cpu-gate on` 不论后端都判（预演整条窗口流程用），没有关掉它的办法。界限在 `tools/cpu_report.py`。CPU 那一遍开跑前先核主机可用内存（权重字节的 1.25 倍加 2 GiB，Qwen3-8B 约 21 GiB；板机没有 swap，内核会杀占用最大的进程），不够就在碰设备之前拒绝；转到 CPU 那一遍时命令行打一行带标记 `[phase:cpu-pass]` 的话并立即 flush（窗口脚本的「发射日志不增长」卡住检测认它：CPU 那一遍不碰设备、日志不再增长）。
全栈驱动同样：没有参照记录、没有模型、引擎起不来（例如严格回退下计算算子被拒、设备算子路径要的编译工具链没装：`NotImplementedError`、`ToolchainMissing` 会出现在该情形的日志里，报告里单挑出来）、Worker 没写出摘要文件或覆盖账，都点名情形与原因、退出码非 0；
证据目录里已有这几个情形的旧文件就拒绝（旧证据不覆盖）。分块那一组把 8 条一起提交（靠 64 个 token 的预算切开后面的请求，原因见 `tools/full_stack_driver.py` 的头注）。
只跑一部分情形（`--cases`）时，覆盖账只合并跑了的那几个，并写明「合并的情形」，用子集判卷；跑完会打出该用的判卷命令。
**权重预打包**（平台选项 `prepack`，缺省 `"linear"`；全栈驱动的 `--prepack` 缺省也是 `linear`，即产品配置，关要显式给 `--prepack off`）：全栈驱动把这一档写进每个情形的引擎配置并转给子进程，
**两档都显式写**（关也写 `off`：平台缺省是开，不写就成了开），显式给了值，结果与哪一边的缺省无关；参照驱动的两遍也显式写 `off`（参照不经 Worker、不装挂点）。每一遍（开着或关着）跑完、关停之前经 `collective_rpc("prepack_state")` 向 Worker 问**实测**，写进记录的
`meta.prepack`（`mode`、`packed_layers`、`emptied_weights`、`packable_layers`、`linear_layers`、按类别的数；`packable_layers` 是 Worker 按打包时用的那个判据数的可打包层数，关着是 `None`）。
判卷多判一条 **PREPACK**，开着（`linear`）时按实测比三条：模式与要求的一致、`packed_layers` 等于 `packable_layers`（少了是漏打；一层也打不了包的模型 0 对 0，合格）、`emptied_weights` 等于 `packed_layers`；
另外打包层数不超过线性层数、各情形一致、关着时一层也不该被打包；`--prepack linear|off` 要求某一档（记录里没有事实或模式不符不合格）；没有 `meta.prepack` 又没人要求时不出这一条。参照照旧（CPU 加逐次发射），与它无关。
**dort 启动流带**（单芯粒作业的启动流放进 hostRT 保留带；环境变量 `DORT_LAUNCH_BAND`，缺省开、`off` 关）：判卷的 `--band on|off` 多判 **BAND**，凭 dort（hl/launch-band c4a5cb7）打开真板时 INFO 级打的一行读实际状态
（`tools/dort_band.py`，日志是每个情形的 `runs/<情形>.log`）：要开要有「启动流带：开（板键 …）」，要关要有「启动流带：关（原因：环境变量 DORT_LAUNCH_BAND=off）」，其余一律不合格——没有这一行、行与档不符、
关的原因是带锁拿不到或另有进程开着这块板（带想开而没开成）；多次打开时每一行都要符合。
**参照复用**（`tools/reference_reuse.py`）：参照与预打包、启动流带都无关，同一窗里先后几遍的参照是同一份；`reuse` 在 `runs/` 里找最新的旧参照，指纹（模型每个文件的字节哈希、提示词与 `max_tokens` 的哈希、情形、采样参数，
加注意力档、融合批、窗口深度、后端、有没有 CPU 那一遍、工具链栈、同步的提交）相同、且旧参照记录本身也对得上（不只信指纹文件）才拿，否则重算。
性能汇总的 `summarize --group <组名>` 把同一个窗口深度、同一种整图模式的几份汇总归一组；`render_compare` 另加「档位对照」：同组里**按实测**（预打包看 `meta.prepack`、带看 dort 那一行，不看标签）不同档的排成 A、B、C，
每个解码批大小一段，列墙钟、tokens/s、设备忙、在途但设备没在忙、没有发射在途的主机时间、mm 族设备时间、每作业设备时间的中位；整图档拆不出 mm 与每作业的时间，指到逐次发射那一组；录放对照只在同一档之内配对。
预打包的档与判卷的 PREPACK 同一套实测比法：linear 且打包的层数等于可打包的层数、换空的层数等于打包的层数是「开」，可打包 0 层是「开（无可打包的层）」（另成一档，不算坏），
漏打、对不上或缺了可打包的层数（改判据之前的驱动写的事实）是「坏」——不进对照，点名是哪一项；off 照旧是「关」。
**整图解码**（M19 上板，判卷档）：全栈驱动的 `--graph decode` 把平台选项 `graph="decode"` 写进每个情形的引擎配置（整图只录解码，抓图的档位是 1 到并发上限的每个批大小），参照照旧逐次发射；要同时给 `--journal`，
每个情形跑完（引擎关停、设备层关了、日志落盘之后）把整图的事实写进记录的 `meta.graph`：`mode`、`captured`（抓成的档位，问 Worker 新加的 `graph_state`）、`uncapturable`（抓不下来的档位与原因，这些批大小退回逐次发射）、
`journal`（发射日志里重放的开始、结束、成功次数与条目、作业数，`tools.journal_summary` 的 `replays` 一节）。判卷的 `judge --graph decode` 多判一条 **GRAPH**：R1、R2、LEDGER、R3 照现行判据，不为整图放宽
（全栈结果对的还是逐次发射的参照，一位不同就是 R1 不合格）；另外核日志里确有重放记录且次数大于 0（一次也没放不合格，说明是逐次发射跑出来的，不是整图的证据）、抓不下来的档位个数与原因写进说明、
重放数与批里每个请求都只排一个 token 的均匀解码步（落在抓成的档位上的）对得上（多了不合格，少而大于 0 只写说明）。被判记录里有 `meta.graph`，或给了 `--graph decode`（没有事实不当成没开整图），就判 GRAPH；参照记录不看。
`tools.journal_summary` 与 `tools.perf_summary` 都认图重放的帧（种类 3、4）：一次重放按它的条目数记发射（设备层的 `stats()["launches"]` 同一口径），kernel 名 `graph_replay`；
几份性能汇总并排、其中有整图与逐次发射各一份时，`render_compare` 另加一段「录放对照」，把墙钟差拆成设备忙、在途但设备没在忙（提交、轮询、搬运）、没有发射在途的主机时间（Python、采样、调度）三项的差。
**性能档**不判卷：证据目录里没有 `reference.json` 时给 `--profile micro|qwen3-8b|qwen3-8b-short`（与参照驱动同名选项同一个意思），提示词集按它造、写成证据目录里的 `prompt_set.json`（有参照时不许同时给；已有的与它不一样就拒），
写完提示的是性能汇总的命令。发射日志默认逐次落盘（每次发射碰设备之前 `fdatasync`，判卷的证据用这一种）；`--journal-sync group [--journal-sync-ms N]` 改成成组落盘（`fdatasync` 至多每 N 毫秒一次，缺省 50），
只用于计时与性能跑，要先给 `--journal`，值记进记录的 `meta`。`tools/perf_summary.py` 把每个情形的发射日志按覆盖账的「每步发射数」切成步，对 Worker 的摘要文件分出预填充与解码，汇总每步墙钟、
设备忙（设备自报的 `device_ns` 之和）、发射在途（各发射调用 [提交, 提交加整次调用耗时] 区间的并集，流水的批互相重叠不算两遍）、没有发射在途的主机时间（Python、vLLM、torch-dope、采样、调度，设备空着）、
各调用的主机耗时（`guard_ns`、`backend_ns`、余下的日志与别的开销）、按 kernel 族拆的设备时间，以及批 1、批 8 的 tokens/s 与各长度预填充的用时；
提交时刻是墙上的钟，校时会往回跳，往回跳的那一段用前一个发射自己的耗时补，汇总里报补了几次（补过的步墙钟是补出来的，不是量出来的）；
日志不干净（撕裂、有开始没结束、结局不是 ok）就拒。`judge --skip-r3 "理由"` 是性能档的 R1 复核用的显式口子（那一轮没有 CPU 那一遍）：判决与结论里写明「R3 没判」，不当成板上的验收。
真板一路（`--backend dort`）开真板一个参数也不替人默认：板号、绝对路径的板锁（不收 `env`、`external` 与相对路径）、发射日志的基目录（每个情形用 `<基目录>/<情形>`，要是新的）、池区、
KV 预算（`--kv-mib` 用户给 KV 的 MiB 数、引擎直接用不剖析，或 `--kv-budget`，只给一个）与要跑的情形，缺哪个都在起任何子进程之前拒绝（退出码 2）；`--kv-mib`、`--kv-budget`、`--journal`
假后端也能用，先在假后端上把同一套流程走通。窗口闸两样都要：`--yes-open-board` 与环境变量 `DOPEADAPTER_BOARD_WINDOW=yes`（恰好 `yes`），子进程里再核一遍，缺哪个都拒、设备一件也不碰。
板上任一情形失败就停：后面的情形不跑、不重试，也不合并覆盖账。记录的 `meta` 另记 `backend`、`board`、`pool_mib`、KV 预算与这个情形的日志目录。
`--batch-window N`（探测、参照、全栈三个驱动都认；N 是正整数，上限由核心门面核）：多作业发射与逐作业批量发射同时在途的作业至多几个，原样交给门面的 `batch_window`；不给就不替人给、取核心的缺省，
给了就记进记录的 `meta.batch_window`（参照与每个情形的全栈记录都有），探测还核设备层自己报的 `info()["batch_window"]` 就是要的那个值、不是就不往下走（`device-info.json` 的 `requested` 记要的、`info` 记设备层报的）。
窗口深度只改作业提交的排布、不改作业的结果（核心在板上验过各项输出与逐个发射逐位相同）；参照与全栈两边给同一个值，证据里两边才是同一种排布，判卷不核两边的值是否一致。
超时（`--timeout`，缺省每个情形 3600 秒，真板上几个小时的情形要自己给）与驱动自己被 Ctrl-C、SIGTERM 打断时，情形的子进程组先收 SIGINT（等 90 秒）、不退再收 SIGTERM（等 60 秒），
不 `kill -9` 在飞的作业（杀一个正在跑作业的进程可能把设备留在脏状态）；两级温和的信号都没用：假后端才 SIGKILL，真板不杀、进程组留着，退出码 3（卡死，现场保留）；被打断是 130。
回退模式由环境变量 `TORCH_DOPE_FALLBACK`、`TORCH_DOPE_FALLBACK_ALLOW` 定，注意力 forward 整进程走主机首版由 `VLLM_DOPE_ATTN_HOST_FORWARD=1` 定（只给新旧两版的差异报告与测试用），都原样带进子进程、记进记录的 `meta.fallback_env`
（参照驱动那一侧的记录里同样有，证据里看得出两边这一轮走的是哪条路）；放行名单是项目定的、不由驱动产出（`tools/export_allowlist.py` 导出），`--allowlist` 给了才拷进证据目录。
假后端用参考闭包执行由环境变量 `TRITON_DOPE_FAKE_REFERENCE` 定（要在起驱动之前放进环境，子进程与 Worker 才继承得到），记进记录的 `meta`。

全栈那边的每步摘要不经引擎的输出结构带回：选项 `digest_logits` 加 `digest_report`（`additional_config["dope"]` 里）让 Worker 进程自己把每步每个请求的摘要写进它的 JSONL
（`<digest_report 去掉后缀>.rank<N>.jsonl`，每步、批里每个请求一行 `{"step", "req_id", "digest", "num_tokens"}`；分块预填充中没采到 token 的请求 `digest` 是 null），
判卷脚本读入时按请求号和记录里的 `request_ids` 对上，也从这份文件看出这次运行真的怎么调度的（同一步批里几个请求、预填充被切成几块、各请求第一次被调度的先后）：
全栈的记录一律要有 `request_ids` 与这份文件，单请求、并发、分块、前缀缓存命中、打乱次序五种情形都凭它证明真的发生了，不收内联摘要。
覆盖账的放行名单分三组：`base`（随包缺省放行）、`per_op_v0`（长期）与 `pending_device_v0`（临时，等计算算子搬上设备、每项注明由谁撤出）；落在最后一组的回退在判决里单列，`--require-empty-pending` 要求它为空；
判决的 JSON 另按三组汇总回退次数。覆盖账的「设备计数器」是设备层自己的累计计数与具名计数器：账里 `triton.reference_images` 或 `triton.reference_launches` 大于零，判决的说明行就写明
「执行用的是参考闭包，不是设备证据」；核心自己数的 `torch.fallbacks` 要等于「回退」一节各算子次数之和，对不上就不合格并点名差多少；
全栈记录里的 `meta.allow_pending` 同样如实写进说明行（被判的情形记录里的 `meta.backend` 全是 `dort` 就按真板说：放行了 pending 的构造、判合格不改能力表里它们的状态；没有这一项的旧证据、各情形不一致的，照假后端那句说）；判决里固定写明一句：判合格只证明运行器、调度、KV 管理、替身、采样这一层与参照逐位相同，不证明设备上的 kernel 是对的。

子集判卷（`--cases alone,concurrent`）是为只来得及跑单请求与 8 条并发的窗口准备的：首项必须是 `alone`（R1 拿它对参照、R2 的其余情形都与它比），至少再给一个要对比的情形，情形不认识、重复、
只有 `alone` 是用法错（退出码 2）。判决带 `cases`（判了哪些）、`unjudged`（没判哪些）与 `complete: false`，结论写「子集合格（判了…；未判…，不是全量验收）」，R2 与覆盖账的标题也带「子集」；
**子集合格不是调度不变的全部证明**。没判的情形不读；覆盖账只核被判情形的账：每步发射数的项数对着被判情形的 Worker 摘要文件的采样步数合计，`ledger.json` 里的「合并的情形」要与被判的情形是同一批，
多一个、少一个都不合格（五个情形的账拿不去凑子集，反过来也一样）。子集判卷必须有这一项；全量判卷没有照旧（旧证据目录没有它），有就必须正好是五个。五个情形都点名就是全量判卷。

## 多模型回归

`tools/model_regression/`：把 16 个模型（加参照行 Qwen3-8B）在当前栈上按 T0 至 T4 自动判档，可重跑，出档位表。随仓带每个模型的真实 `config.json`（只放配置，不放权重），缩成 2 层、词表 4096、MoE 缩专家数后，用 vLLM 的假权重加载在假后端上起真引擎，两条提示各出 3 个 token，每一步之后取一份回退快照。

- T0 起得来（允许绕法：回退全放，或 `tools/model_regression/hooks/` 里的本地钩子，只给回归工具用、不进产品路径）；T1 严格模式、不带钩子（vLLM 自己的配置项除外）；T2 稳态与初始化期的回退都落在参照行已有的那几项里、注意力在设备上；T3 判卷：假权重的随机检查点上 alone 与 concurrent 两个情形的 R1、R2、LEDGER 合格（五情形全量在假后端上太慢，留给板上）；T4 板上窗口完整五情形的判卷结论。档是累进的。T3 有一条标定：参照行 Qwen3-8B（板上判过卷）在同一次运行里 T3 不合格，说明假后端在真实维度上的这条路本身判不了，这次运行所有模型的 T3 记「不可判」（不算红、不授档，读数留着），根因修好之前假后端的 T3 只出读数、不当门。
- 缺数据报缺、不补不编；量出来是红的就如实标红。同一输入重跑，`tiers.md` 逐字相同（生成时间除外）。

```bash
# 在装了 vLLM 与真工具链的 Linux 上：起引擎、写运行记录（每个模型一个子进程，--jobs 控并行度）
VLLM_PLUGINS=dope python -m tools.model_regression run --out <运行目录> [--models 键,键|all] [--jobs 2] [--machine 标签] [--baseline-json 通道基线.json]
# T2 已过的模型按判卷协议判 alone 与 concurrent 两个情形的 R1、R2、LEDGER（--reuse 续跑：权重、参照、放行名单已有就不重做）
VLLM_PLUGINS=dope python -m tools.model_regression t3 --out <运行目录>
# MoE 走路线 B（专家打包、dope::packed_moe，原生的专家件在这条路上）另判一份：两个驱动同带 --moe route_b，结果落在 t3-route_b，缺省那份不动
VLLM_PLUGINS=dope TORCH_DOPE_NATIVE=only python -m tools.model_regression t3 --out <运行目录> --models qwen3_30b_a3b --moe route_b
# 板上窗口的证据显式登记（哪个窗口算哪个模型的 T4 由人选），再出表；--previous 与上一次比，退步退出码 1
python -m tools.model_regression board-evidence --model <键> --window-dir <窗口目录> --out <证据>.json
python -m tools.model_regression report <运行目录> [--board-evidence <证据>.json …] [--previous <上一次的 tiers.json>]
```

## 目录

| 路径 | 内容 |
|---|---|
| `vllm_dope/` | 插件：平台、Worker、V2 运行器与垫片（`runner/`）、十七个内核的 torch 替身（`standins/`）、注意力后端（`attention/`）、融合算子与 MoE 方法（`layers/`）、选项解析、采样参数支持面、判卷比较器 |
| `tools/` | 判卷：参照驱动（`reference_driver.py`）、全栈驱动（`full_stack_driver.py`）、放行名单导出（`export_allowlist.py`）、判卷脚本（`accept_per_op.py`）、提示词集（`prompt_set.py`）、记录文件格式（`records.py`）、设备对 CPU 报告的界限（`cpu_report.py`）；上板窗口用的：设备探测与 KV 预算（`board_probe.py`）、发射日志摘要（`journal_summary.py`） |
| `tools/model_regression/` | 多模型回归：模型表与缩配置、驱动、编排、判档、T3 接判卷、板上证据登记、档位表（上一节） |
| `tests/` | 测试 |
| `upstream-verified.json` | 最后验证过的 vLLM、torch 与 Triton 版本 |
| `VENDORED.md` | 复制自上游的代码的出处与许可（现在登记的：测试里用的上游纯 torch 注意力参照 `ref_paged_attn`） |

## 许可

内部专有软件，见 `LICENSE`；`VENDORED.md` 登记的文件（如果有）保留各自的上游许可。
