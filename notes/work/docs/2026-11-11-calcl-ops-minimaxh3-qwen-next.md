# 原粒算子库 CalCL 两个分支快照：minimaxh3 / Qwen-next（2026-11-11）

> 来源：王晓阳放在原粒主机 `192.168.20.33:/home/share/wangxiaoyang/{minimaxh3,Qwen-next}.tar`（11-01 12:35）。
> 本地：`~/work/code/repos/_vendor/calcl-20261101/`（tar sha256 前 16 位：minimaxh3 `408b346335545823`、Qwen-next `fbf6b4ed49fa8b12`）；npu-03 `~/vendor/calcl-20261101/`。
> 解包时排除了包里的 `.aws/` 目录（AWS 凭据默认位置，未读内容，已提醒晓阳检查）。只做静态阅读，没运行包内代码。

## 1. 是什么

- **不是模型、不能上板**：没有权重、芯粒程序和模型清单；是原粒算子库 **CalCL 1.0** 的源码（Python 写的 kernel 生成器 `calcl/`、C920 CPU 侧库 `cpu_lib/`、对拍用 golden 与 comparator、测试与文档），要在原粒编译环境（calcc + calemu）里和模型一起编成 calbin 才能跑。
- 没有 `.git`、README 为空；`setup.py` 版本号 1.0。两包约 1700–1800 个文件，10 月后改过的占绝大多数（minimaxh3 1735 个、Qwen-next 1648 个）。
- 两包是**同一代码的两个分支**：133 处文件级差异，主要是 minimaxh3 多出 13 个算子及其 golden / comparator / validator，另有 gemm 反量化、公差、接口表等公共文件改动。

## 2. 算子清单（`calcl/clib/clib_*.py`，一个文件一个 kernel 入口）

合计 **105** 个：两包共有 91、只在 minimaxh3 13、只在 Qwen-next 1。分类按名字和注释归纳（【推断】为主）：

| 类别 | 算子 |
|---|---|
| 矩阵乘 / 线性层 | gemm、gemm_vec_mat、gemm_deq_mat_mat、gemm_deq_vec_mode、prefill_linear、fused2dense、multiply_accumulate |
| 注意力 / KV | flash_attn、kvcache、kv_update_rope、extract_key_value、repeat_kv、state_move、fused_compress_kv、mask、softmax、softmax_external_bool |
| 位置编码 | rope_half、sinusoidal_pos_embedding、**rope_posid_to_sincos**（三轴 position-id 生成 RoPE 表）、**vision_rope_prepare / vision_rope_apply** |
| 线性注意力 / SSM（Qwen3-Next、Qwen3.5 一类） | gated_delta_rule、causal_conv1d、time_decay、weighted_softplus、state_move |
| MoE | moegate、moe_fused_glu、moe_shared_gated_add、topk、fused_mask_topk、fused_topk_row_and_col |
| DeepSeek V4 一类（稀疏索引、hyper-connection、FP8/FP4） | dsv4_index_score、indexer_score、part_indexer、clip_global_index、fused_hc_split_sinkhorn、hc_post、hc_head_post、gated_residual_mean、fp4tofp8、fp8_ue8m0_to_bf16 |
| 归一化 / 激活 | rmsnorm、rms_inv、layernorm、groupnorm、batch_norm、silu、silu_quantization、gelu、sigmoid、rsigmoid、tanh、elu、mish、swish、hard_swish、hard_sigmoid、leakyrelu、prelu、situ、activation_lut、fused_elemwise_relu、clamp_add |
| Embedding | embedding、embedding_dequant、embedding_fused_glu |
| 搬运 / 布局 / 跨芯粒 | datamove_ccu、broadcast_in、gather_tensor、scatter_memory、concat、transpose、pad、hwptn2raw、raw2hwptn、hwptn_reshape、**hwptn2raw_normal_offset、hwptn2raw_with_chunk、flatten_batch_blocks、unflatten_batch_blocks、scatter_multi_seqlens**、update_csr、reduce_add_tensor、**reduce_product** |
| 视觉 / 检测 / 生成（非 LLM） | TransposeConv2d、sparseconv、gen_subsparseconv_rulebook、grid_sample、linear_interpolation、upsample_segchannel、bev_efficient_point2img、fuse_bevfusion_part_nms、sam2_point_embedding、deepseek_ocr_feature_assemble、fuse_SDTimeSteps、**timestep_embedding、scheduler_step、vision_bilinear_indices_weights** |
| 其他 | checksum_hwptn、hw_test、element_wise_mapping、two_in_one_out_new、**selected_ma、gate_residual_update** |

加粗 = 分支特有（除 reduce_product 外都只在 minimaxh3）。

## 3. 两个分支各多了什么

**minimaxh3 独有 13 个**（看名字和注释，对应的模型带视觉分支和类扩散的调度器【推断】）：
- 位置编码：rope_posid_to_sincos（三轴 position-id → sin/cos 表，类似 Qwen-VL 的 M-RoPE）、vision_rope_prepare / vision_rope_apply；
- 视觉：vision_bilinear_indices_weights（双线性插值的索引与权重）；
- 生成 / 调度：timestep_embedding、scheduler_step（运行时 CSR 给长度 C，各核均分 [0, C)，原地更新）；
- 多序列 / batch：flatten_batch_blocks、unflatten_batch_blocks、scatter_multi_seqlens、selected_ma（只写 [0, C)）；
- 残差：gate_residual_update（decode 时 hc 行紧凑存放，prefill 按 512B HWPTN 块）；
- 布局转换：hwptn2raw_normal_offset、hwptn2raw_with_chunk（BF16 分块转换）。

**Qwen-next 独有 1 个**：reduce_product（按维连乘归约）。Qwen3-Next 主体用的 gated_delta_rule、causal_conv1d、moe 等两包都有。

## 4. 和自研栈的关系（只做了名字比对，结论有限）

- 在本地 `calculet/docc`、`complier/calBLAS`、`complier/calDNN` 源码里按完整单词搜算子名：105 个里只有 30 个同名出现（如 moegate 在 docc、gather_tensor 在 calBLAS）。
- **这不等于自研栈缺 75 个算子**：自研栈命名不同（如 docc 里叫 flash_attention、gated_deltanet），实现方式也不同（CalVX 宽指令直接编，不走 CalCL）。准确的"缺哪些"要按功能逐个对，需要 docc / calBLAS 负责人一起看。
- 和自研栈最相关的两条：
  1. **broadcast_in / gather_tensor** 正是原粒新一代 calbin 里的 CPU 插件函数（10-29 自研栈跑 35B 4/16 芯粒卡在这里，后来 DeviceRT 2492d675 用 dlopen 兼容）；这里能看到它们在算子库侧的契约。
  2. DeepSeek V4 一类算子（dsv4_index_score、fused_hc_split_sinkhorn、fp4tofp8 等）原粒也在做，和中天在 16 芯粒上跑的 DeepSeek V4.1 Flash 是同一模型族，可对照两边的算子拆法。

## 5. 后续

- 想测 MiniMax / Qwen-Next 的性能：要原粒给编好的 calbin（带 param_blk、子模型目录、release_manifest.json，注明芯粒数和上下文），不是算子库。
- 想把"自研栈要补哪些算子"做准：拿 §2 的表和 docc 的 kernel 列表按功能对一遍。
