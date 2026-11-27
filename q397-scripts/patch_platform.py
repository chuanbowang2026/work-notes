import sys
p=sys.argv[1]
s=open(p).read()
anchor='''    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:'''
add='''    @classmethod
    def _align_hybrid_block_size(cls, vllm_config: Any, backend_cls: Any) -> None:
        # 混合模型：上游按「注意力一页不小于状态一页」定块大小（kernel 块的整倍数，如 Qwen3.5-397B 不切分时 2112），本平台的块表聚集、
        # 槽位映射与注意力件按移位算块号、只收 2 的幂。定出来不是 2 的幂就向上取到 2 的幂、再按它对齐一次：上游在块大小已经够大时
        # 不再改它（`block_size < attn_block_size` 才改），只把状态页补到与注意力页一样大（`mamba_page_size_padded`）。
        # 代价是状态页跟着变大（每条序列一页）；切到 16 颗之后一页约 300 个 token 的量，取到 512。
        super()._align_hybrid_block_size(vllm_config, backend_cls)  # type: ignore[misc]
        cache = vllm_config.cache_config
        size = int(cache.block_size)
        if size & (size - 1):
            cache.block_size = 1 << (size - 1).bit_length()
            super()._align_hybrid_block_size(vllm_config, backend_cls)  # type: ignore[misc]

'''
assert s.count(anchor)==1 and '_align_hybrid_block_size' not in s
s=s.replace(anchor, add+anchor)
open(p,'w').write(s)
print("ok")
