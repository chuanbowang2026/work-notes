import sys
p=sys.argv[1]
s=open(p).read()
rep=[('''    @triton.jit(do_not_specialize=["ROWS", "PADDED", "STRIDE"])  # type: ignore[untyped-decorator]''','''    @triton.jit(do_not_specialize=["ROWS", "PADDED", "STRIDE", "NOFF"])  # type: ignore[untyped-decorator]'''),
('''        PADDED,
        STRIDE,
''','''        PADDED,
        STRIDE,
        NOFF,
'''),
('''                n = tl.load(nblocks + req)''','''                n = tl.load(nblocks + NOFF + req)'''),
('''    step = 2 if idx_mapping.dtype == torch.int64 else 1
    try:
        _kernel()[(PROGRAMS,)](
            dst,
            src,
            idx_mapping.view(torch.int32),
            num_blocks,
            int(num_reqs),
            int(num_reqs_padded),
            width,''','''    step = 2 if idx_mapping.dtype == torch.int64 else 1
    # 块数表按组排成 `[组数, max_num_reqs]`：第 g 组那一行的起址是 g · max_num_reqs · 4 字节，多组（混合模型的注意力组与状态组）时不一定
    # 在 64 B 上（指针实参要 64 B 对齐）。所以发「从存储起点起」的视图（起址对齐），这一行的偏移由 NOFF 带进去
    noff = int(num_blocks.storage_offset())
    base = num_blocks.as_strided((noff + int(num_blocks.shape[0]),), (1,), 0)
    try:
        _kernel()[(PROGRAMS,)](
            dst,
            src,
            idx_mapping.view(torch.int32),
            base,
            int(num_reqs),
            int(num_reqs_padded),
            width,
            noff,''')]
for a,b in rep:
    assert s.count(a)==1, a[:60]
    s=s.replace(a,b)
open(p,'w').write(s)
print("ok")
