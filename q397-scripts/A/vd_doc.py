p="vllm_dope/tp_moe.py"; s=open(p).read()
old="FP8（W8A16、块 scale）同样几段，件名带 `_fp8`、另传摊开的 f32 scale（装载时 scale 一律存 f32）。\n"
new=old+"FP8 开了 `VLLM_DOPE_MOE_W8A8=1` 时走 W8A8 原生件（件名带 `_w8`：激活每 128 个一组现场量化成 E4M3、码直进 TU 八位模式，对齐官方 GPU 上的\nW8A8 块 FP8）：码装载时按 TU 八位块序打包（`_pack_w8a8`），层的种类是 `\"w8a8\"`，只有原生这一条路。\n"
assert s.count(old)==1; s=s.replace(old,new); open(p,"w").write(s)
