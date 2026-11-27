p="tests/test_tp_moe.py"; s=open(p).read()
anchor="def test_a_chips_bf16_pieces_are_packed_without_padding() -> None:"
add='''def test_w8a8_packs_the_codes_in_tu_unit_order_and_spreads_the_block_scales_per_column(monkeypatch: Any) -> None:
    monkeypatch.setattr(tp_moe, "W8A8", True)
    cut, _ = tp_moe.expert_cut(2, 4096, 1024, 16)
    assert cut is not None
    codes13 = torch.randint(0, 256, (2, 2048, 4096), dtype=torch.uint8).view(torch.float8_e4m3fn)
    codes2 = torch.randint(0, 256, (2, 4096, 1024), dtype=torch.uint8).view(torch.float8_e4m3fn)
    s13, s2 = torch.rand(2, 16, 32), torch.rand(2, 32, 8)
    weights = {"w13": codes13, "w2": codes2, "w13s": s13, "w2s": s2}
    pieces = tp_moe.chip_pieces(cut, 5, "fp8", weights, entries_that_hand_back_what_they_get())
    rows = list(range(320, 384)) + list(range(1344, 1408))
    want = codes13[:, rows].view(torch.uint8)  # [E, N = 128, K = 4096]
    got = pieces["w13"].reshape(2, 4096 // 128, 128 // 32, 8, 32, 16)  # [E, K/128, N/32, 8, 32, 16]
    # 元素 (n, k) 在 [k / 128, n / 32, (k % 128) / 16, n % 32, k % 16]
    for n, k in ((0, 0), (63, 4095), (64, 17), (127, 2000), (33, 130)):
        assert torch.equal(got[:, k // 128, n // 32, (k % 128) // 16, n % 32, k % 16], want[:, n, k])
    # 按列摊开的 f32 scale [E, K/128, N]：gate 那 64 列是父块 2、up 那 64 列是父块 10
    assert pieces["w13s"].shape == (2, 32, 128) and pieces["w13s"].dtype == torch.float32
    assert torch.equal(pieces["w13s"][:, :, 0], s13[:, 2]) and torch.equal(pieces["w13s"][:, :, 127], s13[:, 10])
    assert pieces["w2s"].shape == (2, 8, 256)
    assert torch.equal(pieces["w2s"][:, :, 0], s2[:, 10]) and torch.equal(pieces["w2s"][:, :, 255], s2[:, 11])


'''
assert s.count(anchor)==1; s=s.replace(anchor, add+anchor); open(p,"w").write(s)
