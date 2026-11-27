import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "tests/test_tp_moe.py"; s = p.read_text()
old = '''def test_a_w8a8_step_that_is_not_all_decoding_is_neither_padded_nor_cut(monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any]) -> None:
    """预填（含与解码混排的步）照旧走预填件：补行、切段只给全解码的步。"""
    cut, _ = tp_moe.expert_cut(8, 1024, 256, 4)
    assert cut is not None
    native = W8a8Stub(ledger, "decode", 3)
    spec = tp_moe.TpExperts(cut=cut, kind="w8a8", w13=torch.empty(0), w2=torch.empty(0))
    monkeypatch.setattr(tp_moe, "_decode_step", lambda: False)
    assert tp_moe._w8a8_padded(native, spec, torch.zeros((3, 1024)), torch.zeros((3, 10)), torch.zeros((3, 10))) is None
    assert tp_moe._w8a8_chunked(native, spec, torch.zeros((20, 1024)), torch.zeros((20, 10)), torch.zeros((20, 10))) is None
    monkeypatch.undo()
    assert tp_moe._decode_step() is False, "不在 vLLM 的前向里：当作不是全解码"'''
new = '''def test_a_w8a8_step_that_is_not_all_decoding_is_neither_padded_nor_cut_when_prefill_chunks_is_off(
    monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any]
) -> None:
    """`VLLM_DOPE_TP_MOE_PREFILL_CHUNKS=0`：预填（含与解码混排的步）照旧走预填件，补行、切段只给全解码的步。"""
    cut, _ = tp_moe.expert_cut(8, 1024, 256, 4)
    assert cut is not None
    native = W8a8Stub(ledger, "decode", 3)
    spec = tp_moe.TpExperts(cut=cut, kind="w8a8", w13=torch.empty(0), w2=torch.empty(0))
    monkeypatch.setattr(tp_moe, "_decode_step", lambda: False)
    monkeypatch.setenv(tp_moe.PREFILL_CHUNKS_ENV, "0")
    assert tp_moe._w8a8_padded(native, spec, torch.zeros((3, 1024)), torch.zeros((3, 10)), torch.zeros((3, 10))) is None
    assert tp_moe._w8a8_chunked(native, spec, torch.zeros((20, 1024)), torch.zeros((20, 10)), torch.zeros((20, 10))) is None
    monkeypatch.undo()
    assert tp_moe._decode_step() is False, "不在 vLLM 的前向里：当作不是全解码"


@pytest.mark.parametrize(("tokens", "planned"), [(3, [4]), (13, [16]), (17, [16, 1]), (24, [16, 8]), (40, [16, 16, 8]), (64, [16, 16, 16, 16])])
def test_a_short_w8a8_prefill_is_padded_or_cut_like_a_decode_up_to_the_prefill_chunks(
    monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any], tokens: int, planned: list[int]
) -> None:
    """行数少的预填（缺省不超过 4 段 × 16 行）也走解码件：补到上一档、按 16 行切段，交回的是真行、按行拼回。"""
    monkeypatch.setattr(tp_moe, "_decode_step", lambda: False)
    monkeypatch.delenv(tp_moe.PREFILL_CHUNKS_ENV, raising=False)
    chips = 4
    cut, _ = tp_moe.expert_cut(8, 1024, 256, chips)
    assert cut is not None
    native = W8a8Stub(ledger, "decode", tokens)
    seen: list[int] = []
    plan = native.tp_plan

    def counting(x: Any, wts: Any, ids: Any, **kwargs: Any) -> Any:
        seen.append(int(x.shape[0]))
        assert wts.storage_offset() == 0 and ids.storage_offset() == 0
        return plan(x, wts, ids, **kwargs)

    native.tp_plan = counting  # type: ignore[method-assign]
    monkeypatch.setattr(tp_moe, "_native_moe", lambda: native)
    monkeypatch.setattr(tp_moe, "_PAD_BUFFERS", {})
    spec = tp_moe.TpExperts(cut=cut, kind="w8a8", w13=torch.empty(0), w2=torch.empty(0))
    x = torch.arange(tokens * 1024, dtype=torch.float32).reshape(tokens, 1024).remainder(5).to(torch.bfloat16)
    x[:, 0] = torch.arange(tokens, dtype=torch.bfloat16)
    out = tp_moe.forward(spec, x, torch.rand((tokens, 10)), torch.randint(0, 8, (tokens, 10), dtype=torch.int32))
    assert seen == planned
    rows = x.float().sum(dim=1)
    for c in range(chips):
        assert torch.equal(out[:, 256 * c : 256 * (c + 1)].float(), (rows[:, None] + c).to(torch.bfloat16).float().expand(tokens, 256))


def test_a_w8a8_prefill_above_the_prefill_chunks_keeps_the_prefill_kernels(monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any]) -> None:
    monkeypatch.setattr(tp_moe, "_decode_step", lambda: False)
    monkeypatch.setenv(tp_moe.PREFILL_CHUNKS_ENV, "2")
    cut, _ = tp_moe.expert_cut(8, 1024, 256, 4)
    assert cut is not None
    native = W8a8Stub(ledger, "decode", 33)
    spec = tp_moe.TpExperts(cut=cut, kind="w8a8", w13=torch.empty(0), w2=torch.empty(0))
    assert tp_moe._w8a8_chunked(native, spec, torch.zeros((33, 1024)), torch.zeros((33, 10)), torch.zeros((33, 10))) is None
    assert tp_moe._w8a8_chunked(native, spec, torch.zeros((32, 1024)), torch.zeros((32, 10)), torch.zeros((32, 10))) is not None'''
assert old in s; s = s.replace(old, new); p.write_text(s); print("ok")
