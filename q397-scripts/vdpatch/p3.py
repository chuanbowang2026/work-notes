import pathlib
def edit(path, pairs):
    p=pathlib.Path(path); s=p.read_text()
    for o,n in pairs:
        assert s.count(o)==1,(path,o[:70],s.count(o)); s=s.replace(o,n)
    p.write_text(s)
edit("vllm_dope/tp_moe.py",[
('''    pieces = [chip_pieces(cut, chip, kind, weights, entries) for chip in range(cut.chips)]
''','''    pieces = [chip_pieces(cut, chip, kind, weights, entries) for chip in range(cut.chips)]
    if kind == "fp8":
        # 摊开的 scale 一律存 f32（pack_experts_fp8 能存 bf16 时存 bf16）：原生件只收 f32，FlagGems 两种都收，值不变
        for piece in pieces:
            for name in ("w13s", "w2s"):
                if getattr(piece[name], "dtype", None) is not None:
                    piece[name] = piece[name].float().contiguous()
'''),
('''    plan = native.tp_plan(
        x, topk_weights, topk_ids, experts=cut.experts, inter=cut.expert_cols, inter_full=cut.inter, n2=cut.down_cols
    )''','''    plan = native.tp_plan(
        x,
        topk_weights,
        topk_ids,
        experts=cut.experts,
        inter=cut.expert_cols,
        inter_full=cut.inter,
        n2=cut.down_cols,
        kind=spec.kind,
    )'''),
("native.tp_gate_up(plan, x, spec.w13, topk_ids, hb[chip], tab)","native.tp_gate_up(plan, x, spec.w13, topk_ids, hb[chip], tab, spec.w13s)"),
("native.tp_down(plan, h, spec.w2, tab, topk_weights, ysc, ob[chip])","native.tp_down(plan, h, spec.w2, tab, topk_weights, ysc, ob[chip], spec.w2s)"),
("native.tp_gup(plan, x, spec.w13, tables, hb[chip])","native.tp_gup(plan, x, spec.w13, tables, hb[chip], spec.w13s)"),
("native.tp_dnp(plan, h, spec.w2, tables, ys)","native.tp_dnp(plan, h, spec.w2, tables, ys, spec.w2s)"),
('''    if NATIVE:
        if spec.kind == "bf16":
            done = _forward_native(spec, rows_in, topk_weights, topk_ids)
            if done is not None:
                return done
        else:
            _fallback("fp8")''','''    if NATIVE:
        done = _forward_native(spec, rows_in, topk_weights, topk_ids)
        if done is not None:
            return done'''),
("FP8 的切开的专家还没有原生件，照旧 FlagGems（记 `fp8`）。","FP8（W8A16、块 scale）同样几段，件名带 `_fp8`、另传摊开的 f32 scale（装载时 scale 一律存 f32）。"),
])
edit("tests/test_tp_moe.py",[
("    def tp_plan(self, x: Any, wts: Any, ids: Any, *, experts: int, inter: int, inter_full: int, n2: int) -> Any:","    def tp_plan(\n        self, x: Any, wts: Any, ids: Any, *, experts: int, inter: int, inter_full: int, n2: int, kind: str = \"bf16\"\n    ) -> Any:\n        self.kind = kind"),
("    def tp_gate_up(self, plan: Any, x: Any, w13: Any, ids: Any, act: Any, tab: Any) -> None:","    def tp_gate_up(self, plan: Any, x: Any, w13: Any, ids: Any, act: Any, tab: Any, w13s: Any = None) -> None:\n        self.scales.append(w13s)"),
("    def tp_down(self, plan: Any, h: Any, w2: Any, tab: Any, wts: Any, ysc: Any, out: Any) -> None:","    def tp_down(self, plan: Any, h: Any, w2: Any, tab: Any, wts: Any, ysc: Any, out: Any, w2s: Any = None) -> None:\n        self.scales.append(w2s)"),
("    def tp_gup(self, plan: Any, x: Any, w13: Any, tables: Any, act: Any) -> None:","    def tp_gup(self, plan: Any, x: Any, w13: Any, tables: Any, act: Any, w13s: Any = None) -> None:\n        self.scales.append(w13s)"),
("    def tp_dnp(self, plan: Any, h: Any, w2: Any, tables: Any, ys: Any) -> None:","    def tp_dnp(self, plan: Any, h: Any, w2: Any, tables: Any, ys: Any, w2s: Any = None) -> None:\n        self.scales.append(w2s)"),
("        self.calls: list[str] = []","        self.calls: list[str] = []\n        self.scales: list[Any] = []\n        self.kind = \"\""),
('''@pytest.mark.parametrize(("path", "tokens"), [("decode", 2), ("prefill", 20)])
def test_the_native_path_writes_the_same_blocks_and_exchanges_as_flaggems(
    monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any], path: str, tokens: int
) -> None:''','''@pytest.mark.parametrize("kind", ["bf16", "fp8"])
@pytest.mark.parametrize(("path", "tokens"), [("decode", 2), ("prefill", 20)])
def test_the_native_path_writes_the_same_blocks_and_exchanges_as_flaggems(
    monkeypatch: pytest.MonkeyPatch, ledger: dict[str, Any], path: str, tokens: int, kind: str
) -> None:'''),
('''    spec = tp_moe.TpExperts(cut=cut, kind="bf16", w13=torch.empty(0), w2=torch.empty(0))
    x = torch.zeros((tokens, 1024), dtype=torch.bfloat16)
    out = tp_moe.forward(spec, x, torch.zeros((tokens, 10)), torch.zeros((tokens, 10), dtype=torch.int32))
    assert tuple(out.shape) == (tokens, 1024)''','''    scales = (torch.empty(1), torch.empty(2)) if kind == "fp8" else (None, None)
    spec = tp_moe.TpExperts(cut=cut, kind=kind, w13=torch.empty(0), w2=torch.empty(0), w13s=scales[0], w2s=scales[1])
    x = torch.zeros((tokens, 1024), dtype=torch.bfloat16)
    out = tp_moe.forward(spec, x, torch.zeros((tokens, 10)), torch.zeros((tokens, 10), dtype=torch.int32))
    assert tuple(out.shape) == (tokens, 1024)
    # FP8 每段另传 scale（gate_up 是 w13s、down 是 w2s）
    assert native.kind == kind
    assert all(s is scales[0] for s in native.scales[:chips]) and all(s is scales[1] for s in native.scales[chips:])'''),
('''    want = "plan" if kind == "bf16" else "fp8"
''','''    want = "plan"
'''),
])
edit("tests/test_tp_moe_chain.py",[
('''    if native and kind == "bf16" and chips == 16:''','''    if native and chips == 16:'''),
('''        for e in sorted(set(ids.flatten().tolist())):
            w13e = w["w13"][e].double().numpy().reshape(2 * inter, hidden // 64, 64).transpose(1, 0, 2)
            gate, up = kmoe.chain(xv, w13e, 0, inter), kmoe.chain(xv, w13e, inter, inter)
            act = ks1v.bf16_bits_to_f64(ks1v.f64_to_bf16_bits(kmoe.silu_and_mul(gate, up)))
            w2e = w["w2"][e].double().numpy().reshape(hidden, inter // 64, 64).transpose(1, 0, 2)
            ys[e] = ks1v.bf16_bits_to_f64(kmoe.chain(act, w2e, 0, hidden))''','''        def panel(t, n, k):
            return t.double().numpy().reshape(n, k // 64, 64).transpose(1, 0, 2)

        def spread(s, n):
            # 块 scale [N / 128, K / 128] 摊成 [K / 128, N]（FP8 的 chain_fp8 按每 128 个 k、每列取）
            return np.repeat(s.double().numpy(), 128, axis=0)[:n].T

        for e in sorted(set(ids.flatten().tolist())):
            if kind == "bf16":
                w13e, w2e = panel(w["w13"][e], 2 * inter, hidden), panel(w["w2"][e], hidden, inter)
                gate, up = kmoe.chain(xv, w13e, 0, inter), kmoe.chain(xv, w13e, inter, inter)
            else:
                w13e, w2e = panel(w["w13"][e].float(), 2 * inter, hidden), panel(w["w2"][e].float(), hidden, inter)
                s13, s2 = spread(w["w13s"][e], 2 * inter), spread(w["w2s"][e], hidden)
                gate, up = kmoe.chain_fp8(xv, w13e, s13, 0, inter), kmoe.chain_fp8(xv, w13e, s13, inter, inter)
            act = ks1v.bf16_bits_to_f64(ks1v.f64_to_bf16_bits(kmoe.silu_and_mul(gate, up)))
            if kind == "bf16":
                ys[e] = ks1v.bf16_bits_to_f64(kmoe.chain(act, w2e, 0, hidden))
            else:
                ys[e] = ks1v.bf16_bits_to_f64(kmoe.chain_fp8(act, w2e, s2, 0, hidden))'''),
('''    for path in ("routes", "sorted", *(("native",) if kind == "bf16" else ()))''','''    for path in ("routes", "sorted", "native")'''),
])
