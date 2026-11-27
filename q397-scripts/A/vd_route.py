p="vllm_dope/tp_moe.py"; s=open(p).read()
old='''    if plan.path == "decode":
        rows = plan.act_rows()
        hb = _padded_blocks(chips, rows, cut.expert_cols, x)
'''
new='''    if plan.path == "decode" and spec.kind == "w8a8":
        # W8A8 按路由排（dopekern moe_*_w8t_*）：gate_up 写按路由排的 [R, I/N]（没有槽表），XE1 只交换、不排回，
        # down 直接读按芯粒分块的激活、带加权求和（没有暂存）
        from vllm_dope.tensor_parallel import _exchange, _record

        hb = _padded_blocks(chips, plan.act_rows(), cut.expert_cols, x)
        _paired(_chip_blocks(hb), lambda chip: native.tp_gate_up(plan, x, spec.w13, topk_ids, hb[chip], None, spec.w13s))
        _exchange(hb, "all", _record())
        ob = _padded_blocks(chips, tokens, cut.down_cols, x)
        _paired(
            _chip_blocks(ob),
            lambda chip: native.tp_down_blocked(plan, hb, spec.w2, topk_ids, topk_weights, ob[chip], spec.w2s),
        )
        out = torch.empty((tokens, cut.hidden), dtype=dtype, device=device)
        _exchange_back("XE2", ob, out)
        _ran("decode")
        return out
    if plan.path == "decode":
        rows = plan.act_rows()
        hb = _padded_blocks(chips, rows, cut.expert_cols, x)
'''
assert s.count(old)==1; s=s.replace(old,new); open(p,"w").write(s)
