import pathlib
p=pathlib.Path("tools/model_regression/drive.py"); s=p.read_text()
old="""    from vllm_dope.attention import forward_device, kv_write_device

    stats = fallback.stats()"""
assert old in s
s=s.replace(old,"""    from vllm_dope import tp_moe
    from vllm_dope.attention import forward_device, kv_write_device

    stats = fallback.stats()
    moe = tp_moe.native_stats()""")
old="""        "launches": sum(recorder.counts) if recorder is not None else 0,
    }"""
assert old in s
s=s.replace(old,"""        # 板内张量并行切开的专家：走原生件（dopekern 分段件）的层次数、落回 FlagGems 的层次数与原因（见 `vllm_dope.tp_moe`）
        "moe": {
            "tp_experts": {
                "runs": moe["native"],
                "fallback": moe["fallback"],
                "reasons": dict(sorted(moe["reasons"].items())),
            }
        },
        "launches": sum(recorder.counts) if recorder is not None else 0,
    }""")
p.write_text(s)
p=pathlib.Path("tests/test_tp_moe.py"); s=p.read_text()
s+='''

def test_the_regression_snapshot_carries_the_native_and_fallback_counts_of_the_cut_experts() -> None:
    """strict 证据（每步的快照）里直接看得到切开的专家走原生几次、落回 FlagGems 几次与原因。"""
    from tools.model_regression import drive

    tp_moe.reset_native_stats()
    tp_moe._NATIVE_STATS["native"] = 3
    tp_moe._fallback("fp8")
    worker = types.SimpleNamespace(model_runner=types.SimpleNamespace())
    try:
        snap = drive.snapshot(worker)
    finally:
        tp_moe.reset_native_stats()
    assert snap["moe"] == {"tp_experts": {"runs": 3, "fallback": 1, "reasons": {"fp8": 1}}}
'''
p.write_text(s)
