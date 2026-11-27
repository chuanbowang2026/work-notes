import pathlib
p=pathlib.Path("vllm_dope/tp_moe.py"); s=p.read_text()
def rep(o,n,c=1):
    global s
    assert s.count(o)==c,(o[:60],s.count(o)); s=s.replace(o,n)
rep('_NATIVE_STATS: dict[str, Any] = {"native": 0, "fallback": 0, "reasons": {}}','_NATIVE_STATS: dict[str, Any] = {"native": 0, "fallback": 0, "reasons": {}, "paths": {}}')
rep('''        "reasons": dict(_NATIVE_STATS["reasons"]),
    }''','''
        "native": _NATIVE_STATS["native"],
        "fallback": _NATIVE_STATS["fallback"],
        "reasons": dict(_NATIVE_STATS["reasons"]),
        "paths": dict(_NATIVE_STATS["paths"]),
    }''')
rep('''    _NATIVE_STATS["native"] = _NATIVE_STATS["fallback"] = 0
    _NATIVE_STATS["reasons"].clear()''','''    _NATIVE_STATS["native"] = _NATIVE_STATS["fallback"] = 0
    _NATIVE_STATS["reasons"].clear()
    _NATIVE_STATS["paths"].clear()


def _ran(path: str) -> None:
    _NATIVE_STATS["native"] += 1
    _NATIVE_STATS["paths"][path] = _NATIVE_STATS["paths"].get(path, 0) + 1''')
rep('''        _exchange_back("XE2", ob, out)
        _NATIVE_STATS["native"] += 1
        return out''','''        _exchange_back("XE2", ob, out)
        _ran("decode")
        return out''')
rep('''    _exchange_back("XE2", ob, out)
    _NATIVE_STATS["native"] += 1
    return out[:tokens]''','''    _exchange_back("XE2", ob, out)
    _ran("prefill")
    return out[:tokens]''')
rep("#: 原生件的账：`native` 走原生的层次数，`fallback` 照旧走 FlagGems 的层次数，`reasons` 按原因","#: 原生件的账：`native` 走原生的层次数（`paths` 按解码、预填再拆），`fallback` 照旧走 FlagGems 的层次数，`reasons` 按原因")
p.write_text(s)
p=pathlib.Path("tools/model_regression/drive.py"); s=p.read_text()
rep('''                "reasons": dict(sorted(moe["reasons"].items())),
            }''','''                "reasons": dict(sorted(moe["reasons"].items())),
                "paths": dict(sorted(moe["paths"].items())),
            }''')
p.write_text(s)
p=pathlib.Path("tests/test_tp_moe.py"); s=p.read_text()
rep('''    assert tp_moe.native_stats() == {"native": 1, "fallback": 0, "reasons": {}}''','''    assert tp_moe.native_stats() == {"native": 1, "fallback": 0, "reasons": {}, "paths": {path: 1}}''')
rep('''    assert tp_moe.native_stats() == {"native": 0, "fallback": 1, "reasons": {want: 1}}''','''    assert tp_moe.native_stats() == {"native": 0, "fallback": 1, "reasons": {want: 1}, "paths": {}}''')
rep('''    tp_moe._NATIVE_STATS["native"] = 3
    tp_moe._fallback("fp8")''','''    tp_moe._ran("decode")
    tp_moe._ran("decode")
    tp_moe._ran("prefill")
    tp_moe._fallback("fp8")''')
rep('''    assert snap["moe"] == {"tp_experts": {"runs": 3, "fallback": 1, "reasons": {"fp8": 1}}}''','''    assert snap["moe"] == {
        "tp_experts": {"runs": 3, "fallback": 1, "reasons": {"fp8": 1}, "paths": {"decode": 2, "prefill": 1}}
    }''')
p.write_text(s)
p=pathlib.Path("tests/test_tp_moe_chain.py"); s=p.read_text()
s=s.replace('''assert split["native"] == {"native": 1, "fallback": 0, "reasons": {}}, split["native"]''','''assert split["native"] == {"native": 1, "fallback": 0, "reasons": {}, "paths": {phase: 1}}, split["native"]''')
s=s.replace('''assert split["native"] == {"native": 0, "fallback": 1, "reasons": {"plan": 1}}, split["native"]''','''assert split["native"] == {"native": 0, "fallback": 1, "reasons": {"plan": 1}, "paths": {}}, split["native"]''')
p.write_text(s)
