p="tests/test_device_block_tables_chain.py"; s=open(p).read()
def sub(a,b):
    global s; assert a in s, a; s=s.replace(a,b,1)
sub("""    "standin_alone": {"device": False, "graph": "off", "seqs": 1},
}""","""    "standin_alone": {"device": False, "graph": "off", "seqs": 1},
    # 主机输入（`vllm_dope.runner.host_inputs`，缺省开）关掉：位置、序列长度、槽位映射、「采到几个、拒了几个」照旧在设备上发射 kernel
    "device_kernels": {"device": True, "graph": "off", "seqs": 4, "host_inputs": "0"},
}""")
sub("""    return {name: dict(run_in_vllm(SOURCE, args=args, env=env, timeout=3600.0).result) for name, args in RUNS.items()}""",
"""    return {
        name: dict(
            run_in_vllm(
                SOURCE,
                args=args,
                env={**env, **({"VLLM_DOPE_HOST_INPUTS": args["host_inputs"]} if "host_inputs" in args else {})},
                timeout=3600.0,
            ).result
        )
        for name, args in RUNS.items()
    }""")
sub("""(("standin", ("device", "device_graph")), ("standin_alone", ("device_alone",)))""","""(
        ("standin", ("device", "device_graph", "device_kernels")),
        ("standin_alone", ("device_alone",)),
    )""")
sub("""    for name in ("device", "device_graph", "device_alone"):
        run = runs[name]
        assert standin not in run["hits"], f"{name}：{run['hits']}"
        state, kernel = run["state"][part], run["kernel"][part]
        assert state["device"] > 0 and state["fell_back"] == 0, (name, state)""",
"""    for name in ("device", "device_graph", "device_alone", "device_kernels"):
        run = runs[name]
        assert standin not in run["hits"], f"{name}：{run['hits']}"
        state, kernel = run["state"][part], run["kernel"][part]
        # 缺省时主机已知的值由运行器在主机上写（`host` 计数，K 路），不落回替身；关了主机输入的那一遍要在设备上发射 kernel
        done = state["device"] if name == "device_kernels" else state["device"] + state.get("host", 0)
        assert done > 0 and state["fell_back"] == 0, (name, state)""")
open(p,"w").write(s)
