p="tests/test_device_block_tables_chain.py"; s=open(p).read()
def sub(a,b):
    global s; assert a in s, a; s=s.replace(a,b,1)
sub("""    return {
        **runner.device_block_tables_state.stats(),""","""    tables = runner.device_block_tables_state
    stats = tables.stats()
    if stats["slots"] is not None:
        stats["slots"]["host"] = tables.slots.host  # 主机写槽位映射的步（K 路主机输入），`stats()` 不列它
    return {
        **stats,""")
sub("""        done = state["device"] if name == "device_kernels" else state["device"] + state.get("host", 0)""",
"""        # 「采到几个、拒了几个」主机确知时不发射不归主机输入开关管，那一项两样都算
        kernels = name == "device_kernels" and part != "sampled"
        done = state["device"] if kernels else state["device"] + state.get("host", 0)""")
open(p,"w").write(s)
