import pathlib
root = pathlib.Path.home() / "workspace/vllm-397b/wt/perfP"
p = root / "tests/support/fake_engine.py"; s = p.read_text()
s = s.replace('        self.submitted.append(f"wake_up:', '        self.order.append(f"wake_up:', 1)
p.write_text(s)
p = root / "tests/test_full_stack_driver.py"; s = p.read_text()
old = "def test_prefix_hit_runs_the_second_wave_after_the_first_has_finished_and_records_the_hits("
new = '''def test_each_wave_is_added_while_scheduling_is_paused(evidence: pathlib.Path) -> None:
    """多进程引擎的核心收到第一条就排一步：一波要在调度暂停时加齐、再一起放出来（`add_paused`），不然先到的几条先预填，
    调度随两个进程的快慢变（11-25 J1 同配置两遍批 2/4/8 的 token 不同）。前缀命中那种两波的情形每波各暂停一次。"""
    _, (engine,) = run(evidence, "chunked")
    assert engine.order == ["sleep:0:keep", *[str(index) for index in range(COUNT)], "wake_up:scheduling"]
    _, (engine,) = run(evidence, "prefix_hit")
    assert engine.order.count("sleep:0:keep") == 2 and engine.order.count("wake_up:scheduling") == 2
    assert engine.order[0] == "sleep:0:keep" and engine.order[-1] == "wake_up:scheduling"


def test_add_paused_resumes_scheduling_even_when_adding_fails() -> None:
    class Engine:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def sleep(self, level: int = 1, mode: str = "abort") -> None:
            self.calls.append(f"sleep {level} {mode}")

        def add_request(self, name: str, prompt: Any, params: Any) -> str:
            if name == "b":
                raise RuntimeError("boom")
            self.calls.append(name)
            return name + "-x"

        def wake_up(self, tags: list[str] | None = None) -> bool:
            self.calls.append(f"wake {tags}")
            return True

    engine = Engine()
    assert add_paused(engine, [("a", {}, None)]) == (["a-x"], True)
    assert engine.calls == ["sleep 0 keep", "a", "wake ['scheduling']"]
    engine.calls.clear()
    with pytest.raises(RuntimeError, match="boom"):
        add_paused(engine, [("a", {}, None), ("b", {}, None)])
    assert engine.calls[-1] == "wake ['scheduling']"


''' + old
assert s.count(old) == 1
s = s.replace(old, new, 1)
p.write_text(s)
print("ok")
