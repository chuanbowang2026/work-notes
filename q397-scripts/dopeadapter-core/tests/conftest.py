"""pytest 全局钩子。

skip 统计：无卡机器上大量 skip 的全绿是虚假信心——每次运行都把 skip 数打在明面上，>0 时逐条列出原因。
包导入路径由 pyproject 的 pythonpath=["python"] 提供，此处不再重复插 sys.path。
"""


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    skipped = terminalreporter.stats.get("skipped", [])
    terminalreporter.write_sep(
        "-", f"skip 统计：{len(skipped)} 条（无卡环境全绿 ≠ 真可用；skip>0 时逐条核对）"
    )
    for rep in skipped:
        reason = rep.longrepr[2] if isinstance(rep.longrepr, tuple) else str(rep.longrepr)
        terminalreporter.write_line(f"  SKIP {rep.nodeid}: {reason}")
