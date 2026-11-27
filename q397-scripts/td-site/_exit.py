"""进程退出前把 PyTorch 自动求导引擎的设备线程收干净。

根因与做法见 ``csrc/python/module.cpp`` 里 ``flush_autograd_workers`` 上面的说明。简单说：在 dope 张量上
做过 backward，引擎就有一条设备线程；它放自己手里最后一个 GraphTask 时要取 GIL，若调用方这时已经走进解释器
的退出阶段，进程就以 SIGABRT 收场（``terminate called without an active exception``），机器忙时碰得到。
这里在 Python 的 ``atexit`` 里（解释器还全活着）调扩展的 ``_flush_autograd_workers``：给设备线程排一个空的
反向任务并等它做完，之后设备线程手里没有带 Python 对象的东西。

只在登记它的那个进程里做：fork 出的子进程里设备线程不在了（引擎的计数是父进程那一刻的拷贝），去等只会挂住；
附着过设备层的进程 fork 出来的子进程本来就不许碰设备。没在 dope 张量上做过 backward、设备层没附着过的进程，
扩展一侧什么也不做（不会为了收尾去起设备线程）。收尾出什么错都不往外抛：退出不能因它出错。
"""

import atexit
import os

_installed = False
_pid = os.getpid()


def flush() -> None:
    """退出前的收尾（``atexit`` 调它）；也可以手动调，幂等。"""
    if os.getpid() != _pid:
        return
    try:
        from torch_dope import _C

        _C._flush_autograd_workers()
    except Exception:  # noqa: BLE001
        pass


def install() -> None:
    """登记 ``atexit`` 收尾（幂等；fork 出的子进程不重登记，它继承的那份在子进程里因进程号不符而不做事）。"""
    global _installed, _pid
    if _installed:
        return
    _installed = True
    _pid = os.getpid()
    atexit.register(flush)
