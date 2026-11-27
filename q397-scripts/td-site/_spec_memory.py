"""编译失败的记忆：键是 Triton 编译缓存用的特化键，记在编译入口。

门卫调 FlagGems 的函数，FlagGems 再发射 Triton 的 JIT kernel；编译被工具链拒收（``AssemblyError``，按类名认，
torch-dope 不 import 它）时，同一个 kernel 的同一个特化再来，不该再跑一遍前端 calcc-triton、calcc、docc。
这里把 ``triton.runtime.jit.JITFunction._do_compile`` 包一层：

- 键是 Triton 的 JIT 在 ``run`` 里算好、传进 ``_do_compile`` 的 ``key``（编译缓存用的那一把：形参类型即
  dtype、constexpr 的值含烘进去的步长、整数实参的可整除性，这些决定要不要重编的量），加上这个 JIT 函数自己的
  ``cache_key``（源码与依赖的哈希）。编出同一个 kernel 的形状共享结局，别的特化各自试一次、失败再记；
- 只记 ``AssemblyError``（按类名认，子类算）。工具链级的失败（``ToolchainFault`` 一类）每次都照实再试、
  照实抛，不记成「这个特化编不过」；成功的也不记（Triton 自己有内存缓存与磁盘缓存）；
- 记住的错再抛时，门卫照旧把它当 assembly 交回退，原因文字不变；函数式与原地版编的是同一个 kernel，
  自然共用；
- 记的是错的一份新建的拷贝（类型、参数与属性，不带堆栈、原因与上下文；拷不了就按类型与参数重建），存着的那个
  对象从来不被抛；每次再抛都新建一个。同一个对象被抛，Python 会把调用栈的 traceback 挂在它身上，它又存在
  进程里：调用方的帧、帧里的模型与设备张量全被钉住，跑完一遍设备进程里还留着。新建的错抛完被接住就没人引用了。

门卫包壳里原来按（dtype、版式）粗记的那份记忆撤了：它会把同一版式、编得过的形状一起拖进回退。

只在装了 Triton 时有意义；没装（macOS）``install`` 什么也不做、返回 ``False``。
"""

import copy
import importlib.util
import threading

_lock = threading.Lock()
_remembered: dict[tuple, BaseException] = {}
_hits = 0


def _is_assembly_error(error: BaseException) -> bool:
    return any(cls.__name__ == "AssemblyError" for cls in type(error).__mro__)


def _fresh(error: BaseException) -> BaseException:
    """同类型、同参数与属性的新异常对象：不带堆栈、原因与上下文。

    ``copy.copy`` 走 ``__reduce_ex__``，按参数再调一遍构造函数；构造函数的形参与 ``args`` 对不上（或这个错拷
    不了）就绕过构造函数：新建一个空对象，装上参数与属性。
    """
    try:
        fresh = copy.copy(error)
    except Exception:
        fresh = type(error).__new__(type(error))
        BaseException.__init__(fresh, *error.args)
        fresh.__dict__.update(getattr(error, "__dict__", {}))
    fresh.__traceback__ = None
    fresh.__cause__ = None
    fresh.__context__ = None
    return fresh


def _jit_class():
    """Triton 的 ``JITFunction``；没装 Triton 是 ``None``。"""
    if importlib.util.find_spec("triton") is None:
        return None
    from triton.runtime.jit import JITFunction

    return JITFunction


def reset() -> None:
    """清掉记忆与统计（测试用；已经装上的包壳留着）。"""
    global _hits
    with _lock:
        _remembered.clear()
        _hits = 0


def stats() -> dict[str, int]:
    """``remembered``：记住了几个特化的失败；``hits``：记住的失败被用了几次（省掉的编译尝试）。"""
    with _lock:
        return {"remembered": len(_remembered), "hits": _hits}


def install(jit_class=None, *, count: bool | None = None) -> bool:
    """包住 ``jit_class._do_compile``（缺省是 Triton 的 ``JITFunction``）。

    装了返回 ``True``，已经装过或没有 Triton 返回 ``False``。``count``：记住的失败被用时，是否往设备层的
    命名计数器 ``torch.assembly_memory_hits`` 加一；缺省只有包 Triton 自己的 ``JITFunction`` 时才加
    （那时设备层必开着）。
    """
    real = jit_class is None
    if real:
        jit_class = _jit_class()
        if jit_class is None:
            return False
    if count is None:
        count = real
    with _lock:
        if jit_class.__dict__.get("_dope_spec_memory", False):
            return False
        jit_class._dope_spec_memory = True
    original = jit_class._do_compile

    def _do_compile(self, key, *args, **kwargs):
        global _hits
        memo = (self.cache_key, key)
        with _lock:
            kept = _remembered.get(memo)
            if kept is not None:
                _hits += 1
        if kept is not None:
            if count:
                from torch_dope import _counters

                _counters.count(_counters.ASSEMBLY_MEMORY_HITS)
            raise _fresh(kept)
        try:
            return original(self, key, *args, **kwargs)
        except Exception as error:
            if _is_assembly_error(error):
                stored = _fresh(error)
                with _lock:
                    _remembered.setdefault(memo, stored)
            raise

    _do_compile.__wrapped__ = original
    jit_class._do_compile = _do_compile
    return True
