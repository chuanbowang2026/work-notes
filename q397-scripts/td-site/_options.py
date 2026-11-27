"""torch-dope 开设备时读的环境变量：名字、取值、缺省与必给项，都在这一处。

纯标准库，不 import torch 也不 import 核心的门面，所以在哪都 import 得了、测得了。读环境变量只有这里：
开设备的代码（``_device.open_device``）拿 :func:`read` 给的 :class:`Options` 去调核心的门面，不再自己碰
``os.environ``。

- ``TORCH_DOPE_BACKEND``：``fake``（缺省）是核心的假后端，在内存里仿真、不碰板；``dort`` 是真板。取值与核心
  门面 ``eager.open`` 的后端名一致（旧的 ``host``、``board`` 不留），Worker 不必映射。
- ``TORCH_DOPE_BOARD``：``dort`` 时必给，板号，十进制整数（范围由核心的门面核）。
- ``TORCH_DOPE_BOARD_LOCK``：``dort`` 时必给，板锁的写法，同整模型门面的 ``board_lock``：``env``、
  ``external`` 或绝对路径；原样交给门面，写法对不对由门面核。
- ``TORCH_DOPE_JOURNAL``：可省，发射日志的目录（门面拒绝里面已有上一次证据的目录）。
- ``TORCH_DOPE_POOL_BYTES``：可省，池区大小，字节，十进制整数（合不合法由核心核：512 的倍数等）。
- ``TORCH_DOPE_WAIT_S``：可省，一次发射最多等多久，秒，有限的正数；缺省 30。

规矩：

- **空串当没给**：``export TORCH_DOPE_JOURNAL=`` 这样导出个空变量是常见的手误，空串一概按没设处理；必给项
  给了空串就是缺了。
- **必给项缺了就报错、不替人默认**：板号与板锁一旦替人默认，就可能在人没打算的板上、用人没打算的锁开设备。
  板锁尤其不去读 ``DORT_BOARD_LOCK``：要读环境里那个，得显式写 ``TORCH_DOPE_BOARD_LOCK=env``，读它的是门面。
- 三个可省的变量对两种后端都管（假后端也收日志目录、池区大小与等待上限）；``TORCH_DOPE_BOARD`` 与
  ``TORCH_DOPE_BOARD_LOCK`` 只给 ``dort``：假后端不收它们，``fake`` 时设了也不读、不传。
- 取值先在这里核语法，错了点名是哪个变量；取值的范围、写法对不对（板号范围、池区是不是 512 的倍数、板锁写法）
  由核心的门面核，那些规矩只在核心里有一份。

**覆盖项**：``open_device(**覆盖项)`` 给的参数（``backend``、``board``、``board_lock``、``journal``、
``pool_bytes``、``wait_s``）优先于环境变量，逐项算：给了哪一项，那一项对应的变量就不再读（写坏了也不碍事），
没给的照旧读、照旧核。覆盖项给 ``None`` 与没给一样；字符串项给空串也与没给一样（同环境变量的空串规矩）。
覆盖项按类型核：整数项只收 ``int``（``bool`` 不算）、``wait_s`` 收有限的正数、字符串项收 ``str``
（``journal`` 也收路径对象）；名字不在这一批里是 ``TypeError``。

``DOPE_AUTOLOAD``：``0`` 关掉 torch.backends 的自动加载（:func:`autoload_enabled`），只关本后端；显式
``register()`` 不看它。

两个排查与接 calBLAS 用的变量（不是开设备的参数，读法同样只在这里）：

- ``TORCH_DOPE_TRACE_BOUNCE``：``1`` 打开追踪（:func:`trace_bounce`）：记下每次门卫拒收、交给回退的调用，
  与每次钩子不收的设备内拷贝（要经主机中转），进程退出时按次数排序打印；给「全在设备上」找缺口用，缺省关，
  只认 ``1``。读它的是 ``_fallback`` 与 ``_d2d`` 里的追踪类，在 import 时问一次。
- ``TORCH_DOPE_CALBLAS``：``libcalblas.so`` 的路径（:func:`calblas_path`）；没设或空串就不用 calBLAS，
  组合算子里要它的那几条路交回退。读它的是 ``calblas.library``。

原生算子库（dopekern）的开关，读法同样只在这里：

- ``TORCH_DOPE_NATIVE``（:func:`native_mode`）：``auto``（缺省）只在提供者表登记了的地方用原生库
  （表里只收板上实测更快、核过对错的条目）；``off`` 一律不用（A/B 与二分排查）；``only`` 表里登记了的
  算子必须走原生，拿不到（库不在、NOT_SUPPORTED、没有件）就报错（测覆盖）。空串当没给；别的取值报错、
  点名变量。读它的是 ``providers`` 与 ``dopekern``。

还有几个名字不在这里读：``DOPE_EAGER`` 已退役（逐算子路线不再靠环境变量开关：本包不读也不设，自动加载与注册
都不看它；旧版 triton-dope 驱动的 ``is_active`` 在改完之前还认它，所以名字留在守护测试的名单里）、
``TORCH_DOPE_FALLBACK`` 与 ``TORCH_DOPE_FALLBACK_ALLOW``（回退的模式与追加的放行，``fallback.py`` 读）、
torch 自己的 ``TORCH_DEVICE_BACKEND_AUTOLOAD``。
``tests/test_board_wiring.py`` 扫源码，守着 torch-dope 读的环境变量不出这一批。
"""

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

AUTOLOAD = "DOPE_AUTOLOAD"
BACKEND = "TORCH_DOPE_BACKEND"
TRACE_BOUNCE = "TORCH_DOPE_TRACE_BOUNCE"
CALBLAS = "TORCH_DOPE_CALBLAS"
NATIVE = "TORCH_DOPE_NATIVE"
BOARD = "TORCH_DOPE_BOARD"
BOARD_LOCK = "TORCH_DOPE_BOARD_LOCK"
JOURNAL = "TORCH_DOPE_JOURNAL"
POOL_BYTES = "TORCH_DOPE_POOL_BYTES"
WAIT_S = "TORCH_DOPE_WAIT_S"

# 一次发射最多等多久的缺省值（秒）：TORCH_DOPE_WAIT_S 缺省 30。
DEFAULT_WAIT_S = 30.0
BACKENDS = ("fake", "dort")
# TORCH_DOPE_NATIVE 的取值，第一个是缺省
NATIVE_MODES = ("auto", "off", "only")
# open_device 收的覆盖项：名字就是 Options 的字段名。
OVERRIDABLE = ("backend", "board", "board_lock", "journal", "pool_bytes", "wait_s")

_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class Options:
    """开设备要的参数：``backend`` 是 ``fake`` 或 ``dort``；板号与板锁只有 ``dort`` 有值。"""

    backend: str
    board: int | None
    board_lock: str | None
    journal: str | None
    pool_bytes: int | None
    wait_s: float


def _given(environ: Mapping[str, str], name: str) -> str | None:
    """变量的值；没设与空串都是 ``None``。"""
    return environ.get(name) or None


def _integer(text: str, name: str) -> int:
    """十进制非负整数：只认 0 至 9 组成的串（``int()`` 肯收的 ``+1``、`` 1``、``1_0``、全角数字都不收）。"""
    if not _DIGITS.fullmatch(text):
        raise ValueError(f"{name} 要是十进制的非负整数，给的是 {text!r}")
    return int(text)


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{WAIT_S} 要是有限的正数（秒），给的是 {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{WAIT_S} 要是有限的正数（秒），给的是 {text!r}")
    return value


def _override_text(overrides: Mapping[str, object], name: str) -> str | None:
    """字符串型覆盖项：``str``（``journal`` 也收路径对象）；``None`` 与空串都是没给。"""
    value = overrides.get(name)
    if value is None:
        return None
    if name == "journal" and isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        raise TypeError(f"open_device({name}=…) 要是字符串，给的是 {type(value).__name__}")
    return value or None


def _override_integer(overrides: Mapping[str, object], name: str) -> int | None:
    """整数型覆盖项：只收 ``int``（``bool`` 不算），非负；``None`` 是没给。"""
    value = overrides.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"open_device({name}=…) 要是非负整数，给的是 {type(value).__name__} {value!r}")
    if value < 0:
        raise ValueError(f"open_device({name}=…) 要是非负整数，给的是 {value!r}")
    return value


def _override_seconds(overrides: Mapping[str, object], name: str) -> float | None:
    """秒数型覆盖项：有限的正数（``bool`` 不算）；``None`` 是没给。"""
    value = overrides.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"open_device({name}=…) 要是有限的正数（秒），给的是 {type(value).__name__} {value!r}"
        )
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"open_device({name}=…) 要是有限的正数（秒），给的是 {value!r}")
    return seconds


def autoload_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """自动加载开着没有：``DOPE_AUTOLOAD=0`` 关掉，没设、空串与别的取值都算开着。

    torch 自己的 ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` 是全局开关（关掉所有后端插件），这个只关本后端。
    显式的 ``register()`` 不看它。
    """
    environ = os.environ if environ is None else environ
    return environ.get(AUTOLOAD) != "0"


def trace_bounce(environ: Mapping[str, str] | None = None) -> bool:
    """追踪开着没有：``TORCH_DOPE_TRACE_BOUNCE=1`` 才开，没设、空串与别的取值都是关。"""
    environ = os.environ if environ is None else environ
    return environ.get(TRACE_BOUNCE) == "1"


def calblas_path(environ: Mapping[str, str] | None = None) -> str | None:
    """``libcalblas.so`` 的路径（``TORCH_DOPE_CALBLAS``）；没设与空串都是 ``None``。"""
    environ = os.environ if environ is None else environ
    return _given(environ, CALBLAS)


def native_mode(environ: Mapping[str, str] | None = None) -> str:
    """原生库的开关（``TORCH_DOPE_NATIVE``）：``auto``（缺省）、``off``、``only``。

    空串当没给，别的取值抛 ``ValueError``。
    """
    environ = os.environ if environ is None else environ
    value = _given(environ, NATIVE)
    if value is None:
        return NATIVE_MODES[0]
    if value not in NATIVE_MODES:
        raise ValueError(f"{NATIVE}={value!r} 认不得：只收 {'、'.join(NATIVE_MODES)}（缺省 auto）")
    return value


def read(environ: Mapping[str, str] | None = None, overrides: Mapping[str, object] | None = None) -> Options:
    """按环境变量与覆盖项定开设备的参数；不合格就抛，消息点名是哪个变量或哪个覆盖项。

    不碰设备、不 import 核心的门面。覆盖项优先，逐项算（见模块文档串）。后端取值不是 ``fake`` 或 ``dort``
    是 ``ValueError``；``dort`` 时缺必给项是 ``RuntimeError``（一次点名缺的全部）；可省的项取值不对是
    ``ValueError``，类型不对（覆盖项）是 ``TypeError``；覆盖项的名字不认得是 ``TypeError``。
    """
    environ = os.environ if environ is None else environ
    overrides = {} if overrides is None else overrides
    unknown = sorted(set(overrides) - set(OVERRIDABLE))
    if unknown:
        raise TypeError(
            f"open_device() 不认得这些参数：{'、'.join(unknown)}；收的是 {'、'.join(OVERRIDABLE)}"
        )
    backend = _override_text(overrides, "backend") or _given(environ, BACKEND) or "fake"
    if backend not in BACKENDS:
        raise ValueError(
            f"{BACKEND}（或 open_device(backend=…)）只认 {' 或 '.join(BACKENDS)}，给的是 {backend!r}"
        )
    board = _override_integer(overrides, "board")
    lock = _override_text(overrides, "board_lock")
    board_text = _given(environ, BOARD) if board is None else None
    lock = lock or _given(environ, BOARD_LOCK)
    if backend == "dort":
        missing = [
            name
            for name, present in (
                (BOARD, board is not None or board_text is not None),
                (BOARD_LOCK, lock is not None),
            )
            if not present
        ]
        if missing:
            raise RuntimeError(
                f"{BACKEND}=dort 要 {BOARD}（板号）与 {BOARD_LOCK}（板锁的写法：env、external 或绝对路径），"
                f"缺了 {'、'.join(missing)}：不替人默认，也不去读 DORT_BOARD_LOCK 一类的变量"
                "（用 open_device 时也可以直接给 board=…、board_lock=…）"
            )
    if backend == "dort" and board is None:
        board = _integer(board_text, BOARD)  # 上面核过必给项，这里一定有值
    journal = _override_text(overrides, "journal") or _given(environ, JOURNAL)
    pool = _override_integer(overrides, "pool_bytes")
    if pool is None and (pool_text := _given(environ, POOL_BYTES)) is not None:
        pool = _integer(pool_text, POOL_BYTES)
    wait = _override_seconds(overrides, "wait_s")
    if wait is None:
        wait_text = _given(environ, WAIT_S)
        wait = _seconds(wait_text) if wait_text is not None else DEFAULT_WAIT_S
    return Options(
        backend=backend,
        board=board if backend == "dort" else None,
        board_lock=lock if backend == "dort" else None,
        journal=journal,
        pool_bytes=pool,
        wait_s=wait,
    )


# FlagGems 自己的厂商探测变量：登记门卫在 import FlagGems 之前给它补上 ``dope``
# （只补不覆盖，只影响 FlagGems 的探测）。它不是 torch-dope 的配置，只是 FlagGems 读的；
# 碰环境变量的代码一律放在这个文件里，所以补它的函数也在这里。
GEMS_VENDOR = "GEMS_VENDOR"


def default_flaggems_vendor() -> None:
    """``os.environ.setdefault("GEMS_VENDOR", "dope")``：已经设了的不动。"""
    os.environ.setdefault(GEMS_VENDOR, "dope")
