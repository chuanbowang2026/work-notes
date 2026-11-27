"""``torch.dope`` 的图：``DopeGraph``、``graph_pool_handle``、``graph`` 上下文管理器，与录制审计。

``DopeGraph`` 是 C++ 一侧 ``DopeGraphImpl``（``at::GraphImplInterface`` 的 dope 实现）的直接绑定，
模式照 ``torch.xpu.XPUGraph``：自己一套符号，不经通用 registry 转发。通用的 ``torch.accelerator.Graph``
对 dope 设备同样可用（C++ 一侧以键 ``"DOPE"`` 登记了同一个实现）。方法的形状同 ``torch.cuda.CUDAGraph``：
``capture_begin``、``capture_end``、``replay``、``pool``、``reset``，另有 ``instantiate``、
``enable_debug_mode``、``debug_dump``。

录的是设备层的发射（核心的录放）：``capture_begin`` 之后、``capture_end`` 之前，
每次算子发射只记不发；结束时对每条记录重核守卫、钉住用到的缓冲、一次性载入程序；
``replay`` 不走守卫、整串一次提交。所以：

- 录制里用到的张量，重放时要在原来的地址上：图活着，它们的缓冲被钉住（持有者放手也不还池），
  但内容由调用方负责（静态输入要在重放前写进同一块缓冲，同 CUDA 图的用法）；
- 设备层关了重开之后，旧图失效（``[dope:graph_invalidated]``），要重新录；
- 录制期间的内存释放延后到实例化之后，录制里临时分配又放手的中间张量不会让图录不成；
- 录制期间主机与设备之间的搬运、设备内拷贝、回退到 CPU 的算子被拒（``[dope:capture_host_copy]``）：
  它们不在图里，放进来重放会悄悄少一步。报错的第一行写明是哪一类搬运、在哪几个 aten 算子里。
- 录制审计（``capture_audit``）：录一段、不在第一处不可录的操作就停，每处记下（哪一类搬运、在哪几个
  aten 算子里、Python 里哪一行、几次、几字节），出来时这次录制丢掉——一次看全一段代码里哪些地方挡着抓图。

内存池：dope 的池只有一个，没有图私有的子池，所以 ``pool`` 是占位标识。``graph_pool_handle()`` 与
``DopeGraph.pool()`` 发出的标识可以传给任何一张图的 ``capture_begin``（共享与否不改任何分配行为），
别的非默认值抛 ``NotImplementedError``。``capture_error_mode`` 只核写法
（default、global、thread_local、relaxed）：单队列没有「别的线程算不算进图」的歧义，四种做法一样。
"""

import gc
import sys
import weakref
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from torch_dope import _C


def graph_pool_handle() -> tuple[int, int]:
    """一个新的图内存池标识（占位 token）：可以传给任何图的 ``capture_begin``，不改任何分配行为。"""
    return _C._graph_pool_handle()


def layer_available() -> bool:
    """核心带不带层条目（C 函数表的 ``DOPE_FEATURE_LAYER`` 与那五个槽）。

    没附着、核心没有图功能或层条目都是假，不抛。
    """
    return _C._layer_available()


def layer_tp_available() -> bool:
    """核心带不带张量并行的层条目。

    看 C 函数表的 ``DOPE_FEATURE_LAYER_TP`` 与 ``recorded_steps_tp``、``graph_layer_rows`` 两槽。带的核心：
    板内张量并行（tp ≥ 2）的图带层程序按芯粒换，``DopeGraph.recorded_steps(tp_detail=True)`` 与
    ``DopeGraph.layer_rows()`` 可用。没附着、核心没有都是假，不抛。
    """
    return _C._layer_tp_available()


class LayerProgram:
    """一份层程序：产物方把录下的一串相邻发射合成的一份程序，加一份绑定表。

    ``record`` 是合成程序的 ABI 记录原文（``expansion single``，入口只收指针与 f32），
    ``elf0``、``elf1`` 是它两核的 ELF。``binding`` 是绑定表，逐行文本：``dope_layer 1``、
    ``program <名>``、``csr <cur> <past>``，再每条被替的发射一行
    ``call <ccu0 哈希> <ccu1 哈希> grid <x> <y> <z> args <词>…``，词是 ``p<k>``、``p<k>+<偏移>``、
    ``f<k>`` 或整数常数。造的时候就核：绑定表读不出、与镜像对不上是 ``[dope:abi_mismatch]``，
    点名第几行、哪里不对。

    交给 ``DopeGraph.instantiate(layers=[…])``：实例化时核心按绑定表把对得上的那一串换成这份程序的
    一次发射。对象被回收时放掉核心的句柄；已经用它实例化好的图不受影响。核心没有层条目时抛
    ``NotImplementedError``（``[dope:layer_unsupported]``）。
    """

    def __init__(self, record: str, elf0: bytes, elf1: bytes, binding: str) -> None:
        self._handle = _C._layer_new(record, bytes(elf0), bytes(elf1), binding)
        self._release = weakref.finalize(self, _C._layer_free, self._handle)
        self.program = next(
            (line.split(None, 1)[1].strip() for line in binding.splitlines() if line.startswith("program ")),
            None,
        )

    @property
    def handle(self) -> int:
        """核心的层程序句柄。"""
        return self._handle


class DopeGraph(_C._DopeGraph):
    """一张设备层的图：录制、实例化、重放。

    参数 ``keep_graph``：假（缺省）时 ``capture_end`` 紧接着实例化；真时 ``capture_end`` 只留着录制，由显式的
    ``instantiate()`` 或第一次 ``replay()`` 去实例化（同 ``torch.cuda.CUDAGraph``）。

    一个对象一次只装一张图：录过之后要再录，先 ``reset()``。
    """

    def capture_begin(self, pool=None, capture_error_mode: str = "global") -> None:
        """开始录制（核心的 ``record_begin``）。

        ``pool`` 见模块说明；已有别的录制在跑是 ``[dope:already_recording]``。

        一般不直接调它：用 :class:`graph`，它在里面调。
        """
        super().capture_begin(pool=pool, capture_error_mode=capture_error_mode)

    def capture_end(self) -> None:
        """结束录制；``keep_graph`` 为假时紧接着实例化（重核守卫、钉住缓冲，守卫的拒绝在这里抛）。"""
        super().capture_end()

    def instantiate(self, layers: Sequence[LayerProgram] | None = None) -> None:
        """实例化已录好的图；已经实例化过（又没给层程序）就什么也不做。

        ``keep_graph`` 为真时由它（或第一次 ``replay``）去做。

        ``layers``：层程序（:class:`LayerProgram`）。核心按各份的绑定表在录下的发射里找，对得上的
        那一串换成层程序的一次发射，对不上的留着原样、图上记原因（``layers()``、``layer_misses()``）。
        已经实例化过再给层程序是 ``[dope:graph_state]``。板内张量并行（tp ≥ 2）的图：核心带
        ``DOPE_FEATURE_LAYER_TP``（:func:`layer_tp_available`）时按芯粒换（每颗芯粒上两次交换之间自己那一串里找）；
        没有它的旧核心拒 ``[dope:layer_unsupported]``，录制还在，可以不带层程序照原样实例化。
        """
        if layers is None:
            super().instantiate()
            return
        super().instantiate([layer.handle for layer in layers])

    def recorded_steps(self, tp_detail: bool = False) -> list[dict]:
        """录下的各步（层程序的生成器读它），按录制的次序；不消费录制，可以反复读。

        要 ``keep_graph=True`` 录好、还没实例化（实例化会消费录制），否则是 ``[dope:graph_state]``。
        每步一个字典，字段同核心门面的 ``RecordedGraph.steps()``：发射是 ``kind="launch"``、``kernel``、
        ``elf_hash``（两份 ELF 的 FNV-1a 64 位哈希）、``record``（ABI 记录原文）、``args``（指针给池地址、
        整数给值、f32 给数值）、``grid``、``csr``、``chip``；拷贝是 ``kind="copy"``、``dst``、``src``、``n``；
        分段标记只有 ``kind``。张量并行的步（``group``、``exchange``、``broadcast``）缺省只有 ``kind``。

        ``tp_detail=True``（要核心带 ``DOPE_FEATURE_LAYER_TP``，不带是 ``NotImplementedError``
        ``[dope:layer_unsupported]``）时张量并行的步带内容：每个 ``group`` 之后紧跟各颗芯粒每个作业一步
        ``kind="half"``（字段同发射，``chip`` 是这一份的芯粒，``reads_declared`` 是这颗声明了读的段），再每个
        声明的段一步 ``kind="span"``（``role`` 是 ``write``、``read`` 或 ``same``，``chip`` 是声明它的芯粒、
        同值段是 ``None``，``addr``、``row_bytes``、``rows``、``stride``）；``exchange`` 带 ``addr``、``n``、
        ``to``（``all`` 或 ``chip0``），``broadcast`` 带 ``addr``、``n``。
        """
        return super().recorded_steps(tp_detail=tp_detail)

    def layers(self) -> list[dict]:
        """实例化好的图上换上的各处，按次序。

        每处一个字典：``program``、``entry``（图里第几条）、``first_launch``（替的是录下的第几条发射起，
        只数发射）、``launches``（替了几条）。
        """
        return super().layers()

    def layer_misses(self) -> list[dict]:
        """一处也没换成的层程序为什么没换成：``program``、``first_launch``、``why``（每份至多几条）。"""
        return super().layer_misses()

    def layer_rows(self) -> list[dict]:
        """图上的层条目逐行，带芯粒与原因。

        要核心带 ``DOPE_FEATURE_LAYER_TP``，不带是 ``[dope:layer_unsupported]``。先换上的各处 ``kind="use"``
        （``program``、``chip``、``entry``：这颗芯粒在图里的第几条、``first_launch``：这颗芯粒上录下的
        第几条发射起、``launches``）；再没换成的 ``kind="miss"``（``program``、``chip``、
        ``first_launch``、``reason``、``why``）；最后四行 ``kind="count"``（``reason`` 依次是 ``auto_fill``、
        ``links``、``guard``、``bind``，``count`` 是形对上而一份也没换上的处数）。
        """
        return super().layer_rows()

    def replay(self) -> None:
        """重放：不走守卫，整串一次提交，阻塞到完成。

        图失效、设备故障分别报 ``[dope:graph_invalidated]``、``[dope:fault:…]``。
        """
        super().replay()

    def reset(self) -> None:
        """放掉这张图（解除它钉住的全部缓冲）；之后这个对象可以再录一张。"""
        super().reset()

    def pool(self) -> tuple[int, int]:
        """这张图的内存池标识：每张图互不相同；可以传给别的图的 ``capture_begin``（占位，不改分配）。"""
        return super().pool()

    def enable_debug_mode(self) -> None:
        """打开 ``debug_dump`` 的开关。"""
        super().enable_debug_mode()

    def debug_dump(self, debug_path: str) -> None:
        """把这张图的概况写成文本（要先 ``enable_debug_mode``）。

        写的是状态、条目数、池标识、这次录制新分配的缓冲数；核心带层条目时再写逐条明细：
        ``keep_graph=True`` 录好、还没实例化时是录下的各步（kernel 名、grid、CSR、芯粒、实参），
        实例化之后是图上的层条目。核心没有层条目的槽时没有逐条明细。
        """
        super().debug_dump(debug_path)


class graph:
    """上下文管理器：进去开始录制、出来结束录制（同 ``torch.cuda.graph``）。

    ``stream`` 只为与 CUDA 的写法对齐：dope 单队列，没有「在旁路流上录」这回事，给了也不换流。出了 ``with``，
    ``dope_graph`` 就录好了（``keep_graph`` 为假时已实例化），``dope_graph.replay()`` 可以用。
    """

    def __init__(
        self, dope_graph: DopeGraph, pool=None, stream=None, capture_error_mode: str = "global"
    ) -> None:
        self.dope_graph = dope_graph
        self.pool = pool
        self.stream = stream
        self.capture_error_mode = capture_error_mode

    def __enter__(self) -> None:
        # 先把之前的活做完、回收无主的张量，免得它们在录制期间被放手（同 torch.cuda.graph）。
        torch.dope.synchronize()
        gc.collect()
        self.dope_graph.capture_begin(self.pool, self.capture_error_mode)

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if exc_type is not None:
            # 录制里出了错：放弃这次录制，不让设备层停在录制态里（下一次 record_begin 会被
            # already_recording 挡）。
            self.dope_graph.reset()
            return False
        self.dope_graph.capture_end()
        return False


@dataclass(frozen=True)
class AuditFinding:
    """录制审计记下的一处不可录的操作（同一类搬运、同一串算子、同一行合成一条）。

    ``what``：哪一类搬运（设备到主机的搬运、主机到设备的搬运、设备内拷贝）；``ops``：外到内的 aten 算子
    轨迹（直接调的搬运是空串）；``source``：Python 里哪一行（``路径:行号``；给了 ``packages`` 时是包内的
    相对路径；认不出是 ``None``）；``count``：几次；``bytes``：合计几字节。
    """

    what: str
    ops: str
    source: str | None
    count: int
    bytes: int


#: 认 Python 行时跳过的帧：torch 与 torch-dope 自己的代码（拒绝点在它们下面，不是要改的地方）。
_SKIPPED_PACKAGES = ("torch", "torch_dope")

#: 认 Python 行时也跳过张量子类的协议钩子：它们只是把调用转下去（如 vLLM 参数类的
#: ``__torch_function__``），要的是调它的那一行。
_PROTOCOL_HOOKS = frozenset({"__torch_function__", "__torch_dispatch__"})


def _package_relative(filename: str, packages: tuple[str, ...]) -> str | None:
    """文件路径里最后一个名字恰好是 ``packages`` 之一的目录起的相对路径；不在这些包里回 ``None``。"""
    parts = filename.replace("\\", "/").split("/")
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] in packages:
            return "/".join(parts[index:])
    return None


def _frames() -> Iterator:
    """当前线程的 Python 帧，内到外。"""
    frame = sys._getframe(1)
    while frame is not None:
        yield frame
        frame = frame.f_back


def _python_source(packages: tuple[str, ...] | None) -> str | None:
    """引发这一处的 Python 行。

    给了 ``packages`` 取最内一层落在这些包里的帧（包内相对路径加行号），没给取最内一层不在 torch、
    torch-dope 里的帧（完整路径加行号）。张量子类的协议钩子（``__torch_function__`` 一类）的帧不算。
    """
    for frame in _frames():
        if frame.f_code.co_name in _PROTOCOL_HOOKS:
            continue
        filename = frame.f_code.co_filename
        if packages is not None:
            relative = _package_relative(filename, packages)
            if relative is not None:
                return f"{relative}:{frame.f_lineno}"
        elif _package_relative(filename, _SKIPPED_PACKAGES) is None:
            return f"{filename}:{frame.f_lineno}"
    return None


class _Attribution(TorchDispatchMode):
    """审计期间每个 aten 算子前后数一下 C++ 记了几笔，新记的几笔归到调这个算子的那一行 Python。"""

    def __init__(self, packages: tuple[str, ...] | None) -> None:
        super().__init__()
        self.packages = packages
        self.sources: dict[int, str | None] = {}  # 第几笔（从 0 数）→ Python 行

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        before = _C._capture_audit_count()
        result = func(*args, **(kwargs or {}))
        after = _C._capture_audit_count()
        if after > before:
            source = _python_source(self.packages)
            for index in range(before, after):
                self.sources[index] = source
        return result


class capture_audit:
    """上下文管理器：录一次图，不在第一处不可录的操作就停，每处记下来，出来时这次录制丢掉。

    进去之后与 ``graph`` 一样在录制（发射只记不做）；不可录的操作（主机与设备之间的搬运、设备内拷贝、回退到
    CPU 的算子）不抛错，照常做、记一笔：哪一类搬运、在哪几个 aten 算子里、Python 里哪一行。出来之后
    ``findings`` 是清单（同一类搬运、同一串算子、同一行合成一条，按第一次出现的次序），录制已丢掉、设备层
    不在录制态。录制期间算出来的值不保证（发射没做），只拿它来看哪里挡着抓图。``packages``：Python 行只认
    路径里有这些目录名的帧（如 ``("vllm", "vllm_dope")``）。里面抛的错照常往外抛，审计与录制先收好。
    ``dope_graph``：拿调用方的这张图来录（同 ``graph(dope_graph, …)``，比如抓图的框架已经建好了图对象）；
    审计完它被 ``reset``，没有录好的内容，可以再拿去真录；不给就用一张新图。
    """

    def __init__(
        self, pool=None, *, packages: tuple[str, ...] | None = None, dope_graph: "DopeGraph | None" = None
    ) -> None:
        self.pool = pool
        self.packages = packages
        self.findings: list[AuditFinding] = []
        self.dope_graph = dope_graph
        self._attribution: _Attribution | None = None

    def __enter__(self) -> "capture_audit":
        torch.dope.synchronize()
        gc.collect()
        if self.dope_graph is None:
            self.dope_graph = DopeGraph()
        _C._capture_audit_begin()
        try:
            self.dope_graph.capture_begin(self.pool)
        except BaseException:
            _C._capture_audit_end()
            raise
        self._attribution = _Attribution(self.packages)
        self._attribution.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        attribution, self._attribution = self._attribution, None
        try:
            if attribution is not None:
                attribution.__exit__(exc_type, exc_value, traceback)
        finally:
            try:
                if self.dope_graph is not None:
                    self.dope_graph.reset()  # 审计录的图不能用：丢掉，设备层回到不在录制
            finally:
                raw = _C._capture_audit_end()
        sources = attribution.sources if attribution is not None else {}
        merged: dict[tuple[str, str, str | None], list[int]] = {}
        for index, (what, ops, nbytes) in enumerate(raw):
            totals = merged.setdefault((what, ops, sources.get(index)), [0, 0])
            totals[0] += 1
            totals[1] += int(nbytes)
        self.findings = [
            AuditFinding(what, ops, source, count, nbytes)
            for (what, ops, source), (count, nbytes) in merged.items()
        ]
        return False
