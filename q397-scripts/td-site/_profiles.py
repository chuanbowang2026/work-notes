"""逐元素之外的几个算子的版式与实参约定：门卫按它分类、核对，审计造样本也按它。

登记门卫的分类（dtype、版式类）是照逐元素算子的语义定的：各张量同 dtype、同形或可广播。取数、拼接、归约不是
这样的：``index_select`` 有一个整型的下标张量，``cat`` 的各输入形状不同，``mean`` 只收对最后一维求平均。
这些算子在 :data:`PROFILES` 里各有一份约定，门卫的 ``analyse`` 与 ``_refusal`` 读它：

- ``index_args``：整型下标实参的名字。不参与 dtype 统一与版式分类，由 ``check`` 单独核；
- ``own_layout``：每个输入按自己的形状分类，不互相广播（``cat`` 的输入长度不同）；
- ``empty_when``：``any`` 是任何一个张量没有元素就算空结果；``output`` 是结果没有元素才算（``cat`` 里拼一个
  宽度为 0 的输入是常见写法）。``output`` 时没有元素的输入不参与分类与对齐核对，由 impl 自己跳过；``never`` 是
  结果由 impl 定大小（``arange.start_out`` 的 out 进来时没有元素），不按零元素短路；
- ``dtype_from``：``common``（缺省）各张量同 dtype；``written`` 取被写的那个张量的 dtype，别的张量只要在 dtype
  面内（拷贝：源与目标的 dtype 可以不同，审计里的 dtype 是目标的，源取候选表声明的每一种）；
- ``check``：按实参名取值的字典 ⇒ 不收的原因，收了是 ``None``。算子自己的实参约束（沿哪一维、下标什么
  dtype、结果里每一段的字节对齐）在这里，不收的调用交回退策略（``precondition``，码 ``arguments``）；
- ``zero_dim_as_row``：沿一维算的算子，0 维的 ``self`` 换成长 1 的一维交给 impl、结果再变回 0 维
  （torch 把 0 维当作长 1 的那一维，``dim`` 只能是 0 或 -1；impl 按 ``dim % ndim`` 找维，不收 0 维）。
  ``dim`` 不是 0 或 -1 的照原样交；
- ``bounds``：按实参名取值的字典 ⇒ 下标越界就抛 torch 在 CPU 上的那句错（``index`` 与 ``index_select``
  是 ``IndexError``，``gather`` 是 ``RuntimeError``），在界内什么也不做。设备上的取数 kernel 发不出错，只把
  下标夹在表内（不读界外），所以门卫在发射之前读回下标（一次设备到主机的拷贝）、在主机上核；录图时读不回，
  不核。

逐个取一个元素的算子（``index.Tensor`` 取一维的整型表、``gather`` 每行取一个）走「标量读、攒成整块写」的
kernel：每个元素按一个或两个 32 位的字搬（4 字节、8 字节的元素；int64 经 int32 的视图，工具链不收 int64 的
指针），结果是新分配的整块缓冲的前缀，所以这里只核表与下标的形态，不核结果的对齐。

约定只描述「门卫交给 impl 的调用长什么样」：impl 里再有别的分支（走不到 kernel 的路径）由审计去验。
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

INDEX_DTYPES = (torch.int32, torch.int64)
# 发射的地址实参要 64 对齐，被当作行距用的整型标量乘元素字节数也要是 64 的倍数（设备层核：每行的起址要落在
# 64 B 边界上）。cat 的每个输入拷进结果的切片，切片起点是地址实参；index_select 的行宽与行距、mean 的行宽
# 是标量实参。
COPY_ALIGN = 64
ROW_ALIGN = 64


@dataclass(frozen=True)
class Profile:
    index_args: frozenset[str] = frozenset()
    own_layout: bool = False
    empty_when: str = "any"
    dtype_from: str = "common"
    check: Callable[[dict], str | None] | None = None
    zero_dim_as_row: bool = False
    bounds: Callable[[dict], None] | None = None


def _cat_check(bound: dict) -> str | None:
    """每个输入拷进结果的一个切片。

    切片起点是 kernel 的实参，要 64 对齐，所以每个输入在拼接维上占的字节数（含它后面的内维）要是 64 的倍数；
    结果一行行写，行长也就是 64 的倍数。
    """
    parts = [t for t in bound["tensors"] if t.numel() != 0]
    dim = bound.get("dim", 0)
    if len(parts) < 2:
        return None
    first = parts[0]
    if first.dim() == 0 or not -first.dim() <= dim < first.dim():
        return None  # 不合法的调用交给 impl 去报 torch 一样的错
    dim %= first.dim()
    for tensor in parts:
        if tensor.dim() != first.dim():
            return None
        inner = 1
        for size in tensor.shape[dim + 1 :]:
            inner *= size
        span = tensor.shape[dim] * inner * tensor.element_size()
        if span % COPY_ALIGN:
            return (
                f"输入在拼接维（dim={dim}）上占 {span} B，不是 {COPY_ALIGN} 的倍数："
                "结果里的切片起点要 64 对齐"
                "（设备层核发射实参的地址）"
            )
    return None


def _copy_check(bound: dict) -> str | None:
    """设备到设备的拷贝（`_copy_from` 的钩子）：同形、不带共轭与取负的位、同一台设备。

    别的交回 C++ 一侧今天的路径。

    广播拷贝（源比目标小）、目标自己内部有重叠（torch 自己就拒，这里不替它收）、整型与浮点互转都不收：审计的
    样本里没有它们。带零行距的源（`expand` 出来的视图，与目标同形）收：拷贝 kernel 按源的行距读，审计里有它的
    版式（broadcast）。
    """
    target, source = bound["self"], bound["src"]
    if target.shape != source.shape:
        return f"形状不同（目标 {tuple(target.shape)}、源 {tuple(source.shape)}）：广播拷贝不走设备 kernel"
    if source.is_conj() or target.is_conj() or source.is_neg() or target.is_neg():
        return "带共轭或取负的位：数据是逻辑值的共轭、相反数，不走设备 kernel"
    if source.device != target.device:
        return "两边不在同一台设备上"
    if source.dtype != target.dtype and not (
        source.dtype.is_floating_point and target.dtype.is_floating_point
    ):
        return f"{source.dtype} 与 {target.dtype} 的互转：整型只收同 dtype 的拷贝，不做整型与浮点的互转"
    if not _no_overlap(target):
        return "目标证不出没有重叠（多个元素可能落在同一个地址）：不走设备 kernel"
    return None


def _no_overlap(tensor) -> bool:
    """证明张量里没有两个元素落在同一个地址：有元素的维按行距从小到大，每一维的行距不小于前一维铺开的跨度。

    充分条件，不是必要条件：证不出的（交错的行距一类）按有重叠算，交回主机路径。torch 自己的
    `_debug_has_internal_overlap` 对带空隙的视图答「说不准」，不能拿来当证明。
    """
    dims = sorted(
        ((stride, size) for size, stride in zip(tensor.shape, tensor.stride(), strict=True) if size > 1)
    )
    span = 1
    for stride, size in dims:
        if stride < span:
            return False
        span = stride * size
    return True


def _index_select_check(bound: dict) -> str | None:
    table, dim, index = bound["self"], bound["dim"], bound["index"]
    if table.dim() == 0:
        return "self 是 0 维：不是一张行的表"
    if dim % table.dim() != 0:
        return f"只收沿第 0 维按行取（dim={dim}）：别的维是逐元素的取数，设备上没有这种指令"
    if index.dtype not in INDEX_DTYPES:
        return f"index 的 dtype 是 {str(index.dtype).removeprefix('torch.')}，只收 int32、int64"
    if index.dim() > 1:
        return f"index 要是一维或 0 维，给的是 {index.dim()} 维"
    if index.dim() == 1 and index.stride(0) != 1:
        return f"index 的行距是 {index.stride(0)}，要是 1"
    row = table.element_size()
    for size in table.shape[1:]:
        row *= size
    if table.numel() != 0 and (row % ROW_ALIGN or table.stride(0) * table.element_size() % ROW_ALIGN):
        return (
            f"一行 {row} B、行距 {table.stride(0) * table.element_size()} B，要都是 {ROW_ALIGN} B 的倍数："
            "行宽与行距是 kernel 的标量实参，设备层核每行的起址落在 64 B 边界上"
        )
    return None


# 逐个取元素的 kernel 按 32 位的字搬：元素是 4 字节或 8 字节；表的元素数要放得进 int32 的偏移。
WORD_SIZES = (4, 8)
MAX_ELEMENTS = 2**31 - 1


def _index_tensors(bound: dict, table) -> tuple[list, str | None]:
    """下标实参里的张量：恰一个、是一维、int32 或 int64、连续、与表在同一台设备上；不收就给原因。"""
    indices = list(bound.get("indices") or [])
    if len(indices) != 1 or indices[0] is None:
        return indices, (
            f"只收一个下标张量（给了 {len(indices)} 个，或前面有 None）："
            "多个下标与 x[:, i] 一类是逐元素的取数"
        )
    index = indices[0]
    if index.dtype not in INDEX_DTYPES:
        return (
            indices,
            f"下标的 dtype 是 {str(index.dtype).removeprefix('torch.')}，只收 int32、int64"
            "（布尔掩码的结果形状取决于数据）",
        )
    if index.device != table.device:
        return indices, f"下标在 {index.device} 上、表在 {table.device} 上：只收同一台设备上的下标"
    if index.dim() != 1:
        return indices, f"下标要是一维，给的是 {index.dim()} 维"
    if index.numel() > 1 and index.stride(0) != 1:
        return indices, f"下标的行距是 {index.stride(0)}，要是 1"
    return indices, None


def _rows_refusal(table) -> str | None:
    """按行取（``index_select`` 的行 kernel）：沿第 0 维的行在内存里连续，一行与行距的字节数是 64 的倍数。"""
    width = 1
    for size, stride in zip(reversed(table.shape[1:]), reversed(table.stride()[1:]), strict=True):
        if stride != width and size != 1:
            return "表的一行在内存里不连续：按行取要整行连续"
        width *= size
    row = width * table.element_size()
    if table.numel() != 0 and (row % ROW_ALIGN or table.stride(0) * table.element_size() % ROW_ALIGN):
        return (
            f"一行 {row} B、行距 {table.stride(0) * table.element_size()} B，要都是 {ROW_ALIGN} B 的倍数："
            "行宽与行距是 kernel 的标量实参，设备层核每行的起址落在 64 B 边界上"
        )
    return None


def _words_refusal(table) -> str | None:
    """逐个元素按字搬：4 或 8 字节的元素、最内维连续、元素数放得进 int32 的偏移。"""
    if table.element_size() not in WORD_SIZES:
        return f"元素是 {table.element_size()} 字节：逐个取元素的 kernel 按 32 位的字搬，只收 4、8 字节的元素"
    if table.numel() > MAX_ELEMENTS:
        return f"表有 {table.numel()} 个元素，超出 int32 的偏移"
    if table.dim() > 0 and table.shape[-1] > 1 and table.stride(-1) != 1:
        return f"表的最内维行距是 {table.stride(-1)}，要是 1"
    return None


def _index_check(bound: dict) -> str | None:
    """``x[下标]``：恰一个一维的整型下标，沿第 0 维取。

    一维的表（位置、token 号）逐个取元素（4、8 字节的元素按字搬）；别的按行取，要求同 ``index_select``。
    负的下标绕一次（-1 是最后一行）；越界的由 ``_index_bounds`` 在发射之前报错（kernel 只会夹到首尾）。
    """
    table = bound["self"]
    if table.dim() == 0:
        return "self 是 0 维：不是一张表"
    _, why = _index_tensors(bound, table)
    if why is not None:
        return why
    if table.dim() == 1:
        return _words_refusal(table)
    if table.element_size() == 8:
        return "按行取的行 kernel 不收 8 字节的元素（工具链不收 int64 的指针）"
    return _rows_refusal(table)


def _rows_one_stride_apart(table) -> bool:
    """每个外层维的行距恰是它后面各维的长度乘最后那一维的行距：一行可以按「行号 × 行距」寻址。"""
    return all(
        table.shape[axis + 1] == 1 or table.stride(axis) == table.stride(axis + 1) * table.shape[axis + 1]
        for axis in range(table.dim() - 2)
    )


def _gather_check(bound: dict) -> str | None:
    """``gather(x, -1, 下标)``，每行恰一个下标（``index.shape[-1] == 1``）：每行标量读出下标、按字搬一个元素。

    越界的下标由 ``_gather_bounds`` 在发射之前报错（kernel 只会夹到行内）。
    """
    table, dim, index = bound["self"], bound["dim"], bound["index"]
    if bound.get("sparse_grad"):
        return "sparse_grad：稀疏的梯度不在设备上造"
    if table.dim() == 0 or index.dim() != table.dim():
        return f"self {table.dim()} 维、index {index.dim()} 维：要同维数、至少一维"
    if dim % table.dim() != table.dim() - 1:
        return f"只收沿最后一维取（dim={dim}，{table.dim()} 维）"
    if index.shape[-1] != 1 or tuple(index.shape[:-1]) != tuple(table.shape[:-1]):
        return f"每行要恰一个下标（index {tuple(index.shape)}、self {tuple(table.shape)}）"
    if index.dtype not in INDEX_DTYPES:
        return f"index 的 dtype 是 {str(index.dtype).removeprefix('torch.')}，只收 int32、int64"
    if not index.is_contiguous():
        return "index 不连续"
    if not _rows_one_stride_apart(table):
        return "self 的各行不是一个行距隔开的：没法按「行号 × 行距」寻址"
    return _words_refusal(table)


def _first_outside(index, low: int, high: int) -> int | None:
    """下标读回主机（一次设备到主机的拷贝），按内存次序第一个不在 ``[low, high)`` 里的值。

    都在里面给 ``None``。
    """
    host = index.detach().cpu().reshape(-1)
    outside = (host < low) | (host >= high)
    return int(host[outside.nonzero()[0, 0]]) if bool(outside.any()) else None


def _index_bounds(bound: dict) -> None:
    """``x[下标]``（门卫在设备上做的那种：一个一维的整型下标沿第 0 维取）。

    下标在 ``[-n, n)`` 里，负的绕一次。
    """
    table, indices = bound["self"], list(bound.get("indices") or [])
    if table.dim() == 0 or len(indices) != 1 or indices[0] is None:
        return
    index = indices[0]
    if index.dtype not in INDEX_DTYPES or index.dim() != 1:
        return
    n = table.shape[0]
    value = _first_outside(index, -n, n)
    if value is not None:
        raise IndexError(f"index {value} is out of bounds for dimension 0 with size {n}")


def _index_select_bounds(bound: dict) -> None:
    """``index_select``：下标在 ``[0, n)`` 里（torch 不绕负的）。"""
    table, dim, index = bound["self"], bound["dim"], bound["index"]
    if table.dim() == 0 or index.dtype not in INDEX_DTYPES:
        return
    if _first_outside(index, 0, table.shape[dim % table.dim()]) is not None:
        raise IndexError("index out of range in self")


def _gather_bounds(bound: dict) -> None:
    """``gather``：下标在 ``[0, n)`` 里，n 是沿取的那一维的长度（torch 不绕负的）。"""
    table, dim, index = bound["self"], bound["dim"], bound["index"]
    if table.dim() == 0 or index.dtype not in INDEX_DTYPES:
        return
    axis = dim % table.dim()
    n = table.shape[axis]
    value = _first_outside(index, 0, n)
    if value is not None:
        raise RuntimeError(f"index {value} is out of bounds for dimension {axis} with size {n}")


INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def _arange_check(bound: dict) -> str | None:
    """``torch.arange(a, b, c)`` 造的空结果：整数的界与步长、out 没有元素也还没有存储、每个值都在 int32 里。

    impl 把值整块写进自己分配的缓冲（64 B 一块），再把 out 设成它的前缀：只有 out 是函数式 ``arange`` 刚造的
    空张量（没有元素、存储是 0 字节）时才对，out 若是别人存储上的视图，设了存储就写不到别人那里。值在 int32
    里算，int64 的结果写成低字是值、高字是符号的两个字。
    """
    start, end, step, out = bound["start"], bound["end"], bound.get("step", 1), bound["out"]
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in (start, end, step)):
        return "界与步长不全是整数：浮点的序号在设备上要整数转浮点，CalVX 没有这条转换"
    if out.numel() != 0 or out.untyped_storage().nbytes() != 0:
        return "out 已经有元素或存储：整块写到最后一块的余量可能是别的张量的字节"
    if step == 0 or (step > 0 and start > end) or (step < 0 and start < end):
        return "步长是 0 或与界的方向相反：交给主机按 torch 的语义报错"
    size = (end - start + step - (1 if step > 0 else -1)) // step
    last = start + step * (size - 1) if size else start
    if not (INT32_MIN <= start <= INT32_MAX and INT32_MIN <= last <= INT32_MAX and size <= INT32_MAX):
        return "有的值或元素数超出 int32：kernel 在 int32 里算"
    return None


# 整型张量减 Python 整数：每个元素两三次标量读，只收短的张量（一步的位置、计数）。
INT_SCALAR_MAX = 4096
INT_RANGES = {torch.int32: (-(2**31), 2**31 - 1), torch.int64: (-(2**63), 2**63 - 1)}


def _number(value):
    """Python 数，或 0 维 CPU 张量（门卫交给 impl 时换成它的 Python 数）的值；都不是给 ``None``。"""
    if isinstance(value, torch.Tensor):
        return value.item() if value.device.type == "cpu" and value.dim() == 0 else None
    return value if isinstance(value, (bool, int, float, complex)) else None


def _sub_check(bound: dict) -> str | None:
    """逐元素减。浮点照逐元素的约定（这里不另加约束）；整型（int32、int64）只收连续的短张量减 Python 整数。

    整型走「标量读、标量核里加、整块写」的 kernel：设备上没有 int64 的向量运算，几个元素的张量也远不够整块写；
    int64 按低字加标量的低字、进位、再加高字，模 2**64 与 torch 相同。

    标量在左（``1 - x`` 经 ``rsub`` 交来的是 ``sub.Tensor(1, x)``，self 是 Python 数）按右边的张量分：浮点照
    逐元素的约定交 impl（FlagGems 的 sub 收标量在左），整型不收（标量读的 kernel 只做张量减标量）。
    0 维 CPU 张量在哪一边都当作数。
    """
    left, right = bound["self"], bound.get("other")
    number = _number(left)
    tensor = right if number is not None else left
    if not isinstance(tensor, torch.Tensor) or tensor.dtype not in INT_RANGES:
        return None
    if number is not None:
        return "整型的标量在左（Python 数减张量，rsub 一类）：标量读的 kernel 只做张量减 Python 整数"
    other = right if _number(right) is None else _number(right)
    if isinstance(other, torch.Tensor) or not isinstance(other, int) or isinstance(other, bool):
        return "整型只收张量减 Python 整数：张量减张量、减浮点在设备上没有这条路"
    if bound.get("alpha", 1) != 1:
        return f"alpha 是 {bound.get('alpha')}：整型只收 alpha 为 1"
    low, high = INT_RANGES[tensor.dtype]
    if not low <= other <= high:
        return f"标量 {other} 超出 {str(tensor.dtype).removeprefix('torch.')} 的范围"
    if not 1 <= tensor.numel() <= INT_SCALAR_MAX:
        return f"{tensor.numel()} 个元素：整型减标量的 kernel 收 1 到 {INT_SCALAR_MAX} 个"
    if not tensor.is_contiguous():
        return "整型的张量不连续：kernel 按元素顺次标量读"
    return None


ARGMAX_ROWS, ARGMAX_COLUMNS = 64, 4096


def _argmax_check(bound: dict) -> str | None:
    """沿最后一维取最大值的下标（采样尾部对 [行, 149] 的块最大值）：连续、1 到 64 行、每行 1 到 4096 个。

    kernel 从每行起址前的 64 B 边界起按 64 B 一块读、掩掉行外的格（行的起址不必 64 B 对齐），下标照 torch 的
    语义
    （并列取最小、有 NaN 取第一个 NaN、+0 与 -0 相等）；行与行长受每行起址表与 f32 下标的范围限制。
    """
    tensor, dim = bound["self"], bound.get("dim")
    if dim is None:
        return "没给 dim：对摊平的整个张量取 argmax"
    if tensor.dim() == 0 or dim % tensor.dim() != tensor.dim() - 1:
        return f"只收沿最后一维取（dim={dim}，{tensor.dim()} 维）"
    columns = tensor.shape[-1]
    rows = tensor.numel() // columns if columns else 0
    if not 1 <= rows <= ARGMAX_ROWS or not 1 <= columns <= ARGMAX_COLUMNS:
        return f"{rows} 行、每行 {columns} 个：kernel 收 1 到 {ARGMAX_ROWS} 行、每行 1 到 {ARGMAX_COLUMNS} 个"
    if not tensor.is_contiguous():
        return "输入不连续：kernel 按行首尾相接读"
    return None


def _mean_check(bound: dict) -> str | None:
    tensor, dim, dtype = bound["self"], bound.get("dim"), bound.get("dtype")
    if dim is None or len(dim) != 1:
        return "只收对单个维度求平均"
    if tensor.dim() == 0 or dim[0] % tensor.dim() != tensor.dim() - 1:
        return f"只收对最后一维求平均（dim={list(dim)}，{tensor.dim()} 维）"
    if dtype is not None and dtype != tensor.dtype:
        return f"dtype 实参 {dtype} 与输入的 {tensor.dtype} 不同：只收累加类型就是输入类型的"
    row = tensor.shape[-1] * tensor.element_size()
    if tensor.numel() != 0 and row % ROW_ALIGN:
        return (
            f"一行 {row} B，不是 {ROW_ALIGN} B 的倍数："
            "行宽是 kernel 的标量实参，设备层核每行的起址落在 64 B 边界上"
        )
    return None


def _mm_check(bound: dict) -> str | None:
    """矩阵乘：二维、内维匹配；退化形态不收；每个行距按 kernel 真正拿到的值核。

    kernel 的包装先把操作数整理成它读得了的样子：A 不是按行存的（列的行距不是 1）就整个拷成连续的，行距变成
    ``K``；B 两个行距都不是 1 才拷成连续的，行距变成 ``N``，别的原样读。kernel 收到整理之后两个输入各自的两个
    行距，加上结果（FlagGems 分配的连续 ``[M, N]``）的行距 ``N``。Triton 把等于 1 的整数实参烘成常量，别的都是
    运行期的标量，设备层把它们当视图的行距核：换成字节不是 64 的倍数，每行的起址就落不在 64 字节边界上，发射前
    拒（``stride_invalid``）。所以这里按整理之后的行距核，不白编译一份注定被拒的特化，也不把它记成设备上跑过：
    不等于 1 的行距，换成字节要是 64 的倍数。A 不是按行存的，``K`` 要是 32 的倍数（拷贝之后的行距是 K）；
    转置的权重（``weight.t()``）的行距是权重的行宽 ``K``，所以 ``K`` 要是 32 的倍数；结果的行距是 ``N``。

    等于 1 的行距不核对齐，但不等于它们都放行：下面两种退化形态出不了 ELF（docc 的搬运规则，改写法绕不开），
    交回退。结果只有一列（``N`` = 1）：写窗口的 ``dm2.vb2ddr`` 参数不合法；两个行距都是 1 的操作数（``[M, 1]``
    或 ``[1, N]`` 的向量）：每行的起点只隔 2 B，DDR 到 L1B 的读要 64 B 对齐，对不齐。
    """
    a, b = bound["self"], bound["mat2"]
    if a.dim() != 2 or b.dim() != 2:
        return f"只收二维矩阵乘（self {a.dim()} 维、mat2 {b.dim()} 维）"
    if a.shape[1] != b.shape[0]:
        return f"内维不匹配（self 的列 {a.shape[1]}、mat2 的行 {b.shape[0]}）"
    k, n = a.shape[1], b.shape[1]
    if n == 1:
        return "结果只有一列（N=1）：写窗口 dm2.vb2ddr 的参数不合法，工具链出不了 ELF"
    for name, operand in (("self", a), ("mat2", b)):
        if operand.stride(0) == 1 and operand.stride(1) == 1:
            return (
                f"{name} 的两个行距都是 1（{list(operand.shape)} 的向量）：每行的起点只隔"
                f" {operand.element_size()} B，DDR 到 L1B 的读要 {ROW_ALIGN} B 对齐，工具链出不了 ELF"
            )
    strides = {"self 的行距 0": a.stride(0)}
    if a.stride(1) != 1:  # 包装先把 A 拷成连续的：行距是 K，列的行距是 1
        strides = {"self 拷成连续之后的行距（K）": k}
    if 1 in b.stride():
        strides["mat2 的行距 0"], strides["mat2 的行距 1"] = b.stride(0), b.stride(1)
    else:  # 包装先把 B 拷成连续的：行距是 N（结果的行距也是 N，下面一并核）
        strides["mat2 拷成连续之后的行距（N）"] = n
    strides["结果的行距（N）"] = n
    for name, value in strides.items():
        if value != 1 and value * a.element_size() % ROW_ALIGN:
            return (
                f"{name} 是 {value}，乘元素字节数 {a.element_size()} 得 {value * a.element_size()} B，"
                f"不是 {ROW_ALIGN} B 的倍数：行距是 kernel 的标量实参，设备层核每行的起址落在 64 B 边界上"
            )
    return None


def _addmm_check(bound: dict) -> str | None:
    """带偏置的矩阵乘 ``addmm(bias, mat1, mat2)``。

    偏置是一维 ``[N]``（线性层）或同形 ``[M, N]``，``beta``、``alpha`` 是 1（FlagGems 的 dope 版只做这一种）；
    两个矩阵的约束同 :func:`_mm_check`。
    """
    bias, a, b = bound["self"], bound["mat1"], bound["mat2"]
    for name in ("beta", "alpha"):
        if bound.get(name, 1) != 1:
            return f"{name} 是 {bound[name]}：只收 1"
    why = _mm_check({"self": a, "mat2": b})
    if why is not None:
        return why
    m, n = a.shape[0], b.shape[1]
    if tuple(bias.shape) not in ((n,), (1, n), (m, n)):
        return f"偏置形状 {list(bias.shape)} 不是 [{n}]、[1, {n}] 或 [{m}, {n}]"
    return None


def _gelu_check(bound: dict) -> str | None:
    """gelu：带行距的输入要是「等距的行、末维紧排」，行宽与行距换成字节都是 64 的倍数。

    dope 版按行就地读（GEGLU 里 chunk 出来的 gate）；别的交回退。
    """
    x = bound["self"]
    if x.is_contiguous():
        return None
    if x.dim() < 2 or x.stride(-1) != 1:
        return "末维不紧排"
    step = x.stride(-2)
    for size, stride in reversed(list(zip(x.shape[:-1], x.stride()[:-1], strict=True))):
        if size != 1 and stride != step:
            return "行不等距"
        step *= size
    for name, value in (("行宽", x.shape[-1]), ("行距", x.stride(-2))):
        if value * x.element_size() % ROW_ALIGN:
            return f"{name} {value}，乘元素字节数 {x.element_size()} 不是 {ROW_ALIGN} B 的倍数"
    return None


PROFILES: dict[str, Profile] = {
    "aten::cat": Profile(own_layout=True, empty_when="output", check=_cat_check),
    "aten::index_select": Profile(
        index_args=frozenset({"index"}), check=_index_select_check, bounds=_index_select_bounds
    ),
    "aten::index.Tensor": Profile(
        index_args=frozenset({"indices"}), check=_index_check, bounds=_index_bounds
    ),
    "aten::gather": Profile(index_args=frozenset({"index"}), check=_gather_check, bounds=_gather_bounds),
    "aten::arange.start_out": Profile(empty_when="never", check=_arange_check),
    "aten::argmax": Profile(check=_argmax_check),
    "aten::sub.Tensor": Profile(check=_sub_check),
    "aten::mean.dim": Profile(check=_mean_check),
    "aten::copy_": Profile(own_layout=True, dtype_from="written", check=_copy_check),
    "aten::mm": Profile(own_layout=True, check=_mm_check),
    "aten::addmm": Profile(own_layout=True, check=_addmm_check),
    "aten::gelu": Profile(check=_gelu_check),
    # FlagGems dope 厂商版的 softmax 一行一个 program、按 dim % ndim 找维：0 维交成长 1 的一行
    "aten::_softmax": Profile(zero_dim_as_row=True),
}
