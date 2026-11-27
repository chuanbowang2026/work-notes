"""calBLAS 的预编 kernel（``libcalblas.so``）经本进程的设备层发射。

``libcalblas.so`` 只出计划（kernel 名、两核 ELF、kernel_id、按入口参数次序的实参与每个指针的读写范围），
⛔ 碰设备；
这里把计划搭成 ABI 记录 v2 与内核镜像（按 kernel 名缓存），
交给核心门面 ``eager.current().launch``——全进程只有一个设备层，
⛔ 在 torch 进程里另开 libdort。kernel 的尺寸是编译期常量：表里没有的形状 ``calblas_*`` 回 NOT_SUPPORTED，
调用方走别的实现。

开关：环境变量 ``TORCH_DOPE_CALBLAS`` 给 ``libcalblas.so`` 的路径（读法在 ``_options.calblas_path``）；
没设就用随包发的 ``torch_dope/lib/libcalblas.so``（发布轮子时拷进来，源码树里没有），
也没有就不用（:func:`library` 回 ``None``）。
假后端上 calBLAS 的 kernel 没有参考闭包，只在真板（``TORCH_DOPE_BACKEND=dort``）上有意义。
"""

import ctypes
import functools
import math
import os
import struct
import threading

import torch
from dopeadapter import eager

from torch_dope import _options

ENV = _options.CALBLAS
#: 发布轮子随包带的 ``libcalblas.so``（源码树里没有）
BUNDLED = os.path.join(os.path.dirname(__file__), "lib", "libcalblas.so")
MAX_ARGS = 16
#: ``calblas_status``
OK, NOT_SUPPORTED = 0, 1
#: ``calblas_arg.kind`` ⇒ ABI 记录里指针的访问方式
ACCESS = {0: "r", 1: "w", 2: "rw"}
#: ``calblas_arg.kind`` ⇒ ABI 记录里标量的种类（32 位字、64 位标量）
SCALARS = {3: "i32", 4: "i64"}
#: ``calblas_layout_desc.dir``
TO_NHWC, TO_NCHW = 0, 1
#: 视觉排布的边框宽与卷积输入末尾的余量（像素），同 calBLAS 的 ``BORDER``、``TAIL_PIXELS``
BORDER, TAIL_PIXELS = 2, 128


class _Arg(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("value", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


class _Plan(ctypes.Structure):
    _fields_ = [
        ("kernel", ctypes.c_void_p),
        ("kernel_len", ctypes.c_uint64),
        ("elf", ctypes.c_void_p * 2),
        ("elf_bytes", ctypes.c_uint64 * 2),
        ("nargs", ctypes.c_uint32),
        ("kernel_id", ctypes.c_uint32),
        ("args", _Arg * MAX_ARGS),
    ]


CONV2D_FIELDS = (
    "h",
    "w",
    "cin",
    "cout",
    "k",
    "s",
    "pin",
    "pin_offset",
    "pout",
    "pout_offset",
    "act",
    "residual",
    "pres",
    "pres_offset",
)


class _Conv2dDesc(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in CONV2D_FIELDS]


class _Conv2dPtrs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("x", "w", "b", "r", "y")]


class _LayoutDesc(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("dir", "h", "w", "c", "p")]


class _AttentionDesc(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("rows", "keys", "heads", "head", "scale_head", "mask")]


class _AttentionPtrs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("q", "k", "v", "mask", "o")]


class _ArgminDesc(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("rows", "n", "pitch")]


class _TransposeDesc(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("rows", "cols")]


class _GroupNormDesc(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("hw", "c", "groups", "eps_bits", "act")]


class _GroupNormPtrs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("x", "w", "b", "y")]


def norm_cols(n: int, hw: int) -> int:
    """group_norm! 一行几个像素（同 calBLAS 的 ``Cols::norm_cols``）：w、b 按它展开。"""
    cc = hw if hw < 128 else 128
    while cc > 16 and (hw % cc != 0 or (n // cc) % 8 != 0):
        cc //= 2
    return cc


class _ConvertDesc(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("kind", "n")]


#: ``calblas_convert_desc.kind``
I64_TO_F32, I32_TO_I64, F32_TO_BF16, IOTA, COUNT_NONZERO = 0, 1, 2, 3, 4
#: ``calblas_cmp_i64`` 的 op
CMP_OPS = {"gt": 0, "ge": 1, "lt": 2, "le": 3, "eq": 4, "ne": 5}
#: ``pick32!`` 搬的一条行（字节）：小块搬运只收至多这么大的张量
PICK_BYTES = 64
#: ``iota!`` 一块的元素数：0, 1, 2, … 按这个数的倍数写
IOTA_BLOCK = 32 * 32
#: ``f32_to_bf16!`` 一块的元素数：f32 ⇒ bf16 收这个数的任意倍数
F32_BF16_BLOCK = 32 * 256


class CalblasError(RuntimeError):
    """``calblas_*`` 回了 NOT_SUPPORTED 以外的错（参数、没有 ELF、库内部）：查表命中了却出不了计划。"""


class Library:
    """一个 ``libcalblas.so``：查计划、按 kernel 名缓存内核镜像、经设备层发射。"""

    def __init__(self, path: str):
        self.path = path
        self.lib = ctypes.CDLL(path)
        self.lib.calblas_version.restype = ctypes.c_char_p
        self.lib.calblas_conv2d.argtypes = [
            ctypes.POINTER(_Conv2dDesc),
            ctypes.POINTER(_Conv2dPtrs),
            ctypes.POINTER(_Plan),
        ]
        self.lib.calblas_attention.argtypes = [
            ctypes.POINTER(_AttentionDesc),
            ctypes.POINTER(_AttentionPtrs),
            ctypes.POINTER(_Plan),
        ]
        self.lib.calblas_transpose.argtypes = [
            ctypes.POINTER(_TransposeDesc),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(_Plan),
        ]
        self.lib.calblas_argmin.argtypes = [
            ctypes.POINTER(_ArgminDesc),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(_Plan),
        ]
        self.lib.calblas_cmp_i64.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int64,
            ctypes.POINTER(_Plan),
        ]
        self.lib.calblas_pick.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_Plan),
        ]
        self.lib.calblas_group_norm.argtypes = [
            ctypes.POINTER(_GroupNormDesc),
            ctypes.POINTER(_GroupNormPtrs),
            ctypes.POINTER(_Plan),
        ]
        self.lib.calblas_convert.argtypes = [
            ctypes.POINTER(_ConvertDesc),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(_Plan),
        ]
        self.lib.calblas_layout.argtypes = [
            ctypes.POINTER(_LayoutDesc),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(_Plan),
        ]
        self._images: dict[tuple, eager.KernelImage] = {}
        self._lock = threading.Lock()

    @property
    def version(self) -> str:
        return self.lib.calblas_version().decode()

    @staticmethod
    def _checked(status: int, what: str) -> bool:
        if status == OK:
            return True
        if status == NOT_SUPPORTED:
            return False
        raise CalblasError(
            f"[dope:calblas] {what}：calblas 回 {status}（2 参数不对、3 没有 ELF、4 库内部错）"
        )

    def _image(self, plan: _Plan) -> eager.KernelImage:
        name = ctypes.string_at(plan.kernel, plan.kernel_len).decode()
        # 读写范围写在 ABI 记录里：块数运行时给的 kernel（f32_to_bf16!）每种大小一份镜像
        key = (name, *(plan.args[i].bytes for i in range(plan.nargs)))
        with self._lock:
            image = self._images.get(key)
        if image is not None:
            return image
        elfs = [ctypes.string_at(plan.elf[i], plan.elf_bytes[i]) for i in range(2)]
        args = [
            {"kind": SCALARS[arg.kind], "name": f"p{i}", "stride": []}
            if arg.kind in SCALARS
            else {"kind": "ptr", "name": f"p{i}", "access": ACCESS[arg.kind], "extent": str(arg.bytes)}
            for i, arg in enumerate(plan.args[: plan.nargs])
        ]
        record = eager.AbiRecord(
            kernel=name,
            kernel_id=plan.kernel_id,
            expansion="single",
            elf_hash=tuple(eager.fnv1a64(elf) for elf in elfs),
            args=args,
            launch=[],
        )
        image = eager.KernelImage(record.to_text(), *elfs)
        with self._lock:
            return self._images.setdefault(key, image)

    def _launch(self, plan: _Plan) -> None:
        eager.current().launch(self._image(plan), [plan.args[i].value for i in range(plan.nargs)])

    def conv2d(self, desc: dict, x: int, w: int, b: int, r: int, y: int, *, run: bool = True) -> bool:
        """视觉排布上的 ``conv2d!``：表里没有回 False；``run`` 为假只查表（地址给 0）。"""
        plan = _Plan()
        found = self._checked(
            self.lib.calblas_conv2d(
                ctypes.byref(_Conv2dDesc(**desc)),
                ctypes.byref(_Conv2dPtrs(x, w, b, r, y)),
                ctypes.byref(plan),
            ),
            f"conv2d {desc}",
        )
        if found and run:
            self._launch(plan)
        return found

    def layout(
        self, direction: int, h: int, w: int, c: int, p: int, x: int, y: int, *, run: bool = True
    ) -> bool:
        """一张图在 NCHW 与视觉排布之间转换：表里没有回 False。"""
        plan = _Plan()
        desc = _LayoutDesc(direction, h, w, c, p)
        found = self._checked(
            self.lib.calblas_layout(ctypes.byref(desc), x, y, ctypes.byref(plan)),
            f"layout {direction} {h}×{w}×{c}",
        )
        if found and run:
            self._launch(plan)
        return found

    def attention(
        self, rows, keys, heads, head, scale_head, q, k, v, mask, o, *, full: bool = False, run: bool = True
    ) -> bool:
        """多行注意力（k 是 :meth:`transpose` 转好的 [头, head, keys]）：表里没有回 False。

        ``full`` 为假时掩码是 bf16 ``[keys]``（按 key），为真时是整张 ``[rows, keys]``。
        """
        plan = _Plan()
        desc = _AttentionDesc(rows, keys, heads, head, scale_head, int(full))
        ptrs = _AttentionPtrs(q, k, v, mask, o)
        found = self._checked(
            self.lib.calblas_attention(ctypes.byref(desc), ctypes.byref(ptrs), ctypes.byref(plan)),
            f"attention {rows}×{keys}×{heads}×{head}",
        )
        if found and run:
            self._launch(plan)
        return found

    def transpose(self, rows: int, cols: int, x: int, y: int, *, run: bool = True) -> bool:
        """二维转置 [rows][cols] ⇒ [cols][rows]：表里没有回 False。"""
        plan = _Plan()
        found = self._checked(
            self.lib.calblas_transpose(ctypes.byref(_TransposeDesc(rows, cols)), x, y, ctypes.byref(plan)),
            f"transpose {rows}×{cols}",
        )
        if found and run:
            self._launch(plan)
        return found

    def group_norm(self, hw, c, groups, eps, act, x, w, b, y, *, run: bool = True) -> bool:
        """GroupNorm（w、b 是按 :func:`norm_cols` 展开的 f32 ``[c · hw / cols][8]``）：表里没有回 False。"""
        plan = _Plan()
        eps_bits = struct.unpack("<I", struct.pack("<f", eps))[0]
        desc = _GroupNormDesc(hw, c, groups, eps_bits, act)
        found = self._checked(
            self.lib.calblas_group_norm(
                ctypes.byref(desc), ctypes.byref(_GroupNormPtrs(x, w, b, y)), ctypes.byref(plan)
            ),
            f"group_norm {hw}×{c}",
        )
        if found and run:
            self._launch(plan)
        return found

    def copy_transpose(self, source, destination) -> bool:
        """设备内拷贝若是「批 × 二维转置」，交给 ``transpose2d!``，回是否做完。

        「批 × 二维转置」：目标连续，源是某块连续内存换了两段维的次序。框架里的
        ``rearrange('b c h w -> b (h w) c')``、注意力的 ``k.transpose`` 之后的 ``contiguous()`` 都是这种。
        """
        if (
            source.dtype != torch.bfloat16
            or destination.dtype != source.dtype
            or source.shape != destination.shape
        ):
            return False
        if not destination.is_contiguous() or source.is_contiguous():
            return False
        dims = [(n, st) for n, st in zip(source.shape, source.stride(), strict=True) if n != 1]
        sizes = [n for n, _ in dims]
        order = sorted(range(len(dims)), key=lambda i: -dims[i][1])
        expected = 1
        for i in reversed(order):  # 源按这个次序是不是一块紧排的内存
            if dims[i][1] != expected:
                return False
            expected *= dims[i][0]
        k = 0
        while k < len(order) and order[k] == k:
            k += 1
        rest = order[k:]
        if not rest:
            return False
        j = rest[0]
        if rest != list(range(j, len(dims))) + list(range(k, j)):
            return False
        batch = math.prod(sizes[:k])
        rows, cols = math.prod(sizes[j:]), math.prod(sizes[k:j])
        if not self.transpose(rows, cols, 0, 0, run=False):
            return False
        step = rows * cols * source.element_size()
        for b in range(batch):
            self.transpose(rows, cols, source.data_ptr() + b * step, destination.data_ptr() + b * step)
        return True

    def convert(self, kind: int, n: int, x: int, y: int, *, run: bool = True) -> bool:
        """64 位整数的进出（KS1 没有 64 位整数运算），n 个元素：表里没有回 False。

        ``kind`` 是 ``I64_TO_F32``、``I32_TO_I64`` 或 ``F32_TO_BF16``
        （n 是 ``F32_BF16_BLOCK`` 的倍数，块数运行时给）。
        """
        plan = _Plan()
        found = self._checked(
            self.lib.calblas_convert(ctypes.byref(_ConvertDesc(kind, n)), x, y, ctypes.byref(plan)),
            f"convert {kind} × {n}",
        )
        if found and run:
            self._launch(plan)
        return found

    def iota(self, n: int, y: int, *, run: bool = True) -> bool:
        """往 y 写 f32 的 0, 1, …, n − 1（n 是 ``IOTA_BLOCK`` 的倍数）：表里没有回 False。"""
        return self.convert(IOTA, n, 0, y, run=run)

    def count_nonzero(self, n: int, x: int, y: int, *, run: bool = True) -> bool:
        """f32 x 的 n 个元素里非零的个数 ⇒ y 的 int64 标量（n 是 ``IOTA_BLOCK`` 的倍数，y 整条 64 B 写）。"""
        return self.convert(COUNT_NONZERO, n, x, y, run=run)

    def cmp_i64(self, op: int, x: int, y: int, scalar: int, *, run: bool = True) -> bool:
        """对齐的 int64 标量 x 与常数比较 ⇒ y 的 bool（y 整条 64 B 写）；op 见 ``CMP_OPS``。"""
        plan = _Plan()
        found = self._checked(self.lib.calblas_cmp_i64(op, x, y, scalar, ctypes.byref(plan)), f"cmp_i64 {op}")
        if found and run:
            self._launch(plan)
        return found

    def pick(self, src: int, dst: int, off: int, j: int, *, run: bool = True) -> bool:
        """``pick32!``：源行第 off 个 4 字节元素放进目标行的第 j 个（两行起址都对齐到 64 B），位型不变。"""
        plan = _Plan()
        found = self._checked(
            self.lib.calblas_pick(src, dst, off, j, ctypes.byref(plan)), f"pick {off} ⇒ {j}"
        )
        if found and run:
            self._launch(plan)
        return found

    def argmin(self, rows: int, n: int, pitch: int, x: int, y: int, *, run: bool = True) -> bool:
        """f32 ``[rows, n]``（行距 pitch）每行最小值的下标 ⇒ int64 ``[rows]``（y 整条 64 B 写）。

        表里没有回 False。
        """
        plan = _Plan()
        found = self._checked(
            self.lib.calblas_argmin(ctypes.byref(_ArgminDesc(rows, n, pitch)), x, y, ctypes.byref(plan)),
            f"argmin {rows}×{n}（行距 {pitch}）",
        )
        if found and run:
            self._launch(plan)
        return found

    def _words(self, t):
        """按 i32 看的一维视图；不是连续的、4 或 8 字节元素、至多 64 B、存储按 64 B 取整的回 ``None``。"""
        if (
            not t.is_contiguous()
            or t.element_size() not in (4, 8)
            or t.numel() * t.element_size() > PICK_BYTES
            or t.untyped_storage().nbytes() % PICK_BYTES
        ):
            return None
        return t.reshape(-1).view(torch.int32)

    def _place(self, words: list, like) -> "torch.Tensor":
        """几个 i32 元素（各自的一维视图，起址任意）按次序搬进一条新的对齐行，返回前 len(words) 个。"""
        line = torch.empty(PICK_BYTES // 4, dtype=torch.int32, device=like.device)
        for j, word in enumerate(words):
            address = word.data_ptr()
            self.pick(address - address % PICK_BYTES, line.data_ptr(), (address % PICK_BYTES) // 4, j)
        return line[: len(words)]

    def realign(self, t):
        """起址不在 64 B 边界上的小张量（``sigmas[i]`` 一类子视图）⇒ 对齐的副本。

        位型不变，都在设备上；做不了回 ``None``。
        """
        words = self._words(t)
        if words is None or not self.pick(0, 0, 0, 0, run=False):
            return None
        return self._place([words[i] for i in range(words.numel())], t).view(t.dtype).reshape(t.shape)

    def tiny_cat(self, tensors, dim: int):
        """结果至多 64 B 的 cat（``torch.cat([timestep] * 2)`` 一类）：逐个元素搬进一条对齐的行。

        各输入的元素在结果里的次序在主机上按下标算（元数据，不碰数据）；做不了回 ``None``。
        """
        parts = [t for t in tensors if t.numel()]
        if not parts or len({t.dtype for t in parts}) != 1:
            return None
        found = [self._words(t) for t in parts]
        if any(w is None for w in found) or not self.pick(0, 0, 0, 0, run=False):
            return None
        width = parts[0].element_size() // 4
        labels = [
            torch.arange(t.numel() * width).reshape(*t.shape, width) + (k << 20) for k, t in enumerate(parts)
        ]
        order = torch.cat(labels, dim % parts[0].dim()).reshape(-1).tolist()
        if len(order) * 4 > PICK_BYTES:
            return None
        words = [found[label >> 20][label & 0xFFFFF] for label in order]
        shape = list(parts[0].shape)
        shape[dim % parts[0].dim()] = sum(t.shape[dim % parts[0].dim()] for t in parts)
        return self._place(words, parts[0]).view(parts[0].dtype).reshape(shape)

    def copy_convert(self, source, destination) -> bool:
        """两边连续的转 dtype 拷贝交给 calBLAS，回是否做完。

        int64 ⇒ f32（时间步一类）交给 ``i64_to_f32!``；f32 ⇒ bf16（VAE 的大特征图，元素数是
        ``F32_BF16_BLOCK`` 的倍数）交给 ``f32_to_bf16!``。
        """
        if source.shape != destination.shape or not (source.is_contiguous() and destination.is_contiguous()):
            return False
        kind = {(torch.int64, torch.float32): I64_TO_F32, (torch.float32, torch.bfloat16): F32_TO_BF16}.get(
            (source.dtype, destination.dtype)
        )
        if kind is None or (kind == F32_TO_BF16 and source.numel() % F32_BF16_BLOCK):
            return False
        return self.convert(kind, source.numel(), source.data_ptr(), destination.data_ptr())


@functools.cache
def library() -> Library | None:
    """加载 ``libcalblas.so``（每进程一次）：环境变量给的优先，其次随包发的，都没有回 ``None``。"""
    path = _options.calblas_path() or (BUNDLED if os.path.isfile(BUNDLED) else None)
    return Library(path) if path else None
