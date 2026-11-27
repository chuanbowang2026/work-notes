"""卷积网络（SD1.5 一类：UNet、VAE、CLIP）要的几个大算子，在 dope 上由已登记的设备算子拼出来。

拼的是：``convolution``（二维、不转置、groups 1、dilation 1）、``group_norm``、``layer_norm``、
``scaled_dot_product_attention``（不带掩码、不因果、不 dropout）、``bmm``、``upsample_nearest2d``（整数倍）。
每一个都只用门卫已登记的设备算子（``mm``、``add``、``mul``、``sub``、``mean.dim``、``rsqrt``、``_softmax``）和
机制类（创建、视图、``copy_``、``fill_``），所以「在设备上算」的范围与门卫一致：
门卫哪天收了更快的单个 kernel，
这里换成直接调它，签名不变。

**为什么要补齐**：矩阵乘的每个不等于 1 的行距、换成字节都要是 64 的倍数（设备层核每行起址落在 64 B 边界，
见 ``_profiles._mm_check``），SD 里 K（卷积 C·kh·kw、注意力头宽 40）、N（交叉注意力的键长 77、低分辨率的
H·W）常常不是。办法是把操作数拷进补零的缓冲再乘、结果切回去：补的零对乘积没有贡献，结果与不补逐位相同
（TU 的 aligned16 累加里多出来的积都是 0）。注意力补齐的键另加一行 −3e38 的偏置，softmax 之后权重是 0。

**卷积 = im2col + 一次矩阵乘**：每个抽头（kh、kw）把补边之后图像的那一块（步长 s 的视图）拷进 ``cols`` 的
C 行，权重按 ``[Cout, kh, kw, C]`` 排成 ``[Cout, C·kh·kw]``（只排一次，按权重张量缓存），一次 ``mm`` 出
``[Cout, Ho·Wo]``，再加偏置。批里每张图各做一遍。

**归一化在 f32 里算**：bf16 的输入先转 f32（转换是真算子，``copy_``），均值、方差、rsqrt 都是 f32，
最后转回输入的 dtype，与 torch 在 CPU 上的做法一致（它也在 f32 里累加）。

不收的调用（转置卷积、分组卷积、带掩码的注意力……）交回原来的路：卷积是 C++ 的
``convolution_overrideable`` 回退钩子，别的是 torch 的组合实现（拆成更小的算子，各自走门卫或回退）。
"""

import math
import threading

import torch

from torch_dope import _fallback, _profiles, calblas, registry

#: 一行的起址要落在 64 B 边界：bf16 32 个元素、f32 16 个
ROW_ALIGN_BYTES = 64
#: 补齐的键在注意力分数上加的偏置：bf16 与 f32 里都是有限数，exp 之后是 0
MASKED = -3.0e38


def _ceil_to(n: int, m: int) -> int:
    return -(-n // m) * m


def _row_elems(dtype: torch.dtype) -> int:
    return ROW_ALIGN_BYTES // torch.empty((), dtype=dtype).element_size()


def _aligned_stride(t: torch.Tensor, dim: int) -> bool:
    stride = t.stride(dim)
    return stride == 1 or stride * t.element_size() % ROW_ALIGN_BYTES == 0


def _padded(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """二维 ``x`` 放进 ``[rows, cols]`` 的零缓冲（已经是这个形状、行距对齐时原样返回）。

    源是连续的、行宽不是 64 B 的整倍数时（卷积 conv_in 的权重 [320, 36] 一类），拷贝进不了设备 kernel：
    列的补齐改成右乘一个 0/1 选择块（:func:`_select`，几行拼成对齐的一行，逐位精确），再补行。
    """
    if tuple(x.shape) == (rows, cols) and x.stride(1) == 1 and _aligned_stride(x, 0):
        return x
    width = x.shape[1]
    if x.is_contiguous() and width < cols and not _aligned_stride(x, 0) and x.dtype == torch.bfloat16:

        def build():
            block = torch.zeros((width, cols))
            block[torch.arange(width), torch.arange(width)] = 1
            return block

        widened = _select(x, ("pad", width, cols), build, cols)
        if x.shape[0] == rows:
            return widened
        out = torch.zeros((rows, cols), dtype=x.dtype, device=x.device)
        out[: x.shape[0]].copy_(widened)
        return out
    out = torch.zeros((rows, cols), dtype=x.dtype, device=x.device)
    out[: x.shape[0], : x.shape[1]].copy_(x)
    return out


class AlignedMatmul:
    """设备上的二维矩阵乘：K、N 不满 64 B 的整倍数时补零再乘，结果切回 ``[M, N]``。"""

    def __init__(self, a: torch.Tensor, b: torch.Tensor):
        self.a, self.b = a, b
        self.k, self.n = b.shape
        unit = _row_elems(a.dtype)
        self.kp, self.np = _ceil_to(self.k, unit), _ceil_to(max(self.n, 2), unit)

    def operands(self) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = self.a, self.b
        if a.stride(1) != 1 or self.kp != self.k or not _aligned_stride(a, 0):
            a = _padded(a, a.shape[0], self.kp)
        transposed_ok = b.stride(0) == 1 and _aligned_stride(b, 1) and self.kp == self.k and self.np == self.n
        row_ok = b.stride(1) == 1 and _aligned_stride(b, 0) and self.kp == self.k and self.np == self.n
        if not (transposed_ok or row_ok):
            b = _padded(b, self.kp, self.np)
        return a, b

    def __call__(self) -> torch.Tensor:
        a, b = self.operands()
        out = torch.mm(a, b)
        return out if self.np == self.n else out[:, : self.n]


class Selection:
    """0/1 选择矩阵（每列至多一个 1）：右乘它就是「把行里的元素搬到别的列」，乘积逐位精确。

    设备上任意起址、任意行距的拷贝不一定收（起址要落在 64 B 边界、行距换成字节要是 64 的倍数），而对齐的整行
    矩阵乘总是收的；补边、取窗口、切头、上采样都写成 ``mm(对齐的行, 选择矩阵)``。
    矩阵在主机上按几何形状造一次、
    传上设备，按（设备、dtype、几何）缓存。
    """

    _lock = threading.Lock()
    _cache: dict[tuple, torch.Tensor] = {}

    @classmethod
    def get(cls, key: tuple, build, like: torch.Tensor) -> torch.Tensor:
        full = (like.device, like.dtype, *key)
        with cls._lock:
            hit = cls._cache.get(full)
        if hit is None:
            hit = build().to(dtype=like.dtype).to(like.device)
            with cls._lock:
                cls._cache[full] = hit
        return hit

    @staticmethod
    def block_diag(block: torch.Tensor, g: int) -> torch.Tensor:
        return torch.block_diag(*([block] * g)) if g > 1 else block


def _group(width: int, unit: int) -> int:
    """要几行拼成一行，拼出来的行宽才是 ``unit`` 的整倍数（行距对齐）。"""
    return unit // math.gcd(width, unit)


def _select(x2d: torch.Tensor, block_key: tuple, build_block, out_width: int) -> torch.Tensor:
    """连续的 ``[R, W]``，每行右乘同一个选择块 ``[W, out_width]``，得 ``[R, out_width]``。

    ``W`` 不对齐时 g 行拼成一行、选择块按块对角铺 g 份（R 要是 g 的倍数），
    出来的仍是连续的 ``[R, out_width]``；R 不是 g 的倍数时先补行。
    """
    rows, width = x2d.shape
    unit = _row_elems(x2d.dtype)
    g = _group(width, unit)
    while (g * out_width) % unit:
        g *= 2
    padded = _ceil_to(rows, g)
    if padded != rows:  # 行数凑不成整组（77×77 的掩码、4×4 的权重）：整块按一维拷进补零的缓冲，补到整组
        flat = torch.zeros(padded * width, dtype=x2d.dtype, device=x2d.device)
        flat[: rows * width].copy_(x2d.reshape(-1))
        x2d = flat.view(padded, width)
    sel = Selection.get((*block_key, g), lambda: Selection.block_diag(build_block(), g), x2d)
    out = torch.mm(x2d.reshape(padded // g, g * width), sel).reshape(padded, out_width)
    return out if padded == rows else out[:rows]


class Conv2d:
    """二维卷积：选择矩阵做 im2col（补边、步长、抽头一并做掉），一次 ``mm`` 乘权重，加偏置。

    行宽对齐（W 与 Wo 都是 64 B 的整倍数）时按列移位：先补上下边，每个列抽头 j 一次 ``mm``（[W, Wo] 的选择块，
    含左右补边与步长），行抽头 i 是结果的行视图（起址与行距都对齐），拷进 ``cols``；否则整张图一次 ``mm``：
    ``[H·W, 抽头·Ho·Wo]`` 的选择块。``cols`` 的行序是（c、抽头），
    权重 ``[Cout, C, kh, kw]`` 原样就是 ``[Cout, C·kh·kw]``。
    """

    def __init__(self, x, weight, bias, stride, padding):
        self.x, self.weight, self.bias = x, weight, bias
        self.c_out, self.c, self.kh, self.kw = weight.shape
        self.sh, self.sw = stride
        self.ph, self.pw = padding
        n, c, h, w = x.shape
        self.n, self.h, self.w = n, h, w
        self.ho = (h + 2 * self.ph - self.kh) // self.sh + 1
        self.wo = (w + 2 * self.pw - self.kw) // self.sw + 1
        self.unit = _row_elems(x.dtype)
        self.taps = self.kh * self.kw
        self.hw = self.ho * self.wo
        self.hwp = _ceil_to(max(self.hw, 2), self.unit)

    def _window_block(self) -> torch.Tensor:
        """``[H·W, 抽头·HWp]`` 的选择块。

        抽头 (i, j) 的第 (oh, ow) 列取输入的 (oh·sh + i − ph, ow·sw + j − pw)，出界是 0。
        """
        sel = torch.zeros((self.h * self.w, self.taps * self.hwp))
        for i in range(self.kh):
            for j in range(self.kw):
                base = (i * self.kw + j) * self.hwp
                for oh in range(self.ho):
                    ih = oh * self.sh + i - self.ph
                    if not 0 <= ih < self.h:
                        continue
                    for ow in range(self.wo):
                        iw = ow * self.sw + j - self.pw
                        if 0 <= iw < self.w:
                            sel[ih * self.w + iw, base + oh * self.wo + ow] = 1
        return sel

    def _column_block(self, j: int) -> torch.Tensor:
        """``[W, Wo]``：第 ow 列取输入的第 ow·sw + j − pw 列，出界是 0。"""
        sel = torch.zeros((self.w, self.wo))
        for ow in range(self.wo):
            iw = ow * self.sw + j - self.pw
            if 0 <= iw < self.w:
                sel[iw, ow] = 1
        return sel

    def _rows_aligned(self) -> bool:
        return self.w % self.unit == 0 and self.wo % self.unit == 0 and self.hwp == self.hw

    def columns(self, image: torch.Tensor) -> torch.Tensor:
        """一张图 ``[C, H, W]`` 的 im2col：``[C·抽头, HWp]``。"""
        if self.taps == 1 and self.sh == self.sw == 1 and self.ph == self.pw == 0 and self.hw == self.hwp:
            return image.reshape(self.c, self.hw)
        if not self._rows_aligned():
            key = ("conv", self.h, self.w, self.kh, self.kw, self.sh, self.sw, self.ph, self.pw)
            cols = _select(
                image.reshape(self.c, self.h * self.w), key, self._window_block, self.taps * self.hwp
            )
            return cols.reshape(self.c * self.taps, self.hwp)
        hp = self.h + 2 * self.ph
        padded = image.reshape(self.c, self.h, self.w)
        if self.ph:
            padded = torch.zeros((self.c, hp, self.w), dtype=image.dtype, device=image.device)
            padded[:, self.ph : self.ph + self.h].copy_(image)
        cols = torch.empty((self.c, self.taps, self.hw), dtype=image.dtype, device=image.device)
        for j in range(self.kw):
            key = ("conv-col", self.w, self.wo, self.sw, self.pw, j)
            shifted = _select(
                padded.reshape(self.c * hp, self.w), key, lambda j=j: self._column_block(j), self.wo
            ).reshape(self.c, hp, self.wo)
            for i in range(self.kh):
                rows = shifted[:, i : i + self.sh * (self.ho - 1) + 1 : self.sh]
                cols[:, i * self.kw + j].view(self.c, self.ho, self.wo).copy_(rows)
        return cols.reshape(self.c * self.taps, self.hw)

    def __call__(self) -> torch.Tensor:
        weight = self.weight.reshape(self.c_out, self.c * self.taps)
        out = torch.empty((self.n, self.c_out, self.ho, self.wo), dtype=self.x.dtype, device=self.x.device)
        for index in range(self.n):
            res = AlignedMatmul(weight, self.columns(self.x[index]))()  # [Cout, HWp]
            res = res[:, : self.hw]
            if self.bias is not None:
                res = res + self.bias.reshape(self.c_out, 1)
            out[index].view(self.c_out, self.hw).copy_(res)
        return out


class Attention:
    """``softmax(q·kᵀ·scale)·v``，逐（批、头）一组 ``mm``、``_softmax``、``mm``。

    q、k、v 先各用一次 ``mm`` 摆成 ``[B, 行, H·Dp]``（每头补到 Dp = 64 B 的整倍数；
    q 的选择块里放的是 scale，顺手
    乘掉），k、v 的行再补到 Sp：每头的切片起址、行距都对齐。补齐的键加一行 −3e38 的偏置，
    softmax 之后权重是 0。
    出来的 ``[B, L, H·Dp]`` 再一次 ``mm`` 去掉补的列，
    交回 ``[B, H, L, D]`` 的视图（与 ComfyUI 一类调用方随后的
    ``transpose(1, 2).reshape`` 正好对上）。
    """

    def __init__(self, q, k, v, scale):
        self.q, self.k, self.v = q, k, v
        self.b, self.heads, self.l, self.d = q.shape
        self.s = k.shape[-2]
        self.dv = v.shape[-1]
        self.scale = 1.0 / math.sqrt(self.d) if scale is None else scale
        self.unit = _row_elems(q.dtype)
        self.dp = _ceil_to(self.d, self.unit)
        self.dvp = _ceil_to(self.dv, self.unit)
        self.sp = _ceil_to(self.s, self.unit)

    @staticmethod
    def _rows(t: torch.Tensor) -> torch.Tensor:
        """``[B, H, R, D]`` ⇒ 连续的 ``[B·R, H·D]``（多数调用方给的就是这个的转置视图，不拷）。"""
        b, h, r, d = t.shape
        merged = t.transpose(1, 2)
        if not merged.is_contiguous():
            merged = merged.contiguous()
        return merged.reshape(b * r, h * d)

    def _pad_heads(self, t: torch.Tensor, width: int, padded: int, value: float) -> torch.Tensor:
        """``[B·R, H·width]`` ⇒ ``[B·R, H·padded]``：每头的列补到 ``padded``，乘上 ``value``。"""
        if width == padded and value == 1.0:
            return self._rows(t)

        def build():
            block = torch.zeros((width, padded))
            block[torch.arange(width), torch.arange(width)] = value
            return torch.block_diag(*([block] * self.heads))

        key = ("attn-pad", self.heads, width, padded, value)
        return _select(self._rows(t), key, build, self.heads * padded)

    def _keys(self, t: torch.Tensor, width: int, padded: int) -> torch.Tensor:
        """k、v：``[B, Sp, H·padded]``，补的行是 0。"""
        rows = self._pad_heads(t, width, padded, 1.0).reshape(self.b, self.s, self.heads * padded)
        if self.sp == self.s:
            return rows
        out = torch.zeros((self.b, self.sp, self.heads * padded), dtype=t.dtype, device=t.device)
        out[:, : self.s].copy_(rows)
        return out

    def __call__(self) -> torch.Tensor:
        q = self._pad_heads(self.q, self.d, self.dp, self.scale).reshape(self.b, self.l, self.heads * self.dp)
        k = self._keys(self.k, self.d, self.dp)
        v = self._keys(self.v, self.dv, self.dvp)
        bias = None
        if self.sp != self.s:
            bias = torch.zeros((1, self.sp), dtype=self.q.dtype, device=self.q.device)
            bias[:, self.s :].fill_(MASKED)
        out = torch.empty((self.b, self.l, self.heads * self.dvp), dtype=self.q.dtype, device=self.q.device)
        for b in range(self.b):
            for h in range(self.heads):
                qh = q[b, :, h * self.dp : (h + 1) * self.dp]
                kh = k[b, :, h * self.dp : (h + 1) * self.dp]
                vh = v[b, :, h * self.dvp : (h + 1) * self.dvp]
                scores = torch.mm(qh, kh.t())  # [L, Sp]
                if bias is not None:
                    scores = scores + bias
                out[b, :, h * self.dvp : (h + 1) * self.dvp].copy_(torch.mm(torch.softmax(scores, -1), vh))
        rows = out.reshape(self.b * self.l, self.heads * self.dvp)
        if self.dvp != self.dv:

            def build():
                block = torch.zeros((self.dvp, self.dv))
                block[torch.arange(self.dv), torch.arange(self.dv)] = 1
                return torch.block_diag(*([block] * self.heads))

            rows = _select(rows, ("attn-unpad", self.heads, self.dvp, self.dv), build, self.heads * self.dv)
        return rows.reshape(self.b, self.l, self.heads, self.dv).transpose(1, 2)


class CalblasAttention(Attention):
    """注意力交给 calBLAS 的预编 kernel。

    每个 batch 一次 K 转置（``calblas_transpose``）加一次多行注意力（``calblas_attention``）。
    头宽补到 64 B 的整倍数、key 行数补到 128 的倍数（补的 key 用掩码去掉），
    补齐的写法同 :class:`Attention`（选择矩阵的 mm，逐位精确），scale 交给 kernel（按真头宽）。
    两个 kernel 都要在开着的形状档里，缺一个就不走这条路（:meth:`plan` 回 ``None``）。
    """

    KEY_BLOCK = 128
    _masks: dict[tuple, torch.Tensor] = {}

    #: q 的行数补到这个数的倍数（kernel 一次算 16 行）
    ROW_BLOCK = 16

    def __init__(self, lib, q, k, v, scale, attn_mask=None):
        super().__init__(q, k, v, scale)
        self.lib = lib
        self.sp = _ceil_to(self.s, self.KEY_BLOCK)
        self.lp = _ceil_to(self.l, self.ROW_BLOCK)
        self.attn_mask = attn_mask

    @classmethod
    def plan(cls, q, k, v, scale, attn_mask=None):
        """走得了 calBLAS 就回实例，否则 ``None``。

        ``attn_mask`` 收 bf16 的加性掩码，要整张 ``[L, S]``
        （前面的维都是 1，所有批与头共用：CLIP 的因果掩码）。
        """
        lib = calblas.library()
        if lib is None or q.dim() != 4 or k.shape[-1] != q.shape[-1] or v.shape[-1] != q.shape[-1]:
            return None
        if attn_mask is not None and (
            attn_mask.dtype != q.dtype
            or tuple(attn_mask.shape[-2:]) != (q.shape[-2], k.shape[-2])
            or any(n != 1 for n in attn_mask.shape[:-2])
        ):
            return None
        att = cls(lib, q, k, v, scale, attn_mask)
        if scale is not None and not math.isclose(scale, 1.0 / math.sqrt(att.d), rel_tol=1e-6):
            return None
        width = att.heads * att.dp
        full = attn_mask is not None
        found = lib.attention(att.lp, att.sp, att.heads, att.dp, att.d, 0, 0, 0, 0, 0, full=full, run=False)
        return att if found and lib.transpose(att.sp, width, 0, 0, run=False) else None

    def _key_mask(self) -> torch.Tensor:
        """bf16 ``[Sp]``：真 key 是 0，补的 key 是 −MAX（常量，按形状造一次）。"""
        key = (self.s, self.sp, self.q.device)
        mask = self._masks.get(key)
        if mask is None:
            host = torch.zeros(self.sp, dtype=torch.bfloat16)
            host[self.s :] = MASKED
            mask = self._masks[key] = host.to(self.q.device)
        return mask

    def _mask(self) -> torch.Tensor:
        """交给 kernel 的掩码：按 key 的 ``[Sp]``；调用方给了掩码时整张 ``[Lp, Sp]``。

        整张的补行是 0、补的 key 是 −MAX。
        """
        if self.attn_mask is None:
            return self._key_mask()
        plane = self.attn_mask.reshape(self.l, self.s)
        if not plane.is_contiguous():
            plane = plane.contiguous()
        return _padded(plane, self.lp, self.sp) + self._key_mask()

    def _rows_padded(self, t: torch.Tensor) -> torch.Tensor:
        """``[B, L, W]`` ⇒ ``[B, Lp, W]``，补的行是 0（行距 W 已对齐：整行拷）。"""
        if self.lp == self.l:
            return t
        out = torch.zeros((self.b, self.lp, t.shape[-1]), dtype=t.dtype, device=t.device)
        out[:, : self.l].copy_(t)
        return out

    def __call__(self) -> torch.Tensor:
        width = self.heads * self.dp
        q = self._rows_padded(self._pad_heads(self.q, self.d, self.dp, 1.0).reshape(self.b, self.l, width))
        k = self._keys(self.k, self.d, self.dp)
        v = self._keys(self.v, self.dv, self.dvp)
        mask = self._mask()
        kt = torch.empty((width, self.sp), dtype=self.q.dtype, device=self.q.device)
        out = torch.empty((self.b, self.lp, width), dtype=self.q.dtype, device=self.q.device)
        for b in range(self.b):
            self.lib.transpose(self.sp, width, k[b].data_ptr(), kt.data_ptr())
            self.lib.attention(
                self.lp,
                self.sp,
                self.heads,
                self.dp,
                self.d,
                q[b].data_ptr(),
                kt.data_ptr(),
                v[b].data_ptr(),
                mask.data_ptr(),
                out[b].data_ptr(),
                full=self.attn_mask is not None,
            )
        rows = out[:, : self.l].reshape(self.b * self.l, width)
        if self.dvp != self.dv:

            def build():
                block = torch.zeros((self.dvp, self.dv))
                block[torch.arange(self.dv), torch.arange(self.dv)] = 1
                return torch.block_diag(*([block] * self.heads))

            rows = _select(rows, ("attn-unpad", self.heads, self.dvp, self.dv), build, self.heads * self.dv)
        return rows.reshape(self.b, self.l, self.heads, self.dv).transpose(1, 2)


class CalblasGroupNorm:
    """GroupNorm 交给 calBLAS 的 ``group_norm!``：每张图一次发射（组内两遍求均值方差、f32、仿射）。

    w、b 按 kernel 的行宽展开成 f32 ``[C · HW / cols][8]``（每行一个值写 8 份），
    按（权重的存储、像素数）缓存。
    """

    _expanded: dict[tuple, tuple] = {}

    def __init__(self, lib, x, groups, weight, bias, eps):
        self.lib, self.x, self.groups, self.weight, self.bias, self.eps = lib, x, groups, weight, bias, eps
        self.n, self.c = x.shape[:2]
        self.hw = x[0, 0].numel()

    @classmethod
    def plan(cls, x, groups, weight, bias, eps):
        lib = calblas.library()
        if lib is None or x.dim() < 3 or x.dtype != torch.bfloat16 or not x.is_contiguous():
            return None
        if weight is None or bias is None:
            return None
        norm = cls(lib, x, groups, weight, bias, eps)
        return norm if lib.group_norm(norm.hw, norm.c, groups, eps, 0, 0, 0, 0, 0, run=False) else None

    def _lines(self):
        key = (self.weight.data_ptr(), self.bias.data_ptr(), self.hw, self.c)
        hit = self._expanded.get(key)
        if hit is not None:
            return hit[2], hit[3]
        cols = calblas.norm_cols(self.c // self.groups * self.hw, self.hw)
        per = self.hw // cols

        def lines(t):
            return (
                t.detach()
                .float()
                .cpu()
                .repeat_interleave(per)
                .unsqueeze(1)
                .expand(-1, 8)
                .contiguous()
                .to(self.x.device)
            )

        w, b = lines(self.weight), lines(self.bias)
        self._expanded[key] = (self.weight, self.bias, w, b)
        return w, b

    def __call__(self):
        w, b = self._lines()
        out = torch.empty_like(self.x)
        for index in range(self.n):
            self.lib.group_norm(
                self.hw,
                self.c,
                self.groups,
                self.eps,
                0,
                self.x[index].data_ptr(),
                w.data_ptr(),
                b.data_ptr(),
                out[index].data_ptr(),
            )
        return out


class Norm:
    """在 f32 里按行做 ``(x − mean)·rsqrt(var + eps)``：行是 group_norm 的一组、layer_norm 的最后几维。"""

    def __init__(self, rows: torch.Tensor, eps: float):
        self.rows, self.eps = rows, eps

    def __call__(self) -> torch.Tensor:
        x = self.rows.float() if self.rows.dtype != torch.float32 else self.rows
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        var = (centered * centered).mean(-1, keepdim=True)
        return centered * torch.rsqrt(var + self.eps)


class CalblasConv2d:
    """二维卷积交给 calBLAS 的预编 kernel（``libcalblas.so``，见 :mod:`torch_dope.calblas`）。

    calBLAS 的卷积在视觉排布上算（NHWC、四周两圈边框）：每张图 NCHW ⇒ 视觉排布（``calblas_layout``）
    ⇒ ``conv2d!`` ⇒ 转回 NCHW。
    权重排成 ``[k][k][cin][cout]``、偏置转 f32，按权重张量缓存（权重常驻，只排一次）。
    三个 kernel 都要在开着的形状档里，
    缺一个就不走这条路（:meth:`plan` 回 ``None``）。
    """

    _weights: dict[tuple, tuple] = {}

    def __init__(self, lib, x, weight, bias, stride, padding):
        self.lib, self.x, self.weight, self.bias = lib, x, weight, bias
        self.n, self.c, self.h, self.w = x.shape
        self.cout, _, self.k, _ = weight.shape
        self.s = stride[0]
        self.ho = self.h // self.s
        self.desc = dict(
            h=self.ho,
            w=self.ho,
            cin=self.c,
            cout=self.cout,
            k=self.k,
            s=self.s,
            pin=self.c,
            pin_offset=0,
            pout=self.cout,
            pout_offset=0,
            act=0,
            residual=0,
            pres=0,
            pres_offset=0,
        )

    @classmethod
    def plan(cls, x, weight, bias, stride, padding):
        lib = calblas.library()
        if lib is None or x.dim() != 4 or not x.is_contiguous():
            return None
        _, _, h, w = x.shape
        cout, _, kh, kw = weight.shape
        square = h == w and kh == kw and stride[0] == stride[1] and padding[0] == padding[1] == kh // 2
        if not square or kh not in (1, 3) or stride[0] not in (1, 2) or h % stride[0]:
            return None
        conv = cls(lib, x, weight, bias, stride, padding)
        found = lib.conv2d(conv.desc, 0, 0, 0, 0, 0, run=False)
        found = found and lib.transpose(cout, conv.c * kh * kh, 0, 0, run=False)
        found = found and lib.layout(calblas.TO_NHWC, h, h, conv.c, conv.c, 0, 0, run=False)
        found = found and lib.layout(calblas.TO_NCHW, conv.ho, conv.ho, cout, cout, 0, 0, run=False)
        return conv if found else None

    def _version(self) -> int:
        """权重的版本号：推理张量（ComfyUI 在 inference_mode 里跑）没有版本计数器，也改不了，记 0。"""
        return 0 if self.weight.is_inference() else self.weight._version

    def _packed(self):
        # 按存储认（框架每次前向可能给同一块权重的新张量对象）：
        # 缓存里留着原张量的引用，地址在缓存期间不会被别的分配复用
        key = (self.weight.data_ptr(), tuple(self.weight.shape), self.weight.dtype)
        hit = self._weights.get(key)
        version = self._version()
        if hit is not None and hit[1] == version:
            return hit[2], hit[3]
        # 权重 [Cout, Cin · k · k] 在设备上转一次成 [Cin · k · k, Cout]（conv2d! 的 weights = ci_major）
        flat = self.weight.contiguous()
        packed = torch.empty((self.c * self.k * self.k, self.cout), dtype=flat.dtype, device=flat.device)
        self.lib.transpose(self.cout, self.c * self.k * self.k, flat.data_ptr(), packed.data_ptr())
        bias = (
            (self.bias if self.bias is not None else torch.zeros(self.cout, device=self.x.device))
            .float()
            .contiguous()
        )
        self._weights[key] = (self.weight, version, packed, bias)
        return packed, bias

    def _bordered(self, size: int, channels: int, extra: int = 0):
        return torch.zeros(
            ((size + 2 * calblas.BORDER) ** 2 + extra) * channels, dtype=self.x.dtype, device=self.x.device
        )

    def __call__(self):
        weight, bias = self._packed()
        xb = self._bordered(self.h, self.c, calblas.TAIL_PIXELS)
        yb = self._bordered(self.ho, self.cout)
        out = torch.empty((self.n, self.cout, self.ho, self.ho), dtype=self.x.dtype, device=self.x.device)
        for index in range(self.n):
            self.lib.layout(
                calblas.TO_NHWC, self.h, self.h, self.c, self.c, self.x[index].data_ptr(), xb.data_ptr()
            )
            self.lib.conv2d(self.desc, xb.data_ptr(), weight.data_ptr(), bias.data_ptr(), 0, yb.data_ptr())
            self.lib.layout(
                calblas.TO_NCHW, self.ho, self.ho, self.cout, self.cout, yb.data_ptr(), out[index].data_ptr()
            )
        return out


def _pair(values) -> tuple | None:
    """卷积的 stride、padding、dilation 写成两维：一个元素的重复一遍，两个的原样，别的给 ``None``。

    ``F.conv2d(..., padding="valid")`` 一类（torch 的 ``_convolution_mode``）交给 ``aten::convolution`` 的
    列表可以只有一个元素（``[0]``），torch 自己按维数重复（``expand_param_if_needed``）。
    """
    values = tuple(values)
    if len(values) == 1:
        return values * 2
    return values if len(values) == 2 else None


def convolution(x, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    pairs = [_pair(values) for values in (stride, padding, dilation)]
    plain = (
        x.dim() == 4
        and not transposed
        and groups == 1
        and None not in pairs
        and all(d == 1 for d in pairs[2])
        and x.dtype == torch.bfloat16
        and weight.dtype == x.dtype
    )
    if not plain:
        return torch.ops.aten.convolution_overrideable(
            x, weight, bias, stride, padding, dilation, transposed, output_padding, groups
        )
    stride, padding = pairs[0], pairs[1]
    via_calblas = CalblasConv2d.plan(x, weight, bias, stride, padding)
    if via_calblas is not None:
        return via_calblas()
    return Conv2d(x, weight, bias, stride, padding)()


def group_norm(x, num_groups, weight=None, bias=None, eps=1e-5, cudnn_enabled=True):
    via_calblas = CalblasGroupNorm.plan(x, num_groups, weight, bias, eps)
    if via_calblas is not None:
        return via_calblas()
    n, c = x.shape[:2]
    rows = x.reshape(n * num_groups, -1)
    if rows.shape[1] * 4 % ROW_ALIGN_BYTES:
        return torch.ops.aten.group_norm.default.decompose(x, num_groups, weight, bias, eps, cudnn_enabled)
    y = Norm(rows, eps)().reshape(n, c, -1)
    if weight is not None:
        y = y * weight.float().reshape(1, c, 1)
    if bias is not None:
        y = y + bias.float().reshape(1, c, 1)
    return y.to(x.dtype).reshape(x.shape)


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
    from torch_dope import native_fused  # 原生库的一件：提供者表里登记了这个形状才走（数值见那边的说明）

    native = native_fused.layer_norm(x, normalized_shape, weight, bias, eps)
    if native is not None:
        return native
    width = math.prod(normalized_shape)
    if width * 4 % ROW_ALIGN_BYTES:
        return torch.ops.aten.layer_norm.default.decompose(
            x, normalized_shape, weight, bias, eps, cudnn_enable
        )
    y = Norm(x.reshape(-1, width), eps)()
    if weight is not None:
        y = y * weight.float().reshape(1, width)
    if bias is not None:
        y = y + bias.float().reshape(1, width)
    return y.to(x.dtype).reshape(x.shape)


def scaled_dot_product_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
):
    plain = dropout_p == 0.0 and not is_causal and not enable_gqa and query.dtype == torch.bfloat16
    via_calblas = CalblasAttention.plan(query, key, value, scale, attn_mask) if plain else None
    if via_calblas is not None:
        return via_calblas()
    if not plain or attn_mask is not None:
        return torch.ops.aten.scaled_dot_product_attention.default.decompose(
            query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa
        )
    return Attention(query, key, value, scale)()


def bmm(a, b):
    """``torch.bmm`` ⇒ 每个批各做一次对齐的矩阵乘。只收两边都是 bf16 的三维、批数与内维对得上的；

    别的（f32、混 dtype、维数不对）交 ``aten::bmm.out`` 的受控回退：严格模式按放行名单点名拒，放行后在主机上
    算、结果写进 ``out``；形状或 dtype 的毛病由 torch 在主机上照常报。
    """
    three_d = a.dim() == 3 and b.dim() == 3
    plain = (
        three_d
        and a.dtype == b.dtype == torch.bfloat16
        and a.shape[0] == b.shape[0]
        and a.shape[2] == b.shape[1]
    )
    shape = (a.shape[0], a.shape[1], b.shape[2]) if three_d else (0,)
    out = torch.empty(shape, dtype=a.dtype, device=a.device)
    if not plain:
        reason = "[dope:composite] bmm：设备上只收两边都是 bf16 的三维批矩阵乘，交回退"
        return _fallback.fallback_call(torch.ops.aten.bmm.out, (a, b), {"out": out}, "no_kernel", reason)
    for index in range(a.shape[0]):
        out[index].copy_(AlignedMatmul(a[index], b[index])())
    return out


#: addr 照内核次序算的 dtype（结果、两个向量都是它）：舍入次序要紧的浮点
ADDR_DTYPES = (torch.bfloat16, torch.float32)


def _math_addr(x, vec1, vec2, beta, alpha):
    """torch 给没有 addr 内核的后端的通用组合 ``math_addr``，原样照写（分支与算子同 C++ 那一份）。"""
    outer = torch.outer(vec1, vec2)
    if beta == 0:
        out = outer if alpha == 1 else alpha * outer
    elif beta == 1:
        out = x + outer if alpha == 1 else x + alpha * outer
    elif alpha == 1:
        out = beta * x + outer
    else:
        out = beta * x + alpha * outer
    return out.to(torch.promote_types(torch.promote_types(x.dtype, vec1.dtype), vec2.dtype))


def addr(x, vec1, vec2, *, beta=1, alpha=1):
    """``torch.addr`` ⇒ ``beta·x + (alpha·vec1)⊗vec2``：次序同 CPU 与 CUDA 的内核。

    没有这一份时 dope 走 torch 的通用组合 ``math_addr``：``beta·x + alpha·(vec1⊗vec2)``。CPU 与 CUDA 的
    内核先把 beta、alpha 转成结果的 dtype，再按 ``beta·x + (alpha·vec1)·vec2`` 逐步算、每步一次舍入；bf16 里
    两种次序舍入不同（CPU 恰好抵消成 0 的格，通用组合差一个 ulp）。这里照内核的次序，用门卫的逐元素算子
    （mul、add）拼，结果与 CPU 逐位相同；beta 为 0 时 x 的值（NaN、inf）不进结果，同内核。只收 x 与两个向量
    同是 bf16 或 f32、两个向量一维、beta 与 alpha 是实数的；别的（整型、bool、dtype 不一、维数不对）照通用
    组合走，行为不变。
    """
    plain = (
        x.dtype in ADDR_DTYPES
        and vec1.dtype == vec2.dtype == x.dtype
        and vec1.dim() == 1
        and vec2.dim() == 1
        and all(type(v) in (int, float) for v in (beta, alpha))
    )
    if not plain:
        return _math_addr(x, vec1, vec2, beta, alpha)
    beta, alpha = (torch.tensor(v, dtype=x.dtype).item() for v in (beta, alpha))
    outer = (vec1 if alpha == 1 else vec1 * alpha).reshape(-1, 1) * vec2
    if beta == 0:
        return outer
    return (x if beta == 1 else x * beta) + outer


def upsample_nearest2d(x, output_size, scales_h=None, scales_w=None):
    """``F.interpolate(mode="nearest")`` 的整数倍放大 ⇒ 一次 0/1 选择块的右乘（逐位精确）。

    只收 bf16、四维、输入与输出的宽高都大于 0 且输出是输入的整数倍；别的交 ``aten::upsample_nearest2d.out``
    的受控回退（严格模式按放行名单点名拒，放行后在主机上算、结果写进 ``out``）。
    """
    shaped = x.dim() == 4 and len(output_size) == 2
    shape = (x.shape[0], x.shape[1], *output_size) if shaped else (0,)
    plain = shaped and x.dtype == torch.bfloat16 and min(*x.shape[2:], *output_size) > 0
    plain = plain and output_size[0] % x.shape[2] == 0 and output_size[1] % x.shape[3] == 0
    if not plain:
        reason = "[dope:composite] upsample_nearest2d：设备上只收 bf16 的整数倍放大，交回退"
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        return _fallback.fallback_call(
            torch.ops.aten.upsample_nearest2d.out,
            (x, output_size),
            {"scales_h": scales_h, "scales_w": scales_w, "out": out},
            "no_kernel",
            reason,
        )
    n, c, h, w = x.shape
    oh, ow = output_size
    fh, fw = oh // h, ow // w

    def build():
        # 一行输入 [W] ⇒ fh 行输出 [fh·OW]：输出 (r, ow) 取输入的 ow // fw
        block = torch.zeros((w, fh * ow))
        for r in range(fh):
            for col in range(ow):
                block[col // fw, r * ow + col] = 1
        return block

    rows = _select(x.reshape(n * c * h, w), ("upsample", w, fh, fw), build, fh * ow)
    return rows.reshape(n, c, oh, ow)


def arange_start_out(start, end, step=1, *, out):
    """``torch.arange(…, device=dope)``：都在设备上。

    calBLAS 的 ``iota!`` 写 0, 1, …（f32），再乘步长、加起点。只收浮点结果、起点与步长都是整数的：
    值是 2²⁴ 以内的整数时 f32 里逐位精确，与 torch 在 double 里算再转一样；别的交受控回退。界或步长是 NaN、
    ±inf 的不算元素数（转不成整数），直接交回退，由 torch 报它自己的「unsupported range」。
    """
    start, end, step = (v.item() if isinstance(v, torch.Tensor) else v for v in (start, end, step))
    finite = all(math.isfinite(v) for v in (start, end, step))
    n = max(math.ceil((end - start) / step), 0) if finite and step else 0
    lib = calblas.library()
    integral = all(float(v).is_integer() for v in (start, step))
    exact = integral and max(abs(start), abs(start + step * n)) < 2**24
    if lib is None or not exact or out.dtype not in (torch.float32, torch.bfloat16) or n == 0:
        reason = "[dope:composite] arange：没有 libcalblas、结果不是浮点、起点或步长不是整数，交回退"
        return _fallback.fallback_call(
            torch.ops.aten.arange.start_out, (start, end, step), {"out": out}, "no_kernel", reason
        )
    blocks = _ceil_to(n, calblas.IOTA_BLOCK)
    index = torch.empty(blocks, dtype=torch.float32, device=out.device)
    lib.iota(blocks, index.data_ptr())
    values = index[:n]
    if step != 1:
        values = values * float(step)
    if start != 0:
        values = values + float(start)
    if tuple(out.shape) != (n,):
        out.resize_((n,))
    out.copy_(values)
    return out


#: index 的下标读回主机合成行号：只收这么多个以内（元数据，不是数据）
INDEX_LIMIT = 64
#: 门卫的 ``index_select`` 收的表的 dtype（同 ``registry.toml`` 里它的候选声明的，有测试核两边一致）；
#: 别的 dtype 的表，门卫收不下，取行直接交 ``index.Tensor_out`` 的回退
GATE_ROW_DTYPES = (torch.bfloat16, torch.float32)
#: 门卫核表用的探针：``_index_select_check`` 只看下标的 dtype、维数与行距，这里给一个合格的空下标
_ROW_PROBE = torch.empty(0, dtype=torch.int32)


def _check_index_bounds(given, sizes) -> None:
    """主机上的各维下标（同长的一维 int64）：越界就照 torch 在 CPU 上报 IndexError。

    报的是逐元素、逐维数过去第一个越界的（同 CPU 的 index 内核的次序）。
    """
    stacked = torch.stack(given)  # [维, 元素]
    limits = torch.tensor(list(sizes)).unsqueeze(1)
    outside = (stacked < -limits) | (stacked >= limits)
    if bool(outside.any()):
        element, dim = (int(v) for v in outside.t().nonzero()[0])
        raise IndexError(
            f"index {int(stacked[dim, element])} is out of bounds for dimension {dim} with size {sizes[dim]}"
        )


def index_out(x, indices, *, out):
    """``x[i₀, i₁, …]`` ⇒ 设备上的 ``index_select``。

    只收前 k 维各一个一维整型（int32、int64）下标、至多 ``INDEX_LIMIT`` 个（Python 列表转来的元数据，CLIP 取
    pooled 的 ``x[range(B), num_tokens − 1]``；torch 把列表转成与 x 同设备的张量）：下标读回主机（同
    ``_local_scalar_dense`` 的口径）合成一维的行号、传上设备，取行在设备上做。布尔与字节张量是掩码（取为真
    的那些行），不是行号，不在这里收。
    带 None 的、掩码、长短不一的、太长的、x 不连续的，交受控回退；表的 dtype 或行宽门卫收不下（int64 的表、
    一行不是 64 B 的倍数）的也直接交回退，结果一次写进 ``out``：先走 ``index_select`` 的回退、再把结果设备内
    拷回目标，对 int64 是一次经主机的拷贝（``dope::d2d_host_bounce``）。
    """
    given = list(indices)
    k = len(given)
    plain = (
        0 < k <= x.dim()
        and x.is_contiguous()
        and all(
            i is not None and i.dim() == 1 and i.dtype in _profiles.INDEX_DTYPES and i.numel() <= INDEX_LIMIT
            for i in given
        )
        and len({i.shape[0] for i in given}) == 1
    )
    if plain:
        lead, rest = x.shape[:k], x.shape[k:]
        rows = x.reshape(math.prod(lead), math.prod(rest))
        plain = (
            rows.dtype in GATE_ROW_DTYPES
            and _profiles._index_select_check({"self": rows, "dim": 0, "index": _ROW_PROBE}) is None
        )
    if not plain:
        reason = "[dope:composite] index：只收前几维各一个短的整型下标、x 连续、表是门卫收得下的，交回退"
        return _fallback.fallback_call(
            torch.ops.aten.index.Tensor_out, (x, indices), {"out": out}, "no_kernel", reason
        )
    given = [i.cpu().to(torch.int64) for i in given]
    _check_index_bounds(given, lead)
    flat = torch.zeros_like(given[0], dtype=torch.int64)
    for i, n in zip(given, lead, strict=True):
        flat = flat * n + torch.where(i < 0, i + n, i)
    picked = rows.index_select(0, flat.to(torch.int32).to(x.device)).reshape(flat.shape[0], *rest)
    if tuple(out.shape) != tuple(picked.shape):
        out.resize_(picked.shape)
    out.copy_(picked)
    return out


def index_tensor(x, indices):
    """``x[下标]`` 的函数式重载：门卫（它登记了函数式的 ``index.Tensor``）接不下的调用走到这里。

    与没有门卫时同一条路：结构化算子的函数式版本在没有设备内核的后端上就是「分配结果、调 ``.out``」，
    这里照做（结果先给 0 元素的张量，``index_out`` 按需 ``resize_``），落到上面的组合取行，再不行才是
    ``index.Tensor_out`` 的回退。掩码、多个下标、带 None 的、门卫收不下的表都从这里走，行为与门卫登记之前
    一样。
    """
    out = torch.empty(0, dtype=x.dtype, device=x.device)
    return torch.ops.aten.index.Tensor_out(x, indices, out=out)


def argmin_out(x, dim=None, keepdim=False, *, out):
    """``torch.argmin(x, dim)`` ⇒ calBLAS 的 ``argmin_rows!``。

    只收 f32、归约的维挪到最后是内维连续的行（行距随意，在表里就行）：ComfyUI 的 sigma ⇒ 时间步
    （``|log σ − log σ_t|.argmin(0)``，前面的逐元素按内存次序算，到这里正好是 ``[批, 1000]`` 的行）。
    结果直接写进 ``out``（int64 的设备内拷贝不收）。别的交受控回退。
    """
    lib = calblas.library()
    rows = None
    if lib is not None and dim is not None and x.dtype == torch.float32 and x.dim() == 2:
        moved = x.movedim(dim, -1)
        if moved.stride(-1) == 1 and moved.numel():
            rows = moved
    pitch = (
        rows.stride(0)
        if rows is not None and rows.shape[0] > 1
        else (rows.shape[1] if rows is not None else 0)
    )
    found = rows is not None and lib.argmin(rows.shape[0], rows.shape[1], pitch, 0, 0, run=False)
    shape = list(x.shape)
    if found:
        if keepdim:
            shape[dim] = 1
        else:
            del shape[dim]
        if tuple(out.shape) != tuple(shape):
            out.resize_(shape)
        found = out.is_contiguous() and not out.data_ptr() % ROW_ALIGN_BYTES
    if not found:
        reason = "[dope:composite] argmin：没有 libcalblas、不是二维 f32、归约维不连续或形状不在表里，交回退"
        return _fallback.fallback_call(
            torch.ops.aten.argmin.out, (x, dim, keepdim), {"out": out}, "no_kernel", reason
        )
    lib.argmin(rows.shape[0], rows.shape[1], pitch, rows.data_ptr(), out.data_ptr())
    return out


def count_nonzero(x, dim):
    """``torch.count_nonzero(x)``（对全部维）⇒ calBLAS 的 ``count_nonzero!``（ComfyUI 判「空 latent」）。

    只收 f32、连续、起址对齐、元素数是 1024 的倍数；``x ≠ 0`` 按 IEEE（NaN 算、−0 不算，同 torch）。
    别的交受控回退。
    """
    lib = calblas.library()
    whole = len(dim) == 0 or sorted(d % x.dim() for d in dim) == list(range(x.dim()))
    plain = (
        lib is not None
        and whole
        and x.dtype == torch.float32
        and x.is_contiguous()
        and x.numel()
        and not x.numel() % calblas.IOTA_BLOCK
        and not x.data_ptr() % ROW_ALIGN_BYTES
    )
    if not plain or not lib.count_nonzero(x.numel(), 0, 0, run=False):
        reason = "[dope:composite] count_nonzero：只收对全部维、f32、连续、1024 的倍数个元素，交回退"
        return _fallback.fallback_call(
            torch.ops.aten.count_nonzero.dim_IntList, (x, dim), {}, "no_kernel", reason
        )
    out = torch.empty((), dtype=torch.int64, device=x.device)
    lib.count_nonzero(x.numel(), x.data_ptr(), out.data_ptr())
    return out


def _compare_scalar(name: str):
    """``x <op> 常数`` 的 ``.Scalar_out`` ⇒ calBLAS 的 ``cmp_i64!``（ComfyUI 的 ``count_nonzero(x) > 0``）。

    只收 int64、一个元素、连续、起址对齐、常数是整数；别的交受控回退。
    """
    op = calblas.CMP_OPS[name]
    overload = getattr(torch.ops.aten, name).Scalar_out

    def compare(x, other, *, out):
        lib = calblas.library()
        value = other.item() if isinstance(other, torch.Tensor) else other
        plain = (
            lib is not None
            and x.dtype == torch.int64
            and x.numel() == 1
            and isinstance(value, int)
            and not isinstance(value, bool)
            and not x.data_ptr() % ROW_ALIGN_BYTES
            and x.untyped_storage().nbytes() % ROW_ALIGN_BYTES == 0
            and lib.cmp_i64(op, 0, 0, 0, run=False)
        )
        if plain:
            if tuple(out.shape) != tuple(x.shape):
                out.resize_(x.shape)
            plain = out.dtype == torch.bool and not out.data_ptr() % ROW_ALIGN_BYTES
        if not plain:
            reason = f"[dope:composite] {name}.Scalar：只收 int64 的单个元素与整数常数比，交回退"
            return _fallback.fallback_call(overload, (x, other), {"out": out}, "no_kernel", reason)
        lib.cmp_i64(op, x.data_ptr(), out.data_ptr(), value)
        return out

    return compare


KERNELS = {
    **{f"aten::{name}.Scalar_out": _compare_scalar(name) for name in calblas.CMP_OPS},
    "aten::count_nonzero.dim_IntList": count_nonzero,
    "aten::argmin.out": argmin_out,
    "aten::index.Tensor_out": index_out,
    "aten::convolution": convolution,
    "aten::group_norm": group_norm,
    "aten::layer_norm": layer_norm,
    "aten::scaled_dot_product_attention": scaled_dot_product_attention,
    "aten::bmm": bmm,
    "aten::upsample_nearest2d": upsample_nearest2d,
    "aten::addr": addr,
}

#: 门卫也管的算子：门卫先收，接不下的调用交到这里的函数（它们自己再交回退入口），不直接交回退入口——
#: 组合算子原有的设备路不因为门卫多登记了一个重载而丢掉。键是门卫登记的重载名（候选表里的名字）。
#: 候选表里的重载只许门卫一处登记（``test_gate_defaults``），所以这两个都不在 :data:`KERNELS` 里：
#:
#: - ``aten::arange.start_out``：同一个重载，门卫收整数序号（FlagGems 的 arange），浮点序号交
#:   :func:`arange_start_out`（calBLAS 的 iota，要 libcalblas），它不收的再交回退入口；
#: - ``aten::index.Tensor``：门卫登记函数式重载（一维的整型下标直接在设备上取），组合登记的是 ``.out``
#:   （在 :data:`KERNELS` 里）；门卫接不下的 ``x[下标]``（多个下标、掩码、带 None、门卫收不下的表）经
#:   :func:`index_tensor` 走回 ``.out``。
BEHIND_THE_GATE = {
    "aten::arange.start_out": arange_start_out,
    "aten::index.Tensor": index_tensor,
}

_installed = False


def install() -> None:
    """登记上面几个组合算子（幂等）。门卫装好之后调：拼它们用的设备算子要已经登记了。"""
    global _installed
    if _installed:
        return
    for name, fn in KERNELS.items():
        registry.register_kernel(name, fn)
    _installed = True
