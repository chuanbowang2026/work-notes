# ─── FP8 专家（W8A8：激活现场量化、码直进 TU 八位模式；crates/kernels-moe/src/w8a8.rs）───
#
# 码一个专家 `[K / 128, N / 32, 8, 32, 16]`（TU 八位块序：元素 (n, k) 在
# (k / 128) · 128N + (n / 32) · 4096 + ((k % 128) / 16) · 512 + (n % 32) · 16 + k % 16）；scale `[K / 128, N]` f32。
# 激活每行每 128 个一组：a = max(max|x|, 1e-10)，inv = recip(a) · 448，s = a · (1 / 448)，码 = e4m3(f32(x) · inv)（rne、饱和）。
# 每个 128 段：p = m.mma(从零起, 码, 码)（aligned16）；v = (p · s_x) · s_w；y = 0 + v₀ + v₁ + …（按段升序，`vec.reduce` 沿段）。

GU_W8 = ((4096, "_i64", 128),)
DN_W8 = ((1024, "_n256", 128),)


def gu_w8_name(m: int, k: int, topk: int, suffix: str) -> str:
    return f"moe_gu_w8_r{m}_t{topk}_k{k}{suffix}"


def dn_w8_name(m: int, k: int, topk: int, suffix: str) -> str:
    return f"moe_dn_w8_r{m}_t{topk}_k{k}{suffix}"


W8_KERNELS = tuple(gu_w8_name(m, k, T10, sfx) for k, sfx, _ in GU_W8 for m in ROWS_T10) + tuple(
    dn_w8_name(m, k, T10, sfx) for k, sfx, _ in DN_W8 for m in ROWS_T10
)
KERNELS = KERNELS + W8_KERNELS

_INV448 = float(np.float32(0.002_232_142_8))
_FLOOR = float(np.float32(1.0e-10))


def e4m3_codes(values) -> np.ndarray:
    """f32 的值 ⇒ E4M3FN 码（v.dtypecvt rne、饱和到 ±448；同 ELF 层执行器的 fp8_encode，−0 保留符号）。"""
    v = np.asarray(values, np.float64)
    sign = np.signbit(v).astype(np.int64) << 7
    mag = np.minimum(np.abs(v), 448.0)
    e = np.floor(np.log2(np.where(mag > 0, mag, 1.0))).astype(np.int64)
    ulp = np.ldexp(1.0, (np.maximum(e, -6) - 3).astype(np.int32))
    q = np.round(mag / ulp)  # numpy 的 round 是 rne
    val = np.minimum(q * ulp, 448.0)
    out = np.zeros(v.shape, dtype=np.int64)
    nz = val > 0
    ev = np.floor(np.log2(np.where(nz, val, 1.0))).astype(np.int64)
    normal = nz & (ev >= -6)
    man_n = np.round(val / np.ldexp(1.0, (ev - 3).astype(np.int32))).astype(np.int64) - 8
    out = np.where(normal, ((ev + 7) << 3) | man_n, out)
    sub = nz & (ev < -6)
    out = np.where(sub, np.round(val / 2.0**-9).astype(np.int64), out)
    return (out | sign).astype(np.uint8)


def act_quant8(x) -> tuple[np.ndarray, np.ndarray]:
    """`moe_aq8!`：x `[R, 128]` 的 bf16 值 ⇒（码的值 `[R, 128]`（f64，精确）、s_x `[R]`）。"""
    x = np.asarray(x, np.float64)
    ax = ks1v.vmax(ks1v.neg(x), x)
    am = ks1v.vmax(ks1v.reduce_max(ax, axis=-1), _FLOOR)
    inv = ks1v.mul(ks1v.recip_approx(am), 448.0)
    sx = ks1v.mul(am, _INV448)
    q = e4m3_codes(ks1v.mul(x, inv[:, None]))
    return e4m3_values(q), sx


def w8a8_pack(w, scale_cols) -> tuple[bytes, bytes]:
    """一摞专家的码 `[E, N, K]`（uint8，HF 的行主序）与按列摊开的 scale `[E, K / 128, N]` ⇒ 件读的两段字节（码按 TU 八位块序）。"""
    w = np.asarray(w, np.uint8)
    e, n, k = w.shape
    q = w.reshape(e, n // 32, 32, k // 128, 8, 16).transpose(0, 3, 1, 4, 2, 5)
    return np.ascontiguousarray(q).tobytes(), np.asarray(scale_cols, "<f4").tobytes()


def w8a8_unpack(qbuf, sbuf, experts: int, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """件读的两段字节 ⇒（码的值 `[E, K, N]`（rhs 的排法）、scale 的值 `[E, K / 128, N]`）。"""
    q = np.frombuffer(qbuf, dtype=np.uint8)[: experts * k * n].reshape(experts, k // 128, n // 32, 8, 32, 16)
    w = e4m3_values(q.transpose(0, 1, 3, 5, 2, 4).reshape(experts, k, n))
    sv = np.frombuffer(sbuf, dtype="<f4")[: experts * (k // 128) * n].reshape(experts, k // 128, n).astype(np.float64)
    return w, sv


def chain_w8(xq, sx, w_e, s_e, lo: int, n: int) -> np.ndarray:
    """一个专家的一段列（W8A8）：xq `[M, K]` 码的值、sx `[K / 128, M]`；回 f32 的值 `[M, n]`（舍 bf16 之前）。"""
    m, k = xq.shape
    acc = np.zeros((m, n))
    for kb in range(k // 128):
        p = ks1v.mma_aligned16(np.zeros((m, n)), xq[:, kb * 128 : (kb + 1) * 128], w_e[kb * 128 : (kb + 1) * 128, lo : lo + n])
        v = ks1v.mul(ks1v.mul(p, sx[kb][:, None]), np.broadcast_to(s_e[kb, lo : lo + n], (m, n)))
        acc = ks1v.add(acc, v)
    return acc


def quant_rows(x, k: int) -> tuple[np.ndarray, np.ndarray]:
    """x `[M, K]` 的值 ⇒（码的值 `[M, K]`、sx `[K / 128, M]`）。"""
    m = x.shape[0]
    blocks = x.reshape(m, k // 128, 128).transpose(1, 0, 2).reshape(-1, 128)
    q, s = act_quant8(blocks)
    return q.reshape(k // 128, m, 128).transpose(1, 0, 2).reshape(m, k), s.reshape(k // 128, m)


def _gate_up_w8(m: int, topk: int, k: int, nc: int):
    r = m * topk
    ic = nc // 2

    def run(ptrs, sc):
        experts, inter = int(sc["experts"]), int(sc["inter"])
        ids = np.frombuffer(ptrs["ids"], dtype="<i4")[:r]
        tab = _table(r, ids, topk)
        ptrs["tab"][:] = np.concatenate([tab, tab]).astype("<i4").tobytes()
        x = ks1v.bf16_bits_to_f64(np.frombuffer(ptrs["x"], dtype="<u2")).reshape(m, k)
        xq, sx = quant_rows(x, k)
        w, sv = w8a8_unpack(ptrs["wq"], ptrs["ws"], experts, 2 * inter, k)
        act = np.frombuffer(ptrs["act"], dtype="<u2").copy().reshape(r, m, inter)
        p = rp(r, topk)
        for j in range(_clamp_index(tab[2 * p], r)):
            e = _clamp_index(tab[j], experts - 1)
            for nb in range(inter // ic):
                y = chain_w8(xq, sx, w[e], sv[e], nb * nc, nc)
                gate = ks1v.f64_to_bf16_bits(ks1v.to_bf16(y[:, :ic]))
                up = ks1v.f64_to_bf16_bits(ks1v.to_bf16(y[:, ic:]))
                act[j, :, nb * ic : (nb + 1) * ic] = ks1v.f64_to_bf16_bits(silu_and_mul(gate, up))
        ptrs["act"][:] = act.tobytes()

    return run


def _down_w8(m: int, topk: int, k: int, cols: int):
    r = m * topk
    p = rp(r, topk)
    tw = tabw(p)

    def run(ptrs, sc):
        experts, hidden = int(sc["experts"]), int(sc["hidden"])
        tabs = np.frombuffer(ptrs["tab"], dtype="<i4")[: 2 * tw].reshape(2, tw)
        act = ks1v.bf16_bits_to_f64(np.frombuffer(ptrs["act"], dtype="<u2")).reshape(r, m, k)
        w, sv = w8a8_unpack(ptrs["wq"], ptrs["ws"], experts, hidden, k)
        wts = np.frombuffer(ptrs["wts"], dtype="<f4")[:r].astype(np.float64)
        ysc = np.frombuffer(ptrs["ysc"], dtype="<u2").copy().reshape(r, m, hidden)
        out = np.frombuffer(ptrs["out"], dtype="<u2").copy().reshape(m, hidden)
        for rank in (0, 1):
            tab = tabs[rank]
            span = [c for b in _split(hidden // cols, rank) for c in range(b * cols, (b + 1) * cols)]
            if not span:
                continue
            lo, hi = span[0], span[-1] + 1
            for j in range(_clamp_index(tab[2 * p], r)):
                e = _clamp_index(tab[j], experts - 1)
                xq, sx = quant_rows(act[j], k)
                ysc[j, :, lo:hi] = ks1v.f64_to_bf16_bits(ks1v.to_bf16(chain_w8(xq, sx, w[e], sv[e], lo, hi - lo)))
            for t in range(m):
                acc = np.zeros(hi - lo)
                for kk in range(topk):
                    s = _clamp_index(tab[p + t * topk + kk], r - 1)
                    y = ks1v.bf16_bits_to_f64(ysc[s, t, lo:hi])
                    acc = ks1v.add(acc, ks1v.mul(y, wts[t * topk + kk]))
                out[t, lo:hi] = ks1v.f64_to_bf16_bits(ks1v.to_bf16(acc))
        ptrs["ysc"][:] = ysc.tobytes()
        ptrs["out"][:] = out.tobytes()

    return run


for _k, _sfx, _nc in GU_W8:
    for _m in ROWS_T10:
        reference(gu_w8_name(_m, _k, T10, _sfx))(_gate_up_w8(_m, T10, _k, _nc))
for _k, _sfx, _nc in DN_W8:
    for _m in ROWS_T10:
        reference(dn_w8_name(_m, _k, T10, _sfx))(_down_w8(_m, T10, _k, _nc))


def w8_codes(rng, shape) -> np.ndarray:
    """随机的 E4M3FN 码：指数铺满 [0, 15]（含次正规、±0、448 附近），不出 NaN（0x7F、0xFF）。"""
    c = rng.integers(0, 256, size=shape).astype(np.uint8)
    return np.where((c & 0x7F) == 0x7F, c ^ 0x01, c).astype(np.uint8)


def w8_scales(rng, experts: int, n: int, k: int) -> np.ndarray:
    """scale `[E, K / 128, N]` f32：每 64 列一组同一个值（同切开的 128 × 128 块），2^e · (1 + j / 4)，e 在 −14 到 −7。"""
    g = rng.integers(-14, -6, size=(experts, k // 128, n // 64)) + 0.0
    j = rng.integers(0, 4, size=(experts, k // 128, n // 64))
    s = (2.0**g * (1 + j / 4)).astype(np.float32)
    return np.repeat(s, 64, axis=2)


def _w8_stack(rng, experts: int, n: int, k: int) -> tuple[bytes, bytes]:
    return w8a8_pack(w8_codes(rng, (experts, n, k)), w8_scales(rng, experts, n, k))


def _w8_x(rng, rows: int, k: int) -> np.ndarray:
    """激活：标准正态，第 0 行第 1 组全 0（量化的下限）、第 2 组放大 2¹²（|x| 大的组）、最后一组缩小 2⁻²⁰（码落进次正规的组）。"""
    x = rng.standard_normal((rows, k))
    x[0, 128:256] = 0.0
    x[-1, 256:384] *= 4096.0
    x[:, -128:] *= 2.0**-20
    return ks1v.f64_to_bf16_bits(ks1v.to_bf16(x)).astype(np.uint16)


def gate_up_w8_case(name, rng, *, rows: int, k: int, experts: int, inter: int, kind: str, topk: int = T10) -> Case:
    r = rows * topk
    ids = route_ids(rng, rows, experts, kind, topk)
    wq, ws = _w8_stack(rng, experts, 2 * inter, k)
    return Case(
        name=name,
        values={"experts": experts, "inter": inter},
        buffers={
            "x": _w8_x(rng, rows, k).astype("<u2").tobytes(),
            "wq": wq,
            "ws": ws,
            "ids": _i32_bytes(ids, r),
            "act": np.full(r * rows * inter, NAN_FILL, dtype="<u2").tobytes(),
            "tab": np.full(2 * tabw(rp(r, topk)), I32_FILL, dtype="<u4").tobytes(),
        },
        full_writes=("tab",),
    )


def down_w8_case(name, rng, *, rows: int, k: int, experts: int, hidden: int, kind: str, topk: int = T10) -> Case:
    r = rows * topk
    ids = route_ids(rng, rows, experts, kind, topk)
    tab = _table(r, ids, topk)
    d = int(tab[2 * rp(r, topk)])
    act = np.full((r, rows, k), NAN_FILL, dtype=np.uint16)
    for j in range(d):
        act[j] = _w8_x(rng, rows, k)
    wq, ws = _w8_stack(rng, experts, hidden, k)
    return Case(
        name=name,
        values={"experts": experts, "hidden": hidden},
        buffers={
            "act": act.astype("<u2").tobytes(),
            "wq": wq,
            "ws": ws,
            "tab": np.concatenate([tab, tab]).astype("<i4").tobytes(),
            "wts": _f32_bytes(router_weights(rng, rows, topk), r),
            "ysc": np.full(r * rows * hidden, NAN_FILL, dtype="<u2").tobytes(),
            "out": np.full(rows * hidden, NAN_FILL, dtype="<u2").tobytes(),
        },
        full_writes=("out",),
    )


def _gen_gu_w8(m: int, k: int):
    """W8A8 的 gate_up（K = 4096、I = 64，一块 128 列）：1 行的 edge（10 槽）、clamp，2 行的 uniform，4、8 行 two。"""

    def gen(rng):
        shapes = {1: (("edge", 16, 64), ("clamp", 16, 64)), 2: (("uniform", 32, 64),)}.get(m, (("two", 16, 64),))
        return [gate_up_w8_case(f"{kind}_e{e}_i{i}", rng, rows=m, k=k, experts=e, inter=i, kind=kind) for kind, e, i in shapes]

    return gen


def _gen_dn_w8(m: int, k: int):
    """W8A8 的 down（K = 1024、H = 256：128 列一块、两核各一块）：1 行的 edge、clamp，2 行的 uniform，4、8 行 two。"""

    def gen(rng):
        shapes = {1: (("edge", 16, 256), ("clamp", 16, 256)), 2: (("uniform", 32, 256),)}.get(m, (("two", 16, 256),))
        return [down_w8_case(f"{kind}_e{e}_h{h}", rng, rows=m, k=k, experts=e, hidden=h, kind=kind) for kind, e, h in shapes]

    return gen


for _k, _sfx, _nc in GU_W8:
    for _m in ROWS_T10:
        cases(gu_w8_name(_m, _k, T10, _sfx))(_gen_gu_w8(_m, _k))
for _k, _sfx, _nc in DN_W8:
    for _m in ROWS_T10:
        cases(dn_w8_name(_m, _k, T10, _sfx))(_gen_dn_w8(_m, _k))


