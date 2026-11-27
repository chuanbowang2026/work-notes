"""f32 硬件位精确模型 `dopeadapter.hwf32` 的板上黄金：取数，加逐 lane 逐位的核对。

黄金在 `tests/data/hwmodel/<探针>/{manifest.json, in.bin, out.bin}`（出处、校验和与读法见同目录的
PROVENANCE）。
输出区在 `out.bin` 的第 512 字节起（前 512 字节是哨兵前缀）。本模块的取数部分只把每个探针的每个 lane 摊成
（输入…, 板上输出）的记录；核对部分把模型对着它们逐位比；`check_p8` 把软序列的每个中间寄存器逐位比。

参照只能用喂给板子的那份字节算：这里的输入全部取自 `in.bin`（上传到设备的字节），不按种子重新生成。
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

from dopeadapter import hwf32 as H

DATA = Path(__file__).resolve().parent / "data" / "hwmodel"


def u32s(data: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(data) // 4}I", data))


class Ev:
    """一个探针的板上证据：manifest、上传的输入、读回的输出缓冲。"""

    def __init__(self, probe: str):
        base = DATA / probe
        self.probe = probe
        self.m = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        self.in_bin = (base / "in.bin").read_bytes()
        self.out_bin = (base / "out.bin").read_bytes()

    def out_region(self) -> bytes:
        return self.out_bin[512 : 512 + self.m["out_bytes"]]

    def u32_in(self, off: int, rows: int) -> list[int]:
        return u32s(self.in_bin[off : off + rows * 512])

    def u32_out(self, off: int, rows: int) -> list[int]:
        return u32s(self.out_region()[off : off + rows * 512])

    def op(self, op_id: str) -> dict:
        return next(o for o in self.m["ops"] if o["id"] == op_id)


# ---------------------------------------------------------------- 取数


def p2_lanes(fn: str) -> list[tuple]:
    """fn 是 add、sub 或 mul：[(类别, a, b, 板上结果)]，共 61 行 × 128 lane。"""
    ev = Ev("p2_addsubmul")
    op = next(o for o in ev.m["ops"] if o["fn"] == fn)
    n = op["rows"]
    a, b, g = ev.u32_in(op["in_"]["a"], n), ev.u32_in(op["in_"]["b"], n), ev.u32_out(op["out"], n)
    out = []
    for cat in op["cats"]:
        for i in range(cat["row0"] * 128, (cat["row0"] + cat["rows"]) * 128):
            out.append((cat["name"], a[i], b[i], g[i]))
    return out


def p1_ops() -> list[dict]:
    return Ev("p1_ma").m["ops"]


def p1_lanes(op_id: str) -> list[tuple]:
    """`v.ma` 一个形式的 [(行, a, b, c, 板上结果)]。

    a、b、c 是 src1、src2、src3 在该形式下的实际操作数（.s1：src2 是标量；.s2：src3 是标量；.ss：src2、src3
    都是标量）；ma_mode 另在 `op["mode"]`。
    """
    ev = Ev("p1_ma")
    op = ev.op(op_id)
    n, form = op["rows"], op["form"]
    a = ev.u32_in(op["in_"]["a"], n)
    g = ev.u32_out(op["out"], n)
    b = c = None
    if form == "vvv":
        b, c = ev.u32_in(op["in_"]["b"], n), ev.u32_in(op["in_"]["c"], n)
    elif form == "s1":
        b = ev.u32_in(op["in_"]["b"], n)
    elif form == "s2":
        c = ev.u32_in(op["in_"]["c"], n)
    scalars = op.get("scalars")
    out = []
    for i in range(n * 128):
        r = i // 128
        if form == "vvv":
            bb, cc = b[i], c[i]
        elif form == "s1":  # 标量 = src3
            bb, cc = b[i], scalars[r][0]
        elif form == "s2":  # 标量 = src2
            bb, cc = scalars[r][0], c[i]
        else:  # ss：src2、src3 都是标量
            bb, cc = scalars[r][0], scalars[r][1]
        out.append((r, a[i], bb, cc, g[i]))
    return out


def p4_lanes() -> list[tuple]:
    """ldexp 的 [(类别, a, n（S32 位型）, 板上结果)]。"""
    ev = Ev("p4_ldexp")
    op = ev.m["ops"][0]
    n = op["rows"]
    a, nn, g = ev.u32_in(op["in_"]["a"], n), ev.u32_in(op["in_"]["n"], n), ev.u32_out(op["out"], n)
    out = []
    for cat in op["cats"]:
        for i in range(cat["lo"], cat["hi"]):
            out.append((cat["name"], a[i], nn[i], g[i]))
    return out


def p5_maxmin_lanes(fn: str) -> list[tuple]:
    ev = Ev("p5_maxmin")
    op = next(o for o in ev.m["ops"] if o["fn"] == fn)
    n = op["rows"]
    a, b, g = ev.u32_in(op["in_"]["a"], n), ev.u32_in(op["in_"]["b"], n), ev.u32_out(op["out"], n)
    return [(a[i], b[i], g[i]) for i in range(n * 128)]


def p5_cmp_f32_lanes(cmp: str, nan_mode: int) -> list[tuple]:
    """f32 输出（outfmt = F32）的 `v.cmp`：[(a, b, 板上输出位型)]，真值 0x3f800000、假值 0。"""
    ev = Ev("p5_cmpsel")
    op = ev.op(f"cmp_{cmp}_nan{nan_mode}_f32")
    n = op["rows"]
    a, b, g = ev.u32_in(op["in_"]["a"], n), ev.u32_in(op["in_"]["b"], n), ev.u32_out(op["out"], n)
    return [(a[i], b[i], g[i]) for i in range(n * 128)]


def p5_sel_lanes(op_id: str) -> list[tuple]:
    """`v.sel.vvm`、`v.sel.vsm` 的 [(a(src1), b(src2), 掩码位, 板上结果)]。

    掩码每行 16 B：lane i = 第 i // 8 字节的第 i % 8 位。
    """
    ev = Ev("p5_cmpsel")
    op = ev.op(op_id)
    n = op["rows"]
    a = ev.u32_in(op["in_"]["a"], n)
    b = ev.u32_in(op["in_"]["b"], n) if op_id == "sel_vvm" else [op["scalar"]] * (n * 128)
    g = ev.u32_out(op["out"], n)
    mask = ev.in_bin[op["in_"]["mask"] : op["in_"]["mask"] + n * 16]
    out = []
    for r in range(n):
        for i in range(128):
            k = r * 128 + i
            out.append((a[k], b[k], (mask[r * 16 + i // 8] >> (i % 8)) & 1, g[k]))
    return out


def p3_cvt_lanes() -> list[tuple]:
    """`v.dtypecvt` f32 → bf16：[(f32 位型, 板上 bf16 位型)]（512 个）。

    输出每行 512 B 铺开，每行前 128 个 u16 有效。
    """
    ev = Ev("p3_multifunc")
    op = ev.op("cvt_f32_bf16")
    x = ev.u32_in(op["in_"]["x"], op["rows"])
    raw = ev.out_region()[op["out"] : op["out"] + op["out_bytes"]]
    out: list[int] = []
    for r in range(op["rows"]):
        out += struct.unpack("<128H", raw[r * 512 : r * 512 + 256])
    return [(x[i], out[i]) for i in range(len(x))]


def p3_mf_lanes(op_id: str) -> list[tuple]:
    """`v.multifunc`（bf16 入）的 [(bf16 位型, 板上输出)]。

    输出是 bf16 位型（outfmt bf16）或 f32 位型（outfmt F32）。输入每行 256 个 bf16（512 B）；bf16 输出
    每行 512 B 铺开（前 256 个 u16）；f32 输出每行 1024 B（256 个 u32）。
    """
    ev = Ev("p3_multifunc")
    op = ev.op(op_id)
    rows = op["rows"]
    x = struct.unpack(f"<{rows * 256}H", ev.in_bin[op["in_"]["x"] : op["in_"]["x"] + rows * 512])
    raw = ev.out_region()[op["out"] : op["out"] + op["out_bytes"]]
    o: list[int] = []
    for r in range(rows):
        if op["outfmt"] == "bf16":
            o += struct.unpack("<256H", raw[r * 512 : r * 512 + 512])
        else:
            o += struct.unpack("<256I", raw[r * 1024 : r * 1024 + 1024])
    return [(x[i], o[i]) for i in range(rows * 256)]


def p6_idiv_lanes() -> dict[str, list[tuple]]:
    ev = Ev("p6_idiv")
    res = {}
    for op in ev.m["ops"]:
        n = op["rows"]
        a, b, g = ev.u32_in(op["in_"]["a"], n), ev.u32_in(op["in_"]["b"], n), ev.u32_out(op["out"], n)
        res[op["id"]] = [(a[i], b[i], g[i]) for i in range(n * 128)]
    return res


# ---------------------------------------------------------------- 逐 lane 逐位的核对


def count(pairs: list[tuple]) -> tuple[int, int, list]:
    """[(板上, 模型, 说明)] 的（吻合数, 总数, 不符清单）。"""
    bad = [(g, m, note) for g, m, note in pairs if g != m]
    return len(pairs) - len(bad), len(pairs), bad


def check_p2() -> dict:
    out = {}
    models = (
        ("add", lambda a, b: H.hw_add(a, b)),
        ("sub", lambda a, b: H.hw_add(a, b, True)),
        ("mul", H.hw_mul),
    )
    for fn, f in models:
        out[f"v.{fn}"] = count([(g, f(a, b), (cat, hex(a), hex(b))) for cat, a, b, g in p2_lanes(fn)])
    return out


def check_p1() -> dict:
    out = {}
    for op in p1_ops():
        pairs = [
            (g, H.hw_ma(op["mode"], a, b, c), (r, hex(a), hex(b), hex(c)))
            for r, a, b, c, g in p1_lanes(op["id"])
        ]
        out[op["id"]] = count(pairs)
    return out


def check_maxmin_cmp_sel() -> dict:
    out = {}
    for fn, f in (("max", H.hw_max), ("min", H.hw_min)):
        out[f"v.{fn}"] = count([(g, f(a, b), (hex(a), hex(b))) for a, b, g in p5_maxmin_lanes(fn)])
    pairs = []
    for nan_mode in (0, 1):
        for kind in H.CMP_KINDS:
            pairs += [
                (g, H.hw_cmp_f32out(kind, a, b, nan_mode), (kind, nan_mode, hex(a), hex(b)))
                for a, b, g in p5_cmp_f32_lanes(kind, nan_mode)
            ]
    out["v.cmp f32→F32（12 变体）"] = count(pairs)
    for op_id in ("sel_vvm", "sel_vsm"):
        out[f"v.{op_id.replace('_', '.')}"] = count(
            [(g, H.hw_sel(a, b, m), (hex(a), hex(b), m)) for a, b, m, g in p5_sel_lanes(op_id)]
        )
    return out


def check_p9() -> dict:
    """S8、U8 比较的 U1、PRED 输出：按程序里实际写的 outfmt（不是探针标签）解读。

    探针标签与硬件编码相反：manifest 里标 `u1` 的指令实际是 PRED（编码 1），标 `pred` 的实际是 U1（编码 0）。
    """
    actual = []
    for line in (DATA / "p9_cmp_s8u8" / "program.txt").read_text(encoding="utf-8").splitlines():
        t = line.split()
        if (
            t and t[0] == "issue" and (int(t[1]), int(t[2]), int(t[3])) in ((0, 1, 11), (0, 1, 17))
        ):  # v.cmp、v.cmps
            s0 = int(t[4], 0)
            actual.append(((s0 >> 25) & 0xF, (s0 >> 21) & 0xF))
    ev = Ev("p9_cmp_s8u8")
    ops = ev.m["ops"]
    assert len(actual) == len(ops)
    data = ev.in_bin[0:512]
    raw = ev.out_region()
    res: dict[int, list] = {0: [], 1: []}
    for op, (of, fm) in zip(ops, actual, strict=True):
        signed = op["fmt"] == "s8"
        assert fm == (3 if signed else 2)
        assert of == H.OUTFMT["pred" if op["outfmt"] == "u1" else "u1"]
        for ti, t in enumerate(op["thr"]):
            want = [1 if H.hw_cmp_i8(op["cmp"], data[i], t, signed) else 0 for i in range(512)]
            row = raw[op["out"] + ti * 512 : op["out"] + (ti + 1) * 512]
            if of == H.OUTFMT["pred"]:
                res[1].append((bytes(row), H.pred_layout(want), (op["id"], ti)))
            else:
                res[0].append((bytes(row[:64]), H.u1_layout(want), (op["id"], ti)))
    return {
        "S8/U8 cmp → U1（outfmt 0，位打包）": count(res[0]),
        "S8/U8 cmp → PRED（outfmt 1，字节）": count(res[1]),
    }


def check_misc() -> dict:
    out = {}
    out["v.ldexp"] = count([(g, H.hw_ldexp(a, n), (c, hex(a), n)) for c, a, n, g in p4_lanes()])
    out["v.dtypecvt f32→bf16"] = count([(h, H.hw_f32_to_bf16(x), hex(x)) for x, h in p3_cvt_lanes()])
    d = p6_idiv_lanes()
    out["v.idiv（S32）"] = count([(g, H.hw_idiv(a, b), (hex(a), hex(b))) for a, b, g in d["v.idiv"]])
    out["v.imod（S32）"] = count([(g, H.hw_imod(a, b), (hex(a), hex(b))) for a, b, g in d["v.imod"]])
    out["v.multifunc 码 0（1/x，bf16 出）"] = count(
        [(o, H.hw_mf_rcp_bf16(x), hex(x)) for x, o in p3_mf_lanes("mf0_bf16")]
    )
    out["v.multifunc 码 2（1/√x，bf16 出）"] = count(
        [(o, H.hw_mf_rsqrt_bf16(x), hex(x)) for x, o in p3_mf_lanes("mf2_bf16")]
    )
    for code in (0, 1, 2, 5):
        b, f = p3_mf_lanes(f"mf{code}_bf16"), p3_mf_lanes(f"mf{code}_f32")
        out[f"v.multifunc 码 {code} outfmt=F32 = bf16 展宽"] = count(
            [(of, H.hw_bf16_to_f32(ob), hex(x)) for (x, ob), (_, of) in zip(b, f, strict=True)]
        )
    ev = Ev("p3_multifunc")
    op = ev.op("mf0_mixed_bf16")
    x = struct.unpack("<256H", ev.in_bin[op["in_"]["x"] : op["in_"]["x"] + 512])
    o = struct.unpack("<256H", ev.out_region()[op["out"] : op["out"] + 512])
    out["v.multifunc 码 0（混合符号，bf16 出）"] = count(
        [(oi, H.hw_mf_rcp_bf16(xi), hex(xi)) for xi, oi in zip(x, o, strict=True)]
    )
    # p0 对照关：小整数加减乘，结果与舍入无关
    ev = Ev("p0_calib")
    pairs = []
    for opd in ev.m["ops"]:
        if opd["kind"] != "binop":
            continue
        a, b = ev.u32_in(opd["in_"]["a"], opd["rows"]), ev.u32_in(opd["in_"]["b"], opd["rows"])
        g = ev.u32_out(opd["out"], opd["rows"])
        f = {"add": H.hw_add, "sub": lambda x, y: H.hw_add(x, y, True), "mul": H.hw_mul}[opd["fn"]]
        pairs += [(g[i], f(a[i], b[i]), (opd["fn"], hex(a[i]), hex(b[i]))) for i in range(opd["rows"] * 128)]
    out["p0_calib（加减乘，小整数）"] = count(pairs)
    return out


def all_checks() -> dict:
    res: dict = {}
    for part in (check_p2, check_p1, check_maxmin_cmp_sel, check_p9, check_misc):
        res.update(part())
    return res


def residual_without_patch() -> list:
    """关掉 m = 0 那条拟合规则后，加减里板上读到而模型给不出的 lane（应恰为 4 个，全是 sub）。"""
    bad = []
    for fn, sub in (("add", False), ("sub", True)):
        for cat, a, b, g in p2_lanes(fn):
            if H.hw_add(a, b, sub, patch=False) != g:
                bad.append((fn, cat, hex(a), hex(b), hex(g), hex(H.hw_add(a, b, sub, patch=False))))
    return bad


# ---------------------------------------------------------------- p8：软序列端到端


def _f(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


ONE, HALF, ONEHALF, K4097 = _f(1.0), _f(0.5), _f(1.5), _f(4097.0)


def seed(x: int, code: int) -> int:
    """f32 → bf16（就近偶）→ multifunc（码 0 或 2）→ 展宽回 f32；输入是规格正数。"""
    bf = H.hw_f32_to_bf16(x)
    o = H.hw_mf_rcp_bf16(bf) if code == 0 else H.hw_mf_rsqrt_bf16(bf)
    return H.hw_bf16_to_f32(o)


def run_lane(s: int, a: int, b: int) -> dict:
    """软序列一个 lane 的每个中间寄存器（模型逐条指令重放）。"""
    mul, add = H.hw_mul, H.hw_add

    def sub(x: int, y: int) -> int:
        return H.hw_add(x, y, True)

    def ma(mode: str, x: int, y: int, z: int) -> int:
        return H.hw_ma(mode, x, y, z)

    r = {}
    # sqrt 30 条
    y = seed(s, 2)
    hb = mul(HALF, s)
    r["hb"] = hb
    for _ in range(3):
        t1 = mul(y, y)
        t2 = mul(hb, t1)
        t3 = sub(ONEHALF, t2)
        y = mul(y, t3)
    r["t1"], r["t2"], r["t3"], r["y"] = t1, t2, t3, y  # 循环里反复写同一个寄存器：板上留下的是最后一次的值
    g = mul(s, y)
    h = mul(HALF, y)
    c = mul(K4097, g)
    t4 = sub(c, g)
    gh = sub(c, t4)
    gl = sub(g, gh)
    p1 = mul(gh, gh)
    ghx2 = add(gh, gh)
    p2 = mul(ghx2, gl)
    p3 = mul(gl, gl)
    r1 = sub(s, p1)
    r2 = sub(r1, p2)
    r3 = sub(r2, p3)
    rh = mul(r3, h)
    out = add(g, rh)
    r.update(
        g=g,
        h=h,
        c=c,
        t4=t4,
        gh=gh,
        gl=gl,
        p1=p1,
        ghx2=ghx2,
        p2=p2,
        p3=p3,
        r1=r1,
        r2=r2,
        r3=r3,
        rh=rh,
        sqrt_out=out,
    )
    # 除法近似（不融合）11 条
    dy = seed(b, 0)
    r["dy0"] = dy
    for _ in range(2):
        t5 = mul(b, dy)
        e = sub(ONE, t5)
        t5 = mul(dy, e)
        dy = add(dy, t5)
    r["e"], r["t5"], r["dy"] = e, t5, dy
    r["div_approx_out"] = mul(a, dy)
    # 除法融合版（用硬件 v.ma）10 条
    fy0 = seed(b, 0)
    fe0 = ma("np", b, fy0, ONE)
    fy1 = ma("pp", fy0, fe0, fy0)
    fe1 = ma("np", b, fy1, ONE)
    fs = ma("pp", fe1, fe1, fe1)
    fy = ma("pp", fy1, fs, fy1)
    fq0 = mul(a, fy)
    fr0 = ma("np", b, fq0, a)
    fout = ma("pp", fr0, fy, fq0)
    r.update(fy0=fy0, fe0=fe0, fy1=fy1, fe1=fe1, fs=fs, fy=fy, fq0=fq0, fr0=fr0, div_fma_out=fout)
    return r


def board_regs() -> dict:
    ev = Ev("p8_soft")
    ops = {o["id"]: o for o in ev.m["ops"]}
    rows = 4
    s, a, b = ev.u32_in(0, rows), ev.u32_in(2048, rows), ev.u32_in(4096, rows)
    regs = {o["name"]: ev.u32_out(o["out"], rows) for o in ev.m["ops"] if o["kind"] == "scratch"}
    finals = {
        "sqrt_out": "soft_sqrt30",
        "div_approx_out": "soft_div_approx11",
        "div_fma_out": "soft_div_fma10",
    }
    for name, op_id in finals.items():
        regs[name] = ev.u32_out(ops[op_id]["out"], rows)
    return {"s": s, "a": a, "b": b, "regs": regs}


def check_p8() -> dict:
    """p8 的软序列：每个中间寄存器逐位比，{寄存器名: [吻合数, 总数, 不符例]}。

    这批数据没有用来拟合模型（拟合只用 p1 至 p6），所以是对模型在「几十条指令串起来」时的独立验证。
    """
    d = board_regs()
    res: dict[str, list] = {}
    for i in range(len(d["s"])):
        m = run_lane(d["s"][i], d["a"][i], d["b"][i])
        for name, bv in d["regs"].items():
            if name not in m:
                continue
            ok = m[name] == bv[i]
            entry = res.setdefault(name, [0, 0, []])
            entry[0] += ok
            entry[1] += 1
            if not ok and len(entry[2]) < 3:
                entry[2].append((i, hex(d["s"][i]), hex(d["a"][i]), hex(d["b"][i]), hex(bv[i]), hex(m[name])))
    return res


# ---------------------------------------------------------------- 模型的「别的写法」（只给反例测试用）


def align_small(mag: int, shift: int, mode: str) -> int:
    """小操作数的绝对值 mag 右移 shift 位（shift ≤ 0 时左移）。

    mode：trunc（向零截）、rne（就近偶）、rhaway（平局远离零）、ceilmag（向上）。
    """
    if shift <= 0:
        return mag << (-shift)
    q, rem = mag >> shift, mag & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if mode == "trunc":
        return q
    if mode == "ceilmag":
        return q + (1 if rem else 0)
    if mode == "rne":
        return q + (1 if rem > half or (rem == half and (q & 1)) else 0)
    if mode == "rhaway":
        return q + (1 if rem >= half else 0)
    raise ValueError(mode)


def hw_add_variant(
    a: int, b: int, sub: bool, m_add: str, m_sub: str, patch: bool, patch_guard: int = 40
) -> int:
    """`hw_add` 的变体：有效加法按 m_add、有效减法按 m_sub 对齐；patch 控制 m = 0 拟合规则。

    patch_guard 是拟合规则的窗口深度（正式模型取 40）。patch 这一支是 `hw_add` 第 6 条的旧写法（不看较大
    操作数在哪个源、也不看符号），所以 ('rne', 'rne', True) 只在 p2、p8 的数据上与正式模型逐 lane 相同，
    不是处处相同。
    """
    sa, sb = a >> 31, (b >> 31) ^ (1 if sub else 0)
    if H.is_nan(a) or H.is_nan(b):
        return 0
    ia, ib = H.is_inf(a), H.is_inf(b)
    if ia or ib:
        if ia and ib:
            return ((sa << 31) | H.INF) if sa == sb else 0
        return ((sa if ia else sb) << 31) | H.INF
    za, zb = H.is_zero(a), H.is_zero(b)
    if za and zb:
        return 0
    if za or zb:
        v = b if za else a
        s = sb if za else sa
        return (s << 31) | (v & 0x7FFFFFFF)
    _, ma, ea = H._norm_parts(a)
    _, mb, eb = H._norm_parts(b)
    xa, xb = ea + 150, eb + 150
    if xa >= xb:
        mbig, ebig, sbig, xbig, big_raw, msml, esml, ssml = ma, ea, sa, xa, a, mb, eb, sb
    else:
        mbig, ebig, sbig, xbig, big_raw, msml, esml, ssml = mb, eb, sb, xb, b, ma, ea, sa
    guard = 8 + (xbig & 31)
    if patch and (xbig & 31) == 0 and sub and ((big_raw >> 22) & 1) == 0:
        guard = patch_guard
    shift = ebig - guard - esml
    mode = m_sub if sbig != ssml else m_add
    ks = align_small(msml, shift, mode)
    total = (mbig << guard) * (-1 if sbig else 1) + (-ks if ssml else ks)
    if total == 0:
        return 0
    return H.pack_rnu(1 if total < 0 else 0, abs(total), ebig - guard)
