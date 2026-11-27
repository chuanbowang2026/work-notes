"""Q 路探针（不进仓）：W8A8 MoE 解码件按路由排（moe_*_w8t_*）对按专家分组（moe_*_w8g_*）的板上对拍与计时，397B 每颗芯粒的真形状
（E = 512、gate_up K 4096 → 128 列、down K 1024 → 256 列）、随机码与 scale。同一份输入两种件各跑一遍：写出的 act、out 逐字节比，
再各连发 repeat 次取 device_ns 中位。几种路由：uniform（每个 token 在 512 个里不放回选 10 个）、mtp50（每个 token 的 10 个各以一半的
机会沿用上一个 token 的，模拟 MTP 验证步同一条序列相邻几个位置）、same（全部 token 同一组 10 个：去重的上界）。

    DOPEADAPTER_BOARD_WINDOW=yes python qbench.py --out <目录> --board 0 --board-lock /opt/data/locks/board.lock [--rows 2,4,8,16] [--repeat 5]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import numpy as np

E, TK = 512, 10
RP = {2: 32, 4: 48, 8: 80, 16: 256}


def bf16_bits(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def codes(rng, n: int) -> np.ndarray:
    c = rng.integers(0, 256, size=n).astype(np.uint8)
    return np.where((c & 0x7F) == 0x7F, c ^ 0x01, c).astype(np.uint8)


def scales(rng, n: int) -> np.ndarray:
    g = rng.integers(-14, -6, size=n) + 0.0
    j = rng.integers(0, 4, size=n)
    return (2.0**g * (1 + j / 4)).astype(np.float32)


def route_ids(rng, m: int, kind: str) -> np.ndarray:
    out = np.empty((m, TK), dtype=np.int32)
    prev = rng.choice(E, size=TK, replace=False)
    for t in range(m):
        if kind == "same":
            row = prev
        elif kind == "uniform" or t == 0:
            row = rng.choice(E, size=TK, replace=False)
        else:  # mtp50：每个专家一半机会沿用上一个 token 的，其余新选（不与沿用的重）
            keep = prev[rng.random(TK) < 0.5]
            rest = rng.choice(np.setdiff1d(np.arange(E), keep), size=TK - keep.size, replace=False)
            row = rng.permutation(np.concatenate([keep, rest]))
        out[t] = row
        prev = row
    return out.reshape(-1)


def pad64(b: bytes) -> bytes:
    return b + bytes(-len(b) % 64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--board", type=int, required=True)
    ap.add_argument("--board-lock", required=True)
    ap.add_argument("--rows", default="2,4,8,16")
    ap.add_argument("--kinds", default="uniform,mtp50,same")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--pool-mib", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from dopeadapter import eager
    from dopekern import capi

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = capi.Library()
    rng = np.random.default_rng(a.seed)
    # 权重（两种件共用）：gate_up 码 [E, 4096 · 128]、scale [E, 32, 128]；down 码 [E, 1024 · 256]、scale [E, 8, 256]
    wq13 = codes(rng, E * 4096 * 128).tobytes()
    ws13 = np.repeat(scales(rng, E * 32 * 2), 64).astype("<f4").tobytes()
    wq2 = codes(rng, E * 1024 * 256).tobytes()
    ws2 = np.repeat(scales(rng, E * 8 * 2), 128).astype("<f4").tobytes()
    dev = eager.open("dort", board=a.board, board_lock=a.board_lock, pool_bytes=a.pool_mib << 20, allow_pending=True, wait_s=30.0)
    rows_out = []
    t0 = time.monotonic()
    images: dict = {}

    def launch(name: str, words: list[int], reps: int) -> list[int]:
        plan = lib.plan(name, words)
        key = name
        if key not in images:
            images[key] = eager.KernelImage(plan.abi_record, *plan.elfs)
        ev = plan.eager_values()
        ns = []
        for _ in range(1 + reps):
            ns.append(dev.launch(images[key], ev).get("device_ns"))
        return ns

    try:
        info = dev.info()
        print("info:", json.dumps({k: info.get(k) for k in ("status", "chips")}, ensure_ascii=False), flush=True)
        bufs = {}

        def put(name: str, data: bytes) -> int:
            b = dev.alloc(max(len(data), 64))
            dev.upload(b, data)
            bufs[name] = b
            return b.addr

        def get(name: str, n: int) -> bytes:
            got = bytearray(n)
            dev.download(bufs[name], got)
            return bytes(got)

        w = {k: put(k, v) for k, v in (("wq13", wq13), ("ws13", ws13), ("wq2", wq2), ("ws2", ws2))}
        print(f"权重上传完 {time.monotonic() - t0:.1f} s", flush=True)
        for m in [int(r) for r in a.rows.split(",")]:
            r, p = m * TK, RP[m]
            for kind in a.kinds.split(","):
                ids = route_ids(rng, m, kind)
                distinct = int(np.unique(ids).size)
                x = bf16_bits(rng.standard_normal((m, 4096))).tobytes()
                ids_b = pad64(np.concatenate([ids, np.zeros(max(p - r, 0), dtype=np.int32)]).astype("<i4").tobytes())  # 按 RP 个读（补的件换成第 0 条的）
                tabw = 2 * (8 * p + 128 + 384 * r)
                cstride = -(-r * 64 // 512) * 512 + 512
                hb = np.full((16, cstride), 0x7FC1, dtype=np.uint16)
                hb[:, : r * 64] = bf16_bits(rng.standard_normal((16, r * 64)))
                wts = rng.random(r).astype(np.float32)
                wts /= np.repeat(wts.reshape(m, TK).sum(axis=1), TK)
                ax = put("x", x)
                aid = put("ids", ids_b)
                aact_t = put("act_t", bytes(r * 64 * 2))
                aact_g = put("act_g", bytes(r * 64 * 2))
                atab = put("tab", np.full(tabw, 0x7FC17FC1, dtype="<u4").tobytes())
                ahb = put("hb", hb.reshape(-1)[: 15 * cstride + r * 64].tobytes())
                awts = put("wts", pad64(wts.astype("<f4").tobytes()))
                aout_t = put("out_t", bytes(m * 256 * 2))
                aout_g = put("out_g", bytes(m * 256 * 2))
                gu_t = launch(f"moe_gu_w8t_r{m}_t10_k4096_i64", [ax, w["wq13"], w["ws13"], aid, aact_t, E, 64], a.repeat)
                gu_g = launch(f"moe_gu_w8g_r{m}_t10_k4096_i64", [ax, w["wq13"], w["ws13"], aid, aact_g, atab, E, 64], a.repeat)
                dn_t = launch(f"moe_dn_w8t_r{m}_t10_k1024_n256", [ahb, w["wq2"], w["ws2"], aid, awts, aout_t, E, 256, cstride], a.repeat)
                dn_g = launch(f"moe_dn_w8g_r{m}_t10_k1024_n256", [ahb, w["wq2"], w["ws2"], atab, awts, aout_g, E, 256, cstride], a.repeat)
                act_same = get("act_t", r * 128) == get("act_g", r * 128)
                out_same = get("out_t", m * 512) == get("out_g", m * 512)
                tab = np.frombuffer(get("tab", tabw * 4), dtype="<i4")
                med = lambda ns: round(statistics.median([v for v in ns[1:] if v is not None]) / 1000, 1)  # noqa: E731
                row = {
                    "rows": m, "kind": kind, "routes": r, "distinct": distinct, "slots_tab": int(tab[2 * p]),
                    "gu_w8t_us": med(gu_t), "gu_w8g_us": med(gu_g), "dn_w8t_us": med(dn_t), "dn_w8g_us": med(dn_g),
                    "act_same": act_same, "out_same": out_same,
                    "act_nonzero": any(get("act_g", r * 128)),
                }
                rows_out.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                for k in ("x", "ids", "act_t", "act_g", "tab", "hb", "wts", "out_t", "out_g"):
                    bufs.pop(k).free()
    finally:
        dev.close()
        (out / "bench.json").write_text(json.dumps({"dopekern": lib.version, "seconds": round(time.monotonic() - t0, 1), "rows": rows_out}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
