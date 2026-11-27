"""R 路探针（不进仓）：W8A8 MoE 解码件按路由排（moe_gu_w8t_* / moe_dn_w8t_*）板上计时并把输出落盘，
同一个种子在旧轮子、新轮子两个进程里各跑一遍，再用 --compare 逐字节比两边的输出。397B 每颗芯粒的真形状
（E = 512、gate_up K 4096 → 128 列、down K 1024 → 256 列），随机码与 scale，路由权重按 token 归一的正数。
路由几种：uniform（每 token 512 选 10）、mtp50（每个专家一半机会沿用上一个 token 的）、same（全部 token 同一组）。

    DOPEADAPTER_BOARD_WINDOW=yes python rbench.py run --out <目录> --board 0 --board-lock external [--rows 1,2,4,8,16] [--repeat 5]
    python rbench.py compare <目录A> <目录B>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import sys
import time

import numpy as np

E, TK = 512, 10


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
        else:
            keep = prev[rng.random(TK) < 0.5]
            rest = rng.choice(np.setdiff1d(np.arange(E), keep), size=TK - keep.size, replace=False)
            row = rng.permutation(np.concatenate([keep, rest]))
        out[t] = row
        prev = row
    return out.reshape(-1)


def pad64(b: bytes) -> bytes:
    return b + bytes(-len(b) % 64)


def run(a) -> int:
    from dopeadapter import eager
    from dopekern import capi

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = capi.Library()
    rng = np.random.default_rng(a.seed)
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
        if name not in images:
            images[name] = eager.KernelImage(plan.abi_record, *plan.elfs)
        ev = plan.eager_values()
        return [dev.launch(images[name], ev).get("device_ns") for _ in range(1 + reps)]

    try:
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
            r = m * TK
            for kind in a.kinds.split(","):
                ids = route_ids(rng, m, kind)
                x = bf16_bits(rng.standard_normal((m, 4096))).tobytes()
                cstride = -(-r * 64 // 512) * 512 + 512
                hb = np.full((16, cstride), 0x7FC1, dtype=np.uint16)
                hb[:, : r * 64] = bf16_bits(rng.standard_normal((16, r * 64)))
                wts = rng.random(r).astype(np.float32) + np.float32(0.01)
                wts = (wts.reshape(m, TK) / wts.reshape(m, TK).sum(axis=1, keepdims=True)).astype(np.float32).reshape(-1)
                ax = put("x", x)
                aid = put("ids", pad64(np.concatenate([ids, np.zeros(256, dtype=np.int32)]).astype("<i4").tobytes()))
                aact = put("act", np.full(r * 64, 0x7FC1, dtype="<u2").tobytes())
                ahb = put("hb", hb.reshape(-1)[: 15 * cstride + r * 64].tobytes())
                awts = put("wts", pad64(wts.astype("<f4").tobytes()))
                aout = put("out", np.full(m * 256, 0x7FC1, dtype="<u2").tobytes())
                gu = launch(f"moe_gu_w8t_r{m}_t10_k4096_i64", [ax, w["wq13"], w["ws13"], aid, aact, E, 64], a.repeat)
                dn = launch(f"moe_dn_w8t_r{m}_t10_k1024_n256", [ahb, w["wq2"], w["ws2"], aid, awts, aout, E, 256, cstride], a.repeat)
                act_b, out_b = get("act", r * 128), get("out", m * 512)
                tag = f"r{m}_{kind}"
                (out / f"{tag}.act").write_bytes(act_b)
                (out / f"{tag}.out").write_bytes(out_b)
                med = lambda ns: round(statistics.median([v for v in ns[1:] if v is not None]) / 1000, 1)  # noqa: E731
                row = {
                    "rows": m, "kind": kind, "routes": r, "distinct": int(np.unique(ids).size),
                    "gu_us": med(gu), "dn_us": med(dn), "gu_all": gu, "dn_all": dn,
                    "act_sha": hashlib.sha256(act_b).hexdigest()[:16], "out_sha": hashlib.sha256(out_b).hexdigest()[:16],
                }
                rows_out.append(row)
                print(json.dumps({k: v for k, v in row.items() if not k.endswith("_all")}, ensure_ascii=False), flush=True)
                for k in ("x", "ids", "act", "hb", "wts", "out"):
                    bufs.pop(k).free()
    finally:
        dev.close()
        (out / "bench.json").write_text(json.dumps({"dopekern": lib.version, "seconds": round(time.monotonic() - t0, 1), "rows": rows_out}, ensure_ascii=False, indent=1))
    return 0


def compare(a) -> int:
    A, B = pathlib.Path(a.a), pathlib.Path(a.b)
    ra = {(r["rows"], r["kind"]): r for r in json.loads((A / "bench.json").read_text())["rows"]}
    rb = {(r["rows"], r["kind"]): r for r in json.loads((B / "bench.json").read_text())["rows"]}
    bad = 0
    print(f"A {json.loads((A / 'bench.json').read_text())['dopekern']}  B {json.loads((B / 'bench.json').read_text())['dopekern']}")
    for key in sorted(ra):
        if key not in rb:
            continue
        tag = f"r{key[0]}_{key[1]}"
        same_act = (A / f"{tag}.act").read_bytes() == (B / f"{tag}.act").read_bytes()
        same_out = (A / f"{tag}.out").read_bytes() == (B / f"{tag}.out").read_bytes()
        bad += not (same_act and same_out)
        x, y = ra[key], rb[key]
        print(f"{tag:12s} 专家 {x['distinct']:3d}/{x['routes']:3d} gu {x['gu_us']:7.1f}→{y['gu_us']:7.1f} ({x['gu_us'] / y['gu_us']:.2f}×) "
              f"dn {x['dn_us']:7.1f}→{y['dn_us']:7.1f} ({x['dn_us'] / y['dn_us']:.2f}×)  act {'同' if same_act else '不同'} out {'同' if same_out else '不同'}")
    print("全部逐字节相同" if bad == 0 else f"不同 {bad} 例")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--board", type=int, required=True)
    p.add_argument("--board-lock", required=True)
    p.add_argument("--rows", default="1,2,4,8,16")
    p.add_argument("--kinds", default="uniform,mtp50,same")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--pool-mib", type=int, default=1536)
    p.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    return run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
