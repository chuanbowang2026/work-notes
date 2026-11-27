"""E 路板上探针（不进仓）：
① W8A8 线性件（linear_w8*）单芯粒整宽：全部列每一行对 CPU 参照（dopekern refs 的 chain_w8，KS1 逐位）、整宽与按列切开逐位、两次结果相同；
   形状是 397B 单芯粒的真宽（K 4096 的 20480、17408、2048，K 8192 的 4096，K 1024 的 4096）与 TP16 每颗的窄宽，行数 1、2、4、8（解码件）与 16、17、32（预填件）；
② 单件设备时间：同一形状 W8A8（w8）对 W8A16（kmj）；
③ 路由门（bf16，K 4096）：现在每颗整份 N = 512（FlagGems mm_packed、dopekern linear_fgp / linear_fgn）对切开后每颗 N = 64（linear_fgn）的设备时间，逐位（切开那 64 列与整宽的同 64 列）。
    DOPEADAPTER_BOARD_WINDOW=yes python diag_e.py <输出目录> [--repeat 20] [--skip-ref]
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import numpy as np
import torch
import torch_dope  # noqa: F401
from dopeadapter import eager

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--repeat", type=int, default=20)
ap.add_argument("--skip-ref", action="store_true")
ap.add_argument("--perf", default=str(pathlib.Path.home() / "workspace/qwen397b/vllm-dope-full"))
args = ap.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, args.perf)
from tools import perf_summary as ps  # noqa: E402

dev = eager.open("dort", board=0, board_lock="external", journal=str(out / "journal"), journal_sync="group", allow_pending=True, pool_bytes=6 << 30)
from torch_dope import dopekern as dk  # noqa: E402
from torch_dope import native_fp8 as nf  # noqa: E402
from torch_dope import packed as tp  # noqa: E402
from dopekern.refs import linear as L  # noqa: E402
from dopekern import ks1v  # noqa: E402
import dopekern  # noqa: E402

D = torch.device("dope")
g = torch.Generator().manual_seed(11)
res, marks = [], []
print("dopekern", getattr(dopekern, "__version__", dopekern.__file__), flush=True)


def sync():
    torch.zeros(1, device=D).cpu()


def timed(label, fn):
    fn()
    sync()
    marks.append((label, time.time_ns()))
    for _ in range(args.repeat):
        fn()
    sync()
    marks.append((label + "#end", time.time_ns()))


def save():
    (out / "diag_e.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


# ① ② W8A8
SHAPES = (  # (K, 单芯粒的真宽 N, TP16 每颗的宽（切片对照）)
    (4096, 2048, 256),
    (4096, 20480, 1280),
    (4096, 17408, 1024),
    (8192, 4096, 256),
    (1024, 4096, 256),
)
for k, n, w in SHAPES:
    codes = (torch.randn(n, k, generator=g) * 40).clamp(-400, 400).to(torch.float8_e4m3fn)
    s = torch.rand(n // 128, k // 128, generator=g) * 1e-3 + 1e-4
    wv = L.e4m3_values(codes.view(torch.uint8).numpy().T)
    sv = s.float().numpy().repeat(128, axis=0).T.astype(np.float64)
    packs = {lay: tuple(t.view(torch.uint8).to(D) if i == 0 else t.to(D) for i, t in enumerate(p(codes, s)))
             for lay, p in (("w8", nf.pack_fp8_w8), ("kmj", nf.pack_fp8_kmajor))}
    # 切片：中间一段 w 列（TP16 每颗那份的宽）
    lo = (n // 2) // 256 * 256
    sq, ss = nf.pack_fp8_w8(codes[lo : lo + w].contiguous(), s[lo // 128 : (lo + w) // 128].contiguous())
    sq, ss = sq.view(torch.uint8).to(D), ss.to(D)
    for m in (1, 2, 4, 8, 16, 17, 32):
        a = (torch.randn(m, k, generator=g) * 3).to(torch.bfloat16)
        a_d = a.to(D)
        fq, fs = packs["w8"]
        got = nf._mm(a_d, fq, fs, n, None, "w8").cpu()
        again = nf._mm(a_d, fq, fs, n, None, "w8").cpu()
        part = nf._mm(a_d, sq, ss, w, None, "w8").cpu()
        gb = got.view(torch.int16).numpy().astype(np.uint16)
        row = {"k": k, "n": n, "rows": m, "repeat_same": bool(torch.equal(got.view(torch.int16), again.view(torch.int16))),
               "slice_cols": [lo, lo + w], "slice_same": bool(torch.equal(part.view(torch.int16), got[:, lo : lo + w].view(torch.int16)))}
        if not args.skip_ref and (m in (1, 8, 17) or n <= 4096):
            t0 = time.time()
            xv = ks1v.bf16_bits_to_f64(a.view(torch.int16).numpy().astype(np.uint16))
            ref = L.chain_w8(xv, wv, sv).astype(np.uint16)
            bad = gb != ref
            row.update({"ref_same": bool(not bad.any()), "bad_count": int(bad.sum()),
                        "bad_rows": sorted({int(r) for r in np.nonzero(bad.any(axis=1))[0]})[:40],
                        "bad_col_blocks_256": sorted({int(c) // 256 for c in np.nonzero(bad.any(axis=0))[0]})[:80], "ref_s": round(time.time() - t0, 1)})
        res.append(row)
        print(row, flush=True)
        save()
        if m in (1, 8, 17):
            for lay in ("w8", "kmj"):
                q_d, s_d = packs[lay]
                yt = torch.empty((m, n), dtype=torch.bfloat16, device=D)
                timed(f"{lay}|k{k}|n{n}|r{m}", lambda: nf._mm(a_d, q_d, s_d, n, yt, lay))
    del packs

# ③ 路由门：bf16 K 4096
k = 4096
wb = (torch.randn(512, k, generator=g) * 0.02).to(torch.bfloat16)
mm_packed = tp.require_vendor()["mm_packed"]
wp_full = tp.pack_weight(wb).to(D)
w64 = torch.zeros(512, k, dtype=torch.bfloat16)
w64[:64] = wb[128:192]  # 一颗芯粒那 64 个专家（第 128–191 列），补到一个面板（补的列不读）
wp_64 = tp.pack_weight(w64).to(D)
for m in (1,):
    a_d = (torch.randn(m, k, generator=g)).to(torch.bfloat16).to(D)
    y_full = mm_packed(a_d, wp_full, 512).cpu()
    yf = torch.empty((m, 512), dtype=torch.bfloat16, device=D)
    y64 = torch.empty((m, 64), dtype=torch.bfloat16, device=D)
    v_full = [a_d.data_ptr(), wp_full.data_ptr(), yf.data_ptr(), 512, 512]
    v_64 = [a_d.data_ptr(), wp_64.data_ptr(), y64.data_ptr(), 64, 64]
    row = {"router": True, "rows": m}
    for kn, vals, label in ((f"linear_fgp_r{m}_k{k}", v_full, "fgp_n512"), (f"linear_fgn_r{m}_k{k}", v_full, "fgn_n512"), (f"linear_fgn_r{m}_k{k}", v_64, "fgn_n64")):
        ok = dk.launch_kernel(kn, vals)
        row[label + "_launched"] = bool(ok)
        if ok:
            timed(f"router|{label}|r{m}", lambda kn=kn, vals=vals: dk.launch_kernel(kn, vals))
            if label == "fgn_n512":
                row["fgn_n512_same_as_mm_packed"] = bool(torch.equal(yf.cpu().view(torch.int16), y_full.view(torch.int16)))
            if label == "fgp_n512":
                row["fgp_n512_same_as_mm_packed"] = bool(torch.equal(yf.cpu().view(torch.int16), y_full.view(torch.int16)))
    if row.get("fgn_n64_launched"):
        row["fgn_n64_same_as_full_cols"] = bool(torch.equal(y64.cpu().view(torch.int16), y_full[:, 128:192].view(torch.int16)))
    timed(f"router|mm_packed_n512|r{m}", lambda: mm_packed(a_d, wp_full, 512))
    # 切开后没有原生档时走的 FlagGems mm_packed（N = 64）：与整宽同 64 列逐位、设备时间
    y64f = mm_packed(a_d, wp_64, 64).cpu()
    row["mm_packed_n64_same_as_full_cols"] = bool(torch.equal(y64f.view(torch.int16), y_full[:, 128:192].view(torch.int16)))
    timed(f"router|mm_packed_n64|r{m}", lambda: mm_packed(a_d, wp_64, 64))
    res.append(row)
    print(row, flush=True)
    save()
sync()
dev.close()

t, _ = ps._read_journal(out / "journal")
subs = list(t.submitted)
timing = {}
for i in range(0, len(marks), 2):
    label, lo, hi = marks[i][0], marks[i][1], marks[i + 1][1]
    idx = [j for j, s_ in enumerate(subs) if lo <= s_ <= hi]
    cnt = {}
    for j in idx:
        cnt[t.names[t.kernel[j]]] = cnt.get(t.names[t.kernel[j]], 0) + 1
    main = {nm for nm, c in cnt.items() if c >= args.repeat}
    ns = [t.device_ns[j] for j in idx if t.device_ns[j] and t.names[t.kernel[j]] in main]
    timing[label] = {"kernels": sorted(cnt.items(), key=lambda kv: -kv[1])[:4],
                     "device_us_median": round(statistics.median(ns) / 1e3, 2) if ns else None,
                     "per_call_us": round(sum(ns) / 1e3 / args.repeat, 2) if ns else None}
    print(f"{label:34s} {timing[label]}", flush=True)
res.append({"timing": timing})
save()
