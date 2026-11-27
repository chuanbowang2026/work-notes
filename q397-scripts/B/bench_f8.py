"""B 路探针（不进仓）：单芯粒真板上比 FlagGems mm_fp8 与 dopekern 的 FP8 线性件（W8A16），同一份输入逐位对比、各连发取设备时间。

    DOPEADAPTER_BOARD_WINDOW=yes python bench_f8.py <输出目录> [--repeat 20]

每个形状（K, n，n 是每颗芯粒的真宽、码补到 512 列）× 行数：FlagGems 打包（原生块序、展开 scale）与 k 主序打包（[K, NP] 码、[K/128, NP] f32 scale）
同一份码与 scale；FlagGems mm_fp8 的结果与 dopekern 件的结果逐字节比；设备时间从发射日志（journal）按 kernel 名取中位。
另测 bf16 的 FlagGems mm_packed 与 dopekern linear_fgp（同 K、N）当带宽的参照。
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import torch
import torch_dope  # noqa: F401
import flag_gems  # noqa: F401
import importlib
from dopeadapter import eager

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--repeat", type=int, default=20)
ap.add_argument("--perf", default=str(pathlib.Path.home() / "workspace/qwen397b/vllm-dope-full"))
args = ap.parse_args()
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, args.perf)
from tools import perf_summary as ps  # noqa: E402

dev = eager.open("dort", board=0, board_lock="external", journal=str(out / "journal"), journal_sync="group", allow_pending=True, pool_bytes=6 << 30)
v = importlib.import_module("flag_gems.runtime.backend._dope.ops.mm_fp8")
from torch_dope import dopekern as dk  # noqa: E402
from torch_dope import packed as tp  # noqa: E402
from torch_dope import native_fp8 as nf  # noqa: E402

D = torch.device("dope")
SHAPES = [  # (名字, K, n)
    ("qkv", 4096, 1536),
    ("qkvz", 4096, 1280),
    ("o_out", 8192, 512),
    ("gate_up", 4096, 512),
    ("down", 1024, 512),
]
ROWS = (1, 2, 4, 8, 16)
g = torch.Generator().manual_seed(0)
results = []
marks = []  # (标签, 起始发射序号, 结束)


def sync():
    torch.zeros(1, device=D).cpu()


def timed(label, fn):
    """跑一次（结果）再连发 repeat 次；发射序号区间记下，之后从日志里按区间取设备时间。"""
    res = fn()
    sync()
    marks.append((label, time.time_ns()))
    for _ in range(args.repeat):
        fn()
    sync()
    marks.append((label + "#end", time.time_ns()))
    return res


def f8_name(m, k, pre="f8k"):
    return f"linear_{pre}_r{m}_k{k}" if m in (1, 2, 4, 8) else f"linear_{pre}p_k{k}"


def exact(a, codes, s, n):
    """fp64 的 x · W（W = 码 · 块 scale，解出来的真权重）：两种件的误差都对它量。"""
    w = codes.view(torch.uint8)[:n].view(torch.float8_e4m3fn).double() * s[: n // 128].double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return a.double() @ w.t()


def rel(y, ref):
    d = (y.double() - ref).abs()
    return float(d.max() / ref.abs().max()), float((d.pow(2).sum() / ref.pow(2).sum()).sqrt())


for name, k, n in SHAPES:
    npad = -(-n // 512) * 512
    codes = torch.zeros((npad, k), dtype=torch.uint8)
    raw = (torch.randn(n, k, generator=g) * 40).clamp(-400, 400).to(torch.float8_e4m3fn).view(torch.uint8)
    codes[:n] = raw
    codes = codes.view(torch.float8_e4m3fn)
    s = torch.rand(npad // 128, k // 128, generator=g) * 1e-3 + 1e-4
    wq, ws = v.pack_weight_fp8(codes, s)
    wq_d, ws_d = wq.to(D), ws.to(D)
    wk_d = codes.view(torch.uint8).t().contiguous().to(D)  # [K, NP]
    wsf_d = ws.to(torch.float32).contiguous().to(D)
    w8q, w8s = nf.pack_fp8_w8(codes, s)
    w8q_d, w8s_d = w8q.view(torch.uint8).to(D), w8s.to(D)
    for m in ROWS:
        rb = 8 if k == 8192 else 16
        mx = m if m in (1, 2, 4, 8) else -(-m // rb) * rb
        a = torch.randn(mx, k, generator=g).to(torch.bfloat16)
        a_d = a.to(D)
        ref = timed(f"fg|{name}|{m}", lambda: v.mm_fp8(a_d[:m], wq_d, ws_d, n)).cpu()
        y_d = torch.empty((m, n), dtype=torch.bfloat16, device=D)
        kn = f8_name(m, k)
        vals = [a_d.data_ptr(), wk_d.data_ptr(), wsf_d.data_ptr(), y_d.data_ptr(), n, n] + ([] if m in (1, 2, 4, 8) else [m])
        ok = dk.launch_kernel(kn, vals)
        timed(f"dk|{name}|{m}", lambda: dk.launch_kernel(kn, vals))
        got = y_d.cpu()
        same = bool(torch.equal(got.view(torch.int16), ref.view(torch.int16)))
        diff = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
        mrel = float(((got.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30)))
        # W8A8：同一份码与 scale（八位块序），激活在件里量化
        k8 = f8_name(m, k, "w8")
        y8_d = torch.empty((m, n), dtype=torch.bfloat16, device=D)
        vals8 = [a_d.data_ptr(), w8q_d.data_ptr(), w8s_d.data_ptr(), y8_d.data_ptr(), n, n] + ([] if m in (1, 2, 4, 8) else [m])
        ok8 = dk.launch_kernel(k8, vals8)
        timed(f"w8|{name}|{m}", lambda: dk.launch_kernel(k8, vals8))
        y8 = y8_d.cpu()
        ex = exact(a[:m], codes, s, n)
        results.append({"shape": name, "k": k, "n": n, "rows": m, "kernel": kn, "launched": ok, "bitwise_same_as_flaggems": same, "diff_elems": diff, "max_rel": mrel,
                        "w8_kernel": k8, "w8_launched": ok8, "err_w8a16": rel(got, ex), "err_w8a8": rel(y8, ex), "err_flaggems": rel(ref, ex),
                        "w8_vs_w8a16": rel(y8, got.double())})
        print(name, k, n, m, kn, "same" if same else f"DIFF {diff} rel {mrel:.3g}", "| w8a16", rel(got, ex), "w8a8", rel(y8, ex), flush=True)
    # 按列切开与整宽逐位相同（张量并行与单芯粒）：整宽 n 的结果里第 [256, 768) 列 == 只打这 512 列（补到面板）的结果
    if name == "qkv":
        sub_c = torch.zeros((512, k), dtype=torch.uint8)
        sub_c[:] = codes.view(torch.uint8)[256:768]
        sub_c = sub_c.view(torch.float8_e4m3fn)
        sub_s = s[2:6]
        for pre, packer in (("f8k", nf.pack_fp8_kmajor), ("w8", nf.pack_fp8_w8)):
            fq, fs = packer(codes, s)
            pq, ps_ = packer(sub_c, sub_s)
            fq_d, fs_d, pq_d, ps_d = fq.view(torch.uint8).to(D), fs.to(D), pq.view(torch.uint8).to(D), ps_.to(D)
            for m in (1, 16):
                rb = 16
                a = torch.randn(m, k, generator=g).to(torch.bfloat16).to(D)
                yf = torch.empty((m, n), dtype=torch.bfloat16, device=D)
                yp = torch.empty((m, 512), dtype=torch.bfloat16, device=D)
                kn = f8_name(m, k, pre)
                tail = [] if m in (1, 2, 4, 8) else [m]
                dk.launch_kernel(kn, [a.data_ptr(), fq_d.data_ptr(), fs_d.data_ptr(), yf.data_ptr(), n, n] + tail)
                dk.launch_kernel(kn, [a.data_ptr(), pq_d.data_ptr(), ps_d.data_ptr(), yp.data_ptr(), 512, 512] + tail)
                same = bool(torch.equal(yf.cpu()[:, 256:768].view(torch.int16), yp.cpu().view(torch.int16)))
                results.append({"split_check": pre, "rows": m, "bitwise_same": same})
                print("split", pre, m, "same" if same else "DIFF", flush=True)
    # 比较用的几档（K = 4096）：原生块序（展宽后两步转置）、一步 128 列、16 行的向量写法
    if k == 4096:
        a = torch.randn(16, k, generator=g).to(torch.bfloat16)
        a_d = a.to(D)
        for kn, m, w_use in (("linear_f8x_nat_r1_k4096", 1, wq_d), ("linear_f8x_c128_r1_k4096", 1, wk_d), ("linear_f8x_r16_k4096", 16, wk_d)):
            ref = v.mm_fp8(a_d[:m], wq_d, ws_d, n).cpu()
            y_d = torch.empty((m, n), dtype=torch.bfloat16, device=D)
            vals = [a_d.data_ptr(), w_use.data_ptr(), wsf_d.data_ptr(), y_d.data_ptr(), n, n]
            ok = dk.launch_kernel(kn, vals)
            timed(f"dk|{name}|{m}|{kn}", lambda: dk.launch_kernel(kn, vals))
            same = bool(torch.equal(y_d.cpu().view(torch.int16), ref.view(torch.int16)))
            results.append({"shape": name, "k": k, "n": n, "rows": m, "kernel": kn, "launched": ok, "bitwise_same_as_flaggems": same})
            print(name, kn, "same" if same else "DIFF", flush=True)
    # bf16 的参照：同 K、N 的 bf16 权重（FlagGems mm_packed 与 dopekern linear_fgp 的一行档）
    wb = (torch.randn(npad, k, generator=g) * 0.02).to(torch.bfloat16)
    wp_d = tp.pack_weight(wb).to(D) if hasattr(tp, "pack_weight") else None
    mm_packed = tp.require_vendor()["mm_packed"]
    a = torch.randn(1, k, generator=g).to(torch.bfloat16).to(D)
    timed(f"bf|{name}|1", lambda: mm_packed(a, wp_d, npad))
    if k in (1024, 4096):
        yb = torch.empty((1, npad), dtype=torch.bfloat16, device=D)
        bvals = [a.data_ptr(), wp_d.data_ptr(), yb.data_ptr(), npad, npad]
        timed(f"bk|{name}|1", lambda: dk.launch_kernel(f"linear_fgp_r1_k{k}", bvals))
sync()
dev.close()

# 设备时间：日志里每次发射的提交时刻落在哪个区间就归哪个标签
t, _ = ps._read_journal(out / "journal")
subs = list(t.submitted) if hasattr(t, "submitted") else None
timing = {}
if subs is None:
    print("日志表没有提交时刻字段，按次序切：", [a for a in dir(t) if not a.startswith("_")])
else:
    pairs = [(marks[i][0], marks[i][1], marks[i + 1][1]) for i in range(0, len(marks), 2)]
    for label, lo, hi in pairs:
        idx = [i for i, s_ in enumerate(subs) if lo <= s_ <= hi]
        cnt = {}
        for i in idx:
            cnt[t.names[t.kernel[i]]] = cnt.get(t.names[t.kernel[i]], 0) + 1
        names = sorted(cnt.items(), key=lambda kv: -kv[1])
        main = {nm for nm, c in cnt.items() if c >= args.repeat}
        ns = [t.device_ns[i] for i in idx if t.device_ns[i] and t.names[t.kernel[i]] in main]
        timing[label] = {"launches": len(idx), "kernels": names, "device_us_median": round(statistics.median(ns) / 1e3, 2) if ns else None,
                         "per_call_us": round(sum(ns) / 1e3 / args.repeat, 2) if ns else None}
        print(f"{label:40s} {timing[label]}", flush=True)
(out / "bench.json").write_text(json.dumps({"results": results, "timing": timing}, ensure_ascii=False, indent=1))
