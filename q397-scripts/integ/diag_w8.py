"""集成轮顺带的板上诊断（不进仓，几十秒）：B 路第 3 轮 split 发现 W8A8 线性预填件（linear_w8p_k4096）17 行时整宽与按列切不逐位
（K = 8192、1024 与解码件都对，W8A16 都对；整宽的前 256 列对 CPU 参照是对的）。这里整宽全部列、每一行都对 CPU 参照（dopekern refs 的
chain_w8 / chain_f8，KS1 逐位），报哪几行、哪几个 256 列块（两核按列块对半分：前一半块是 0 号核）不对。
    DOPEADAPTER_BOARD_WINDOW=yes python diag_w8.py <输出目录>"""
import json, pathlib, sys, time
import numpy as np
import torch
import torch_dope  # noqa: F401
from dopeadapter import eager

out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
dev = eager.open("dort", board=0, board_lock="external", allow_pending=True, pool_bytes=2 << 30)
from torch_dope import native_fp8 as nf
from dopekern.refs import linear as L
from dopekern import ks1v

D = torch.device("dope")
g = torch.Generator().manual_seed(7)
res = []
for k, n, layouts, rows_list in (
    (4096, 2048, ("w8", "kmj"), (1, 16, 17, 32)),
    (4096, 512, ("w8",), (16, 17, 32)),
    (1024, 2048, ("w8",), (17,)),
    (8192, 1024, ("w8",), (17,)),
):
    codes = (torch.randn(n, k, generator=g) * 40).clamp(-400, 400).to(torch.float8_e4m3fn)
    s = torch.rand(n // 128, k // 128, generator=g) * 1e-3 + 1e-4
    wv = L.e4m3_values(codes.view(torch.uint8).numpy().T)
    sv = s.float().numpy().repeat(128, axis=0).T.astype(np.float64)
    for layout in layouts:
        packer = nf.pack_fp8_w8 if layout == "w8" else nf.pack_fp8_kmajor
        fq, fs = packer(codes, s)
        fq_d, fs_d = fq.view(torch.uint8).to(D), fs.to(D)
        for m in rows_list:
            a = (torch.randn(m, k, generator=g) * 3).to(torch.bfloat16)
            got = nf._mm(a.to(D), fq_d, fs_d, n, None, layout).cpu().view(torch.int16).numpy().astype(np.uint16)
            again = nf._mm(a.to(D), fq_d, fs_d, n, None, layout).cpu().view(torch.int16).numpy().astype(np.uint16)
            t0 = time.time()
            xv = ks1v.bf16_bits_to_f64(a.view(torch.int16).numpy().astype(np.uint16))
            ref = (L.chain_w8 if layout == "w8" else L.chain_f8)(xv, wv, sv).astype(np.uint16)
            bad = got != ref
            blocks = sorted({int(c) // 256 for c in np.nonzero(bad.any(axis=0))[0]})
            row = {"k": k, "n": n, "layout": layout, "rows": m, "ref_same": bool(not bad.any()), "repeat_same": bool(np.array_equal(got, again)),
                   "bad_rows": sorted({int(r) for r in np.nonzero(bad.any(axis=1))[0]}), "bad_col_blocks_256": blocks,
                   "core1_from_block": (n // 256 + 1) // 2, "bad_count": int(bad.sum()), "ref_s": round(time.time() - t0, 1)}
            res.append(row); print(row, flush=True)
            (out / "diag_w8.json").write_text(json.dumps(res, indent=1))
dev.close()
