"""B 路探针（不进仓）：单芯粒上整宽（单芯粒的真 N）与按列切开（每颗那份）逐位比，W8A8 与 W8A16 两种版式；另对 CPU 参照（dopekern refs）逐位比。
    DOPEADAPTER_BOARD_WINDOW=yes python split_f8.py <输出目录>"""
import json, pathlib, sys
import numpy as np
import torch
import torch_dope  # noqa: F401
from dopeadapter import eager
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
dev = eager.open("dort", board=0, board_lock="external", allow_pending=True, pool_bytes=6 << 30)
from torch_dope import dopekern as dk, native_fp8 as nf
from dopekern.refs import linear as L
from dopekern import ks1v
D = torch.device("dope")
g = torch.Generator().manual_seed(1)
res = []
# 单芯粒的真宽：in_proj_qkvz 20480、全注意力 qkv 17408（K 4096）、o/out_proj 4096（K 8192）、共享专家 gate_up 2048（K 4096）、down 4096（K 1024）
for k, n in ((4096, 20480), (4096, 17408), (8192, 4096), (4096, 2048), (1024, 4096)):
    codes = (torch.randn(n, k, generator=g) * 40).clamp(-400, 400).to(torch.float8_e4m3fn)
    s = torch.rand(n // 128, k // 128, generator=g) * 1e-3 + 1e-4
    for layout, packer in (("w8", nf.pack_fp8_w8), ("kmj", nf.pack_fp8_kmajor)):
        fq, fs = packer(codes, s)
        fq_d, fs_d = fq.view(torch.uint8).to(D), fs.to(D)
        for m in (1, 17):
            a = (torch.randn(m, k, generator=g) * 3).to(torch.bfloat16)
            full = nf._mm(a.to(D), fq_d, fs_d, n, None, layout).cpu()
            ok_slices = True
            for lo, w in ((0, 512), (n - 512, 512), (1024, 1280) if n >= 2304 else (0, 256)):
                pq, ps_ = packer(codes[lo : lo + w].contiguous() if w % 128 == 0 else codes[lo : lo + w], s[lo // 128 : (lo + w) // 128])
                part = nf._mm(a.to(D), pq.view(torch.uint8).to(D), ps_.to(D), w, None, layout).cpu()
                ok_slices &= bool(torch.equal(part.view(torch.int16), full[:, lo : lo + w].view(torch.int16)))
            # CPU 参照（dopekern refs，KS1 逐位）：只算前 256 列
            xv = ks1v.bf16_bits_to_f64(a.view(torch.int16).numpy().astype(np.uint16))
            wv = L.e4m3_values(codes.view(torch.uint8)[:256].numpy().T)
            sv = s[:2].float().numpy().repeat(128, axis=0).T.astype(np.float64)
            ref = (L.chain_w8 if layout == "w8" else L.chain_f8)(xv, wv, sv)
            ok_ref = bool(np.array_equal(ref.astype(np.uint16), full[:, :256].view(torch.int16).numpy().astype(np.uint16)))
            row = {"k": k, "n": n, "layout": layout, "rows": m, "slices_same": ok_slices, "ref_same": ok_ref}
            res.append(row); print(row, flush=True)
dev.close()
(out / "split.json").write_text(json.dumps(res, indent=1))
