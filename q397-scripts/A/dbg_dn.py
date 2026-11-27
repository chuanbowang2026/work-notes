import sys, pathlib, numpy as np
R = pathlib.Path("/tmp/q397/tc/dopekern-A")
sys.path[:0] = [str(R / "tools/gates"), str(R / "tools/gates/elfexec"), str(R / "python")]
import gatelib, dpath
from dopekern import reference, ks1v
from dopekern.refs import moe as M
name = "moe_dn_w8_r1_t10_k1024_n256"
art = R / "target/dopekern/artifacts"
k = [x for x in gatelib.load_kernels(art) if x.name == name][0]
reg = reference.default()
case = reg.case_list(name, seed=0)[0]
lay = gatelib.layout(k.spec, case)
outs = []
orig = dpath._m_gemm8
def spy(d, ddr, core, f0, f1):
    orig(d, ddr, core, f0, f1)
    dst = d["dst1_config1.vb_dst_addr_div32"] * 32
    outs.append((dst, np.frombuffer(bytes(core.vb[dst:dst + 512]), "<f4").copy()))
dpath._m_gemm8 = spy
elf = gatelib.run_elf(pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc"), k, lay)
K, H = 1024, 256
B = case.buffers
tab = np.frombuffer(B["tab"], "<i4")
e0 = int(tab[0]); print("slot0 expert", e0, "ngemm", len(outs))
act = ks1v.bf16_bits_to_f64(np.frombuffer(B["act"], "<u2")).reshape(-1, 1, K)
w, sv = M.w8a8_unpack(B["wq"], B["ws"], 16, H, K)
xq, sx = M.quant_rows(act[0], K)
for kb in range(4):
    p = ks1v.mma_aligned16(np.zeros((1, 128)), xq[:, kb*128:(kb+1)*128], w[e0][kb*128:(kb+1)*128, 0:128])
    dst, g = outs[kb]
    print(kb, hex(dst), "same" if np.array_equal(g, p[0]) else f"diff got {g[:3]} want {p[0][:3]}")
    # 换别的专家试
    for e in range(16):
        pe = ks1v.mma_aligned16(np.zeros((1, 128)), xq[:, kb*128:(kb+1)*128], w[e][kb*128:(kb+1)*128, 0:128])
        if np.array_equal(g, pe[0]): print("   matches expert", e)
