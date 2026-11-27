"""多行：kout/<件> 第 0 例，核 0 前几条 gemm 的 lhs 字节与输出对参照。"""
import sys, pathlib, json, numpy as np
R = pathlib.Path("/tmp/q397/tc/dopekern-A")
sys.path[:0] = [str(R / "tools/gates"), str(R / "tools/gates/elfexec"), str(R / "python")]
import gatelib, dpath
from dopekern import reference, ks1v
from dopekern.refs import moe as M
name = "moe_dn_w8_r2_t10_k1024_n256"; m = 2; K, H = 1024, 256
k0 = [x for x in gatelib.load_kernels(R / "target/dopekern/artifacts") if x.name == name][0]
d = pathlib.Path("/tmp/q397/A/kout") / name
kabi = json.loads((d / "kabi.json").read_text())
k = gatelib.Kernel(name=name, family="moe", dir=d, cvxo=k0.cvxo, kernel_id=int(kabi["kernel_id"], 16), kabi=kabi, spec=k0.spec)
case = reference.default().case_list(name, seed=0)[0]
lay = gatelib.layout(k.spec, case)
calls = []
orig = dpath._m_gemm8
def spy(dd, ddr, core, f0, f1):
    orig(dd, ddr, core, f0, f1)
    vec = bool(dd["basic_config.is_vec_mat_mode"]); kk = dd["src1_config1.kk"]; mm = dd["src1_config1.mm"]
    pong = 0x8000 if dd["basic_config.is_gib_pong"] else 0
    dst = dd["dst1_config1.vb_dst_addr_div32"] * 32
    calls.append((vec, mm, kk, dd["src1_config1.nn"], bytes(core.gib[0][pong:pong + 512 * kk]), np.frombuffer(bytes(core.vb[dst:dst + 16 * 128 * 4]), "<f4").copy(), dst))
dpath._m_gemm8 = spy
elf = gatelib.run_elf(pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc"), k, lay)
B = case.buffers
tab = np.frombuffer(B["tab"], "<i4"); e0 = int(tab[0])
act = ks1v.bf16_bits_to_f64(np.frombuffer(B["act"], "<u2")).reshape(-1, m, K)
w, sv = M.w8a8_unpack(B["wq"], B["ws"], 32, H, K)
xq, sx = M.quant_rows(act[0], K)
for kb in range(2):
    vec, mm, kk, nn, g0, out, dst = calls[kb]
    p = ks1v.mma_aligned16(np.zeros((m, 128)), xq[:, kb*128:(kb+1)*128], w[e0][kb*128:(kb+1)*128, 0:128])
    codes = M.e4m3_codes(xq[:, kb*128:(kb+1)*128])
    a = np.frombuffer(g0, np.uint8).reshape(kk, 16, 32)  # [k 段][16 行][32]
    print(kb, "vec", vec, mm, kk, nn, "dst", hex(dst))
    print("  lhs row0 ok", np.array_equal(a[:, 0, :].reshape(-1), codes[0]), "row1 ok", np.array_equal(a[:, 1, :].reshape(-1), codes[1]))
    o = out.reshape(16, 128) if not vec else out[:128]
    print("  out row0[:4]", out[:4], "want", p[0, :4], "row1 want", p[1, :4])
    print("  out as [n blocks][16][32]: row0", out.reshape(4, 16, 32)[0, 0, :4], out.reshape(4, 16, 32)[0, 1, :4])
