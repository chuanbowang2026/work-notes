exec(open("/tmp/q397/A/dbg_e.py").read().split("elf = gatelib")[0])
import dpath, struct
outs = []
orig = dpath._m_gemm8
def spy(d, ddr, core, f0, f1):
    orig(d, ddr, core, f0, f1)
    dst = d["dst1_config1.vb_dst_addr_div32"] * 32
    outs.append((dst, d["src1_config1.kk"], d["src1_config1.nn"], np.frombuffer(bytes(core.vb[dst:dst + 512]), "<f4").copy()))
dpath._m_gemm8 = spy
elf = gatelib.run_elf(pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc"), k, lay)
for i, (dst, kk, nn, v) in enumerate(outs[:KB]):
    print(i, hex(dst), kk, nn, "same" if np.array_equal(v, ps[i][0]) else f"diff {v[:4]} want {ps[i][0][:4]}")
