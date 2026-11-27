exec(open("/tmp/q397/A/dbg_e.py").read().split("elf = gatelib")[0])
import dpath
calls = []
orig = dpath._m_gemm8
def spy(d, ddr, core, f0, f1):
    vec = bool(d["basic_config.is_vec_mat_mode"]); kk = d["src1_config1.kk"]
    a_base = d["src1_config2.gib0_base_addr_div32"] * 32 if vec else (0x8000 if d["basic_config.is_gib_pong"] else 0)
    calls.append(bytes(core.gib[0][a_base:a_base + 32 * kk]))
    return orig(d, ddr, core, f0, f1)
dpath._m_gemm8 = spy
elf = gatelib.run_elf(pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc"), k, lay)
want = M.e4m3_codes(xq[0]).reshape(KB, 128)
for i, c in enumerate(calls[:KB]):
    g = np.frombuffer(c, np.uint8)
    print(i, "lhs same" if np.array_equal(g, want[i]) else f"lhs diff n={int((g != want[i]).sum())} got {g[:8]} want {want[i][:8]}")
