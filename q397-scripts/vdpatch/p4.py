import pathlib
p=pathlib.Path("tests/test_tp_moe_chain.py"); s=p.read_text()
o='''        names = (
            ("moe_gu_r2_t10_k4096_i64", "moe_dn_r2_t10_k1024_n256")
            if phase == "decode"
            else ("moe_gup_k4096_i64", "moe_dnp_k1024_n256", "moe_comb_h256_k10")
        )'''
assert o in s
s=s.replace(o,'''        q = "_fp8" if kind == "fp8" else ""
        names = (
            (f"moe_gu{q}_r2_t10_k4096_i64", f"moe_dn{q}_r2_t10_k1024_n256")
            if phase == "decode"
            else (f"moe_gup{q}_k4096_i64", f"moe_dnp{q}_k1024_n256", "moe_comb_h256_k10")
        )''')
p.write_text(s)
