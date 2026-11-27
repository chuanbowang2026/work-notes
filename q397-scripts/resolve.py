import re, sys
R = {
 'Cargo.toml': [('"crates/kernels-mla", "crates/capi"]', '"crates/kernels-mla", "crates/kernels-gdn", "crates/capi"]'),
                ('dopekern-kernels-mla = { path = "crates/kernels-mla" }', 'dopekern-kernels-mla = { path = "crates/kernels-mla" }\ndopekern-kernels-gdn = { path = "crates/kernels-gdn" }')],
 'Makefile': [('-p dopekern-kernels-mla -p dopekern-capi', '-p dopekern-kernels-mla -p dopekern-kernels-gdn -p dopekern-capi'),
              ('-p dopekern-kernels-moe -p dopekern-kernels-mla\n', '-p dopekern-kernels-moe -p dopekern-kernels-mla -p dopekern-kernels-gdn\n')],
 'crates/capi/Cargo.toml': [('dopekern-kernels-mla.workspace = true', 'dopekern-kernels-mla.workspace = true\ndopekern-kernels-gdn.workspace = true')],
 'crates/capi/src/catalog.rs': [('    dopekern_kernels_mla::KERNELS,', '    dopekern_kernels_mla::KERNELS,\n    dopekern_kernels_gdn::KERNELS,')],
 'python/dopekern/refs/__init__.py': [('import attn, fused, lfuse, linear, mla, moe, sampling, smoke', 'import attn, fused, gdn, lfuse, linear, mla, moe, sampling, smoke')],
 'python/tests/test_reference.py': [('"linear", "moe", "mla"]', '"linear", "moe", "mla", "gdn"]')],
}
for f, reps in R.items():
    s = open(f).read()
    # 取 HEAD 一侧（上游），再按表把 gdn 加进去
    s = re.sub(r'<<<<<<< HEAD\n(.*?)=======\n.*?>>>>>>> [^\n]*\n', r'\1', s, flags=re.S)
    for a, b in reps:
        assert s.count(a) == 1, (f, a)
        s = s.replace(a, b)
    assert '<<<<<<<' not in s and '>>>>>>>' not in s
    open(f, 'w').write(s)
print('ok')
