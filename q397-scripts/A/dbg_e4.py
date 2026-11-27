exec(open("/tmp/q397/A/dbg_e.py").read().split("P = lambda")[0].replace('kname = "p8_e_m1d"', 'kname = "p8_dbg"'))
P = lambda n, a: types.SimpleNamespace(name=n, kind="ptr", access=a, extent=None, is_integer=False)
names = "x w ws y dco dpa dsx".split()
args = [P(n, "r" if n in ("x", "w", "ws") else "w") for n in names]
k = types.SimpleNamespace(dir=d, kernel_id=int(kabi["kernel_id"], 16), spec=types.SimpleNamespace(args=args, name=kname), name=kname)
A = [gatelib.DDR0 + i * gatelib.SLOT for i in range(len(names))]
sz = {"x": 2 * K, "w": len(q), "ws": len(sb), "y": 512, "dco": KB * N * 4, "dpa": KB * N * 4, "dsx": KB * N * 4}
init = {"x": xb.tobytes(), "w": q, "ws": sb}
lay = gatelib.Layout(addrs=dict(zip(names, A)), sizes=sz, initial={n: init.get(n, bytes(sz[n])) for n in names}, values=A,
    access={n: a.access for n, a in zip(names, args)})
elf = gatelib.run_elf(pathlib.Path("/tmp/q397/tc/docc-check/target/release/docc"), k, lay)
print(elf["problems"])
F = lambda n: np.frombuffer(elf["finals"][n], "<f4").astype(np.float64).reshape(-1, N)
dsx = F("dsx"); print("sxn same", np.array_equal(dsx, np.repeat(sx[:, 0][:, None], N, 1)), dsx[:3, 0], sx[:3, 0])
pxs = [ks1v.mul(ps[kb], sx[kb][:, None]) for kb in range(KB)]
print("p*sx same", np.array_equal(F("dco"), np.concatenate(pxs)), F("dco")[0, :3], pxs[0][0, :3])
v2 = [ks1v.mul(pxs[kb], sv[0][kb][None, :]) for kb in range(KB)]
print("*sw same", np.array_equal(F("dpa"), np.concatenate(v2)), F("dpa")[0, :3], v2[0][0, :3], "sw", sv[0][0, :3])
a = np.zeros(N)
for v in v2: a = ks1v.add(a, v[0])
print("y same", np.array_equal(F("y")[0], a), F("y")[0, :3], a[:3])
