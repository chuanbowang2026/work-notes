"""M 路：验证一步件的参照与解码 / 预填参照逐位一致（输出、每个 token 之后的状态）。"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1] + "/python")
from dopekern.refs import gdn as g

for hv, hk in ((4, 1),):
    rng = np.random.default_rng(7)
    T = 4
    case = g.sp_case("x", rng, hv=hv, hk=hk, lens=[T], srcs=[3], inits=[1], dsts=[1, 2, 4, 5], nslot=6, lq=(2 * hk + hv) * 128, lb=g.min_lb(hv))
    sp = {k: bytearray(v) for k, v in case.buffers.items()}
    g._rec_sp(hv, hk)(sp, case.values)
    # 解码件逐 token：一个槽接着推（先把起点槽拷进一个空槽）
    dec_state = bytearray(case.buffers["state"])
    nslot, ss = 6, case.values["ss"]
    st = np.frombuffer(dec_state, dtype="<u4").copy()
    st[0 * ss : 0 * ss + hv * 128 * 128] = st[3 * ss : 3 * ss + hv * 128 * 128]
    outs, states = [], []
    lq, lb = case.values["lq"], case.values["lb"]
    qkv = np.frombuffer(case.buffers["qkv"], dtype="<u2"); ba = np.frombuffer(case.buffers["ba"], dtype="<u2")
    for t in range(T):
        p = {"qkv": qkv[t * lq:].tobytes(), "ba": ba[t * lb:].tobytes(), "gp": case.buffers["gp"],
             "state": bytearray(st.astype("<u4").tobytes()), "sidx": np.array([1] + [0] * 15, "<i4").tobytes(),
             "out": bytearray(hv * 128 * 2)}
        # 槽 0 在参照里是空槽：换到槽 1 推（把起点放在槽 1）
        s2 = st.copy(); s2[1 * ss: 1 * ss + hv * 16384] = st[0: hv * 16384]
        p["state"] = bytearray(s2.astype("<u4").tobytes())
        g._rec(hv, hk)(p, {"t": 1, "lq": lq, "lb": lb, "nslot": nslot, "ss": ss})
        s3 = np.frombuffer(p["state"], dtype="<u4")
        st = st.copy(); st[0: hv * 16384] = s3[1 * ss: 1 * ss + hv * 16384]
        outs.append(bytes(p["out"])); states.append(st[0: hv * 16384].copy())
    spo = np.frombuffer(sp["out"], dtype="<u2").reshape(T, -1)
    sps = np.frombuffer(sp["state"], dtype="<u4")
    ok_out = all(np.array_equal(spo[t], np.frombuffer(outs[t], dtype="<u2")) for t in range(T))
    ok_st = all(np.array_equal(sps[d * ss: d * ss + hv * 16384], states[t]) for t, d in enumerate([1, 2, 4, 5]))
    print("rec hv", hv, "out==dec", ok_out, "states==dec", ok_st)
