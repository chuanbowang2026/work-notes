import pathlib, sys
root = pathlib.Path(sys.argv[1])
p = root / "vllm_dope/tp_moe.py"; s = p.read_text()

old_pad_doc = '''#: 补到上一档（`_w8a8_padded`）开不开：环境变量 `VLLM_DOPE_TP_MOE_PAD=0` 关（夹在两档之间的批照旧走预填那条）。
PAD_W8A8 = os.environ.get("VLLM_DOPE_TP_MOE_PAD", "1") != "0"
'''
new_pad_doc = '''#: 补到上一档（`_w8a8_padded`）开不开：环境变量 `VLLM_DOPE_TP_MOE_PAD=0` 关（夹在两档之间的批照旧走预填那条）。
PAD_W8A8 = os.environ.get("VLLM_DOPE_TP_MOE_PAD", "1") != "0"

#: 行数少的预填（含与解码混排的步）也走 W8A8 解码那条（补行、按 16 行切段）的上限：至多切几段（环境变量 `VLLM_DOPE_TP_MOE_PREFILL_CHUNKS`，
#: 缺省 4，即不超过 64 行；0 关，预填照旧一律走预填件）。为什么：预填件按专家排（主机排序出表、每个专家的行补到 16 行一块、XE1 交换再排回），
#: 行数少时专家几乎各只有一两行，补出来的块远多于真行——npu5 真板整模型 17 行的预填每层 gate_up 10 ms、XE1 6 ms、down 4.7 ms，
#: 同一层 16 行走解码件只要 gate_up 2.2 ms、down 3.3 ms、没有 XE1 的排回。解码件与预填件不保证逐位相同：开了之后这几档行数的预填
#: 与改前不逐位（回答照对）；单芯粒不走切开的专家，TP16 对单芯粒的逐位对拍（关 W8A8 时专家不是 w8a8）不受影响。
PREFILL_CHUNKS_ENV = "VLLM_DOPE_TP_MOE_PREFILL_CHUNKS"


def _prefill_chunks() -> int:
    return max(0, int(os.environ.get(PREFILL_CHUNKS_ENV, "4")))


def _small_rows(native: Any, tokens: int) -> bool:
    """这一批（`tokens` 行）走 W8A8 解码那条（补行、切段）吗：全解码的步不超过 `w8a8_decode_rows`；有预填的步不超过最大一档 × `_prefill_chunks()`。"""
    tiers = [int(rows) for rows in getattr(native, "TP_ROWS_W8", ()) or ()]
    if not tiers:
        return False
    if _decode_step():
        return tokens <= w8a8_decode_rows(native)
    return tokens <= max(tiers) * _prefill_chunks()
'''
assert old_pad_doc in s; s = s.replace(old_pad_doc, new_pad_doc)

old1 = '''    """W8A8 解码夹在两档之间的批：补到上一档的（x，路由权重，专家号）；不用补（不是 W8A8、解码不走原生、正好一档、超过最大一档、
    表不是连续的）回 `None`。"""
    if spec.kind != "w8a8" or "decode" not in NATIVE_PATHS or not PAD_W8A8 or x.dim() != 2 or not _decode_step():
        return None
    tiers = sorted(int(rows) for rows in getattr(native, "TP_ROWS_W8", ()) or ())
    tokens = int(x.shape[0])
    if not tiers or tokens in tiers or tokens > tiers[-1]:
        return None'''
new1 = '''    """W8A8 解码夹在两档之间的批：补到上一档的（x，路由权重，专家号）；不用补（不是 W8A8、解码不走原生、正好一档、超过最大一档、
    表不是连续的、不走解码那条（`_small_rows`））回 `None`。"""
    if spec.kind != "w8a8" or "decode" not in NATIVE_PATHS or not PAD_W8A8 or x.dim() != 2:
        return None
    tiers = sorted(int(rows) for rows in getattr(native, "TP_ROWS_W8", ()) or ())
    tokens = int(x.shape[0])
    if not tiers or tokens in tiers or tokens > tiers[-1] or not _small_rows(native, tokens):
        return None'''
assert old1 in s; s = s.replace(old1, new1)

old2 = '''    if spec.kind != "w8a8" or "decode" not in NATIVE_PATHS or not PAD_W8A8 or x.dim() != 2 or not _decode_step():
        return None
    tiers = sorted(int(rows) for rows in getattr(native, "TP_ROWS_W8", ()) or ())
    tokens = int(x.shape[0])
    if not tiers or tokens <= tiers[-1] or tokens > w8a8_decode_rows(native):
        return None'''
new2 = '''    if spec.kind != "w8a8" or "decode" not in NATIVE_PATHS or not PAD_W8A8 or x.dim() != 2:
        return None
    tiers = sorted(int(rows) for rows in getattr(native, "TP_ROWS_W8", ()) or ())
    tokens = int(x.shape[0])
    if not tiers or tokens <= tiers[-1] or not _small_rows(native, tokens):
        return None'''
assert old2 in s; s = s.replace(old2, new2)
p.write_text(s)

q = root / "vllm_dope/layers/moe_routing.py"; t = q.read_text()
oldr = '''#: 走原生路由件的行数上限（`_launch_topk_softmax`）：环境变量 `VLLM_DOPE_ROUTE_NATIVE_ROWS`，缺省 16（解码的批；预填的大块板上量过再放开）。
ROUTE_NATIVE_ROWS_ENV = "VLLM_DOPE_ROUTE_NATIVE_ROWS"


def _native_rows() -> int:
    import os

    return int(os.environ.get(ROUTE_NATIVE_ROWS_ENV, "16"))'''
newr = '''#: 走原生路由件的行数上限（`_launch_topk_softmax`）：环境变量 `VLLM_DOPE_ROUTE_NATIVE_ROWS`，缺省 1 << 20（等于不封顶：原生件收任意行数，
#: 与 Triton 件三张输出逐字节相同）。原来封在 16（只给解码的批）；npu5 真板整模型的预填里 Triton 件 17 行每次 5.2 ms、约 390 行 41 ms，
#: 原生件 16 行每次 0.6 ms。给 16 就回到原来的样子。
ROUTE_NATIVE_ROWS_ENV = "VLLM_DOPE_ROUTE_NATIVE_ROWS"


def _native_rows() -> int:
    import os

    return int(os.environ.get(ROUTE_NATIVE_ROWS_ENV, str(1 << 20)))'''
assert oldr in t; t = t.replace(oldr, newr)
q.write_text(t)
print("ok")
