"""M 路：MTP 开的一遍（drive_M.py 的 run.json）对 MTP 关的参照（drive_I2 / drive_M 的 run.json）逐 token 比，并摘要速度与接受率。
python3 cmp_M.py <参照 run.json> <MTP run.json>"""
import json
import sys

ref, got = (json.load(open(p)) for p in sys.argv[1:3])
ref_runs = ref.get("runs") or ref.get("ttft") or []
runs = got.get("runs") or []
print(f"ok {got.get('ok')} k={got.get('mtp_k')} engine_up_s {got.get('engine_up_s')} kv_tokens {got.get('kv_cache_size_tokens')} rss_peak_MiB {(got.get('rss_peak') or 0) >> 20}")
same_all = True
for i, r in enumerate(runs):
    want = ref_runs[i]["token_ids"] if i < len(ref_runs) else None
    have = r["token_ids"]
    if want is None:
        verdict = "无参照"
    elif want == have:
        verdict = f"逐 token 相同（{len(have)} 个）"
    else:
        same_all = False
        first = next((j for j, (a, b) in enumerate(zip(want, have)) if a != b), min(len(want), len(have)))
        verdict = f"不同：第 {first} 个起（参照 {want[first:first + 3]}，MTP {have[first:first + 3]}）"
    print(f"prompt {i}: {r['tok_per_s']} tok/s，{r['tokens_per_step']} tok/步，接受率 {r['accept_rate']}，步中位 {r['step_ms_median']} ms | {verdict} | {r['text'][:60]!r}")
if runs:
    tot_t = sum(r["decode_tokens"] for r in runs)
    tot_s = sum(r["decode_tokens"] / r["tok_per_s"] for r in runs if r["tok_per_s"])
    acc = [r["accept_rate"] for r in runs if r["accept_rate"] is not None]
    print(f"合计：{round(tot_t / tot_s, 3) if tot_s else None} tok/s，平均接受率 {round(sum(acc) / len(acc), 4) if acc else None}，全部逐 token 相同 {same_all}")
if got.get("error"):
    print("error", got["error"]["type"], got["error"]["message"][:600])
