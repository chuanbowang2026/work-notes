"""M 路探针（不进仓，由 I2 的 drive_I2.py 改）：MTP 投机解码开与不开，贪心逐字对比、批 1 decode token/s、接受率。

口径：每条提示固定输出 --tokens 个（ignore_eos），只数「在解码」的步（预填那一步不算）、去掉第一个解码步；MTP 下一步产出几个 token
按这一步前后输出长度之差算，token/s = 这些步产出的 token 总数 / 这些步的墙钟。接受率 = 验证步里被接受的草稿数 / 起草的草稿数
（每个验证步起草 k 个，产出 1 + 接受数个）。
环境：MTP_K（0 是不开；1/2/3 是 num_speculative_tokens），PROBE_BOARD（给了就开真板）、PROBE_PLACEMENT、PROBE_TP_SPLIT、PROBE_MOE、
PROBE_GRAPH、PROBE_DIGEST、PROBE_EMBED、PROBE_DUMMY（假权重）。
python drive_M.py --model <检查点> --out <记录.json> [--tokens 64] [--prompts 4] [--batches 1]
"""
import argparse, json, os, pathlib, sys, threading, time, traceback

PROMPTS = ["中国的首都是哪里？", "1+1=?", "用一句话介绍你自己。", "What is the capital of France? Answer in one sentence.",
           "请写一首关于秋天的七言绝句。", "Explain what a hash table is in two sentences."]


def rss_tree(root):
    kids, total, seen = [root], 0, set()
    while kids:
        pid = kids.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) << 10
            for t in os.listdir(f"/proc/{pid}/task"):
                kids.extend(int(c) for c in open(f"/proc/{pid}/task/{t}/children").read().split())
        except OSError:
            pass
    return total


class Watch(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, rss_tree(os.getpid()))
            self.stop.wait(1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("strict", "allow"), default="strict")
    p.add_argument("--pool-mib", type=int, default=29858)
    p.add_argument("--kv-mib", type=int, default=1280)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=4)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--prompts", type=int, default=4)
    p.add_argument("--batches", default="")
    args = p.parse_args()
    os.environ.setdefault("VLLM_PLUGINS", "dope")
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from tools.model_regression import drive
    drive._set_mode(args.mode)
    from tools import full_stack_driver as driver
    _orig_opts = driver.dope_options

    def _g_opts(*a, **k):
        o = _orig_opts(*a, **k)
        if os.environ.get("G_LAYER_PROGRAMS"):
            o["layer_programs"] = os.environ["G_LAYER_PROGRAMS"]
        return o

    driver.dope_options = _g_opts
    from tools.device_spec import DeviceSpec, Placement
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    watch = Watch(); watch.start()
    model = pathlib.Path(args.model)
    k = int(os.environ.get("MTP_K", "0"))
    try:
        tok = AutoTokenizer.from_pretrained(str(model))
    except Exception:  # noqa: BLE001  只有头的缩小版没有分词器
        tok = None

    def chat(text):
        if tok is None or not getattr(tok, "chat_template", None):
            return [100 + (ord(ch) % 900) for ch in text]
        enc = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False)
        return list(enc["input_ids"]) if not isinstance(enc, list) else enc

    def decode(ids):
        return tok.decode(ids) if tok is not None else ""

    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    evidence = out.parent / f"{out.stem}.evidence"
    engine_cfg = {"max_num_seqs": args.max_num_seqs, "enable_prefix_caching": False,
                  "max_model_len": args.max_model_len, "language_model_only": True}
    plan = driver.CasePlan("mm", engine_cfg, [[0]])
    if os.environ.get("PROBE_BOARD"):
        device = DeviceSpec(backend="dort", board=int(os.environ["PROBE_BOARD"]), board_lock=os.environ["PROBE_BOARD_LOCK"],
                            journal=pathlib.Path(os.environ["PROBE_JOURNAL"]), kv_mib=args.kv_mib, journal_sync="group", confirmed=True)
    else:
        device = DeviceSpec(kv_mib=args.kv_mib)
    extra = {}
    for env, key in (("PROBE_MOE", "moe"), ("PROBE_GRAPH", "graph"), ("PROBE_DIGEST", "digest"), ("PROBE_EMBED", "embed_table")):
        if os.environ.get(env):
            extra[key] = os.environ[env]
    if os.environ.get("PROBE_PLACEMENT"):
        mode, chips = os.environ["PROBE_PLACEMENT"].split(":")
        split = tuple(f for f in os.environ.get("PROBE_TP_SPLIT", "").split(",") if f)
        extra["placement"] = Placement(chips=int(chips), mode=mode, tp_split=split)
    engine_args = {}
    if os.environ.get("PROBE_DUMMY"):
        engine_args["load_format"] = "dummy"
    if k:
        engine_args["speculative_config"] = {"method": "mtp", "num_speculative_tokens": k}
    if engine_args:
        extra["engine_args"] = engine_args
    print("drive_M extra:", extra, "device:", device.backend, "MTP_K", k, flush=True)
    rec = {"model": str(model), "args": vars(args), "mtp_k": k, "extra": {kk: str(v) for kk, v in extra.items()}, "ok": False,
           "runs": [], "batches": [], "error": None}

    def save():
        out.write_text(json.dumps(rec, ensure_ascii=False, indent=1))

    engine = None
    t0 = time.monotonic()
    n = [0]

    def run(prompts, max_tokens):
        """几条一起提交、步进到都完：回（各条的 token、首 token 时刻）与每步（墙钟秒，这一步各条新增的 token 数，在解码的条数）。"""
        ids, first, toks, steps = [], {}, {}, []
        start = time.monotonic()
        for prompt in prompts:
            rid = f"r{n[0]}"; n[0] += 1
            engine.add_request(rid, {"prompt_token_ids": prompt},
                               SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True))
            ids.append(rid)
        done, have = set(), {}
        while len(done) < len(ids):
            t = time.monotonic()
            outs = engine.step()
            dt = time.monotonic() - t
            grown, decoding = [], 0
            for o in outs:
                got = len(o.outputs[0].token_ids)
                before = have.get(o.request_id, 0)
                if got and o.request_id not in first:
                    first[o.request_id] = time.monotonic() - start
                elif got and before:
                    decoding += 1
                    grown.append(got - before)
                have[o.request_id] = got
                toks[o.request_id] = [int(x) for x in o.outputs[0].token_ids]
                if o.finished:
                    done.add(o.request_id)
            steps.append((round(dt, 4), grown, decoding, len(outs)))
            if len(steps) > 20000:
                raise RuntimeError("步数超了")
        return [(toks.get(r, []), first.get(r)) for r in ids], steps

    def spec_counters():
        try:
            st = engine.engine_core.collective_rpc("spec_state")
            return st
        except Exception as error:  # noqa: BLE001
            return {"error": str(error)[:300]}

    try:
        engine = driver.make_engine(model, "mm", plan, evidence, args.pool_mib, {"allow_pending": True}, device=device, **extra)
        rec["engine_up_s"] = round(time.monotonic() - t0, 1)
        cfg = engine.vllm_config.cache_config
        rec["block_size"] = int(cfg.block_size)
        rec["kv_cache_size_tokens"] = getattr(cfg, "kv_cache_size_tokens", None)
        rec["mamba_page_size_padded"] = getattr(cfg, "mamba_page_size_padded", None)
        print(f"[M] engine_up {rec['engine_up_s']} s kv_tokens {rec['kv_cache_size_tokens']} rss {watch.peak >> 20} MiB", flush=True)
        save()
        for i in range(args.prompts):
            text = PROMPTS[i % len(PROMPTS)]
            (res, steps) = run([chat(text)], args.tokens)
            (tokens, ttft), = res
            dec = [s for s in steps if s[2] == 1][1:]  # 在解码的步，去掉第一个
            dec_t = sum(s[0] for s in dec)
            dec_n = sum(sum(s[1]) for s in dec)
            verify = [sum(s[1]) for s in steps if s[2] == 1]
            acc = (sum(v - 1 for v in verify) / (k * len(verify))) if (k and verify) else None
            r = {"prompt": text, "prompt_tokens": len(chat(text)), "ttft_s": round(ttft, 3), "token_ids": tokens,
                 "text": decode(tokens), "decode_steps": len(dec), "decode_tokens": dec_n,
                 "tok_per_s": round(dec_n / dec_t, 3) if dec_t else None,
                 "step_ms_median": round(sorted(s[0] for s in dec)[len(dec) // 2] * 1e3, 1) if dec else None,
                 "tokens_per_step": round(dec_n / len(dec), 3) if dec else None, "accept_rate": None if acc is None else round(acc, 4),
                 "per_step_tokens": verify, "steps": steps}
            rec["runs"].append(r); save()
            print(f"[M] prompt {i}: {r['tok_per_s']} tok/s, {r['tokens_per_step']} tok/step, accept {r['accept_rate']}, "
                  f"step median {r['step_ms_median']} ms | {r['text'][:80]!r}", flush=True)
        for b in [int(x) for x in args.batches.split(",") if x]:
            prompts = [chat(f"{PROMPTS[i % len(PROMPTS)]}（第 {i} 条）") for i in range(b)]
            res, steps = run(prompts, args.tokens)
            full = [s for s in steps if s[2] == b][1:]
            wall = sum(s[0] for s in full)
            ntok = sum(sum(s[1]) for s in full)
            r = {"batch": b, "steps": len(full), "tok_per_s": round(ntok / wall, 3) if wall else None,
                 "step_ms_median": round(sorted(s[0] for s in full)[len(full) // 2] * 1e3, 1) if full else None,
                 "token_ids": [t for t, _ in res]}
            rec["batches"].append(r); save()
            print(f"[M] batch {b}: {r['tok_per_s']} tok/s, step median {r['step_ms_median']} ms", flush=True)
        rec["spec_state"] = spec_counters()
        rec["ok"] = True
    except BaseException as error:  # noqa: BLE001
        rec["error"] = {"type": type(error).__name__, "message": str(error)[:3000], "tb": traceback.format_exc().splitlines()[-30:]}
        print("[M] FAILED", rec["error"]["type"], rec["error"]["message"][:1500], flush=True)
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    rec["rss_peak"] = watch.peak
    save()
    if engine is not None:
        try:
            engine.engine_core.shutdown()
        except Exception:  # noqa: BLE001
            pass
    watch.stop.set()
    print(f"[M] done ok={rec['ok']} rss_peak {watch.peak >> 20} MiB", flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
