"""P 路（由 I2 的 drive_I2.py 改）：环境 P_SUBMIT=paused（缺省，一波在调度暂停时加齐、整批一起预填，vllm-dope tremble_perfP 的 add_paused）、
racy（原写法：逐条 add_request，多进程引擎核心收到第一条就排一步）、stagger（第 0 条先单独排一步、再把其余的暂停时加齐：固定的「解码与预填同一步」调度）。
每批记第一个有输出的步里有几条（first_step_outputs），看调度是否凑齐。
F 路整模型探针（不进仓，由 D 路 drive_D.py / 集成轮 drive_integ.py 改）：内存余量、TTFT、批量解码吞吐，一次装载里一起量。
F 路改的测量口径：短提示也固定输出 --short-tokens 个（ignore_eos），解码速度只数「在解码」的步、去掉第一个解码步（含预填的那一步与它之后的首步都不算）；
批量同样去掉第一个全在解码的步；每条请求的全部 token 号记进记录（批 1 与改前逐位对比用）。
设备：PROBE_BOARD 给了就开真板（dort，PROBE_BOARD_LOCK、PROBE_JOURNAL），否则假后端。另认 PROBE_PLACEMENT（tp:16）、PROBE_TP_SPLIT、
PROBE_MOE、PROBE_GRAPH、PROBE_DIGEST、PROBE_EMBED（host：词嵌入表留在主机）。
python drive_D.py --model <检查点> --out <记录.json> [--pool-mib N] [--kv-mib N] [--max-model-len N] [--max-num-seqs N]
  [--short N]（短提示跑几条）[--long 2000,4000]（长提示的 token 数，大海捞针：开头藏一个数，末尾问它）[--batches 1,2,4,8,16] [--decode-tokens N]
"""
import argparse, json, os, pathlib, sys, threading, time, traceback

PROMPTS = ["中国的首都是哪里？", "1+1=?", "用一句话介绍你自己。", "What is the capital of France? Answer in one sentence."]
FILLER = ("The history of the river valley is long and quiet. Farmers planted wheat in spring and harvested it in autumn, "
          "and the markets in the small towns traded cloth, salt and tools. ")
NEEDLE = "Remember this: the secret code of the blue door is 739152. "
QUESTION = "\nWhat is the secret code of the blue door? Answer with the number only."


def rss_tree(root):
    kids, total, anon = [root], 0, 0
    seen = set()
    while kids:
        pid = kids.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) << 10
                elif line.startswith("RssAnon:"):
                    anon += int(line.split()[1]) << 10
            for t in os.listdir(f"/proc/{pid}/task"):
                for c in open(f"/proc/{pid}/task/{t}/children").read().split():
                    kids.append(int(c))
        except OSError:
            pass
    return total, anon


class Watch(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.anon, self.stop = 0, 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            total, anon = rss_tree(os.getpid())
            self.peak, self.anon = max(self.peak, total), max(self.anon, anon)
            self.stop.wait(1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("strict", "allow"), default="strict")
    p.add_argument("--pool-mib", type=int, default=29858)
    p.add_argument("--kv-mib", type=int, default=720)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--short", type=int, default=4)
    p.add_argument("--short-tokens", type=int, default=24)
    p.add_argument("--long", default="")
    p.add_argument("--batches", default="1,2,4,8,16")
    p.add_argument("--decode-tokens", type=int, default=24)
    p.add_argument("--max-num-batched-tokens", type=int, default=0)  # 0：不给（平台收紧到 512）；给了是显式的，分块预填一块这么多
    args = p.parse_args()
    os.environ.setdefault("VLLM_PLUGINS", "dope")
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from tools.model_regression import drive
    drive._set_mode(args.mode)
    from tools import full_stack_driver as driver
    _orig_opts = driver.dope_options
    def _g_opts(*a, **k):
        o = _orig_opts(*a, **k)
        if os.environ.get("G_LAYER_STEPS"):
            o["layer_steps_report"] = os.environ["G_LAYER_STEPS"]
        if os.environ.get("G_LAYER_PROGRAMS"):
            o["layer_programs"] = os.environ["G_LAYER_PROGRAMS"]
        print("drive_g options:", {k: v for k, v in o.items() if k.startswith("layer")}, flush=True)
        return o
    driver.dope_options = _g_opts
    from tools.device_spec import DeviceSpec, Placement
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    watch = Watch(); watch.start()
    model = pathlib.Path(args.model)
    try:
        tok = AutoTokenizer.from_pretrained(str(model))
    except Exception:  # noqa: BLE001  只有头的缩小版（假后端）没有分词器
        class _Tok:
            chat_template = None
            eos_token_id = 0
            def encode(self, text):
                return [100 + (ord(ch) % 900) for ch in text]
            def decode(self, ids):
                return " ".join(map(str, ids))
        tok = _Tok()

    def chat(text):
        if not getattr(tok, "chat_template", None):  # 只有头的缩小版（假后端）没有聊天模板，分词器也可能是空的
            return tok.encode(text) or [100 + (ord(ch) % 900) for ch in text]
        enc = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False)
        return list(enc["input_ids"]) if not isinstance(enc, list) else enc

    gen_path = model / "generation_config.json"
    gen = json.loads(gen_path.read_text()) if gen_path.exists() else {"eos_token_id": tok.eos_token_id}
    eos = gen["eos_token_id"] if isinstance(gen["eos_token_id"], list) else [gen["eos_token_id"]]
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    evidence = out.parent / f"{out.stem}.evidence"
    engine_cfg = {"max_num_seqs": args.max_num_seqs, "enable_prefix_caching": False,
                  "max_model_len": args.max_model_len, "language_model_only": True}
    if args.max_num_batched_tokens:
        engine_cfg["max_num_batched_tokens"] = args.max_num_batched_tokens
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
    print("drive_D extra:", extra, "device:", device.backend, flush=True)
    rec = {"model": str(model), "args": vars(args), "extra": {k: str(v) for k, v in extra.items()}, "ok": False,
           "ttft": [], "batches": [], "error": None}

    def save():
        out.write_text(json.dumps(rec, ensure_ascii=False, indent=1))

    engine = None
    t0 = time.monotonic()
    n = [0]

    def run(prompts, max_tokens, ignore_eos=False):
        """几条一起提交、步进到都完：回（各条的（token，首 token 的时刻）、每步（墙钟秒，这一步在解码的条数，排进来的预填数））。"""
        ids, first, toks, steps = [], {}, {}, []
        start = time.monotonic()
        mode = os.environ.get("P_SUBMIT", "paused")
        batch = []
        for prompt in prompts:
            rid = f"r{n[0]}"; n[0] += 1
            sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=ignore_eos,
                                stop_token_ids=None if ignore_eos else eos)
            batch.append((rid, {"prompt_token_ids": prompt}, sp))
            ids.append(rid)
        pre_steps = []
        if mode == "racy":
            for item in batch:
                engine.add_request(*item)
        elif mode == "stagger" and len(batch) > 1:
            driver.add_paused(engine, batch[:1])
            while True:  # 第 0 条单独预填完一步，再放其余的
                t = time.monotonic(); outs = engine.step()
                for o in outs:
                    toks[o.request_id] = [int(x) for x in o.outputs[0].token_ids]
                    if toks[o.request_id] and o.request_id not in first:
                        first[o.request_id] = time.monotonic() - start
                pre_steps.append((round(time.monotonic() - t, 4), 0, len(outs)))
                if outs:
                    break
            driver.add_paused(engine, batch[1:])
        else:
            _ids, awake = driver.add_paused(engine, batch)
            assert awake, "恢复调度没成"
        done = set()
        while len(done) < len(ids):
            t = time.monotonic()
            outs = engine.step()
            dt = time.monotonic() - t
            decoding = 0
            for o in outs:
                got = len(o.outputs[0].token_ids)
                if got and o.request_id not in first:
                    first[o.request_id] = time.monotonic() - start
                elif got:
                    decoding += 1
                toks[o.request_id] = [int(x) for x in o.outputs[0].token_ids]
                if o.finished:
                    done.add(o.request_id)
            steps.append((round(dt, 4), decoding, len(outs)))
            if len(steps) > 20000:
                raise RuntimeError("步数超了")
        return [(toks.get(r, []), first.get(r)) for r in ids], pre_steps + steps

    try:
        if os.environ.get("PROBE_DUMMY"):
            extra["engine_args"] = {"load_format": "dummy"}  # 只有头的缩小版（假后端）
        engine = driver.make_engine(model, "mm", plan, evidence, args.pool_mib, {"allow_pending": True}, device=device, **extra)
        rec["engine_up_s"] = round(time.monotonic() - t0, 1)
        cfg = engine.vllm_config.cache_config
        rec["block_size"] = int(cfg.block_size)
        rec["kv_cache_size_tokens"] = getattr(cfg, "kv_cache_size_tokens", None)
        rec["kv_cache_max_concurrency"] = getattr(cfg, "kv_cache_max_concurrency", None)
        rec["mamba_page_size_padded"] = getattr(cfg, "mamba_page_size_padded", None)
        print(f"[D] engine_up {rec['engine_up_s']} s block {rec['block_size']} kv_tokens {rec['kv_cache_size_tokens']} "
              f"concurrency {rec['kv_cache_max_concurrency']} rss_peak {watch.peak >> 20} MiB", flush=True)
        save()
        # 1 短提示的 TTFT（逐条）
        for i in range(args.short):
            text = PROMPTS[i % len(PROMPTS)]
            (res, steps) = run([chat(text)], args.short_tokens, ignore_eos=True)
            (tokens, ttft), = res
            dec = [s for s in steps if s[1] == 1][1:]  # 只数在解码的步，去掉第一个（预填那一步本来就不在里面）
            dec_t = sum(s[0] for s in dec)
            # 旧口径（集成轮 drive_integ.py）：steps[1:] 全算，第 2 条起 steps[0] 是空步、steps[1] 是预填，被当成解码步算进去了
            old = steps[1:]
            old_t = sum(s[0] for s in old)
            r = {"kind": "short", "prompt": text, "prompt_tokens": len(chat(text)), "ttft_s": round(ttft, 3),
                 "decode_tok_per_s": round(len(dec) / dec_t, 3) if dec_t else None, "decode_steps": len(dec),
                 "old_metric_tok_per_s": round(len(old) / old_t, 3) if old_t else None,
                 "text": tok.decode(tokens), "token_ids": tokens, "steps": steps}
            rec["ttft"].append(r); save()
            print(f"[D] short ttft {r['ttft_s']} s ({r['prompt_tokens']} tok) decode {r['decode_tok_per_s']} tok/s | {r['text']!r}", flush=True)
        # 2 长提示（分块预填），大海捞针
        for want in [int(x) for x in args.long.split(",") if x]:
            unit = tok.encode(FILLER) or list(range(200, 264))  # 假后端的空分词器
            body = []
            while len(body) < want:
                body.extend(unit)
            body = body[: max(want - 64, 0)]
            text = NEEDLE + tok.decode(body) + QUESTION
            prompt = chat(text)
            (res, steps) = run([prompt], 12)
            (tokens, ttft), = res
            r = {"kind": "long", "prompt_tokens": len(prompt), "ttft_s": round(ttft, 3), "text": tok.decode(tokens),
                 "found": "739152" in tok.decode(tokens), "prefill_steps": [s for s in steps if s[1] == 0][:64], "steps": len(steps)}
            rec["ttft"].append(r); save()
            print(f"[D] long {r['prompt_tokens']} tok ttft {r['ttft_s']} s found={r['found']} | {r['text']!r}", flush=True)
        # 3 批量解码：B 条一起，ignore_eos，量全部在解码的那些步
        for b in [int(x) for x in args.batches.split(",") if x]:
            prompts = [chat(f"{PROMPTS[i % len(PROMPTS)]}（第 {i} 条）") for i in range(b)]
            res, steps = run(prompts, args.decode_tokens, ignore_eos=True)
            full = [s for s in steps if s[1] == b][1:]  # 去掉第一个全在解码的步
            wall = sum(s[0] for s in full)
            r = {"batch": b, "submit": os.environ.get("P_SUBMIT", "paused"),
                 "first_step_outputs": next((s[2] for s in steps if s[2]), 0), "steps_all_decoding": len(full), "step_ms_median": round(sorted(s[0] for s in full)[len(full) // 2] * 1e3, 1) if full else None,
                 "tok_per_s": round(b * len(full) / wall, 3) if wall else None, "steps": steps,
                 "texts": [tok.decode(t[:16]) for t, _ in res[:4]], "token_ids": [t for t, _ in res]}
            rec["batches"].append(r); save()
            print(f"[D] batch {b}: {r['tok_per_s']} tok/s total, step median {r['step_ms_median']} ms over {len(full)} steps | {r['texts'][:2]!r}", flush=True)
        rec["ok"] = True
    except BaseException as error:  # noqa: BLE001
        rec["error"] = {"type": type(error).__name__, "message": str(error)[:3000], "tb": traceback.format_exc().splitlines()[-25:]}
        print("[D] FAILED", rec["error"]["type"], rec["error"]["message"][:800], flush=True)
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    rec["rss_peak"] = watch.peak
    save()
    if engine is not None:
        try:
            engine.engine_core.shutdown()
        except Exception:  # noqa: BLE001
            pass
    watch.stop.set()
    rec["anon_peak"] = watch.anon
    save()
    print(f"[D] done ok={rec['ok']} rss_peak {watch.peak >> 20} MiB anon_peak {watch.anon >> 20} MiB", flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
