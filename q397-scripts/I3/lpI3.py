"""I3（整模型导出、只取几层；由 J 路 lpJ.py 加 --layers）。J 路：多张图（各批档位）出层程序。lpG.py（出包）+ lpG2.py（门禁、放行规矩同 G）推广到 --graphs。
同内容（ABI 记录与两核 ELF 字节）的包跨图、跨层只过一次门禁，结论共用。
python lpJ.py <录图> <工作根> <输出目录> [--graphs 1,2,3,4,5] [--chips 0,8,14] [--jobs 2] [--build-only]"""
import argparse, collections, json, pathlib, re, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "dopekern/tools/layerprog"))
from lp import fullset, k10, lpgates, setdir, trace

STUCK = re.compile(r"从第 (\d+) 个作业起，连单独一个作业的程序也不收")


def build_part(run, gi, L, work, chip, s, part):
    """段里 [起, 止) 那几次发射出一份包（工作目录 c<芯粒>s<段>p<起>-<止>）；同 fullset._build 回结果。"""
    here = work / f"g{gi}" / f"L{L}" / f"c{chip}s{s}p{part[0]}-{part[1]}"
    r = {"graph": gi, "layer": L, "chip": chip, "segment": s, "part": list(part), "bundle": str(here / "bundle"),
         "work": str(here / "work"), "key": None, "why": None}
    if (here / "bundle" / "MANIFEST.json").is_file():
        r["key"] = fullset.content_key(here / "bundle")
        return r
    try:
        k10.build(run, L, here / "work", here / "bundle", graph_id=gi, naming="content", chip=chip, segment=s, part=tuple(part))
        r["key"] = fullset.content_key(here / "bundle")
    except Exception as e:  # noqa: BLE001
        r["why"] = f"出包：{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
    return r


def split_one(run, r, work, minimum):
    return split_stuck(run, trace.load(run), r, work, minimum)


def split_stuck(run, tr, r, work, minimum):
    """整段出不了包、原因是某个作业单独也编不出：它前后各取一部分再出（递归），它自己照原样发射。回出成的与出不成的部分。"""
    out = []
    launches_all, _ = k10.select(tr.graphs[r["graph"]], r["layer"], r["chip"], r["segment"])
    todo = [((0, len(launches_all)), r)]
    while todo:
        (lo, hi), res = todo.pop(0)
        m = STUCK.search(res["why"] or "")
        if res["key"] or not m:
            if (lo, hi) != (0, len(launches_all)):
                out.append(res)
            continue
        units = k10.units_of(launches_all[lo:hi])
        bad = lo + units[int(m.group(1))][0]
        for a, b in ((lo, bad), (bad + 1, hi)):
            if b - a >= minimum:
                todo.append(((a, b), build_part(run, r["graph"], r["layer"], work, r["chip"], r["segment"], (a, b))))
    return out


def sync_more_only(fails):
    for f in fails:
        m = re.search(r"两核同步类指令的道数 (\{.*?\}) 不是原 kernel 的加上每次调用一道屏障 (\{.*?\})", f)
        if not m:
            return False
        got, want = (eval(x) for x in m.groups())  # noqa: S307 —— 自己的门禁输出
        for k, w in want.items():
            g = got.get(k, [0, 0])
            if any(gi < wi for gi, wi in zip(g, w)):
                return False
    return True


def gate_one(run, rep):
    t0 = time.time()
    cached = pathlib.Path(rep["work"]) / "gates.json"
    try:
        res = json.loads(cached.read_text()) if cached.is_file() else lpgates.run_all(run, pathlib.Path(rep["bundle"]), pathlib.Path(rep["work"]))
    except Exception as e:  # noqa: BLE001
        res = {"verdict": "ERROR", "fails": [repr(e)]}
    ok3 = all(res.get(k, {}).get("ok") for k in ("ref", "elf", "mutate"))
    audit = res.get("audit", {})
    ok = bool(ok3 and (audit.get("ok") or sync_more_only(audit.get("fails", []))))
    detail = {k: ("ok" if res.get(k, {}).get("ok") else "FAIL") for k in ("ref", "elf", "audit", "mutate", "guard")}
    return ok, detail, [str(f) for f in res.get("fails", [])], round(time.time() - t0)


def tag(r):
    return f"p{r['part'][0]}-{r['part'][1]}" if r.get("part") else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path); ap.add_argument("work", type=pathlib.Path); ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--graphs", default=None); ap.add_argument("--chips", default="0,8,14"); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--min", type=int, default=2); ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--last-graphs", default=None, help="最后一层（末层 norm + 词表头，参考执行器上很慢）只出这几张图的；缺省都出")
    ap.add_argument("--split", action="store_true", help="整段出不了包时绕开那个编不出的作业、前后分开出")
    ap.add_argument("--layers", default=None, help="只出这几层（逗号分隔，负数从末尾数；整模型导出时各层同构，取有代表性的几层）；缺省全出")
    a = ap.parse_args()
    run, work = a.run.resolve(), a.work.resolve()
    tr = trace.load(run)
    graphs = sorted(tr.graphs) if a.graphs is None else [int(x) for x in a.graphs.split(",")]
    tasks, cached = [], []
    for gi in graphs:
        g = tr.graphs[gi]
        nl = len(g.layers())
        want = None if a.layers is None else {(int(x) + nl) % nl if int(x) < 0 else int(x) for x in a.layers.split(",")}
        for L in range(nl):
            if want is not None and L not in want:
                continue
            if a.last_graphs is not None and L == nl - 1 and gi not in {int(x) for x in a.last_graphs.split(",")}:
                continue
            for chip in map(int, a.chips.split(",")):
                for s, seg in enumerate(g.view(chip).segments(L)):
                    if len(seg) < a.min:
                        continue
                    here = work / f"g{gi}" / f"L{L}" / f"c{chip}s{s}"
                    if (here / "why.txt").is_file() and not (here / "bundle" / "MANIFEST.json").is_file():
                        cached.append({"graph": gi, "layer": L, "chip": chip, "segment": s, "bundle": str(here / "bundle"),
                                       "work": str(here / "work"), "key": None, "why": (here / "why.txt").read_text()})
                    elif (here / "bundle" / "MANIFEST.json").is_file():
                        cached.append({"graph": gi, "layer": L, "chip": chip, "segment": s, "bundle": str(here / "bundle"),
                                       "work": str(here / "work"), "key": fullset.content_key(here / "bundle"), "why": None})
                    else:
                        tasks.append((run, gi, L, work, chip, s))
    print(f"图 {graphs}：{len(tasks)} 份要出、{len(cached)} 份已有", flush=True)
    t0 = time.time()
    built = cached + (list(fullset._map(fullset._build, tasks, a.jobs, "process")) if tasks else [])
    for r in built:  # 出不了包的整段记下原因，下一遍不再出
        if not r["key"] and not r.get("part"):
            (pathlib.Path(r["work"]).parent / "why.txt").write_text(r["why"])
    if a.split:
        stuck = [(run, r, work, a.min) for r in built if not r["key"] and STUCK.search(r["why"] or "")]
        extra = [x for xs in (fullset._map(split_one, stuck, a.jobs, "process") if stuck else []) for x in xs]
        print(f"拆段补出 {len(extra)} 份（其中出成 {sum(bool(x['key']) for x in extra)}）", flush=True)
        built += extra
    built.sort(key=lambda r: (r["graph"], r["layer"], r["chip"], r["segment"], (r.get("part") or [-1])[0]))
    for r in built:
        print(f"包 g{r['graph']} L{r['layer']} c{r['chip']}s{r['segment']}{tag(r)}：{'ok ' + r['key'][:12] if r['key'] else r['why']}", flush=True)
    print(f"出包用时 {time.time()-t0:.0f} s", flush=True)
    if a.build_only:
        return
    groups = collections.OrderedDict()
    for r in built:
        if r["key"]:
            groups.setdefault(r["key"], []).append(r)
    reps = [rs[0] for rs in groups.values()]
    t0 = time.time()
    res = list(fullset._map(gate_one, [(run, r) for r in reps], a.jobs, "process"))
    verdict = {}
    for rep, (ok, detail, fails, sec) in zip(reps, res):
        verdict[rep["key"]] = (ok, detail, fails)
        print(f"门禁 g{rep['graph']} L{rep['layer']} c{rep['chip']}s{rep['segment']}{tag(rep)} {rep['key'][:12]}：{'放行' if ok else '不放行'} {detail}（{sec} s）", flush=True)
        if not ok:
            for f in fails[:3]:
                print("   ", f[:300], flush=True)
    print(f"门禁用时 {time.time()-t0:.0f} s", flush=True)
    pairs, skipped = [], []
    for key, rs in groups.items():
        ok, detail, fails = verdict[key]
        rep = rs[0]
        for r in rs:
            if not ok:
                skipped.append({"graph": r["graph"], "layer": r["layer"], "chip": r["chip"], "segment": r["segment"],
                                "why": "门禁不过：" + "；".join(f[:200] for f in fails[:2])})
                continue
            pairs.append((r["bundle"], r["work"], {"verdict": "PASS", "extra": {
                "gates_key": key, "gates_from": f"g{rep['graph']}L{rep['layer']}c{rep['chip']}s{rep['segment']}{tag(rep)}", "gates_detail": detail,
                "gates_policy": "G：ref/elf/mutate 过，审计只许同步道数多，守卫留给板上"}}))
    for r in built:
        if not r["key"]:
            skipped.append({"graph": r["graph"], "layer": r["layer"], "chip": r["chip"], "segment": r["segment"], "why": r["why"]})
    (work / "lpJ-result.json").write_text(json.dumps({"pairs": [list(map(str, p[:2])) for p in pairs], "skipped": skipped}, ensure_ascii=False, indent=1))
    by = collections.Counter(p[2]["extra"]["gates_from"].split("L")[0] for p in pairs)
    print("放行份数（按代表图）：", dict(by), "；没进：", len(skipped), flush=True)
    if pairs:
        setdir.write(run, pairs, a.out, skipped=skipped)
        print(f"写成 {a.out}：{len(pairs)} 份", flush=True)


if __name__ == "__main__":
    main()
