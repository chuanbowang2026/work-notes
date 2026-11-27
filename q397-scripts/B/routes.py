import sys, json, collections, pathlib
sys.path.insert(0, "/Users/tremblewang/Code/work/vllm/.q397/tc/dopekern-B/tools/gates/elfexec")
import dtrace
d = pathlib.Path(sys.argv[1]); words = [int(x, 0) for x in sys.argv[2].split(",")]
kabi = json.loads((d / "kabi.json").read_text())
for core in (0,):
    rows = dtrace.trace(d, int(kabi["kernel_id"], 16), words, core, docc=pathlib.Path("/Users/tremblewang/Code/work/vllm/.q397/tc/docc-check/target/release/docc"))
    c = collections.Counter(r[1] for r in rows)
    print(d.name, "core", core, len(rows), dict(c.most_common()))
