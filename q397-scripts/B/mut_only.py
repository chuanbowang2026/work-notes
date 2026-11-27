"""B 路：只跑名字带给定前缀的变异（线性族），其余同 tools/gates/run.py 的 mutate 那一段。用法：mut_only.py <前缀,…> <输出目录>"""
import os, sys, pathlib
ROOT = pathlib.Path("/tmp/q397/tc/dopekern-B")
sys.path[:0] = [str(ROOT / "tools/gates"), str(ROOT / "tools/gates/elfexec"), str(ROOT / "python"), str(ROOT / "tools/build")]
import run as R  # noqa: E402  tools/gates/run.py：取它导入的那几个模块
import importlib


def main():
    prefixes = tuple(sys.argv[1].split(","))
    mod = importlib.import_module("dopekern.refs.linear")
    mod.MUTANTS[:] = [m for m in mod.MUTANTS if m.name.startswith(prefixes)]
    print("变异：", [m.name for m in mod.MUTANTS], flush=True)
    env = dict(os.environ)
    lock = R.toolchain.read_lock(ROOT / "toolchain.lock")
    cvx, docc, core = (R.toolchain.resolve(lock, n, env) for n in ("cvx", "docc", "core"))
    res = R.mutate.run_family(ROOT, "linear", cvx=cvx, docc=docc, core=core, work=pathlib.Path(sys.argv[2]), env=env, seed=0, timeout=3600, jobs=4)
    for m in res["mutants"]:
        print(m["name"], m["status"], m.get("by"))
    print("control", res["control"])


if __name__ == "__main__":
    main()
