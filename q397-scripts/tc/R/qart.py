"""R 路探针（不进仓）：用现编的 moe 族 cvxo 只出给定的几件（声明照旧出件目录里的 abi.txt），拼成一个小出件目录给 icount.py 用。

    python qart.py <旧出件目录> <cvxo> <输出目录> 件名...
"""
import json
import os
import pathlib
import shutil
import sys

TREE = pathlib.Path(os.environ["DK_TREE"])
sys.path.insert(0, str(TREE / "python"))
from dopekern import abi, build, catalog  # noqa: E402

old, cvxo, out = (pathlib.Path(p) for p in sys.argv[1:4])
names = sys.argv[4:]
docc = pathlib.Path(os.environ["DOPEKERN_DOCC"])
(out / "moe").mkdir(parents=True, exist_ok=True)
shutil.copy(cvxo, out / "moe" / "dopekern_kernels_moe.cvxo")
man = {"families": {"moe": {"cvxo": "moe/dopekern_kernels_moe.cvxo"}}, "kernels": []}
for n in names:
    spec = catalog.spec_from_record(abi.parse_record((old / "moe" / n / "abi.txt").read_text()), family="moe")
    r = build.compile_kernel(docc, out / "moe" / "dopekern_kernels_moe.cvxo", spec, out / "moe" / n)
    print(n, "problems", r.problems, "elf", r.elf_bytes)
    man["kernels"].append({"name": n, "family": "moe"})
(out / "manifest.json").write_text(json.dumps(man))
