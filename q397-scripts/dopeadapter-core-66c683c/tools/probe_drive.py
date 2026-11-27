#!/usr/bin/env python3
"""探针驱动脚本：一个探针一个进程，在设备上按 probe.txt 的 launches 逐次发射，读回落盘，末行是判定行。

kabi 之后参数经寄存器给 kernel，
产物包里没有烘进的地址，标量实参与 grid 是每次发射的实参。
用法（窗口里用窗口 venv 的解释器；产物包是构建脚本产出的 `<根>/<探针 id>`，本脚本只读它）::

    python tools/probe_drive.py <产物包目录> --backend fake|dort --out <证据目录> [--journal <目录>] \\
        [--board <板号> --board-lock <板锁>] [--wait-s 30] [--allow-unknown-drt]

`--backend dort` 时 `--board`、`--board-lock` 必给（没有缺省）；`fake` 不许给。

产物包（目录名等于探针 id）里有：

- `probe.txt`：说明（`probe_desc.py`）；`source` 指名的黄金源文件（`.cvx`、`.cvxo` 或 MLIR）；
- `ccu0.elf`、`ccu1.elf`：`docc elf kabi` 对那份源文件编出的两核 ELF；`kabi.json`：
  同一次编译的说明（一行 JSON，键序 version、kernel、kernel_id、words、launch，
  格式与核对见 `kabi_bundle.py`）；
- `abi.txt`：ABI 记录 v2（门面 `eager.AbiRecord` 拼的）；
- `build.txt`：一行一条「键 值…」：`probe <id>`、`docc ok｜rejected <原因>`（只认 ok）、
  `elf_fnv1a64 <h0> <h1>`，加每块缓冲一行 `alloc <缓冲名> <字节数>`（没有地址：地址是运行期的实参）。
  标量实参的值不在这里，在 probe.txt 的 launches 行里（判卷读同一份）；旧格式（alloc 带地址、bind、
  pool_base、calt、scalar 行）的产物包不跑。

核心只读它，不依赖构建脚本、不 import 接入仓。入口是 `window_kit.run(main)`：作业级故障判 FAIL job_fault，
设备级故障判 FAIL device_fault+needs_recovery，没接住的异常判 BLOCKED script_error，判定行永远是最后一行：
扩展没编出来（门面导入不了）也是 BLOCKED script_error，连 dopeadapter 都导入不了（窗口 venv 没装好）
就手写一行 BLOCKED precondition，退出码都是 2，不是 Python 默认的 1。证据写不下来（盘满、目录没了）
判 BLOCKED evidence_incomplete：没有证据就没有判，驱动在那一步停下、不再碰设备。开设备（`eager.open`）
抛异常，什么证据也不写（证据目录空着），判定行照 `window_kit.classify` 归类；开成了就先写证据头
meta.txt（设备报的状态与版本字），再过 `window_kit.check_open`（`status()` 不是 Success、
版本字不在已知集就 BLOCKED，一个命令都不发）：头已经在盘上，独立判卷读它得出同一个类。

流程，任何一步不过就停（BLOCKED precondition）。第 1 步停下时设备没碰过；开了设备之后（第 2 步起）
停下时没发射任何命令，但开设备本身不是只读的，不能说没碰过：

1. 读产物包并核它自己：
   - `kabi_bundle.load_bundle` 把 ELF、记录 v2、kabi.json 互相核一遍（版本、kernel_id、字表、发射字、
     至多 70 个字、两个 ELF 的哈希）；构造 `KernelImage` 时门面再核两核 note 与记录对得上；
   - build.txt 除 alloc 外每个键只许一行（写两遍就是自相矛盾），`docc` 一行只认 ok；探针 id、alloc（名字、
     字节数、次序）与 probe.txt 的 layout 对得上；build.txt 记的哈希与 ELF 文件的一致；
   - abi.txt 的实参与 probe.txt 的 args 对得上；`expansion`、`launch_words`、`strides` 与记录一致；
     各指针的 access 与 extent 与 probe.txt 的布局一致（in 是 r、out 是 w、inout 是 rw，
     extent 是缓冲声明的字节数，写成常数表达式）；
   - 每次发射的 `scalars` 给全 args 里每个整数标量一次（不缺不多不重）；
   - `--out` 要是新目录或空目录，不覆盖证据。
2. 先打日志首行（窗口工具存的标准输出就是这一关的日志）：探针 id、后端（dort 带板号与板锁）、
   一次发射最多等多久、两份 ELF 的哈希；再开设备（`eager.open`，参数直接给，不读 `TORCH_DOPE_*`
   之类的环境变量，只设 `DOPE_EAGER=1`）；**放行 pending 的开关在这里给，是设备级的**
   （`allow_pending=True`）：能力表里还没有一行 verified，探针用到的构造都是 pending，发射靠它放行，
   每次发射不再各自带。设备层的发射日志落在 `<--out>/journal`（`--journal` 可改，要是新目录）。
   `eager.open` 抛异常就此收场：不写证据头，判定行照 `window_kit` 的归类（窗口闸没开、板锁被占、
   开设备失败各有各的类）。
3. 开成了：先写证据头 meta.txt（设备报的状态与版本字，`launch_delta`、`launch_issued` 写 0，
   另记设备层 `info()` 报的 `allow_pending`、`kernel_id`、`kabi_info`），
   再过 `window_kit.check_open`：`status()` 不是 Success、版本字不在已知集（没给 `--allow-unknown-drt`），
   在头写好之后停；设备层报的 `allow_pending` 不是开着也停（BLOCKED precondition：没有它发射会被守卫拒）；
   给了 `--allow-unknown-drt` 放行不认识的版本字，往下之前打 `window_kit.unknown_drt_warning`
   那一行警告（与整模型的直跑、N1、G2 的驱动同一行）。
4. 按 build.txt 记的次序做同一串 `alloc`（地址不在记录里：kabi 下同一份镜像配任意缓冲）。
5. 按 probe.txt 的种子生成输入，**先落盘**（`<缓冲>.in`，同时写进 `--out` 与日志目录；
   out 与 sentinel 缓冲上传 `sentinels` 声明的填充字节），再上传。
6. 按 `launches` 逐次 `launch(..., grid=…, csr=…)`（指针取各缓冲的起址，标量取这一行 `scalars` 给的值）。
   第 2 发起，每次发射之前把每块缓冲恢复成第一发之前上传的样子：发射互不依赖、每次都从最初的输入算起，
   输出若链着变，一发什么也没写的 kernel 就藏在上一发的输出后面；哨兵若不恢复，
   一次被改之后的每一发读回来都是被改的，就分不出是哪一发改的。每发：发射之前先覆写 meta.txt
   记下这一发发出去了，发射一返回就再覆写（记下设备层数到的成功发射），再读回 out、inout、
   sentinel 缓冲各一份，写 `<缓冲>.out.<NN>`（NN 从 01 起）。出了拒绝或故障就停，不重试、不自己复位，
   meta.txt 记下停在哪。
7. 末行判定：证据交给判卷库 `probe_judge.judge`，必过清单是窗口的那一份（backend、evidence、launches、
   inputs；说明里 `in_window_judge = yes` 的探针另加数值项，不对判 FAIL numeric_mismatch）。
   别的探针数值不对不是故障，窗外再判读。假后端的 PASS 写 `dry_run`，不是窗口的 PASS。

meta.txt（判卷读，格式见 probe_judge.py）：probe、backend、drt_version、status、launch_delta、elf_hash，
外加 launch_issued 与上面第 3 步那几个记录用的键。`launch_delta` 是设备层数到的成功发射
（`stats()["launches"]` 的增量），`launch_issued` 是驱动发出去的次数（含出了事的那一发）；
末发卡板时判卷的 `--partial` 两种口径都收，靠它读出前面完成的发射。盘上的不变量：
launch_delta 不少于已写全输出的发射数、launch_issued 不少于 launch_delta（进程恰在输出写全之后被杀，
也读得出这一发：meta 在读回之前就已经记下它完成了）。meta.txt 与每个证据文件都是先写同目录的临时文件、
fsync、再改名：被杀在半截，不会留下一个短的正式文件。

`--backend dort` 走设备层的 dort 后端（只在 Linux 上有；macOS 上 `eager.open("dort")` 一律
`backend_unavailable`，绝不退到 fake）：板号、板锁、日志目录、等待时限都直接给门面。
门面在碰设备之前依次核参数、窗口闸（环境变量 DOPEADAPTER_BOARD_WINDOW 恰为 yes，由窗口工具给，
驱动自己绝不设；没开是 `backend_unavailable`，补充以 `confirmation_missing` 开头，
判 BLOCKED precondition）、板锁（被占着最多等 10 秒，`board_lock_unavailable` 判 BLOCKED env_blocked）；
这些拒绝都发生在设备被碰之前。假后端臂要测试钩子（`_fake_register` 等，正式的轮子不带），没有就停。

测试用的两个钩子（只在测试里给）：`main(argv, after_open=…, before_close=…)`。前者在开设备之后、
过版本闸之前调（注入故障、换版本字、换参考闭包），后者在关设备之前调（读 `_fake_touched()`）。
"""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 直接 `python tools/probe_drive.py` 跑时脚本所在目录就在 sys.path 上，`python3 -I` 或被别的脚本 import 时
# 不一定：补上同一个（只加这一个目录，不加当前目录），兄弟文件才找得到。
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kabi_bundle  # noqa: E402
import kabi_journal  # noqa: E402
import probe_desc  # noqa: E402
import probe_judge  # noqa: E402
import probe_refs  # noqa: E402

try:
    from dopeadapter import window_kit  # 纯 Python，不要扩展
except ImportError as error:
    # 窗口 venv 没装好：判定行照样要有，退出码 2（不是 Python 默认的 1，会被读成 FAIL）
    if __name__ != "__main__":
        raise
    note = f"导入不了 dopeadapter（{error}）：窗口 venv 没装好"
    print(f"# 判定：BLOCKED（precondition {note}），退出码 2", flush=True)
    sys.exit(2)

#: 窗口里每个探针关的必过清单（与窗口计划里判卷命令的 --require 同一份）；对照关的数值项由说明自己加。
GATE_REQUIRE = ("backend", "evidence", "launches", "inputs")
VERDICTS = {0: "PASS", 1: "FAIL", 2: "BLOCKED"}
#: 缓冲的角色登记进 abi.txt 的 access：与构建脚本写记录时用的是同一张表。
ACCESS_OF_ROLE = {"in": "r", "out": "w", "inout": "rw"}
Outcome = tuple[str, str, str]


class Refusal(Exception):
    """还没碰设备就知道不能跑：产物包不合格、证据目录不是新的。消息就是判定行的补充。"""


class EvidenceError(Exception):
    """证据写不下来（盘满、目录没了）：没有证据就没有判，判 BLOCKED evidence_incomplete。消息就是补充。"""


@dataclass(frozen=True)
class AbiArg:
    """abi.txt 的一条 arg 行：指针带 access 与 extent（范围表达式的文本），标量只有名字与种类。

    标量的值在 probe.txt 的 launches 行里（每次发射各给一份）。
    """

    kind: str
    name: str
    access: str | None = None
    extent: str | None = None


@dataclass(frozen=True)
class Bundle:
    """读进内存、核过自己的产物包。"""

    desc: probe_desc.ProbeDesc
    image: Any  # eager.KernelImage：记录解析过、两份 ELF 的哈希与记录里的核过、note 与记录对得上
    elfs: tuple[bytes, bytes]
    elf_hashes: tuple[int, int]
    allocs: tuple[tuple[str, int], ...]  # （缓冲名，字节数），次序就是 alloc 的次序
    args: tuple[AbiArg, ...]
    record: kabi_bundle.Bundle  # ELF、记录 v2、kabi.json 互相核过的那一份


def _number(token: str, what: str) -> int:
    try:
        return int(token, 0)
    except ValueError:
        raise Refusal(f"{what} 不是整数：{token!r}") from None


#: build.txt 里可以重复的键：一个缓冲一行 alloc；别的键每个只许写一行。
REPEATABLE_KEYS = ("alloc",)
#: 旧格式才有的键：形态 A（地址烘进 ELF）有 bind、pool_base，标量值旧版写在 scalar 行，旧版的编译结论写在
# calt 行。
#: kabi 的产物包不是这样：见到就拒，不让过期的产物包悄悄跑。
LEGACY_KEYS = {
    "bind": "那是形态 A（地址烘进 ELF）的产物包格式，kabi 的产物包不烘地址",
    "pool_base": "那是形态 A（地址烘进 ELF）的产物包格式，kabi 的产物包不烘地址",
    "calt": "编译结论的那一行现在叫 docc（`docc ok` 或 `docc rejected <原因>`）",
    "scalar": "标量实参的值现在写在 probe.txt 的 launches 行里（`scalars <名>=<值>`），判卷读同一份",
}


def _parse_build(text: str) -> dict[str, Any]:
    """build.txt：一行一条「键 值…」，`#` 开头是注释。只取驱动要核的几样。

    除 alloc 外，同一个键写两遍（哪怕两行一模一样）就是自相矛盾：不挑一行信（比如 `docc rejected` 与 `docc ok`
    并存不能当 ok 放行），抛 Refusal 点名是哪个键。旧格式的键（见 LEGACY_KEYS，alloc 行带地址也算）抛
    Refusal。
    """
    found: dict[str, Any] = {"allocs": []}
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        first = line.split(None, 1)[0]  # 按任意空白取键：制表符隔开的那一行也算它那个键
        if first in LEGACY_KEYS:
            raise Refusal(f"build.txt 里有 {first} 一行：{LEGACY_KEYS[first]}；要重新构建")
        if first not in REPEATABLE_KEYS and first in seen:
            raise Refusal(f"build.txt 的 {first} 写了两遍：产物包自相矛盾")
        seen.add(first)
        key, _, rest = line.partition(" ")
        parts = rest.split()
        if key == "alloc" and len(parts) == 3:
            raise Refusal(
                f"build.txt 的 alloc {parts[0]} 带了地址：那是形态 A 的格式，"
                "kabi 的 alloc 只有「缓冲名 字节数」"
            )
        if key == "alloc" and len(parts) == 2:
            found["allocs"].append((parts[0], _number(parts[1], "alloc 的字节数")))
        elif key == "probe" and len(parts) == 1:
            found["probe"] = parts[0]
        elif key == "docc" and parts:
            found["docc"] = (parts[0], rest.partition(" ")[2].strip())
        elif key == "elf_fnv1a64" and len(parts) == 2:
            found["hashes"] = (_number("0x" + parts[0], "哈希"), _number("0x" + parts[1], "哈希"))
    return found


def _parse_abi(text: str) -> tuple[AbiArg, ...]:
    """abi.txt（kabi 的记录 v2）里的 arg 行；别的行归门面核，这里不管。"""
    args: list[AbiArg] = []
    for raw in text.splitlines():
        parts = raw.split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "arg" and len(parts) >= 4:
            kind, name = parts[2], parts[3]
            if kind == "ptr":
                if len(parts) < 6:
                    raise Refusal(f"abi.txt 里指针实参 {name} 的 arg 行写得不全（要有访问方式与范围表达式）")
                extent = raw.split(None, 5)[5].strip()
                args.append(AbiArg(kind, name, access=parts[4], extent=extent))
            elif kind in ("i32", "u32", "i64", "f32"):
                args.append(AbiArg(kind, name))
            else:
                raise Refusal(f"abi.txt 里实参 {name} 的种类 {kind!r} 不认识")
    return tuple(args)


def _check_launch_scalars(desc: probe_desc.ProbeDesc, args: tuple[AbiArg, ...]) -> None:
    """每次发射的 `scalars` 给全记录里每个整数标量一次：不缺、不多、不重（重与多在说明解析时已拒）。"""
    wanted = {arg.name for arg in args if arg.kind != "ptr"}
    for k, launch in enumerate(desc.launches, 1):
        given = {name for name, _ in launch.scalars}
        if given != wanted:
            lacking, extra = sorted(wanted - given), sorted(given - wanted)
            raise Refusal(
                f"probe.txt 的第 {k} 次发射的 scalars 与记录里的标量实参对不上：缺 {lacking}，多 {extra}"
            )


def _check_record_matches_desc(desc: probe_desc.ProbeDesc, record: kabi_bundle.Bundle) -> None:
    """说明里的 expansion、launch_words、strides 要与记录一致。

    记录与 ELF 的 note、kabi.json 对得上，由 kabi_bundle 与门面核过。
    """
    if desc.expansion != record.expansion:
        raise Refusal(f"probe.txt 的 expansion 是 {desc.expansion}，abi.txt 里是 {record.expansion}")
    if tuple(desc.launch_words) != record.launch_roles:
        raise Refusal(
            f"probe.txt 的 launch_words {list(desc.launch_words)} 与 abi.txt 的 launch 行 "
            f"{list(record.launch_roles)} 不一致"
        )
    declared = {stride.name: stride.element_bytes for stride in desc.strides}
    recorded = {arg["name"]: tuple(arg["strides"]) for arg in record.args if arg["strides"]}
    if declared != recorded:
        raise Refusal(f"probe.txt 的 strides {declared} 与 abi.txt 里 arg 行的 stride 尾项 {recorded} 不一致")


def _facade() -> Any:
    """门面 dopeadapter.eager（要编好的扩展）：用到时才导入。

    扩展没编出来或加载不了，ImportError 在 `window_kit.run` 里归成 BLOCKED script_error，
    判定行照样是最后一行。
    """
    from dopeadapter import eager

    return eager


def _read_file(directory: Path, name: str) -> bytes:
    try:
        return (directory / name).read_bytes()
    except OSError as error:
        raise Refusal(f"产物包里读不了 {name}（{directory}）：{error}") from error


def load_bundle(directory: Path) -> Bundle:
    """读产物包并核它自己，不合格抛 Refusal；不碰设备。"""
    if not directory.is_dir():
        raise Refusal(f"产物包 {directory} 不是目录")
    try:
        desc = probe_desc.load(directory)
    except probe_desc.DescError as error:
        raise Refusal(f"产物包里的 probe.txt 不合格：{error}") from error
    build = _parse_build(_read_file(directory, "build.txt").decode("utf-8", errors="replace"))
    if "docc" not in build:
        raise Refusal("build.txt 里没有 docc 一行（ok 或 rejected）：不是构建脚本写的")
    if build["docc"][0] == "rejected":
        raise Refusal(f"docc 拒收了这个探针（{build['docc'][1] or '没写原因'}）：产物包里没有 ELF，不跑")
    if build["docc"][0] != "ok":  # 拿不准一律拒：不是 ok 就不当 ok 往下走
        raise Refusal(f"build.txt 的 docc 一行是 {build['docc'][0]!r}，只认 ok（或 rejected）：不跑")
    if build.get("probe") != desc.id:
        raise Refusal(
            f"build.txt 记的探针是 {build.get('probe')!r}，probe.txt 的 id 是 {desc.id!r}："
            "不是同一个探针的产物"
        )
    if [(b.name, b.nbytes) for b in desc.layout] != build["allocs"]:
        raise Refusal(
            "build.txt 的 alloc 与 probe.txt 的 layout 对不上（名字、字节数或次序不同）：产物包自相矛盾"
        )
    eager = _facade()
    if not probe_desc.golden_path(desc).is_file():
        raise Refusal(f"产物包里没有黄金源文件 {desc.source.partition(':')[2]}（probe.txt 的 source）")
    try:
        record = kabi_bundle.load_bundle(directory)  # ELF、记录 v2、kabi.json 互相核一遍
    except kabi_bundle.BundleError as error:
        raise Refusal(str(error)) from error
    elfs = record.elfs
    hashes = (eager.fnv1a64(elfs[0]), eager.fnv1a64(elfs[1]))
    if build.get("hashes") != hashes:
        raise Refusal("两份 ELF 的 FNV-1a 哈希与 build.txt 记的不一致：产物包被改过或不全")
    record_text = _read_file(directory, "abi.txt").decode("utf-8", errors="replace")
    try:
        image = eager.KernelImage(record_text, *elfs)  # 记录解析得了、记录里的哈希与两份 ELF 的对得上
    except eager.Rejected as error:
        raise Refusal(f"abi.txt 与 ELF 对不上（{error.code}）：{error.message}") from error
    args = _parse_abi(record_text)
    if [(a.name, a.kind) for a in args] != [(a.name, a.kind) for a in desc.args]:
        raise Refusal("abi.txt 的实参（名字、种类、次序）与 probe.txt 的 args 对不上：产物包自相矛盾")
    _check_record_matches_desc(desc, record)
    _check_launch_scalars(desc, args)
    _check_access_and_extent(desc, args)
    return Bundle(desc, image, elfs, hashes, tuple(build["allocs"]), args, record)


def _check_access_and_extent(desc: probe_desc.ProbeDesc, args: tuple[AbiArg, ...]) -> None:
    """abi.txt 里各指针实参的 access 与 extent 是设备层守卫核边界与别名的依据：要与 probe.txt 的布局一致。

    角色 in 是 r、out 是 w、inout 是 rw。extent 有两种写法：

    - 写成缓冲声明的字节数（常数表达式）：探针不像 N1 那样登记 kernel 实碰的范围，声明得比数据长的
      尾巴是哨兵边，靠判卷核「与上传的相同」；
    - 写成含行距等标量实参的表达式（运行期行距的探针：访问范围随行距变，守卫求值时代入这一发的实参）：
      每次发射代入那次的标量与 grid 求值，结果要在 (0, 缓冲声明的字节数] 之内；求不出（`whole`）、为 0 或
      超过缓冲都拒。

    对不上抛 Refusal，点名是哪个实参的哪一项。
    """
    declared = {buffer.name: buffer for buffer in desc.layout}
    for arg in args:
        if arg.kind != "ptr":
            continue
        buffer = declared[arg.name]
        want = ACCESS_OF_ROLE[buffer.role]
        if arg.access != want:
            raise Refusal(
                f"abi.txt 里指针实参 {arg.name} 的 access 是 {arg.access!r}，"
                f"probe.txt 里它是 {buffer.role} 缓冲、该是 {want!r}"
            )
        if arg.extent == str(buffer.nbytes):
            continue
        if arg.extent is None or "(arg " not in arg.extent:
            shown = "没写" if arg.extent is None else str(arg.extent)
            raise Refusal(
                f"abi.txt 里指针实参 {arg.name} 的 extent 是 {shown}，"
                f"probe.txt 的 layout 声明它 {buffer.nbytes} 字节"
            )
        index_of = {each.name: i for i, each in enumerate(args)}
        for k, launch in enumerate(desc.launches, 1):
            values = {index_of[name]: value for name, value in launch.scalars}
            try:
                got = kabi_journal.evaluate_extent(arg.extent, values, launch.grid)
            except kabi_journal.JournalError as error:
                raise Refusal(f"abi.txt 里指针实参 {arg.name} 的 extent 表达式读不通：{error}") from error
            if got is None or not 0 < got <= buffer.nbytes:
                raise Refusal(
                    f"abi.txt 里指针实参 {arg.name} 的 extent 表达式在第 {k} 次发射代入后是 {got}，"
                    f"要在 (0, {buffer.nbytes}] 之内（probe.txt 的 layout 声明它 {buffer.nbytes} 字节）"
                )


def _prepare_out(path: Path) -> Path:
    """证据目录：不存在就建，空的照用，有东西就拒——证据一个字节也不覆盖。"""
    if path.exists():
        if not path.is_dir():
            raise Refusal(f"--out {path} 已经存在、不是目录")
        if any(path.iterdir()):
            raise Refusal(f"证据目录 {path} 里已有内容：不覆盖证据，换一个新目录")
    else:
        path.mkdir(parents=True)
    return path


def _temp_of(path: Path) -> Path:
    """`path` 落盘时先写的同目录隐藏临时文件。"""
    return path.with_name(f".{path.name}.tmp")


def _durable(path: Path, data: bytes) -> None:
    """落盘并 fsync：先写同目录的临时文件、冲到盘上、再改名，被杀在半截不会留下短的正式文件。

    写不下来（`OSError`）抛 `EvidenceError`：驱动在这一步停下、不再碰设备，判 BLOCKED evidence_incomplete。
    停下之前把写到一半的隐藏临时文件删掉（删不掉也不换掉原来的错）：盘满时它还占着空间，也不是证据。
    """
    try:
        _write_through(path, data)
    except OSError as error:
        try:
            _temp_of(path).unlink(missing_ok=True)
        except OSError:
            pass
        raise EvidenceError(
            f"证据文件 {path.name} 写不下来（{error}）：没有证据就没有判；换一块有空间的盘、用新目录重来"
        ) from error


def _write_through(path: Path, data: bytes) -> None:
    temp = _temp_of(path)
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    try:
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:  # 有的文件系统不让对目录 fsync：文件本身已经冲过了
        pass


def _switch_word(value: object) -> str:
    """设备层 `info()` 报的开关写进 meta：开 yes、关 no；不是真假（读不到、报的形状不对）写 -，不猜。"""
    return {True: "yes", False: "no"}.get(value, "-") if isinstance(value, bool) else "-"


def _write_meta(
    out: Path,
    bundle: Bundle,
    info: dict[str, Any],
    delta: int,
    issued: int,
    notes: dict[str, str] | None = None,
) -> None:
    word = info.get("drt_version")
    kabi = info.get("kabi") or {}
    meta = {
        "probe": bundle.desc.id,
        "backend": info["backend"],
        "drt_version": f"0x{word:08x}" if isinstance(word, int) else "0x00000000",
        "status": "Success" if info.get("status_ok") is True else "NotSuccess",
        "launch_delta": delta,
        "launch_issued": issued,
        "elf_hash": " ".join(f"{each:016x}" for each in bundle.elf_hashes),
        "allow_pending": _switch_word(info.get("allow_pending")),  # 设备层报的设备级开关（写进窗口记录）
        "kernel_id": f"0x{bundle.record.kernel_id:x}",
        "kabi_info": " ".join(
            [str(kabi.get(key, "-")) for key in ("version", "max_words")]
            + [hex(kabi["ptr_end"]) if "ptr_end" in kabi else "-", str(kabi.get("overlap", "-"))]
        ),
        **(notes or {}),
    }
    _durable(out / "meta.txt", "".join(f"{key} = {value}\n" for key, value in meta.items()).encode("utf-8"))


def _say(text: str) -> None:
    print(text, flush=True)


def _header(bundle: Bundle, args: argparse.Namespace) -> str:
    """日志首行：哪个探针、哪个后端（真设备带板号与板锁）、一次发射最多等多久、两份 ELF 的哈希。"""
    where = f"，板 {args.board}，板锁 {args.board_lock}" if args.backend == "dort" else ""
    hashes = " ".join(f"{each:016x}" for each in bundle.elf_hashes)
    limit = f"一次发射最多等 {args.wait_s:g} 秒"
    return f"探针 {bundle.desc.id}：后端 {args.backend}{where}，{limit}，ELF 哈希 {hashes}"


def _arrange_fake(dev: Any, bundle: Bundle) -> None:
    """假后端：版本字取已知集里最新的一个并打开版本闸（过版本闸的代码走真路径），主机参照当 kernel 登记。

    参考闭包从寄存器里取各指针实参的地址（`mem.reg`：指针字右移 6 位，左移回去才是地址，
    与真 kernel 的读法一致，
    按指针实参的次序依次占前几个参数字），所以缓冲分到哪里都对：参数不烘进镜像。
    """
    if not hasattr(dev, "_fake_register"):
        raise Refusal(
            "这个 dopeadapter 不带测试钩子（正式的轮子不带）：假后端臂跑不了，要开发构建（make ext）"
        )
    known = list(probe_judge.KNOWN_DRT_WORDS)
    dev._fake_set_info(status_ok=True, drt_version=known[-1], known_drt_words=known, gate_required=True)
    ptr_words = [index for index, arg in enumerate(bundle.args) if arg.kind == "ptr"]
    words = _kabi_word_index(bundle.args)

    def scalars(mem: Any) -> dict[str, int]:
        """真 kernel 怎么从参数寄存器读标量，闭包就怎么读：i32 按补码，i64 低半加高半。"""
        found: dict[str, int] = {}
        for index, arg in enumerate(bundle.args):
            if arg.kind == "ptr":
                continue
            low = mem.reg(_P0 + 4 * words[index])
            if arg.kind == "i64":
                found[arg.name] = low | mem.reg(_P0 + 4 * (words[index] + 1)) << 32
            else:
                found[arg.name] = low - (1 << 32) if arg.kind == "i32" and low >= 1 << 31 else low
        return found

    def run(mem: Any) -> None:
        placed = {bundle.args[index].name: mem.reg(_P0 + 4 * words[index]) << 6 for index in ptr_words}
        probe_refs.reference_closure(bundle.desc, placed, scalars)(mem)

    dev._fake_register(*bundle.elfs, run)


#: 参数寄存器块里第 0 个参数字的块内偏移（kabi：`R_ID` 在 0x11B4，第 k 个字在 0x11BC + 4k）。
_P0 = 0x11BC


def _kabi_word_index(args: tuple[AbiArg, ...]) -> list[int]:
    """每个实参占 kabi 的第几个字：指针与 i32、u32 一个字，i64 两个字（低半与高半）。"""
    index, at = [], 0
    for arg in args:
        index.append(at)
        at += 2 if arg.kind == "i64" else 1
    return index


def _alloc_all(dev: Any, bundle: Bundle) -> dict[str, Any]:
    """按 build.txt 记的次序做同一串 alloc：地址是运行期的实参，不核它。"""
    return {name: dev.alloc(nbytes) for name, nbytes in bundle.allocs}


def strides_table(desc: probe_desc.ProbeDesc, src_addr: int) -> str:
    """行距表 strides.txt 的全文：每次发射一行，源缓冲在 `src_addr`（驱动 alloc 到的起址）。

    `launch <NN> stride=<元素> stride_bytes=<字节> rows=<n> cols=<n> src=<0x起址> crossing=<n>`：
    行距、行数、行宽取自说明里这次发射的值（`ref_args`，行距可以是标量实参），crossing 是按它们与起址算出的
    「64 B 对齐起点加行宽跨过 4 KB 边界」的行数（`probe_refs.crossing_rows`）。判卷（`probe_judge` 的
    `strides` 项）按说明与起址重算、对账；步骤 ③ 的证据是 `strides.txt`。
    """
    lines = ["# 步骤 ③ 的行距表：每次发射一行；src 是源缓冲起址，crossing 是跨 4 KB 边界的行数"]
    for k, launch in enumerate(desc.launches, 1):
        stride, rows, cols = (probe_refs.ref_int(desc, launch, name) for name in ("stride", "rows", "cols"))
        crossing = probe_refs.crossing_rows(src_addr, 2 * stride, 2 * cols, rows)
        lines.append(
            f"launch {k:02} stride={stride} stride_bytes={2 * stride} rows={rows} cols={cols} "
            f"src={src_addr:#x} crossing={crossing}"
        )
    return "\n".join(lines) + "\n"


def _write_strides(desc: probe_desc.ProbeDesc, out: Path, buffers: dict[str, Any]) -> None:
    """说明里有运行期行距、参照是 strided_gather 的探针：在第一发之前把行距表落盘（发射卡住也留着）。"""
    if not desc.strides or desc.reference != "strided_gather":
        return
    (source,) = desc.roles("in")
    _durable(out / "strides.txt", strides_table(desc, buffers[source.name].addr).encode("utf-8"))


def _launch_all(
    dev: Any,
    bundle: Bundle,
    out: Path,
    buffers: dict[str, Any],
    uploads: dict[str, bytes],
    info: dict[str, Any],
) -> None:
    """按 launches 逐次发射；`info` 是过版本闸的那一份读数，meta 的状态与版本字一直取它，不再另读一次。"""
    desc = bundle.desc
    before, issued = dev.stats()["launches"], 0
    try:
        for k, launch in enumerate(desc.launches, 1):
            if k > 1:  # 每次发射都从最初的状态起：每块缓冲恢复成第一发之前上传的样子
                for name, data in uploads.items():
                    dev.upload(buffers[name], data)
            issued += 1
            _write_meta(out, bundle, info, dev.stats()["launches"] - before, issued)  # 第 k 发发出去了
            csr = (launch.cur_seq_len, launch.past_kv_cur_seq_len)
            scalars = dict(launch.scalars)  # 这一发的标量实参（行距等）：同一份 ELF 换着给
            values = [
                buffers[arg.name].addr if arg.kind == "ptr" else scalars[arg.name] for arg in bundle.args
            ]
            report = dev.launch(bundle.image, values, grid=launch.grid, csr=csr)
            _write_meta(out, bundle, info, dev.stats()["launches"] - before, issued)  # 一返回就记，不等读回
            for buffer in desc.roles("out", "inout", "sentinel"):
                got = bytearray(buffer.nbytes)
                dev.download(buffers[buffer.name], got)
                _durable(out / f"{buffer.name}.out.{k:02}", bytes(got))
            took = report["device_ns"]
            label = probe_refs.launch_label(desc, launch)
            _say(
                f"发射 {k:02}/{len(desc.launches)} 完成（{label}）：设备自报耗时 "
                + ("没给" if took is None else f"{took} 纳秒")
            )
    except BaseException:  # 拒绝、故障、被打断：把停在哪记进 meta，再让异常往上走（window_kit 归类）
        try:
            _write_meta(out, bundle, info, dev.stats()["launches"] - before, issued)
        except Exception:  # noqa: BLE001 - 记不下来也不能盖掉原来的异常
            pass
        raise


def _verdict(bundle: Bundle, out: Path, backend: str, allow_unknown_drt: bool) -> Outcome:
    """证据交给判卷库：窗口的必过清单，对照关另加数值项；假后端的 PASS 写 dry_run。"""
    options = probe_judge.Options(
        require=GATE_REQUIRE, allow_fake=backend == "fake", allow_unknown_drt=allow_unknown_drt
    )
    result = probe_judge.judge(bundle.desc, probe_judge.load_evidence(out), options)
    for line in result.lines:
        _say(line)
    code, cls = result.raw or (result.code, result.cls)  # 假后端的证据判卷把类改写成 dry_run，这里要本来的类
    if backend == "fake" and (code, cls) == (0, "ok"):
        cls = "dry_run"
    return VERDICTS[code], cls, result.note


def _drive(
    dev: Any, bundle: Bundle, out: Path, args: argparse.Namespace, journal: Path, after_open: Any
) -> Outcome:
    desc = bundle.desc
    if args.backend == "fake":
        _arrange_fake(dev, bundle)
    if after_open is not None:
        after_open(dev)
    info = dev.info()
    info["kabi"] = info.get("kabi") or {}
    _write_meta(out, bundle, info, 0, 0)  # 证据头：设备报了状态与版本字就先记下，下面哪一步停下它都在
    if (problem := window_kit.check_open(info, allow_unknown_drt=args.allow_unknown_drt)) is not None:
        return "BLOCKED", problem[0], problem[1]
    if warning := window_kit.unknown_drt_warning(info):  # 显式放行了不认识的版本字才有：往下走之前打那一行
        _say(warning)
    # 设备级的放行开关不是开着：能力表里没有 verified 的行，发射会被守卫拒
    if info.get("allow_pending") is not True:
        word = _switch_word(info.get("allow_pending"))
        raise Refusal(
            f"设备层报的 allow_pending 是 {word}，不是开着的：探针用到的构造在能力表里都是 pending，"
            "没有这个开关发射会被守卫拒；不发射"
        )
    buffers = _alloc_all(dev, bundle)
    fill = bytes([desc.sentinel_fill if desc.sentinel_fill is not None else probe_refs.POISON])
    inputs = probe_refs.make_inputs(desc)
    uploads = {b.name: inputs[b.name] if b.role in ("in", "inout") else fill * b.nbytes for b in desc.layout}
    for name, data in uploads.items():  # 输入先落盘：证据目录与日志目录各一份
        _durable(out / f"{name}.in", data)
        _durable(journal / f"{name}.in", data)
    for name, data in uploads.items():
        dev.upload(buffers[name], data)
    _write_strides(desc, out, buffers)
    _launch_all(dev, bundle, out, buffers, uploads, info)
    return _verdict(bundle, out, args.backend, args.allow_unknown_drt)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probe_drive.py",
        allow_abbrev=False,
        description="单算子探针的驱动：一个探针一个进程，发射、读回、落盘，末行是判定行"
        "（退出码 0 PASS / 1 FAIL / 2 BLOCKED）；详见本文件开头的说明。",
    )
    parser.add_argument(
        "bundle",
        help="产物包目录 <根>/<探针 id>（probe.txt、ccu0.elf、ccu1.elf、abi.txt、build.txt，只读）",
    )
    parser.add_argument(
        "--backend",
        required=True,
        choices=("fake", "dort"),
        help="fake 是主机上的假后端（演练，要测试钩子）；"
        "dort 是真设备（只在 Linux 上有；--board、--board-lock 必给）",
    )
    parser.add_argument("--out", required=True, help="证据目录：新目录或空目录，不覆盖已有证据")
    parser.add_argument("--journal", help="设备层的发射日志目录，要是新目录；缺省是 <--out>/journal")
    parser.add_argument("--board", type=int, help="只给 dort，dort 必给（没有缺省）：板号")
    parser.add_argument(
        "--board-lock",
        help="只给 dort，dort 必给（没有缺省）：板锁，写绝对路径、env（读环境变量 DORT_BOARD_LOCK）"
        "或 external；上板窗口里写绝对路径，不用 env（环境里残留的值会无声地造出一把不排他的私有锁）",
    )
    parser.add_argument("--wait-s", type=float, default=30.0, help="一次发射最多等多久（秒），缺省 30")
    parser.add_argument(
        "--allow-unknown-drt",
        action="store_true",
        help="放行不在已知集里的 DeviceRT 版本字；显式放行要先报负责人",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    after_open: Callable[[Any], None] | None = None,
    before_close: Callable[[Any], None] | None = None,
) -> Outcome:
    """驱动一个探针，返回判定（`window_kit.run` 打成末行）。

    拒绝与故障让异常往上走，由 `window_kit.classify` 归类；设备在返回或抛出之前一定关掉。
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.backend != "dort" and (args.board is not None or args.board_lock is not None):
        parser.error("--board、--board-lock 只给 --backend dort")
    if args.backend == "dort":
        # 门面不替人选板号与板锁（缺了是 TypeError）：在碰产物包、证据目录、门面之前就说清楚
        given = (("--board", args.board), ("--board-lock", args.board_lock))
        if missing := [flag for flag, value in given if value is None]:
            note = (
                f"--backend dort 要显式给 {'、'.join(missing)}：设备层的门面没有缺省的板号与板锁；"
                "板锁写成绝对路径、env 或 external（上板窗口里写绝对路径，不用 env）"
            )
            return "BLOCKED", "precondition", note
    try:
        bundle = load_bundle(Path(args.bundle))
        out = _prepare_out(Path(args.out))
    except Refusal as error:
        return "BLOCKED", "precondition", str(error)
    _say(_header(bundle, args))  # 开设备之前：窗口工具存的 stdout 就是这一关的日志，首行写明等待上限
    journal = Path(args.journal) if args.journal else out / "journal"
    options: dict[str, Any] = {
        "journal": str(journal),
        "wait_s": args.wait_s,
        "allow_pending": True,  # 设备级的放行开关：能力表里没有 verified 的行，发射靠它放行 pending 的构造
    }
    if args.backend == "dort":
        options.update({"board": args.board, "board_lock": args.board_lock})
    os.environ["DOPE_EAGER"] = "1"  # 窗口里的开关：参数都直接给门面，进程环境里只有这一个
    dev = _facade().open(args.backend, **options)
    try:
        return _drive(dev, bundle, out, args, journal, after_open)
    except Refusal as error:
        return "BLOCKED", "precondition", str(error)
    except EvidenceError as error:
        return "BLOCKED", "evidence_incomplete", str(error)
    finally:
        try:
            if before_close is not None:
                before_close(dev)
        finally:
            dev.close()


if __name__ == "__main__":
    window_kit.run(lambda: main(sys.argv[1:]))
