#!/usr/bin/env python3
"""第二个上板窗口的判卷：torch 最小设备的往返关 `roundtrip` 与加法关 `add`。

只用标准库，`python3 -I` 下跑；要与同目录的 judge_eager_common.py 一起带走。判定行的格式、失败怎么归类、
驱动证据的格式、必过清单与演练的规矩，都写在 judge_eager_common.py 的模块文档
里，这里只写这两个关口各自的东西。

用法：

    python3 -I tools/judge_eager_g2.py --gate roundtrip|add <证据目录> --backend dort \\
        --require 项名,项名,… [--allow-fake] [--allow-unknown-drt]

驱动在第一次拒绝或故障之后停下：那条语句的 `outcome` 记成 `refused:<码>`、`job_fault` 或 `device_fault`，
后面没跑的语句逐条记 `skipped`（写法与次序见 judge_eager_common.py）。往返类不发 kernel、日志里没有发射记录，
往返里出的故障只凭驱动记的，判卷照记。

## roundtrip：`x.to("dope")` 与 `.cpu()` 往返逐位相同

共 28 条语句，次序如下，驱动里也存一份同样的表：

1. 整块往返，连续张量，bf16 与 float32 各四个大小：1 个元素、4 KiB、1 MiB、16 MiB，8 条，case 名是
   `<dtype>_<字节数>`（bf16_2、bf16_4096、bf16_1048576、bf16_16777216、float32_4、float32_4096、
   float32_1048576、float32_16777216）。
2. 视图类，20 条：整块是 4096 个元素的张量，往视图里写一段、再读回来。先是从块起址起、长度为奇数字节的
   `odd_uint8_<字节数>`（uint8，字节数 1、63、65、4095，视图自字节 0 起）4 条；再是起址不对齐的
   `unaligned_<dtype>_<偏移元素数>_<元素数>`：bf16 与 float32 各自从元素偏移 1、31、33 起（bf16 起址偏 2、62、
   66 字节，float32 偏 4、124、132 字节），视图 1 个元素与 1000 个元素各一，共 12 条；uint8 从元素（也是字节）
   偏移 1 起、字节数 1、63、65、4095 的 `unaligned_uint8_1_<字节数>` 4 条。

往返只搬字节、不发 kernel，所以每条语句前后发射计数的增量恰为 0，发射日志里没有发射记录；放行 pending 的
开关与它无关，meta.txt 的 `allow_pending` 写 yes 或 no 都收（torch-dope 开设备不带这个开关，记 no）。
检查项：backend、evidence、launches、inputs、outputs（没有 kernel，没有 elf_hash）。证据是驱动证据
（格式见 judge_eager_common.py），整块往返的 case 两个文件：

    <case>.in0   源张量的字节（先于上传落盘）
    <case>.out   `.cpu()` 读回来的字节

判据：`out` 与 `in0` 逐字节相同，只比字节。源数据不能全是 0，也不能几乎没有变化（前 4096 字节里不足 16 种
取值）：设备内存刚分出来多半是 0，源数据也是 0 就看不出到底搬没搬；不合格判 BLOCKED `precondition`
（不下结论）。

字节真走了设备，要有证据：一个全在主机上做的 `to("dope")` 与 `.cpu()`（后端没设成板）字节也相同。所以每条成功
的往返语句，驱动要在语句前后各读一次设备层 `stats()` 的 `upload_bytes` 与 `download_bytes`（搬成功的字节数），
写进 meta.txt：

    case.<k>.upload_before = 0       case.<k>.upload_after = 4096        语句前后 upload_bytes 的读数
    case.<k>.download_before = 0     case.<k>.download_after = 4096      语句前后 download_bytes 的读数

增量都要恰等于张量的字节数（连续整块拷贝，case 名里的数）：不是判 FAIL `behavior_mismatch`（字节没有走设备，
或多搬了）；四个读数缺一个、不是非负整数、往回走，判 BLOCKED `evidence_incomplete`。被拒绝、出故障与没跑的语句
不用记；加法类不看这几个键。

### 视图类 case

整块先用主机的数据写满（哨兵），再把一段主机的数据写进视图（起址从不对齐的池地址起、长度可以是奇数字节），
读回整块，再读视图自己。每个 case 四个文件（整块的两个是整块那么长，视图的两个是视图自己的字节范围那么长）：

    <case>.in0    写进视图的那一段（先于上传落盘）
    <case>.want   整块应有的字节：哨兵、写进视图的那一段、哨兵（先于上传落盘）
    <case>.out    整块读回来的字节
    <case>.view   读视图自己读回来的字节

判据：`out` 与 `want` 逐字节相同（整块逐位比，所以写的那一段、视图两侧紧挨着的字节、起头与末尾少写，哪里错都
红，说明点出第一处不同在视图前面、里面还是后面），`view` 与 `in0` 逐字节相同；不同判 FAIL `numeric_mismatch`。
`want` 在表里记的偏移处要就是 `in0`（驱动没在声明的起址上写，两份对不上：BLOCKED `evidence_incomplete`，不下
结论）；哨兵里不能有 0 字节（设备内存刚分出来多半是 0，被零盖掉看不出邻居被碰：BLOCKED `precondition`）；
`in0` 的取值规矩同整块往返。

字节数核对按视图自己的字节范围（零头不凑整），不是整块张量的字节数：四个读数的窗口是把那一段写进视图前后的
`upload_bytes`，与读视图自己前后的 `download_bytes`；整块的填充与整块的读回不在这两个窗口里。增量恰等于视图
的字节数，不是判 FAIL `behavior_mismatch`（比如从 storage 起点搬了整块，或把零头凑整多搬了）；发射计数的增量
同样要恰为 0。

## add：`x + y`（bf16、同形、连续）经 kernel 执行

n = 1024、5000、103304 的一维张量，加一个 (64, 1000) 的二维连续张量（按一维发射，case 名 m64x1000，64000 个
元素），BLOCK = 1024；输入是固定种子的有限、非次正规随机 bf16，结果与 torch CPU 逐位相同。每条语句前后发射
计数的增量恰为 1（0 是回退 CPU 冒充设备执行）；日志是 v2（形态 K）；放行 pending 的开关要是 no：设备级的
（meta.txt 的 `allow_pending`）与发射日志里逐次写的都是 no（torch-dope 里没有放行 `pending` 的口，写 yes 就是
放行了不该放行的：contract_violation）。发射计数不对判 FAIL
`behavior_mismatch`（栈没按期望发射，比如 add 回退了）；探针的判卷判 BLOCKED `evidence_incomplete`（证据与
探针计划不符），两边各保留。检查项：backend、evidence、launches、elf_hash、inputs、outputs、device_layer。
case 与文件：

    n1024、n5000、n103304、m64x1000  →  <case>.in0、<case>.in1、<case>.want、<case>.out
    special                            →  同上；长度由驱动定，要偶数字节、四个文件一样长

特殊值一组（case 名 special）只比对、入报告、不挂对错：驱动拿 ±0、次正规数、±inf、NaN 的向量（各种组合）做
同一条 `x + y` 语句，判卷把设备读回的结果与 torch CPU 的结果逐元素比（NaN 只比是不是 NaN，不比载荷），不同
的元素数与头几个写进报告。它不进 `inputs`、`outputs` 两项的判定，但这条语句同样要过发射计数与发射记录的
核对。

驱动在 meta.txt 里另记一行（add 才有）：

    eager_current_is_same = yes    torch-dope 与 Triton 的 launcher 共用进程里同一个设备层：`eager.current()`
                                   是同一个对象，launcher 没调过 `eager.open`；yes｜no；不写这一行，
                                   `device_layer` 项记跳过

`elf_hash`：每条 add 语句的 `recorded_elf_hash` 是窗口计划在窗前记下的；kabi 下 ELF 与地址无关，同一个 kernel
的同一份 ELF 哈希相同，窗前离线记下即可，不必在假后端上重放同一串分配。

真板那一次，驱动在每条 add 语句的发射之前核哈希：装出来的那一对与 `recorded_elf_hash` 不同就不发射，自己拒了
这条语句（`refused:elf_hash_mismatch`，判 BLOCKED `precondition`，后面的语句记 `skipped`，写法见
judge_eager_common.py）。驱动另在 meta.txt 里记 `case.<k>.assembled_elf_hash`：发射前核对时看到的、这条语句第
一次发射装出来的那一对（发射了的、被拒的都有）；被拒语句的补充里把它与窗前记下的那一对一起写出来。驱动还
记 `case.<k>.hash_checks`：核对看到了这条语句的几次发射（含 0）；一条 add 语句只发射一次，核对只核第一次，所以
跑成功的语句这个数不是 1 就判 FAIL `behavior_mismatch`（`launches` 项，与发射计数不对同类；0 次是发射绕过了
核对，多于 1 次是第二次起没核）；没写这个键不判。
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

# python3 -I 不把脚本所在目录放进 sys.path：自己加，只加本目录，不加当前目录；加在最后，标准库先找，
# 旁边多出来的同名文件（判卷是拷到别的机器上跑的）抢不到它的位置。
sys.path.append(str(Path(__file__).resolve().parent))
import judge_eager_common as common  # noqa: E402

ROUNDTRIP_BYTES = {"bf16": (2, 4096, 1 << 20, 16 << 20), "float32": (4, 4096, 1 << 20, 16 << 20)}
ADD_SIZES = (1024, 5000, 103304)

# 视图类：整块 4096 个元素；元素宽 bf16 2、float32 4、uint8 1 字节
BLOCK_ELEMENTS = 4096
WIDTH = {"bf16": 2, "float32": 4, "uint8": 1}


def view_case(name: str, dtype: str, offset: int, elements: int) -> common.Case:
    """视图自第 offset 个元素起 elements 个元素：字节数是视图自己的字节范围，整块与偏移也按字节记。"""
    width = WIDTH[dtype]
    return common.Case(
        name,
        kind="copy",
        nbytes=elements * width,
        launches=0,
        block=BLOCK_ELEMENTS * width,
        offset=offset * width,
    )


VIEW_CASES = (
    *(view_case(f"odd_uint8_{n}", "uint8", 0, n) for n in (1, 63, 65, 4095)),
    *(
        view_case(f"unaligned_{dtype}_{offset}_{n}", dtype, offset, n)
        for dtype in ("bf16", "float32")
        for offset in (1, 31, 33)
        for n in (1, 1000)
    ),
    *(view_case(f"unaligned_uint8_1_{n}", "uint8", 1, n) for n in (1, 63, 65, 4095)),
)
ROUNDTRIP_CASES = (
    *(
        common.Case(f"{dtype}_{size}", kind="copy", nbytes=size, launches=0)
        for dtype, sizes in ROUNDTRIP_BYTES.items()
        for size in sizes
    ),
    *VIEW_CASES,
)
ADD_CASES = (
    *(common.Case(f"n{n}", n) for n in ADD_SIZES),
    common.Case("m64x1000", 64 * 1000),
    common.Case("special", judged=False),
)

GATES = {
    "roundtrip": common.driver_gate("roundtrip", ROUNDTRIP_CASES, ("no", "yes"), items=common.ITEMS_COPY),
    "add": common.driver_gate("add", ADD_CASES, ("no",), items=common.ITEMS_ADD),
}


def main(argv: Sequence[str] | None = None) -> int:
    return common.main("judge_eager_g2.py", GATES, argv)


if __name__ == "__main__":
    sys.exit(main())
