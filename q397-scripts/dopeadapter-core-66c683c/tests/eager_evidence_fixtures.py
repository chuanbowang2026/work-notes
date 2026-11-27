"""逐算子关口判卷脚本的测试夹具：按文档里的证据格式现场造合成证据。

数值、哈希与地址都是造出来的单测夹具，不是任何一次运行的证据。格式照发射日志的文档（`launches/<序号>-<名>/`
下 `abi.txt`、`in.txt`、`out.txt`）与判卷脚本模块文档里的驱动证据格式写，所以这里不 import 产品代码，也不
读核心仓的 Rust 源码；与真日志对不对得上，靠 `tests/data/eager-journal-real/` 里的真日志样本
喂判卷脚本的解析器来核（`tests/test_judge_eager_real_journal.py`）。
"""

from __future__ import annotations

import functools
import random
import re
import struct
import subprocess
import sys
import zlib
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
# 判卷脚本在 python3 -I 下自己加这条路径（见脚本开头），这里照同一个做法。
sys.path.append(str(TOOLS))

import judge_eager_common as common  # noqa: E402

# ---- 改一份真实日志里的某条发射：新旧两种格式都支持 ----
#
# 这里不 import judge_eager_common 里单文件格式的私有解析函数（`_read_journal_v2` 等）：改证据要连校验一起
# 重算，不是只读，逻辑不一样，各自独立写；两边读写能不能对上靠 `tests/rt/test_judge_eager_real_journal.py`
# 那条真往返核。

_V2_HEADER = struct.Struct("<BQI")  # 种类（u8）、序号（u64）、负载长度（u32），都小端


def _v2_read_frames(data: bytes) -> list[tuple[int, int, bytes]]:
    """单文件格式解成 (种类, 序号, 负载) 的列表，按原样保留每一条（不做语义校验，调用方保证输入合法）。"""
    assert data[:4] == b"DAJF", "不是单文件格式的 journal.bin"
    pos = 8
    frames: list[tuple[int, int, bytes]] = []
    while pos < len(data):
        kind, seq, payload_len = _V2_HEADER.unpack_from(data, pos)
        frame_len = _V2_HEADER.size + payload_len + 4
        payload = data[pos + _V2_HEADER.size : pos + frame_len - 4]
        frames.append((kind, seq, payload))
        pos += frame_len
    return frames


def _v2_write_frames(frames: list[tuple[int, int, bytes]]) -> bytes:
    """`_v2_read_frames` 的逆：按给的次序重新拼成一份合法的 journal.bin（校验重算）。"""
    out = bytearray(b"DAJF" + (1).to_bytes(4, "little"))
    for kind, seq, payload in frames:
        header = _V2_HEADER.pack(kind, seq, len(payload))
        crc = zlib.crc32(header + payload) & 0xFFFFFFFF
        out += header + payload + crc.to_bytes(4, "little")
    return bytes(out)


def rewrite_journal_field(
    out: Path, seq: int, name: str, old: str, new: str, *, count: int = 1, required: bool = True
) -> None:
    """改一次发射日志里的一处文本，新旧两种格式都认。

    `out` 是证据目录，`name` 是 `in.txt`／`abi.txt`／`out.txt`（旧格式里就是这三个文件名；新格式里
    `in.txt`／`abi.txt` 对应「开始」记录负载的两半，`out.txt` 对应「结束」记录）。`count` 是换几处，-1 是
    全换（同 `str.replace` 的 `count` 参数）；`required` 为真（缺省）时 `old` 不在就是测试自己写错了
    （断言炸给人看），为假就悄悄跳过（给"批量改好几条发射、这条未必有这个字段"的调用方）。

    判卷脚本靠这类改造出来的"坏"证据来核：不管设备层现在写的是哪种格式，注入一处矛盾、判卷都该抓住同一个
    问题。
    """
    if (out / common.JOURNAL_FILE_NAME).exists():
        path = out / common.JOURNAL_FILE_NAME
        data = path.read_bytes()
        frames = _v2_read_frames(data)
        kind_wanted = 2 if name == "out.txt" else 1  # 2 = 结束，1 = 开始
        for index, (kind, frame_seq, payload) in enumerate(frames):
            if frame_seq != seq or kind != kind_wanted:
                continue
            if name == "out.txt":
                text = payload.decode("utf-8")
                if old not in text:
                    assert not required, (seq, name, old)
                    return
                frames[index] = (kind, frame_seq, text.replace(old, new, count).encode("utf-8"))
            else:
                (abi_len,) = struct.unpack_from("<I", payload, 0)
                abi_bytes, in_bytes = payload[4 : 4 + abi_len], payload[4 + abi_len :]
                target, other = (abi_bytes, in_bytes) if name == "abi.txt" else (in_bytes, abi_bytes)
                text = target.decode("utf-8")
                if old not in text:
                    assert not required, (seq, name, old)
                    return
                target = text.replace(old, new, count).encode("utf-8")
                abi_bytes, in_bytes = (target, other) if name == "abi.txt" else (other, target)
                new_payload = len(abi_bytes).to_bytes(4, "little") + abi_bytes + in_bytes
                frames[index] = (kind, frame_seq, new_payload)
            path.write_bytes(_v2_write_frames(frames))
            return
        assert not required, f"journal.bin 里没有发射 {seq:04d} 的 {name}"
        return
    # 旧格式：launches/<序号>-<kernel 名>/<name> 本来就是独立的文本文件，直接改。
    found = next((out / "launches").glob(f"{seq:04d}-*"))
    path = found / name
    text = path.read_text(encoding="utf-8")
    if old not in text:
        assert not required, (path, old)
        return
    path.write_text(text.replace(old, new, count), encoding="utf-8")


def rewrite_journal_all_launches(out: Path, name: str, old: str, new: str) -> None:
    """对每一次发射都试着把 `name`（`in.txt`／`abi.txt`／`out.txt`）里的 `old` 全部换成 `new`。

    某一条没有 `old` 就跳过它，不是测试写错了（造「两处自洽、可发射的是另一个 kernel」这类要动好几条
    发射、每条是否命中不确定的改法）。
    """
    launches, problems = common.read_journal(out)
    assert not problems, problems
    for launch in launches:
        rewrite_journal_field(out, launch.seq, name, old, new, count=-1, required=False)


def journal_file_path(out: Path, seq: int, name: str) -> Path:
    """只在旧格式仍然成立的用法里用：判断某个目录/文件存在与否。

    单文件格式没有独立的 in.txt/out.txt，取不到真实「文件路径」；要读文本内容，新代码改用
    `read_journal_field`。
    """
    return next((out / "launches").glob(f"{seq:04d}-*")) / name


def read_journal_field(out: Path, seq: int, name: str) -> str:
    """读一次发射日志里的一处文本，新旧两种格式都认（见 `rewrite_journal_field` 的参数说明）。"""
    if (out / common.JOURNAL_FILE_NAME).exists():
        launches, problems = common.read_journal(out)
        assert not problems, problems
        launch = next(launch for launch in launches if launch.seq == seq)
        if name == "out.txt":
            assert launch.out is not None, f"发射 {seq:04d} 没有结束记录"
            return "\n".join(f"{key} {value}" if value else key for key, value in launch.out.items()) + "\n"
        pairs = launch.abi if name == "abi.txt" else launch.entry
        return "\n".join(f"{key} {value}" if value else key for key, value in pairs) + "\n"
    return journal_file_path(out, seq, name).read_text(encoding="utf-8")


# 判定的期望结局（退出码，类）
NUMERIC, CONTRACT, BEHAVIOR = (1, "numeric_mismatch"), (1, "contract_violation"), (1, "behavior_mismatch")
JOB, DEVICE = (1, "job_fault"), (1, "device_fault+needs_recovery")
INCOMPLETE, LIFECYCLE, ENV = (2, "evidence_incomplete"), (2, "hardware_lifecycle_failure"), (2, "env_blocked")
OTHER, PRECONDITION = (2, "other"), (2, "precondition")
VERDICT = re.compile(r"# 判定：(PASS|FAIL|BLOCKED)（([A-Za-z0-9_+]+)(?: (.*))?），退出码 ([0-9]+)")
MASK = (1 << 64) - 1
POOL_BASE = 0xC000_0000
KERNEL = "add_kernel"
DRT_WORD = "0x03010101"
KERNEL_ID = 0x1F3A_9C07
BLOCK = 1024
EXTENT_EXPR = "(alignup (mul (min (arg 3) (mul (grid x) 1024)) 2) 32)"  # 逐元素加法示例
R_ID, P0 = 0x11B4, 0x11BC  # kabi 寄存器：R_ID 在 0x11B4，第 k 个参数字在 0x11BC + 4k


@dataclass
class Evidence:
    """证据目录的内存样子：meta.txt 的键值，加上其余文件（相对路径 → 字节）。"""

    meta: dict[str, str] = field(default_factory=dict)
    files: dict[str, bytes] = field(default_factory=dict)
    meta_tail: str = ""  # 原样接在 meta.txt 末尾的文字：造重键、不是「键 = 值」的行
    dirs: list[str] = field(
        default_factory=list
    )  # 要建的空目录（发射日志一打开就有 launches/，哪怕还没发射过）
    seqs: dict[int, list[int]] = field(default_factory=dict)  # 每条语句（序号从 1 起）名下的发射日志序号
    crlf_meta: bool = False  # meta.txt 写成 CRLF（造设备层与驱动都不会写的换行）

    def write(self, directory: Path) -> Path:
        directory.mkdir(parents=True)
        if self.meta or self.meta_tail:
            text = "".join(f"{key} = {value}\n" for key, value in self.meta.items()) + self.meta_tail
            if self.crlf_meta:
                text = text.replace("\n", "\r\n")
            (directory / "meta.txt").write_bytes(text.encode("utf-8"))
        for name in self.dirs:
            (directory / name).mkdir(parents=True, exist_ok=True)
        for name, data in self.files.items():
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return directory


def place(ev: Evidence, tmp_path: Path) -> Path:
    """证据写进 tmp_path 下的一个新目录（同一个用例里可以写好几份）。"""
    return ev.write(tmp_path / f"ev{sum(1 for _ in tmp_path.iterdir())}")


def stopped_after(ev: Evidence, gate: common.Gate, last: int) -> Evidence:
    """驱动在第 last 条语句之后停下，什么也没记（没写 skipped）：后面的 case 的键、文件与日志都不在。

    launch_delta 改成真发了的次数（前 last 条语句计数增量之和）。返回 ev 自己，方便链着写。
    """
    ran = 0
    for k, case in enumerate(gate.cases, 1):
        if k <= last:
            ran += int(ev.meta[f"case.{k}.launches_after"]) - int(ev.meta[f"case.{k}.launches_before"])
            continue
        for key in [key for key in ev.meta if key.startswith(f"case.{k}.")]:
            del ev.meta[key]
        for suffix in ("in0", "in1", "want", "out", "view"):
            ev.files.pop(f"{case.name}.{suffix}", None)
        for seq in ev.seqs.get(k, []):
            for name in ("abi.txt", "in.txt", "out.txt"):
                ev.files.pop(launch_file(seq, name), None)
    ev.meta["launch_delta"] = str(ran)
    return ev


def flip(ev: Evidence, name: str, offset: int = 0) -> None:
    """文件里第 offset 个字节翻一位。"""
    data = bytearray(ev.files[name])
    data[offset] ^= 1
    ev.files[name] = bytes(data)


def edit(ev: Evidence, name: str, old: str, new: str) -> None:
    """文本文件里把 old 换成 new（只换第一处）；old 不在原文里就是测试写错了。"""
    text = ev.files[name].decode("utf-8")
    assert old in text, (name, old)
    ev.files[name] = text.replace(old, new, 1).encode("utf-8")


def launch_file(seq: int, name: str) -> str:
    """第 seq 次发射的日志文件的相对路径。"""
    return f"launches/{seq:04d}-{KERNEL}/{name}"


# 特殊值：+0、-0、几个次正规数、1、-1、+inf、-inf、NaN；两两组合
SPECIAL_WORDS = (0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC0)


@functools.cache
def operands(name: str, elements: int) -> tuple[bytes, bytes, bytes]:
    """一个 case 的两个操作数与逐位正确的和（有限、非次正规的随机 bf16，固定种子）。

    elements 为 0 是特殊值那一组：特殊值向量的两两组合，和按判卷的参照算（NaN 写成 0x7FC0）。
    """
    if elements == 0:
        a = [x for x in SPECIAL_WORDS for _ in SPECIAL_WORDS]
        b = [y for _ in SPECIAL_WORDS for y in SPECIAL_WORDS]
        return common.pack_words(a), common.pack_words(b), common.pack_words(common.bf16_add_words(a, b))
    rng = random.Random(f"fixture:{name}")

    def draw() -> list[int]:
        return [
            (rng.getrandbits(1) << 15) | (rng.randrange(110, 136) << 7) | rng.getrandbits(7)
            for _ in range(elements)
        ]

    a, b = draw(), draw()
    return common.pack_words(a), common.pack_words(b), common.pack_words(common.bf16_add_words(a, b))


@functools.cache
def source_bytes(name: str, nbytes: int) -> bytes:
    """往返的源数据：固定种子的随机字节（不会全是 0）。"""
    data = random.Random(f"fixture:{name}").randbytes(nbytes)
    return data if any(data) else b"\x01" * nbytes


@functools.cache
def view_bytes(name: str, offset: int, nbytes: int, block: int) -> tuple[bytes, bytes]:
    """视图类 case 的（写进视图的那一段，整块应有的字节）：固定种子，哨兵与那一段都没有 0 字节。

    整块应有的字节是「哨兵、那一段、哨兵」：整块先写满哨兵，那一段盖在视图的位置上；那一段的每个字节都与它盖掉
    的哨兵不同，视图里哪个字节没写到都看得出来。
    """
    rng = random.Random(f"fixture-view:{name}")
    sentinel = bytes(rng.randrange(1, 256) for _ in range(block))
    segment = bytearray()
    for old in sentinel[offset : offset + nbytes]:
        byte = rng.randrange(1, 255)
        segment.append(byte + 1 if byte >= old else byte)  # 1..255 里去掉 old
    return bytes(segment), sentinel[:offset] + bytes(segment) + sentinel[offset + nbytes :]


def hash_pair(k: int) -> tuple[int, int]:
    """第 k 个 case 的镜像哈希（造出来的）。"""
    return (0x9E37_79B9_7F4A_7C15 * k) & MASK, (0xC2B2_AE3D_27D4_EB4F * k) & MASK


def hash_text(k: int) -> str:
    first, second = hash_pair(k)
    return f"0x{first:x} 0x{second:x}"


def pool_addresses(k: int) -> tuple[int, int, int]:
    """第 k 个 case 的三块缓冲的池地址：每个 case 一段，512 字节对齐、互不重叠。"""
    base = POOL_BASE + (k - 1) * 0x0100_0000
    return base, base + 0x0020_0000, base + 0x0040_0000


def extent_of(n: int) -> int:
    """逐元素加法的示例：`alignup(min(n, grid * 1024) * 2, 32)`（5000 得 10016）。"""
    blocks = max(1, -(-n // BLOCK))
    return -(-(min(n, blocks * BLOCK) * 2) // 32) * 32


def record_text(k: int, *, version: str = "2") -> str:
    """第 k 个 case 的 ABI 记录（v2 文本）：三个指针（extent 是表达式）、一个 i32 的元素数、一个发射字。"""
    first, second = hash_pair(k)
    return "\n".join(
        [
            f"dope_abi {version}",
            "form K",
            f"kernel {KERNEL}",
            f"kernel_id 0x{KERNEL_ID:x}",
            "expansion single",
            f"elf_hash 0x{first:x} 0x{second:x}",
            f"arg 0 ptr x_ptr r {EXTENT_EXPR}",
            f"arg 1 ptr y_ptr r {EXTENT_EXPR}",
            f"arg 2 ptr output_ptr w {EXTENT_EXPR}",
            "arg 3 i32 n_elements",
            "launch num_programs_x",
            "",
        ]
    )


def journal_launch(seq: int, k: int, n: int, *, allow_pending: str = "yes") -> dict[str, bytes]:
    """第 seq 次发射（属于第 k 个 case，n 个元素）的日志三件套（v2：kernel_id、expansion、写表……）。

    `allow_pending` 是日志里逐次写明的放行开关（yes｜no；设备级的与这次发射自带的取「或」之后的结果）。
    """
    a, b, y = pool_addresses(k)
    first, second = hash_pair(k)
    blocks = max(1, -(-n // BLOCK))  # grid 的分量至少是 1（往返类没有元素数，当 0，照样发一次）
    abi = record_text(k)
    extent = extent_of(n)
    words = [a >> 6, b >> 6, y >> 6, n, blocks]  # 指针字是地址右移 6；最后一个是发射字 num_programs_x
    entry = "\n".join(
        [
            f"seq {seq}",
            f"kernel {KERNEL}",
            "form K",
            f"grid {blocks} 1 1",
            "csr cur_seq_len 1",
            "csr past_kv_cur_seq_len 1",
            f"submitted_unix_ns {1_780_000_000_000_000_000 + seq}",
            f"elf_hash 0x{first:x} 0x{second:x}",
            f"kernel_id 0x{KERNEL_ID:x}",
            "expansion single",
            f"allow_pending {allow_pending}",
            "jobs 1",
            f"arg 0 ptr x_ptr 0x{a:x} {extent}",
            f"arg 1 ptr y_ptr 0x{b:x} {extent}",
            f"arg 2 ptr output_ptr 0x{y:x} {extent}",
            f"arg 3 i32 n_elements {n}",
            f"launch num_programs_x {blocks}",
            f"kabi_write 0x{R_ID:x} 0x{KERNEL_ID:x}",
            *(f"kabi_write 0x{P0 + 4 * i:x} 0x{word:x}" for i, word in enumerate(words)),
            f"abi_file abi.txt {len(abi.encode())}",
            "",
        ]
    )
    outcome = "\n".join(
        [
            f"seq {seq}",
            f"kernel {KERNEL}",
            "result ok",
            "jobs_done 1",
            "device_ns 12345",
            "guard_ns 111",
            "backend_ns 222",
            "total_ns 444",
            "",
        ]
    )
    return {
        launch_file(seq, "abi.txt"): abi.encode(),
        launch_file(seq, "in.txt"): entry.encode(),
        launch_file(seq, "out.txt"): outcome.encode(),
    }


def rejection_message(resident: int) -> str:
    """设备层拒收「程序区放不下」的报错文字（out.txt 的 message）；测试对着真样本核过它的写法。"""
    return (
        f"程序区没有位置放镜像 {KERNEL}：设备层记着常驻 {resident} 个镜像，"
        "没有卸载它们去腾位置（设备层现在不卸载）"
    )


REJECTED_MESSAGE = rejection_message(2)


def rejected_launch(seq: int, k: int, n: int, code: str, *, allow_pending: str = "yes") -> dict[str, bytes]:
    """第 seq 次发射在 begin 之后被设备层拒收、没有提交作业：日志三件套，out.txt 写 rejected、码与原文。"""
    files = journal_launch(seq, k, n, allow_pending=allow_pending)
    lines = [
        f"seq {seq}",
        f"kernel {KERNEL}",
        "result rejected",
        "jobs_done 0",
        f"code {code}",
        f"message {REJECTED_MESSAGE}",
    ]
    lines += ["guard_ns 111", "backend_ns 222", "total_ns 444", ""]
    files[launch_file(seq, "out.txt")] = "\n".join(lines).encode()
    return files


def faulted_launch(
    seq: int,
    k: int,
    n: int,
    word: str,
    code: str = "-5",
    message: str = "作业超时",
    *,
    allow_pending: str = "yes",
) -> dict[str, bytes]:
    """第 seq 次发射碰过设备、出了故障：out.txt 写 job_fault｜device_fault、码与原文，没有 device_ns。"""
    files = journal_launch(seq, k, n, allow_pending=allow_pending)
    lines = [
        f"seq {seq}",
        f"kernel {KERNEL}",
        f"result {word}",
        "jobs_done 0",
        f"code {code}",
        f"message {message}",
    ]
    lines += ["guard_ns 111", "backend_ns 222", "total_ns 444", ""]
    files[launch_file(seq, "out.txt")] = "\n".join(lines).encode()
    return files


def synth_driver(
    gate: common.Gate,
    *,
    backend: str = "dort",
    launches: Sequence[int] | None = None,
    refused: dict[int, str] | None = None,
    recorded: bool = True,
    rejected: dict[int, str] | None = None,
    unfinished: Collection[int] = (),
    rejected_unfinished: Collection[int] = (),
    mismatched: Collection[int] = (),
    faulted: dict[int, str] | None = None,
    skipped: Collection[int] = (),
) -> Evidence:
    """驱动脚本留下的证据（每个 case 一条语句：`x + y`，或一次拷贝往返），默认全对。

    launches 给每个 case 实际发了几次（缺省都是关口要的次数）；refused 给被守卫同步拒绝的 case（序号从 1 起
    → 拒绝码），它们没有作业记录；rejected 给在 begin 之后才被设备层拒收的 case（→ 拒绝码），计数不涨，日志里
    有它一条 result rejected；unfinished 给发射做了、可日志没写全的 case（拒绝码 evidence_incomplete），
    计数涨了，日志里这次发射没有 out.txt；rejected_unfinished 给同一个拒绝码、可这次发射是后端报程序区满的
    拒绝、收尾日志写不了的 case，计数不涨（算一次拒绝，不算发射），日志里它那次发射也没有 out.txt；
    faulted 给出了故障的 case（→ job_fault｜device_fault），计数不涨，加法类的日志里有它一条同样结局的发射
    （往返类没有发射记录）；mismatched 给发射之前被驱动自己拒了的 case（refused:elf_hash_mismatch：装出来的
    两核哈希与窗前记下的不同，驱动自己的码），计数不涨，日志里没有这次发射，窗前记下的哈希照写；skipped 给
    没跑的 case（驱动在前面停下了）：只记名字与结局，没有文件、没有计数；recorded 为假就不写「窗前记下的
    哈希」。
    """
    plan = list(launches) if launches is not None else [case.launches for case in gate.cases]
    refused, rejected, faulted = refused or {}, rejected or {}, faulted or {}
    ev = Evidence(dirs=["launches"])
    pending = gate.allow_pending[0]
    ev.meta.update(
        {
            "gate": gate.name,
            "backend": backend,
            "status": "Success",
            "drt_version": DRT_WORD if backend == "dort" else "-",
            "allow_pending": pending,  # 设备级的放行开关（驱动读设备层的 info() 写；窗口记录要写明）
        }
    )
    counter, seq = 100, 0  # 计数的起点不必是 0，判卷只看增量
    moved = {"upload": 4096, "download": 8192}  # 设备层搬成功的字节数 stats() 的 upload_bytes、download_bytes
    for k, case in enumerate(gate.cases, 1):
        if case.kind == "copy" and case.block:  # 视图类：in0 是写进视图的那一段，want 与 out 是整块
            (first, want), second, n = view_bytes(case.name, case.offset, case.nbytes, case.block), None, 0
        elif case.kind == "copy":
            first, second, want, n = source_bytes(case.name, case.nbytes), None, None, 0
        else:
            first, second, want = operands(case.name, case.elements)
            n = len(first) // 2
        ev.meta[f"case.{k}.name"] = case.name
        if k in skipped:  # 没跑：只记名字与结局；窗前记下的哈希是窗口计划事先给的，照写
            ev.meta[f"case.{k}.outcome"] = "skipped"
            if recorded and case.kind == "add":
                ev.meta[f"case.{k}.recorded_elf_hash"] = hash_text(k)
            continue
        ev.files[f"{case.name}.in0"] = first
        if second is not None:
            ev.files[f"{case.name}.in1"] = second
        before, count = counter, 0
        if k in refused:
            ev.meta[f"case.{k}.outcome"] = f"refused:{refused[k]}"
        elif k in faulted:
            ev.meta[f"case.{k}.outcome"] = faulted[k]
        elif k in rejected:
            ev.meta[f"case.{k}.outcome"] = f"refused:{rejected[k]}"
        elif k in unfinished:
            ev.meta[f"case.{k}.outcome"] = "refused:evidence_incomplete"
            count = plan[k - 1]
        elif k in rejected_unfinished:
            ev.meta[f"case.{k}.outcome"] = "refused:evidence_incomplete"
        elif k in mismatched:
            ev.meta[f"case.{k}.outcome"] = "refused:elf_hash_mismatch"
        else:
            ev.meta[f"case.{k}.outcome"] = "ok"
            if want is not None:
                ev.files[f"{case.name}.want"] = want
            ev.files[f"{case.name}.out"] = first if want is None else want
            if case.block:
                ev.files[f"{case.name}.view"] = first  # 读视图自己读回来的字节
            count = plan[k - 1]
        for _ in range(count):
            seq += 1
            ev.seqs.setdefault(k, []).append(seq)
            ev.files.update(journal_launch(seq, k, n, allow_pending=pending))
            if k in unfinished:
                del ev.files[launch_file(seq, "out.txt")]
        if k in rejected:  # 计数不涨：launches 只数成功的发射
            seq += 1
            ev.seqs.setdefault(k, []).append(seq)
            ev.files.update(rejected_launch(seq, k, n, rejected[k], allow_pending=pending))
        if k in faulted and case.kind == "add":  # 同样不涨；往返类不发 kernel，日志里没有它
            seq += 1
            ev.seqs.setdefault(k, []).append(seq)
            ev.files.update(faulted_launch(seq, k, n, faulted[k], allow_pending=pending))
        if k in rejected_unfinished and case.kind == "add":  # 同样不涨：被拒的发射，收尾写不了，没有 out.txt
            seq += 1
            ev.seqs.setdefault(k, []).append(seq)
            ev.files.update(journal_launch(seq, k, n, allow_pending=pending))
            del ev.files[launch_file(seq, "out.txt")]
        counter += count
        ev.meta[f"case.{k}.launches_before"] = str(before)
        ev.meta[f"case.{k}.launches_after"] = str(counter)
        if (
            case.kind == "copy" and ev.meta[f"case.{k}.outcome"] == "ok"
        ):  # 往返：整块上传、整块读回，各搬 nbytes
            for direction in ("upload", "download"):
                ev.meta[f"case.{k}.{direction}_before"] = str(moved[direction])
                moved[direction] += case.nbytes
                ev.meta[f"case.{k}.{direction}_after"] = str(moved[direction])
        if recorded and k not in refused and case.kind == "add":
            ev.meta[f"case.{k}.recorded_elf_hash"] = hash_text(k)
    ev.meta["launch_delta"] = str(counter - 100)
    if "device_layer" in gate.items:
        ev.meta["eager_current_is_same"] = "yes"
    return ev


G1A1_SIZES = (1024, 5000, 103304)


def synth_g1a1(*, backend: str = "dort", recorded: bool = False) -> Evidence:
    """对照关的证据：dort 副本里 `jit_vadd --sizes` 示例的输出（run.txt 与每个规模的文件），默认全对。

    recorded 为真，另带窗口脚本在窗前补进证据目录的 meta.txt（窗前记下的哈希与地址）；
    `size` 记录里的哈希写成 16 位补零。
    """
    lines = [
        f"backend = {backend}",
        "tool = jit_vadd",
        "version = dort 0.2.5",
        "mode = sizes",
        "cmdline = vadd.mlir --device 0 --out ev --sizes 1024,5000,103304 --known-drt 0x03000100,0x03010101",
        "mlir = vadd.mlir",
        "mlir_fnv64 = 0x0123456789abcdef",
        "out = ev",
        "device = 0",
        "known_drt = 0x03000100,0x03010101",
        "allow_unknown_drt = false",
        "libdocc = -",
        f"open device=0 status=Success drt={DRT_WORD} known=yes allow_unknown=no last_fault=none",
    ]
    ev = Evidence()
    for index, n in enumerate(G1A1_SIZES, 1):
        first, second, want = operands(f"g1a1:n{n}", n)
        a, b, y = pool_addresses(index)
        for suffix, data in (
            ("a", first),
            ("b", second),
            ("want", want),
            ("out_cold", want),
            ("out_hit", want),
        ):
            ev.files[f"sizes_n{n}_{suffix}.bin"] = data
        h0, h1 = hash_pair(index)
        lines.append(
            f"size n={n} grid={-(-n // 1024)} seed=0x9e3779b9 a=0x{a:x} b=0x{b:x} y=0x{y:x} "
            "compile_ns=1 cold_ns=2 "
            f"hit_ns=3 load_est_ns=4 t_first_ns=5 elf0_bytes=100 elf1_bytes=100 elf0_fnv=0x{h0:016x} "
            f"elf1_fnv=0x{h1:016x} deployed={index} wrong_cold=0 wrong_hit=0"
        )
        if recorded:
            ev.meta[f"case.{index}.recorded_addrs"] = f"0x{a:x} 0x{b:x} 0x{y:x}"
            ev.meta[f"case.{index}.recorded_elf_hash"] = hash_text(index)
    if recorded:
        ev.meta = {"gate": "g1a-1", **ev.meta}
    lines += [
        "end status=Success last_fault=none",
        f"note = mode=sizes sizes=1024,5000,103304 drt={DRT_WORD} status=Success last_fault=none",
        "class = ok",
        "code = 0",
        "result = PASS",
    ]
    ev.files["run.txt"] = ("\n".join(lines) + "\n").encode()
    return ev


# ---- 命令行与损坏证据的小工具 ----


def run_script(name: str, *args, cwd=None) -> subprocess.CompletedProcess[str]:
    """在 python3 -I 下跑 tools/ 里的一个判卷脚本。"""
    command = [sys.executable, "-I", str(TOOLS / name), *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, cwd=cwd, check=False)


def verdict(result: subprocess.CompletedProcess[str]) -> tuple[str, str, int]:
    """末行必须是判定行，且行里的退出码就是进程的退出码。"""
    last = result.stdout.rstrip("\n").splitlines()[-1]
    match = VERDICT.fullmatch(last)
    assert match, f"末行不是判定行：{last!r}\nstderr：{result.stderr}"
    assert int(match[4]) == result.returncode
    return match[1], match[2], int(match[4])


def inj(seq: int, old: str, new: str, name: str = "in.txt"):
    """改第 seq 次发射日志里的一个文件。"""
    return lambda ev: edit(ev, launch_file(seq, name), old, new)


def inj_both(seq: int, old: str, new: str):
    """改第 seq 次发射日志里 in.txt 与 abi.txt 的同一处（form、expansion、kernel_id 两个文件写的是同一个值）。

    abi.txt 的长度变了，in.txt 里记的 abi_file 大小跟着改：设备层记的永远是它写的那份的实际大小。
    """

    def apply(ev: Evidence) -> None:
        entry, abi = launch_file(seq, "in.txt"), launch_file(seq, "abi.txt")
        edit(ev, entry, old, new)
        edit(ev, abi, old, new)
        size = len(ev.files[abi])
        fixed = re.sub(
            r"abi_file abi\.txt [0-9]+", f"abi_file abi.txt {size}", ev.files[entry].decode("utf-8")
        )
        ev.files[entry] = fixed.encode("utf-8")

    return apply


def set_meta(**changes: str):
    """改 meta.txt 里的键；键里的点在参数名里写成两个下划线（case__2__launches_after）。"""
    return lambda ev: ev.meta.update({key.replace("__", "."): value for key, value in changes.items()})


def flip_at(name: str, offset: int = 0):
    return lambda ev: flip(ev, name, offset)


def drop(name: str):
    return lambda ev: ev.files.pop(name)


def put_word(name: str, index: int, word: int):
    """把文件里第 index 个 16 位字改成 word。"""

    def apply(ev: Evidence) -> None:
        data = bytearray(ev.files[name])
        data[2 * index : 2 * index + 2] = word.to_bytes(2, "little")
        ev.files[name] = bytes(data)

    return apply


def all_of(*steps):
    return lambda ev: [step(ev) for step in steps]


def gone(seq: int):
    """第 seq 次发射的日志整个不在。"""
    return all_of(*(drop(launch_file(seq, name)) for name in ("abi.txt", "in.txt", "out.txt")))


def with_tail(text: str):
    """原样接在 meta.txt 末尾的文字。"""
    return lambda ev: setattr(ev, "meta_tail", text)


def hash_line(k: int) -> str:
    return f"elf_hash {hash_text(k)}"
