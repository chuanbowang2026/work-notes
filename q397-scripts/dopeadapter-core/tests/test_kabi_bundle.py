"""kabi 产物包（tools/kabi_bundle.py）：两核 ELF、ABI 记录 v2、docc 的 kabi.json 互相核一遍。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "tools"))

import kabi_bundle  # noqa: E402

ELF0, ELF1 = b"\x7fELF-fake-0", b"\x7fELF-fake-1"
KERNEL_ID = 0x1F3A9C07


def record(
    *, arg_lines: tuple[str, ...], launch: tuple[str, ...] = (), version: str = "2", hashes=None
) -> str:
    h0, h1 = hashes or (kabi_bundle.fnv1a64(ELF0), kabi_bundle.fnv1a64(ELF1))
    return "\n".join(
        [
            f"dope_abi {version}",
            "form K",
            "kernel vadd",
            f"kernel_id {KERNEL_ID:#x}",
            "expansion single",
            f"elf_hash {h0:#x} {h1:#x}",
            *arg_lines,
            *(f"launch {role}" for role in launch),
            "",
        ]
    )


def kabi_json(words: list[str], launch: list[dict] | None = None, **changes) -> str:
    data = {
        "version": 1,
        "kernel": "vadd",
        "kernel_id": f"0x{KERNEL_ID:08x}",
        "words": words,
        "launch": launch or [],
    }
    data.update(changes)
    return json.dumps(data, separators=(",", ":")) + "\n"


def write(tmp_path: Path, abi: str, kabi: str, *, drop: str | None = None) -> Path:
    directory = tmp_path / "bundle"
    directory.mkdir(exist_ok=True)
    files = {"ccu0.elf": ELF0, "ccu1.elf": ELF1, "abi.txt": abi.encode(), "kabi.json": kabi.encode()}
    for name, data in files.items():
        if name != drop:
            (directory / name).write_bytes(data)
    return directory


PTRS = ("arg 0 ptr x r 512", "arg 1 ptr y r 512", "arg 2 ptr out w 512")


def test_a_consistent_bundle_loads_with_scalars_wide_arguments_and_launch_words(tmp_path):
    lines = (*PTRS, "arg 3 i32 n", "arg 4 i64 big")
    abi = record(arg_lines=lines, launch=("program_id_x", "num_programs_x"))
    words = ["ptr", "ptr", "ptr", "u32", "u32", "u32_high", "u32", "u32"]
    launch = [{"role": "program_id_x", "word": 6}, {"role": "num_programs_x", "word": 7}]
    bundle = kabi_bundle.load_bundle(write(tmp_path, abi, kabi_json(words, launch)))
    assert bundle.kernel_id == KERNEL_ID and bundle.words == tuple(words)
    assert bundle.launch_roles == ("program_id_x", "num_programs_x") and len(bundle.args) == 5


def test_what_docc_writes_today_loads_the_trailing_keys_and_a_float_scalar(tmp_path):
    # docc 现在写八个键（后三个是 aligned_args、f32_args、preconditions）；
    # f32 标量实参占一个字、words 里写 u32，下标记在 f32_args 里，能力表 CT19 收它。
    lines = (*PTRS, "arg 3 f32 scale", "arg 4 i32 x_stride stride 2")
    words = ["ptr", "ptr", "ptr", "u32", "u32"]
    kabi = kabi_json(words, aligned_args=[4], f32_args=[3], preconditions=[])
    bundle = kabi_bundle.load_bundle(write(tmp_path, record(arg_lines=lines), kabi))
    assert bundle.words == tuple(words) and [a["kind"] for a in bundle.args][3] == "f32"
    assert bundle.f32_args == (3,) and bundle.aligned_args == (4,)


def test_a_bundle_whose_kernel_has_launch_preconditions_loads(tmp_path):
    # preconditions 照 docc 给 k10 的 cat_rotary_k_decode1 写的原样：两个指针、六个 i32，两条发射前提。
    lines = ("arg 0 ptr src r 512", "arg 1 ptr dst w 512", *(f"arg {k} i32 s{k}" for k in range(2, 8)))
    preconditions = [
        {"terms": [{"arg": 3, "coeff": -1}], "c": 128},
        {"terms": [{"arg": 2, "coeff": -128}], "c": 1024},
    ]
    kabi = kabi_json(["ptr", "ptr", *["u32"] * 6], aligned_args=[], f32_args=[], preconditions=preconditions)
    bundle = kabi_bundle.load_bundle(write(tmp_path, record(arg_lines=lines), kabi))
    assert len(bundle.args) == 8 and bundle.words == ("ptr", "ptr", *["u32"] * 6)


def test_the_trailing_keys_are_empty_arrays_when_unused(tmp_path):
    abi, kabi = record(arg_lines=PTRS), kabi_json(GOOD_WORDS, aligned_args=[], f32_args=[], preconditions=[])
    bundle = kabi_bundle.load_bundle(write(tmp_path, abi, kabi))
    assert bundle.f32_args == () and bundle.aligned_args == ()


def test_a_bundle_from_before_the_trailing_keys_still_loads(tmp_path):
    """五个键（更早的 docc）、六个键（只有 aligned_args）与七个键（还没有 preconditions）照旧收。"""
    five = kabi_bundle.load_bundle(write(tmp_path, record(arg_lines=PTRS), kabi_json(["ptr", "ptr", "ptr"])))
    assert five.f32_args == () and five.aligned_args == ()
    lines = (*PTRS, "arg 3 i32 x_stride stride 2")
    six = kabi_bundle.load_bundle(
        write(tmp_path, record(arg_lines=lines), kabi_json([*GOOD_WORDS, "u32"], aligned_args=[3]))
    )
    assert six.aligned_args == (3,) and six.f32_args == ()
    lines = (*PTRS, "arg 3 f32 scale")
    kabi = kabi_json([*GOOD_WORDS, "u32"], aligned_args=[], f32_args=[3])
    seven = kabi_bundle.load_bundle(write(tmp_path, record(arg_lines=lines), kabi))
    assert seven.f32_args == (3,) and seven.aligned_args == ()


GOOD_WORDS = ["ptr", "ptr", "ptr"]
ROWS = {
    "key order": (
        record(arg_lines=PTRS),
        '{"kernel":"vadd","version":1,"kernel_id":"0x1f3a9c07","words":[],"launch":[]}',
        "键要依次是",
    ),
    "version": (record(arg_lines=PTRS), kabi_json(GOOD_WORDS, version=2), "version"),
    "kernel_id value": (record(arg_lines=PTRS), kabi_json(GOOD_WORDS, kernel_id="0x1f3a9c08"), "kernel_id"),
    "kernel_id not zero padded": (
        record(arg_lines=PTRS),
        kabi_json(GOOD_WORDS, kernel_id="0x1f3a9c7"),
        "kernel_id",
    ),
    "words differ": (record(arg_lines=PTRS), kabi_json(["ptr", "ptr", "u32"]), "words"),
    "launch role missing": (
        record(arg_lines=PTRS, launch=("num_programs_x",)),
        kabi_json([*GOOD_WORDS, "u32"], []),
        "launch",
    ),
    "launch word index": (
        record(arg_lines=PTRS, launch=("num_programs_x",)),
        kabi_json([*GOOD_WORDS, "u32"], [{"role": "num_programs_x", "word": 2}]),
        "launch",
    ),
    "f32 argument not listed": (
        record(arg_lines=(*PTRS, "arg 3 f32 scale")),
        kabi_json([*GOOD_WORDS, "u32"], aligned_args=[], f32_args=[]),
        "f32_args .* 与记录里 f32 实参的下标",
    ),
    "f32 argument absent key": (
        record(arg_lines=(*PTRS, "arg 3 f32 scale")),
        kabi_json([*GOOD_WORDS, "u32"]),
        "f32_args .* 与记录里 f32 实参的下标",
    ),
    "f32_args lists an integer argument": (
        record(arg_lines=(*PTRS, "arg 3 i32 n")),
        kabi_json([*GOOD_WORDS, "u32"], aligned_args=[], f32_args=[3]),
        "f32_args .* 与记录里 f32 实参的下标",
    ),
    "f32_args not ascending": (
        record(arg_lines=(*PTRS, "arg 3 f32 a", "arg 4 f32 b")),
        kabi_json([*GOOD_WORDS, "u32", "u32"], aligned_args=[], f32_args=[4, 3]),
        "f32_args 要是严格升序",
    ),
    "f32_args not integers": (
        record(arg_lines=(*PTRS, "arg 3 f32 a")),
        kabi_json([*GOOD_WORDS, "u32"], aligned_args=[], f32_args=[True]),
        "f32_args 要是严格升序",
    ),
    "aligned_args out of range": (
        record(arg_lines=(*PTRS, "arg 3 i32 n")),
        kabi_json([*GOOD_WORDS, "u32"], aligned_args=[4], f32_args=[]),
        "aligned_args 里的下标 4 不是记录里的实参",
    ),
    "aligned_args lists a pointer": (
        record(arg_lines=(*PTRS, "arg 3 i32 n")),
        kabi_json([*GOOD_WORDS, "u32"], aligned_args=[0], f32_args=[]),
        "aligned_args 里的下标 0 是指针实参",
    ),
    "aligned_args lists a float": (
        record(arg_lines=(*PTRS, "arg 3 f32 a")),
        kabi_json([*GOOD_WORDS, "u32"], aligned_args=[3], f32_args=[3]),
        "aligned_args 与 f32_args 不相交",
    ),
    "aligned_args not ascending": (
        record(arg_lines=(*PTRS, "arg 3 i32 a", "arg 4 i32 b")),
        kabi_json([*GOOD_WORDS, "u32", "u32"], aligned_args=[4, 3], f32_args=[]),
        "aligned_args 要是严格升序",
    ),
    "f32_args without aligned_args": (
        record(arg_lines=PTRS),
        '{"version":1,"kernel":"vadd","kernel_id":"0x1f3a9c07","words":["ptr","ptr","ptr"],"launch":[],"f32_args":[]}',
        "键要依次是",
    ),
    "keys in the wrong order": (
        record(arg_lines=PTRS),
        '{"version":1,"kernel":"vadd","kernel_id":"0x1f3a9c07","words":["ptr","ptr","ptr"],"launch":[],'
        '"f32_args":[],"aligned_args":[]}',
        "键要依次是",
    ),
    "unknown extra key": (
        record(arg_lines=PTRS),
        kabi_json(GOOD_WORDS, aligned_args=[], f32_args=[], extra=1),
        "键要依次是",
    ),
    "unknown key after preconditions": (
        record(arg_lines=PTRS),
        kabi_json(GOOD_WORDS, aligned_args=[], f32_args=[], preconditions=[], extra=1),
        "键要依次是",
    ),
    "v1 record": (record(arg_lines=PTRS, version="1"), kabi_json(GOOD_WORDS), "dope_abi 1"),
    "elf hash": (record(arg_lines=PTRS, hashes=(1, 2)), kabi_json(GOOD_WORDS), "哈希"),
    "not json": (record(arg_lines=PTRS), "{not json", "JSON"),
}


@pytest.mark.parametrize("name", list(ROWS))
def test_each_disagreement_is_refused_with_its_reason(tmp_path, name):
    abi, kabi, said = ROWS[name]
    with pytest.raises(kabi_bundle.BundleError, match=said):
        kabi_bundle.load_bundle(write(tmp_path, abi, kabi))


def test_more_than_70_words_and_a_missing_file_are_refused(tmp_path):
    many = tuple(f"arg {k} u32 w{k}" for k in range(71))
    with pytest.raises(kabi_bundle.BundleError, match="70"):
        kabi_bundle.load_bundle(write(tmp_path, record(arg_lines=many), kabi_json(["u32"] * 71)))
    with pytest.raises(kabi_bundle.BundleError, match="kabi.json"):
        kabi_bundle.load_bundle(
            write(tmp_path, record(arg_lines=PTRS), kabi_json(GOOD_WORDS), drop="kabi.json")
        )
    with pytest.raises(kabi_bundle.BundleError, match="不是目录"):
        kabi_bundle.load_bundle(tmp_path / "nope")


# FNV-1a 64 位的已知答案，取自 FNV 参考实现（Landon Curt Noll 的 lcn2/fnv，test_fnv.c 里
# "FNV-1a 64 bit test vectors" 那张表）；空串、"a"、"foobar" 三项 RFC 9923 第 8.3 节的测试代码里也有。
# 偏移基数 0xCBF29CE484222325 与质数 0x100000001B3 见 RFC 9923 第 5 节。
FNV1A64_PUBLISHED = [
    (b"", 0xCBF29CE484222325),
    (b"a", 0xAF63DC4C8601EC8C),
    (b"b", 0xAF63DF4C8601F1A5),
    (b"fo", 0x08985907B541D342),
    (b"foo", 0xDCB27518FED9D577),
    (b"foob", 0xDD120E790C2512AF),
    (b"fooba", 0xCAC165AFA2FEF40A),
    (b"foobar", 0x85944171F73967E8),
]


@pytest.mark.parametrize(
    ("data", "want"), FNV1A64_PUBLISHED, ids=[repr(data) for data, _ in FNV1A64_PUBLISHED]
)
def test_fnv1a64_is_the_published_algorithm(data, want):
    assert kabi_bundle.fnv1a64(data) == want
