"""假后端用的参考闭包（probe_refs.reference_closure）与判卷的演练结局（Outcome.raw）：纯 Python，不要扩展。

驱动脚本在假后端上把主机参照当 kernel 登记（`dev._fake_register(elf0, elf1, 闭包)`），闭包按 layout 的池地址读
输入、写输出；这里用一个只有 read、write、csr 三个方法的小替身当 mem，核闭包本身。驱动脚本整条流程的测试在
tests/rt/test_probe_drive.py（要扩展）。
"""

from __future__ import annotations

import pytest
from probe_support import (
    PROBES,
    RIGHT,
    WRONG,
    addresses,
    flip,
    judge,
    probe_desc,
    probe_judge,
    probe_refs,
)

BASE = 0xC000_0000
FILL = 0xA5
NEG = probe_refs.BF16_NEG_MASK


class Mem:
    """假后端 mem 的替身：一整段按池基址编址的字节，加这次发射的两个 CSR 字。"""

    def __init__(self, csr=(1, 1), size=1 << 16):
        self.cells = bytearray([FILL]) * size
        self._csr = csr

    def read(self, addr, n):
        return bytes(self.cells[addr - BASE : addr - BASE + n])

    def write(self, addr, data):
        self.cells[addr - BASE : addr - BASE + len(data)] = data

    def csr(self):
        return self._csr


def upload(mem, desc, inputs):
    placed = {name: start for name, (start, _) in addresses(desc, BASE).items()}
    for name, data in inputs.items():
        mem.write(placed[name], data)
    return placed


def test_the_closure_writes_the_reference_output_where_the_layout_puts_the_buffer():
    desc = probe_desc.load(PROBES / "_toy")
    inputs = probe_refs.make_inputs(desc)
    mem = Mem()
    placed = upload(mem, desc, inputs)
    probe_refs.reference_closure(desc, placed)(mem)
    want = probe_refs.expected_outputs(desc, inputs, desc.launches[0])["c"]
    assert mem.read(placed["c"], 32) == want
    assert mem.read(placed["a"], 32) == inputs["a"]  # 输入没动
    assert mem.read(placed["guard"], 32) == bytes([FILL]) * 32  # 哨兵没动


def test_the_closure_reads_the_csr_the_launch_carried():
    desc = probe_desc.load(PROBES / "p5")
    placed = {name: start for name, (start, _) in addresses(desc, BASE).items()}
    for csr, opened in (((1, 1), 1), ((1, 16), 16), ((1, 0xFFFF_FFFF), 0)):
        mem = Mem(csr)
        probe_refs.reference_closure(desc, placed)(mem)
        row = probe_refs.words(mem.read(placed["mask"], 32))
        assert row == (0,) * opened + (NEG,) * (16 - opened), csr


def test_the_closure_leaves_the_bytes_after_the_reference_prefix_alone():
    desc = probe_desc.load(PROBES / "p5")  # mask 是 512 字节的块，参照只算前 32 字节
    placed = {name: start for name, (start, _) in addresses(desc, BASE).items()}
    mem = Mem((1, 3))
    probe_refs.reference_closure(desc, placed)(mem)
    assert mem.read(placed["mask"] + 32, 480) == bytes([FILL]) * 480
    assert mem.read(placed["pre"], 512) == bytes([FILL]) * 512
    assert mem.read(placed["post"], 512) == bytes([FILL]) * 512


def test_the_closure_refuses_inputs_the_reference_cannot_judge():
    desc = probe_desc.load(PROBES / "_toy")
    mem = Mem()  # 什么也没上传：内存里是 0xa5，不在说明声明的取值集合里
    placed = {name: start for name, (start, _) in addresses(desc, BASE).items()}
    with pytest.raises(probe_refs.InputOutOfBound):
        probe_refs.reference_closure(desc, placed)(mem)


def test_a_dry_run_outcome_remembers_the_real_class():
    desc = probe_desc.load(PROBES / "_toy")
    ev = probe_judge.synthesize(desc)
    ev.meta["backend"] = "fake"
    ok = judge(desc, ev, allow_fake=True)
    assert (ok.code, ok.cls, ok.raw) == (0, "dry_run", (0, "ok"))
    flip(ev, "c.out.01")
    bad = judge(desc, ev, allow_fake=True)  # 演练里算不过：标签是 BLOCKED，本来的类留在 raw 里
    assert (bad.code, bad.cls, bad.raw, bad.conclusion) == (2, "dry_run", (1, "numeric_mismatch"), WRONG)
    real = probe_judge.synthesize(desc)
    assert (judge(desc, real).raw, judge(desc, real).conclusion) == (None, RIGHT)  # 真后端的证据没有这一层
