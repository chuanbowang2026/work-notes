"""EagerFault：逐算子设备层里「碰过设备之后的失败」的异常类（纯 Python，定义在 dopeadapter._errors）。

它与 Rejected 是两回事：Rejected 是设备没被碰过的同步拒绝（码是字符串），EagerFault 是接受之后作业或设备
出了故障（级别、设备给的原始码是整数或 None）。两个类的行为只靠纯 Python 就能测，不要扩展；
经设备触发它要等假后端的注入钩子（与发射接上之后），所以这里测的是类本身。
"""

import copy
import pickle

import pytest
from dopeadapter._errors import EagerFault, Rejected


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_eager_fault_pickles_and_keeps_its_fields(protocol):
    # 跨进程要原样送回前端（vLLM 的引擎核心与 Worker 可能不在一个进程）：同一个类、四个字段逐个相同。
    fault = EagerFault("job", -110, "设备原话", outputs=(0xC000_0000, 0xC000_0200))
    again = pickle.loads(pickle.dumps(fault, protocol))
    assert type(again) is EagerFault
    assert (again.level, again.code, again.message, again.outputs) == (
        "job",
        -110,
        "设备原话",
        (0xC000_0000, 0xC000_0200),
    )
    assert str(again) == str(fault)
    # 设备级：没有原始码、没有输出（缺省是空元组）。
    device = pickle.loads(pickle.dumps(EagerFault("device", None, "超时"), protocol))
    assert (device.level, device.code, device.message, device.outputs) == ("device", None, "超时", ())


def test_eager_fault_survives_copy_and_deepcopy():
    fault = EagerFault("job", 7, "x", outputs=[512])
    for clone in (copy.copy(fault), copy.deepcopy(fault)):
        assert type(clone) is EagerFault
        assert (clone.level, clone.code, clone.message, clone.outputs) == ("job", 7, "x", (512,))


def test_eager_fault_level_must_be_job_or_device():
    for level in ("Job", "fatal", "", "job ", None, 1, ["job"]):
        with pytest.raises(ValueError, match="job"):
            EagerFault(level, None, "x")  # type: ignore[arg-type]
    assert EagerFault("job", None, "x").level == "job"
    assert EagerFault("device", None, "x").level == "device"


def test_eager_fault_code_is_an_int_or_none():
    for code in ("0x10", 1.5, [1]):
        with pytest.raises(TypeError, match="code"):
            EagerFault("job", code, "x")  # type: ignore[arg-type]
    # 0 是个真的原始码，不是「没有」。
    assert EagerFault("job", 0, "x").code == 0
    assert EagerFault("job", None, "x").code is None


def test_eager_fault_code_is_not_a_bool():
    # bool 是 int 的子类，True 会被当成原始码 1 收下；原始码是设备给的整数，拿到布尔只会是写错了。
    for code in (True, False):
        with pytest.raises(TypeError, match="code"):
            EagerFault("job", code, "x")  # type: ignore[arg-type]
    # 数值相同的整数照收。
    assert EagerFault("job", 1, "x").code == 1
    assert EagerFault("job", 0, "x").code == 0


def test_eager_fault_outputs_are_a_tuple_whatever_sequence_it_was_given():
    assert EagerFault("job", None, "x", outputs=[512, 1024]).outputs == (512, 1024)
    assert EagerFault("job", None, "x", outputs=iter([7])).outputs == (7,)
    assert EagerFault("job", None, "x").outputs == ()


def test_eager_fault_reads_like_the_core_fault():
    # 报文照核心的 Fault：「<作业级｜设备级>故障（原始码 N）：原文」；
    # 没有原始码就没有括号那一段，0 也是原始码。
    assert str(EagerFault("job", -110, "原话")) == "作业级故障（原始码 -110）：原话"
    assert str(EagerFault("device", None, "超时")) == "设备级故障：超时"
    assert str(EagerFault("job", 0, "x")) == "作业级故障（原始码 0）：x"
    # repr 写出四个字段（默认的 repr 只会把拼好的那句报文当唯一的参数）。
    assert repr(EagerFault("job", -110, "原话", outputs=(512,))) == (
        "EagerFault(level='job', code=-110, message='原话', outputs=(512,))"
    )


def test_eager_fault_is_not_a_rejected_and_its_code_is_not_a_string():
    fault = EagerFault("job", -5, "x")
    assert not isinstance(fault, Rejected)
    assert not issubclass(EagerFault, Rejected)
    assert isinstance(fault, Exception)
    # 同名不同型：Rejected.code 是字符串，EagerFault.code 是整数或 None，接入层靠类型分支、不拿 code 比。
    assert isinstance(Rejected("stale_buffer", "x").code, str)
    assert isinstance(fault.code, int)
    assert EagerFault("device", None, "x").code is None


def test_the_class_docs_say_what_the_integration_layer_must_not_get_wrong():
    # 接入层按类与码分支，分支的依据写在类文档里：Rejected 说的是「设备没被碰过」与它的例外，
    # EagerFault 的设备级说的是之后怎么办。文档被改回去、漏了例外，这里红。
    rejected, fault = Rejected.__doc__ or "", EagerFault.__doc__ or ""
    # Rejected 的例外：发射做了或后端报满之后日志没写全（evidence_incomplete，别当设备没被碰过的拒绝而重试）；
    # 后端报满那一支可能已经载入了镜像。
    assert "evidence_incomplete" in rejected and "重试" in rejected
    assert "program_area_exhausted" in rejected and "程序区" in rejected
    # EagerFault 的设备级：设备层作废，同一进程里要先 close() 才能再 open，不是「重开设备」一句话。
    assert "close()" in fault and "device_not_open" in fault
    assert "要重开设备" not in fault
    # outputs 的含义：发射时给的实参地址（缓冲起址加偏移，不是缓冲起址），按实参次序、不去重；
    # 只有 launch 的作业级故障才有，设备级与搬运里的故障是空元组。只写「池地址」容易读成缓冲起址。
    assert "实参" in fault and "起址加偏移" in fault and "不去重" in fault
    assert "搬运" in fault and "空元组" in fault
