"""``torch.dope`` 的随机数函数：种子全套、状态读写、缺省生成器。

生成器是 C++ 一侧的 ``DopeGeneratorImpl``：状态只有 seed 与 offset 两个 uint64，不继承 CPU 的 mt19937，
``get_state()`` 是恰 16 字节的 uint8 张量、头两个 int64 就是（seed, offset）。它是主机上的状态，**不要设
备层**：这些函数在设备层没开的时候也能用。``torch.manual_seed`` 经 torch 的 ``_seed_custom_device`` 调本
模块的 ``manual_seed_all``，缺了它每次 ``torch.manual_seed`` 都发 ``UserWarning``、设备上的种子也不生效。

一个芯粒一个设备，每个设备一个缺省生成器。``torch.dope.default_generators`` 是它们按设备序号排的元组，
每次现算（长度是现在的设备数，设备层开之前是 1）；同一个序号每次给同一个 ``torch.Generator`` 对象：
FlagGems 的设备端随机 kernel 按 ``default_generators[序号]`` 取。C++ 一侧按设备数的上限一开始就备齐，
``manual_seed_all`` 与 ``seed_all`` 连设备层开之前还不知道的设备也设：设备层开之前 ``torch.manual_seed``
设的种子，开了之后 1 号设备上照样算数。随机算子本身（``rand``、``dropout`` 一类）归算子那一块，
这里只管种子与状态。
"""

import threading

import torch

from torch_dope import _C, _indexing

# 每个设备的缺省生成器包成 torch.Generator 之后留在这里：同一个序号每次给同一个对象。
_wrapped: dict[int, torch.Generator] = {}
_wrapped_lock = threading.Lock()

# torch.Generator.manual_seed 收的范围：负数按 64 位补码取（同 torch）。
_SEED_MASK = (1 << 64) - 1


def _generator(index: int) -> torch.Generator:
    """``index`` 号设备的缺省生成器（序号由 C++ 一侧核）。"""
    with _wrapped_lock:
        generator = _wrapped.get(index)
        if generator is None:
            generator = _wrapped[index] = _C._get_default_generator(index)
        return generator


def generators() -> tuple[torch.Generator, ...]:
    """每个设备的缺省生成器，按设备序号排（``torch.dope.default_generators`` 就是它）。"""
    from torch_dope import _module  # 函数里取：_module 的尾部 import 本模块

    return tuple(_generator(index) for index in range(_module.device_count()))


def _index(device) -> int:
    return _indexing.index_of(device, optional=True, current=_C._get_device())


def _current() -> torch.Generator:
    return _generator(_C._get_device())


def manual_seed(seed: int) -> None:
    """给当前设备的缺省生成器设种子（``seed`` 转成整数，偏移清零）。"""
    _current().manual_seed(int(seed))


def manual_seed_all(seed: int) -> None:
    """给所有 dope 设备的缺省生成器设同一个种子，连设备层开之前还不知道的设备也算。"""
    seed = int(seed)
    if not -(1 << 63) <= seed <= _SEED_MASK:
        raise RuntimeError(f"种子要在 [-2**63, 2**64 - 1] 里（同 torch.manual_seed），给的是 {seed}")
    _C._manual_seed_all(seed & _SEED_MASK)


def seed() -> None:
    """给当前设备的缺省生成器设一个随机种子。"""
    _current().seed()


def seed_all() -> None:
    """给所有 dope 设备的缺省生成器各设一个随机种子（连还不知道的设备也算）。"""
    _C._seed_all()


def initial_seed() -> int:
    """当前设备的缺省生成器的种子。"""
    return _current().initial_seed()


def get_rng_state(device="dope") -> torch.Tensor:
    """设备的缺省生成器的状态：16 字节的 uint8 张量，在 CPU 上（同 ``torch.cuda.get_rng_state``）。"""
    return _generator(_index(device)).get_state()


def set_rng_state(new_state: torch.Tensor, device="dope") -> None:
    """设备的缺省生成器的状态：恰 16 字节的 uint8 张量（别的形状 ``[dope:bad_state]`` 拒），被拒时不动。"""
    _generator(_index(device)).set_state(new_state)


def get_rng_state_all() -> list[torch.Tensor]:
    """所有设备的缺省生成器的状态，按设备序号排。"""
    return [generator.get_state() for generator in generators()]


def set_rng_state_all(new_states) -> None:
    """按设备序号给所有设备的缺省生成器设状态；个数要恰等于设备数，不对不动任何一个。"""
    new_states = list(new_states)
    every = generators()
    if len(new_states) != len(every):
        raise ValueError(f"dope 有 {len(every)} 个设备，给了 {len(new_states)} 个状态")
    for generator, state in zip(every, new_states, strict=True):
        generator.set_state(state)
