"""门卫与回退的计数：经核心设备层的命名计数器 ``Device.count``，名字以 `torch.` 打头，按类别分前缀。

计数器不碰后端、不取会话锁，设备关了之后也能加；但要有当前的设备层（``eager.current()``）：包壳只在
dope 张量上的算子被调到时才跑，那时设备层必然开着。没开就是 ``Rejected("device_not_open")``，原样往上抛，
不吞：计不了数却悄悄往下走，覆盖账就会少算。
"""

NATIVE_PREFIX = "torch.native."
INPLACE_VIA_TEMP = "torch.inplace_via_temp"
OUT_VIA_TEMP = "torch.out_via_temp"
SCALAR_MATERIALIZED = "torch.scalar_materialized"
ASSEMBLY_MEMORY_HITS = "torch.assembly_memory_hits"


def count(name: str, n: int = 1) -> None:
    """往核心的命名计数器表里加 ``n``。"""
    from dopeadapter import eager

    eager.current().count(name, n)
