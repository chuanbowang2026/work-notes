"""E 路：路由门几层共用一块镜像缓冲（每颗芯粒那份按面板补齐的 7/8 是空的，8 层的块交错放进同一块）。"""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "vllm_dope/tensor_parallel.py"
s = p.read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:80], s.count(old))
    s = s.replace(old, new)


rep('''    parts: dict[str, TpPart] = field(default_factory=dict)

    def view(self, chip: int) -> Any:
        """chip `chip` 那份打包件（量化的块是它的码）：缓冲开头那一段按它自己的形状看（词表头 chip1 那份比缓冲小）。"""
        return _chip_view(self.buffer, self.shapes[chip])
''', '''    parts: dict[str, TpPart] = field(default_factory=dict)
    #: 这份打包件在缓冲里从第几个元素起（几层共用一块缓冲的路由门，见 `_split_host_router`；别的都是 0）。
    offset: int = 0

    def view(self, chip: int) -> Any:
        """chip `chip` 那份打包件（量化的块是它的码）：缓冲开头那一段按它自己的形状看（词表头 chip1 那份比缓冲小）。"""
        if self.offset:
            count = 1
            for size in self.shapes[chip]:
                count *= size
            return self.buffer.view(-1)[self.offset : self.offset + count].view(self.shapes[chip])
        return _chip_view(self.buffer, self.shapes[chip])
''')

rep('''    packed = packer(rows_in_order)
    blocks = _split_host_packed(packed, _layer_cuts(host.kind, host.dims, host.chips), device_type=host.device_type)''',
'''    packed = packer(rows_in_order)
    cuts = _layer_cuts(host.kind, host.dims, host.chips)
    if host.kind == "router":
        blocks = _split_host_router(packed, cuts, device_type=host.device_type)
    else:
        blocks = _split_host_packed(packed, cuts, device_type=host.device_type)''')

rep('''def _unit_cuts(
    units: Sequence[int], unit: int, *, offset: int = 0, col0: int = 0, block: int = 64
)''', '''@dataclass
class _RouterSlab:
    """几层路由门共用的一块镜像缓冲（`_split_host_router`）：设备上的缓冲、每颗有活的芯粒在主机上的一份（整块重传用）、下一个空位。"""

    buffer: Any
    hosts: dict[int, Any]
    used: int = 0


#: 正在填的那块（按设备类型、K 方向的块数、芯粒数）：填满就换新的一块（旧的留在层上的块表里，主机上的那几份放掉）。
_ROUTER_SLABS: dict[tuple[str, int, int], _RouterSlab] = {}


def _split_host_router(
    packed: Any, cuts: Sequence[tuple[str, Sequence[tuple[int, int, int, int]]]], *, device_type: str
) -> list[TpBlock]:
    """路由门（`router_cut`：有活的前几颗每颗 1 个 64 列的块）切开、放进几层共用的镜像缓冲。

    一颗芯粒那份按面板版式要补成 `[KB, 8, 64, 64]`（矩阵乘按补到 512 的列宽 NP 定 k 方向的行距、只读真宽那 64 列），补的 7 个块是空的；
    所以 8 层的块交错放进同一块缓冲：第 j 层放在每个 k 行的第 j 个块，它那份从第 `j·64·64` 个元素起按 `[KB, 8, 64, 64]` 看（缓冲尾巴多留 7 个块，
    最后一层那份的视图不出界）。每颗每层省下 7/8（397B 每颗约 220 MiB）。数值不变：矩阵乘读的就是这一层这 64 列的码，地址换了而已。

    设备上只能整段写：每颗有活的芯粒在主机上留一份整块，一层到了就填进它的位、整块重传；没活的芯粒建块时写一次 0（各颗的段都有定义）。"""
    import torch

    from vllm_dope import device as device_layer

    ((name, per_chip),) = cuts
    kb, nb, rows, cols = (int(size) for size in packed.shape)
    slots = PANEL // 64
    block_elems = rows * cols
    key = (device_type, kb, len(per_chip))
    slab = _ROUTER_SLABS.get(key)
    if slab is None or slab.used >= slots:
        total = kb * slots * block_elems + (slots - 1) * block_elems
        buffer = torch.empty((total,), dtype=packed.dtype, device=torch.device(device_type, 0))
        zeros = torch.zeros((total,), dtype=packed.dtype)
        for chip in range(len(per_chip)):
            device_layer.tp_upload(int(buffer.data_ptr()), zeros.view(torch.uint8).numpy(), chip)
        slab = _RouterSlab(buffer=buffer, hosts={})
        _ROUTER_SLABS[key] = slab
    slot = slab.used
    slab.used += 1
    shapes = []
    for chip, (start, count, _n, _col) in enumerate(per_chip):
        if count == 0:
            shapes.append((kb, 0, rows, cols))
            continue
        if count != 1:
            raise RuntimeError(f"路由门每颗要正好 1 个 64 列的块，chip {chip} 是 {count} 个")
        host = slab.hosts.get(chip)
        if host is None:
            host = slab.hosts[chip] = torch.zeros((int(slab.buffer.numel()),), dtype=packed.dtype)
        grid = host[: kb * slots * block_elems].view(kb, slots, rows, cols)
        grid[:, slot] = packed[:, start]
        device_layer.tp_upload(int(slab.buffer.data_ptr()), host.view(torch.uint8).numpy(), chip)
        shapes.append((kb, slots, rows, cols))
    if slab.used >= slots:
        slab.hosts.clear()
    return [
        TpBlock(
            name=name,
            buffer=slab.buffer,
            shapes=tuple(shapes),
            n=tuple(chip[2] for chip in per_chip),
            col0=tuple(chip[3] for chip in per_chip),
            offset=slot * block_elems,
        )
    ]


def _unit_cuts(
    units: Sequence[int], unit: int, *, offset: int = 0, col0: int = 0, block: int = 64
)''')
p.write_text(s)
print("patched")
