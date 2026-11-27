"""板内张量并行切 MoE 的路由专家（族 `moe`）：装载时在主机上按每颗芯粒切、打包，前向分两段算、中间交换。

**切法**（同 `vllm_dope.tensor_parallel` 的不变量：只按输出列切，每个输出元素在一颗芯粒上按单芯粒的次序算完，之后交换成整行；不做部分和）。
N 颗芯粒，每个专家：

- gate_up 按中间维切：chip c 取 gate 的 `[c·I/N, (c+1)·I/N)` 行与 up 的同号那几行（w13 每颗 `[E, 2·I/N, H]`，gate 在前、up 在后）；
- down 按隐藏宽切输出列：chip c 取 `[c·H/N, (c+1)·H/N)` 行（w2 每颗 `[E, H/N, I]`，输入是整个中间维）。

397B 在 16 颗上：I = 1024 每颗 64 列、H = 4096 每颗 256 列；FP8 的 128 × 128 块 scale 在 gate_up 上切到半个块，按 vLLM 的
`refine_fp8_moe_block_shape` 的做法细分成 64 行一块（每个子块沿用父块的 scale，无损；`_cut_scales`），down 的 256 行是两个整块。

**前向**（`forward`，MoE 方法的 `apply` 见到层上挂着 `TP_EXPERTS` 就走这里）：路由（`mlp.gate` 与 topk）照旧是复制发射，每颗芯粒算出同样的专家号与权重；
专家部分（BF16）先试原生件（`_forward_native`，见下），发不出照旧走 FlagGems 的分段入口（`moe_segments` 一族，见那边的模块文档），
每段一次发射正好是成组发射里每颗一次：

1. `moe_segments`：路由权重槽、预填的排序表与 permute，复制发射（主机排序的表经主机写只到 chip0，显式广播出去）；
2. gate_up 成组发射：chip c 用自己那份 w13 算 `silu(gate)·up` 的本芯粒那几列，写进按芯粒分块的 `[N, rows, I/N]` 的第 c 块；
3. **XE1**：交换（每颗推一段，块距补到芯粒间搬运的 1 KiB），排回行主序的 `[rows, I]`（`tp_rows` 的 kernel，复制发射）；
4. down 成组发射：chip c 对 k 个专家算自己那 H/N 列、按路由权重在这几列上加权求和（解码一次发射；预填 down 一次、按位置收回加权求和一次），
   写 `[N, T, H/N]` 的第 c 块；求和次序（k 升序、f32、末了舍一次）同单芯粒；
5. **XE2**：交换、排回行主序的 `[T, H]`，交回 MoE runner。

**原生件**（dopekern kernels-moe 切开的专家分段件，经 torch-dope 的 `native_moe.tp_plan` 一族；`NATIVE` 开着、BF16）：开组之前
`tp_plan` 定走不走（件在不在、形状、版式；不查提供者表），走就整层走原生，不走记原因（`native_stats`）照旧走 FlagGems。两条路逐位相同：
每列的运算序列与单芯粒 `moe_packed` 逐元素同序（每 64 个 k 一条 m.mma、SiLU 乘门、加权求和 k 升序 f32 末了舍一次）。

- 解码（1、2、4、8 个 token）：gate_up（`moe_gu_r{M}_t{k}_k{H}_i{I/N}`）按专家去重（槽表 `tab` 两核各一份，每颗芯粒自己写自己读），
  写的不是按路由的 `[T·k, I/N]`，而是**按槽排**的 `[R, M, I/N]`（R = T·k 槽、每槽这一步的全部 M 行）——XE1 交换的就是它（比按路由多 M 倍，
  解码 M ≤ 8）；down（`moe_dn_r{M}_t{k}_k{I}_n{H/N}`）读交换后的 `[R·M, I]`，按槽乘、按路由加权求和写 `[M, H/N]`，暂存 `ysc` 每颗自己的；
- 预填（别的 token 数）：路由在主机上排好序（表经主机写只到 chip0，显式广播），gate_up（`moe_gup_k{H}_i{I/N}`）写 `[P, I/N]`、XE1、
  down（`moe_dnp_k{I}_n{H/N}`）写每颗自己的 `[P, H/N]`、加权求和（`moe_comb_h{H/N}_k{k}`，token 数补到 16 的倍数）写 `[T', H/N]`、XE2。
FP8 的切开的专家还没有原生件，照旧 FlagGems（记 `fp8`）。

共享专家不在这里：它是 `mlp` 族（`mlp.shared_expert`），MoE runner 照旧在外面算、与路由专家的输出相加（`shared_output + fused_output`，
两边都是交换之后的整行，复制发射）；共享专家门 `mlp.shared_expert_gate` 与路由门 `mlp.gate` 不切。

**装载**：切了 `moe` 时专家的参数构造时建在主机上（`host_construction` 包住两个 MoE 方法的 `create_weights`），装权重时一层的专家到齐了
（`pack_when_loaded`：按（参数, 分片, 专家）记账）就在主机上切、打包、只往设备上写每颗芯粒那一份（镜像缓冲，每颗 `tp_upload` 自己那份，
之后各芯粒各异），放掉主机上的整份；假权重（`load_format=dummy`）不经装载函数，在方法的 `process_weights_after_loading` 里打（`pack_layer`）。
设备上从头到尾没有整份。BF16 的表用 `pack_experts_cut`（不补面板）；FP8 用 `pack_experts_fp8`（块是切完之后每颗的块）。

本模块不 import 核心；碰设备层经 `vllm_dope.device`，成组发射与交换用 `vllm_dope.tensor_parallel` 的那几个。
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ENTRY_NAMES",
    "HOST_EXPERTS",
    "SITES",
    "TP_EXPERTS",
    "ExpertCut",
    "HostExperts",
    "TpExperts",
    "adopt",
    "chip_pieces",
    "entry_problems",
    "expert_cut",
    "forward",
    "host_construction",
    "native_stats",
    "pack_layer",
    "pack_when_loaded",
    "reset_native_stats",
]

#: 层上挂的：构造时建在主机上的记号（`HostExperts`）与切好的每颗芯粒的专家（`TpExperts`）。
HOST_EXPERTS = "dope_tp_host_experts"
TP_EXPERTS = "dope_tp_experts"

#: 两处交换的名字（计划 JSON 里同名，见 D 路的约定 `tp-plan-contract.md`）。
SITES = ("XE1", "XE2")

#: FlagGems 的分段入口（`_dope.ops.moe_segments`）与打包入口。
ENTRY_NAMES = (
    "moe_segments",
    "moe_segment_gate_up",
    "moe_segment_gate_up_fp8",
    "moe_segment_down",
    "moe_segment_down_fp8",
    "moe_segment_combine",
    "pack_experts_cut",
    "pack_experts_fp8",
)
#: 按序找：`flag_gems` 是顶层导出的落点，`_dope.ops` 是厂商目录的包（同 torch-dope 找 FP8 专家入口的两处）。
VENDOR_MODULES = ("flag_gems", "_dope.ops")

#: 专家前向先试原生件（见模块文档「原生件」）；关了一律走 FlagGems 的分段入口。
NATIVE = True

#: 原生件的账：`native` 走原生的层次数，`fallback` 照旧走 FlagGems 的层次数，`reasons` 按原因（`fp8`、`no_entry`：torch-dope 没有分段接口，
#: `plan`：`native_moe.tp_plan` 不走——细的原因在 torch-dope 的 `native_moe.stats()["by_op"]["tp_experts"]`，`tables`：预填的表排不了）。
_NATIVE_STATS: dict[str, Any] = {"native": 0, "fallback": 0, "reasons": {}}

#: 打包与 kernel 的单位：N、K 都按 64 一块；FP8 检查点的块 128 × 128，切到半个块时细分成 64 行一块。
UNIT = 64
CHECKPOINT_BLOCK = 128


# ───────────────────────── 切法（纯函数） ─────────────────────────


@dataclass(frozen=True)
class ExpertCut:
    """一层专家切到 `chips` 颗：每颗中间维 `expert_cols` 列（chip c 从 `c·expert_cols` 起）、隐藏宽 `down_cols` 列（从 `c·down_cols` 起）。"""

    chips: int
    experts: int
    hidden: int
    inter: int

    @property
    def expert_cols(self) -> int:
        return self.inter // self.chips

    @property
    def down_cols(self) -> int:
        return self.hidden // self.chips

    def expert_first(self, chip: int) -> int:
        return chip * self.expert_cols

    def down_first(self, chip: int) -> int:
        return chip * self.down_cols


def expert_cut(experts: int, hidden: int, inter: int, chips: int) -> tuple[ExpertCut | None, str | None]:
    """切得开回（切法，None），切不开回（None，点名的原因）。每颗的中间维与隐藏宽都要是 64 的倍数（打包与 tile 的单位），
    down 每颗的列要切得成两个 program 各一样多的整 tile（128 的倍数：FlagGems `moe.plan`）。"""
    if chips < 1:
        return None, f"芯粒数 {chips}"
    why = []
    if inter % chips or (inter // chips) % UNIT:
        why.append(f"专家中间维 {inter} 切 {chips} 份每颗不是 {UNIT} 的整数倍")
    if hidden % chips or (hidden // chips) % (2 * UNIT):
        why.append(
            f"隐藏宽 {hidden} 切 {chips} 份每颗不是 {2 * UNIT} 的整数倍（down 的列要两个 program 各一样多的整 tile）"
        )
    if why:
        return None, "moe 的" + "；".join(why)
    return ExpertCut(chips, experts, hidden, inter), None


def _gate_up_rows(cut: ExpertCut, chip: int, *, unit: int = 1) -> Any:
    """w13（`[2I, H]`，gate 在前）里 chip c 的行：gate 的本芯粒那几行，再 up 的同号那几行；`unit` 是一行代表几行（块 scale 的行按块数）。"""
    import torch

    share, inter = cut.expert_cols // unit, cut.inter // unit
    first = cut.expert_first(chip) // unit
    return torch.cat([torch.arange(first, first + share) + half * inter for half in (0, 1)])


def _cut_scales(scales: Any, ranges: Sequence[tuple[int, int]]) -> tuple[Any, tuple[int, int]]:
    """FP8 的块 scale（`[E, N/128, K/128]`，一块管 128 × 128）里输出行 `ranges`（每段（起，止））那几块，拼起来；回（scale，块）。
    每段的边界都在 128 上：原样取，块 `(128, 128)`；有的在 64 上：先按 vLLM 的 `refine_fp8_moe_block_shape` 把每块沿 N 细分成两个 64 行的子块
    （子块沿用父块的 scale，无损），块 `(64, 128)`。别的点名拒。"""
    import torch

    bounds = [edge for span in ranges for edge in span]
    if all(edge % CHECKPOINT_BLOCK == 0 for edge in bounds):
        rows, block = CHECKPOINT_BLOCK, (CHECKPOINT_BLOCK, CHECKPOINT_BLOCK)
        refined = scales
    elif all(edge % UNIT == 0 for edge in bounds):
        rows, block = UNIT, (UNIT, CHECKPOINT_BLOCK)
        refined = scales.repeat_interleave(CHECKPOINT_BLOCK // UNIT, dim=1)
    else:
        raise ValueError(f"FP8 的块 scale 按输出行 {list(ranges)} 切：边界要在 {UNIT} 的倍数上")
    index = torch.cat([torch.arange(start // rows, stop // rows) for start, stop in ranges])
    return refined[:, index].contiguous(), block


def chip_pieces(
    cut: ExpertCut, chip: int, kind: str, weights: dict[str, Any], entries: dict[str, Any]
) -> dict[str, Any]:
    """chip `chip` 那份专家在主机上打好包（`kind` 是 `"bf16"` 或 `"fp8"`）：回 `{"w13": …, "w2": …}`（BF16 是打包表），
    FP8 另有 `"w13s"`、`"w2s"`（展开的 scale）。`weights` 是整层的主机张量：BF16 的 `w13`、`w2`；FP8 的码 `w13`、`w2` 与块 scale `w13s`、`w2s`。"""
    rows13 = _gate_up_rows(cut, chip)
    down = (cut.down_first(chip), cut.down_first(chip) + cut.down_cols)
    w13 = weights["w13"][:, rows13].contiguous()
    w2 = weights["w2"][:, down[0] : down[1]].contiguous()
    if kind == "bf16":
        return {"w13": entries["pack_experts_cut"](w13), "w2": entries["pack_experts_cut"](w2)}
    first = cut.expert_first(chip)
    gate_up = [(first, first + cut.expert_cols), (cut.inter + first, cut.inter + first + cut.expert_cols)]
    s13, block13 = _cut_scales(weights["w13s"], gate_up)
    s2, block2 = _cut_scales(weights["w2s"], [down])
    q13, ws13 = entries["pack_experts_fp8"](w13, s13, block13)
    q2, ws2 = entries["pack_experts_fp8"](w2, s2, block2)
    return {"w13": q13, "w13s": ws13, "w2": q2, "w2s": ws2}


# ───────────────────────── 厂商入口 ─────────────────────────


def _entries() -> dict[str, Any]:
    """FlagGems 的分段与打包入口（齐全的第一个厂商模块）；缺就抛 `NotSupportedOnDope` 点名缺哪几个。"""
    from vllm_dope.errors import NotSupportedOnDope

    found = _vendor_entries()
    if found is None:
        raise NotSupportedOnDope(
            f"张量并行切 MoE 要 FlagGems 的分段入口（{'、'.join(ENTRY_NAMES)}，找过 {'、'.join(VENDOR_MODULES)}）："
            "gate_up 与 down 之间要插一次交换，一体的 moe_packed 插不进去；装带这些入口的 FlagGems"
        )
    return found


def _vendor_entries() -> dict[str, Any] | None:
    for name in VENDOR_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        found = {entry: getattr(module, entry, None) for entry in ENTRY_NAMES}
        if all(callable(fn) for fn in found.values()):
            return found
    return None


def entry_problems() -> list[str]:
    """配置期问：FlagGems 的分段入口齐不齐（齐是空表）。"""
    from vllm_dope.errors import NotSupportedOnDope

    try:
        _entries()
    except NotSupportedOnDope as error:
        return [str(error)]
    return []


# ───────────────────────── 装载：主机上建、切、打包，每颗只写自己那份 ─────────────────────────


@dataclass
class HostExperts:
    """构造时建在主机上的一层专家：切法、权重种类（`"bf16"`、`"fp8"`）、设备类型；装权重时的记账（到了的（参数, 分片, 专家））。"""

    cut: ExpertCut
    kind: str
    device_type: str
    prefix: str = ""
    loaded: set[tuple[str, str, int]] = field(default_factory=set)


@dataclass
class TpExperts:
    """切好的一层专家：切法、种类，每块一个镜像缓冲（每颗芯粒同址各存自己那份打包件；FP8 另有展开的 scale）。"""

    cut: ExpertCut
    kind: str
    w13: Any
    w2: Any
    w13s: Any = None
    w2s: Any = None

    @property
    def n13(self) -> int:
        return 2 * self.cut.expert_cols

    @property
    def n2(self) -> int:
        return self.cut.down_cols

    def buffers(self) -> dict[str, Any]:
        return {name: value for name in ("w13", "w2", "w13s", "w2s") if (value := getattr(self, name)) is not None}


#: 层上挂设备缓冲用的属性名前缀（不是 Parameter：经 `vars(module)` 让 `tensor_parallel.device_tensors` 数得到、装完核状态）。
BUFFER_PREFIX = "dope_tp_experts_"

#: 两种 MoE 方法建的参数里要切的那几片（按种类）。
_STACKS = {
    "bf16": ("w13_weight", "w2_weight"),
    "fp8": ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"),
}
#: 每片参数各由哪几个分片装（vLLM 的专家装载函数的 shard_id）。
_SHARDS = {"w13": ("w1", "w3"), "w2": ("w2",)}


def _mirror(pieces: Sequence[Any], *, device_type: str) -> Any:
    """每颗芯粒一份（形状相同）的主机张量放进一个镜像缓冲，每颗只往自己那份写（之后各芯粒各异）。"""
    import torch

    from vllm_dope import device as device_layer
    from vllm_dope.tensor_parallel import _host_bytes

    shape = tuple(int(size) for size in pieces[0].shape)
    if any(tuple(int(size) for size in piece.shape) != shape for piece in pieces):
        raise RuntimeError(f"每颗芯粒那份专家的形状不一样：{[tuple(piece.shape) for piece in pieces]}")
    buffer = torch.empty(shape, dtype=pieces[0].dtype, device=torch.device(device_type, 0))
    for chip, piece in enumerate(pieces):
        device_layer.tp_upload(int(buffer.data_ptr()), _host_bytes(piece, int(buffer.numel())), chip)
    return buffer


def split_host_weights(cut: ExpertCut, kind: str, weights: dict[str, Any], *, device_type: str) -> TpExperts:
    """整层的主机权重（`chip_pieces` 的 `weights`）切成每颗芯粒一份、打包，放进镜像缓冲（设备上只有每颗那份）。逐片做：
    主机上同时多出来的是一片的 N 份（一层 397B 的 w13 FP8 每颗 0.25 GiB）。"""
    entries = _entries()
    pieces = [chip_pieces(cut, chip, kind, weights, entries) for chip in range(cut.chips)]
    buffers = {name: _mirror([piece[name] for piece in pieces], device_type=device_type) for name in pieces[0]}
    return TpExperts(cut=cut, kind=kind, **buffers)


def _host_weights(layer: Any, kind: str) -> dict[str, Any]:
    weights = {"w13": layer.w13_weight.detach(), "w2": layer.w2_weight.detach()}
    if kind == "fp8":
        weights["w13s"] = layer.w13_weight_scale_inv.detach().float()
        weights["w2s"] = layer.w2_weight_scale_inv.detach().float()
    return weights


def pack_layer(layer: Any) -> bool:
    """建在主机上的这一层专家：在主机上切、打包、上设备（`split_host_weights`），挂 `TP_EXPERTS`，主机上的几片换成设备上的 0 元素（放掉）。
    已经打过（随到随打包）回 False；打了回 True。FP8 的块 scale 还是建参数时的占位值（检查点缺片）点名拒。"""
    import torch

    from vllm_dope.errors import NotSupportedOnDope

    host: HostExperts | None = getattr(layer, HOST_EXPERTS, None)
    if host is None or getattr(layer, TP_EXPERTS, None) is not None:
        return False
    if getattr(layer, "apply_router_weight_on_input", False) or getattr(layer, "expert_map", None) is not None:
        raise NotSupportedOnDope(f"{host.prefix}：张量并行切 MoE 不收「路由权重乘在输入上」与专家并行")
    if any(getattr(layer, name, None) is not None for name in ("w13_bias", "w2_bias")):
        raise NotSupportedOnDope(f"{host.prefix}：张量并行切 MoE 还不收专家偏置")
    weights = _host_weights(layer, host.kind)
    if host.kind == "fp8":
        floor = torch.finfo(torch.float32).min
        for name in ("w13s", "w2s"):
            if bool((weights[name] == floor).any()):
                raise NotSupportedOnDope(f"{host.prefix}：专家的块 scale（{name}）有没装进来的（还是建参数时的占位值）")
    try:
        spec = split_host_weights(host.cut, host.kind, weights, device_type=host.device_type)
    except (TypeError, ValueError) as error:
        raise NotSupportedOnDope(f"{host.prefix}：张量并行切 MoE 打包每颗那份专家打不了：{error}") from error
    setattr(layer, TP_EXPERTS, spec)
    for name, buffer in spec.buffers().items():
        layer.__dict__[BUFFER_PREFIX + name] = buffer
    device = torch.device(host.device_type, 0)
    for name in _STACKS[host.kind]:
        param = getattr(layer, name)
        dtype = param.dtype
        param.data = torch.empty(0, dtype=dtype)  # 主机上那份放掉（别处还拿着这个 Parameter，读到的是 0 元素）
        setattr(layer, name, torch.nn.Parameter(torch.empty(0, dtype=dtype, device=device), requires_grad=False))
    return True


def pack_when_loaded(layer: Any, host: HostExperts) -> None:
    """装权重时随到随打包：包住几片参数上的 `weight_loader`（vLLM 的专家装载函数 `(param, loaded_weight, weight_name, shard_id, expert_id, …)`），
    按（参数, 分片, 专家）记账（整摞三维装进来的按每个专家都到了算），几片都到齐的那一刻 `pack_layer`。到不齐的（缺片、装载不走这个函数、假权重）
    留到方法的 `process_weights_after_loading` 再打。"""
    names = _STACKS[host.kind]
    experts = host.cut.experts
    want = {
        (name, shard, expert) for name in names for shard in _SHARDS[name.split("_", 1)[0]] for expert in range(experts)
    }
    params = {id(getattr(layer, name)): name for name in names}
    for name in names:
        param = getattr(layer, name)
        loader = getattr(param, "weight_loader", None)
        if not callable(loader) or getattr(loader, "_vllm_dope_tp_moe", False):
            continue

        @functools.wraps(loader)
        def counting(
            param: Any, loaded_weight: Any, *args: Any, loader: Callable[..., Any] = loader, **kwargs: Any
        ) -> Any:
            result = loader(param, loaded_weight, *args, **kwargs)
            shard = kwargs.get("shard_id", args[1] if len(args) > 1 else None)
            expert = kwargs.get("expert_id", args[2] if len(args) > 2 else None)
            name = params.get(id(param))
            full = getattr(loaded_weight, "dim", lambda: 0)() == 3
            if name is not None and result is not False and shard is not None and (full or expert is not None):
                for each in range(experts) if full else [int(expert or 0)]:
                    host.loaded.add((name, str(shard), each))
                if want <= host.loaded:
                    pack_layer(layer)
            return result

        counting._vllm_dope_tp_moe = True  # type: ignore[attr-defined]
        param.weight_loader = counting


def _hidden_inter(vllm_config: Any) -> tuple[int, int, int]:
    text = vllm_config.model_config.hf_text_config
    experts = int(getattr(text, "num_experts", 0) or getattr(text, "n_routed_experts", 0) or 0)
    return experts, int(text.hidden_size), int(getattr(text, "moe_intermediate_size", 0) or 0)


@functools.cache
def _methods() -> tuple[Any, Any]:
    from vllm_dope.layers.fused_moe_method import DopeFp8MoEMethod, DopeFusedMoEMethod

    return DopeFusedMoEMethod, DopeFp8MoEMethod


def host_construction(split: Sequence[str], vllm_config: Any, *, device_type: str, chips: int) -> Callable[[], None]:
    """切了 `moe` 时包住两个 MoE 方法（bf16 路线 B、FP8）的 `create_weights`：参数建在主机上（`torch.device("cpu")`），方法实例的
    `requires_device_loading` 置假（装载器加工时不把主机上的参数搬上设备），层上挂 `HostExperts`、包装载函数（`pack_when_loaded`）。
    回还原的函数（`tensor_parallel.host_construction` 出来时调）。没切 `moe` 什么也不做。"""
    if "moe" not in split:
        return lambda: None
    import torch

    from vllm_dope.errors import NotSupportedOnDope

    experts, hidden, inter = _hidden_inter(vllm_config)
    cut, why = expert_cut(experts, hidden, inter, chips)
    restore: list[tuple[Any, Any]] = []
    for method, kind in zip(_methods(), ("bf16", "fp8"), strict=True):
        original = method.__dict__.get("create_weights")
        inherited = method.create_weights

        @functools.wraps(inherited)
        def create_weights(
            self: Any, layer: Any, *args: Any, inherited: Any = inherited, kind: str = kind, **kwargs: Any
        ) -> Any:
            if cut is None:
                raise NotSupportedOnDope(f"张量并行要切 moe，{why}")
            if kind == "bf16" and getattr(self, "dope_route", None) != "route_b":
                raise NotSupportedOnDope(
                    "张量并行切 MoE 只接路线 B（选项 moe=route_b）：路线 A 逐专家读回主机、按整份权重算"
                )
            with torch.device("cpu"):
                result = inherited(self, layer, *args, **kwargs)
            self.requires_device_loading = False
            host = HostExperts(cut=cut, kind=kind, device_type=device_type, prefix=str(getattr(self, "prefix", "")))
            setattr(layer, HOST_EXPERTS, host)
            pack_when_loaded(layer, host)
            return result

        restore.append((method, original))
        setattr(method, "create_weights", create_weights)  # noqa: B010

    def undo() -> None:
        for method, original in restore:
            if original is None:
                delattr(method, "create_weights")
            else:
                setattr(method, "create_weights", original)  # noqa: B010

    return undo


def adopt(model: Any, chips: int) -> int:
    """装完模型之后核：每个 MoE 层（方法是本平台的两种之一）都切好了、每颗芯粒的份与切法一致；回切了的层数。没切的（构造时没建在主机上、没到打包那一步）点名拒。"""
    from vllm_dope.errors import NotSupportedOnDope

    methods = _methods()
    layers = 0
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if not isinstance(method, methods):
            continue
        spec: TpExperts | None = getattr(module, TP_EXPERTS, None)
        if spec is None:
            raise NotSupportedOnDope(
                f"张量并行要切 moe，{name} 的专家没有切开的份：切分的层构造时建在主机上、装完权重时打包再切（专家方法要是本平台的、选项 moe=route_b）"
            )
        if spec.cut.chips != chips:
            raise NotSupportedOnDope(f"{name} 的专家切成 {spec.cut.chips} 份，设备是 {chips} 颗")
        layers += 1
    return layers


# ───────────────────────── 前向 ─────────────────────────


def _padded_blocks(chips: int, rows: int, cols: int, like: Any) -> Any:
    """按芯粒分块的 `[N, rows, cols]`：块内连续，块距补到芯粒间搬运的 1 KiB 的整数倍、每块的起址对齐到 1 KiB（同 `tensor_parallel._padded_chip_blocks`）。
    XE1 每颗一行 64 × 2 B、XE2 256 × 2 B，都对不齐 1 KiB，行主序交换不了，所以不论行数都按芯粒分块。"""
    import torch

    from vllm_dope.tensor_parallel import _d2d

    align = _d2d().align
    element = like.element_size()
    unit = align // element
    stride = max(-(-(rows * cols) // unit) * unit, unit)
    flat = torch.empty(chips * stride + unit, dtype=like.dtype, device=like.device)
    skip = (-int(flat.data_ptr()) % align) // element
    return flat.as_strided((chips, rows, cols), (stride, cols, 1), storage_offset=flat.storage_offset() + skip)


def _broadcast_tables(tables: Any) -> None:
    """主机排的表经主机写只到了 chip0：显式广播到各颗（不靠核心在第一次读时自动补）。"""
    _broadcast_storages((tables.rows, tables.block_expert, tables.place, tables.count))


def _broadcast_storages(tables: Sequence[Any]) -> None:
    from vllm_dope import device

    seen: set[tuple[int, int]] = set()
    for table in tables:
        # 整块存储：kernel 按 64 B 一行做标量读，读的范围比表本身长（表的存储补到了整行）
        storage = table.untyped_storage()
        span = (int(storage.data_ptr()), int(storage.nbytes()))
        if span[1] and span not in seen:
            seen.add(span)
            device.tp_broadcast(*span)


def native_stats() -> dict[str, Any]:
    """原生件的账（拷贝）：`native`、`fallback` 是层次数，`reasons` 是不走原生的原因计数。"""
    return {
        "native": _NATIVE_STATS["native"],
        "fallback": _NATIVE_STATS["fallback"],
        "reasons": dict(_NATIVE_STATS["reasons"]),
    }


def reset_native_stats() -> None:
    _NATIVE_STATS["native"] = _NATIVE_STATS["fallback"] = 0
    _NATIVE_STATS["reasons"].clear()


def _fallback(reason: str) -> None:
    _NATIVE_STATS["fallback"] += 1
    _NATIVE_STATS["reasons"][reason] = _NATIVE_STATS["reasons"].get(reason, 0) + 1


def _native_moe() -> Any:
    """torch-dope 的 `native_moe`（带切开的专家的分段接口 `tp_plan` 一族）；没有回 None。"""
    try:
        from torch_dope import native_moe
    except ImportError:
        return None
    return native_moe if callable(getattr(native_moe, "tp_plan", None)) else None


def _span(tensor: Any) -> list[int]:
    """一整块（连续）张量的（起址，字节数）：成组发射里每颗都写的暂存，各颗声明同一段（之后各芯粒各异）。"""
    return [int(tensor.data_ptr()), int(tensor.numel()) * tensor.element_size()]


def _forward_native(spec: TpExperts, x: Any, topk_weights: Any, topk_ids: Any) -> Any:
    """原生件那条（模块文档「原生件」）：交回 `[T, H]`；不走回 None（记原因，调用方照旧走 FlagGems）。`x` 是连续的 `[T, H]`。"""
    import torch

    from vllm_dope.tensor_parallel import _chip_blocks, _exchange_back, _paired

    native = _native_moe()
    if native is None:
        _fallback("no_entry")
        return None
    cut = spec.cut
    chips = cut.chips
    plan = native.tp_plan(
        x, topk_weights, topk_ids, experts=cut.experts, inter=cut.expert_cols, inter_full=cut.inter, n2=cut.down_cols
    )
    if plan is None:
        _fallback("plan")
        return None
    tokens, device, dtype = int(x.shape[0]), x.device, x.dtype
    if plan.path == "decode":
        rows = plan.act_rows()
        hb = _padded_blocks(chips, rows, cut.expert_cols, x)
        tab = torch.empty(plan.tab_words, dtype=torch.int32, device=device)
        _paired(
            [blocks + [_span(tab)] for blocks in _chip_blocks(hb)],
            lambda chip: native.tp_gate_up(plan, x, spec.w13, topk_ids, hb[chip], tab),
        )
        h = torch.empty((rows, cut.inter), dtype=dtype, device=device)
        _exchange_back("XE1", hb, h)
        ob = _padded_blocks(chips, tokens, cut.down_cols, x)
        ysc = torch.empty((rows, cut.down_cols), dtype=dtype, device=device)
        _paired(
            [blocks + [_span(ysc)] for blocks in _chip_blocks(ob)],
            lambda chip: native.tp_down(plan, h, spec.w2, tab, topk_weights, ysc, ob[chip]),
        )
        out = torch.empty((tokens, cut.hidden), dtype=dtype, device=device)
        _exchange_back("XE2", ob, out)
        _NATIVE_STATS["native"] += 1
        return out
    tables = native.tp_prefill_tables(plan, topk_ids, topk_weights)
    if tables is None:
        _fallback("tables")
        return None
    if chips > 1:
        _broadcast_storages(tables.tensors())
    places = int(tables.places)
    hb = _padded_blocks(chips, places, cut.expert_cols, x)
    _paired(_chip_blocks(hb), lambda chip: native.tp_gup(plan, x, spec.w13, tables, hb[chip]))
    h = torch.empty((places, cut.inter), dtype=dtype, device=device)
    _exchange_back("XE1", hb, h)
    ys = torch.empty((places, cut.down_cols), dtype=dtype, device=device)
    _paired([[_span(ys)] for _ in range(chips)], lambda chip: native.tp_dnp(plan, h, spec.w2, tables, ys))
    ob = _padded_blocks(chips, plan.padded, cut.down_cols, x)
    _paired(_chip_blocks(ob), lambda chip: native.tp_comb(plan, ys, tables, ob[chip]))
    out = torch.empty((plan.padded, cut.hidden), dtype=dtype, device=device)
    _exchange_back("XE2", ob, out)
    _NATIVE_STATS["native"] += 1
    return out[:tokens]


def forward(spec: TpExperts, x: Any, topk_weights: Any, topk_ids: Any) -> Any:
    """切开的一层专家（模块文档「前向」）：交回 `[T, H]`（`x` 的 dtype），两颗以上芯粒上都是整行、复制。"""
    import torch

    from vllm_dope.tensor_parallel import _chip_blocks, _exchange_back, _paired

    cut = spec.cut
    chips = cut.chips
    rows_in = x.reshape(-1, x.shape[-1])
    if not rows_in.is_contiguous():
        rows_in = rows_in.contiguous()  # 在成组发射之外
    tokens = int(rows_in.shape[0])
    if tokens == 0:
        return torch.empty((tokens, cut.hidden), dtype=x.dtype, device=x.device)
    if NATIVE:
        if spec.kind == "bf16":
            done = _forward_native(spec, rows_in, topk_weights, topk_ids)
            if done is not None:
                return done
        else:
            _fallback("fp8")
    entries = _entries()
    out = torch.empty((tokens, cut.hidden), dtype=x.dtype, device=x.device)
    seg = entries["moe_segments"](
        rows_in,
        topk_weights,
        topk_ids,
        cut.experts,
        cut.expert_cols,
        cut.down_cols,
        host_tables=_broadcast_tables if chips > 1 else None,
    )
    rows = int(seg.rows)
    fp8 = spec.kind == "fp8"
    # gate_up：chip c 写 [N, rows, I/N] 的第 c 块
    hb = _padded_blocks(chips, rows, cut.expert_cols, rows_in)
    if fp8:
        gate_up = lambda chip: entries["moe_segment_gate_up_fp8"](seg, spec.w13, spec.w13s, None, spec.n13, hb[chip])
    else:
        gate_up = lambda chip: entries["moe_segment_gate_up"](seg, spec.w13, None, spec.n13, hb[chip])
    _paired(_chip_blocks(hb), gate_up)
    h = torch.empty((rows, cut.inter), dtype=x.dtype, device=x.device)
    _exchange_back("XE1", hb, h)
    # down（与加权求和）：chip c 写 [N, T, H/N] 的第 c 块
    ob = _padded_blocks(chips, tokens, cut.down_cols, rows_in)
    down_name = "moe_segment_down_fp8" if fp8 else "moe_segment_down"
    scales = (spec.w2, spec.w2s) if fp8 else (spec.w2,)
    if seg.path == "sorted":
        op = torch.empty((chips, rows, cut.down_cols), dtype=x.dtype, device=x.device)
        _paired(_chip_blocks(op), lambda chip: entries[down_name](seg, h, *scales, None, spec.n2, op[chip]))
        _paired(_chip_blocks(ob), lambda chip: entries["moe_segment_combine"](seg, op[chip], ob[chip]))
    else:
        _paired(_chip_blocks(ob), lambda chip: entries[down_name](seg, h, *scales, None, spec.n2, ob[chip]))
    _exchange_back("XE2", ob, out)
    return out


def layer_buffers(layer: Any) -> Iterator[tuple[str, Any]]:
    """层上挂着的切开的专家缓冲（名字，张量）。"""
    spec: TpExperts | None = getattr(layer, TP_EXPERTS, None)
    if spec is not None:
        yield from spec.buffers().items()
