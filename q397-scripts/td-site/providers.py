"""kernel 提供者表：一处查该走原生库还是照旧。

按（族、形状档、dtype、版式、行数）查：走原生库（dopekern 的哪个 kernel），还是照旧（Triton / FlagGems）。

线性层（``packed.py``）与 vLLM 的注意力后端都查这一处，不各写一份判据。

**数据**：每族一个文件 ``torch_dope/data/providers-<族>.json``，
由 ``tools/gen_providers.py`` 从板上 A / B 的结果生成，
带出处（证据目录、dopekern 的提交、输入的 sha256），不手写。读的时候核格式与出处：缺出处、认不得的提供者、
原生条目没写
kernel、同一个键两条，都拒（:class:`ProviderTableError`）。一族没有表就是表里什么都没有：全部照旧。

**键**：``tier``（形状档）、``dtype``、``layout``（权重或 KV 的版式）、``rows``（行数档：线性是行数，注意力是
``g1_items1``、``any`` 这样的字符串档）。

**录图与不录图两张表**：录进图的步只能按录图时就定的量选写法，所以有的族另出一张不录图用的表，族名多后缀
``-eager``（如 ``attn-eager``，可以按上下文分桶）；它与本族同一份档名规则，查哪张由调用方按这一步录不录图定。

**档名**只有一份规则：:data:`TIERS`（族 ⇒ 写法 ⇒ 模板）。:func:`tier_for` 按形状算档名
（规划器起服务前按切分后的形状预检原生库有没有这一档，也用它），:func:`parse_tier` 按同一份模板认档名；
读表时每条的 tier 都要认得，``lookup`` 可以直接给形状（内部走 ``tier_for``）。现在的写法：

- ``linear``：``k{k}_n{n}``（K 是输入维、N 是输出维，切分后的）；
- ``attn``：``decode_q{qpkv}``、``prefill_q{qpkv}_bq{bq}``、``prefill_q{qpkv}_bq{bq}_wide``、
  ``kvwrite_c{c}``——qpkv 是每卡 q 头数与 KV 头数之比（给 ``q_heads``、``kv_heads`` 就由它们算，
  要整除），bq 是预填的 q 块行数（``_wide`` 是 128 行那一档：插件在每条 query 都够长时才进，
  与同 bq 的窄档是两份 kernel），c 是 KV 写一次搬的头数；
- ``lfuse``（线性层融合：小算子并进相邻线性层的同一个 kernel）：
  ``qkv_k{k}_n{n}_d{d}``（qkv 带尾段：q/k 分头 RMSNorm、旋转与 KV 写并进 qkv）、
  ``addrms_qkv_k{k}_n{n}_d{d}``（再带输入那一处的加残差 RMSNorm）——k、n 是每颗芯粒那一份
  （n = (q 头 + 2 · KV 头) · 头宽，打包补齐前的真宽），d 是头宽；
  版式 ``panel_lbhnc``（权重打包版式、KV 按 LBHNC 紧排）。
- ``fused``：小算子，一种写法一个模板（``rms_n{n}``、``qkrope_d{d}_q{hq}_k{hk}``、``silu_d{d}`` 等，
  见 :data:`TIERS`），rows 是 token 档（``le1`` … ``le2048``、``gt2048``），见 ``native_fused``。
- ``moe``：``route_softmax_e{e}_k{k}``（路由：专家数、每 token 选几个；rows 是 token 档）、
  ``experts_h{h}_i{i}_e{e}_k{k}``（专家：隐藏宽、每颗芯粒的中间宽、专家数、k；rows 是这一步的 token 数），
  见 ``native_moe``。

**值**：:class:`Choice`——``Choice("native", <kernel 名>)`` 走原生、``Choice("triton", None)
`` 明确照旧（板上量过、原生不更快或没核过）；
表里没有这个键回 ``None``（也是照旧，只是没量过）。

**退回原因的共用键**：原生接线（线性层、注意力、融合、小算子、MoE）没走原生的原因一律记成 ASCII 键
``native:<族>.<原因>``（:func:`reason_key`），原因集合在 :data:`REASONS`，中文说明另放这一张表、按键查
（:func:`reason_text`）；哪个族要加新原因就加进 :data:`REASONS`。计数的形状也定在这里：:class:`NativeStats`，
``snapshot()`` 是 ``{"runs": {kernel: 次数}, "skipped": {键: 次数}}``。

**开关** ``TORCH_DOPE_NATIVE``（``_options.native_mode``）：``off`` 时一律回 ``None``；
``auto`` 与 ``only`` 都照表回——两者的差别在
拿到原生条目之后拿不到件时（见 ``dopekern.launch_kernel``）。
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
import string
import threading
from dataclasses import dataclass

from torch_dope import _options

TABLE_DIR = pathlib.Path(__file__).resolve().parent / "data"
FORMAT, VERSION = "torch-dope.providers", 1
KEY = ("tier", "dtype", "layout", "rows")
PROVIDERS = ("native", "triton")
SOURCE = ("evidence", "dopekern", "input_sha256", "generator")


# 档名的唯一一份规则：族 ⇒ 写法 ⇒ 模板（{名字} 是正整数）。算档名、认档名、读表都从这里来。
TIERS: dict[str, dict[str, str]] = {
    # 线性层：``linear`` 是 mm 本身（不给 op 时就是它）；
    # ``gate_up_silu`` 是 gate_up 带 SiLU 乘门的一次发射（n 是 gate 与 up 合起来的宽）
    "linear": {"linear": "k{k}_n{n}", "gate_up_silu": "gus_k{k}_n{n}"},
    "attn": {
        "decode": "decode_q{qpkv}",
        "prefill": "prefill_q{qpkv}_bq{bq}",
        "prefill_wide": "prefill_q{qpkv}_bq{bq}_wide",
        "kvwrite": "kvwrite_c{c}",
    },
    "lfuse": {
        "qkv": "qkv_k{k}_n{n}_d{d}",
        "addrms_qkv": "addrms_qkv_k{k}_n{n}_d{d}",
    },
    # 小算子（dopekern 的 kernels-fused）：档名带形状，q/k 与旋转一类带每 token 的头数
    # （每 token 的活与原生、Triton 两支的交叉点都随头数变）。见 native_fused。
    "fused": {
        "rms": "rms_n{n}",
        "addrms": "addrms_n{n}",
        "rms_wf32": "rms_wf32_n{n}",
        "addrms_wf32": "addrms_wf32_n{n}",
        "qknorm": "qknorm_d{d}_q{hq}_k{hk}",
        "qkrope": "qkrope_d{d}_q{hq}_k{hk}",
        "rope": "rope_neox_d{d}_r{r}_q{hq}_k{hk}",
        "rope_gptj": "rope_gptj_d{d}_r{r}_q{hq}_k{hk}",
        "mrope": "mrope_d{d}_r{r}_q{hq}_k{hk}",
        "mrope_il": "mrope_il_d{d}_r{r}_q{hq}_k{hk}",
        "silu": "silu_d{d}",
        "gelu_tanh": "gelu_tanh_d{d}",
        "gelu_erf": "gelu_erf_d{d}",
        "ln": "ln_n{n}",
        "ln_nobias": "ln_nobias_n{n}",
    },
    # MoE（dopekern 的 kernels-moe）：路由与专家各一种写法。见 native_moe。
    "moe": {
        "route_softmax": "route_softmax_e{e}_k{k}",
        "experts": "experts_h{h}_i{i}_e{e}_k{k}",
    },
}


class ProviderTableError(ValueError):
    """提供者表不合格式、缺出处或条目不对：点名是哪一族、哪一项。"""


def _fields(template: str) -> list[str]:
    return [name for _, name, _, _ in string.Formatter().parse(template) if name]


#: 不录图用的表的族名后缀（``attn-eager``）：档名规则同本族。
EAGER_SUFFIX = "-eager"


def _ops(family: str) -> dict[str, str]:
    ops = TIERS.get(family.removesuffix(EAGER_SUFFIX))
    if ops is None:
        raise ValueError(f"族 {family!r} 没有档名规则（有的族：{sorted(TIERS)}）")
    return ops


def _attn_shape(shape: dict) -> dict:
    """给了 q_heads、kv_heads 就算 qpkv（要整除；同时给了 qpkv 就要对得上）。"""
    if "q_heads" not in shape and "kv_heads" not in shape:
        return shape
    shape = dict(shape)
    q, kv = shape.pop("q_heads", None), shape.pop("kv_heads", None)
    for name, value in (("q_heads", q), ("kv_heads", kv)):
        _positive(name, value)
    if q % kv:
        raise ValueError(f"attn：q 头数 {q} 不是 KV 头数 {kv} 的整数倍")
    qpkv = q // kv
    if shape.setdefault("qpkv", qpkv) != qpkv:
        raise ValueError(f"attn：qpkv={shape['qpkv']} 与头数 {q} / {kv} 对不上")
    return shape


_DERIVE = {"attn": _attn_shape}


def _positive(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"档名的 {name} 要是正整数，是 {value!r}")


def tier_for(family: str, op: str | None = None, **shape: int) -> str:
    """形状 ⇒ 档名（提供者表的 tier 键）。

    ``tier_for("linear", k=4096, n=3072)`` ⇒ ``k4096_n3072``；
    ``tier_for("attn", "decode", q_heads=32, kv_heads=8)`` ⇒ ``decode_q4``；
    ``tier_for("attn", "prefill", qpkv=4, bq=16)`` ⇒ ``prefill_q4_bq16``；
    ``tier_for("attn", "kvwrite", c=8)`` ⇒ ``kvwrite_c8``。
    族只有一种写法、或有一种写法与族同名（``linear``）时 ``op`` 可以不给，取那一种。
    形状不全、多给、不是正整数、头数不整除都抛 ``ValueError``。
    """
    ops = _ops(family)
    if op is None:
        base = family.removesuffix(EAGER_SUFFIX)
        if base in ops:
            op = base
        elif len(ops) == 1:
            (op,) = ops
        else:
            raise ValueError(f"族 {family} 要给 op（{sorted(ops)}）")
    if op not in ops:
        raise ValueError(f"族 {family} 没有写法 {op!r}（{sorted(ops)}）")
    shape = _DERIVE.get(family.removesuffix(EAGER_SUFFIX), dict)(shape)
    fields = _fields(ops[op])
    missing, extra = [f for f in fields if f not in shape], sorted(set(shape) - set(fields))
    if missing or extra:
        raise ValueError(f"{family} {op} 的档名要 {fields}，缺 {missing}、多给 {extra}")
    for name in fields:
        _positive(name, shape[name])
    return ops[op].format(**shape)


def parse_tier(family: str, tier: str) -> tuple[str, dict[str, int]]:
    """档名 ⇒（写法，形状参数），按 :data:`TIERS` 的同一份模板认；认不得抛 ``ValueError``。"""
    for op, template in _ops(family).items():
        pattern = "".join(
            re.escape(text) + (f"(?P<{name}>[1-9][0-9]*)" if name else "")
            for text, name, _, _ in string.Formatter().parse(template)
        )
        m = re.fullmatch(pattern, tier)
        if m:
            return op, {k: int(v) for k, v in m.groupdict().items()}
    raise ValueError(f"族 {family} 没有档 {tier!r}（写法：{sorted(_ops(family).values())}）")


@dataclass(frozen=True)
class Choice:
    provider: str  # native | triton
    kernel: str | None  # 原生的 kernel 名；triton 时是 None
    #: 切段的写法（kernel 名带段数，如 ``attn_decode_seg_q4@2``）：序列长不小于它的序列才切，
    #: 部署时定死；别的写法是 None
    split_from: int | None = None


#: 原生接线没走原生的原因（键里的原因部分）与中文说明。键一律 ASCII，说明只在这里；各族按需取用。
REASONS: dict[str, str] = {
    # 通用名：各族同义就用同一个名
    "table_triton": "表里是 triton（板上量过，原生不更快或没核过）",
    "no_entry": "表里没有这一档",
    "library_missing": "torch-dope 没有原生接入，或没装原生库",
    "kernel_missing": "表说 native，但库里取不到这个件（库不认识它，或假后端没有参照）",
    "shape": "形态不在原生件的范围里",
    "dtype": "类型不是原生件收的那一种",
    "layout": "输入或打包权重的版式对不上",
    "rejected": "设备层在发射前拒了这一次的实参",
    # 线性层（linear）
    "rows_not_tier": "行数不在档里",
    "k_not_tier": "K 不在档里",
    "bias": "带偏置，原生件不收",
    "out_stride": "输出的列不连续，或多行时行距的字节数不是 64 的倍数",
    "tail_one_launch": "成组发射里一次调用只许一次发射：带尾的预填整段照旧走 Triton",
    "tail_triton": "预填的尾部几行照旧走 Triton（原生件只收整块的行数）",
    # 注意力（attn）
    "segmented_off": "表选了切段，切段没开",
    # 线性层融合（lfuse）：行数不在档里同线性层用 rows_not_tier
    "no_slots": "这一步没有槽位映射（不写 KV 的步），融合件里的 KV 写没法做",
    # MoE（moe）：带偏置的专家同线性层用 bias，行数不在档里用 rows_not_tier
    "tables": "路由的表（权重、专家号、tei）不是从头连续的 [T, k]，或指针不是 64 B 对齐",
    "route_kind": "路由器带偏置或分组，原生件还没有这一种",
    "capturing": "在录图：预填要把专家号读回主机排序，录图时不走",
}


def reason(family: str, name: str) -> str:
    """没走原生的原因的键 ``native:<族>.<名>``（ASCII）；名字不在 :data:`REASONS` 里抛错，防拼错。"""
    if name not in REASONS:
        raise ValueError(f"没有这个原因 {name!r}（有：{sorted(REASONS)}；新原因先加进 providers.REASONS）")
    return f"native:{family}.{name}"


def reason_text(key: str) -> str:
    """键 ⇒ 中文说明；不是 ``native:<族>.<原因>`` 的形状、或原因不认得，抛 ``ValueError``。"""
    match = re.fullmatch(r"native:([a-z0-9_-]+)\.([a-z0-9_]+)", key)
    if match is None:
        raise ValueError(f"原因的键要是 native:<族>.<原因>，是 {key!r}")
    if match.group(2) not in REASONS:
        raise ValueError(f"键 {key} 的原因不在 providers.REASONS 里")
    return REASONS[match.group(2)]


class NativeStats:
    """一条原生接线的账：发了哪些 kernel 几次、没走原生的原因几次。进程内计数，线程安全，不碰设备。

    ``snapshot()`` 的形状各族一致：``{"runs": {kernel: 次数}, "skipped": {"native:<族>.<原因>": 次数}}``。
    """

    def __init__(self, family: str, *, logger: logging.Logger | None = None) -> None:
        self.family = family
        self._logger = logger or logging.getLogger(__name__)
        self._lock = threading.Lock()
        self._runs: dict[str, int] = {}
        self._skipped: dict[str, int] = {}

    def ran(self, kernel: str) -> bool:
        """记发了一次 ``kernel``；第一次发它时记一行 INFO 日志（判卷据此核真走了哪几样），并回 ``True``。"""
        with self._lock:
            first = kernel not in self._runs
            self._runs[kernel] = self._runs.get(kernel, 0) + 1
        if first:
            self._logger.info("原生算子库：首次发 %s", kernel)
        return first

    def skip(self, name: str, n: int = 1) -> None:
        """记 ``n`` 次因 ``name``（:data:`REASONS` 里的原因）没走原生。"""
        key = reason(self.family, name)
        with self._lock:
            self._skipped[key] = self._skipped.get(key, 0) + n

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {"runs": dict(self._runs), "skipped": dict(self._skipped)}

    def reset(self) -> None:
        with self._lock:
            self._runs.clear()
            self._skipped.clear()


_lock = threading.Lock()
_tables: dict[str, dict[tuple, Choice]] = {}


def clear_cache() -> None:
    """丢掉读过的表（换了表文件、测试换了 TABLE_DIR 之后用）。"""
    with _lock:
        _tables.clear()


def _parse(family: str, doc: dict) -> dict[tuple, Choice]:
    where = f"提供者表 {family}"
    if doc.get("format") != FORMAT or doc.get("version") != VERSION:
        raise ProviderTableError(
            f"{where}：格式要是 {FORMAT} {VERSION}，是 {doc.get('format')!r} {doc.get('version')!r}"
        )
    if doc.get("family") != family:
        raise ProviderTableError(f"{where}：文件里写的族是 {doc.get('family')!r}")
    source = doc.get("source") or {}
    missing = [k for k in SOURCE if not source.get(k)]
    if missing:
        raise ProviderTableError(
            f"{where}：缺出处 {missing}（表由 tools/gen_providers.py 从板上 A / B 的结果生成，不手写）"
        )
    out: dict[tuple, Choice] = {}
    for at, entry in enumerate(doc.get("entries", [])):
        if set(entry) - {*KEY, "provider", "kernel", "split_from"} or any(k not in entry for k in KEY):
            raise ProviderTableError(
                f"{where} 第 {at} 条：键要恰好是 {KEY} 加 provider、kernel（切段的再加 split_from）"
            )
        provider, kernel = entry.get("provider"), entry.get("kernel")
        if provider not in PROVIDERS:
            raise ProviderTableError(f"{where} 第 {at} 条：认不得的提供者 {provider!r}（只收 {PROVIDERS}）")
        if (provider == "native") != bool(kernel):
            raise ProviderTableError(f"{where} 第 {at} 条：native 要写 kernel 名，triton 不写")
        split_from = entry.get("split_from")
        if "@" in str(kernel or ""):
            if isinstance(split_from, bool) or not isinstance(split_from, int) or split_from < 1:
                raise ProviderTableError(
                    f"{where} 第 {at} 条：切段的 {kernel} 要写 split_from（≥ 1 的整数），是 {split_from!r}"
                )
        elif "split_from" in entry:
            raise ProviderTableError(f"{where} 第 {at} 条：只有切段的写法（kernel 名带 @段数）写 split_from")
        try:
            parse_tier(family, entry["tier"])
        except ValueError as e:
            raise ProviderTableError(f"{where} 第 {at} 条：{e}") from None
        key = tuple(entry[k] for k in KEY)
        if key in out:
            raise ProviderTableError(f"{where} 第 {at} 条：键 {key} 出现两次")
        out[key] = Choice(provider, kernel or None, split_from)
    return out


def _table(family: str) -> dict[tuple, Choice]:
    with _lock:
        if family not in _tables:
            path = TABLE_DIR / f"providers-{family}.json"
            _tables[family] = (
                _parse(family, json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else {}
            )
        return _tables[family]


def lookup(
    family: str,
    *,
    dtype: str,
    layout: str,
    rows: int | str,
    tier: str | None = None,
    op: str | None = None,
    mode: str | None = None,
    **shape: int,
) -> Choice | None:
    """查表：``Choice`` 或 ``None``（表里没有，照旧）。``mode`` 不给就读 ``TORCH_DOPE_NATIVE``。

    档给 ``tier``（要是 :data:`TIERS` 认得的写法），或直接给形状（``op`` 与形状参数，
    走 :func:`tier_for`），二选一。
    """
    if tier is None:
        tier = tier_for(family, op, **shape)
    elif op is not None or shape:
        raise ValueError("lookup：tier 与形状（op、形状参数）只给一样")
    else:
        parse_tier(family, tier)
    mode = mode or _options.native_mode()
    if mode == "off":
        return None
    return _table(family).get((tier, dtype, layout, rows))
