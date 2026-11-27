import pathlib, sys
root = pathlib.Path(sys.argv[1])
p = root / "vllm_dope/layer_order_load.py"; s = p.read_text()

old_doc_tail = '''只在「装载策略没指定或是 lazy、没给本地专家号」时换（`eager`、`torchao`、`prefetch` 与专家并行的跳读照旧走上游）；不是 `placement="tp"` 或没切任何族时
什么也不做。只在这一段里换、出来就还原（异常也还原）。
"""'''
new_doc_tail = '''只在「装载策略没指定或是 lazy、没给本地专家号」时换（`eager`、`torchao`、`prefetch` 与专家并行的跳读照旧走上游）；不是 `placement="tp"` 或没切任何族时
什么也不做。只在这一段里换、出来就还原（异常也还原）。

**预读下一层**（环境变量 `VLLM_DOPE_LOAD_PREFETCH`，缺省 1 层，0 关）：读第 i 层时，一个后台线程按分片头里的偏移对第 i+1 层的张量所在的字节段发
`posix_fadvise(WILLNEED)`，让内核先把它们读进页缓存；主线程这一层的打包、上设备（CPU 与 DMA）与下一层的读盘重叠。只是提示：页被挤掉了照样从盘上读，
交出的张量与次序都不变。页缓存里多出来的至多是一层（397B 约 6.8 GB），可回收。

**分段计时**（环境变量 `VLLM_DOPE_LOAD_PROFILE=1`）：每层记一行——读张量（`get_tensor`，含缺页读盘）、交出去之后装载函数用掉的时间（其中专家打包、
稠密层打包、往设备上写各多少），每 10 层与最后汇总一次。缺省关，关着时除了两个时间戳什么也不做。
"""'''
assert old_doc_tail in s; s = s.replace(old_doc_tail, new_doc_tail)

old_imp = '''import contextlib
import re
from collections.abc import Generator, Iterator, Sequence
from typing import Any

__all__ = ["layer_ordered_names", "ordered_loading", "ordered_safetensors_iterator"]
'''
new_imp = '''import contextlib
import json
import os
import re
import struct
import threading
import time
from collections.abc import Generator, Iterator, Sequence
from typing import Any

__all__ = ["layer_ordered_names", "ordered_loading", "ordered_safetensors_iterator", "profile_add", "tensor_spans"]

#: 分段计时开不开（模块文档「分段计时」）。
PROFILE = os.environ.get("VLLM_DOPE_LOAD_PROFILE", "0") not in ("", "0")
#: 预读几层（模块文档「预读下一层」）。
PREFETCH_ENV = "VLLM_DOPE_LOAD_PREFETCH"

#: 分段计时的累计（名字 → [秒, 字节]）：别的模块（专家打包、稠密层打包、往设备上写）经 `profile_add` 记进来。
_TOTALS: dict[str, list[float]] = {}
_TOTALS_LOCK = threading.Lock()


def profile_add(name: str, seconds: float, nbytes: int = 0) -> None:
    """记一笔（`PROFILE` 关着时什么也不做）。"""
    if not PROFILE:
        return
    with _TOTALS_LOCK:
        entry = _TOTALS.setdefault(name, [0.0, 0])
        entry[0] += seconds
        entry[1] += nbytes


@contextlib.contextmanager
def profiled(name: str, nbytes: int = 0) -> Iterator[None]:
    """`with profiled("名字")`：这一段的墙钟记进 `name`（`PROFILE` 关着时不计时）。"""
    if not PROFILE:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        profile_add(name, time.perf_counter() - start, nbytes)


def _snapshot() -> dict[str, tuple[float, int]]:
    with _TOTALS_LOCK:
        return {name: (entry[0], int(entry[1])) for name, entry in _TOTALS.items()}


def _profile_line(head: str, now: dict[str, tuple[float, int]], before: dict[str, tuple[float, int]], wall: float) -> str:
    parts = [f"{head} 墙钟 {wall:.1f} s"]
    for name in ("read", "consume", "moe_pack", "dense_pack", "upload", "prefetch"):
        seconds, nbytes = now.get(name, (0.0, 0))
        seconds0, nbytes0 = before.get(name, (0.0, 0))
        if seconds - seconds0 > 0 or nbytes - nbytes0 > 0:
            gib = (nbytes - nbytes0) / (1 << 30)
            parts.append(f"{name} {seconds - seconds0:.1f} s" + (f"（{gib:.2f} GiB）" if nbytes - nbytes0 else ""))
    return "；".join(parts)


def tensor_spans(path: str) -> dict[str, tuple[int, int]]:
    """safetensors 分片里每个张量的（文件内起点，字节数）：只读分片头（8 字节小端长度 + JSON），不读张量。"""
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    base = 8 + length
    spans: dict[str, tuple[int, int]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, stop = (int(offset) for offset in entry["data_offsets"])
        spans[name] = (base + start, stop - start)
    return spans


def _merged(spans: Sequence[tuple[int, int]], gap: int = 1 << 20) -> list[tuple[int, int]]:
    """（起点，字节数）按起点排、隔得不远（`gap` 以内）的并成一段。"""
    merged: list[list[int]] = []
    for start, size in sorted(spans):
        if merged and start <= merged[-1][0] + merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], start + size - merged[-1][0])
        else:
            merged.append([start, size])
    return [(start, size) for start, size in merged]


class _Prefetcher:
    """后台线程：按组把（分片，字节段）发 `posix_fadvise(WILLNEED)`（模块文档「预读下一层」）。出错（平台没有 fadvise、文件打不开）就停，不影响装载。"""

    def __init__(self, groups: Sequence[dict[str, list[tuple[int, int]]]], depth: int) -> None:
        self.groups, self.depth = groups, depth
        self.wanted = -1
        self.done = -1
        self.cond = threading.Condition()
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="vllm-dope-prefetch", daemon=True)
        self.thread.start()

    def want(self, current: int) -> None:
        """主线程开始读第 `current` 组：预读到第 `current + depth` 组。"""
        with self.cond:
            self.wanted = max(self.wanted, min(current + self.depth, len(self.groups) - 1))
            self.cond.notify()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify()

    def _run(self) -> None:
        fadvise = getattr(os, "posix_fadvise", None)
        if fadvise is None:
            return
        while True:
            with self.cond:
                while not self.closed and self.done >= self.wanted:
                    self.cond.wait()
                if self.closed:
                    return
                index = self.done + 1
            start = time.perf_counter()
            nbytes = 0
            try:
                for path, spans in self.groups[index].items():
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        for offset, size in _merged(spans):
                            fadvise(fd, offset, size, os.POSIX_FADV_WILLNEED)
                            nbytes += size
                    finally:
                        os.close(fd)
            except OSError:
                return
            profile_add("prefetch", time.perf_counter() - start, nbytes)
            with self.cond:
                self.done = index
'''
assert old_imp in s; s = s.replace(old_imp, new_imp)

old_loop = '''    order = layer_ordered_names(files, keys_of)
    logger.info("vllm-dope：按层的次序读检查点：%d 个分片、%d 个张量（同一时刻在途的只有一层）", len(files), len(order))
    remaining: dict[str, int] = {}
    for path, _ in order:
        remaining[path] = remaining.get(path, 0) + 1
    handles: dict[str, tuple[contextlib.ExitStack, Any]] = {}
    try:
        last_group: tuple[int, str, int] | None = None
        groups = 0
        for path, name in order:
            group = _group(name)
            if group != last_group:
                groups += 1
                last_group = group
                if group[0] == 1 and group[2] % 10 == 0:
                    logger.info("vllm-dope：读检查点到 %s%d（第 %d 组）", group[1], group[2], groups)
            if path not in handles:
                stack = contextlib.ExitStack()
                handles[path] = (stack, stack.enter_context(safe_open(path, framework="pt")))
            yield name, handles[path][1].get_tensor(name)
            remaining[path] -= 1
            if remaining[path] == 0:  # 交完（装载函数已经拷走）再关：mmap 读过的页算进进程的文件页 RSS，留着开会让 RSS 随读过的分片涨
                handles.pop(path)[0].close()
    finally:
        for stack, _ in handles.values():
            stack.close()
'''
new_loop = '''    order = layer_ordered_names(files, keys_of)
    depth = max(0, int(os.environ.get(PREFETCH_ENV, "1") or 0))
    logger.info(
        "vllm-dope：按层的次序读检查点：%d 个分片、%d 个张量（同一时刻在途的只有一层）；预读 %d 层%s",
        len(files),
        len(order),
        depth,
        "；分段计时开" if PROFILE else "",
    )
    remaining: dict[str, int] = {}
    for path, _ in order:
        remaining[path] = remaining.get(path, 0) + 1
    prefetcher: _Prefetcher | None = None
    group_index: list[int] = []
    if depth:
        spans_of: dict[str, dict[str, tuple[int, int]]] = {}
        groups_spans: list[dict[str, list[tuple[int, int]]]] = []
        last: tuple[int, str, int] | None = None
        try:
            for path, name in order:
                group = _group(name)
                if group != last:
                    groups_spans.append({})
                    last = group
                if path not in spans_of:
                    spans_of[path] = tensor_spans(path)
                span = spans_of[path].get(name)
                if span is not None:
                    groups_spans[-1].setdefault(path, []).append(span)
                group_index.append(len(groups_spans) - 1)
            prefetcher = _Prefetcher(groups_spans, depth)
        except (OSError, ValueError, KeyError, struct.error) as error:
            logger.info("vllm-dope：预读关掉（分片头读不了：%s）", error)
            prefetcher, group_index = None, []
    handles: dict[str, tuple[contextlib.ExitStack, Any]] = {}
    started = time.perf_counter()
    group_started, group_before = started, _snapshot()
    try:
        last_group: tuple[int, str, int] | None = None
        groups = 0
        for position, (path, name) in enumerate(order):
            group = _group(name)
            if group != last_group:
                if PROFILE and last_group is not None:
                    now, clock = _snapshot(), time.perf_counter()
                    logger.info("vllm-dope：装载分段 %s", _profile_line(f"{last_group[1]}{last_group[2]}", now, group_before, clock - group_started))
                    group_started, group_before = clock, now
                groups += 1
                last_group = group
                if prefetcher is not None:
                    prefetcher.want(group_index[position])
                if group[0] == 1 and group[2] % 10 == 0:
                    logger.info("vllm-dope：读检查点到 %s%d（第 %d 组）", group[1], group[2], groups)
                    if PROFILE:
                        logger.info("vllm-dope：装载分段累计 %s", _profile_line("到此", _snapshot(), {}, time.perf_counter() - started))
            if path not in handles:
                stack = contextlib.ExitStack()
                handles[path] = (stack, stack.enter_context(safe_open(path, framework="pt")))
            if PROFILE:
                start = time.perf_counter()
                tensor = handles[path][1].get_tensor(name)
                profile_add("read", time.perf_counter() - start, int(tensor.numel()) * int(tensor.element_size()))
                start = time.perf_counter()
                yield name, tensor
                del tensor
                profile_add("consume", time.perf_counter() - start)
            else:
                yield name, handles[path][1].get_tensor(name)
            remaining[path] -= 1
            if remaining[path] == 0:  # 交完（装载函数已经拷走）再关：mmap 读过的页算进进程的文件页 RSS，留着开会让 RSS 随读过的分片涨
                handles.pop(path)[0].close()
        if PROFILE:
            now = _snapshot()
            if last_group is not None:
                logger.info("vllm-dope：装载分段 %s", _profile_line(f"{last_group[1]}{last_group[2]}", now, group_before, time.perf_counter() - group_started))
            logger.info("vllm-dope：装载分段累计 %s", _profile_line("全部", now, {}, time.perf_counter() - started))
    finally:
        if prefetcher is not None:
            prefetcher.close()
        for stack, _ in handles.values():
            stack.close()
'''
assert old_loop in s; s = s.replace(old_loop, new_loop)
p.write_text(s)

# device.tp_upload
d = root / "vllm_dope/device.py"; t = d.read_text()
old_up = '''    from dopeadapter import eager

    eager.current().upload_at(addr, data, chip=chip)
'''
new_up = '''    from dopeadapter import eager

    from vllm_dope.layer_order_load import profiled

    with profiled("upload", int(getattr(data, "nbytes", 0) or 0)):
        eager.current().upload_at(addr, data, chip=chip)
'''
assert t.count(old_up) == 1; t = t.replace(old_up, new_up); d.write_text(t)

# tp_moe.pack_layer timing
m = root / "vllm_dope/tp_moe.py"; u = m.read_text()
old_m = '''    try:
        spec = split_host_weights(host.cut, host.kind, weights, device_type=host.device_type)
    except (TypeError, ValueError) as error:'''
new_m = '''    try:
        from vllm_dope.layer_order_load import profiled

        with profiled("moe_pack"):
            spec = split_host_weights(host.cut, host.kind, weights, device_type=host.device_type)
    except (TypeError, ValueError) as error:'''
assert u.count(old_m) == 1; u = u.replace(old_m, new_m); m.write_text(u)

# tensor_parallel.pack_when_loaded -> pack_host_layer timing
q = root / "vllm_dope/tensor_parallel.py"; v = q.read_text()
old_q = '''                host_bytes = sum(int(each.numel()) * int(each.element_size()) for each in params)
                pack_host_layer(layer, host)'''
new_q = '''                host_bytes = sum(int(each.numel()) * int(each.element_size()) for each in params)
                from vllm_dope.layer_order_load import profiled

                with profiled("dense_pack", host_bytes):
                    pack_host_layer(layer, host)'''
assert v.count(old_q) == 1; v = v.replace(old_q, new_q); q.write_text(v)
print("ok")
