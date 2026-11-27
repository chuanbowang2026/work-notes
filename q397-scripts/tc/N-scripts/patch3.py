import pathlib, sys
root = pathlib.Path(sys.argv[1])
p = root / "vllm_dope/layer_order_load.py"; s = p.read_text()

old_doc = '''**分段计时**（环境变量 `VLLM_DOPE_LOAD_PROFILE=1`）'''
new_doc = '''**后台上设备**（环境变量 `VLLM_DOPE_LOAD_ASYNC_UPLOAD`，缺省开，0 关）：交张量这一段里，切开的权重往各芯粒写（`vllm_dope.device.tp_upload`）
交给一条后台线程按次序做，主线程接着装下一批张量、在主机上打包。npu5 真板 397B 一层约 15 s：往设备上写 7.6 s（6.8 GiB，约 0.9 GiB/s）、
主机上装张量与打包约 7.4 s，原来是串着的。写设备的仍只有这一条线程、按提交次序（核心的会话锁本来就把碰设备的活排成一条），主线程别的碰设备的活
照旧取会话锁；在途的字节封顶（`VLLM_DOPE_LOAD_ASYNC_UPLOAD_MIB`，缺省 3072 MiB），到顶了主线程等。交完最后一个张量、回到装载器做加工之前
等后台写完（出了错在这里、或下一次提交时报）；之后（加工时才打的层、词表头）照旧当场写。

**分段计时**（环境变量 `VLLM_DOPE_LOAD_PROFILE=1`）'''
assert old_doc in s; s = s.replace(old_doc, new_doc)

old_anchor = '''class _Prefetcher:'''
new_cls = '''#: 后台上设备（模块文档「后台上设备」）。
ASYNC_UPLOAD_ENV = "VLLM_DOPE_LOAD_ASYNC_UPLOAD"
ASYNC_UPLOAD_MIB_ENV = "VLLM_DOPE_LOAD_ASYNC_UPLOAD_MIB"


class _Uploader:
    """一条后台线程按提交次序执行写设备的活（无参的可调用），在途字节封顶。第一个错记下，下一次 `submit` 或 `drain` 时报。"""

    def __init__(self, cap_bytes: int) -> None:
        import collections

        self.cap = max(1, cap_bytes)
        self.items: collections.deque[tuple[Any, int]] = collections.deque()
        self.inflight = 0
        self.busy = False
        self.error: BaseException | None = None
        self.closed = False
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, name="vllm-dope-upload", daemon=True)
        self.thread.start()

    def _raise(self) -> None:
        if self.error is not None:
            error, self.error = self.error, None
            raise RuntimeError(f"后台上设备出错：{error}") from error

    def submit(self, work: Any, nbytes: int) -> None:
        start = time.perf_counter()
        with self.cond:
            self._raise()
            while self.inflight and self.inflight + nbytes > self.cap and self.error is None:
                self.cond.wait()
            self._raise()
            self.items.append((work, nbytes))
            self.inflight += nbytes
            self.cond.notify_all()
        profile_add("upload_wait", time.perf_counter() - start)

    def drain(self) -> None:
        start = time.perf_counter()
        with self.cond:
            while (self.items or self.busy) and self.error is None:
                self.cond.wait()
            self._raise()
        profile_add("upload_wait", time.perf_counter() - start)

    def close(self) -> None:
        """等在途的写做完（出错也等：不丢下做了一半的写），停线程。"""
        with self.cond:
            while self.items or self.busy:
                if self.error is not None:
                    self.items.clear()
                    self.inflight = 0
                    break
                self.cond.wait()
            self.closed = True
            self.cond.notify_all()
        self.thread.join()

    def _run(self) -> None:
        while True:
            with self.cond:
                while not self.items and not self.closed:
                    self.cond.wait()
                if not self.items:
                    return
                work, nbytes = self.items.popleft()
                self.busy = True
            try:
                work()
            except BaseException as error:  # noqa: BLE001  记下，主线程报
                with self.cond:
                    if self.error is None:
                        self.error = error
            finally:
                with self.cond:
                    self.busy = False
                    self.inflight -= nbytes
                    self.cond.notify_all()


#: 交张量这一段里开着的后台上设备（`ordered_safetensors_iterator` 建、交完等空后撤）。
_UPLOADER: _Uploader | None = None


def submit_upload(work: Any, nbytes: int) -> bool:
    """有开着的后台上设备就交给它（回 True），没有回 False（调用方当场做）。只给主线程调。"""
    uploader = _UPLOADER
    if uploader is None or threading.current_thread() is uploader.thread:
        return False
    uploader.submit(work, nbytes)
    return True


class _Prefetcher:'''
assert s.count(old_anchor) == 1; s = s.replace(old_anchor, new_cls)

old_try = '''    handles: dict[str, tuple[contextlib.ExitStack, Any]] = {}
    started = time.perf_counter()
    group_started, group_before = started, _snapshot()
    try:'''
new_try = '''    handles: dict[str, tuple[contextlib.ExitStack, Any]] = {}
    started = time.perf_counter()
    group_started, group_before = started, _snapshot()
    global _UPLOADER
    uploader: _Uploader | None = None
    if os.environ.get(ASYNC_UPLOAD_ENV, "1") != "0":
        uploader = _Uploader(int(os.environ.get(ASYNC_UPLOAD_MIB_ENV, "3072") or 3072) << 20)
        _UPLOADER = uploader
    try:'''
assert s.count(old_try) == 1; s = s.replace(old_try, new_try)

old_end = '''            if remaining[path] == 0:  # 交完（装载函数已经拷走）再关：mmap 读过的页算进进程的文件页 RSS，留着开会让 RSS 随读过的分片涨
                handles.pop(path)[0].close()
        if PROFILE:'''
new_end = '''            if remaining[path] == 0:  # 交完（装载函数已经拷走）再关：mmap 读过的页算进进程的文件页 RSS，留着开会让 RSS 随读过的分片涨
                handles.pop(path)[0].close()
        if uploader is not None:
            uploader.drain()  # 回到装载器做加工之前，后台的写都做完
        if PROFILE:'''
assert s.count(old_end) == 1; s = s.replace(old_end, new_end)

old_fin = '''    finally:
        if prefetcher is not None:
            prefetcher.close()'''
new_fin = '''    finally:
        if uploader is not None:
            _UPLOADER = None
            uploader.close()
        if prefetcher is not None:
            prefetcher.close()'''
assert s.count(old_fin) == 1; s = s.replace(old_fin, new_fin)
s = s.replace('for name in ("read", "consume", "moe_pack", "dense_pack", "upload", "prefetch"):', 'for name in ("read", "consume", "moe_pack", "dense_pack", "upload", "upload_wait", "prefetch"):')
s = s.replace('__all__ = ["layer_ordered_names", "ordered_loading", "ordered_safetensors_iterator", "profile_add", "tensor_spans"]',
              '__all__ = [\n    "layer_ordered_names",\n    "ordered_loading",\n    "ordered_safetensors_iterator",\n    "profile_add",\n    "submit_upload",\n    "tensor_spans",\n]')
p.write_text(s)

d = root / "vllm_dope/device.py"; t = d.read_text()
old_up = '''    from vllm_dope.layer_order_load import profiled

    with profiled("upload", int(getattr(data, "nbytes", 0) or 0)):
        eager.current().upload_at(addr, data, chip=chip)
'''
new_up = '''    from vllm_dope.layer_order_load import profiled, submit_upload

    device = eager.current()
    nbytes = int(getattr(data, "nbytes", 0) or 0)

    def write() -> None:
        with profiled("upload", nbytes):
            device.upload_at(addr, data, chip=chip)

    # 按层装载交张量的那一段里交给后台线程按次序写（`vllm_dope.layer_order_load` 的「后台上设备」）；`data` 跟着这一项，写完才放
    if not submit_upload(write, nbytes):
        write()
'''
assert t.count(old_up) == 1; t = t.replace(old_up, new_up); d.write_text(t)
print("ok")
