"""准入审计的拦截点：``JITFunction.run`` 的替身，不编译，返回一个只会记录的 ``StubKernel``。

FlagGems 的 ``libentry`` 与 ``LibTuner`` 在这个拦截下照常走（首次 ``LibEntry.run → LibTuner.run →
Heuristics.run → JITFunction.run``，之后每次 ``LibEntry.run → kernel[grid](*全部实参)``）；
替身两条路都记得到，
kernel、签名、constexpr、网格、实参版式五样齐全。只挂 Triton 的 ``knobs.runtime`` 钩子拿不全
（没有网格与实参，LibEntry 命中时不触发），用返回值跳过编译还会让 LibEntry 把 ``None`` 当 kernel 缓存下来。

代价是用了 Triton 3.7.1 的私有接口（``device_caches``、``_pack_args``）：版本钉死，升版要重核，
版本不符就拒绝拦截。另有三个前提，进 ``capture()`` 时核：

1. 每个 kernel 只能有一个配置：基准测试入口（``triton.testing.do_bench``、``do_bench_cudagraph``、
   驱动的 ``get_benchmarker``）一被调用就抛 ``AuditError`` 点名 kernel，**不**换成「调一次」
   （那会对每个配置各编译、各审一遍，一次 impl 的 kernel 数被配置数放大）；
2. ``flag_gems.config.use_c_extension`` 必须为假：C++ 发射绕过 JITFunction，完全拦不到；
3. 要有激活的 Triton driver（给出目标与后端，binder 要它）。

不支持用发射返回值的 op（``triangular_solve``、``_foreach_*`` 一类，一期候选里没有）：
它们读 ``compiled.run`` 等
属性，替身上没有，会在 impl 里抛 ``AttributeError``，审计记成 impl 抛异常的拒。
"""

import contextlib
import sys

from torch_dope import audit

PINNED_TRITON = "3.7.1"


def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def describe(arg) -> dict:
    """一个发射实参的版式。

    张量（含 FlagGems 的 ``StridedBuffer``）有 dtype、shape、stride、``data_ptr`` 对 64 取余；标量有值。
    """
    if hasattr(arg, "data_ptr"):
        stride = arg.stride() if callable(getattr(arg, "stride", None)) else getattr(arg, "strides", None)
        return {
            "kind": "tensor",
            "dtype": str(getattr(arg, "dtype", None)).replace("torch.", ""),
            "shape": tuple(getattr(arg, "shape", ())),
            "stride": None if stride is None else tuple(stride),
            "ptr_mod64": arg.data_ptr() % 64,
        }
    return {"kind": "scalar", "value": _plain(arg)}


class StubKernel:
    """``JITFunction.run`` 替身的返回值：不是 CompiledKernel，只在 ``kernel[grid](*args)`` 时记录一次发射。

    LibEntry 会把它缓存起来，之后别的样本命中缓存，拿到的还是这一个：所以发射记进**现在这一次**
    ``capture()`` 的列表（问拦截点要），不是造它的那一次的；不在任何 ``capture()`` 里被调到是错误，不静默。
    """

    def __init__(self, fn, signature, constexprs, attrs, options, interceptor):
        self.fn, self.signature, self.constexprs = fn, signature, constexprs
        self.attrs, self.options, self._interceptor = attrs, options, interceptor

    def __getitem__(self, grid):
        def record(*args, **_):
            x, y, z = (tuple(grid) + (1, 1, 1))[:3]
            self._interceptor.running().append(
                audit.Launch(
                    kernel=self.fn,
                    name=self.fn.fn.__name__,
                    grid=(x, y, z),
                    signature=dict(self.signature),
                    constexprs=dict(self.constexprs),
                    attrs=dict(self.attrs),
                    options={
                        key: _plain(getattr(self.options, key, None)) for key in ("num_warps", "num_stages")
                    },
                    args=tuple(describe(arg) for arg in args),
                )
            )

        return record


def _kernel_name_from_stack() -> str:
    """基准测试是从某个 Autotuner（LibTuner）里调进来的：往上找它，取它包着的 kernel 的名字。"""
    frame = sys._getframe(2)
    for _ in range(12):
        if frame is None:
            break
        owner = frame.f_locals.get("self")
        base = getattr(owner, "base_fn", None)
        if base is not None:
            return getattr(getattr(base, "fn", base), "__name__", repr(base))
        frame = frame.f_back
    return "（认不出是哪个 kernel）"


def _raise_for_benchmark(*_, **__):
    raise audit.AuditError(
        f"kernel {_kernel_name_from_stack()} 有多个配置（触发了基准测试）："
        "审计要求每个 kernel 单配置（FlagGems 本地分支的 _dope/tune_configs.yaml，内联配置要改成一个）"
    )


class TritonStubInterceptor:
    """``capture()`` 交出本次发射的列表；退出时还原被换掉的所有东西。不可重入。"""

    def __init__(self) -> None:
        self._busy = False
        self._launches: list | None = None

    def running(self) -> list:
        """现在这一次 ``capture()`` 的发射列表；没有在跑的 ``capture()`` 就是错误。"""
        if self._launches is None:
            raise audit.AuditError(
                "审计的替身 kernel 在 capture() 之外被调到：它是拦截时缓存下来的，不是真的 kernel，"
                "不会发射（FlagGems 的 LibEntry 缓存还留着它？）"
            )
        return self._launches

    @staticmethod
    def _check(triton) -> None:
        if triton.__version__ != PINNED_TRITON:
            raise audit.AuditUnavailable(
                f"拦截用了 Triton {PINNED_TRITON} 的私有接口，现在装的是 {triton.__version__}：升版要重核"
            )
        flag_gems = sys.modules.get("flag_gems")
        if getattr(getattr(flag_gems, "config", None), "use_c_extension", False):
            raise audit.AuditError("flag_gems.config.use_c_extension 为真：C++ 发射绕过 JITFunction，拦不到")

    @contextlib.contextmanager
    def capture(self):
        import triton
        import triton.testing as testing
        from triton import knobs
        from triton.runtime import driver
        from triton.runtime.jit import JITFunction

        if self._busy:
            raise audit.AuditError("拦截点不可重入：上一次 capture() 还没退出")
        self._check(triton)
        try:
            active = driver.active
        except Exception as error:
            raise audit.AuditUnavailable(
                f"没有激活的 Triton driver（要装 triton-dope、设备层已开）：{type(error).__name__}: {error}"
            ) from error
        launches: list = []

        def stub_run(fn, *args, grid, warmup, **kwargs):
            kwargs["debug"] = kwargs.get("debug", fn.debug) or knobs.runtime.debug
            kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode
            device = driver.active.get_current_device()
            _, _, _, backend, binder = fn.device_caches[device]
            bound_args, specialization, options = binder(*args, **kwargs)
            options, signature, constexprs, attrs = fn._pack_args(
                backend, kwargs, bound_args, specialization, options
            )
            stub = StubKernel(fn, signature, constexprs, attrs, options, self)
            if not warmup:
                resolved = grid(bound_args) if callable(grid) else grid
                stub[tuple(resolved)](*bound_args.values())
            return stub

        driver_class = type(active)
        saved = (
            JITFunction.run,
            testing.do_bench,
            testing.do_bench_cudagraph,
            driver_class.get_benchmarker,
        )
        self._busy = True
        self._launches = launches
        JITFunction.run = stub_run
        testing.do_bench = testing.do_bench_cudagraph = _raise_for_benchmark
        driver_class.get_benchmarker = lambda self: _raise_for_benchmark
        try:
            yield launches
        finally:
            JITFunction.run, testing.do_bench, testing.do_bench_cudagraph = saved[:3]
            driver_class.get_benchmarker = saved[3]
            self._launches = None
            self._busy = False
