"""Check the launcher's geometry + the UT's mock assertions without Triton.

Stubs vllm.triton_utils so vllm_ascend.ops.triton.scatter_mxfp_k_scale can be
imported on a laptop, then exercises exactly the assertions the unit test
makes. Catches a UT that is itself wrong (bad call_args access, wrong kwarg
names) before it wastes a slot on NPU hardware.
"""

import importlib.util
import sys
import types
from unittest.mock import patch

import torch


def install_triton_stub():
    class _ConstExpr:
        def __getitem__(self, item):
            return self

    tl = types.SimpleNamespace(constexpr=_ConstExpr(), int64=object(), arange=None)

    def jit(*args, **kwargs):
        def decorate(fn):
            return fn
        if args and callable(args[0]):
            return args[0]
        return decorate

    triton = types.SimpleNamespace(jit=jit, cdiv=lambda a, b: -(-a // b), next_power_of_2=None)

    vllm = types.ModuleType("vllm")
    triton_utils = types.ModuleType("vllm.triton_utils")
    triton_utils.tl = tl
    triton_utils.triton = triton
    vllm.triton_utils = triton_utils
    sys.modules.setdefault("vllm", vllm)
    sys.modules["vllm.triton_utils"] = triton_utils


install_triton_stub()

# Load the module by path: vllm_ascend/__init__.py pulls in the whole plugin
# (and real vllm), which we neither have nor need. Same source file, so the
# geometry and the patch target behave identically to the real unit test.
SOURCE = "ref/vllm-ascend/vllm_ascend/ops/triton/scatter_mxfp_k_scale.py"
_spec = importlib.util.spec_from_file_location("scatter_mxfp_k_scale", SOURCE)
_module = importlib.util.module_from_spec(_spec)
sys.modules["scatter_mxfp_k_scale"] = _module
_spec.loader.exec_module(_module)
scatter_mxfp_k_scale_cache_triton = _module.scatter_mxfp_k_scale_cache_triton

VALUES_PER_GROUP = 2
TOKEN_FRAG = 16
TARGET = "scatter_mxfp_k_scale._scatter_mxfp_k_scale_kernel"


def make_case(num_tokens, num_blocks, num_heads, num_segs, num_frags):
    key_scale = torch.zeros(
        (num_tokens, num_heads, num_frags, VALUES_PER_GROUP), dtype=torch.uint8
    )
    cache = torch.zeros(
        (num_blocks, num_heads, num_segs, num_frags, TOKEN_FRAG, VALUES_PER_GROUP),
        dtype=torch.uint8,
    )
    flat = torch.arange(num_tokens, dtype=torch.int64)
    return (
        key_scale, cache,
        flat % num_blocks,
        (flat // num_blocks) % num_segs,
        (flat // (num_blocks * num_segs)) % TOKEN_FRAG,
    )


def launch_kwargs(**case_kwargs):
    case = make_case(**case_kwargs)
    with patch(TARGET) as kernel:
        scatter_mxfp_k_scale_cache_triton(*case)
    grid = kernel.__getitem__.call_args.args[0]
    return grid, kernel.__getitem__.return_value.call_args.kwargs


def main():
    checks = []

    grid, kwargs = launch_kwargs(num_tokens=8, num_blocks=2, num_heads=4, num_segs=2, num_frags=3)
    checks.append(("PAYLOAD == 12", kwargs["PAYLOAD"] == 12))
    checks.append(("PAYLOAD_P2 == 16", kwargs["PAYLOAD_P2"] == 16))
    checks.append(("F == 3", kwargs["F"] == 3))

    grid, kwargs = launch_kwargs(num_tokens=1000, num_blocks=4, num_heads=4, num_segs=4, num_frags=2)
    block_t = kwargs["BLOCK_T"]
    checks.append(("grid covers all tokens", grid[0] * block_t >= 1000))
    checks.append(("grid is not oversized", (grid[0] - 1) * block_t < 1000))

    _, kwargs = launch_kwargs(num_tokens=64, num_blocks=2, num_heads=64, num_segs=2, num_frags=4)
    checks.append(("tile within budget", kwargs["BLOCK_T"] * kwargs["PAYLOAD_P2"] <= 4096))
    checks.append(("BLOCK_T >= 1", kwargs["BLOCK_T"] >= 1))

    case = make_case(num_tokens=0, num_blocks=2, num_heads=2, num_segs=2, num_frags=2)
    with patch(TARGET) as kernel:
        scatter_mxfp_k_scale_cache_triton(*case)
    checks.append(("empty input launches nothing", not kernel.__getitem__.called))

    key_scale, cache, b, s, f = make_case(4, 2, 2, 2, 2)
    try:
        scatter_mxfp_k_scale_cache_triton(key_scale, cache[:, :1], b, s, f)
        rejected = False
    except ValueError:
        rejected = True
    checks.append(("mismatched cache axes rejected", rejected))

    failures = 0
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        failures += not ok
    print(f"\n{len(checks) - failures}/{len(checks)} passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
