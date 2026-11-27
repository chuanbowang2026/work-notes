"""Standalone check: the Triton kernel's address arithmetic == eager scatter.

Runs on CPU with torch only, no vllm_ascend / triton import. Mirrors
_scatter_mxfp_k_scale_kernel line for line, including the bitcast, the
payload decomposition and the masked tail, then diffs against the eager
``cache[block_ids, :, seg_ids, :, frag_ids, :] = key_scale`` it replaces.

Usage: python verify_mxfp_k_scale_formula.py
"""

import itertools

import torch

VALUES_PER_GROUP = 2
TOKEN_FRAG = 16
TILE_ELEMENTS = 4096
MAX_BLOCK_T = 256


def bitcast_pairs(tensor):
    if tensor.shape[-1] != 2 or tensor.stride(-1) != 1:
        raise ValueError("trailing scale axis must be 2 contiguous 1-byte values")
    if tensor.element_size() != 1:
        raise ValueError("scale tensors must have a 1-byte dtype")
    try:
        return tensor.view(torch.int16).squeeze(-1)
    except RuntimeError as err:
        raise ValueError(f"layout does not permit a 16-bit bitcast: {err}") from err


def eager_scatter(key_scale, cache, block_ids, seg_ids, frag_ids):
    out = cache.clone()
    out[block_ids, :, seg_ids, :, frag_ids, :] = key_scale
    return out


def kernel_emulation(key_scale, cache, block_ids, seg_ids, frag_ids):
    """Emulate the kernel tile by tile, exactly as written."""
    out = cache.clone()
    src = bitcast_pairs(key_scale)
    dst = bitcast_pairs(out)

    num_tokens, num_heads, num_frags = src.shape
    payload = num_heads * num_frags
    payload_p2 = 1 << (payload - 1).bit_length()
    block_t = max(1, min(MAX_BLOCK_T, TILE_ELEMENTS // payload_p2))
    num_programs = (num_tokens + block_t - 1) // block_t

    src_flat = src.reshape(-1)
    dst_flat = dst.reshape(-1)

    for program_id in range(num_programs):
        token = torch.arange(program_id * block_t, program_id * block_t + block_t, dtype=torch.int64)
        token_mask = token < num_tokens
        safe_token = torch.where(token_mask, token, torch.zeros_like(token))

        # Masked loads of the index vectors.
        block = torch.where(token_mask, block_ids[safe_token], torch.zeros_like(safe_token))
        seg = torch.where(token_mask, seg_ids[safe_token], torch.zeros_like(safe_token))
        frag = torch.where(token_mask, frag_ids[safe_token], torch.zeros_like(safe_token))

        payload_idx = torch.arange(payload_p2, dtype=torch.int64)
        head = payload_idx // num_frags
        frag_dim = payload_idx % num_frags
        payload_mask = payload_idx < payload

        mask = token_mask[:, None] & payload_mask[None, :]

        src_offset = (
            safe_token[:, None] * src.stride(0)
            + head[None, :] * src.stride(1)
            + frag_dim[None, :] * src.stride(2)
        )
        dst_offset = (
            block[:, None] * dst.stride(0)
            + head[None, :] * dst.stride(1)
            + seg[:, None] * dst.stride(2)
            + frag_dim[None, :] * dst.stride(3)
            + frag[:, None] * dst.stride(4)
        )

        # tl.load(..., mask, other=0) then tl.store(..., mask): only masked
        # lanes move, and a masked-off lane must not write anywhere.
        sel = mask.reshape(-1)
        if sel.any():
            dst_flat[dst_offset.reshape(-1)[sel]] = src_flat[src_offset.reshape(-1)[sel]]
    return out


def make_case(num_tokens, num_blocks, num_heads, num_segs, num_frags, seed):
    generator = torch.Generator().manual_seed(seed)
    key_scale = torch.randint(
        0, 256, (num_tokens, num_heads, num_frags, VALUES_PER_GROUP),
        dtype=torch.uint8, generator=generator,
    )
    cache = torch.randint(
        0, 256, (num_blocks, num_heads, num_segs, num_frags, TOKEN_FRAG, VALUES_PER_GROUP),
        dtype=torch.uint8, generator=generator,
    )
    # Unique (block, seg, frag) per token; advanced-index assignment is only
    # well defined for unique destinations.
    capacity = num_blocks * num_segs * TOKEN_FRAG
    assert num_tokens <= capacity, "case would alias destinations"
    flat = torch.randperm(capacity, generator=generator)[:num_tokens]
    block_ids = flat % num_blocks
    seg_ids = (flat // num_blocks) % num_segs
    frag_ids = (flat // (num_blocks * num_segs)) % TOKEN_FRAG
    return key_scale, cache, block_ids, seg_ids, frag_ids


def main():
    token_counts = [0, 1, 7, 64, 257, 1000]
    head_counts = [1, 2, 8, 16]
    frag_counts = [1, 2, 3, 4]          # head_dim 64 / 128 / 192 / 256
    seg_counts = [1, 2, 4]

    failures = 0
    checked = 0
    for seed, (tokens, heads, frags, segs) in enumerate(
        itertools.product(token_counts, head_counts, frag_counts, seg_counts)
    ):
        blocks = 4
        if tokens > blocks * segs * TOKEN_FRAG:
            continue
        case = make_case(tokens, blocks, heads, segs, frags, seed)
        if tokens == 0:
            continue
        got = kernel_emulation(*case)
        want = eager_scatter(*case)
        checked += 1
        if not torch.equal(got, want):
            failures += 1
            diff = (got != want).sum().item()
            print(f"MISMATCH tokens={tokens} heads={heads} frags={frags} segs={segs}: {diff} bytes")

    print(f"\nchecked {checked} configurations, {failures} mismatches")

    # Padded rows: mxfp_k_scale_slot_index clamps slot -1 to 0, and both
    # paths must write that row to the null block rather than skip it.
    key_scale, cache, block_ids, seg_ids, frag_ids = make_case(8, 4, 4, 2, 2, 999)
    block_ids[-1] = 0
    seg_ids[-1] = 0
    frag_ids[-1] = 0
    got = kernel_emulation(key_scale, cache, block_ids, seg_ids, frag_ids)
    want = eager_scatter(key_scale, cache, block_ids, seg_ids, frag_ids)
    print("clamped padded row matches eager:", torch.equal(got, want))

    # Non-contiguous page gap (a real PA_NZ view has a dim0 stride > payload).
    heads, segs, frags, blocks = 4, 2, 2, 4
    page = heads * segs * frags * TOKEN_FRAG * VALUES_PER_GROUP
    storage = torch.randint(0, 256, (blocks * (page + 64),), dtype=torch.uint8)
    strided = torch.as_strided(
        storage,
        (blocks, heads, segs, frags, TOKEN_FRAG, VALUES_PER_GROUP),
        (page + 64, segs * frags * TOKEN_FRAG * VALUES_PER_GROUP,
         frags * TOKEN_FRAG * VALUES_PER_GROUP, TOKEN_FRAG * VALUES_PER_GROUP,
         VALUES_PER_GROUP, 1),
    )
    ks, _, b, s, f = make_case(16, blocks, heads, segs, frags, 1234)
    got = kernel_emulation(ks, strided, b, s, f)
    want = eager_scatter(ks, strided, b, s, f)
    print("strided page-gap cache matches eager:", torch.equal(got, want))

    return failures


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
