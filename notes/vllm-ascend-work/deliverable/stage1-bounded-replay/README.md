# Stage 1 — Decoder SWA Bounded Replay, mask mode

> Target: Atlas 800 A3, 8 NPU / 16 logical devices, official docker image,
> vllm-ascend `releases/v0.30.0rc2` @ `7d82522`.
> Prerequisite: run **stage 0** first — its results decide whether the numbers
> below are worth chasing.

---

## What this stage delivers, and what it does NOT

**Delivers:** the semantics, the config surface, the full `swa_replay_start`
plumbing, and a kernel that can express a per-request lower bound on the
decoder half's sliding window.

**Does NOT deliver speedup.** `mask` mode keeps every query row and only
narrows visibility. Throughput should be **flat**. The compute saving comes in
stage 3 (`compact`), which drops the rows — and which cannot be validated
without the bit-exact reference this stage builds.

That ordering is DeepInfer's own: it ships `off` / `mask` / `compact`, and its
equivalence harness (`examples/yoco/yoco_equiv.py`) validates `compact` by
comparing it to `mask` with **zero tolerance**.

---

## The four patches

Apply in this order (verified to apply cleanly in sequence on a clean tree):

| # | file | what |
|---|---|---|
| `02-model-ced-boundary.patch` | `models/deepseek_v41/model.py` | `boundary_layer_idx` + `is_swa_replay_consumer`; refuses ambiguous topologies |
| `03-config-bounded-replay.patch` | `ascend_config.py` | 3 new fields, the `keep_tokens` floor, the gates |
| `04-swa-replay-plumbing.patch` | `attention/utils.py`, `worker/model_runner_v1.py`, `attention/dsa_v41.py` | `swa_replay_start` from `num_prompt_tokens` to the operator call |
| `01-kernel-ori-win-floor.patch` | `csrc/**` (12 files) | the `ori_win_floor` operator input |

```bash
cd <vllm-ascend repo>
for p in 02-model-ced-boundary 03-config-bounded-replay 04-swa-replay-plumbing 01-kernel-ori-win-floor; do
  git apply --check patches/$p.patch && git apply patches/$p.patch || { echo "FAILED: $p"; break; }
done
```

### Rebuild the operator

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export SOC_VERSION=ascend910_93          # A3 must match ^ascend910_93
git submodule update --init csrc/third_party/catlass   # pinned commit required
cd csrc && bash build.sh --pkg --ops="sparse_flash_mla;sparse_flash_mla_metadata" --soc="ascend910_93"
./build/cann-ops-transformer*.run --install-path=<repo>/vllm_ascend/_cann_ops_custom
```

**Reinstall the `.run` after every rebuild.** A rebuilt `.so` against a stale
installed package fails with an EZ-series argument-count error at runtime, not
a link error — easy to misread as a bug in the patch.

---

## The kernel change in one block

```cpp
// op_kernel/arch22/sparse_flash_mla_csa_kernel.h
__aicore__ inline int32_t SparseFlashMlaCsa<SMLAT>::GetOriWinFloor(uint32_t bIdx, int32_t oriMaskRight)
{
    if (constInfo.oriWinFloorDims == 0) {
        return 0;                                        // absent -> bit-identical to before
    }
    return Min(oriWinFloorGm.GetValue(bIdx), oriMaskRight);   // Min prevents the uint32 underflow
}
```

The `Min` is load-bearing. Without it, a query whose absolute position is below
the floor gets `oriMaskLeft > oriMaskRight`, and
`uint32_t oriS2Size = oriMaskRight - oriMaskLeft + 1` wraps around.
`UpdateInnerLoopCond` does **not** catch that case.

Those below-floor rows get a degenerate single-key window. That is fine: in
`compact` mode they will not exist at all, and nothing above the floor can read
them, because attention is the only cross-token path (MoE and mHC are
per-token).

### Why one `Min` per request is also per query

`constInfo.mBaseSize = constInfo.gSize` (`csa_kernel.h:229`) on this path, so a
CSA M-block is exactly one query row — `s1StartIdx == s1EndIdx`. The floor is
therefore evaluated per `(request, query)`.

### Risk that stage-0 already cleared

`sliding_window` must be ≤ 512, otherwise a floor could change `oriSplitNum`
and desynchronise the kernel from the AICPU metadata op's core split. The
released checkpoint has `sliding_window = 128`, window = 128 keys,
`s2BaseSize = 512` ⇒ `oriSplitNum = 1` with or without the floor. **Safe, and
`sparse_flash_mla_metadata` needs no change.** `03_probe_model.py` re-checks it.

---

## Running it

```bash
# feature off == today's behaviour
--additional-config '{... , "enable_decoder_swa_bounded_replay": false}'

# mask mode
--additional-config '{... , "enable_decoder_swa_bounded_replay": true,
                            "decoder_swa_replay_mode": "mask"}'
```

`decoder_swa_replay_keep_tokens` defaults to `sliding_window + num_spec + 1`
= **129** with no speculative decoding, **134** with DSpark-5. Setting it below
that floor raises. DeepInfer documents 140 as a tuning choice, not a minimum.

Refused combinations (all raise, none silently degrade):
prefix caching, the vision path, `decoder_swa_replay_mode="compact"`.
Models without a CED topology downgrade with a warning.

---

## Tests, in the order to run them

### 1. CPU unit tests — no NPU, run these first

```bash
cp tests/ut/test_bounded_replay_plan.py <repo>/tests/ut/models/
cd <repo> && pytest -sv tests/ut/models/test_bounded_replay_plan.py
```

Covers the boundary derivation, the "no layer above the boundary owns
compressed KV" premise, and that an ambiguous topology is **rejected rather
than guessed**.

### 2. Single-operator numerics — NPU, no weights beyond the capture

```bash
# capture one real consumer-layer call from a running engine
VLLM_ASCEND_DUMP_SMLA=/tmp/smla.pt python3 -I -c \
  "import capture_smla_args; capture_smla_args.install(); \
   from vllm.entrypoints.cli.main import main; main()" serve <MODEL> ...

# replay it with and without the floor
python3 -I tests/op/test_ori_win_floor.py --dump /tmp/smla.pt
```

Capture-and-replay rather than synthetic tensors: the TND / PA_BBND layouts,
block tables and `cu_seqlens` are easy to get subtly wrong by hand, and a wrong
layout yields an opaque EZ error instead of a useful failure.

| check | why it matters |
|---|---|
| K1 absent floor is bit-identical to the capture | no-regression for all 20 encoder layers and for every deployment with the feature off |
| K2 floor 0 is a no-op | `Max(x, 0, 0) == Max(x, 0)` |
| K3 floor above the sequence is safe | the `Min` clamp; without it, uint32 underflow |
| **K4 an in-range floor changes the output** | **a patch that silently ignores the tensor passes K1-K3 and only fails here** |
| K5 monotone narrowing | catches a wrong index frame, which is otherwise silent |

### 3. End-to-end

```bash
# baseline on :8900, mask mode on :8901
python3 -I tests/e2e/test_e2e_mask_mode.py --baseline http://127.0.0.1:8900 \
                                            --candidate http://127.0.0.1:8901
```

- **E1** service answers, non-empty
- **E2** divergence from baseline is bounded — *reported, soft-gated.* Mask mode
  is an approximation; divergence is expected. A very low score means a wrong
  index frame, not merely approximation.
- **E3** throughput does not regress. Flat is the correct result here.

---

## Build/runtime checks the implementer must confirm

These could not be settled without compiling:

1. **Tiling-data capacity.** `SparseFlashMlaSwaParams` grows 4 bytes;
   `SaveToBuffer(..., GetCapacity())` fails at runtime if the registered
   capacity is now too small. Appending at the end keeps every existing field
   offset, so arch35 is unaffected.
2. **Generated aclnn header.** `aclnnSparseFlashMlaGetWorkspaceSize` is
   generated from the prototype. Confirm the new input lands between
   `metadata` and `softmaxScale`; if the generator orders optional inputs
   differently, reorder the `EXEC_NPU_CMD` hunk to match.
3. **`-Werror` on the A5 compile.** `(void)oriWinFloor;` was added in the 310
   branch and the SWA `Init`; confirm no unused-parameter warning survives.
4. **Stale installed `.run`** — see above.
5. **Index frame.** `ori_win_floor[b]` is absolute within
   `[0, seqused_ori_kv[b])`. A mismatch is silent; K4/K5 are the only signals.

---

## Still open, by design

- `compact` mode (stage 3) — where the speedup is.
- The mask-vs-compact zero-tolerance harness (stage 2) — the only way to
  validate compact.
- Prefix caching. Both references solve it (SGLang truncates the radix key;
  DeepInfer partitions SWA into stored/dropped layer groups). Stage 1 refuses
  the combination rather than shipping it untested.
