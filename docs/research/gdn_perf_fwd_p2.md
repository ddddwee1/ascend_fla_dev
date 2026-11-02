# GDN-P2 · Landing the static-blocked `scores` / `wy` triangles on the shared FP32 + BF16 forward

Task `GDN-P2`, A5 real hardware. This lands the two kernel rewrites
`docs/research/gdn_perf_fwd.md` §5 measured and deliberately did **not** commit,
because `scores`, `wy` and `scan` are the *same kernel objects* for the FP32 and
the BF16 public path (`stages.py` `STAGES_F32` / `STAGES_BF16`), so the edit
necessarily touches both dtypes and GDN-P1's write set excluded the BF16
directory (D-PM-35). GDN-P2 was opened with that directory in its write set.

Everything below is measured here, on this card, in this session. GDN-P1's
numbers are quoted only as the prediction they were, and the agreement is
reported as agreement — not reused as evidence.

**The public dispatch layer was not touched.** `ascend_fla/ops/gdn_chunk_fwd.py`
has SHA-256 `e8a7a2a46ab20b036dfa5e1cd09947da1cdb8a40a47838a882984fc00c827156`
in *both* the base and the candidate tree. No signature change was needed, and
none was made — §1 shows why, with the measurement that establishes it.

## 0. Environment and measurement discipline

| | |
|---|---|
| host / card | A5 host per `machine_specs.md`; physical card 1, `Ascend950PR V100`, NPU `9579`, driver `25.7.rc1`, firmware `9.0.0.100.200` |
| CANN | `9.1.0` (compiler and opp both `9.1.0`); opp contains `ascend950` |
| Python / torch | `3.12.14` / `2.12.0+cu130`, `torch_npu 2.12.0` |
| ascriptor | the accepted library copy, 156 `.py` files, manifest SHA-256 `6a7bd87476b55c4c79a2805029f67c535b3dc3481fc4b4b5b5af211d45328ca7` — byte-for-byte the copy GDN-P1 used (verified by the same manifest hash over its task tree) |
| base source | `kernels/projects/a5/gdn_chunk_fwd_bf16/kernels/stages.py` SHA-256 `879db8fe52d005b0dab906d0a6d491cda8db621d260663845c91b6a6f8ac23af` (repository `main`) |
| candidate source | same file, SHA-256 `c02351ddc1de525ab3ceeff9d2a18bf68f41b0f167fb8a7081966edecf196c04` |
| shapes | `docs/matrix/models.json`: `qwen3_next_layer` = B1/T1024/H16/HV32/K=V=128, `long_context` = B1/T4096/H16/HV32 |
| HF32 | `torch.npu.matmul.allow_hf32` pinned `False` and recorded in every run's receipt |

**Card choice, recorded because it is a deviation.** The standing order on this
host is physical 4 then 3, with healthy cards shareable (2026-09-23
authorisation). At the start of this session all eight cards were `Health = OK`;
cards 4 and 3 carried foreign NPU contexts holding 7.5 GB and 38–53 GB, while
card 1 was healthy with **no listed process** and 0 % AICore / 0 % AIVector
sampled five times. Card 1 was therefore used for every row: a co-tenant waking
up mid-capture would corrupt exactly the quantity this task has to defend. No
foreign process was stopped, no card was reset, and post-run `npu-smi` on card 1
reports `Health = OK`. Co-tenants did still come and go on card 1 during the
session; every row records its own pre/post occupancy, and §5 accounts for where
they overlapped which rows and bounds the effect at under 1 %. All 30 rows
exited 0.

**Iron rules (AGENTS.md §6).** One build per process: every row is its own
process with its own `ASCEND_CUSTOM_OPP_PATH`, and the on-disk compile cache is
keyed per build tag with the `(source, block_dim)` signature selecting distinct
subdirectories, so a process never sees two vendor trees for one operator name.
Rows are serialised under the per-card lock. Device times are the **median of
three profiler captures** inside one process with `PipeUtilization` AI Core
counters — the same captures-per-process count GDN-P1 used, so the numbers are
directly comparable. The wall-clock rows in §5 are uninstrumented.

Correctness runs **before** any timing in every row, against two independent
references, so the timed call is known to be the real computation.

## 1. What the change is, and why the public signature did not have to move

Both stages walked a causal triangle with a bound the toolchain cannot see
through:

```python
# scores_vf, before
for i in range(count):            # dynamic outer bound
    for j in range(i + 1):        # inner bound derived from the enclosing one
        ...
        if j < i:
            ...
```

```python
# wy_vf, before
for j in range(C):                # constant trip count, but...
    if j < i:                     # ...all of it guarded
        ...
```

`wy_vf`'s constant-trip-plus-guard form is not an accident; the source comment
records that on CANN 9.2 / 950PR a VF loop bounded *directly* by the enclosing
VF induction variable **omitted the last contribution**, and the constant trip
count was the scoped workaround. The blocking preserves that property — every
trip count stays compile-time constant, no dependent bound is reintroduced —
while dropping the guard from the sub-diagonal blocks, where `j < i` is
unconditionally true because a block's largest column `ibase-1` is below its
smallest row `ibase`. Only the diagonal block keeps a guard, and there it
compares the two VF induction variables.

`count` is removed because it is provably always `C`: the public entry rejects
any `T` that is not a multiple of 64 (`gdn_chunk_fwd.py:76`), and
`count = Min(C, T - cc*C)` with `cc < N = T/64`, so the smallest value any
accepted input can produce is exactly 64. Every `T` in the unit's 28 contract
cases is 64, 128, 192 or 4096.

**Why this does not change the ABI.** `count` was a kernel-local `Var`, not a
parameter: `T` stays a declared `i32` in both `gdn_bf01_scores` and
`gdn_bf01_wy`, so the HostSpec scalar list is untouched. Measured, not assumed —
the compiled `scalar_names` of all seven forward entries are identical between
the two builds:

| entry | base `scalar_names` | candidate `scalar_names` |
|---|---|---|
| `gdn_bf01_prepare_f32` / `_bf16` | `B, T, H, N, HK` | `B, T, H, N, HK` |
| `gdn_bf01_scores` | `B, T, H, N` | `B, T, H, N` |
| `gdn_bf01_wy` | `B, T, H, N` | `B, T, H, N` |
| `gdn_bf01_scan` | `B, T, H, N` | `B, T, H, N` |
| `gdn_bf01_output_f32` / `_bf16` | `B, T, H, N` | `B, T, H, N` |

Input and output tensor names are likewise unchanged for all seven. So the
in-process launcher (`{name: scalars[name] for name in op.scalar_names}`) and
the positional `board` / `aclnn` diagnostic launchers both keep working with no
edit. **This is the measurement that made the pre-approved
public-signature change unnecessary.** AGENTS.md §6 "标量名一律以
`CompiledKernel.scalar_names` 为准，不要从 kernel 签名推断" is why it was
checked on the device instead of argued from the source.

### Bitwise neutrality is decided statically, not only observed

`tests/test_gdn_chunk_fwd_bf16.py` now enumerates both walks in pure Python and
asserts they are the same object:

- `scores`: the ordered list of `(i, j)` pairs storing `score`, and the ordered
  list storing `lower`, are equal between the flat and the blocked form.
- `wy`: the per-row-pair list of contributing `j` is equal **as a sequence** —
  order matters there, because `ur`/`un`/`wr`/`wn` accumulate across `j`.
- every unguarded pair in the sub-diagonal blocks satisfies `j < i`;
- `BLK` divides `C` and is even (the latter because `wy` pairs rows with
  `range(0, BLK, 2)`);
- no loop bound in either stage is anything but an integer literal, `C`, `D`,
  `BLK`, or — for `unroll` only — an enclosing `unroll` induction variable,
  which is a real Python int at trace time. This last one is the regression
  guard for the CANN workaround above: reintroducing a dependent bound would
  silently drop work, and a shape case would not catch it.

These were checked to have discriminating power before being trusted: a wrong
diagonal guard (`jj < ii` where `jj <= ii` is needed for `score`), a `BLK` that
does not divide `C`, and a diagonal-block-first `j` order in `wy` each make them
fail.

## 2. GDN-P1's ratios, re-measured on current `main`

`main` has not touched `stages.py` since `c67f50ea`, and GDN-P1's two patch
scripts still apply to it with an exact one-occurrence match — but the point of
re-measuring is the device, not the source. FP32, GDN-P1's generator and CPU
block-solve reference, block_dim 1, median of three captures:

### `qwen3_next_layer` (T=1024)

| stage | base us | candidate us | ratio | GDN-P1 predicted |
|---|---:|---:|---:|---:|
| `gdn_bf01_scores`      | 13845.465 |  **7513.919** | **1.8426x** | 1.838x |
| `gdn_bf01_wy`          | 11337.776 |  **3290.541** | **3.4456x** | 3.444x |
| `gdn_bf01_scan`        |  7941.128 |  7936.807 | 1.0005x | 0.9995x |
| `gdn_bf01_output_f32`  |  5305.391 |  5317.986 | 0.9976x | 1.0008x |
| `gdn_bf01_prepare_f32` |   678.141 |   688.464 | 0.9850x | 0.9925x |
| **kernel total**       | **39107.901** | **24747.717** | **1.5803x** | 1.581x |

### `long_context` (T=4096)

| stage | base us | candidate us | ratio | GDN-P1 predicted |
|---|---:|---:|---:|---:|
| `gdn_bf01_scores`      | 55345.033 | **30028.896** | **1.8431x** | 1.841x |
| `gdn_bf01_wy`          | 45315.846 | **13104.748** | **3.4580x** | 3.453x |
| `gdn_bf01_scan`        | 31763.501 | 31764.100 | 1.0000x | 1.0002x |
| `gdn_bf01_output_f32`  | 21237.547 | 21241.396 | 0.9998x | 0.9998x |
| `gdn_bf01_prepare_f32` |  2718.512 |  2701.042 | 1.0065x | 1.0035x |
| **kernel total**       | **156380.439** | **98840.182** | **1.5822x** | 1.582x |

**The 1.84x and 3.44x hold.** The largest disagreement with GDN-P1 on the two
changed stages is 0.25 % (`scores` at T=1024; the other three are 0.05 %,
0.11 %, 0.15 %), and the three untouched stages move by at most 1.5 %. The
baseline absolutes also reproduce: GDN-P1 measured `scores` 55337.894 us at
T=4096 bd1 on a different card in a different session, here 55345.033 us —
0.013 %.

## 3. The BF16 path, verified independently

Same two shapes, BF16 storage for `q`/`k`/`v` (FP32 `g`/`beta` and `final_state`
by ABI), the unit's own generator and references, block_dim 1:

### T=1024, BF16

| stage | base us | candidate us | ratio |
|---|---:|---:|---:|
| `gdn_bf01_scores`       | 13854.408 | **7512.254** | **1.8442x** |
| `gdn_bf01_wy`           | 11348.403 | **3296.355** | **3.4427x** |
| `gdn_bf01_scan`         |  7942.540 |  7941.786 | 1.0001x |
| `gdn_bf01_output_bf16`  |  5347.296 |  5345.175 | 1.0004x |
| `gdn_bf01_prepare_bf16` |   476.649 |   479.453 | 0.9942x |
| **kernel total**        | **38969.296** | **24575.023** | **1.5857x** |

### T=4096, BF16

| stage | base us | candidate us | ratio |
|---|---:|---:|---:|
| `gdn_bf01_scores`       | 55337.602 | **30013.839** | **1.8437x** |
| `gdn_bf01_wy`           | 45280.132 | **13107.279** | **3.4546x** |
| `gdn_bf01_scan`         | 31758.547 | 31764.937 | 0.9998x |
| `gdn_bf01_output_bf16`  | 21329.424 | 21334.028 | 0.9998x |
| `gdn_bf01_prepare_bf16` |  1870.884 |  1867.478 | 1.0018x |
| **kernel total**        | **155576.589** | **98087.561** | **1.5861x** |

The two dtypes agree to 0.1 % on both changed stages, which is what "the same
kernel object" has to produce. A dtype-paired control — FP32 driven through the
*BF16 unit's* generator, so the only difference from the BF16 row is the storage
dtype — gives `scores` 1.8390x, `wy` 3.4497x, total 1.5803x
(39098.786 → 24741.508 us), confirming the ratio does not depend on which
generator produced the inputs.

The untouched `prepare` stages are the only place the two dtypes differ in cost
(476.649 us BF16 vs 678.141 us FP32 at T=1024 bd1 — the BF16 input tiles are
half the bytes), and they are unaffected either way.

## 4. Bitwise neutrality and accuracy on hardware

### Public output SHA-256: one equivalence class per (dtype, shape)

Raw-byte SHA-256 of `o` and `final_state`, base build vs candidate build:

| generator | dtype | shape | `o` | `final_state` |
|---|---|---|---|---|
| legacy | FP32 | T=1024 | `cd985f2170bf2745429e47f992608ed6e8f7329c2b9bb13dbb35c502216ecef6` | `87d92c42ae7f174f9cbfcd04b05a5b8fcb0d1fa19666c043ef74e821b915ea31` |
| legacy | FP32 | T=4096 | `2c540d8f6d1563053993e21324143ecdc2fc0162ed0a0e570b7c9df7168ae11f` | `11d813fb11bcf212418b9d582721af418d2d5dc4297f911e2b1e2279f4917a12` |
| bf01   | BF16 | T=1024 | `736dfac10f6100b0f237840dc744e06ce01c47ccad8cc1910305e6979a8e0b2d` | `296284e7cd82a7563c80952f13593d365396a9ce382e1a21b86362a976d11b98` |
| bf01   | BF16 | T=4096 | `ab446d67370dd82dc614a73b0bf07efddf4383d9aaca225ab818252b39030c4b` | `af601701687336036dce761af8cdc9d9128df4c8d2fb1bf08a1e1a850ab78419` |
| bf01   | FP32 | T=1024 | `1e758f1e8c32bf237fcbe5e144640c51d47b05412db2b7c940bd36f5074a9105` | `85b8e0d2fdafa1fe8592ee43db4a818a23b97c0ab06e2844484081d56132f8ad` |

Every row is the **same hash in both builds**, and the same hash again at
block_dim 16 and 28 (§5), so the equivalence class spans build × block_dim. The
two FP32 values also equal the ones GDN-P1 published, which independently
anchors the whole chain to its session.

### The whole contract case list, both dtypes, two oracles

Beyond the two real shapes, the unit's full case list was run end to end on both
builds: **28 cases × 2 dtypes = 56 rows**, at block_dim 1. Each row checks the
public output against

- **A** the pinned FLA `naive_recurrent_gated_delta_rule`
  (`PIN e52dbc0ea19d3a40d7ab7f9eed855d2b473994d2`, SHA-256
  `d1cf17992349fd3e94af999b22e3d3a81be4a2d1881ce5b70a3457257166e0cb`, hash-gated
  at load) — the semantic authority, and
- **B** the unit's independent CPU FP32 block solve,

plus the 13 per-stage checkpoints of the composed pipeline against the
stage-level independent reference, and the same 13 again with every stage fed
independent upstream values instead of the previous stage's output.

| | result |
|---|---|
| rows passing in both builds | 56 / 56 |
| **public output SHA-256 mismatches, base vs candidate** | **0 / 56** |
| **per-stage checkpoint SHA-256 mismatches** | **0 / 56** (13 arrays per row) |
| host torch operators on the public path | `aten.empty.memory_format` only |
| inputs mutated | none (digest before == after, every row) |

Worst relative L2 over both builds:

| dtype | oracle | `o` | `final_state` |
|---|---|---:|---:|
| FP32 | A, FLA naive      | 1.4753e-06 | 1.0355e-06 |
| FP32 | B, CPU block solve | 2.1756e-06 | 2.2807e-06 |
| BF16 | A, FLA naive      | 1.6758e-03 | 1.0194e-06 |
| BF16 | B, CPU block solve | 1.6758e-03 | 2.2918e-06 |

Budgets are the unit's own: 1e-4 for FP32, and `min(1e-2, 3F)` for BF16 where
`F` is that tensor's BF16 rounding floor. The BF16 `o` figure is the floor, not
error introduced here: at T=1024 the budget is 4.9776e-03 against a measured
1.6592e-03, i.e. 1.0000x the floor. **Every accuracy number is identical to all
printed digits between the two builds**, on both real shapes and in all 56 rows
— which it must be, given the hashes.

### CCE emission diff: the blast radius is exactly two kernels

Per-file SHA-256 of every generated CCE source under
`<build>/<kernel>-<sig>/project/op_kernel/`, base vs candidate, block_dim 1:

| kernel | generated files | differing | which |
|---|---:|---:|---|
| `gdn_bf01_prepare_f32`  | 7 | **0** | — |
| `gdn_bf01_prepare_bf16` | 8 | **0** | — |
| `gdn_bf01_scan`         | 8 | **0** | — |
| `gdn_bf01_output_f32`   | 7 | **0** | — |
| `gdn_bf01_output_bf16`  | 7 | **0** | — |
| `gdn_bf01_scores`       | 7 | 3 | `scores_vf.h` `1c76f4cd5de9ede8`→`e5b0d693ea3a0e26`, `gdn_bf01_scores_vec.h` `75e6a6caa69f8110`→`4026fe33d66a1550`, `gdn_bf01_scores_cube.h` `6bdebb495d6a996d`→`67285aac00543b89` |
| `gdn_bf01_wy`           | 7 | 3 | `wy_vf.h` `350fa06d332f1090`→`b4943dc3bfd65efe`, `gdn_bf01_wy_vec.h` `0ad806ecab5d9dd0`→`1c5d1d1a41e35b33`, `gdn_bf01_wy_cube.h` `01cf5867f1406300`→`1ac0caac6ede2e8b` |

Both `prepare` variants and both `output` variants are byte-identical, which is
the dtype-specific half of the pipeline; so is `scan`, the other shared stage.
Five of the base-side hashes (`scores_vf.h`, `gdn_bf01_scores_vec.h`,
`gdn_bf01_scores_cube.h`, `wy_vf.h`, `gdn_bf01_wy_vec.h`) and the three
candidate-side `scores` hashes equal GDN-P1's table digit for digit, so this
toolchain reproduces its emission exactly.

**The per-kernel build directory signature is not an emission hash** and changed
for all seven kernels (e.g. `gdn_bf01_scan` `8f85708eb8ec8ecf` →
`dc83766416b56962`) because it digests the whole `stages.py` module. Only the
per-file comparison answers the question, and that trap is why it is spelled out
here as well as in GDN-P1.

### HF32 / cube audit — no new exposure

The repository P0 `a5-fp32-cube-matmul-inherits-hf32` needs a reachable FP32
cube `matmul`. Across both builds, both dtypes and block_dim 1/16/28, every one
of the five forward stages reports:

- `HF32 Eligible = NO` — no row, no capture, no configuration says otherwise;
- `aic_mac_ratio = 0.0000` exactly;
- `cube_utilization ≤ 2.45 %`, and the maximum belongs to `prepare` at bd28
  (3.9 % of device time) whose `mac_ratio` is still exactly 0 — that residue is
  the AIC side of a mix-mode launch doing address/MTE work, not arithmetic.

So the change introduces no cube site, the P0 still has nothing to attach to on
the GDN forward path, and no `set_hf32(False)` guard is needed. Every run also
pins `allow_hf32 = False` and records it, so none of these numbers depend on
what a co-tenant left in the rounding-mode bit.

## 5. The acceptance bar: AGENTS.md §6's companion constraint

The 85 % line alone would mislead here, and this unit supplies the
counter-example twice over: **`aiv_vec_ratio` went DOWN on both changed stages
while they got 1.8x and 3.4x faster.**

| stage | base vec | candidate vec | speed-up (T1024 bd1) |
|---|---:|---:|---:|
| `gdn_bf01_scores` FP32 | 0.977 | **0.957** | 1.8426x |
| `gdn_bf01_wy` FP32     | 0.973 | **0.907** | 3.4456x |
| `gdn_bf01_scores` BF16 | 0.976 | **0.957** | 1.8442x |
| `gdn_bf01_wy` BF16     | 0.972 | **0.905** | 3.4427x |

The higher occupancy belonged to the slower code, in both dtypes. So the bar
applied here is the companion constraint: **the post-change configuration's real
device time must not be worse than the best pre-change configuration measured on
this same card.**

### Finding the best configuration of each build

`block_dim` grid at T=1024, device kernel total, median of three captures:

| block_dim | base FP32 | candidate FP32 | base BF16 | candidate BF16 |
|---:|---:|---:|---:|---:|
| 1  | 39107.901 | 24747.717 | 38969.296 | 24575.023 |
| 16 |  2532.910 |  1623.226 |  2512.930 |  1607.911 |
| 28 |  **1799.130** |  **1235.267** |  **1778.698** |  **1219.032** |

Best pre-change = bd28; best post-change = bd28. Device-kernel ratio at the two
optima: **1.4565x (FP32)** and **1.4591x (BF16)**. Note also that the
candidate's *non*-optimal bd16 (1623.226 / 1607.911 us) is already faster than
the best pre-change configuration (1799.130 / 1778.698 us), so the verdict does
not rest on the two builds happening to share an optimum.

Per stage at bd28, the changed pair still carries the gain and the untouched
three still do not move:

| stage | base FP32 | cand FP32 | ratio | base BF16 | cand BF16 | ratio |
|---|---:|---:|---:|---:|---:|---:|
| `gdn_bf01_scores` | 553.755 | 306.097 | 1.8091x | 553.197 | 301.745 | 1.8333x |
| `gdn_bf01_wy`     | 455.199 | 138.425 | 3.2884x | 455.727 | 140.189 | 3.2508x |
| `gdn_bf01_scan`   | 510.809 | 515.110 | 0.9917x | 509.458 | 514.322 | 0.9905x |
| `gdn_bf01_output` | 228.629 | 227.677 | 1.0042x | 227.321 | 229.331 | 0.9912x |
| `gdn_bf01_prepare`|  50.737 |  47.959 | 1.0579x |  32.995 |  33.445 | 0.9865x |

### Uninstrumented same-card sandwich

Profiler **off**. Three processes back to back on card 1, each 3 rounds ×
(10 warmup + 50 timed samples), `perf_counter_ns` around the public call plus
the completion wait. A and C are the same pre-change configuration, so the
repeat bounds card drift across the comparison.

| order | build | block_dim | round medians (ms) | median | vs best pre-change |
|---|---|---:|---|---:|---:|
| **FP32** | | | | | |
| A | base, bd28 | 28 | 1.9111 / 1.9054 / 1.9042 | 1.9054 | 1.000x |
| B | **candidate, bd28** | 28 | 1.4515 / 1.4422 / 1.4430 | **1.4430** | **1.3205x** |
| C | base, bd28 (repeat) | 28 | 1.8970 / 1.8940 / 1.8999 | 1.8970 | drift −0.44 % |
| D | candidate, bd16 (control) | 16 | 1.7447 / 1.7759 / 1.7559 | 1.7559 | 1.0852x |
| **BF16** | | | | | |
| A | base, bd28 | 28 | 1.8903 / 1.8883 / 1.8865 | 1.8883 | 1.000x |
| B | **candidate, bd28** | 28 | 1.3406 / 1.3452 / 1.3299 | **1.3406** | **1.4085x** |
| C | base, bd28 (repeat) | 28 | 1.9007 / 1.8961 / 1.8980 | 1.8980 | drift +0.51 % |
| D | candidate, bd16 (control) | 16 | 1.7108 / 1.7074 / 1.7097 | 1.7097 | 1.1045x |

All eight rows produce the same public `o` SHA-256 as the bd1 captures
(`cd985f2170bf2745…` FP32, `736dfac10f6100b0…` BF16) and the same relative L2,
so this is the same arithmetic being timed. Baseline drift between A and C is
under 0.6 % in both dtypes, against a 24.3 % (FP32) and 29.0 % (BF16) reduction
in call time — a factor of ~50 between the effect and its error bar.

### Co-tenancy during the measurement, and why it does not change the verdict

The card is shared by user authorisation, so this is recorded rather than
claimed away. Every row logs `npu-smi` occupancy before and after itself;
`AICore`/`AIVector` usage read 0 % at every pre-check. Across the session a
foreign `python3` process came and went on card 1. Where it was present:

- **All four bd28 profile rows — the ones that set the acceptance bar — saw no
  foreign process at either check**, in both builds and both dtypes.
- The bd1 profile rows were **symmetric**: base and candidate each observed a
  foreign process at both of their checks, so those ratios are matched.
- The **FP32 sandwich saw no foreign process at any of its six checks.**
- The **BF16 sandwich did**: A clean, B clean at launch with one present by its
  post-check, and C with one present at both checks (310 → 870 MB resident).

The contaminated row there is **C, the baseline repeat**, and it came out only
0.51 % slower than the clean baseline A — so a co-tenant of this size perturbs
this workload by well under 1 %, two orders of magnitude below the 1.4085x
result. Contamination can only make a row *slower*, so if B was partly affected
its 1.3406 ms is pessimistic, which moves the verdict the safe way. No foreign
process was stopped, throttled or inspected beyond `npu-smi`, and no card was
reset.

**Verdict: the companion constraint is met on both dtype paths.** The post-change
configuration is faster than the best pre-change configuration by 1.3205x (FP32)
and 1.4085x (BF16) in uninstrumented host-visible time, and by 1.4565x / 1.4591x
in device kernel time. The host-inclusive ratio is the smaller of the two, which
is expected: five kernel launches plus five allocations are a fixed per-call cost
that does not shrink with the kernels. The two numbers are not subtractable — the
device figures come from instrumented captures and the host figures from
uninstrumented runs — so the gap between them is reported, not decomposed.

### Where the 85 % line stands after the change

T=1024, bd28, FP32 (BF16 in brackets):

| stage | share | `aiv_vec_ratio` | verdict |
|---|---:|---:|---|
| `gdn_bf01_scan`    | 41.70 % [42.19 %] | 0.938 [0.939] | ≥ 0.85 |
| `gdn_bf01_scores`  | 24.78 % [24.75 %] | 0.939 [0.945] | ≥ 0.85 |
| `gdn_bf01_output`  | 18.43 % [18.81 %] | 0.853 [0.854] | ≥ 0.85 |
| `gdn_bf01_wy`      | 11.21 % [11.50 %] | 0.871 [0.873] | ≥ 0.85 |
| `gdn_bf01_prepare` |  3.88 % [ 2.74 %] | 0.117 [0.283] vec, 0.656 [0.478] mte2, 0.349 [0.568] mte3 | **short on every pipe** |

So **96.12 % of device kernel time (97.26 % BF16) sits at or above 0.85 on the
vector pipe**, and the 3.88 % that does not is `prepare`, which is
data-movement-bound at `mte2` 0.656 — 19.4 points short of the line, on a stage
this change does not touch and whose absolute cost is 48 us. Taken with the
sandwich above, both halves of §6's acceptance line are satisfied: occupancy at
the line on everything that matters, and no regression against the best
previously measured configuration.

**`scan` is now the largest stage**, exactly as GDN-P1 predicted from the source
before this change existed (it predicted 32.4 % at bd16; measured 31.65 % at
bd16 and 41.70 % at bd28). It is also the one launch that cannot use bd28:
it partitions `B*HV = 32` items and `GetVecNum() == 2*block_dim` is already 32
at bd16, so this build's 513.725 → 515.110 us across bd16/bd28 (base build:
511.145 → 510.809) is the structural ceiling, not noise. The next forward round belongs there, and it is a different kind of
problem — a genuine sequential recurrence over chunks with a `B*HV` parallelism
ceiling, not a triangle with a removable guard.

## 6. What is left open

- **`docs/matrix/ops.json` is outside this task's write set**, so the GDN chunk
  forward entry still does not record a pipe-utilisation measurement. AGENTS.md
  §6 says an unrecorded kernel counts as unverified, so this needs a PM edit:
  the numbers to record are §5's table (four of five stages 0.853–0.945 at bd28,
  96.1 % of device time ≥ 0.85; `prepare` 3.9 % of time, `mte2` 0.656, short of
  the line) plus the candidate totals 1235.267 us (FP32) / 1219.032 us (BF16) at
  T=1024 bd28. The unit's own `contract.json` `measured.pipe_utilization` was
  updated here, since that file *is* in the write set.
- **`gdn_chunk_fwd/kernels/stages.py` (the legacy unit) and the four
  `gdn2_*` / `pgdn_*` copies still carry the flat triangle.** The legacy unit is
  labelled read-only and off the public path, so it is left alone; the `gdn2_*`
  units belong to GDN-2's track (`reserved_paths`) and were not touched. Whether
  the same rewrite is worth porting there is a separate decision with its own
  measurement — PGDN already has it (PK-08, `3541bcd2`).
- **Backward and decode are untouched.** `gdn_chunk_bwd` has its own triangle
  shapes; nothing here measured them.
- The `aiv_vec_ratio` counter-example in §5 is the fourth independent instance in
  this repository (DR-P1, BF-09-P1, GDN-P1, here). It is not a quirk of one
  kernel; on vector-bound `@vf` nests the ratio measures whether the issued
  instructions keep the pipe busy, not whether a faster formulation exists.

## 7. Reproduction

Per-run receipts, logs, exit codes and the raw profiler captures are in the
task's isolated device workspace (host-local; machine binding per
`machine_specs.md`). No traces are committed (AGENTS.md §10). The committed
compact summary — per-stage medians, every output hash, the case-sweep verdict
and the CCE per-file diff — is
`kernels/projects/a5/gdn_chunk_fwd_bf16/evidence/gdnp2-blocked-triangle.json`
(SHA-256 of the generated file recorded in the receipt;
every number in this document comes from it). Lost profiler captures — CANN
intermittently writes no `kernel_details.csv` at all — are retried and recorded
as attempts; only captures with a complete CSV containing the expected native
entries are kept, and each row records how many were kept.
