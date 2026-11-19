# Exploratory HiF8 KDA chunk forward

`ascend_fla.ops.kda_fwd.chunk_kda_hif8(q, k, v, g, beta, h0)` returns fresh,
contiguous FP32 `(o, ht)` from token-major inputs. This is the bounded V5
development candidate. The 2026-11-14 public suite passed 367 tests, including
80 native tests across both formats. R2 completed one native 192-case corpus
(96 per format) with full output collection; independent saved-output CPU replay
passed 192/192 cases, with Root acceptance of the original frozen RMS-normalized
and max-absolute gates. The 1152 comparisons include 72 reference-RMS-floor-active
comparisons; those passes do not establish ordinary relative-L2 accuracy. Native
and CPU counts concern the same rows and are not added. Final qualification
remains pending. See the
[current evidence status](../../../../docs/research/kda_mxfp8_hif8.md).
Historical calibration is spent and old failures remain preserved. Original
empirical budgets stay frozen. Pipe utilization and performance are unmeasured.

The repository's existing kernel-tree layout is the selected delivery layout,
as permitted by FP8-01 for PyPTO Pro. It does not implement the ascriptor
`unit.py`/`contract.json`/`run.py` harness. Use a source checkout containing this
tree; the current repository wheel configuration does not package `kernels/`.


## V5 candidate: dynamically normalized pair transport (unqualified)

Policy: `native-lowbit-score-normalized-two-part-transport-v5`.
F/J retain their exact original native low-bit bases, encoding/scale/transpose
policies and three FP16 corrections. All six other products W/U/WS/QS/JD/KtD
use four native FP16-input/FP32-accumulating Cube products. Nine shared operands
are A, Kabs, v, W, Qabs, oldState, D, Jlower and Ktail. A is shared by W/U;
oldState by WS/QS; D by JD/KtD; Ktail is split before both half transposes.

For each matrix, 64 SIMT threads write partial absolute maxima while latching
nonfinite source errors into their existing status slot (first error wins).
Nonfinite values contribute zero to max. A separate kernel's thread0 computes
`e=ilogb(maxabs)+1`, with e=0 for zero. A third kernel writes
`y=ldexp(x,-e); h=RNE16(y); l=RNE16(2^16*(y-FP32(h)))`.
There is no host scale read, clamp or explicit subnormal flush. Finite FP32
sources give e in [-148,128], |y|<1, |h|<=1 and |l|<=16. Each product restores
its hh/hl/lh/ll dot directly with `ldexp(dot,eA+eB-shift)`, shifts0/16/16/32,
and sums in that order in FP32. Exponent sums are[-296,256]; term exponents
reach[-328,256]. No intermediate FP32 scale or scale product is materialized.

Under gradual rounding, a conservative absolute representation bound is
`2^e*(2^-22+2^-41)` plus any FP32 normalization underflow (at most
`2^e*2^-150`). This is not an end-to-end budget guarantee or an all-value
relative-accuracy claim. Actual822 scalar RINT, ilogb/ldexp semantics at the
extreme exponents, high/low subnormal conversion and actual Cube consumption
require verification. Existing V4 observations do not automatically qualify
these new producers. No FP32-input Cube capability is assumed. The independent
CPU policy uses exact binary64 powers then explicit FP32 narrowing, ideal FP32
contractions and its own per-format pair helpers; it does not import native
helpers or fit measured native results. Unquantized S remains unchanged.

Source-counted costs per head/chunk (not profiling): 2 original low-bit Cube
calls +30 FP16 Cube calls, 88 logical64x64x64 GEMM steps; 9 partial-max,
9 exponent, 9 split, 18 half checks and 6 combine launches. Total scheduled
launches are128 for HiF8 or133 for MXFP8, plus per-call constants15/21;
status synchronizations remain2/3. Compared with V4, +43 launches and
+764196 retained GM bytes/head/chunk: +122880 half planes +2340 max/exponent
metadata -16384 obsolete A residual +557056 dot outputs +98304 combine outputs.
At24 head/chunks this is18340704 additional retained bytes. Max scans read
294912 source bytes/head/chunk. New direct-GM SIMT helpers reserve no explicit
Vec tiles; prior explicit Vec peak33024 and FP16 Cube Mat16384/Left8192/
Right8192/Acc16384 reservations remain. Register/spill/resource acceptance and
hardware performance are unmeasured. All new allocations remain retained until
final synchronization or failure-path drain.

V5 remains unqualified. The 2026-11-14 status records bounded public/native
execution and collection on the declared822 archive; independent R2 saved-output
replay passed 192/192 under the original frozen numerical gates. This does not establish all-value subnormal
semantics, complete stream/lifetime coverage, resource limits or performance.
Frozen budgets, generators and historical failures are unchanged. V2-V4 evidence
remains bound to its original bytes; see the current research status for scope.

The V2–V4 sections below are historical policy and evidence, superseded for
current arithmetic by this V5 section.


## Public contract

| Input | Shape | Storage |
| --- | --- | --- |
| q, k | `[B,T,H,128]` | uint8 HiF8 carriers |
| v | `[B,T,HV,128]` | uint8 HiF8 carriers |
| g | `[B,T,HV,128]` | FP32, prepared natural-log decay |
| beta | `[B,T,HV]` | FP32, prepared coefficient |
| h0 | `[B,HV,128,128]` | FP32, K first; required, nonzero allowed |
| o | `[B,T,HV,128]` | FP32 |
| ht | `[B,HV,128,128]` | FP32 |

Support is explicitly finite: `B in {1,2}`, `T=64*C`, `C in {1,2,3}`,
`(H,HV) in {(1,1),(1,2),(2,2),(2,4)}`, `K=V=128`, chunk size 64,
`block_dim=1`, `device='a5'`, scale `None` or exactly `128**-0.5`. There are
24 shape routes. No normalization/activation, optional state, custom output,
autograd, varlen or other option is provided. Inputs must be contiguous on
one NPU, with `requires_grad=False`. Logical head `hv` uses `hv//(HV//H)`.

Every input pointer must be 32-byte aligned: the GM paths move complete
32-byte datablocks and all declared row pitches are multiples of that size.
An aligned nonzero storage offset is accepted. This derives the required
alignment from the selected paths; the opt-in tests also check aligned offsets.

Decoded supplied bytes define the mathematical input. Native validation
requires finite decoded `abs(q),abs(k)<=1/16`, `abs(v),abs(h0)<=1/4`,
`beta in [0,1]`, `g in [-1/64,0]`. HiF8 NaN code `0x80` and infinity codes
`0x6f/0xef` fail, as do nonfinite coefficients/state. No host decode,
quantization, gate scan, solve, or contraction computes device outputs.
The value domain is finite and bounded; the frozen empirical envelope below
has no universal all-value guarantee.

Only the observed CANN SoC name **Ascend950PR_957b** is accepted. The lazy
guard calls public `aclrtGetSocName` in the input tensor's device context,
using the sole already mapped `ASCEND_TOOLKIT_HOME/lib64/libascendcl.so` with
`RTLD_NOLOAD`. It does not load another ACL library or infer hardware from
framework core counts. No A2/A3 or other A5 SKU support is claimed.

## Caller setup and execution

Importing the public module imports neither torch nor NPU/framework code.
The caller prepares its NPU runtime and explicitly configures the PyPTO target
before the first operator call, using the same minimal setup as the baseline:

```python
import torch
import torch_npu
import pypto
from pypto_pro.runtime.platform import get_platform_info

pypto.platform.npuarch = '3510'
get_platform_info(force_refresh=True)

from ascend_fla.ops.kda_fwd import chunk_kda_hif8
o, ht = chunk_kda_hif8(q, k, v, g, beta, h0)
```

The entry checks the configured arch, and fails if it is wrong. It does not
mutate global framework target configuration or reload a full SKU profile.
The frozen baseline used declared framework revision
`822cded818377f2fd6ef508d4e7eb3e897431615` and the 782-file archive manifest
SHA256 `a48043f0b541231174e3d9feb2f915d48596289d3b9d1761720b7b87bfc5d454`,
with package metadata 0.3.0, CANN SDK 9.2.0 and separately identified OPP
9.2.0. These are archive identities, not a claim of git verification.
Local source revision f19 is a different parser and is not native parse proof
for this candidate. Other runtime versions have not been qualified.

Native decode and full input-range checks precede recurrence consumers. A
64-element int32 status record is fully initialized natively; each SIMT lane
owns one slot across ordered launches. NaN is tested explicitly in addition
to lower/upper bounds. The wrapper synchronizes the current stream and reads
only that 256-byte record to raise stable frontend errors. Each narrowed FP16
operand and the final FP32 outputs are checked for finiteness, followed by a
second status synchronization before outputs are returned. All intermediates
remain alive until then. This synchronous checking cost is part of the API;
no asynchronous latency or graph-capture support is claimed.

## Arithmetic and specialization

`F=Kplus@Kminus.T` and `J=Qplus@Kminus.T` use native HiF8 Cube. Each operand
passes FP32 -> FP16 nearest-even (`CAST_RINT`) -> HiF8 `CAST_ROUND`, ties
away from zero, saturation ON. CTRL60 is saved, cleared while encoding, then
restored; CTRL48 is preserved. `Kminus` is shared between F/J.

V5 W/U/WS/QS/JD/KtD each use the four normalized paired-FP16 contractions
described above, with FP32 accumulation and inverse-exponent restoration.
External v is natively decoded before splitting. The old state and D remain
shared across their two consumers. Recurrent state remains FP32; WS and QS
consume the same old state before state advancement. K128 Cube uses two K64 panels with init then accumulation.
Output scaling follows the contraction sum. The score compensation is an explicit accuracy repair; it changes the
policy and adds six FP16 Cube products per chunk/head. No speedup is claimed.

Module-level Vector load/store entries use actual b/start/h/hv coordinates and
dynamic tensor metadata. Physical tile dimensions 64/128, layouts, resource
addresses and conversion modes stay fixed. Direct physical SIMT tensor
arguments need concrete strides in the declared822 lowering, so reorder,
gather and status-check wrappers use `pl.STATIC` shape descriptors. Actual
input extents select those native descriptors; there is no exact-shape
dispatch table or generated per-shape source. Specializations may cover all
24 routes. Historical v2 source-bound native calibration covered those routes on the
declared822 archive; it does not qualify v4. Binary reuse is not claimed.

`kernel.py` retains the baseline VF arithmetic, Cube kernels, triangular solve,
layout-conversion bodies, resource addresses and control-register protocol.
The baseline kernel SHA256 was
`e9c2f96f0226c01dae50e2db51f3ee32c91ab9aa986a605a6bab10540d749d3a`,
source identity `baf9a06d7c8907cb47b116fd6c3171d720603c8dd4ba6e858086931b9de6ad7f`.
Its native success covered B1/C3/H2/HV4 only and does not validate this rewrite.
Per-entry resource reservations are listed in the kernel docstring; compiler
resource acceptance and SIMT spills remain unmeasured. Adapted CANN idioms keep
their copyright header; the license is in [LICENSE.CANN](LICENSE.CANN).

## Historical precision policy v4: scaled Ktail residual for the final state

V4 retains V3's unscaled two-part A solve and the intentional native low-bit
score codecs. Only final KtD transport changes: `Kh=RNE16(Ktail)`,
`Kl=RNE16(2^24*(Ktail-FP32(Kh)))`, then
`update=FP32(high_dot + FP32(low_dot*2^-24))`, where the two native paired-FP16
Cube dots are `Kh.T@Dh` and `Kl.T@Dh`, with FP32 accumulation. A dedicated VF
split and VF inverse-scale/add retain the high-then-low combine order. Dh,
Wh, Sh, score halves, all masks/scales/transposes and FP32 state decay/add keep
their prior rules. Each format supplies its own independent CPU KtD policy.
Policy tag: `native-lowbit-single-fp16-score-two-part-solve-scaled-ktail-v4`.

The Ktail bound `|Ktail|<=1/16` gives scaled residual magnitude at most 256.
Nonzero mathematical Ktail is at least `2^-22*exp(-63/64)` for HiF8 and
`2^-10*exp(-63/64)` for bounded MX inputs. Under gradual binary16 underflow,
residual transport has absolute half-quantum `2^-49` in the scaled subnormal
region. These are representation bounds, not end-to-end accuracy claims.
Native conversion and Cube consumption of both subnormal high and low parts
still require verification; no flush-to-zero safety is assumed. The factor
`2^24` is justified only for Ktail.

Per chunk/head, V4 has 15 FP16 Cube launches plus the two original low-bit
score launches (one additional FP16 launch). KtD uses 8 rather than 4 logical
64x64x64 Cube products. Added retained GM is 163840 bytes per chunk/head:
low Ktail and its transpose (32768), low dot (65536), and combined update
(65536). The maximum domain retains 3932160 additional bytes across 24
chunk/heads. Split Vec reservation is 1024 bytes; combine is 1536 bytes;
peak explicit shared Vec remains 33024 bytes. Resource acceptance/spills and
native material transport remain unverified. The 64-int32 status record,
six-int64 FP8 controls, FP8 conversions and status synchronization counts are
unchanged; both Ktail halves receive finite checks. Launch count grows by four
per chunk/head. No performance improvement is claimed.

V3 calibration is FAILED: its first 13 of 582 public calls had 12 PASS and one
HiF8/B1/C1/H1/HV2/seed004/cancellation secondary final-state RMS failure.
A native Ktail producer differing by one FP32 ULP crossed a binary16 midpoint
(9544 to 9545). This failure and all historical qualification failures remain
recorded. V4 is an unqualified development candidate; actual822/native/FTZ
validation, the full 582 calibration and separate unseen qualification remain
outstanding. Frozen budgets and fixture generators are unchanged.

## Historical V3 solve policy: two unscaled FP16 parts for the solve

The score policy remains exactly the v2 native low-bit base plus three FP16
cross products described below. The retained W/U solve-operand representation is:
`Ah=RNE16(A)`, `Al=RNE16(A-FP32(Ah))`, with no scale applied to Al. Both parts
are shared by W and U. For the existing `Kh=RNE16(Kabs)` and `vh=RNE16(v)`,
`W=FP32(Ah@Kh)+FP32(Al@Kh)` and `U=FP32(Ah@vh)+FP32(Al@vh)`.
Each dot uses the existing native paired-FP16 Cube with FP32 accumulation;
a separate VF add combines the high dot then the low dot before downstream
narrowing. Wh, Dh, Sh, Jlower, masks, FP32 gate scan, state update and all low-bit
score scales/transpose policies retain the V3 rules; Ktail uses V4 above.

`split_a` has an explicit 64×64 ABI and fully writes Ah, Al and the FP32
residual. It immediately widens the ZERO-layout narrow register, preserving
all 64 logical lanes, then uses PACK_B32 for dense half outputs. Its four
nonoverlapping depth1 Vec rows total 768 bytes. `sum_products` uses 1536 bytes
for three FP32 128-element rows. Peak explicit shared-helper Vec reservation
remains 33024 bytes, below 216 KiB; compiler acceptance and spills still need
verification on the declared822 toolchain. All new GM allocations and both dot
outputs stay alive through the final status read or failure-path stream drain.
Ah and Al each receive the existing meaningful finite-FP16 validation.

## Retained score accuracy policy from v2

F and J each retain the original native low-bit Cube product `P0`. Decode the
actual internal payload (including MX internal E8 scales), let `high=FP16(DQ)`
and `residual=FP16_RNE(original_FP32-DQ)`, and form three paired-FP16 Cube
products `C1=highA@residualB`, `C2=residualA@highB`, `C3=residualA@residualB`.
The FP32 score is `(((P0+C1)+C2)+C3)`. This includes the error from the initial
FP16 rounding and low-bit encoding. Kminus payload and decomposition are shared
between F/J. HiF8 quantizes before byte transposition; MX transposes FP32
Kminus before right-axis quantization/scaling. This score formula is retained
in v4; W/U use the two-part solve policy above. Masks, GQA mapping and FP32
recurrent-state arithmetic retain their prior policy.

All finite decoded HiF8 values and bounded E4M3FN times E8 scales0.5/1/2 are
exactly FP16 representable. Residuals may contain FP16 subnormals; the
historical v2 native calibration checked the observed score producers/consumers,
without proving all possible subnormal values or the new Al consumer. This
is a disclosed precision change and additional work, not a fallback or a
performance optimization. Fixture generator versions and input strata remain v1.
The historical v2 calibration below is the budget origin; it does not qualify
v4, and the old-policy heldout failure remains recorded. New unseen qualification
is required after source binding; no heldout inputs are generated here.

## Independent references and tests

`reference.py` contains a CPU FP32 token recurrence and independent balanced
chunk algebra with a library triangular solve. Neither imports device code.
They accept decoded inputs, so the math helpers can be reused for MX. The
HiF8 policy graph additionally applies each disclosed quantization boundary;
its contractions and exponential are ideal FP32 reference operations.
`codec.py` retains the independent bitfield equation and nearest-finite
encoder. Its reused, hash-bound 63,488-finite-FP16 codec proof is identified
in that file; exhaustive codec validation is not rerun here.

`fixtures.py` declares generator `hif8-bounded-v1`, eight calibration seeds
0..7 and four held-out seeds 100..103. Twelve strata cover signed dense and
coordinate-coded inputs, beta endpoints/alternation, zero/max/mixed gates,
tiny nonzero values, cancellation, correlated keys and decoded boundaries.
Development smoke checks use a separate seed. The generator is available for
reproducibility checks; the completed calibration and its limits are below.

CPU algebra tolerance checks agreement of two FP32 formulas only. Optional
private tracing uses `_entry.execute(..., trace={})`; public returns only
`(o, ht)`, with no diagnostic snapshots or canary backing allocations.


## Frozen numerical acceptance (2026-11-13)

The budget was frozen at `2026-11-12T23:25:51Z` before any heldout execution,
from approved draft SHA256
`3ed5edff0f822d2371c9281575a52b690ac5ca6bf98a2224f96fbd6e7aa21894`.
Both references store literal thresholds and provenance dictionaries; no runtime
loader or FLA dependency is introduced. The historical v2 budget-origin source aggregate is
`497fb1066b255bd5b3e8c725ee1f385fa5fe80ec6c3ebf9702f6951c9c887d42`
(21-file manifest SHA256
`93e1d79620a944ba3b24ac73f42d37a25069a3f342d8cc5e6e869d32f9198dd2`).
Those source hashes describe the historical budget origin, not current-source
qualification. V3 changes the entries, shared helpers and CPU references; the
codec, fixtures, domain and all literal thresholds/formulas remain unchanged.

Let `D` be native output, `Q` the matching version of the CPU policy graph and `FLA` the
pinned official FP32 recurrence on decoded supplied bytes/scales. `S_ind` is
the independently authored CPU recurrence. For each output independently,
`RMSnorm(A-B)=RMS(A-B)/max(RMS(B),2**-20)`. Raw relative L2, reference magnitude,
floor activity and max absolute difference remain reported: the fixed floor is
an acceptance engineering choice for zero/tiny references, not an accuracy theorem.
Raw relative L2 is zero for two zero norms and undefined otherwise when only
the reference norm is zero. **Both RMSnorm AND maxabs must pass**, in addition
to finite outputs and separate ABI/domain/rejection/reproducibility checks.

| Format/output | Primary D−official FLA: RMSnorm, maxabs | Secondary D−Q: RMSnorm, maxabs | CPU Q−FLA: RMSnorm, maxabs |
| --- | --- | --- | --- |
| HiF8/o | 0.0530, 0.0000865 | 0.000425, 0.00000221 | 0.0526, 0.0000843 |
| HiF8/ht | 0.00779, 0.000137 | 0.0000280, 0.0000263 | 0.00777, 0.000111 |
| MXFP8/o | 0.0527, 0.000146 | 0.000424, 0.00000440 | 0.0523, 0.000142 |
| MXFP8/ht | 0.00794, 0.000247 | 0.0000233, 0.0000380 | 0.00791, 0.000209 |

For each format/output let `rhoFLA=max(RMS(FLA),2**-20)`,
`P=max_CPU472 RMS(Q-FLA)/rhoFLA`,
`I=max_native48 RMS(D-Q)/rhoFLA`, and
`E=max_CPU472 RMS(S_ind-FLA)/rhoFLA`.
Primary RMS threshold is `ceil3sig(1.25*(P+I)+E)`, using the same FLA denominator
for both triangle terms. Primary maxabs is
`ceil3sig(1.25*(max_CPU472 maxabs(Q-FLA)+max_native48 maxabs(D-Q))
+max_CPU472 maxabs(S_ind-FLA))`.
Secondary RMS is `ceil3sig(1.25*max_native48 RMS(D-Q)/max(RMS(Q),2**-20))`;
secondary maxabs is `ceil3sig(1.25*max_native48 maxabs(D-Q))`, extra margin zero.
CPU quality RMS is `ceil3sig(1.25*P+E)`; CPU quality maxabs uses the matching
CPU terms. `ceil3sig` means Decimal arithmetic rounded toward positive infinity
to three significant digits. Exact calibration terms are retained in metadata.
The array triangle inequality is exact; the maxima/headroom envelope is empirical.
The measured oracle-order allowance deliberately double counts some primary
discrepancy. It is not a universal bound on native rounding or accepted values.

Historical v2 calibration contains **472 CPU cases with the official FLA oracle**, and
**52 A5 native calls: 48 unique cases = 24 shapes × two formats, plus four
same-source default/nondefault-stream repeats**. Four earlier complete native
calls on the same source also replay under these limits (528 total CPU/call
records). Repeats are byte identical at declared block1; other block dimensions
were not tested. The native scope is A5 `Ascend950PR_957b`, private CANN 9.2.0,
matching compiler/OPP identity described in the research note, block_dim1 only.
These are historical v2 observations on a finite empirical domain, with no
universal accuracy, model-quality or performance claim. Heldout seeds100..103
were unexecuted at freeze; later old-policy heldout failed as described above.
The v4 source requires fresh validation, and FP8-01 is not complete.

The archived legacy-policy triangle lowerbounds reject all four selected seed7
cancellation/boundary cases. Fresh direct legacy replay and the omitted-J
highA×residualB control are incomplete: both isolated CPU attempts stopped with
SSH255 and zero numerical output. No pass/fail is inferred from those attempts,
and no threshold was widened.

### Pinned official oracle and execution

Test authority is [official FLA `fla/ops/kda/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/e52dbc0ea19d3a40d7ab7f9eed855d2b473994d2/fla/ops/kda/naive.py),
commit `e52dbc0ea19d3a40d7ab7f9eed855d2b473994d2`, blob
`51ff7076b26244366cf7ed2999ed13052da19cd5`, source SHA256
`60a32285d4b67068ff633b48bbe8ab31028066d24f00d27e12199a88fc73f016`,
under the upstream [MIT license](https://github.com/fla-org/flash-linear-attention/blob/e52dbc0ea19d3a40d7ab7f9eed855d2b473994d2/LICENSE).
The caller supplies this file through the absolute local path environment variable
`ASCEND_FLA_KDA_NAIVE_PATH`. Tests verify the complete source SHA before executing
it; no download or installed `fla` package is used. Its CPU dependencies are
PyTorch and einops. `ascend_fla/reference/kda.py` is not this pinned authority.
The exact calibration wrapper calls `naive_recurrent_kda(q,k,v,g,beta,
initial_state=h0,output_final_state=True)` on FP32 token-major decoded inputs.
Official FLA itself performs GQA repeat_interleave; there is no additional head
expansion, state transpose or gate preprocessing. Default scale is `128**-0.5`.

```bash
python -m pytest tests/test_kda_fwd_mxfp8_hif8.py -q
# Official CPU quality checks, using caller-provided pinned source:
ASCEND_FLA_KDA_NAIVE_PATH=/absolute/local/naive.py \
ASCEND_FLA_TEST_KDA_OFFICIAL_CPU=1 \
python -m pytest tests/test_kda_fwd_mxfp8_hif8.py -q
# Explicit native qualification for BOTH formats on the qualified A5 environment:
ASCEND_FLA_KDA_NAIVE_PATH=/absolute/local/naive.py \
ASCEND_FLA_TEST_HIF8_NATIVE=1 ASCEND_FLA_TEST_MXFP8_NATIVE=1 \
python -m pytest tests/test_kda_fwd_mxfp8_hif8.py -q
```

The native fixture explicitly sets public PyPTO architecture3510 and refreshes
platform information; the operator only checks it. Native qualification checks
both D−official FLA and D−Q and also the CPU Q−FLA quality gate, independently
for o/ht. All24 shapes use already-consumed calibration seed0/strata; this is a
reproducibility check, not heldout. Missing native packages, oracle source or
oracle dependencies fail an opted-in run with their original reason. Default
CPU CI skips these explicit qualification tests. Synthetic bad-output tests
exercise nonfinite, RMS-only and maxabs-only failures for every format/output/
gate combination. Passing local static tests is not native qualification.

Remaining work includes v4 CPU/native validation and new unseen qualification, the incomplete
negative controls, state-handoff/lifetime checks, full resource characterization
and performance measurement. Skill PR `!1012` concerns the kernel workflow;
it is not an operator delivery PR or proof of FP8-01 completion.
