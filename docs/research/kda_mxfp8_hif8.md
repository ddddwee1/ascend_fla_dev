# FP8-01：A5 KDA chunk 前向 MXFP8 / HiF8 研究记录

状态（2026-11-14）：V5 有界前向已有公共回归及 R2 原生执行/收集证据；
R2 的独立 saved-output CPU 输出复核已完成 192/192，Root 已接受原冻结数值门禁；最终资格化未接受。
本文可供审阅，不声称 FP8-01 完成、整个 KDA 算子族达标、全域精度、模型质量或性能。
所有六个 non-score Cube 产品使用动态归一化 high+2^-16 low 的四项原生乘积；
F/J 原编码、原生 low-bit base 与三项 correction 保留。冻结预算、生成器和历史失败均保留。
历史 V4 原失败例已定位为前块 Cube FP32 累加差异经后块 Sh/Dh 单 half 放大，仍保留。

## 当前证据范围（2026-11-14）

| 记录 | 实际结果 | 结论边界 |
|---|---|---|
| 公共测试 C1 | 314 PASS / 1 FAIL / 52 未运行 | 历史失败保留；后续 C2 不抹去本次失败 |
| 公共测试 C2 | 全文件 367 PASS / 0 FAIL / 0 SKIP，含 80 native PASS | 公共回归；不是 367 个新的独立 case，也不是全仓 host 测试 |
| R2 独立 CPU corpus generation | 一次 192/192 PASS | 仅输入/参考 corpus 生成；不是原生输出的独立复核 |
| R2 原生执行与收集 | 一次 192/192 PASS：HiF8 96 + MXFP8 96；1152 比较、2304 冻结阈值检查 | 输出完整收集、原始日志及 drain 保留、源身份未变；只接受执行与收集范围 |
| R2 独立 CPU 输出复核 | 一次 192/192 PASS；1152 比较、2304 冻结阈值检查 | Root 接受原 192 例的冻结 RMS-normalized/max-absolute 数值门禁；不扩展 domain 或最终资格化 |

原始收据 SHA256：C2 `699ab7e117bc49f70a8fa9e37613fdda328117e778805186d0efec43cd01158b`；
R2 CPU generation `351ac7f7442b1bf866224d5ab2590e8b059c37f37047e0b03cbe203174b08333`；
R2 native `95b6e5198ac1c49848ef41424c9c97d0ca3cf05a584d5c66bb02b774a3d7a8a1`。
后者原始收据中的 ROOT pending 字段及当时仅接受执行/收集的审核范围保留，不改变其
`qualification=false`。后续独立 CPU 复核结果 SHA256 为
`5b39f0420e6abf43208bb180a63562e8b24ab30118e4969fa69292a9de01d6e8`；
Root 数值验收记录 SHA256 为
`f5e75b01e190a4d9d4a5c9fbbf6396b9a8bee92fb3723a6e1f6d236a1edd153e`，
[公开 STATUS](https://github.com/ddddwee1/ascend_fla_dev/issues/165#issuecomment-6873229057)
记录其受限范围。原始收据含私有环境信息，公开材料只使用脱敏字段及来源哈希。

原 192 例为 HiF8 96 + MXFP8 96；native192 与独立 CPU192 核验同一批冻结行，不与
彼此、C2 或旧校准次数相加。1152 项比较中 72 项激活 reference RMS floor（HiF8 48、
MXFP8 24）；RMS-normalized 使用 `max(reference_RMS,2^-20)`，raw relative-L2 另列，
不据 floor-active 通过宣称普通 relative-L2 精度。原输入抽取仍为 SPENT，未新增 NPU
或输入抽取，也无剩余回放许可；不授予全族、全域、FP16/GDN 或性能验收。

执行环境为 A5 `Ascend950PR_957b`、arch `3510`、选中 CANN SDK `9.2.0`；
OPP 另以 `version.info` 确认 `9.2.0`，其 SHA256 为
`3ad8a7c642e5ec505c2feb293ed327fb007b93997f3096b38842fec1f4c0fe14`。
PyPTO / PyPTO Pro 包元数据为 `0.3.0`，声明 revision822 及配对 ISA 仅由下文
782 文件归档字节身份绑定，不声称已核验 Git checkout；不继承其他 SDK/工具链结论。

原 582 calibration 与独立 CPU582 为已消耗的历史证据，不再次作为新独立样本。
本轮仅为文档/说明更新：另附新源码哈希、精确 diff 及去 docstring AST/代码字节等价记录；
历史收据仍绑定原测试源码，不替换其 source21、current22 或旧 calibration basis22。
完整 host 在 `51d82fd` 已通过 1882 passed / 134 skipped（25.15s，exit0）；
PM 已批准单行 legacy assertion 修正，当前 official `88e13d2` 已反映写集扩展。
资源/设备性能表征及 PM 最终审阅合入仍待完成；本次文档更新未重跑 host，不外推 FP16/GDN。

## 同步公开调用耗时观察（2026-11-14）

这是两个保留边界案例的 checked-public-call wall 观察，不是内核、设备 task 或优化性能验收。
两格式均为 `B=1,T=192,C=3,H=2,HV=4,K=V=128`、chunk64、block1；
q/k/v 为 uint8 编码，g/beta/h0 为 FP32；MX 的 scale_q/k/v 为 uint8 E8M0，
公开返回 `(o,ht)` 为 FP32。复用原 C2 的 HiF8 #23 / MXFP8 #24 已有输入，没有新抽取或 oracle 重评。

每格式实际 8 次调用：1 次 cold（可编译）和 2 次 warmup 排除，随后 5 次计时；
共 16/16 返回并通过调用后 ABI/有限性/输入来源/重复输出检查。输入预先加载并驻留同一地址，
不清 L2。每次显式同步 caller current stream；表内单位为 ms，保留全部五个样本。

| 格式 | sample1 | sample2 | sample3 | sample4 | sample5 | median | min / max |
|---|---:|---:|---:|---:|---:|---:|---:|
| HiF8 | 236.290966 | 345.520582 | 234.287932 | 234.393951 | 233.979690 | 234.393951 | 233.979690 / 345.520582 |
| MXFP8 | 250.744211 | 250.812023 | 276.475212 | 273.588693 | 245.531153 | 250.812023 | 245.531153 / 276.475212 |

Cold 公开调用分别为 48.857764948s / 20.248585239s，仅作编译及初始化观察，不混入样本。
计时包括公开入口 metadata/校验、输出和中间分配、native decode/math/dispatch、内部
2/3 次 status 同步及 D2H、显式 post-sync；排除输入载入/H2D、首次编译和样本外输出复核。
没有 Event/profiler 时间、硬件 task 数或最快正确实现对照，不能据此声称 speedup、85% pipe 达标
或真实模型性能。两个格式也不是相同编码 workload 的相互速度基线。

实际运行使用原 C2 测过的 production 源码；不将当前交付字节重标成已经原生计时。
与本地 `51d82fd126a76c442621eb5b9826fbf8720bf494` 的六处差异为三处 Python
非-docstring AST/代码等价（`ascend_fla/ops/kda_fwd.py`、两格式 `kernel.py`）及三处 Markdown
字节不同（本文、两格式 README）。本次仅新增本文说明，不改生产源码或重新运行 host/native 测试。
原 operator21 SHA256 为 `0d3d75fa4636243a55c188063dc7aebd0d725d5084910b6b97691b515f96ff28`；
原 full22 为 `e7bc96cd89d58adfb510543b3fd440c2e14cb2fc0d6f0da4d28c075e19400484`。
wall runtime inventory SHA256 为 `92860b5676f25e7755f410e8ff2b64a4f4dcd084b8beb141fec18d9d8b28bbdd`。

环境仍为 A5 `Ascend950PR_957b` / arch3510、CANN/OPP9.2.0；框架元数据0.3.0，
以既有 782-file 归档 manifest SHA256
`a48043f0b541231174e3d9feb2f915d48596289d3b9d1761720b7b87bfc5d454`
绑定，声明 revision822 及配对 ISA 不作为 Git checkout 证明。OPP 版本哈希同上。
每 case 自己 cold 后的生成文件/映射观察在 7 次后续调用中稳定，且重复输出哈希一致；
MX cold 可改先前生成文件（11 pin records、2 byte hashes、3 旧映射路径移除），因此不声称整阶段
固定二进制或完整 executed-binary closure。生产部署源码前后相同，严格 drain/leader wait、
无残留、前后 IDLE、lock 释放与原 owner 保持均留证。

wall report SHA256 `fd7785ec47ea169abcd1715bd6ceec7ae86123cdc9041183f6b82b7a2f07143a`；
raw child report `5f20532452edb1ddad66101564cd1a7af2c22324e6c7338dc6ae0e89bc75945c`；
actual index `d4e2a34d1a1be7baef9b3b4afff90e9243a2960a72a70934a8574f60bc0e5504`；
独立 runtime review `bd4cd37694c53b1d5f3003917e037965e8a2cf1b9f0244a3f35b3f411d394359`；
Root observation acceptance `59dbc0276a0a231b5e98cd2b597e3f532daa8212eb41eed7568fbbec7c454d88`。
接受范围仅为上述同步公开调用耗时观察；不修改冻结数值预算、domain、历史 native 身份或最终资格化。

### 单 active 窗口的硬件任务诊断（2026-11-14）

两个格式分别复用上述保留输入与原 C2 production 源码，各执行 1 次排除的 cold、
1 次带 profiler 的 active 公开调用和至多一次离线导出；没有新输入或 oracle 重评。
两批各 2/2 返回、context/step 各 1，且完整 raw 枚举与复制字节核验、严格 drain/wait、
无残留、26 部署 pin 相同、前后 IDLE/source/lock 释放均保留；各自两次预算已消费，无剩余许可。
这两个 active 观察与前文无 profiler 的五样本 wall 试验分别记账，不互换计时口径。

| 格式 | 独立任务键 | AI_CORE / AI_VECTOR_CORE | 符号组 / generated wrappers | Σ TaskDuration(us) | 完整 raw / export（文件、bytes） |
|---|---:|---:|---:|---:|---|
| HiF8 | 1551 | 384 / 1167 | 24 / 36 | 28714.100 | 54、698929 / 83、8210393 |
| MXFP8 | 1617 | 384 / 1233 | 30 / 44 | 30608.585 | 54、722237 / 83、8533749 |

任务键为导出记录的 `(device,stream,task)`；时长单位为 us，所有值有限且为正。
独立审查逐行核对 name/type/start/duration，另各排除 task_time 中 2 个 PLACE_HOLDER_SQE。
归属只到符号族：HiF8 的 6 个、MX 的 8 个多形状名称不能唯一映射到单一 `.so`。
以下是单个 active 窗口中不同变体/阶段的任务分布，不是同一内核的重复采样统计。

| 格式 / 符号族 | count | TaskDuration(us) min / median / max | exported cube_utilization(%) min / median / max |
|---|---:|---|---|
| HiF8 / native HiF8 score | 24 | 1.410 / 1.5295 / 1.730 | 2.422 / 2.5345 / 2.630 |
| HiF8 / cube_mm_f16 | 360 | 1.510 / 1.8145 / 2.795 | 2.296 / 2.6915 / 3.008 |
| MXFP8 / mx_score | 24 | 1.380 / 1.488 / 1.790 | 2.343 / 2.477 / 2.707 |
| MXFP8 / cube_mm_f16 | 360 | 1.512 / 1.869 / 3.027 | 2.226 / 2.701 / 3.031 |

`cube_utilization(%)` 与另列的 `aic_mac_ratio` 不可混用；CSV 列头不是 exporter 公式或
底层计数器实现核验。任务时长之和不是 wall latency，任务字段没有整算子分母，不能声称
整算子利用率、speedup、85% 达标、最快配置或最终性能/数值资格。环境和归档版本绑定同上，
不外推真实模型形状或未观测版本。

HiF8 source inventory SHA256 `fb9d5682459fa39ee1046385a6af80aea75435ef5d0a541f6c85f5b7b65015cc`；
op_summary `ec152ad6bd695952183f670b74c9768102eb0c101ef4b6b6e93307b6349a3563`；
actual report `d802f39ab5b639bd0299436c761868817f96db1472978e468f7ffaa67b93587f`；
peer review `bf29590bced64014575d5654fa6fba9a96012697d11221d6644df961db6a1445`；
Root observation `56785ea3c2e7b1fa155933eb17bef5996fcde6e150824428fdbe6a81fda3edc2`。
MX source inventory `94bd3d2b4b49b5a589c5b775a1b0fff22642d76f2165c5adefa177a9dfb357e1`；
op_summary `b231f7e9d0f70b31d72cfec17fb8be0a5398811985ce4a3cfd04d59736f9bf7f`；
actual report `e94f66528734c29549e7cdf41d609eb75af321ce661f0d9a321e2181d1b9d82f`；
peer review `a5334de4f5c67446a360391cfa91d1859603558b3ca090d4de0ecf727315acd7`；
Root observation `55b6d60a4e4d6f6a097bba56f48462b8489e5921674d55fd2a256e9d0d2c92d8`。
这些独立审阅/Root 接受仅覆盖完整采集、正硬件记录与符号组观察，不改变原数值预算和资格边界。

## 范围与依据

- 正式规格：`docs/pm/tasks/FP8-01.md`；任务：<https://github.com/ddddwee1/ascend_fla_dev/issues/165>。
- 本切片仅覆盖 A5 的 KDA chunk 前向 MXFP8 / HiF8。动机是用户批准的探索性工作，
  当前没有目标模型点名要求这两种格式，不补造模型需求。
- 用户当前推进顺序为先完成 KDA，再推进 GDN。正式低比特前向任务 #165 已派单；
  FP16 需求 #167 的 owner gate 仍未解决，GDN 尚未申领。本文 hybrid 内部采用 F16
  contraction 的精度 policy 不代表正式 FP16 任务已实现或获准验收。
- int8、mxfp4、hif4、RHT 不因本任务放行；不外推 A2/A3 支持。
- 依据：`AGENTS.md` §2/§5/§6/§7、`docs/pm/PROTOCOL.md` §3.7/§4、
  `docs/pm/START.md` 与 `docs/handoff.md` 的验证及交接纪律。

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

## Retained V3 solve policy: two unscaled FP16 parts for the solve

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

## Frozen numerical acceptance (2026-11-13)

The budget was frozen at `2026-11-12T23:25:51Z` before any heldout execution,
from approved draft SHA256
`3ed5edff0f822d2371c9281575a52b690ac5ca6bf98a2224f96fbd6e7aa21894`.
Both references store literal thresholds and provenance dictionaries; no runtime
loader or FLA dependency is introduced. The historical v2 budget-origin source aggregate is
`497fb1066b255bd5b3e8c725ee1f385fa5fe80ec6c3ebf9702f6951c9c887d42`
(21-file manifest SHA256
`93e1d79620a944ba3b24ac73f42d37a25069a3f342d8cc5e6e869d32f9198dd2`).
These hashes bind the historical budget origin, not v4 qualification. The v4
entries, shared helpers and CPU policy references change; codecs, fixtures,
domain, formulas, literal thresholds and the approved draft SHA remain unchanged.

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
universal accuracy, model-quality or performance claim. Seeds100..103 were
unexecuted at freeze; later old-policy heldout failed as described above.
These v2 observations did not validate the subsequent v3 source. Current v4
validation status is recorded at the top of this document; FP8-01 is not complete.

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

Current V5 work remains as listed at the top of this document, including
remaining negative controls, state-handoff/lifetime
checks, full resource characterization and performance measurement. Skill PR `!1012` concerns the kernel workflow;
it is not an operator delivery PR or proof of FP8-01 completion.

## 历史能力与诊断记录

下列 Phase 0、all-HF8、hybrid 数字属于各自旧源身份；其中当时的 pending/预算 null
仅描述该历史实验。当前 V5 候选及其待验证项见本文开头；旧源 heldout failure 与冻结预算来源见上文。

## 工具链身份与选择

Phase 0 选择 PyPTO Pro：实际归档提供 `pypto_pro.language` 的原生转换及 Cube 路径，
并已完成下文的实际 JIT 编译与真机执行。这个选择不依赖 ascriptor 是否支持相同格式；
本轮未核实 ascriptor 的低比特支持面，不作有/无支持的判断。
`pypto` 与 `pypto_pro` 不可互换：仓库 DR-01 的历史记录中，`pypto` 0.2.x 不提供
`pl.jit` / `pl.vector_function`。该历史记录不证明当前安装包的 API，也不证明二者的发布关系。

| 项目 | 本轮身份与证据 | 限制 |
|---|---|---|
| 包与版本 | PyPTO Pro 配对归档；包元数据版本 `0.3.0`；导入的 `pypto` / `pypto_pro` 与已映射配对库来源均经归档 guard 核对 | 不是将历史 `pypto` 0.2.x 更名为 Pro |
| 归档来源 | 声明框架 revision `822cded818377f2fd6ef508d4e7eb3e897431615`；配对 ISA 声明 revision `6ad4b5cf4f63a143095f4b37c4a5aaf1450ef486` | 执行副本没有 `.git`；revision 未重新作 Git 核验，不声称 clean checkout |
| 冻结内容 | 782 文件、51,810,670 bytes；manifest SHA256 `a48043f0b541231174e3d9feb2f915d48596289d3b9d1761720b7b87bfc5d454`；VF API SHA256 `6374f418c051fd7ff2d0b68edadb67601cc16c26b1d2d2e0fbcf4d0521bc1a3d` | 以字节身份绑定本轮执行，不把声明 revision 当作 Git 证明 |
| A5 runtime | 独立 runtime 查询确认 `Ascend950PR_957b`；架构属性 601 查询 rc=0、原始值 3510；框架 public target 设为 3510 | 完整 platform specs / corecounts 未 reload；缓存 24/48 不是实际 28/56；只验证固定 block1 的小资源映射 |
| CANN / OPP | compiler 与 OPP 的 `version.info` 均为 `9.2.0`，timestamp 均为 `20260909_000323409`；选定 OPP 有 `ascend950` kernel/config 目录 | 目录存在不代表全部内置低比特算子覆盖；本轮支持结论来自自编译 probe |
| 实际 PTO 头 | 选中 CANN PTO 的 `pto-inst.hpp`，SHA256 `4396f116555b110dfbdadfaaebe86a0b8fce6f6dd792a2ea0f633e25d475afaf` | 归档内旧 ISA 头未被选中；不能据两份头同时存在声称工具链混用；未声称整个外部头树均有 SHA 核验 |
| 执行前后身份 | 冻结源码、782 文件归档、选中 SDK 项及配置在运行前后保持一致；实际编译 `.so` 与 runtime 执行结果已保存 | 完整实际 compiler argv 未采集；生成源码中的预处理命令注释不是实际编译命令证据 |
| 单元协议 | 本轮显式采用 PyPTO Pro JIT probe，偏离 ascriptor 的 `unit.py` / `contract.json` / `run.py` 协议 | 私有 probe 尚未整理为公开复现入口，也未交付公共算子 |

下文真机数字统一绑定上述 SoC、CANN、OPP 及归档身份。冻结候选哈希、生成 C++、实际
共享库、原始未过滤日志和逐项结果均保留在私有证据中；本文件仅公开去除机器信息后的
方法、身份及汇总，不上传原始收据。读者目前不能仅凭本仓命令复现这些 probe。
更改候选、runner 或工具链后，必须重新绑定身份，不能沿用旧执行状态。

## 格式与原生消费证据

### 官方定义与独立 CPU 核验

格式参考从已保存的官方文档、图表及目标 CANN 头文件独立核对，而非由设备往返结果反推。
官方格式核验所对照的参考源码 SHA256 为
`b504faa3ac998ea40791fd192e583170af16185346e543918b4875b4721acb5d`。

| 格式 | 已核实的范围 | 尚未闭合的范围 |
|---|---|---|
| HiF8 | 官方码表的前缀分段独立解码及反向编码，256 码点均匹配；253 个有限编码，`00=zero`、`80=NaN`、`6f=+Inf`、`ef=-Inf`；按码表有序夹逼的独立数学实现对全部 63,488 个有限 FP16 位模式验证 ROUND_A + 有限饱和，无不匹配 | 该穷举是 CPU 数学核验；不等于全域设备 encode 验证，也不证明 NaN 饱和或 HYBRID 随机舍入 |
| MXFP8 payload | E4M3FN 全部 256 码点独立 CPU decode 匹配，包括 signed zero 与 `7f/ff` NaN；本轮设备 compute 只用有限 payload | 未证明全部特殊 payload 的原生 compute 语义 |
| MXFP8 scale | 本轮 E8M0 字节 126/127/128 对应 0.5/1/2；probe 沿 K 每 32 个 payload 共享 scale，两个 K32 相位 | E8M0 码点 0 未闭合：目标 `op::Float8E8M0` 头注释称 `00=zero`，与无零 MX 约定冲突；该 wrapper 尚未证明等同原生类型。不能由 126/127/128 的通过外推 0/255 或全域 |

定义来源为 [CANN 9.0 内置类型及格式图表](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlas_ascendc_10_0019.html)、
[CANN 9.1 beta3 Cast](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta3/API/ascendcopapi/atlasascendc_api_07_0398.html)
及目标 CANN 9.2 `float8_e8m0.h`（SHA256
`06fe5aa7b769ef27cf88e0c656f02199f117426396996ecedf7a727336ec0e78`）。
[MmadMx 官方预览](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/MmadMx.html)
也描述 K32 scale sharing，但它是 master 预览，不是固定 CANN 9.2 合同；不能代替目标环境验证。

### A5 真机 probe

下表三次均为各自一次实际 probe、零重试、进程退出 rc=0；repeat 是同次 probe 内的重复
launch，不是失败重跑。比较依据为独立 CPU 参考，精确 fixture 的数值和分类分开判定。

| 证据标签 | 原生数据流与 fixture | 逐项结果 | 已证明范围 |
|---|---|---|---|
| `native_hf8_sat_control_20261113_01` | 固定 block1；原始 256 与饱和边界 256 个有限 FP16 输入，设备 ROUND_A + 饱和编码及 FP32 回读；另以原始全部 256 个 HiF8 字节独立 decode | 5 项 × 256 元素均零 mismatch、有限值 max_abs_error=0、分类精确；raw decode 为 253 finite、1 NaN、±Inf 各 1 | 本轮有限输入 encode fixture、raw256 decode 与 lane/packing 接线；不是全 FP16 设备 encode 穷举 |
| `native_hf8_cube_20261113_01` | HF8 `A[128,64] @ B[64,64] → FP32[128,64]`；block1、tile64、depth1；两组不同有限 fixture，各 repeat2 | 4 项 × 8192 元素均精确、零 mismatch、全有限；输出 guards 完整、输入不变、repeat 精确 | HF8 GM → Mat/Left/Right → FP32 Acc 的 `TMATMUL` 原生消费；不是先将输入 host decode 为 FP32 再计算 |
| `native_mxfp8_20261113_01` | 同一 M128/N64/K64、block1；E4M3FN payload 与两侧 E8M0 scale 平面均进入 `TMATMUL_MX_IMPL`；uniform 与 nonuniform 各 repeat2 | 4 项 × 8192 元素均零 mismatch、max_abs_error=0、分类精确且全有限；nonuniform 实际输出与 plain GEMM 有 3656 元素不同 | 有限 payload、E8M0 126/127/128、两相位 scale 的原生消费；不是普通 GEMM 或 host 模拟 scale |

HiF8 饱和 probe 在同一 AIV 区段保存 CTRL[60]、临时置 0、执行转换、恢复旧值；
两个 fixture 的 `[pre60,pre48,active60,active48,post60,post48]` 均为
`[1,1,0,1,1,1]`。生成源码保留保存/修改/VF/恢复顺序，实际数值与 CTRL 诊断共同证明
这组 fixture 的有效饱和；不能把仅写 `RS_ENABLE` 当成不受全局 CTRL 影响的充分条件。
历史失败未采样 CTRL，不能倒推其历史寄存器值已经得到证明。

MXFP8 probe 的 GM 布局是 A `[M,K]`、B `[K,N]`、SA `[M,1,2]`、SB `[1,N,2]`；
host launcher 转发两侧 scale 指针，生成源码中 payload 与 scale 分别 TLOAD，
scale 进入 ScaleLeft/ScaleRight 后参与 `TMATMUL_MX_IMPL`。独立参考的相位负对照中，
仅交换 A 相位、仅交换 B 相位各有 8192 元素不同；两侧都交换有 3656 元素不同。
这些是对错误解释的区分度，不是另外执行了三次错误设备路径。此物理布局只是 probe
身份，不冻结 KDA 公共量化 ABI。

HiF8 Cube 保留生成 C++、实际 `.so` 与嵌入 AICore image；MXFP8 也保留生成 C++、
scale 指针转发证据和实际 ELF `.so`。未做 ISA 反汇编，也未采完整实际 compiler argv；
因此结论来自类型化生成数据流、实际产物和严格真机执行的组合，而非反汇编证明。
独立 native-preflight adapter 的未执行状态不能替换实际 JIT 成功证据，反之本次 JIT
成功也不能抹去静态 checker 的未解决 advisory 或证明一般 API 支持。

为区分实际执行版本，关键候选与 runner SHA256 如下（均指当次冻结版本）：

| probe | 候选 SHA256 | runner SHA256 |
|---|---|---|
| HiF8 转换 | `a03e25b641dcaeb2bbb9a26813255e13ba95a123aaf319a31e725ee5656161d3` | `8b9f056025332e6af61b6fe8bd3454971b11537a880f91e173284b57bd79cc9b` |
| HiF8 Cube | `35e7ffbc2f9f470be5c364b6bfc1f941333c11016d62385f66732ed99a669332` | `02cde2ed25f8ea0c5ca16b63f3ca49b670b96a7e46fcb7b8983bc322f821ec53` |
| MXFP8 Cube | `22f8d8847932502da31498656dcdd8b1251cede49d610c182b15d3b67acd0c4b` | `fcdb7a576a0cb6f742fbda9a3c3d305847e6faa24331968db4bb86bdc8d13772` |

共同边界：完整 A5 platform specs / corecounts 未 reload，当前只有 block1 的有界资源
正确性；没有多核扩展、KDA 同步/槽安全、全域格式或性能结论。重复 launch、不同 fixture
通过也不能排除完整 KDA 多头、多 chunk 中的 stale-slot 风险。Host 离线量化仅用于测试
参考；产线路径仍要求 kernel 原生消费，不能静默降级到 host 模拟量化后普通 FP32 计算。

## 当前公共 ABI 与支持域

两格式均返回 fresh contiguous FP32 `(o, ht)`；q/k 为 `[B,T,H,128]`，v/g 为
`[B,T,HV,128]`，beta 为 `[B,T,HV]`，h0/ht 为 `[B,HV,128,128]`（K first），
o 为 `[B,T,HV,128]`。q/k/v 使用 uint8 encoded carriers，其余输入 FP32。
MX 另需 `scale_q/scale_k:[B,T,H,4]`、`scale_v:[B,T,HV,4]` uint8 E8M0，
每32相邻 channel 共用一 scale，只接受126/127/128。输入解码值定义语义；无 host fallback。

支持 B∈{1,2}、C∈{1,2,3}、T=64C、(H,HV)∈{(1,1),(1,2),(2,2),(2,4)}，
K=V=128、chunk64、block_dim1、device=a5、scale=None 或精确128**-0.5。
全部输入同一 NPU、连续、32B对齐、requires_grad=False；允许对齐的非零 storage offset。
另独立查询 `torch_npu.get_npu_format`：仅接受物理 ND（2），或 rank4 普通连续 NCHW-tag（0）；
逻辑 `is_contiguous()` 不能排除 FRACTAL_NZ 等内部打包格式。所有 payload、FP32 g/beta/h0
和 MX 三组 E8M0 scale 都须通过；未知格式、getter 缺失或查询失败在 native 工作前拒绝，
不转换、不隐式复制。getter 表示只接受 legacy 的 exact Python int，或已核对导出/注册模块身份、
直接 IntEnum 基类及常量的 canonical `torch_npu.Format`，后者用显式 base-int 读取码值；
拒绝 bool、foreign enum/int subclass、Tensor 等未知表示，错误消息不 repr 未识别对象。
移除未成立 packed fixture 后，最终 unfiltered public host 为 1946 passed / 136 skipped，
matrix/PM --check 均通过并获独立 Root 观察验收；同一 canonical guard 的 private metadata
25 passed 属此前单独 host 记录，本次未重跑。此前 1946/140 记录保留其原测试文件版本。
packed guard 目前只有源码检查与 host metadata-provider 回归，实际 NPU packed 拒绝尚未验证。
相同 guard production 源上，普通 HiF8、普通 MXFP8 两次独立观察各返回一组与旧 WALL
逐字节匹配的 o/final_state；各只覆盖 retained C2 的 B1/C3/T192/H2/HV4 单例。
MX 本次为独立一次 public 返回，零 cast、零 packed-negative、未重复 HiF8；独立终端与 Root
观察验收单独留证，不把两次 ordinary positive 合并记作 guard4 全 PASS 或全域数值验收。
两次独立 packed-fixture cast 构造均失败（161002/EZ0018、361001），没有返回 packed buffer；
schema admission 失败也按零数据证据保留，均不能记作 validator rejection。删除了已知不成立的
两参数 cast29 opt-in packed test 的四个实例，保留两项 opt-in dense/offset metadata fixture。
旧 1921/16 host、192-case 数值及 wall/profiler 观察仍绑定各自原源码；native kernel/entry 数学
与 orchestration 未改，但当前入口校验已改，不能以旧证据追认新 guard 的全量 native 验收。
要求有限解码 |q/k|≤1/16、|v/h0|≤1/4、beta∈[0,1]、g∈[-1/64,0]。
NaN/Inf、越界值/scale、未支持 shape/dtype/device/选项均显式报错。无 varlen、autograd、
可选状态或 out-buffer。24 shape routes 的旧 v2 源曾有绑定 calibration；不能继承为 v4 qualification。
目标守卫只接受已测 `Ascend950PR_957b` 与调用方显式配置的 public arch3510。
两项目 README 给出完整同步、状态记录、原生数据流及 specialization 契约。

## 双 oracle、预算与验收

### 已完成的 CPU KDA 参考准备

CPU 单 fixture 为 `B=1,T=192,H=2,HV=4,K=128,V=128,chunk_size=64,C=3`，
seed `2026111301`，GQA 映射 `[0,0,1,1]`，非零 initial state；gate 为准备好的自然对数，
scale 为 `K**-0.5`，在 payload 反量化后应用。
语义来源固定为 FLA revision `e52dbc0ea19d3a40d7ab7f9eed855d2b473994d2`，
KDA naive 源码 SHA256 `60a32285d4b67068ff633b48bbe8ab31028066d24f00d27e12199a88fc73f016`。
独立 FP32 recurrence 与官方 chunk64 对 raw / quantized 两路均交叉验证通过。

| CPU fixture | 交叉参考结果（output / final state） | quant-minus-raw（output / final state） |
|---|---|---|
| HiF8：q/k/v 为 FP32 → FP16 → ROUND_A + 有限饱和 HiF8 → 精确 FP32 DQ | 四组比较的 relative-L2 最大分别 `3.898192975e-7` / `3.174286445e-7`，max_abs_diff 最大分别 `2.561137080e-9` / `1.192092896e-7` | relative-L2 `0.07635730310` / `0.05950318373`；max_abs_diff `0.0003306763247` / `0.01448193192` |
| MX fixed DQ control：固定 E4M3FN payload × E8M0 126/127/128，raw 本身等于精确 DQ | 四组比较的 relative-L2 最大分别 `2.249175007e-7` / `2.690517759e-7`，max_abs_diff 最大分别 `8.940696716e-8` / `5.960464478e-7` | relative-L2 与 max_abs_diff 均为 0；这是刻意构造的 DQ 对照，没有实现 MX encoder |

参考比较的 `rtol=atol=2e-6` 只用于 CPU 语义自检，不是未来低比特/NPU 预算。
gate-update 顺序与错误 GQA 映射负对照均被检测到。HiF8 的 quant-minus-raw 是单 fixture
量化影响观测，不是误差预算或任务级质量结论；MX 的零差异也不能证明一般量化无损。
上述表格全部是 CPU 结果；随后首个完整 HiF8 KDA 候选的 NPU 诊断如下，不能把格式
probe 的通过或诊断完成转记为 KDA 生产数值验收通过。

### 历史 all-HF8 完整 KDA 真机诊断

`native_kda_hf8_slice_20261113_01` 在同一 SoC / CANN / OPP 身份上完成一次实际 probe，
零重试、一次完整入口调用、repeat1、rc=0，状态为 `diagnostic_complete`。输入沿用上述
prepared fixture（B1/T192/H2/HV4/K128/V128/C3、GQA、非零 FP32 initial state）；
固定 block1，共 484 次阶段 launch，其中 96 次为 HF8 Cube。输出 98,304 元素和 final
state 65,536 元素全部有限；canary 与输入不变检查通过。132 条 CTRL 记录均为
`[1,1,0,1,1,1]`；132 处实际设备 FP32 producer → FP16 → HF8 转换均通过严格检查，
FP16 narrowing 精确且 HF8 code mismatch=0，比较未用 CPU graph producer 替代设备值。

| 设备结果对照 | output relative-L2 / max_abs_diff | final state relative-L2 / max_abs_diff |
|---|---|---|
| Rraw：原始输入 FP32 KDA 参考 | `0.130220447566` / `0.000570419360884` | `0.089113340474` / `0.0249518752098` |
| Rquant：输入量化/DQ 后的 FP32 KDA 参考 | `0.105481939292` / `0.000470123952255` | `0.066267007857` / `0.0112588256598` |
| internal graph：相同内部量化位置的 CPU 数学图 | `0.001008263260` / `0.000065448781243` | `0.000148063057` / `0.000214476138353` |

这轮把八类常规 contraction 的输入都设为 HF8，是冻结的首轮实验精度选择，不是任务
要求未来所有中间量都为 HF8。internal graph 模拟量化位置及理想 FP32 contraction /
数学 exp，不承诺复刻设备 FP32 累加与 VF exp 指令顺序；其残差只是诊断，尚未完成归因。
生产 output / state 预算未冻结，因此有限性、转换严格检查与 rc=0 均不构成 numeric PASS。
后续 hybrid 与完整 MXFP8 诊断见下节；本轮 all-HF8 policy 仅保留为历史诊断基线。

保存的 14 组原生 specialization 生成源码及实际共享库包含 `TMATMUL`、
`TMATMUL_ACC`、转换与 solve 路径；20 个冻结源文件、782 文件归档、配置及选定 SDK
在执行前后保持一致。仍未采完整实际 compiler argv 或 ISA 反汇编，完整 platform specs /
corecounts 也未 reload。总计 `48.278788511` 秒包含 CPU、JIT 与诊断，不能当作 KDA latency。
该次源身份 SHA256 为 `379df46955b200d8b1e98612dd56543a2a05926541a25d14d82280837e54ef72`，
kernel SHA256 为 `c0c34f27873c8cd8ef6fd9cdddf768829fd17b3642a2090bd6ae92712aa88cd0`，
runner SHA256 为 `89b736ea08d58336ab0ab4744eae3570819136f39d419b02195f8f56dc6fe5bb`；
私有诊断收据 SHA256 为 `84be9a69ae6614ce76de47a7e1b829a3d51c01e5d76cf8c1ca65186b6476ecc3`。

### 当前 hybrid HiF8 与完整 MXFP8 原生诊断

以下均为固定 block1、`B=1,T=192,H=2,HV=4,K=V=128,L=64,C=3`，带 GQA 与非零
FP32 initial state 的完整前向诊断。HiF8 与 MX 使用不同 fixture，不能据此排名格式质量。
Rraw 为原始 FP32 输入的 KDA 语义；Rquant 为精确解码输入 payload 后的 FP32 数学语义；
internal graph 则额外模拟内部近似 policy。三个账目分别反映输入量化、内部近似与设备
实现的差异，不能将 device-minus-Rquant 全部解释为实现错误。
公共 encoded-payload ABI 以 Rquant 为输入语义参考；潜在量化前 Rraw 仅用于离线归因
输入量化误差，不是对调用方的语义承诺。

| 证据标签 | 原生链路与严格检查 | 状态 |
|---|---|---|
| `native_kda_hf8_hybrid_20261113_01` | 402 launches：24 HF8 score + 72 F16 Cube；144 处 half narrowing 与 36 处 HF8 codes 精确，guards / 输入不变检查通过 | 固定切片原生诊断完成；八类 contraction 中两类保留 HF8、六类采用 F16，不是正式 FP16 任务 |
| `native_kda_mx_slice_20261113_02` | 453 launches：24 MX score + 72 F16 Cube；36 MX producer 与 108 F16 转换点精确，36 CTRL 恢复，初始 DQ / guards / 输入不变检查通过 | 固定切片原生诊断通过；生产误差预算仍为 null |

| policy / 设备结果对照 | output relative-L2 / max_abs_diff | final state relative-L2 / max_abs_diff |
|---|---|---|
| HiF8 hybrid / Rraw | `0.09205282305543333` / `0.0004067923582624644` | `0.05951975991738587` / `0.014481022953987122` |
| HiF8 hybrid / Rquant | `0.05080522987699797` / `0.00027340248925611377` | `0.0011263001379606169` / `0.0002552792429924011` |
| HiF8 hybrid / internal graph | `9.83307433514369e-6` / `3.17930243909359e-7` | `4.183706454840057e-6` / `8.199363946914673e-6` |
| MX / Rraw = Rquant（仅本 DQ control） | `0.004135106626008744` / `0.0016919001936912537` | `0.0005645633018463949` / `0.00048517435789108276` |
| MX / internal graph | `7.764770300438617e-6` / `2.1129846572875977e-5` | `2.3476560445210347e-6` / `1.1622905731201172e-5` |

MX 的 24 个实际 score 均与独立 bitfield + int64 replay 整数精确一致；每个 score 的
两侧均含非零 E4 subnormal，交换两个 K64 scale panel 能区分全部 24 项。这是实际
producer snapshot 的离线独立复核，不是额外设备执行，也不证明一般 E8 encoder。
scale 仍只覆盖 126/127/128。实际生成源码确认四个默认 scale descriptor，
A `[64,1,2]` / B `[1,64,2]`，以及同一 Acc 上两个 K64 panel 的 init=True / False
累加和单次最终 store。只记录已核实的 32B 对齐要求，不声称绝对 128B base 对齐。

HiF8 hybrid 私有收据 SHA256：
`757bf31909f0cb02af19bdea93ff180867a77a6f67f10dc3b6ee64890d0aadba`。
完整 MX 静态视图源身份 SHA256：
`4833e55a3fa9cd75bd1fb903af0a19a2e1892d778da3e05cfc6cc27c45aacc01`；私有收据 SHA256：
`45a876e7a909b7f6ce9ba59b7b451250081834d98ee52c0e023ca29dc6bd35e4`。
这些诊断均不构成生产 numeric PASS，不外推其他形状、数值域或全资源配置。

### 转换路径的保留限制

早期 F16 → E4 的首个 vector fault 报 illegal parameter，根因仍未闭合，不能写成该
路径已修复。后续采用 F32（精确 widened half）+ PACK4 路线；静态 SIMT wrappers
随后已有原生 producer PASS，私有收据 SHA256 为
`1938cd28ef87863c962bd39ed8df422ea2dc17d03ac6f15c254627bc3430feef`。
完整 MX 的 checker 保留 `vf-api-source-unavailable` advisory；成功原生执行与保留的
生成产物不能升级为一般 VF 静态覆盖证明。公共草案必须重新验证实际工具链与 guard。

### 当前剩余验收

冻结阈值及历史 v2 的 472 CPU / 52 A5 校准事实保留；旧 heldout 失败也保留。
当前 V5 的实际公共回归、原生执行及 192/192 独立 CPU 数值复核范围见本文开头；
完整 subnormal 语义、state-handoff/lifetime、资源表征及最终资格化不能从历史校准继承。
更改任何 kernel、entry、codec、fixture 或数学 reference 后，必须重新绑定源身份，
不得沿用当前运行或预算校准结论。未做性能测量；不修改看板、支持矩阵或 FP8-01 勾选。
