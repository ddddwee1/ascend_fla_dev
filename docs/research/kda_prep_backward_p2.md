# KDA raw preparation — BF-09-P2：把 BF-09-P1 测到的 block_dim 放宽真正落地

本文件是 BF-09-P2 的交付，**不覆盖** BF-09 的 `kda_prep_backward.md`，也不覆盖
BF-09-P1 的 `kda_prep_backward_p1.md`。那两份分别记录 BF-09 的优化收尾与 P1 的
`PipeUtilization` 复核；这一份只做一件事：**把 P1 诊断出来、量过、但按写集边界没有落地的
`block_dim` 放宽写进代码，并在 A5 真机上复核**。

结论先放前面，六条：

1. **改掉的是根因，不是加宽一个字面量。** `kernels/projects/a5/kda_prep/runtime.py`
   原来手抄一份 `_BLOCK_DIMS` 字典；现在它没有任何自己的副本，改成 `_block_dims()`
   —— **读** `ascend_fla/platform.py` 的 A5 能力表（chunk 与 decode 两条声明路径的并集）。
   落地后的集合是 **(1, 2, 3, 4, 8, 16, 28)**，正好是 P1 实测过的那 7 个，也正好把
   `kda_fused_recurrent` 已被接受的 decode 栅格 `(1,2,4,8,16,28)` 整个包住。
2. **没有写 `ascend_fla/platform.py` 和 `ascend_fla/ops/kda/autograd.py`**（A2-15 的写集）。
   落地前先核实过读取路径依然可用（§1）：`platform.py` 今天仍导出
   `supported_block_dim(soc, path)`，a5 的值是 `{chunk: (1,2,3,4), decode: (1,2,4,8,16,28)}`。
   `(1, 2)` 是那张表里的 **a2** 条目，不是 a5 的（任务单与派单描述把它当成了 a5 的现状，
   这里按真机核实的实际值更正）。
3. **逐位相同，三个独立维度上都成立**（§3）：7 个 `block_dim` 的 6 个梯度逐位相同；
   前向 4 个输出逐位相同；(C, HV) 笛卡尔边界栅格（C∈{1,2,3} × HV∈{1,2,4,8,32}，15 格、
   每格 8 个输出）在 7 个 `block_dim` 上的 840 个哈希折成**同一个** digest
   `8a5e7043e11938c67126b622b77885f1213aa1e165be653202e36f108037aa3e`。
4. **双 oracle 精度不变，预算字节未变**（§4）：对 FP64 解析参考与 torch autograd 两条
   独立参考的 relative-L2 与 P1 的数字逐位一致，最差占**冻结**预算的 0.3321。
   `backward_budgets.json` 的 SHA-256 在 base / cand 两棵树上都是
   `af053b4d3987eb9baf8ff8636b57f421f1f6531bd57f2fe10e176e9dba306b31`。
5. **同卡 A/B/A 三明治：bd28 不比已知最快配置慢，差距是 6.5 倍**（§5）。这是 AGENTS.md §6
   2026-11-02 新增的配套约束要求的那个比较，不是引用 P1 的数字——本任务在落地后的树上
   重测了一遍。顺带：bd28 上三个重 kernel 的管线占比 0.996 / 0.9375 / 0.917 同时过 85% 线，
   所以这一档**两条判据都满足**；而 P1 报的"占用率对 block_dim 完全不敏感"在这里再次复现
   （gate 反向 `aiv_vec_ratio` 在 bd4 与 bd28 上都是 0.996，设备耗时差 6.83 倍）。
6. **剩下的一半仍然卡在 A2-15 的写集上，没有自行扩写集**（§7.3）。把这 6.5 倍交到
   **主 KDA 链**手上还需要 `ops/kda` 层把一个大于 4 的 `block_dim` 传进来，那要动
   `platform.py` 或 `autograd.py`。如实留成 PM / 用户裁定项，和 P1 的结论一致。


## 1. 落地前的前提核实：`platform.py` 的读取路径没有被 A2-15 破坏

任务单要求先确认这一条。核实结果（同一棵被真机执行的源码树，哈希在 §8）：

| 项 | 实际值 |
|---|---|
| `platform.supported_block_dim('a5', 'chunk')` | `(1, 2, 3, 4)` |
| `platform.supported_block_dim('a5', 'decode')` | `(1, 2, 4, 8, 16, 28)` |
| `platform.CAPABILITIES['a2']['supported_block_dim']` | `{'chunk': (1, 2), 'decode': (1, 2)}` |
| 函数签名 | `supported_block_dim(soc: str, path: str) -> tuple[int, ...]`，未验收 SoC 报错 |
| `ascend_fla/platform.py` 的 SHA-256（真机执行的那一份） | `d77b6e7463db7cd77cc9b4ef8e67bbdfc25af96a21f1cdb7e5396fbdc5b5adae` |

读取路径可用，**不需要写 `platform.py`**。

顺带更正一处事实：任务单与派单说明里写的"`kda_prep/runtime.py` 手抄了一份
`_BLOCK_DIMS = (1, 2)`"**不对**。`(1, 2)` 是 `platform.py` 里 **a2** 的条目；
`kda_prep` 手抄的是 a5 的那两组，`{'chunk': (1,2,3,4), 'decode': (1,2,4,8,16,28)}`。
P1 自己的描述（`kda_prep_backward_p1.md` §5）是对的。这个差别不改变该做什么，
但会影响"放宽到哪里"的判断，所以照实记。


## 2. 改了什么

### 2.1 `kernels/projects/a5/kda_prep/runtime.py`：删掉副本，改成读

```python
_NAMESPACES = ('chunk', 'decode')

@functools.lru_cache(maxsize=1)
def _block_dims():
    from ascend_fla.platform import supported_block_dim
    return tuple(sorted({d for path in _NAMESPACES for d in supported_block_dim('a5', path)}))
```

三个判定点（`kernels()` 的 namespace、`prepare()` 与 `prepare_backward()` 的 block_dim）
都改成从这里取，错误信息按 AGENTS.md §7 要求带上**哪一条约束没满足 + 实际值 + 允许集合**：

```
KDA prep backward block_dim must be one of (1, 2, 3, 4, 8, 16, 28), got 5
KDA prep namespace must be one of ('chunk', 'decode'), got 'bogus'
KDA prep requires device a5, got 'a2'
```

（原来三种情况合成一句 `'KDA prep requires a5 and a supported chunk/decode block_dim'`，
不说实际值。）

**为什么取两条路径的并集，而不是只取 decode。** 两个 namespace 在这个单元里**只改算子名**
（`kda_prep_{namespace}_{key}_kernel`），工厂 `make_norm`/`make_gate`/`make_beta` 是同一套，
所以"这个单元能跑哪些 `block_dim`"本来就是一个集合、不是两个。取并集还有一条硬约束：
`ops/kda/chunk.py` 走 chunk 路径、允许 `block_dim=3`，而 decode 那组**没有 3**——
只读 decode 会让 `chunk_kda(..., block_dim=3)` 在 prep 这一层被拒掉，是个回归。
并集保证"ops 层放进来的，prep 一定不拒"，这一条有专门的测试钉住（§2.3）。

`prepare_backward` 原来只看 `_BLOCK_DIMS['chunk']`，所以反向在 bd>4 上被拒——
这正是 P1 的测量工具必须在自己进程里临时放宽的那一处。**本任务之后不再需要那个开关**，
P2 的全部测量都在未放宽的树上跑（每份回执里 `block_dim_gate_widened_for_measurement: false`）。

### 2.2 `contract.json`：`domain.block_dim` 从 `[1,2,3,4]` 放宽到 `[1,2,3,4,8,16,28]`

同时加了 `block_dim_source`（指向 `_block_dims()` 的推导方式）与 `block_dim_evidence`
（指向本文的实测）。**`chunk_block_dim` / `decode_block_dim` 两项没动**——它们描述的是
**调用方在各条路径上**的域，那两个数字住在 `platform.py`，本任务不碰。

P1 §7 提醒过："要把 28 写进声明域，应当把 contract 的 case 矩阵（含 (C, HV) 的奇偶边界）
在新的 `block_dim` 上过一遍，不能只凭真实形状这一格。" §3.3 就是补的这一步。

### 2.3 `tests/test_kda_prep_backward.py`：守卫从"钉住副本"换成"钉住推导"

P1 加的 `test_prep_block_dim_ceiling_tracks_the_platform_capability` 是为了在**两份副本**
之间防漂移。副本已经没有了，所以那条测试换成三条，守的是新的失效模式：

| 测试 | 守什么 |
|---|---|
| `test_prep_block_dim_grid_is_read_from_the_platform_capability` | ① 不许重新引入 `_BLOCK_DIMS` 字面量；② `_block_dims()` 必须等于 platform 两条路径的并集；③ 并且等于**真机实测过**的那 7 个（`MEASURED_PREP_BLOCK_DIMS`）——声明一个没有实测依据的 `block_dim` 正是 AGENTS.md §7 禁止的事 |
| `test_prep_block_dim_grid_follows_the_capability_table_at_runtime` | **正对照**：把能力表临时改成 `{chunk:(1,2), decode:(1,2,64)}`，`_block_dims()` 必须跟着变成 `(1,2,64)`，并且 `prepare_backward('a5', 28)` 必须在那一刻报错。只断言"等于并集"对一个**碰巧写对的字面量**也成立——那正是 P1 发现的状态，所以必须有这条才能证明它真的是"读"，不是又一份副本 |
| `test_prep_accepts_every_block_dim_the_ops_layer_admits[chunk/decode]` | ops 层放进来的 `block_dim` 一个都不许被 prep 拒掉（§2.1 讲的 `block_dim=3` 回归） |

**负对照做了**：把 `runtime.py` 按字节还原成改动前那一份（SHA-256
`981feab5813c9330fefd10001f23c85c8c53d298b4509d6b1f03f7b1d577a36a`，即 P1 测的那一份），
三条测试如期全挂，报的是
`kda_prep/runtime.py re-introduced a hand-copied _BLOCK_DIMS literal; …`；随后文件按字节还原
（`f5f5c388339b9856b65d5d7c51e67ba50409d8b5fd8338aaf7c9c63d2523a5df`）。

本仓无 NPU 的宿主侧测试：`tests/test_kda_prep_backward.py` **103 passed / 3 skipped**；
连 `tests/test_platform.py` + `tests/test_kda_gating.py` + `tests/test_kda_prep_kernel.py`
一起跑 **322 passed / 6 skipped**。`tools/gen_matrix.py --check` 通过。

### 2.4 刻意**没有**改的九个 `(1, 2, 3, 4)`

单元里还有九个 `--block-dim` 的 argparse `choices=(1,2,3,4)`（`verify_native.py`、
`verify_backward_{,grid_,boundaries_,norm_,perf_,regressions_}native.py`、
`verify_leaf_native.py`、`verify_regressions_native.py`）。这些**不是**同一类重复声明：
逐个核过，它们全都通过 `ascend_fla.ops.kda` 驱动**公共链**
（`prepare(block_dim=…, backward=True)` / `chunk` / `chunk_bwd` / `autograd`），
而公共链 chunk 路径的域**确实**还是 `(1,2,3,4)`。把它们加宽等于声明一个到不了的值。
它们应当在 §7.3 那个 ops 层决定做掉之后跟着动，不是现在。
**下一个人请不要顺手"修"它们。**


## 3. 逐位相同

### 3.1 7 个 `block_dim`，真实形状，6 个梯度

形状 `kimi_t4096` = B1/T4096/H32/HV32（`docs/matrix/models.json` 的真实形状，
也是 BF-09 自己 profile 用的那个），输入分布照抄 `ref/backward_calibrate.py` 的
`full_kimi` 口径（`q,k,g,beta ~ randn` BF16、`A_log = linspace(-3, 2.7, HV)` FP32、
`dt_bias = linspace(-.2, .2, HV*128)` FP32、`gy ~ randn`），这样冻结预算直接套用、
不需要重新解释。

7 个 `block_dim`（1 / 2 / 3 / 4 / 8 / 16 / 28）各一个独立进程、各一份独立
`ASCEND_FLA_CACHE`（一份 build 一个进程，AGENTS.md §6 铁律 2），
`dq`/`dk`/`dg`/`dA_log`/`ddt_bias`/`dbeta` 六个 SHA-256 **七档完全相同**：

| 梯度 | SHA-256（7 档同值） |
|---|---|
| `dq` | `ae0a4a00fc758dca9c09a99b5fff49edcd2a27f53ec0f9d849471d9a4641cd5c` |
| `dk` | `60407fceb27ace5d51555f5d5b9a3a7657beb21e3bc045d72ecca8c44bd89f25` |
| `dg` | `4e7ef871660ca44020113577a4079b5a890becd292172b38183da8408ca5b602` |
| `dA_log` | `ea8b176924548b2a9df9cbe754379ba122a853c49e5baae735074502a390cd65` |
| `ddt_bias` | `142da1ceebfad4caf18fd8a3cd86952784b9caaa26a492c1c9ce76f0ccee5388` |
| `dbeta` | `a79e22a185247035c78404f6d2209c7214ccd123d262a8d80054c4d1a38e5ec9` |

前向 4 个输出在 bd4 / 8 / 16 / 28 上同理完全相同
（`q` `b30e9d4d…f343484`、`k` `977365f4…9a206f6a`、`g` `0110691d…09ef4ec3`、
`beta` `19147c0a…acf009f7`）。

这是结构上就该成立的（P1 §4.3 的论证，不重复）：工作项按 `GetVecIdx()/GetVecNum()` 切，
每个工作项只读写自己那几行，跨工作项的归约交给第二个 kernel `gate_reduce`，
所以输出是工作项的纯函数、与工作项怎么落到核上无关。**实测与这个结构判断一致。**

### 3.2 base 树 vs cand 树，同一个 `block_dim`

同一张卡、同一个队列窗口里，**未改动的 base 树**在 bd4 上跑出的六个梯度哈希与 cand 树
**逐位相同**；前向四个输出同样逐位相同。这是"纯声明改动"的数值侧对照
（发射侧的对照见 §6）。

### 3.3 (C, HV) 笛卡尔边界栅格

P1 剩下的那一步。AGENTS.md §6 的教训是"两个维度各自全绿不等于组合全绿"，而且
"边界点要覆盖奇偶这类结构性分档"——所以取 **C ∈ {1, 2, 3}**（覆盖奇/偶两档；
C∈{1,2} 两个点看不出奇数 C 是一整档，扫到 C=3 才看得见）× **HV ∈ {1, 2, 4, 8, 32}**
（单头、一核多头、以及真实模型的 HV=32），15 格，T = C×64。

每格取 8 个输出（`dq`/`dg`/`dA_log`/`ddt_bias`/`dbeta` + 前向 `norm`/`gate`/`beta`），
全部有限，7 个 `block_dim` 各一个独立进程。15×8 = 120 个哈希折成一个 digest：

```
8a5e7043e11938c67126b622b77885f1213aa1e165be653202e36f108037aa3e   ×7（bd 1,2,3,4,8,16,28）
```

**7 份完全相同**，所以 840 个哈希两两对齐。举最压切分逻辑的那一格（`C=3, HV=32`，
奇数 C + 真实 HV）在 bd4 与 bd28 上逐个核对，八个哈希也逐位相同
（`dq` `fdc8b9b0…6b8ea642`、`dg` `02b284f6…cf6696dc`、`dA_log` `ba1fff3c…6a267417`、
`ddt_bias` `51a3916f…7aea3c6a37d`、`dbeta` `f3d43ea4…dbcb1ca860`、
`fwd_norm` `d578bdc6…4638e3d5`、`fwd_gate` `9fdc66ca…07d4b2d8`、
`fwd_beta` `5f02a6ab…4517fd01`）。

> 口径说明：这一格检查的是**跨 `block_dim` 的逐位一致性**，不是对 CPU 参考的数值验收。
> 栅格里每格只额外断言输出有限；数值验收走 §4 的双 oracle + 冻结预算，在真实形状上做。
> 这两件事是分开的，不要互相替代。


## 4. 双 oracle 与冻结预算（真实形状 B1/T4096/H32/HV32）

两条独立参考：① `ref/backward_calibrate.py` 的 FP64 解析导数；
② torch autograd（CPU、FP32，另一条实现路径）。预算取**字节未变**的
`backward_budgets.json`，没有放宽任何一项。

| 梯度 | 预算组 | 对 FP64 解析 relL2 | 预算 | 占预算 | >1ULP | 对 torch autograd relL2 | 判定 |
|---|---|---:|---:|---:|---:|---:|:--:|
| `dq` | `norm:bf16:dx` | 1.6556206e-03 | 5.087975e-03 | 0.3254 | 0 | 2.083e-05 | ✅ |
| `dk` | `norm:bf16:dx` | 1.6562550e-03 | 5.087975e-03 | 0.3255 | 0 | 1.781e-05 | ✅ |
| `dg` | `gate:bf16_f32_f32:dg` | 1.6577917e-03 | 5.006649e-03 | 0.3311 | 0 | 1.638e-05 | ✅ |
| `dA_log` | `gate:bf16_f32_f32:dA_log` | 1.9366795e-08 | 2.584491e-06 | 0.0075 | 0 | 2.045e-06 | ✅ |
| `ddt_bias` | `gate:bf16_f32_f32:ddt_bias` | 3.5882451e-08 | 4.215515e-07 | 0.0851 | 0 | 1.484e-07 | ✅ |
| `dbeta` | `beta:bf16:dbeta` | 1.6571747e-03 | 4.990506e-03 | 0.3321 | 0 | 0.000e+00 | ✅ |

最差占预算 **0.3321**（`dbeta`）。因为输出逐位相同（§3.1），这一组数字在 7 个
`block_dim` 上**完全相同**——不是"各档都在预算内"，是"各档是同一个数"；base 树的 bd4
也是同一个数。零参考非零实际 0，BF16 输出对取整后 FP64 的 >1ULP 位置 0 个。

**和 P1 的数字逐位对得上**（P1 §4.4：1.655621e-03 / 1.656255e-03 / 1.657792e-03 /
1.936679e-08 / 3.588245e-08 / 1.657175e-03）。同一个输入口径、同一份 kernel 源码，
隔了一次会话、换了一张卡，复现到报出来的全部有效位——这本身是输入口径可复现的旁证。


## 5. 同卡 A/B/A 三明治（AGENTS.md §6 的新配套约束）

AGENTS.md §6 在 2026-11-02 加的那句："满足利用率停止线的配置，实测耗时不能劣于
已测到的现有最佳配置。" 所以要比的是**同卡实测耗时**，而且**要自己测一遍**，
不是引 P1 的数。

口径：card 5（Ascend950PR_957b），**一个进程一份 build 一个 `block_dim`**，
整条队列串在**同一把卡锁**里，每档 1 轮预热 + 7 轮 `torch.npu.synchronize()`
包夹的墙钟，取中位数，全部样本都记在回执里。顺序刻意排成
**A(bd4) → 阶梯 → B(bd28) → A'(bd4) → base 树 bd4**，A' 与 base 对照是用来暴露
窗口内漂移的，不是复测。

### 5.1 反向

| 顺序 | 配置 | 中位数 ms | min / max ms | 对 bd1 | 伸缩效率 |
|---|---|---:|---|---:|---:|
| 1 | cand bd1 | 731.6624 | 731.5860 / 731.7510 | 1.000× | — |
| 2 | cand bd2 | 365.7503 | 365.7195 / 365.8252 | 2.000× | 100.0% |
| 3 | cand bd3 | 247.6419 | 247.6076 / 247.6884 | 2.955× | 98.5% |
| A | cand bd4（窗口首测） | 183.4216 | 183.3287 / 183.5766 | 3.989× | 99.7% |
| 4 | cand bd8 | 97.0938 | 96.9591 / 97.3438 | 7.536× | 94.2% |
| 5 | cand bd16 | 47.1707 | 47.0694 / 47.3521 | 15.511× | 96.9% |
| **B** | **cand bd28** | **28.0874** | 28.0656 / 28.2547 | **26.049×** | 93.0% |
| A' | cand bd4（窗口末测） | 190.2184 | 190.1259 / 190.2712 | 3.846× | — |
| 对照 | **base 树** bd4（未改动的树，同卡、紧邻 A'） | 189.9165 | 189.8708 / 190.0857 | 3.853× | — |

样本极稳（每档 min/max 相对中位数 ≤0.13%）。**伸缩穿过原来的声明上限 4 之后仍然线性，
一路线性到 28**（= 56/56 向量核）。

**bd28 对 bd4**：取窗口内**最快**的那次 bd4（183.4216）算是 **6.530×**；
取窗口末测的 bd4（190.2184）算是 6.772×。P1 在 card 2 上报的是 7.047×（bd4 190.834）。
**三个口径都远好于"不能更慢"这条线**，所以这一档毫无疑问通过配套约束。

> **如实说清 A/A' 的差**：窗口首测 bd4 是 183.42，窗口末测是 190.22，差 3.7%。
> 这不是改动造成的——**窗口末尾紧邻跑的 base 树 bd4（189.92）与 cand 树 bd4（190.22）
> 只差 0.16%**，而两棵树的发射逐字节相同（§6）。首测偏快更像是队列开头的卡状态
> （共享机器、刚取得锁）。所以上面的倍数**按更保守的 183.42 口径报 6.530×**，
> 两个读数都列出来，不挑好的那个讲。

### 5.2 前向

| 顺序 | 配置 | 中位数 ms | min / max ms | 对 bd4(A) |
|---|---|---:|---|---:|
| A | cand bd4（窗口首测） | 2.7227 | 2.7143 / 2.7569 | 1.000× |
| 1 | cand bd8 | 1.4107 | 1.4053 / 1.4239 | 1.930× |
| 2 | cand bd16 | 0.7519 | 0.7464 / 0.7647 | 3.621× |
| **B** | **cand bd28** | **0.4647** | 0.4558 / 0.4933 | **5.859×** |
| A' | cand bd4（窗口末测） | 2.7634 | 2.7121 / 2.7996 | 0.985× |
| 对照 | base 树 bd4 | 2.7121 | 2.6983 / 2.7344 | 1.004× |

**bd28 对最快的那次 bd4（base 树 2.7121）是 5.836×**，对 A 的 2.7227 是 5.859×。
P1 报 5.986×（2.7023 → 0.4514）。三个 bd4 读数（2.7121 / 2.7227 / 2.7634）散布 1.9%，
比反向窗口更稳。前向伸缩效率略低于反向（5.84× 对理想 7×），与 §7.1"前向是搬运 bound、
算术密度低"一致。

### 5.3 设备侧 kernel 时间（独立的采样系统，不与墙钟相减）

| 配置 | 设备 kernel 合计 µs | 同口径墙钟 ms |
|---|---:|---|
| 反向 bd4 | 190674.26 | 183.42 ~ 190.22 |
| 反向 bd28 | 28005.74 | 28.0874 |
| 前向 bd4 | 2676.40 | 2.7121 ~ 2.7634 |
| 前向 bd28 | 167.24 | 0.4647（见 §7.1 的记录丢失说明） |

设备侧反向 bd4→bd28 是 **6.808×**，与墙钟的 6.53~6.77× 同量级；profiler 在这个单元上
几乎不扰动（P1 已验过，这里复现：bd4 设备 190.67ms 对墙钟 190.22ms）。
前向 bd28 的设备合计**偏低**，因为那份 capture 丢了 `norm` kernel 的记录（§7.1），
所以前向的 `block_dim` 伸缩一律按墙钟（§5.2）读，不按设备合计读。


## 6. CCE 发射零改动（直接证据，不是推断）

`ascend_fla/runtime/compile.py` 的编译签名是
`sha256{kernel 名, kernel 源码, device, block_dim, bindings, backend}`——
里面**没有** `runtime.py`。所以"纯声明改动"应当在发射侧一位都不动。真机核对：

- base 树与 cand 树在 bd4 上生成的 **30 个 vendor 目录名完全相同**（签名相同）；
- 两棵树 `artifacts/` 下的 **188 个生成文件逐字节相同**（`.cpp` / `*_vec.h` /
  `contributions.h` / `scalar_math.h` / `tensorutils_cce.h` / `manifest.json`，
  file-by-file SHA-256 清单 `diff` 为空）；
- cand 的 bd4 与 bd28 **文件集合相同**，只有签名随 `block_dim` 变——这正是设计意图
  （`block_dim` 在签名里），不是意外差异。

两棵树的 `kernels/forward.py` / `kernels/backward.py` 的 SHA-256 也逐字节相同，
且与 P1 记录的一致（`135b1fa2…c9b2b455` / `ba38f200…cba7dbb56c`）。

**顺带也是正对照**：base 树在 bd16 与 bd28 上**确实被拒掉**，报
`ValueError: KDA prep backward requires a5 and chunk block_dim 1,2,3,4`，
回执里 `declared_block_dims = [1,2,3,4]`。也就是说这条天花板真的在挡路，
不是"本来就通的"。

### 6.1 FP32 cube matmul / HF32

P1 已确认 `kda_prep` 零处 cube matmul，不暴露于 `a5-fp32-cube-matmul-inherits-hf32`。
本任务只需确认没有引入新的：改动是三处 `if` 加一个返回元组的函数，没有碰
`kernels/forward.py` / `kernels/backward.py`（逐字节相同，上面已核）。
4 份 profiler capture 的 15 条 kernel 条目里，每个 `aic_*` 比值与 `cube_utilization(%)`
**逐次 launch 取 max 之后仍然全为 0.000**（机械检查输出 `NONZERO aic/cube entries: NONE`）。
所有测量进程都显式 `torch.npu.matmul.allow_hf32 = False`。


## 7. 85% 线、配套约束，以及仍然卡住的那一半

### 7.1 bd28 这一档两条判据都满足

判定口径同 AGENTS.md §6 / P1 §2：计算类取 `aic_mac_ratio`/`aiv_vec_ratio` 的较大者，
搬运类取 `aic_mte2_ratio`/`aiv_mte2_ratio`/`aiv_mte3_ratio`/`aic_mte1_ratio` 的较大者，
两者再取较大者与 0.85 比。全部是真机硬件计数器，不是模拟器的 `model_cycles`。

反向，`kimi_t4096`：

| kernel | 次数 | bd4 设备 µs | bd4 占比 | bd28 设备 µs | bd28 占比 | 瓶颈 | ≥85% |
|---|---:|---:|---:|---:|---:|---|:--:|
| `KdaPrepBackwardGateBf16F32F32Kernel` | 1 | 172462.62 | 0.9960 | 25243.61 | **0.9960** | 计算 (vec) | ✅ |
| `KdaPrepBackwardNormBf16Kernel` | 2 | 17781.39 | 0.9390 | 2558.32 | **0.9375** | 计算 (vec) | ✅ |
| `KdaPrepBackwardBetaBf16Kernel` | 1 | 300.75 | 0.9510 | 78.23 | **0.9170** | 计算 (vec) | ✅ |
| `KdaPrepBackwardGateReduceF32F32Kernel` | 1 | 119.56 | 0.5170 (vec) | 121.49 | 0.4820 (mte2) | 搬运 | ❌ |
| `KdaPrepChunkBetaBf16Kernel`（反向要用它的 `probability`） | 1 | 9.95 | 0.6800 (mte2) | 4.08 | 0.5090 (mte2) | 搬运 | ❌ |
| **合计** | | **190674.26** | | **28005.74** | | | |

占 bd28 设备时间 **99.55%** 的三个 kernel 过线；两个没过线的合计 **0.45%**
（P1 在 bd4 上算的是 0.069%，bd28 下这个比例变大只是因为分母缩小了 6.8 倍——
它们自己的绝对耗时几乎没变：`gate_reduce` 119.56 → 121.49µs，**基本不随 `block_dim` 动**，
是个没喂饱的小 kernel。和 P1 的判断一致，仍然不建议动；这不是"没报告问题所以达标"，
是量过之后判定不值得）。

前向，`kimi_t4096`：

| 配置 | kernel | 次数 | 设备 µs | 瓶颈 | 占比 | ≥85% |
|---|---|---:|---:|---|---:|:--:|
| bd4 | `KdaPrepChunkNormBf16Bf16Kernel` | 2 | 1640.30 | 搬运 (mte2) | 0.5745 | ❌ |
| bd4 | `KdaPrepChunkGateBf16F32F32Kernel` | 1 | 1026.69 | 计算 (vec) | 0.5240 | ❌ |
| bd4 | `KdaPrepChunkBetaBf16Kernel` | 1 | 9.41 | 搬运 (mte2) | 0.7280 | ❌ |
| bd28 | `KdaPrepChunkGateBf16F32F32Kernel` | 1 | 163.40 | 搬运 (mte2) | 0.5010 | ❌ |
| bd28 | `KdaPrepChunkBetaBf16Kernel` | 1 | 3.84 | 搬运 (mte2) | 0.5950 | ❌ |

与 P1 一致：前向三个 kernel 全部在线下，而前向整体只有 2.7ms 对反向 190ms（1.4%）。

> **P1 报过的那个 capture 缺陷又复现了，如实记**：`KdaPrepChunkNormBf16Bf16Kernel`
> 在 **bd28 的 capture 里一次都没记上**（bd4 的两次 launch 都在 CSV 里）。
> 同一进程的正确性检查通过、`q`/`k` 的哈希与 bd4 逐位相同，所以 kernel **确实执行了**，
> 是 profiler 的记录丢了。因此本文**不给**该 kernel 在 bd28 的 `PipeUtilization`，
> 前向的 `block_dim` 伸缩一律用墙钟（§5.2）。**如实记为"profiler 记录丢失"，不编机制。**

**配套约束的判定**：bd28 既过 85% 线（0.996 / 0.9375 / 0.917，覆盖 99.55% 的设备时间），
又是本次实测里**最快**的配置（反向 28.09ms 对任何 bd4 读数 183~190ms；
前向 0.465ms 对 2.71~2.76ms）。两条判据同向，所以这一档通过。

### 7.2 P1 那个"85% 线失效"的反例在这里再次复现

gate 反向 kernel 的 `aiv_vec_ratio` 在 bd4 与 bd28 上**都是 0.996**，而设备耗时
172462.62 → 25243.61µs，差 **6.83 倍**。P1 在 bd1/4/28 上量到的是 26.5 倍、读数同样
一位不动。**这条指标对"用了多少核"完全不敏感**，所以配套约束（必须和已知最快配置比
真机耗时）在这条轴上不是锦上添花，是**唯一**有判别力的判据。
本任务没有新的方法论建议，只是又一份同向证据。

### 7.3 仍然需要 PM / 用户裁定：主链怎么拿到这 6.5 倍

**本任务落地的是声明层，不是主链的可达性。** 逐段核过调用链（AGENTS.md §5 那句
"要按调用链逐段核对，不能从主算子推出整条链"）：

- `ops/kda/chunk.py:320` 先用 `SUPPORTED_BLOCK_DIM = capability("a5")[…]["chunk"]`
  = `(1,2,3,4)` 挡一道，然后把同一个值传给 `_prep_runtime().prepare(device, block_dim, "chunk")`；
- `ops/kda/autograd.py:118` 把**主链的** `block_dim` 原样传给 `runtime.prepare_backward()`；
- `ops/kda/fused_recurrent.py:65` 用 decode 那组（含 28）挡，再传给 `prepare(…, "decode")`。

也就是说：**ops 层的闸在前，prep 的闸在后。** 放宽 prep **不会**打开任何绕过 ops 门控的
新路径（这是好事，也是"不静默降级"的要求），但也意味着**主 KDA 链今天仍然只能送进来 ≤4**。
要把 6.5 倍交到主链手上，必须有人在 `ops/kda` 一侧动作，而那是
`ascend_fla/platform.py` 与 `ascend_fla/ops/kda/autograd.py`——**A2-15 当前的写集**。
按 D-PM-33，扩写集要先问，所以本任务停在这里，和 P1 的结论一致。

落地之后这个决定的性质变了，值得说清：

- **以前**：决定 + 实现 + 验证三件事捆在一起，其中两件撞在别人的写集上。
- **现在**：实现与验证都已经在 prep 这一侧做完、并钉进测试。剩下的是一个**纯决定**，
  两条路：
  1. 把 `platform.py` 的 a5 `chunk` 抬到含 8/16/28。**不行**——那是 `kda_fwd`/`kda_bwd`
     **共用**的那条声明，上游契约只到 4，抬它等于替上游背书（`gaps.json` 的
     `block-dim-ceiling`），而本任务的证据一个字都不覆盖那两族 kernel。
  2. 给 prep 一条**独立于主链**的 `block_dim`（`autograd.py` 与 `chunk.py` 里 prep 那几行
     单独取值）。这是 caller-visible 的 ABI 选择，P1 §7 已经点明"这是 ABI / 架构选择，
     不是性能调参"。
- **第 2 条是实测支持的那一条**：prep 的 kernel 与 `kda_fwd`/`kda_bwd` 是不同的 kernel，
  28 这一档的证据（逐位 + 预算 + (C,HV) 栅格 + 线性伸缩 + 发射零改动）只属于 prep，
  不替上游说任何话。

另外两条本任务**没有**代改、留给 PM 的记账（都不在写集里）：

- `docs/matrix/gaps.json` 的 `block-dim-ceiling`、`docs/matrix/ops.json` 的
  `block_dim_ceiling_root_cause`、以及由它们生成的 `docs/matrix/README.md`，
  现在都还写着"`kda_prep/runtime.py` 自己维护一份 `_BLOCK_DIMS`，照抄 `platform.py`"
  和"单独抬高需要改 `autograd.py` 与 `platform.py`"。前半句已经不成立（副本删了，改成读），
  后半句只对**主链可达性**成立、对 prep 自己的声明域不再成立。
  P1 §7 第 2 条当时就提议加这一条，仍然待办。
- `ops.json` 的 `a5.kda_prep` 条目可以记上这一轮的 pipe 利用率（§7.1）——
  AGENTS.md §6 要求"没记的按未验证处理"。


## 8. 复核入口与环境

| 项 | 值 |
|---|---|
| SoC / 设备名 | Ascend950PR，Torch 报 `Ascend950PR_957b`，物理 card 5 |
| CANN | 9.1.0（`/usr/local/Ascend/cann-9.1.0`；OPP 含 `ascend950`/`ascend910b`/`ascend910_93`） |
| Python / Torch / torch_npu | 3.12.14 / 2.12.0+cu130 / 2.12.0 |
| ascriptor library | pin `90cfcdc720bbcd66e8bd4361c4dd4fbc1a2a57b5`，156 个 `.py`（与 P1 任务根同一份，只读复用） |
| profiler | `torch_npu.profiler`，Level1，`aic_metrics=PipeUtilization`，`schedule(wait=0, warmup=1, active=1, repeat=1)` |
| 形状 | `docs/matrix/models.json` 的真实形状 + §3.3 的 (C,HV) 边界栅格 |
| 机器 | 共享主机，用户已授权共享健康卡（见 `machine_specs.md`） |

被测源码的 SHA-256（每份回执里都记）：

| 文件 | base 树 | cand 树 |
|---|---|---|
| `kda_prep/runtime.py` | `981feab5813c9330fefd10001f23c85c8c53d298b4509d6b1f03f7b1d577a36a` | `f5f5c388339b9856b65d5d7c51e67ba50409d8b5fd8338aaf7c9c63d2523a5df` |
| `kda_prep/kernels/forward.py` | `135b1fa2f92c26da9a6b57434f09515ac95592f033b328c3c5ddcd9ac9b2b455` | 同左 |
| `kda_prep/kernels/backward.py` | `ba38f20063cbeab2ddd02cf74ec8c0be5c0462f361ccb506b06097cba7dbb56c` | 同左 |
| `kda_prep/backward_budgets.json` | `af053b4d3987eb9baf8ff8636b57f421f1f6531bd57f2fe10e176e9dba306b31` | 同左 |
| `ascend_fla/platform.py` | `d77b6e7463db7cd77cc9b4ef8e67bbdfc25af96a21f1cdb7e5396fbdc5b5adae` | 同左 |

两棵树**只差一个文件**（`diff -rq` 的全部输出就是 `runtime.py` 那一行）。
base 树的 `runtime.py` 与 P1 记录的被测源码哈希逐位一致，所以 P1 的数字与本文的数字
是**同一份 kernel 源码**上的两次独立测量。

原始回执（`pipe.json`：每次 launch 的 `kernel_details.csv` 全部行、`PipeUtilization`
全部列、正确性度量、全部哈希、源码与 harness 哈希、环境、卡占用快照）留在真机任务目录下，
位置见 `machine_specs.md`，**未提交**（AGENTS.md §10：不提交 profiling trace 与构建产物）。

共 **36 个进程**，一个进程一份独立 receipt：

| 组 | 进程数 | 内容 |
|---|---:|---|
| vendor 预编译（不开设备、不取卡锁） | 8 | cand bd1/2/3/4/8/16/28 + base bd4，每个 **30 个 vendor**（14 前向 + 16 反向）在第一次 custom launch 之前全部编完 |
| 墙钟 bench（card 5 串行，同一把锁） | 15 | §5 的反向 8 档 + 前向 5 档 + base 树 2 档 |
| (C,HV) 栅格 | 7 | §3.3 |
| profiler capture | 4 | §7.1（反向 bd4/bd28、前向 bd4/bd28），一个进程一次 capture |
| 拒绝正对照（不开设备） | 2 | §6 的 base 树 bd16 / bd28 |

共享机器纪律：每个带设备的进程在卡锁下复查 `npu-smi` 健康与 AICore 占用率，
`Aicore Usage Rate != 0` 就退 rc=73 等待、不启动（队列自动重试，整轮没有触发过）；
卡上他人的空闲上下文如实记进日志，**不停止、不复位、不动他人锁**
（2026-09-23 用户授权共享健康卡，见 `machine_specs.md`）。
整轮 26 个带设备的进程 **rc 全为 0**，前后健康检查均 OK，收工后无自留进程。

未做、如实记：

- **没有测 `block_dim > 28`**。28 已经是 56/56 向量核，再往上超过物理核数会在硬件
  barrier 上死锁（AGENTS.md §5），共享卡上不试。
- **没有重测 BF-09 的完整训练步墙钟**（428.86 → 223.06ms 那条）。本文量的是
  `kda_prep` 单元自身；6.530× 是 prep 反向链的加速，**不能当成训练步的加速**——
  整步里还有 `kda_bwd_stable` 等别的 kernel，而且在 §7.3 那个 ops 层决定做出来之前，
  主链根本还取不到它。
- **`gate_reduce` 与前向三个 kernel 没有优化**（§7.1）。
- **没有跑 contract 的 14 个声明 case 的完整 `run.py --command check`**。
  那套 case 是 bd1 的玩具形状、走 sim/pipesim launcher；本任务的放宽是声明层改动、
  发射逐字节未变（§6），所以复核的重点放在真实形状 + (C,HV) 栅格 + 跨 bd 逐位，
  而不是重跑一遍与改动无关的 launcher 路径。
- **没有在 A2 上测任何东西**。本文全部数字只属于 A5（AGENTS.md §6"结论不跨 SoC 继承"）；
  `kernels/projects/a2/kda_prep/` 是 A2-15 的目录，本任务没有碰。
