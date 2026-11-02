# runtime 桥的固定调用开销：decode 那 ~47µs host 成本花在哪，拆掉了多少

任务 RT-01 · A5 / Ascend950PR_957b · CANN 9.1.0 · torch 2.12.0 / torch_npu 2.12.0 ·
ascriptor pin 与 KDA-P1/KDA-P2 同一份（`library/ascriptor` 全部 `*.py` 的内容摘要
逐字对过：`4da507e8cdf6f6add1a56f84a4c32ca64022667b0b44129fd2b14564811a71d1`）

> 本文件只讲**桥层**（`ascend_fla/runtime/binding.py`）。`gaps.json` 的
> `decode-call-overhead` 还列着 host 布局（②）与输出重排（③）两项，它们要改 ABI、
> 归 kernel 修复队列，不在 RT-01 范围内。

## 0. 结论先放

T=1 decode 一次公开调用的整次墙钟，同卡同步三明治、pooled min/p10
（不是 3 轮中位数 —— 理由见 §1）：

| 阶段 | min | p10 | 对上一档 |
|---|---|---|---|
| 改动前（`binding.py` = `c0210965`） | 42.544 µs | 45.028 µs | — |
| 改动一：descriptor/executor 复用 | **25.618 µs** | **28.503 µs** | 1.661x / 1.580x |
| 改动二：stream 指针不再构造 Python 对象 | **21.522 µs** | **22.755 µs** | 1.248x / 1.319x |
| 合计 | | | **≈ 2.0x** |

另一条链（`chunk_kda_fwd`，T=1024）同一处改动只快约 1%（2623.3 → 2605.6 µs min）——
**那不是矛盾**：那条链设备侧约 2.6 ms，host 成本与设备执行重叠，露不出来。见 §5.5。

- 最大单项**不是** `GetWorkspaceSize`。gap 的 `proposed_action` 原文把
  "`aclCreateTensor` 的描述符与 workspace 查询" 并成一项约 25µs，实测
  **`GetWorkspaceSize` 只有 1.88µs（4.1%）**，而 `aclCreateTensor`×8 + `aclDestroyTensor`×8
  是 **18.0µs（38.8%）**。并成一项会让人去优化错的那一半。
- 实测还捞出一项 gap 根本没提的：**`torch.npu.current_stream()` 7.65µs（16.5%）** ——
  桥每次调用都要取一次 stream 指针，而公开 API 每次构造一个 Python `Stream` 对象。
- CANN 本来就有"只换 data_ptr、不重建 descriptor"的接口（`acl_meta.h` 的
  repeatable executor 那一组），**不需要自己发明绕行**。符号在这台机器的
  `libnnopbase.so` 里全都有（§2 的探测表）。

## 1. 怎么量的（为什么不能用"墙钟减设备时间"）

KDA-P2 把 T=1 的设备侧压到 4.86~4.98µs 之后，host 占 decode 总延迟约 91%。
但**反过来用墙钟减设备时间去推 host 的内部构成是不行的**：T=1 的信号量级
（~1.3µs 级的差异）比单次调用的 host 噪声小三个数量级，KDA-P2 实测墙钟中位数要跑
6 轮才稳定符号，bd28 那次差点把"变慢 11.4%"写成结论。

所以这里**直接在桥层插桩**：`benchmarks/verify_decode.py --check bridge`
给公开调用的每个 host 阶段各包一层计时器，真机跑 400 次，报每阶段的
mean / median / min / p90。

两条插桩自己的纪律：

- **一个阶段一个包装器，不是一个 ctypes 调用一个。** 给 8 次 `aclCreateTensor`
  和 8 次 `aclDestroyTensor` 各包一层，光包装器就 ~2.4µs ——
  比它要测的东西还贵（AGENTS.md §6 铁律三对插桩同样成立）。所以 create / destroy
  各只包在 `_AclTensors.__enter__` / `__exit__` 上，再用独立的微基准把
  "构造 ctypes 数组" 与 "`aclCreateTensor` 本体" 分开。
- **包装器开销要标定出来并报出去。** 实测 0.151µs/层 × 13 层 ≈ 1.96µs；
  插桩后整次中位数 46.32µs，同一进程里未插桩的整次墙钟 47.00µs ——
  两个数能对上，说明插桩没把结构量歪。

## 2. 符号探测：CANN 到底有没有给这条路

先读头文件（CANN 9.1.0 的 `include/aclnn/acl_meta.h`，真机上读的，
不是凭记忆），再在真机上确认 `libnnopbase.so` 里有这些符号：

| 符号 | 本机 | 作用 |
|---|---|---|
| `aclSetAclOpExecutorRepeatable` | 有 | `GetWorkspaceSize` 之后标一次，executor 就不再被 `aclnnXxx` 回收 |
| `aclSetInputTensorAddr` | 有 | 只换第 i 个输入的 GM 地址 |
| `aclSetOutputTensorAddr` | 有 | 只换第 i 个输出的 GM 地址 |
| `aclDestroyAclOpExecutor` | 有 | 复用完自己回收 |
| `aclSetTensorAddr` / `aclInitTensor` / `aclSetRawTensorAddr` | 有 | 同类接口，本次没用（索引语义不如上面那两个明确） |

签名（逐字抄自头文件）：

```c
aclnnStatus aclSetAclOpExecutorRepeatable(aclOpExecutor *executor);
aclnnStatus aclSetInputTensorAddr(aclOpExecutor *, const size_t index, aclTensor *, void *addr);
aclnnStatus aclSetOutputTensorAddr(aclOpExecutor *, const size_t index, aclTensor *, void *addr);
aclnnStatus aclDestroyAclOpExecutor(aclOpExecutor *executor);
```

## 3. 改动前的阶段表（真机，bd=16，kimi decode 形状 B1/H32/HV32/T=1，400 次）

未插桩整次墙钟 **47.00 µs/次**（同进程、同卡，精度 relL2 = 9.08e-08）。

| 阶段 | 是什么 | mean µs | median | min | p90 | 占整次 |
|---|---|---|---|---|---|---|
| `soc` | `resolve_soc` | 0.126 | 0.120 | 0.090 | 0.170 | 0.3% |
| `qualified` | `require_qualified` | 0.128 | 0.120 | 0.090 | 0.181 | 0.3% |
| `gate_shape` | `_check`（形状门控） | 1.685 | 1.523 | 1.392 | 2.473 | 3.3% |
| `prep_inputs` | `_prepare_kernel_inputs`（flags 全 False，只走 host 元数据） | 0.444 | 0.400 | 0.340 | 0.621 | 0.9% |
| `gate_dtype` | `_check_types` | 1.637 | 1.473 | 1.362 | 2.313 | 3.2% |
| `lookup` | `_compiled`（lru_cache 命中） | 0.140 | 0.130 | 0.100 | 0.200 | 0.3% |
| `ops_glue` | 上面之外的 ops 层（两次 `torch.empty` + python） | 5.537 | 4.969 | 4.627 | 8.613 | 10.7% |
| **`create`** | **8 个 `aclCreateTensor` + ctypes 数组** | **17.577** | **16.184** | **15.814** | **24.867** | **34.9%** |
| `destroy` | 8 个 `aclDestroyTensor` | 2.008 | 1.823 | 1.682 | 2.874 | 3.9% |
| **`stream`** | **`torch.npu.current_stream().npu_stream`** | **8.366** | **7.646** | **7.111** | **12.098** | **16.5%** |
| `getws` | `aclnnXxxGetWorkspaceSize` | 2.132 | 1.883 | 1.802 | 3.255 | 4.1% |
| `launch` | `aclnnXxx`（只是入队，异步） | 4.778 | 4.507 | 3.776 | 5.839 | 9.7% |
| `wsbuf` | workspace 缓冲查询 | 0.331 | 0.280 | 0.240 | 0.501 | 0.6% |
| `bridge_glue` | 桥层其余 python（缺参检查、ordered、device 循环、`c_void_p` 包装） | 5.412 | 4.899 | 4.414 | 7.493 | 10.6% |
| `bridge_total` | `AclnnOp.__call__` 整段 | 40.604 | 37.466 | 35.222 | 56.655 | 80.9% |
| `public_total` | `fused_recurrent_kda` 整段（插桩后） | 50.302 | 46.325 | 43.495 | 71.177 | 100% |

微基准（8 个张量，不在插桩路径上，多轮取最小值）：ctypes 数组构造 3.668 µs。
所以 `create` 的 16.18µs 里约 3.7µs 是 Python/ctypes，约 12.5µs 是 8 次
`aclCreateTensor` 本身（≈1.6µs/个）。

**读法。** 排在前面的三项是 `create`（34.9%）、`stream`（16.5%）、
`ops_glue`/`bridge_glue`（各约 10%）。`getws` 排第七。
`launch` 4.5µs 是不可省的（真的要把任务放上 stream）。
`ops_glue` 在 `ascend_fla/ops/*`，**不在本任务写集**。

## 4. 改动：descriptor 与 executor 按 (形状, stride, dtype, device, 标量) 复用

decode 在循环里对同一个算子反复调同一组形状，每次只有 `data_ptr` 变。
老路径每次重建 8 个 aclTensor descriptor、再查一次 `GetWorkspaceSize`（它顺带构造一个
新的 `aclOpExecutor`，host 侧 tiling 就在这一步）—— 两件事的输入都没变，结果必然相同。

新路径（`_LaunchPlan`）：

1. 冷路径（每个形状组合一次）：建 descriptor → `GetWorkspaceSize` →
   `aclSetAclOpExecutorRepeatable` → 留下 (handles, executor, ws_size, 上次的地址)。
2. 热路径（之后每次）：只对**地址变了的**张量调
   `aclSetInput/OutputTensorAddr`，然后直接 `aclnnXxx`。

### 四条设计上要讲清的事

**① 键同时就是校验，所以热路径不再重复查 contiguous / device。**
键是 `((shape, stride, dtype, device) × n, 归一化标量值)`。命中就意味着这几项与当初
通过校验的那一次完全一致。反过来，形状相同但 stride 不同（非连续视图）会算出**不同**的
键，于是落冷路径、由 `_make_acl_tensor` 照旧报错 —— 不会静默拿着错的 descriptor 跑
（AGENTS.md §7）。CPU 张量同理：`device` 在键里，不同就落冷路径，照旧报
"期望 NPU 张量"。

**② 标量进键的是归一化后的值，不是原对象。** `int`/`float` 按值相等；别的对象
（比如 0 维 tensor）按 id 哈希 —— 那样同一个对象被改了值、键却没变，就会拿着上一组
标量算出来的 tiling 跑新值，而且一声不响。

**③ 计划按线程存，不加锁。** 一个 repeatable executor 不能被两个线程同时发射
（第二个线程改地址时第一个可能正在用）。线程本地化既避开这件事，也省掉热路径上的加解锁。

**④ 缓存键的开销是量过的，不是估的**（铁律三）。见 §5。

**退路**：`ASCEND_FLA_BRIDGE_REUSE=0` 整个关掉，退回每次重建的老路径；
`libnnopbase.so` 缺这组符号时自动走老路径。`aclSetAclOpExecutorRepeatable` 返回非零
则**报错并指明退路**，不悄悄降级。

### 唯一的真实正确性风险，以及怎么证伪它

复用 executor 意味着**同一块 host 侧参数缓冲被反复改写**。如果 `aclnnXxx` 是把参数
按引用捕获、而不是在入队时拷走，那么一串异步调用会全部算成**最后一组**地址 ——
而且因为逐次同步的测法会把它掩盖掉，这正是"测不出来的静默错误"。

所以真机上做了一个专门用来证伪它的试验（`verify_rt01.py` 的 `async_burst`）：
准备 8 组互不相同的输入 **和 8 块互不相同的输出缓冲**，**中间不同步**地连发 8 次，
最后同步一次，再把 8 个输出的 sha256 与"逐次同步算出来的那 8 个"逐个比。

结果：`n=8 match=True all_distinct=True`（8 个答案两两不同，说明试验本身有判别力；
且与逐次同步的答案逐位相同）。**参数是在入队时拷走的**，复用安全。

## 5. 真机验收（改动一：descriptor/executor 复用）

同卡同步三明治：`base / cand / base` 三个 slot 在**一把设备锁里**交错 6 轮，每轮每个
slot 一个独立进程（一个算子名一份 build 一个进程，铁律二），每进程 warmup 20 +
200 个样本。卡是 A5 的一张 `Health=OK` 且当时无外来进程的卡（选卡理由：另外几张都有
别的租户的 python 进程；共享机器上不动别人的任务）。

两个 build 之间**唯一的差别就是 `ascend_fla/runtime/binding.py`**
（`diff -rq repo-base repo-cand` 只列出这一个文件；md5 `c0210965` vs `ac371b97`，
回执里逐轮带着）。测量脚本在两个 repo 之外，两边跑的是同一份字节。

### 5.1 逐位与双 oracle

| case（B,T,H,HV） | base `o`/`final_state` sha256（前 12） | cand | |
|---|---|---|---|
| t1 (1,1,32,32) | `2a41a9ff8813` / `ff9954c00273` | 同 | 逐位相同 |
| t16 (1,16,32,32) | `5232d39bf57a` / `c367d8b8f0e0` | 同 | 逐位相同 |
| t1_b4 (4,1,32,32) | `2fed3347c925` / `51993db7c981` | 同 | 逐位相同 |
| toy (1,4,2,4) | `5053b5430e1c` / `389a77419f04` | 同 | 逐位相同 |

12 个 base 轮次与 6 个 cand 轮次**各自内部**也都逐位可复现（不是只比了一次）。
对 CPU FP32 递推参考的相对 L2 两边末位相同：t1 `o=9.083749e-08`
/ `state=3.098387e-08`，t16 `1.766772e-07` / `1.397388e-07`，
t1_b4 `9.491357e-08` / `3.161382e-08`，toy `1.282237e-07` / `6.674545e-08`
（预算 1e-5，余量约两个数量级）。

形状交替 `t1 → t16 → t1 → t1_b4 → t1`：两个 build 的 t1 输出都逐位稳定 ——
换形状确实重建了计划，而不是拿上一组形状的 tiling 去跑。
cand 每轮 `plans_held=4`（四个形状各一份），`op_reuse_active=true`。

异步连发证伪试验：**18/18 个 round 全部 `match=True all_distinct=True`**。

### 5.2 同卡同步三明治（整次墙钟）

pooled 样本（base n=2400、cand n=1200）：

| 统计量 | base | cand | 差 | 倍数 |
|---|---|---|---|---|
| **min** | 42.544 µs | **25.618 µs** | −16.926 µs | 1.661x |
| **p10** | 45.028 µs | **28.503 µs** | −16.525 µs | 1.580x |
| median | 47.892 µs | 30.811 µs | −17.081 µs | 1.554x |
| p90 | 68.894 µs | 48.542 µs | −20.352 µs | 1.419x |

逐轮最小值（base 12 轮）：46.02 51.26 44.58 45.59 50.31 47.26 44.95 44.13 **87.09**
45.62 44.18 42.54；（cand 6 轮）：**43.48** 29.28 27.52 25.62 28.65 27.40。

两个要如实说的事：

- base 第 9 轮的 87.09 µs 与 cand 第 1 轮的 43.48 µs 都是离群轮。cand 第一轮偏高是
  冷启动（首次 plan 构建 + 页表/缓存），**不是**复用没生效 —— 同一轮的中位数仍然低于
  任何 base 轮。这正是为什么报 pooled 的 min/p10 而不是 3 轮中位数。
- 省下的 16.9 µs 与阶段表的预测（create 16.18 + destroy 1.82 + getws 1.88 = 19.9 µs，
  减去新增的缓存键开销）是一致的。**预测在前、实测在后，两者对得上** —— 这一条是本次
  唯一允许的"推断"，而且它是被实测确认的，不是用来替代实测的。

配套约束（AGENTS.md §6，2026-11-02）：新配置在 min 与 p10 上都不慢于已测到的最佳配置
（这里的"已测最佳"就是改动前的同一 bd16 配置，KDA-P2 测出的设备侧最快档）。**PASS。**

同一组对照独立重跑了一遍（4 轮 base/cand/base，另一次独立的锁会话）：
min 43.224 → 26.831 µs（1.611x）、p10 45.218 → 28.553 µs（1.584x）、
median 49.038 → 30.386 µs（1.614x）。**两次独立三明治的 min/p10 倍数一致到小数第二位**
（1.661/1.580 与 1.611/1.584），所以这个数不是一次运气。

那一轮里 base 的第 4、5 轮最小值跳到 89.40 / 110.12 µs（外来负载），p90 冲到
119.56 µs —— 又一个"中位数在这个量级上不可靠"的例子。cand 的 p90 是 36.81 µs。

### 5.3 跨算子：一次调用里再多启动三个算子

`AclnnOp` 是**全仓算子共用**的类，所以"一个算子跑通"不构成对这一类的证据。
把 decode 的三个 raw-gate 开关全打开（`use_qk_l2norm_in_kernel` /
`use_gate_in_kernel` / `use_beta_sigmoid_in_kernel`），一次公开调用就会依次启动
`KdaPrepDecodeGate*`、`KdaPrepDecodeNorm*`（两次，q 和 k 各一次）、
`KdaPrepDecodeBeta*`，再启动 `KdaDecodeFp32Kernel` —— **四个不同的算子名、不同形状、
不同标量集合，而且前一个的输出就是后一个的输入**，所以一次调用内部指针就在算子之间
来回换。这比"同一个算子在循环里跑"更能压到计划簿记。

结果（8 个 base 轮次 vs 4 个 cand 轮次）：`o`/`final_state` sha256
`3c4bda14a866` / `fd4fc4130811`，**两个 build 完全相同**，且每个 build 内部
三次连调逐位可复现。

> 为什么用这条路径而不是 chunk 前向：原计划是跑 `chunk_kda_fwd`（五个 kernel 的另一条
> 链、BF16 ABI、bd4）。真机上这台共享机器的文件系统**在那次运行途中到了 100%**
> （877G 用满、`df` 可用 0），自解压的 `custom_opp_*.run` 安装器按 `df` 判空间、
> 直接拒绝解压（`Not enough space left in … (0 KB)`），于是 chunk 链编不出来。
> 这不是代码问题，但它确实让那一项当时做不了，所以换成了上面这条**零新编译**的跨算子
> 路径（decode 的 prep 矩阵在两个 build 的缓存里已经编好）。后来磁盘恢复到 55G 可用，
> chunk 前向那一项的结果见 §5.5。

## 5.5 跨算子：chunk 前向（另一条五 kernel 链，BF16 ABI）—— 正确性通过，耗时**量不出差别**

磁盘恢复后补跑了原计划那一项：`chunk_kda_fwd`，`block_dim=4`，形状
`kimi_linear_layer`（B1/T1024/H32/HV32）与 `toy_c2_hv2`（B1/T128/H2/HV2），
BF16 公开 ABI，单独进程（chunk 只声明到 bd 4，decode 到 28）。

**正确性：**

| case | base `o`/`final_state` sha256（前 12） | cand | |
|---|---|---|---|
| kimi_linear_layer | `1ce7a16b4d91` / `ec54fe715be2` | 同 | 逐位相同 |
| toy_c2_hv2 | `165585431bde` / `385c1556abc1` | 同 | 逐位相同 |

双 oracle（chunk 参考与 recurrent 参考两个都对）末位相同：
kimi `o` 对 chunk oracle `3.965673e-03` / 对 recurrent oracle `3.965675e-03`，
`final_state` `3.251109e-03` / `3.251110e-03`；toy 同理（`3.403017e-03` 等）。
每个 case 连调两次的 sha256 也相同（`idempotent`）。

**复用确实在这条链上生效**（不是假设）：cand 的五个 kernel
（`gate`/`scores`/`inverse`/`wy`/`recurrent`）回执里都是
`op_reuse_active: true, plans_held: 2`（两个形状各一份计划，没有计划抖动）；
base 那边五个都是 `false`。

> 这一格第一版回执里五个 kernel 全是 `op_reuse_active: false`，**那是我的 harness
> 的毛病**：`bridge_state()` 当时传的是 `object()`，于是 `getattr(op, "_reuse", False)`
> 恒为 False —— 看起来恰好像"chunk 这条链没走复用"。改成从活的 op 上读之后才是上面
> 这组。写下来是因为这类"插桩自己说谎"的假象和真缺陷长得一模一样。

**耗时：这一格先测出一个"假倒退"，加轮数之后符号才稳 —— 过程照记。**

第一轮（卡 A，期间有外来负载，**只有 2 个 cand 轮次**）：

| 统计量 | base | cand | 差 |
|---|---|---|---|
| min | 2625.613 µs | 2639.393 µs | +13.78 µs（慢 0.5%） |
| p10 | 2651.641 µs | 2653.164 µs | +1.52 µs（慢 0.1%） |
| median | 2676.203 µs | 2718.046 µs | +41.84 µs（慢 1.6%） |

机械套配套约束 → **FAIL on min,p10**。但这个判定当时就不该采信，理由有两条：
base 自己四轮的**各自最小值**是 2734.59 / 2625.61 / 2633.05 / 2637.55 µs ——
**自己就散了 109 µs**，是那 13.8 µs 的八倍；而 p10 那 1.5 µs 是 0.06%。

第二轮（卡 B，开跑前查过无外来进程，**5 轮 base/cand/base 交错 = 10 个 base + 5 个
cand 轮次**）：

| 统计量 | base | cand | 差 | 倍数 |
|---|---|---|---|---|
| min | 2623.349 µs | **2605.612 µs** | −17.74 µs | 1.007x |
| p10 | 2650.730 µs | **2627.686 µs** | −23.04 µs | 1.009x |
| median | 2678.542 µs | 2645.382 µs | −33.16 µs | 1.013x |
| p90 | 2726.764 µs | 2676.589 µs | −50.18 µs | 1.019x |

逐轮最小值：base（10 轮）2658.98 2631.22 2623.35 2667.85 2654.24 2626.88 2642.54
2648.27 2629.69 2640.74（散布 44.5 µs）；cand（5 轮）2616.93 2620.17 2623.88
2626.98 2605.61（散布 21.4 µs）—— **cand 的整个区间都低于 base 的区间中部**，
四个统计量**符号一致**。配套约束 **PASS**。

**两件要记住的事：**

1. **这就是 KDA-P2 那条提醒的实例**：2 个 cand 轮次给出的是"慢 0.5%"，5 个给出的是
   "快 0.7~1.9%，四个统计量符号一致"。**轮数不够时符号本身是随机的** —— 当时若按
   第一轮的 FAIL 下结论，就会写下"桥层优化让 chunk 前向倒退了"，而那是假的。
2. **收益只有约 1%，而且这正是预期，不是失望**：一次 `chunk_kda_fwd(T=1024)` 设备侧
   约 2.6 ms，桥的 host 成本是每次发射约 20 µs × 十几次 ≈ 0.2~0.3 ms，而这些 host
   工作与设备执行**重叠**（`aclnnXxx` 只入队，异步）。设备是瓶颈时，host 从 0.3 ms
   压到 0.1 ms 基本不进墙钟，露出来的那一点正是约 1%。decode T=1 能看到 2x，
   恰恰因为那里设备侧只有 4.9 µs、host 盖不住它。
   **所以"同一处桥层改动在两条链上收益差 100 倍"不是矛盾，是 host/device 谁是瓶颈的
   直接体现。** 想在 chunk 链上看到桥层收益，得换 host 受限的形状（小 T、高频调用）。

## 6. 改动二：stream 指针别每次构造 Python 对象

阶段表里第二大的一项是 `stream` 7.65µs（16.5%）—— **gap 的 `proposed_action` 完全没
提到它**。桥每次调用都要取一次 `aclrtStream` 裸指针，而
`torch.npu.current_stream()` 每次构造一个 Python `Stream` 对象。
`torch_npu._C._npu_getCurrentRawStream(device)` 直接返回那个指针。

这是**私有符号**，所以不凭名字相信它：

1. 解析时用公开路径取一次，两个值相等才启用；不等或取不到就永久退回公开路径并
   `warnings.warn` 一次。语义完全相同，只是慢 —— 不是能力降级，而且
   `binding.stream_fast_path()` 能读出来当前走的是哪条（回执里带）。
2. **非默认 stream 那一格必须真机核**，因为解析发生在算子第一次调用时，自己造不出
   stream context。`verify_decode.py --check bridge` 新增这一核对：默认 stream /
   `with torch.npu.stream(side)` / 回到默认，三格逐一比，对不上就判这一项失败。

真机验收（6 轮 `cand / cand2 / cand` 交错，同一把锁，每轮 200 样本；
**对照是上一档已测到的最佳配置**，不是改动前的 base）：

| 统计量 | cand（只有改动一） | cand2（改动一 + 二） | 差 | 倍数 |
|---|---|---|---|---|
| **min** | 26.850 µs | **21.522 µs** | −5.328 µs | 1.248x |
| **p10** | 30.005 µs | **22.755 µs** | −7.250 µs | 1.319x |
| median | 34.487 µs | 24.126 µs | −10.361 µs | 1.429x |
| p90 | 51.617 µs | 32.258 µs | −19.359 µs | 1.600x |

回执自述 `stream_fast_path: true`（cand 那边是 `null`，因为那份代码里还没有这个开关）
—— 数字确实出自快路径，不是靠推断。逐位与双 oracle 与 §5.1 完全一致（四个 case 的
sha256 和跨算子的 `3c4bda14a866`/`fd4fc4130811` 都没变）。配套约束在 min 与 p10 上
PASS。

这一轮里 cand 的中位数（34.49µs）比 §5.2 那轮（30.81µs）高 —— 这个时间窗卡上的外来
负载更重。两个 slot 在同一把锁里交错，所以**对照本身**不受影响；但这也说明
"拿不同会话的中位数互相比"是不行的，只有同一把锁里的对照才算。

### 叠加起来

| | min | p10 |
|---|---|---|
| 改动前 base | 42.544 / 43.224 µs（两次独立三明治） | 45.028 / 45.218 µs |
| 改动一 + 二 | **21.522 µs** | **22.755 µs** |
| 合计 | **≈ 2.0x** | **≈ 1.98x** |

按 KDA-P2 实测的设备侧 4.86~4.98µs 算，decode T=1 的 host 占比从约 89~90% 降到约
77%（21.5 − 4.9 ≈ 16.6µs host）。**host 仍然是大头，但已经不是压倒性的了。**

## 6.1 改动后的阶段表：三份 build，同一张**空闲**卡，逐个量一遍

§5 / §6 的三明治整个跑在**同一张卡**（下称卡 A）上，那张卡期间有别的租户的负载
（base 的 p90 冲到 119µs 就是它）。为了拿一张干净的阶段表，另外在一张 `Health=OK`
且开跑前查过**无任何外来进程**的空闲卡（下称卡 B）上，把三份 build 各跑了一次阶段级插桩（同一把设备锁、
依次三个进程，各自独立的 vendor 缓存）。

> **这是顺序对照，不是交错三明治** —— 所以它用来看"钱花在哪"，
> **延迟结论仍以 §5.2 / §6 的交错三明治为准**。两套数的量级一致（空闲卡上更快是
> 应该的），但协议不同，不混着引用。

| 阶段 | base（median µs） | 改动一 | 改动一+二 | 备注 |
|---|---|---|---|---|
| **未插桩整次墙钟** | **42.13** | **22.24** | **14.20** | 卡 B（空闲），2.97x |
| `create`（8× aclCreateTensor） | 16.014 | **0** | **0** | 复用掉了 |
| `destroy`（8× aclDestroyTensor） | 1.823 | **0** | **0** | 复用掉了 |
| `getws`（GetWorkspaceSize） | 1.953 | **0** | **0** | 复用掉了 |
| `stream` | 7.642 | 7.231 | **0.501** | 改动二 |
| `launch`（aclnnXxx 入队） | 3.105 | 3.024 | 2.954 | 不可省 |
| `bridge_glue`（桥层其余 python） | 4.888 | 5.199 | 5.309 | 含新的缓存键 |
| `ops_glue`（两次 `torch.empty` + python） | 4.793 | 4.567 | 4.606 | **不在本任务写集** |
| `gate_shape` + `gate_dtype`（门控） | 3.025 | 2.904 | 2.854 | 同上 |
| 其余（soc/qualified/lookup/prep/wsbuf） | 1.012 | 0.951 | 0.953 | |
| `bridge_total` | 36.084 | 15.928 | **9.119** | |
| `public_total`（插桩后） | 44.707 | 24.141 | **17.386** | |

两个单独的微基准：

- **缓存键 + 命中查询：3.35~3.67 µs**（铁律三要的那个数，**是测的**）。它换掉的是
  `create + destroy + getws` = 19.79 µs。**键比缓存便宜 5 倍以上**，净省约 16.1µs ——
  和三明治测到的 −16.4~−16.9µs 吻合。
- **`current_stream_ptr()` 单独量：6.373 / 6.793 µs → 0.260 µs**（base/cand → cand2）。

stream 取法的三格核对（cand2，真机）：

```
default                          public=0x60f34ac61af8 raw=0x60f34ac61af8 一致
non-default (torch.npu.stream)   public=0x60f34b507408 raw=0x60f34b507408 一致
back to default                  public=0x60f34ac61af8 raw=0x60f34ac61af8 一致
```

中间那一格给的是**另一个指针**而两边仍然相等 —— 这才说明私有符号确实跟着
`torch.npu.stream()` 的上下文走，不是碰巧在默认 stream 上对上了。

## 7. 还剩什么没做（都带实测数字，不是猜的）

改动后整次 14.20µs（卡 B，空闲）里，剩下的大项：

| 项 | median µs | 占比 | 在谁的地盘 |
|---|---|---|---|
| `bridge_glue` | 5.309 | 30.5% | 桥层 —— **下一个候选** |
| `ops_glue`（两次 `torch.empty` + python） | 4.606 | 26.5% | `ascend_fla/ops/*`，**本任务写集外** |
| `launch`（aclnnXxx 入队） | 2.954 | 17.0% | 不可省：这是真的把任务放上 stream |
| `gate_shape` + `gate_dtype` | 2.854 | 16.4% | `ascend_fla/ops/*`，写集外 |

`bridge_glue` 5.31µs 里，**3.35~3.67µs 已知是缓存键**（单独量过）。剩下约 1.6~2.0µs
是缺参检查（三个 list comprehension 扫 14 个名字）+ `ordered` 构造。两条可能的下一步：

1. 缺参检查改成 `inputs.keys() >= self._input_set` 这类 C 层集合运算，只有不满足时才
   去算"到底缺谁"。**但先量，再改** —— 我没有单独量过这一段，所以现在说它值多少都是
   猜（铁律一）。
2. 键本身还能不能更便宜：现在每个张量读 4 个属性（shape / stride / dtype / device）
   + `data_ptr`，8 个张量共 40 次 pybind 调用。想砍就得砍掉某一维的校验，而那一维
   正是防静默复用的那道闸 —— **不建议为了 1µs 把键的判别力换掉**。

写集外的两项（`ops_glue` 4.61 + 门控 2.85 = 7.46µs，占改动后整次的 53%）现在已经是
比桥层更大的一块。它们归 `ascend_fla/ops/kda` 的调度层，要另立任务。

`gaps.json` 的 `decode-call-overhead` 的 ②③（host 布局 15.4µs、输出重排 7µs）——
**那两项在当前代码里已经不在 decode 路径上了**（decode 的公开入口是 token-major 原生，
布局/转换都在自编译 kernel 里，阶段表里 `prep_inputs` 只有 0.36µs）。
`benchmarks/verify_decode.py --check split` 里那个 `host_only()` 合成的"布局成本"量的是
一条**已经不存在的**路径，所以 gap 里那两条数字应当由 PM 重新核对后更新或撤下
（本任务不改 `gaps.json`，照协议交给 PM）。

## 8. 一处需要 PM / 用户裁决的事：A2-12 冻结了 `binding.py` 的字节

`tests/test_kda_fwd_a2.py::test_a2_receipts_match_frozen_sources_and_publish_manifest`
断言**当前仓里**的 `ascend_fla/runtime/binding.py` 的 sha256 仍等于 A2-12 收集真机证据
那一刻的值（`9c5161dbad26…`，记在
`benchmarks/a2/evidence/kda_fwd/runs/*/environment.json` 的 `source_sha256` 里）。

于是：**任何**对 `binding.py` 的改动都会让这一个测试失败 —— 不只是本任务的改动。
实测 host 全量（排除 6 个需要 torch_npu 的文件）改动前 24 failed / 1471 passed、
改动后 25 failed / 1492 passed，失败集逐条比对后**唯一的新增就是这一条**
（新增的 1492−1471=21 个 passed 与 `tests/test_runtime_binding.py` 的 26 个用例对应，
其中一条是这个 A2 冻结断言）。

全仓有 391 个文件记录了那个 sha256，但**只有这一条是"与当前文件相等"的断言**，
其余都是回执里的历史记录（记录执行时用的是哪份字节，那是对的，不该动）。

RT-01 **没有改**这个测试，也**没有**去更新冻结值：

- 改冻结值等于声称"A2-12 的真机数字是用新的桥跑出来的"，而那是假的。
- 这两个文件（`tests/test_kda_fwd_a2.py`、A2-12 的 evidence）都不在 RT-01 写集内。

需要裁决的是：A2-12 的 A2 真机证据要不要因为桥层变了而重新采集，还是把这条断言改成
"按当初记录的修订核对"（即承认 `source_sha256` 是历史指纹，不是当前树的约束）。
PM / 用户定。
