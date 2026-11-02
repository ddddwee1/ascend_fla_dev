# KDA-P2 · KDA decode 的 `state` 双缓冲：落地与真机复核

落地 KDA-P1 设计但未实现的修法：`kernels/projects/a5/kda_fused_recurrent_bf16/kernels/step.py`
的两个 decode 入口里，FP32 `state` tile 从单槽 `Tensor` 改成双槽 `DBuff`。
**只改调度，不改算式。**

本文只报真机实测的 `PipeUtilization` 与设备耗时。模拟器 `model_cycles` 只在末尾
作为"改动前后数值行为一致"的旁证出现，并显式标注为非验收依据。

## 0. 先确认公开路径（验收项 1）

KDA-P1 的判断在当前 `main` 上仍然成立，逐行核实过：

- `ascend_fla/ops/kda/fused_recurrent.py:48-53` 的 `_native_kernel()` 从
  `kernels/projects/a5/kda_fused_recurrent_bf16/kernels/step.py` 取
  `kda_decode_fp32_kernel` / `kda_decode_bf16_kernel`；`_compiled_pair()`（同文件 39-45 行）
  编译的就是这两个。
- 同文件 33-36 行的 `kda_fused_recurrent_kernel()` 指向另一个单元
  （`kda_fused_recurrent/kernels/step.py`），**全仓没有调用点**。
- 真机侧的直接证据：每次公开调用 `fused_recurrent_kda` 只产生**一个**设备 kernel，
  名字是 `KdaDecodeFp32Kernel`（本轮每一次采集都如此；BF16 入口由 §8 的 dtype 网格
  覆盖，产生 `KdaDecodeBf16Kernel`）。

因此本任务只改 `kda_fused_recurrent_bf16/**`，**没有碰**
`ascend_fla/ops/kda/fused_recurrent.py`、`platform.py`、`autograd.py`（A2-15 的写集）。
这个修法完全落在 kernel 内部，公开调度文件不需要任何配合——**不存在"必须扩写集"
的情况**，也就不需要 PM/用户裁决。

## 1. 环境身份

| 项 | 值 |
|---|---|
| SoC | **Ascend950PR**（`npu-smi` 25.7.rc1；`torch.npu.get_device_name` 报 `Ascend950PR_957b`） |
| 物理卡 | **物理 4**（用户指定的首选卡）。启动前实测 Health=OK、`proc-mem` 无进程；每个进程全程持 `.locks/ascriptor-device4.lock` |
| CANN / OPP | **9.1.0**（`compiler/version.info` 与 `opp/version.info` 均 `Version=9.1.0`） |
| 内置算子包 | `opp/built-in/op_impl/ai_core/tbe/kernel/` 含 **`ascend950`**（另有 ascend910b、ascend910_93） |
| ascriptor | 0.1.0，library pin `90cfcdc720bbcd66e8bd4361c4dd4fbc1a2a57b5`；与 KDA-P1 任务树里那一份 `diff -r` **逐文件相同**（156 个 `.py`，相对路径内容摘要 `4da507e8cdf6f6ad…`） |
| Python / Torch | 3.12.14 / 2.12.0+cu130 / torch_npu 2.12.0 |
| 采集 | `torch_npu.profiler` Level1 + `AiCMetrics.PipeUtilization`，`wait=0/warmup=1/active=1/repeat=1`，**每进程只采一次**，先过正确性再采 |
| 构建纪律 | 一个算子名一个进程一份 build；`base` / `cand` 各自独立的 `ASCEND_FLA_CACHE`，每个 `block_dim` 独立进程（AGENTS.md §6 铁律二） |

三棵源码树，两两 `diff -rq` 只差 `step.py` 这一个文件：

| 树 | 作用 | `kernels/.../kda_fused_recurrent_bf16/kernels/step.py` 的 SHA-256 |
|---|---|---|
| `base` | 改动前，= `main` 的 `HEAD` | `c4e341a99c005259e0c9bfb59541ba192ac177d4da648862c1a68f7c8b3cea14` |
| `cand` | 改动后（双槽） | `f57035d844913634f905271059379b303818af0bcba90368df1b1ad6109ed967` |
| `pad` | §11 的归因对照：UB 布局同 `cand`，调度同 `base` | `479fc709469844483a7c520f247c815f6979033f99bc1a3e79ea54223c339565` |

> **共享卡的如实记录。** 开工时物理 4 的 `proc-mem` 无进程，但这台机器是共享的
> （用户 2026-09-23 明确允许卡共享），采集期间别的任务在物理 4 上留下过外来上下文
> （几个 274~464 MB 的空闲 context，`AICore(%)` 全程 0）。所以**单点数字带采集噪声**，
> §4 的每一格都另给了重复采集区间（§13），而且 `base` / `cand` / `pad` 的每一对都在
> 相邻时间、同一张卡、同一把锁下交替跑——漂移对三者是共同的。同期另一个 GDN-P2
> 子会话在物理 1 上跑，与本轮不共卡（已核对它的 `CARD=1`）。

> **跟 KDA-P1 不是同一张卡。** KDA-P1 在物理 7 上测，本轮在物理 4 上测（开工时物理 7
> 有外来进程）。所以本文**不引用 KDA-P1 的绝对数字做前后对比**，`base` 的每一格都是
> 本轮在同一张卡上自己重测的。顺带得到一条交叉验证：`decode_t1 / bd4` 的 `base`
> 设备耗时本轮 19.02 µs，KDA-P1 在另一张卡上是 19.09 µs；`decode_t1 / bd28` 本轮 6.38 µs，
> KDA-P1 是 6.66 µs；而 `o` / `final_state` 的 SHA-256 与 KDA-P1 记录的
> `0669f418…` / `284bd4fa…` **逐位相同**。

## 2. 改法

```python
-    state = Tensor(DT.float, [D, D], Position.UB)      # 单槽 64 KiB
+    state = DBuff(DT.float, [D, D], Position.UB)       # 双槽 2 x 64 KiB
     ...
     with auto_sync():
         for work in range(begin, end):
+            st = state[work]                            # 槽 = work % 2
-            state[0:D, 0:D] <<= initial_state[bi, hi, …]
+            st[0:D, 0:D] <<= initial_state[bi, hi, …]
-            recurrent_steps(state, …)
+            recurrent_steps(st, …)
-            final_state[bi, hi, …] <<= state[0:D, 0:D]
+            final_state[bi, hi, …] <<= st[0:D, 0:D]
```

两个入口各改四行，其余一字未动。发射出来的 CCE 里槽号是 `const int32_t slot_1 = work & 1;`，
`get_buf/rls_buf` 的资源号随之变成 `slot_1`，于是 autosync 要满足的 write-after-read
边从"第 i 个头的载入等第 i−1 个头的回写"放宽成"等第 i−2 个头的回写"。

**槽号取的是 `work`，不是头号，这一点是故意的。** AGENTS.md §6 记的 P0
`c1-multihead-o-corrupt` 正是"两信用配固定槽"：槽号来自一个**每个头重新开始**的计数器
（`c_idx % 2`），于是头与头交界处撞槽，且只在奇数 chunk 数时撞——症状规律看起来像
"C=1 坏、C≥2 好"，把根因指错了两期。`work` 在一个 vector 参与者的区间内严格单调递增、
从不重置，所以第 i 与第 i+1 次迭代的槽必然不同，不存在同一类撞槽。§8 的正确性网格
专门按"每核头数"与其奇偶把这条钉住。

## 3. 结论（按 AGENTS.md §6 的验收线 + 配套约束）

**配套约束（不能比已测到的最佳配置更慢）：三个形状全部满足，而且是严格更快。**
最佳配置是**逐 `block_dim` 实测**出来的，不是假定 KDA-P1 用的 bd4——这一步很要紧：
KDA-P1 只量了 bd4 与 bd28，而 `decode_t1` 的最佳格其实是 **bd16**；
如果照 bd4 的 2.4× 预估收工，就会拿一个比最佳配置慢 2.3 倍的配置去宣布达标。

| 形状（`decode_t1` 来自 `models.json` 的 kimi 头型） | 改动前最佳 | 改动后最佳 | 判定 |
|---|--:|--:|---|
| `decode_t1`（B1/T1/H32/HV32） | **bd16 6.138 ~ 6.354 µs** | **bd16 4.862 ~ 4.983 µs** | **不劣（1.23 ~ 1.30×）** |
| `decode_t16`（B1/T16/H32/HV32，投机解码） | bd4 130.512 µs | bd4 120.450 µs | **不劣（1.084×）** |
| `decode_t1_b8`（B8/T1/H32/HV32，批量 decode） | **bd28 23.480 µs** | **bd28 14.673 µs** | **不劣（1.600×）** |

**全 `block_dim` 没有一格变慢**（5 + 1 + 3 = 9 对，最小改善 1.084×），所以这条不是
"最佳配置恰好不劣"，是整条曲线平移。区间与噪声幅度见 §13.1，未插桩 wall 轴见 §13.2
（T=1 时它被 host 固定成本淹没，分辨不出 1.3 µs 的设备差，如实记录）。

**85% 利用率停止线：按形状分档，没有全过。** 过线的格子与最快的格子**不是同一格**，
这正是配套约束要防的那件事（详见 §5）：

| 形状 | 过线的格子 | 最快的格子 | 最快那格卡在哪 |
|---|---|---|---|
| `decode_t1` | bd1，`aiv_vec` **0.861** | bd16（4.917 µs，比 bd1 快 7.3×） | 搬运 `aiv_mte2` **0.461**，差 38.9 点 |
| `decode_t16` | bd4，`aiv_vec` **0.953**（改动前 0.889 已过） | bd4 | 已达标，计算 bound |
| `decode_t1_b8` | bd4，`aiv_vec` **0.855** | bd28（14.673 µs，比 bd4 快 4.9×） | 计算 `aiv_vec` **0.711**，差 13.9 点 |

**如实记录差距，不自称达标。** 最快配置上还差的那部分不是本修法能拿的：见 §6
"为什么最快那格到此为止"。

四项其它验收：

- **逐位相同**：18 次采集（3 个形状 × 2 build × 1/4/8/16/28 的 `block_dim` 子集）里，
  `o` 与 `final_state` 的 SHA-256 **按形状完全一致**，跨 build 跨 `block_dim` 都相同
  （`compare.py` 输出 `ALL_BITWISE_IDENTICAL`）。见 §7。
- **双 oracle 精度不变**：相对 L2 逐位相同的数（`decode_t1` 的 `o` 恒为 8.272057e-08），
  再加 §8 的 96 格 dtype × 形状网格，对 `kda_recurrent_ref` 与 pin 住的 FLA v0.5.2
  `naive_recurrent_kda` 两个独立 CPU FP32 参考。
- **CCE 发射只命中改动的 kernel**：见 §9，而且改动没有碰到任何一条算术指令。
- **没有引入 cube matmul**：18 次采集的 `cube_utilization(%)` 全部 **0.000**，
  `aic_*` 全部 0.000；发射里 `matmul` / `mmad` / `l1_to_l0` / `Position::L0*` 计数为 0
  （`tests/test_kda_decode_bf16.py::test_decode_stays_free_of_cube_work` 钉住）。
  所以 KDA-P1 "decode 对 HF32 零暴露" 的结论在改动后仍然成立。

## 4. `block_dim` 曲线与"同样的活挤进更短的窗口"

`aiv_*_ratio` 是**忙时 / 窗口**，窗口一缩比值就涨——所以只看比值分不清"重叠了"和
"活变少了"。把比值乘回窗口得到绝对忙时，两件事立刻分开：

`decode_t1`（B1/T1/H32/HV32 = 32 个头，`models.json` 的 kimi 头型）：

| `block_dim` | 每核头数 | build | 设备 µs | `aiv_vec` | `aiv_mte2` | `aiv_mte3` | 三口忙时 µs | 忙时和/窗口 |
|--:|--:|---|--:|--:|--:|--:|--:|--:|
| 1 | 16 | base | 59.541 | 0.509 | 0.266 | 0.208 | 30.31 / 15.84 / 12.39 | 0.983 |
| 1 | 16 | **cand** | **35.684** | **0.861** | 0.639 | 0.403 | **30.72** / 22.80 / 14.38 | **1.903** |
| 4 | 4 | base | 19.023 | 0.409 | 0.328 | 0.227 | 7.78 / 6.24 / 4.32 | 0.964 |
| 4 | 4 | **cand** | **11.173** | 0.711 | 0.556 | 0.431 | **7.94** / 6.21 / 4.82 | 1.698 |
| 8 | 2 | base | 10.899 | 0.379 | 0.330 | 0.228 | 4.13 / 3.60 / 2.49 | 0.937 |
| 8 | 2 | **cand** | **6.923** | 0.598 | 0.535 | 0.353 | **4.14** / 3.70 / 2.44 | 1.486 |
| 16 | 1 | base | 6.354 | 0.334 | 0.325 | 0.226 | 2.12 / 2.07 / 1.44 | 0.885 |
| 16 | 1 | **cand** | **4.917** | 0.449 | **0.461** | 0.298 | **2.21** / 2.27 / 1.47 | 1.208 |
| 28 | 1 | base | 6.375 | 0.298 | 0.318 | 0.197 | 1.90 / 2.03 / 1.26 | 0.813 |
| 28 | 1 | **cand** | **5.068** | 0.391 | **0.413** | 0.236 | **1.98** / 2.09 / 1.20 | 1.040 |

`decode_t1_b8`（B8/T1/H32/HV32 = 256 个头，**不是 `models.json` 的形状**，见 §6）：

| `block_dim` | 每核头数 | build | 设备 µs | `aiv_vec` | 向量忙时 µs | 忙时和/窗口 | 相对 base |
|--:|--:|---|--:|--:|--:|--:|--:|
| 4 | 32 | base | 126.521 | 0.485 | 61.36 | 0.986 | — |
| 4 | 32 | **cand** | **72.205** | **0.855** | **61.74** | 1.947 | **1.752×** |
| 16 | 8 | base | 35.294 | 0.449 | 15.85 | 0.972 | — |
| 16 | 8 | **cand** | **20.667** | 0.772 | **15.96** | 1.828 | **1.708×** |
| 28 | 5 | base | 23.480 | 0.434 | 10.19 | 0.955 | — |
| 28 | 5 | **cand** | **14.673** | 0.711 | **10.43** | 1.718 | **1.600×** |

`decode_t16`（B1/T16/H32/HV32，KDA-P1 唯一已过线的那一格）：

| build | 设备 µs | `aiv_vec` | 向量忙时 µs | 忙时和/窗口 |
|---|--:|--:|--:|--:|
| base | 130.512 | 0.889 | 116.03 | 0.996 |
| **cand** | **120.450** | **0.953** | **114.79** | 1.079 |

**九对里向量忙时全部在 ±2% 以内**（30.31→30.72、7.78→7.94、4.13→4.14、2.12→2.21、
1.90→1.98、116.03→114.79、61.36→61.74、15.85→15.96、10.19→10.43）。活一点没多也一点没少
——这与 §7 的逐位相同互为印证——窗口变短完全来自"忙时和/窗口"从 0.81~1.00（教科书式串行）
变到 1.04~1.95（三条口真的同时在忙）。**这就是双缓冲的全部作用，量化到数字上。**

KDA-P1 的预估是 bd4 上约 2.4×、`aiv_vec` 推到约 0.95。实测 bd4 是 **1.703×**、
`aiv_vec` **0.711**。**预估偏乐观，照实测报。** 偏差的来源在表里直接看得见：`aiv_mte2`
与 `aiv_mte3` 的**绝对忙时在重叠后变长了**（bd1 的 MTE2 从 15.84 涨到 22.80 µs），
所以把三段完全叠起来之后的窗口不是 `max(7.9, 6.2, 4.3)`，而是被变长了的搬运段顶住。
搬运与向量同时跑要争 UB 端口，这件事预估里没有算进去。

## 5. 配套约束的第三类反例：过线的格子不是最快的格子

AGENTS.md §6 的配套约束记了 2026-10-30 的两类反例（DR-P1：输出逐位相同但慢 1.13~1.69×
却"过线"；BF-09-P1：同一 kernel 三个 `block_dim` 下比值恒为 0.996 而设备耗时差 26.5×）。
本轮是第三类，形状不同但病根相同：

**同一次代码改动同时产生了"过线的配置"和"最快的配置"，而它们不是同一个配置。**

- `decode_t1` 上过线的是 **bd1**（`aiv_vec` 0.861 ≥ 0.85），而 bd1 是 **35.684 µs**；
  最快的是 bd16 的 **4.917 µs**，`aiv_vec` 只有 0.449。**bd1 比 bd16 慢 7.3×。**
- `decode_t1_b8` 上过线的是 **bd4**（0.855），**72.205 µs**；最快的是 bd28 的
  **14.673 µs**（0.711）。**bd4 比 bd28 慢 4.9×。**

字面执行 85% 线会得出"bd1 已达标，收工"——那是把一个慢 7.3 倍的配置当成验收通过。
反过来，只看最快配置的占用率会得出"没达标，继续优化"——而 §6 说明那部分不是调度能拿的。
**两个指标谁更严按谁定**：这里最快配置同时也是改动前最快配置的严格改进（1.292× /
1.600×），配套约束满足；85% 线在最快配置上**没达到**，差 38.9 点（`decode_t1`）
与 13.9 点（`decode_t1_b8`），如实记录为未达标。

机制上这一类反例有个很简洁的说法：**`block_dim` 一降，每核头数一升，串行的那条链就被
拉长到足以让单一管线填满占空比——占空比量的是"这次启动里忙不忙"，而把活堆给更少的核
一定更忙。** 所以占空比在低 `block_dim` 上天然偏高，和"快"正相反。凡是一个 kernel
的占空比随 `block_dim` 下降而上升，这条线就不能单独用。

## 6. 为什么最快那格到此为止：固定的 64 KiB 进 + 64 KiB 出

`decode_t1` 的最快格（bd16 / bd28）每个 vector 参与者**只拿一个头**
（32 个头 ÷ 32 或 56 个参与者）。改动后它的最高管线从 `aiv_vec` **翻成了 `aiv_mte2`**
（0.461 / 0.413）——也就是说这一格现在是**搬运 bound**，而那份搬运是不可压缩的：

一个 token 的递推要读入 128×128 的 FP32 state（64 KiB）、写回 64 KiB，而算术只有
2×128 行的向量运算。**搬运与计算的比值由 T 定，不由调度定**：T=1 时每搬 128 KiB 只算
一个 token，T=16 时同样搬 128 KiB 却算 16 个 token——这正是 `decode_t16` 的 `aiv_vec`
本来就有 0.889 而 T=1 只有 0.3~0.5 的全部原因。

所以 T=1 最快格剩下的 38.9 点差距，**再加一块缓冲也拿不到**：一个参与者只有一次迭代，
没有第二个头可以叠（本轮在这一格确实还拿到了 1.23~1.30×，但那不是"头与头重叠"，
见 §11；而且它拿到之后这一格仍然是搬运 bound，差 38.9 点）。
要继续往下走只有两条路，都超出本任务范围、也都不是调度改动：

1. **跨 decode step 把 state 留在片上**，不要每个 token 都往 GM 走一轮。这要改公开 ABI
   （现在每次调用都收 `initial_state` 指针、吐 `final_state`），属于
   `ascend_fla/ops/kda/fused_recurrent.py` + 契约，**是 A2-15 的写集**，本任务不碰。
2. **把一个头的 128 行拆给多个参与者**，让每核头数重新大于 1。这要引入跨核归约，而本单元
   现在显式**没有**跨核通信（`tests/test_kda_decode.py::test_no_cross_core_sync_in_kernel`
   钉着这一条）。

**批量 decode 是第三条、而且是免费的那条。** 真实服务里 decode 的 batch 不是 1：
B=8 时 256 个头 ÷ 56 个参与者 = 每核 5 个头，于是在**最快的 `block_dim` 上**也有东西可叠，
双缓冲在 bd28 直接拿到 **1.600×**（23.480 → 14.673 µs）。

> **`decode_t1_b8` / `decode_t1_b4` 不是 `models.json` 的形状。** `models.json` 的
> `test_case_shapes` 只记 B=1 的单层形状，本文把批量形状**单列**、并标注为服务侧外推，
> 不混进"真实形状"那一列（AGENTS.md §6「性能在真实形状上测」）。要把它变成真实形状，
> 得先有人把目标服务的 batch 写进 `models.json` 并带来源——那是 PM 的事，不是本任务
> 自己能认定的。本文的**验收结论以 `decode_t1` 为准**，批量那组是说明"收益随每核头数
> 增长"的证据，以及"在最快 `block_dim` 上也能拿到"的存在性证明。

## 7. 逐位相同（验收项 3）

双缓冲不改算式，所以公开输出必须逐位相同。18 次采集（每次都在算完之后对 `o` 与
`final_state` 的原始字节取 SHA-256；bf16 先 `view(torch.int16)`）：

| 形状 | 运行数 | `o` 的 SHA-256 | `final_state` 的 SHA-256 |
|---|--:|---|---|
| `decode_t1` | 10（2 build × 5 `block_dim`） | `0669f418329e…` | `284bd4fabfdb…` |
| `decode_t16` | 2（2 build） | `fc42aabdb769…` | `3279a441f15d…` |
| `decode_t1_b8` | 6（2 build × 3 `block_dim`） | `220ada9215d1…` | `6fc329c0ab72…` |

**每一组内部只有一个摘要值**，`compare.py` 打印 `ALL_BITWISE_IDENTICAL`。
这同时覆盖了契约里两条"bitwise"承诺：`original_fp32_equivalence`（改动前后）与
`cross_block_dim_equivalence`（核切分不改算式）。`decode_t1` 的
`0669f418…` / `284bd4fa…` 还与 KDA-P1 在另一张卡上记录的值相同。

## 8. 双 oracle 正确性网格（验收项 3）

性能采集只跑 FP32 入口、只跑一个形状。调度改动可能出错的东西是**同步边**，而有哪些边
取决于形状，所以另跑一组专门的网格（`verify_dbuf.py`，两个 build 同卡各一遍）：

- **`has_initial` 两种**：有初始 state 时槽由 **MTE2** 生产，没有时由 **VF**
  （`initialize_state`）生产——**生产者管线不同，同步边就不同**，两种都要跑。
- **T**：1、中间值 2、上限 16。
- **GVA 比** `HV/H` = 1 / 2 / 4 / 8；**两个 dtype 入口**（FP32 与 BF16 是两个 kernel，
  旋转结构相同）。
- B 与 HV 的奇数组合（B3/HV5、B1/HV3），让各参与者的区间起点落在两种槽奇偶上。
- **每核头数要奇偶都取、而且要取到 ≥3**——`c1-multihead-o-corrupt` 那条缺陷只在奇数时
  撞槽，而当年的网格没有奇数点，于是根因被指错了两期（AGENTS.md §6）。

> **这最后一条第一遍没做到，如实记下来。** 第一遍把网格跑在 `block_dim=4` 上，
> `GetVecNum()` 因此是 8，而 12 个形状里 `B*HV` 最大 15，于是**每核头数只覆盖到
> {1, 2}**——恰好漏掉"槽 0 在流水还深的时候被重新取用"那一档，也就是这个网格最该覆盖的
> 一档。发现是因为汇总脚本把 `heads_per_core` 打出来了（`heads/core covered: [1, 2]`），
> 不是因为重新推导。**把同一个网格重跑在 `block_dim=1`（`GetVecNum()` = 2）**，每核头数
> 变成 {1, 2, 2, 2, 3, 4, 4, 8}，奇数与 ≥3 都进来了。两遍都报。
> 这正是 AGENTS.md §6「两个维度各自全绿不等于组合全绿」的同一个坑换了个面孔：
> 形状表看起来覆盖得很全，但**决定每核头数的是形状与 `block_dim` 的商**，
> 只看形状表会以为覆盖到了。

每遍 **48 格**（2 dtype × 2 `has_initial` × 12 形状）**× 2 build**，预算取自本单元
`contract.json`（FP32 输出与 state 相对 L2 ≤ 1e-5、`rtol=1e-5/atol=1e-6`；BF16 输出
≤ `min(1e-2, 3F)`，`F` 是该格的 BF16 舍入底），**没有放宽**。两个独立 CPU FP32 参考：
`ascend_fla.reference.kda.kda_recurrent_ref` 与 pin 住的 FLA v0.5.2
`naive_recurrent_kda`（SHA-256 `60a32285d4b67068…`）。

**`block_dim=4` 一遍（每核头数 {1,2}）：48/48 过，两个 build 都是 0 失败。**

| dtype | 最差 `o` 相对 L2（两个 oracle 都是这个值） | 预算 | 最差 `final_state` 相对 L2 | 两 oracle 互差 |
|---|--:|--:|--:|--:|
| FP32 | 1.679953e-07（B1/T16/H1/HV6） | 1.000e-05 | 1.395156e-07 | **0** |
| BF16 | 1.796738e-03（B1/T1/H2/HV4，无初始 state） | 5.390e-03（= 3F） | 1.398855e-07 | **0** |

**两个 oracle 之间的差是严格的 0**（`naive_recurrent_kda` 与 `kda_recurrent_ref` 在
FP32 下逐位一致），所以"对两个 oracle 的相对 L2 相同"不是巧合也不是抄的，是 oracle
本身重合——这条信息本身有用：这两个参考目前**不是**互相独立的误差源，
真要两条独立证据还得再找一个（例如 chunk 路径）。

**`block_dim=1` 一遍（每核头数 {1, 2, 3, 4, 8}）：同样 48/48 过、两个 build 都是
0 失败，最差相对 L2 与上表逐位相同**（最差格的 `heads/core` 从 1 变成 3，数值一字不变
——因为输出逐位相同）。

**四次运行（2 build × 2 `block_dim`）的 48 格全部输出（各 96 个张量）聚合摘要是同一个值**：
`2d808ddc2dd09f14dbc062b6e8c8a36d9d8cdd8ea420f09d57a2d8f99c64558c`。
这一条同时覆盖"改动前后"与"跨 `block_dim`"两条 bitwise 承诺，而且是在 48 个形状上、
两个 dtype 入口上覆盖的——比 §7 那三组点形状强得多。详表见 §13.3。

## 9. CCE 发射的影响面（验收项 3）

**两层检查。**

**(a) 源码级，逐 `block_dim`：只有两个 decode 入口的驱动段变了，算术一条指令没动。**
发射器会在每行尾部追加 IR 的 op 号（`// #NN`），而候选的 IR 多了一个 op
（选槽的 `mem.get_buf`），于是它之后每个号都 +1 ——**裸 diff 会把"重新编号"看成"改了"**。
把行尾注释剥掉再比，区分立刻出来（`ccediff_src.py`，`block_dim` = 1/4/16/28）：

| 发射文件 | 裸比较 | 剥掉 op 号后 | 改动行数 |
|---|---|---|--:|
| `initialize_state.h` | 不同 | **完全相同** | **0** |
| `recurrent_steps.h` | 不同 | **完全相同** | **0** |
| `scale_fp32.h`（FP32 入口） | 不同 | **完全相同** | **0** |
| `prepare_bf16.h` / `store_bf16.h`（BF16 入口） | 不同 | **完全相同** | **0** |
| `scalar_math.h`、`tensorutils_cce.h`、`*_kernel.cpp` | **相同** | 相同 | 0 |
| `kda_decode_fp32_kernel_vec.h` | 不同 | 不同 | 72 |
| `kda_decode_bf16_kernel_vec.h` | 不同 | 不同 | 84 |
| `manifest.json` | 不同 | 不同 | 2（op 数 213→214） |

**全部 VF 体（也就是全部算术）剥掉 op 号后逐字节相同**，变的只有驱动段的 UB 偏移、
`slot_1` 的计算、以及资源号重编。这是"只改调度"这句话最硬的证据，比逐位输出还直接。

**(b) 构建级：两份 vendor 树逐 kernel 比较。** `ccediff.py` 把 `build/base` 与
`build/cand` 下每个 kernel 的 `project/op_kernel/` 整棵树做摘要。两份 build 各含
16 个 kernel（2 个 decode 入口 + 14 个 `kda_prep` 依赖），结果是
**14 个逐字节相同、2 个不同，而那 2 个恰好是两个 decode 入口**（§13.4）。
这就是"只命中改动的 kernel"的端到端证据。

## 10. UB 占用（从发射出来的 CCE 读，不是手算）

| 入口 | 发射出的分配（末尾 tile 的偏移 + 尺寸） | 高水位 | 占 256 KiB |
|---|---|--:|--:|
| `kda_decode_fp32_kernel` | `state(0, 槽距 65536)`、`qu(131072)`、`ku(139264)`、`vu(147456)`、`gu(155648)`、`bu(163840)`、`ou(164352)+8192` | **172544 B = 168.5 KiB** | 65.8% |
| `kda_decode_bf16_kernel` | 同上 + `qb(131072)`/`kb`/`vb`、`ob(184832)+4096` | **188928 B = 184.5 KiB** | 72.1% |

FP32 入口的 **168.5 KiB 与 KDA-P1 事前按发射偏移估的 168.5 KiB 完全一致**——这一项
预估是准的（不准的是 §4 里的加速比）。256 KiB 取自 `950.json` 的 `capacities_kb.ub`。
两个数字由 `tests/test_kda_decode_bf16.py::test_decode_ub_occupancy_matches_the_emitted_cce`
钉住：以后谁再加一块双缓冲 tile，得重新量而不是放宽上界。

## 11. 一个没有预料到的收益，和它的归因对照

**每核只有一个头时（`decode_t1` 的 bd16 / bd28）本来不该有任何收益**——一次迭代，
没有第二次可以叠——可是实测 **1.23 ~ 1.30× / 1.22 ~ 1.35×**（区间互不重叠，§13.1）。
KDA-P1 的设计只预测了"头与头之间"的重叠，这一格的收益不在预测内；模拟器也说"没有差别"
（每核 1 个头时 `model_cycles` 7952 vs 7954，§15）。按 AGENTS.md §6.5
"动手之前先定位确切原因，不是症状规律"，这里补一个对照实验，不靠推测。

两个候选原因：**(a)** 多出来的那一槽把 UB 布局整体后移了 64 KiB；**(b)** `state` 这个
资源的信用数从 1 变成 2。做一个 `pad` build 把它们分开：在单槽 `state` 前面放一块
**从不读写**的 64 KiB tile，于是 `pad` 的发射偏移与 `cand` 逐个相同
（`state` 65536、`qu` 131072、…、`ou` 164352，高水位同为 172544 B），而调度与 `base` 相同
——发射出来的 `get_buf/rls_buf` **序列、管线、顺序全部与 base 逐项一致**，只有资源号不同
（base `state`=0 / `qu..ou`=1..6；cand `state`=`slot_1` / `qu..ou`=2..7）。

结果（设备 µs，同卡同锁，各 3 次独立采集的区间）：

| build | UB 高水位 | 调度 | bd4 | bd16 | bd28 |
|---|--:|---|---|---|---|
| `base` | 107008 B | 单槽 | 19.023 | 6.138 ~ 6.354 | 6.138 ~ 6.553 |
| `pad` | **172544 B（= cand）** | **单槽（= base）** | 18.826 ~ 19.415 | 6.215 ~ 6.341 | 6.144 ~ 6.615 |
| `cand` | 172544 B | 双槽 | 11.173 | **4.862 ~ 4.983** | **4.845 ~ 5.068** |

**`pad` 在三个 `block_dim` 上都整段落在 `base` 的区间里，离 `cand` 的区间很远。**
所以 **(a) UB 布局不是原因，(b) `state` 资源的信用数才是**。

**到此为止，不再往下推。** `get_buf(PIPE, id, 0)` 在 1 信用与 2 信用下的确切阻塞语义
我没有读实现（它是 CANN 侧的东西，不在 ascriptor 的发射里），所以这一格的收益只记为
"归因到 `state` 资源的信用数，不是 UB 布局"，**不写成一个机制解释**。想接着查的人从
两份 `kda_decode_fp32_kernel_vec.h`（只差资源号）与 `pad` 这个对照起步即可。

> 这条本身是个教训的正面版本：如果不做 `pad` 对照，最省事的写法是"双缓冲在所有
> `block_dim` 上都有效"。那句话**在数字上成立、在机制上是错的**，而错的机制会让下一个人
> 以为"给别的单槽 tile 也加双缓冲就还能再快"——而 §6 已经说明最快那格的瓶颈是固定搬运量。

## 12. 没有碰 A2-15 的写集（验收项 4）

本任务改动的文件：

| 文件 | 性质 |
|---|---|
| `kernels/projects/a5/kda_fused_recurrent_bf16/kernels/step.py` | 两个入口各四行 |
| `kernels/projects/a5/kda_fused_recurrent_bf16/README.md` | 记双槽与 UB 占用 |
| `tests/test_kda_decode_bf16.py` | 三条新守卫（见 §14） |
| `docs/research/kda_decode_perf.md` | 本文 |

**`ascend_fla/ops/kda/fused_recurrent.py`、`ascend_fla/platform.py`、
`ascend_fla/ops/kda/autograd.py` 一个字没改**，`kernels/projects/a5/kda_fwd_stable/**`、
`kda_bwd_stable/**`（KDA-P1 在途）、`kernels/projects/a5/kda_prep/**`（BF-09-P2）、
`board.json` 的 `reserved_paths`（GDN-2）也都没碰。

**而且不是"忍住没碰"，是结构上不需要碰**：修法完全在 kernel 内部，公开 ABI、标量列表、
`block_dim` 域、契约的任何一条承诺都没有变化，公开入口连重新编译以外的配合都不需要。
§6 列的两条"要继续往下走"的路里有一条确实要改那个文件——那条留给 A2-15 之后的排期，
本任务没有开始做它。

## 13. 收据

| 项 | 位置（远端任务树，不提交） |
|---|---|
| 逐行采集与 `pipe.json` | `out/<tag>/pipe.json`，每个 tag 一个进程一次采集 |
| 汇总（设备 µs / 占空比 / SHA / 配套约束判定） | `compare.py out` 的输出 |
| 绝对忙时分解与重复采集区间 | `busy.py out` 的输出 |
| 源码级 CCE 影响面 | `ccediff_src.py` 的 `--output` |
| 构建级 vendor 树比较 | `out/ccediff/report.json` |
| 双 oracle 网格（两遍） | `out/verify-{base,cand}-bd{1,4}/verify.json`，汇总 `verifysum.py out` |
| 未插桩同卡三明治 | `out/sandwich-t1/`、`out/sandwich-t1b8/`、`out/sandwich-t1-deep/`，汇总 `wallsum.py` / `wallrounds.py` |
| 归因对照（`pad`） | `out/rep{1,2,3}-decode_t1-pad-bd{4,16,28}/pipe.json` |
| 原始未过滤日志 | `logs/<tag>.log`（按 AGENTS.md §5，重定向到文件后读，不在管道里过滤） |
| 卡的健康与占用快照 | `logs/post.out` 开头与结尾各一次 `npu-smi -t health/-t proc-mem -i 4`，前后都 Health=OK，收工时无本任务残留进程 |

### 13.1 重复采集的区间（`decode_t1`，设备 µs）

单点数字带噪声，所以关键格各独立采集 3~4 次（每次一个进程、一次采集）。
**`base` / `cand` 的区间互不重叠，`pad` 整段落在 `base` 里**：

| `block_dim` | `base` 区间（n） | `cand` 区间（n） | `pad` 区间（n） | 区间比 |
|--:|---|---|---|---|
| 4 | 19.023（1） | 11.173（1） | 18.826 ~ 19.415（3） | — |
| 8 | 10.720 ~ 10.960（3）+ 10.899 | **7.111 ~ 7.205（3）** + 6.923 | — | **1.49 ~ 1.54×** |
| 16 | 6.138 ~ 6.323（3）+ 6.354 | **4.862 ~ 4.983（3）** + 4.917 | 6.215 ~ 6.341（3） | **1.23 ~ 1.30×** |
| 28 | 6.138 ~ 6.553（3）+ 6.375 | **4.845 ~ 5.016（3）** + 5.068 | 6.144 ~ 6.615（3） | **1.22 ~ 1.35×** |

采集内噪声 1.3% ~ 7.7%，而 `base`↔`cand` 的差 22% ~ 54%——**差远大于噪声**。
`pad` 与 `base` 的区间几乎完全重合（bd16：6.215~6.341 vs 6.138~6.323），
这就是 §11 归因结论的全部依据。

### 13.2 未插桩同卡三明治（wall clock，ms）

同一把锁内 base / cand 交替，每 slot 一个进程，`warmup=20 / repeat=200`。
**T=1 时这条轴很难分辨 1.3 µs 的设备差**，因为每次公开调用的 host 固定成本约
45~60 µs、而且带毫秒级离群点。先是 3 轮（下表），不够，所以关键两格又加到 6 轮：

| 形状 | `block_dim` | base 中位 | cand 中位 | base 池化最小 | cand 池化最小 | 说明 |
|---|--:|--:|--:|--:|--:|---|
| `decode_t1` | 4 | 0.0781 | **0.0684** | 0.0599 | **0.0537** | cand 快 14.1% |
| `decode_t1` | 16 | 0.0729 | 0.0732 | 0.0534 | **0.0459** | 中位持平（−0.4%），最小 cand 快 7.5 µs |
| `decode_t1` | 28 | **0.0667** | 0.0753 | **0.0485** | 0.0499 | 中位 cand 慢 11.4% ——**离群，见下** |
| `decode_t1_b8` | 16 | 0.0903 | **0.0806** | 0.0745 | **0.0589** | cand 快 12.0% |
| `decode_t1_b8` | 28 | 0.0841 | **0.0701** | 0.0661 | **0.0551** | cand 快 19.9% |

**bd28 那一行拆开看就清楚了**（3 轮逐 round）：

| round | base 中位 / 最小 / 截尾均值 / 最大 | cand 中位 / 最小 / 截尾均值 / 最大 |
|---|---|---|
| 1 | 0.0527 / 0.0485 / 0.0559 / 0.0831 | **0.0963 / 0.0785 / 0.0977 / 0.1661** |
| 2 | 0.0667 / 0.0633 / 0.0670 / 0.1099 | 0.0690 / 0.0499 / 0.0676 / 0.1207 |
| 3 | 0.0745 / 0.0550 / 0.0748 / **2.4104** | 0.0753 / 0.0518 / 0.0721 / 0.0990 |

**第 1 轮的 cand 整轮被抬高了**（它自己的最小值 0.0785 已经高于另两轮的中位数），
**第 3 轮的 base 有一个 2.41 ms 的离群点**。去掉第 1 轮后在 bd28 上是
0.0667/0.0745 对 0.0690/0.0753，即持平。

**所以把 bd16 / bd28 这两格重跑了 6 轮**（每 build 每格池化 1200 个样本），
结论反过来并且与设备侧同向：

| `block_dim` | base 中位 / p10 / 最小 | cand 中位 / p10 / 最小 | 中位差 | 预期（设备侧折算） |
|--:|---|---|--:|--:|
| 16 | 0.0648 / 0.0493 / 0.0474 | **0.0615 / 0.0466 / 0.0430** | **−5.1%** | −2.7%（−1.32 µs / ~49 µs 底） |
| 28 | 0.0618 / 0.0478 / 0.0459 | **0.0607 / 0.0472 / 0.0426** | **−1.8%** | −3.1%（−1.45 µs / ~47 µs 底） |

中位、p10、最小三个统计量**在两格上都是 cand 更小**，量级与设备侧折算相符。
但池化后的最大值仍然是毫秒级（base 3.99 / 3.61 ms，cand 0.31 / 8.49 ms），
**噪声幅度比要测的量大三个数量级**——这就是 3 轮不够、要 6 轮的原因。

**所以判定依据取设备侧采集**（§13.1 的区间互不重叠，而且那才是 AGENTS.md §6 的
85% 线所定义在的量）。wall 轴的作用只是"方向一致、没有量级外的异常"。
在 `decode_t1_b8`（设备侧占比更大）上它一开始就与设备侧同向且显著（12.0% / 19.9%）。

> **一条方法论记录：T=1 的 decode 不要用 wall clock 做前后对比。** 本轮三次尝试
> （3 轮、拆 round、6 轮）才把符号稳定下来，而设备侧采集 3 次就给出互不重叠的区间。
> 原因是信噪比：要测的量约 1.3 µs，而每次调用的 host 成本约 47 µs、离群点到毫秒级。
> 下一个做 decode 性能的人直接从设备侧采集起步，wall 只用来兜底查"有没有量级外的异常"。

> **顺带坐实了一条 gap。** `decode_t1` 最快配置的设备时间现在是 4.92 µs，而 wall 的
> 池化最小值是 45.9 µs ——**host 侧固定成本占了约 89%**。`gaps.json` 的
> `decode-call-overhead` 应该据此提优先级（§17）。

### 13.3 双 oracle 网格两遍

| 遍 | `block_dim` | 每核头数覆盖 | 格数 × build | 失败 | 全输出聚合摘要 |
|---|--:|---|---|--:|---|
| 一 | 4 | {1, 2} | 48 × 2 | **0** | `2d808ddc2dd09f14…` |
| 二 | 1 | **{1, 2, 3, 4, 8}** | 48 × 2 | **0** | `2d808ddc2dd09f14…` |

**四次运行（2 build × 2 `block_dim`）的聚合摘要是同一个值**——96 个输出张量逐位相同，
同时覆盖"改动前后"与"跨 `block_dim`"两条 bitwise 承诺。最差相对 L2 与预算见 §8
（两遍完全一样，因为输出逐位相同）。

### 13.4 构建级 CCE 影响面

`ccediff.py --a build/base --b build/cand` 对两份 vendor 树逐 kernel 比较
`project/op_kernel/` 整棵树：

- **`identical`: 14** —— 全部 `kda_prep_decode_*` 依赖 kernel（beta ×2、gate ×8、norm ×4）。
- **`differing`: 2** —— 恰好是 `kda_decode_fp32_kernel` 与 `kda_decode_bf16_kernel`。
- `only_in_a` / `only_in_b` 都是空。

两个 differing kernel 的 `changed_files` 与 §9a 的源码级结论完全对上：
`initialize_state.h`、`recurrent_steps.h`、`scale_fp32.h`（FP32）/
`prepare_bf16.h`、`store_bf16.h`（BF16）和各自的 `*_vec.h`。
**其中前几个只差行尾的 IR op 号**（§9a 剥掉注释后 0 行改动），
真正变的只有 `*_vec.h` 这个驱动段。

## 14. 落到测试里的守卫

调度类改动的危险是**没有任何精度测试会发现它被改回去**——输出逐位相同正是它的特征。
所以 `tests/test_kda_decode_bf16.py` 加三条（都不需要 NPU）：

1. `test_decode_state_tile_keeps_two_slots`：静态 AST，两个入口的 `state` 必须是
   `DBuff`，且槽号必须正好取一次、取的是**单调的 `work`**（不是任何会重置的计数器）。
2. `test_decode_ub_occupancy_matches_the_emitted_cce`：真的调编译器，从发射出来的
   `*_vec.h` 读 `state` 的槽距与槽数，并把 §10 的两个高水位钉成常量，对
   `950.json` 的 UB 容量做上界检查。
3. `test_decode_stays_free_of_cube_work`：发射里 `matmul`/`mmad`/`l1_to_l0`/`Position::L0*`
   必须为 0，守住 KDA-P1 的"decode 零 HF32 暴露"。

**三条都在改动前的 kernel 上实测会失败**（前两条 4 个参数化全红；第三条两边都过，因为
它守的是不变量而不是这次的改动），所以它们是真守卫，不是摆设。

## 15. 模拟器旁证（**不是验收依据**）

`pipesim` 在开工前跑过，用来查无序对与死锁，不用来判性能。一并记在这里只为说明
"改动前后数值行为一致"，`model_cycles` **不构成任何性能结论**（AGENTS.md §6 的验收线
明确要求真机 `PipeUtilization`，不是 `model_cycles`）：

| 每核头数（bd1） | base `model_cycles` | cand `model_cycles` | 无序对 / 死锁 / 事件不平衡 | `o` 相对 L2 |
|--:|--:|--:|---|--:|
| 1 | 7952 | 7954 | 无 / 无 / 无 | 两边同为 2.3748783917199034e-07 |
| 2 | 31748 | 19810 | 无 / 无 / 无 | 两边同为 2.236811553757434e-07 |
| 3 | 47612 | 27742 | 无 / 无 / 无 | 两边同为 2.2554652900907968e-07 |

两点值得记下来：① 相对 L2 两边**到最后一位十进制都相同**，与 §7 的逐位相同一致；
② 每核 1 个头时模拟器给出"没有差别"（7952 vs 7954），而真机在同样条件下给出
1.23 ~ 1.30×（§13.1）——**这正好是"不要相信模拟器的性能数"的一个实例**，
也是 §11 必须做真机对照的原因。

## 16. 复现

远端任务树（git-ignored，机器信息见 `machine_specs.md`）：

```sh
# 一行一个进程；base / cand / pad 三棵源码树只差 kernels/.../step.py 一个文件。
./matrix.sh                                   # 全 block_dim × 3 形状 × 2 build 的采集
./padrows.sh                                  # §11 的归因对照
./repeat.sh decode_t1 16 3                    # 重复采集取区间
./verify.sh 1                                 # §8 的双 oracle 网格（bd1 才覆盖到每核 >=3 个头）
./verify.sh 4
./sandwich.sh 6 sandwich-t1-deep decode_t1 base:28 cand:28 base:16 cand:16
python compare.py out                         # 汇总 + 逐位相同 + 配套约束判定
python busy.py out                            # 绝对忙时分解 + 重复采集区间
python verifysum.py out                       # 网格最差值 + 每核头数覆盖 + 输出摘要
python wallsum.py out ; python wallrounds.py out/sandwich-t1-deep 28
python ccediff.py --a build/base --b build/cand --output out/ccediff/report.json
```

源码级 CCE 影响面（§9a）不需要真机，本机就能跑：

```sh
PYTHONPATH=<ascriptor pin> python ccediff_src.py \
    --base <改动前的 step.py> \
    --cand kernels/projects/a5/kda_fused_recurrent_bf16/kernels/step.py \
    --block-dims 1,4,16,28
```

## 17. 给 PM 的建账建议（本任务不写 `docs/matrix/`）

`ops.json` 的 `a5.kda_fused_recurrent_bf16` 建议记：

- `performance`：`passed`（本文 §3/§4 的真机数），并记**最快配置**而不是只记 bd4 ——
  `decode_t1` 的最快格是 **bd16**（4.862 ~ 4.983 µs），不是契约里最常用的 bd4。
- **pipe 利用率按形状分三档记**，不要合成一个数（AGENTS.md §6 的"一个数字表达不了两条
  链的约束"同理）：`decode_t1` 最快格 `aiv_mte2` 0.461（未达标，差 38.9 点，原因是固定
  搬运量，见 §6）；`decode_t16` `aiv_vec` 0.953（达标）；`decode_t1_b8` 最快格
  `aiv_vec` 0.711（未达标，差 13.9 点）。
- `qualification.vendor_compilation` 从 `untested` 改 `passed`（两个入口 × 5 个
  `block_dim` × 3 棵源码树在真机上全部编译并执行通过）。

`gaps.json` 建议：

- `decode-call-overhead`：设备侧的数再更新一次。KDA-P1 把它从"2.7~4.8 µs/token"改成
  "bd4 19.09 µs"；现在**最快配置是 bd16 的 4.86 ~ 4.98 µs**，而 host 侧固定成本
  一分没动（本轮 wall 池化最小值 43.0 ~ 47.4 µs）——**改完之后 host 侧占比约 91%**，
  这条 gap 的优先级应该相应提高：设备侧已经不是 decode 延迟的主要成分了。
  §13.2 另外给了一条方法论结论：T=1 的 decode 不要用 wall clock 做前后对比。
- 建议新开一条（本文没有动手）：**T=1 decode 的 state 每 token 往 GM 走一轮**，
  最快配置因此搬运 bound、差 38.9 点。处置是跨 step 把 state 留在片上，要改公开 ABI
  （`ascend_fla/ops/kda/fused_recurrent.py` + 契约），**与 A2-15 的写集相交**，
  需要 PM 排期，不是本任务能自行扩的范围。
