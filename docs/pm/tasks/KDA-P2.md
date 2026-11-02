# KDA-P2 KDA decode：落地 KDA-P1 已设计但未提交的 T=1 双缓冲修法（~2.4x）

- 波次 / SoC：W0 / a5
- 优先级：P1 · 时限：24h · 依赖：无（KDA-P1 诊断出这个修法，但卡在写集边界没做）
- 需要：A5 真机（D-PM-34）
- 写集：`kernels/projects/a5/kda_fused_recurrent_bf16/**`、`tests/test_kda_decode_bf16.py`、
  `docs/research/kda_decode_perf.md`（新建）
  ——**不包含** `ascend_fla/ops/kda/fused_recurrent.py`（A2-15 正在改这个文件做 A2 设备
  透传，写集冲突）。如果落地这个修法发现必须改这个公开调度文件才行，**先停下来问用户**，
  不要直接改 A2-15 的写集范围（这条跟 GDN-P2 的"改了就 highlight"预批准不一样——那边
  没有活跃任务冲突，这边有）。

## 这条任务是怎么来的

KDA-P1（已 done，PR #151，合入中）发现 decode 在 T=1（单 token）时，公开入口实际走的
是 `kda_fused_recurrent_bf16/kernels/step.py`（不是任务名字面意思的 `kda_fused_recurrent`
目录——那个目录在仓库源码里没有调用点），设计了一个双缓冲修法（`state` 双缓冲，
按发射出的 CCE 偏移估算 UB 占用 168.5/256 KiB，预期 ~2.4x 且 `aiv_vec` 占用率能从
T=1 测到的最高 0.356 推到 ~0.95），但没有实现（不在 KDA-P1 或 HF-01 任何写集内）。
用户已批准落地这类收益（2026-11-02），本任务把这个设计落地、真机验证、合入。

## 目标

1. **先确认当前公开路径**：核实 decode T=1 的真实调用链确实是
   `kda_fused_recurrent_bf16/kernels/step.py`（不是 `kda_fused_recurrent`），读源码
   确认，不要假设 KDA-P1 的判断还成立（A2-15 在改相关调度文件，可能已经变了）。
2. **落地双缓冲**：按 KDA-P1 研究文档（`docs/research/kda_perf_decode.md`）里的设计，
   给 `state` 加双缓冲（UB tile 从单槽改双槽），让 GM load 与消费它的 VF 重叠。
3. **验证**（同 KDA-P1 的标准）：
   - CCE 发射 diff：只命中改动的 kernel。
   - 公开输出（o / final_state）与改动前逐位相同 SHA-256（双缓冲不改算式，只改调度）。
   - 双 oracle 精度不变。
   - 真机同卡同步三明治：T=1 新配置耗时不能比改动前更慢（AGENTS.md §6 配套约束）；
     目标是打到 85% 或者如实记录还差多少。
4. **FP32 cube matmul / HF32**——decode 路径 KDA-P1 已确认零暴露，这里只需要确认改动
   没有引入新的 cube matmul（预期不会，这是纯向量/搬运优化）。

## 范围边界

- **不碰 `ascend_fla/ops/kda/fused_recurrent.py`**（A2-15 写集，活跃冲突）。如果验证中
  发现非改不可，停下来向用户报告，不要自己决定扩写集到这个文件。
- 不碰 `reserved_paths`（GDN-2 仓主轨道）。
- 不碰 KDA-P1 自己的写集（`kda_fwd_stable/**`、`kda_bwd_stable/**`——那边还在走合入，
  避免冲突）。

## 验收

- [ ] 核实当前公开路径确实是 `kda_fused_recurrent_bf16/kernels/step.py`。
- [ ] 双缓冲落地，CCE diff + SHA256 + 双 oracle 全部验证。
- [ ] 真机同卡同步三明治：不比改动前慢；达到 85% 与否都要如实报。
- [ ] 没有碰 `ascend_fla/ops/kda/fused_recurrent.py`；如果发现必须碰，已经停下来报告
      而不是自己动手。
