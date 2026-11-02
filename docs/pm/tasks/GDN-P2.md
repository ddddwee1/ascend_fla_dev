# GDN-P2 GDN 前向：落地 GDN-P1 已测到但未提交的额外 1.58x（scores/wy 静态分块）

- 波次 / SoC：W0 / a5
- 优先级：P1 · 时限：24h · 依赖：无（GDN-P1 已 done，这是它测到但按写集边界没做的部分）
- 需要：A5 真机（D-PM-34）
- 写集：`kernels/projects/a5/gdn_chunk_fwd_bf16/**`、`ascend_fla/ops/gdn_chunk_fwd.py`
  （**用户已预批准**：如果落地这个改动需要改公开调度层签名，可以改，但必须在 PR 描述和
  board 汇报里显式标出"改了公开签名"，不能悄悄改）、`tests/test_gdn_chunk_fwd_bf16.py`、
  `tests/test_gdn_chunk_fwd.py`、`docs/research/gdn_perf_fwd_p2.md`（新建）

## 这条任务是怎么来的

GDN-P1（已 done，PR #152）在真机上测到 `scores`/`wy` 两个 kernel 的静态分块方案
（分别 1.84x/3.44x，PK-08 已合入的 PGDN 修法同款思路移植过来），但**没有提交**——
生产路径的 FP32 forward 与 BF16 共用同一套 kernel 对象（`gdn_chunk_fwd_bf16/kernels`），
改动必然同时影响两种 dtype，而 GDN-P1 的写集按 D-PM-35"BF16 独立写集"排除了这个目录。
用户已经批准这类"需要改公开语法/签名才能拿到的收益，改了但要显式标出"的处理方式
（2026-11-02 直接给出）。本任务把这个已测到的收益落地、真机验证、合入。

## 目标

1. **先复核 GDN-P1 测到的数字还成立**：真机重测 `scores`/`wy` 静态分块候选（真实形状，
   `docs/matrix/models.json`），确认 1.84x/3.44x 这两个比例在当前 main 上依然站得住
   （GDN-P1 做完之后 main 上可能有别的改动，先核实不是假设）。
2. **落地改动**：把 GDN-P1 研究文档（`docs/research/gdn_perf_fwd.md` §5）里的补丁原文
   应用到 `gdn_chunk_fwd_bf16/kernels/{scores,wy}.py`。**FP32 与 BF16 两条 dtype 路径
   都要验证**（这俩共用同一套 kernel，改一次影响两条路径）：
   - CCE 发射 diff：只命中改动的那个 kernel，其余全部逐字节相同。
   - 公开输出（FP32 与 BF16 各自）与改动前逐位相同 SHA-256（静态分块不改算式）。
   - 双 oracle 精度（FP32 判定）不变。
3. **按 AGENTS.md §6 新的配套约束验收**：改动后的配置耗时**不能比改动前（已测到的最快
   配置）更慢**——这是真机同卡同步三明治测的，不是占用率数字。占用率只是辅助诊断。
4. **FP32 cube matmul 检查 HF32**——`scores`/`wy` 是否有 FP32 操作数的 cube matmul，
   如果有，按 `a5-fp32-cube-matmul-inherits-hf32`（P0）核实暴露、补 `set_hf32(False)`
   （GDN-P1 已确认 GDN 整条链零 cube matmul，这里只是再次确认改动没有引入新的）。

## 范围边界

- 如果发现改动必须动 `ascend_fla/ops/gdn_chunk_fwd.py` 的公开函数签名（比如新增一个
  内部参数），**可以改**——用户已预批准——但 PR 标题/描述与 board 汇报必须显式写明
  "改了公开调度层签名：<具体改了什么>"，不能埋在 diff 里不提。
- 不碰 `reserved_paths`（GDN-2 仓主轨道）。
- 不碰 `ascend_fla/ops/kda/*`（跟本任务无关）。

## 验收

- [ ] 真机复核 GDN-P1 测到的 1.84x/3.44x 在当前 main 上依然成立。
- [ ] 改动落地，FP32 与 BF16 两条路径都验证过（CCE diff + SHA256 + 双 oracle）。
- [ ] 真机同卡同步三明治：新配置不比已知最快配置慢（AGENTS.md §6 配套约束）。
- [ ] 如果改了公开签名，PR/board 显式标出。
- [ ] HF32 核实（无新增暴露）。
