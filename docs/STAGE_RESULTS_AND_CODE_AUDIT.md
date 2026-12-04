# 阶段性实证结果汇总与双路独立代码审计报告（Steps 1–5）

> **编制日期**：2026-11-29  
> **审计范围**：`/guisongxia02/pangchao/wangyihan/recommand_systems`（包名 `slate_basket`），覆盖 `src/slate_basket/`、`scripts/01–13`、`prompts/`、`configs/`、`docs/CURRENT_STATE.md` 及 `outputs/tables/` 全部已落盘实证产物。  
> **双路独立只读审计员**：
> - **Gemini Carbon**（`gemini-4-carbon-high`，只读沙箱审计）— 原始报告：`.runtime/audits/gemini_carbon_audit.md`
> - **GPT Astra**（`gpt-6.2-astra`，`high` 推理 / 只读审计）— 原始报告：`.runtime/codex_tasks/audit-gpt-astra/last_message.md`

---

## 0. 执行摘要

1. **实验里程碑（Steps 1–5 全线完成）**：已跑通 Online Retail II 弱复购域全量 15 方法 3-Seed、三数据集 `Qwen2.5-1.5B-Instruct` 完整配置 L5 SFT（`LLM-Cat->Item` 回退率清零至 `0.0%`）、三数据集 `LLM-SID-Gen+CovRL`（F-GRPO）、Instacart 108,963 户 4 卡分片全量 19 方法 Table 5、Instacart 2k / Online Retail II 全量 5 项 Table 10 消融，以及 Section 9 全部 10 项设定 × 136 行 Table 11 稳健性矩阵（10/10 Appendix C.1 PASS）。
2. **代码与协议底层健康度（零数据泄露）**：两位独立审计员**一致确认**全仓不存在测试标签泄露、时序穿越或验证角色混用——严格 `train < val < test`、互斥 `val_role`（`tuning / calibration / selection`）、$O \cap T = \emptyset$、仅训练集统计量与共现矩阵、单一 Stored-Slate 评测、Step 4 分片无重无漏归并、以及 `no_generated_context` 4-token KV 打分的数学合法性均通过核查。
3. **关键审计拦截（按最严口径列为 4 项 P0、4 项 P1、5 项 P2）**：两路审计在投稿前拦下了 **4 项极具破坏力的归因与口径风险**（均在两位审计员报告中独立重现）：
   - **P0-1（最强发现）**：`LLM-Rerank` 的候选列表按 `0.45 个人频次 + 0.30 共购 + 0.25 BCT` 混合召回分降序编号 `1..200` 且未打乱；GPT Astra 对存盘数据重算纯 `Pool-prefix@10` 后证实：**CJ 与 Online Retail II 上直接取候选池前 10 的得分高于运行 1.5B `LLM-Rerank`**（且 91%–93% 的推荐列表与池前 10 完全同序）。
   - **P0-2**：Table 10 `no_generated_context`（IC 2k `+12.77 pp` / OR2 `+2.49 pp`）打分本身 100% 无泄露，但相比基线 `LLM-SID-Gen` 同时改变了 **3 个因素**（移除已生成上下文、精确 4-token 全评分替代逐 token 贪心、以及 `model.generate()` 从本地 `generation_config.json` 继承了 `repetition_penalty=1.1` 而直接 `forward()` 不施加），因此不能单独归因于“暴露偏差”。
   - **P0-3**：旧版 `docs/CURRENT_STATE.md` 第 2.1 节将 Instacart `seed=13` 同种子 19 方法配对表误标为“L0–L4 3-Seed 均值 ± SD”（3-Seed 均值下 `Coverage-Greedy 0.3417 > seed=13 LLM-Rerank 0.3407`）；本轮已同步更正 `CURRENT_STATE.md`。
   - **P0-4**：Table 11 `instacart_uncalibrated_coverage_greedy` 使用了原始 `sigmoid(logit)` 而非跳过 Isotonic、保留池内 `softmax -> 1-(1-q)^m` 映射的概率，一次更换了两个环节；且现有 Brier 分数计算在拟合 Isotonic 的同一 `calibration` 集上（样本内）。

---

## 1. 阶段性实验结果汇总（Steps 1–5 核验口径）

> **口径声明**：下列所有数字均逐行核对自 `outputs/tables/` 对应 CSV/JSON 落盘产物；严格区分 **19 方法同 `seed=13` 配对表** 与 **L0–L4 15 方法 3-Seed（`13, 29, 47`）均值 ± SD**，禁止跨表混排。

### 1.1 Instacart（108,963 测试用户，`half_basket_main`, $N=200, K=10$）

#### 表 A：全量 108,963 户 19 方法同 `seed=13` 配对评测（`table5_phase4_l5_qwen1p5b_full108k_instacart.csv`，Slurm `203871`）

| Level | Method | Recall@10 | CatCov@10 | Repeat-Rec | Explore-Rec | `fallback` | `p50` 延迟 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| L0 | `TIFU-KNN` | **0.3287** (#1) | **0.3569** (#1) | 0.5514 | 0.0020 | — | 3.9 ms | 强复购域第 1 |
| L0 | `GP-TopFreq` | 0.3180 (#2) | 0.3468 (#2) | 0.5383 | 0.0011 | — | 0.1 ms | 纯个人频次第 2 |
| L5 | `LLM-Rerank` (0-shot 1.5B) | 0.3153 (#3) | 0.3407 (#3) | 0.5352 | 0.0030 | 0.014% | 97.1 ms | 受池预排序锚定混淆（见 P0-1），与 CG 差 `0.009 pp` 统计平局 |
| L3 | **`Coverage-Greedy`** | 0.3048 (#8) | **0.3406** (#4) | 0.5163 | 0.0009 | — | 0.4 ms | Recall #8→CatCov #4（**+4 位**），`+0.55 pp` vs BCT |
| L2 | `MMR` (via BCT) | 0.3091 (#5) | 0.3393 (#5) | 0.5240 | 0.0010 | — | 0.8 ms | — |
| L3 | `Pairwise-Greedy` | 0.3038 (#10) | 0.3393 (#6) | 0.5142 | 0.0009 | — | 8.5 ms | Recall #10→CatCov #6（+4 位） |
| L2 | `DPP` (via BCT) | 0.3086 (#6) | 0.3382 (#7) | 0.5231 | 0.0009 | — | 1.9 ms | — |
| L4 | `AR-Static` | 0.3111 (#4) | 0.3377 (#8) | 0.5268 | 0.0018 | — | 0.2 ms | Recall #4→CatCov #8（-4 位） |
| L1 | `BCT` | 0.3080 (#7) | 0.3352 (#9) | 0.5217 | 0.0012 | — | 0.2 ms | 单品强→篮子掉队（-2 位） |
| L4 | `AR-Gen` (greedy) | 0.3047 (#9) | 0.3289 (#10) | 0.5151 | 0.0015 | — | 0.5 ms | 自回归漂移 |
| L4 | `DDBC-H` | 0.2955 (#11) | 0.3223 (#11) | 0.5001 | 0.0004 | — | 0.3 ms | 固定 `M=20` 延迟口径 |
| L4 | `TIGER-Set` | 0.2840 (#12) | 0.3088 (#12) | 0.4787 | 0.0007 | — | 0.4 ms | 4-token SID 生成检索 |
| L3 | `Type-then-Item` | 0.2461 (#14) | 0.2911 (#13) | 0.4166 | 0.0054 | — | 0.8 ms | — |
| L5 | **`LLM-SID-Gen+CovRL`** | **0.2558** (#13) | **0.2848** (#14) | 0.4040 | **0.0166** | **0.0%** | 157.7 ms | 较同底座 SFT **`+5.82 pp` Rec / `+6.51 pp` Cov**（+4 位） |
| L4 | `DMSG-H` | 0.2443 (#15) | 0.2723 (#15) | 0.4080 | 0.0015 | — | 0.2 ms | — |
| L1 | `SASRec` | 0.2139 (#16) | 0.2342 (#16) | 0.3305 | **0.0376** | — | 0.03 ms | — |
| L5 | `LLM-SID-Gen` (1.5B SFT) | 0.1976 (#17) | 0.2197 (#17) | 0.2991 | **0.0245** | **0.0%** | 158.0 ms | 探索率为 BCT 20× |
| L5 | `LLM-Cat->Item` (1.5B) | 0.1684 (#18) | 0.2025 (#18) | 0.2746 | 0.0072 | **0.0%** | 129.5 ms | 清除此前 7B 48% 额外回退后真实值 |
| L0 | `Pop` | 0.0785 (#19) | 0.0873 (#19) | 0.1113 | 0.0336 | — | 0.1 ms | 下界基线 |

#### 表 B：Instacart L0–L4 15 方法 3-Seed（`13, 29, 47`）核心汇总（`multiseed_table5_instacart.csv`）

- 关键均值 ± SD：`TIFU-KNN` `0.3287 / 0.3569`、`GP-TopFreq` `0.3180 / 0.3468`、**`Coverage-Greedy` `0.3060 ± 0.0027 / 0.3417 ± 0.0027`**（Recall #7.0 → CatCov #3.0，**+4.0 位**）、`Pairwise-Greedy` `0.3050 / 0.3402`、`MMR` `0.3101 / 0.3399`、`DPP` `0.3095 / 0.3388`、`AR-Static` `0.3098 / 0.3364`（-3.0 位）、`BCT` `0.3090 ± 0.0025 / 0.3357 ± 0.0025`（-2.3 位）、`AR-Gen` `0.3034 / 0.3277`。
- Study 1–3（3-Seed 15 方法）：`half_basket_main` $\rho = 0.912 \pm 0.014$（去 Pop `0.892`；高热门 `0.832`；`leave_multi_m3 0.983`；`leave_one 1.000`）；Study 3 Panel B（5,000 户 × 256 采样 × 3-Seed）：`AR-Marginal-Coverage - AR-Marginal-TopK = +0.403 ± 0.007 pp`、`AR-Joint-Coverage - AR-Gen = +1.08 ± 0.26 pp`。
- 注：Step 3 `pilot2000`（2,000 户子集）上 `LLM-SID-Gen+CovRL` 相对 `LLM-SID-Gen` 提升为 **`+6.02 pp` Recall / `+6.75 pp` CatCov**；扩展至全量 108,963 户后稳定保持为 **`+5.82 pp` Recall / `+6.51 pp` CatCov**。

---

### 1.2 Online Retail II（弱复购跨领域，2,770 户，4,619 商品，复购占比 41.2%）

- **L0–L4 15 方法 3-Seed（`multiseed_table5_online_retail_ii.csv`）**：
  - `half_basket_main` $\rho = 0.904 \pm 0.029$（去 Pop `0.881`；高热门 `0.848`；`leave_multi_m3 0.989`；`leave_one 1.000`）。
  - `TIFU-KNN` `0.1632 / 0.1888`（#1）、**`Coverage-Greedy` `0.1480 ± 0.0006 / 0.1817 ± 0.0003`**（Recall #7.3 → CatCov **#2.0，+5.3 位**，`+0.63 ± 0.04 pp` CatCov 超 BCT）、`GP-TopFreq` `0.1522 / 0.1807`、`DPP` `0.1516 / 0.1801`、`MMR` `0.1517 / 0.1797`、**`DDBC-H` `0.1509 / 0.1789`** 与 **`AR-Gen` `0.1491 / 0.1781`** 双双超越 `BCT`（`0.1473 / 0.1753`）。
- **19 方法同 `seed=13` 配对（`table5_l5_covrl_stage_qwen1p5b_full_online_retail_ii.csv`，全 L5 `0.0%` fallback）**：
  - **`Pool-prefix@10`（审计补算）**：**`0.1871 / 0.2155`**（直接取冻结池前 10）；`LLM-Rerank` `0.1743 / 0.2014`（`p50 = 149.2 ms`，91.3% 与池前 10 完全同序，实测低于 `Pool-prefix@10`，见 P0-1）。
  - `LLM-SID-Gen` `0.1320 / 0.1524`（`Explore = 0.0741`，BCT 56×）→ **`LLM-SID-Gen+CovRL` `0.1428 / 0.1736`**（**`+1.08 pp` Rec / `+2.11 pp` Cov**，保留 `Explore = 0.0742`）。
  - `LLM-Cat->Item`（`0.0%` 额外回退）：`0.1108 / 0.1517`（`p50 = 212.8 ms`）。

---

### 1.3 The Complete Journey（1,590 家庭 + Section 8 经济价值）

- **L0–L4 15 方法 3-Seed（`multiseed_table5_complete_journey.csv`）**：
  - `TIFU-KNN` `0.1301 / 0.1433`、`Coverage-Greedy` `0.1195 / 0.1345`（+0.17 pp vs BCT）、`Pairwise-Greedy` `0.1179 / 0.1328`、`BCT` `0.1191 / 0.1328`；$\rho = 0.992 \pm 0.005$；Section 8 强制促销槽位 $p=3$ 损失 `1.53–1.79 pp` CatCov（注：正促销槽位场景中 51.8% 全部命中真实店周促销，见 P1-2）。
- **19 方法同 `seed=13` 配对（`table5_l5_covrl_stage_qwen1p5b_full_complete_journey.csv`，`0.0%–0.019%` fallback）**：
  - **`Pool-prefix@10`（审计补算）**：**`0.1285 / 0.1444`**；`LLM-Rerank` `0.1259 / 0.1419`（`p50 = 134.9 ms`，93.2% 与池前 10 完全同序，实测低于 `Pool-prefix@10`，见 P0-1）。
  - `LLM-SID-Gen` `0.0742 / 0.0835` → **`LLM-SID-Gen+CovRL` `0.0853 / 0.0962`**（**`+1.11 pp` Rec / `+1.27 pp` Cov**，保留 `Explore = 0.0216`）。
  - `LLM-Cat->Item`（`0.0%` 额外回退）：`0.0530 / 0.0636`。

---

### 1.4 Table 10 — 五项 L5 机制消融（Instacart 2k `203823` & Online Retail II 全量 `203356`）

| 消融设定 | Instacart 2k (`Rec / Cov`, $\Delta$ Cov vs Full) | Online Retail II (`Rec / Cov`, $\Delta$ Cov vs Full) | 审计校准后的科学解读 |
| :--- | :---: | :---: | :--- |
| **`LLM-SID-Gen` (Full)** | `0.1954 / 0.2157` (`0%` fb) | `0.1320 / 0.1524` (`0%` fb) | 基线（逐 token 贪心 Trie 解码，隐式继承 `repetition_penalty=1.1`） |
| `no_item_text` | `0.1964 / 0.2186` (`+0.28 pp` n.s.) | `0.1294 / 0.1496` (`-0.28 pp` n.s.) | Stage-1 双向对齐后，篮子内文本差异不显著 |
| `no_alignment_stage` | `0.1896 / 0.2117` (`-0.40 pp` n.s.) | **`0.1180 / 0.1371` (`-1.53 pp` 显著)** | 弱复购域全目录 SID 对齐显著有效 |
| **`no_generated_context`** | **`0.3127 / 0.3434` (`+12.77 pp`, CI `[+11.75,+13.85]`)** | **`0.1466 / 0.1773` (`+2.49 pp`, CI `[+1.71,+3.23]`)** | 同权重精确 4-token 前向打分显著优于贪心生成；**但同时移除自回归前缀、逐 token 贪心短视与 `repetition_penalty=1.1`，不能单归因于暴露偏差（见 P0-2）**；对比同子集 `Coverage-Greedy`：IC 2k `0.3434 vs 0.3410`（+0.24 pp）、OR2 `0.1773 < 0.1815` |
| `no_constrained_decoding` | `17.6%` 尝试失败 / `53.1%` 槽位回退 | `45.7%` 尝试失败 / `60.2%` 槽位回退 | 自由解码高分为大量 BCT 回退假象，约束与审计必须配套 |
| `memorization_probe` | 预填充匹配 Recall `0.00275` vs 随机 `0.00237`（均值 0.754 有效槽） | 预填充匹配 Recall `0.00157` vs 随机 `0.00159` | **在该订单号提示下未检出优于等长随机前缀的记忆证据**（措辞避免“彻底排除”，见 P1-3） |

---

### 1.5 Table 11 — Section 9 稳健性矩阵（10 设定 × 136 行，`table11_robustness.csv`，Slurm `204079`）

| 设定 | 样本规模 | `Coverage-Greedy - BCT` CatCov (95% CI) | `AR-Gen - BCT` CatCov (95% CI) | 审计备注 |
| :--- | :---: | :---: | :---: | :--- |
| `instacart_main` | 108,963 户 | `+0.55 pp` `[+0.50, +0.59]` | `-0.62 pp` `[-0.70, -0.55]` | 基准设定（含 L5） |
| `instacart_three_extra_masks` | 108,963 户（326,889 单） | `+0.54 pp` `[+0.50, +0.57]` | `-0.59 pp` `[-0.65, -0.54]` | 无 L5；用户内均值后聚类 Bootstrap |
| `instacart_retriever_no_bct` | 108,963 户 | `+0.56 pp` `[+0.51, +0.60]` | `-0.62 pp` `[-0.69, -0.55]` | 无 L5；关闭检索端 BCT |
| `instacart_pool_500` | 108,963 户 | `+0.55 pp` `[+0.51, +0.60]` | `-0.62 pp` `[-0.69, -0.55]` | 无 L5；重新校准 |
| `instacart_sequential_masking` | 108,963 户 | `+0.29 pp` `[+0.24, +0.34]` | `-0.43 pp` `[-0.50, -0.35]` | 无 L5；前序加购掩码 |
| `instacart_department_categories` | 108,963 户 | **`+1.36 pp` `[+1.29, +1.44]`** | `-0.92 pp` `[-1.00, -0.83]` | 粗粒度类目显著放大增益 |
| `instacart_uncalibrated_coverage_greedy` | 108,963 户 | **`-1.42 pp` `[-1.52, -1.33]`**（vs 校准 CG `-1.97 pp`） | `-0.62 pp` `[-0.70, -0.55]` | **实为 `raw BCT logit sigmoid` 对比（见 P0-4）** |
| `complete_journey_main` | 1,590 户 | `+0.15 pp` `[-0.19, +0.51]` | `-0.25 pp` `[-0.85, +0.34]` | seed=13 |
| `complete_journey_anonymized_names` | 1,590 户 | `+0.15 pp` `[-0.19, +0.51]` | `-0.25 pp` `[-0.85, +0.34]` | `LLM-SID-Gen` 跌 `-2.84 pp` Rec / `-2.96 pp` Cov（衡量推理期替换标题敏感度） |
| `online_retail_ii_recall` | 2,770 户 | `+0.62 pp` `[+0.38, +0.87]` | `+0.18 pp` `[-0.16, +0.51]` | seed=13 |

---

## 2. 双路独立审计总览与交叉对比

| 审计维度 | Gemini Carbon (`gemini-4-carbon-high`) | GPT Astra (`gpt-6.2-astra`) | 双路共识与综合判断 |
| :--- | :--- | :--- | :--- |
| **总体判定** | **Pass with Caveats**（0 P0 / 4 P1 / 4 P2） | **Needs Fix**（4 P0 / 4 P1 / 2 P2） | 两者对“**零测试标签泄露**”达成完全一致；差异在于 GPT Astra 将 4 项严重影响论文因果归因/表注准确性的问题定为 **P0** 并通过存盘数据直接反证。本报告采纳更严苛标准，将这 4 项统一列为 **P0**。 |
| **核心交叉命中（4/4）** | 独立定位：① `LLM-Rerank` 池顺序混淆；② `no_generated_context` 机制归因混杂；③ `uncalibrated_coverage_greedy` 用 `expit(logits)` 替代去 Isotonic；④ `CURRENT_STATE.md` 2.1 节错标 3-Seed + `CovRL` 奖励与正例注入口径。 | 独立定位上述全部 4 项，并**追加两项硬核代码/实证击穿**：① 重算 `Pool-prefix@10` 证实在 CJ/OR2 直接胜过 `LLM-Rerank`（91–93% 同序复制）；② 查出 `generation_config.json:9` 中 `repetition_penalty=1.1` 被 `model.generate()` 继承而直接 `forward()` 不施加。 | **高度交叉印证**：双路独立命中全部核心隐患，无争议。 |
| **各自独有高价值发现** | `DMSG-H`/`DDBC-H` 前缀一致性与 Fig 7 缺失点、`.gitignore` 漏掉 `data/models` 软链与 `.expctl-receipts/`、5 个 1 行占位 `.py` 文件、候选池静默复用首个 seed。 | OR2 全期众数标题与 `TIFU-KNN` val 邻居库边界、CJ `mean_price` 行销售额与 51.8% 真实促销匹配率、预注册 18 方法 / 1,000 次分层 Bootstrap / Holm & TOST 缺口、`BCT`/`SASRec` 构造先于 `fit(seed)`、通用 C.1 未查列表足长、SID 加载未逐项核验 `item→SID`。 | 互补覆盖全面，均纳入下文分级清单与整改路线。 |

---

## 3. 分级问题清单与整改方案

### 3.1 P0 — 影响核心科学归因或表注准确性（投稿前必须处理）

| 编号 | 审计员 | 位置 (`file:line`) | 现象与代码/数据证据 | 对论文结论的影响 | 建议处理 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **P0-1** | **双路一致** | `src/slate_basket/retrieval/pool_builder.py:30,89-115`；`src/slate_basket/models/l5_llm/llm_rerank.py:236-253,277-289` | 候选池按 `0.45 个人频次 + 0.30 共购 + 0.25 BCT` 混合分降序落盘，`LLM-Rerank` 按原顺序编号 `1..200` 未打乱。GPT Astra 按完全相同测试键与 `metrics.py` 重算 **`Pool-prefix@10`**：**CJ** `0.1285 / 0.1444` > `LLM-Rerank` `0.1259 / 0.1419`（**93.2%** 列表完全同序）；**OR2** `0.1871 / 0.2155` > `LLM-Rerank` `0.1743 / 0.2014`（**91.3%** 完全同序）；**Instacart** 抽查前 256 单中 **248 单**完全同序。极低 fallback（`0–0.019%`）不能排除位置抄写。 | 并非测试泄露（有序检索属合法两阶段输入），但**运行零样本 1.5B LLM 相对直接取召回池前 10 实际为负增益**。不能将 #1/#2/#3 名次归因于“零样本 LLM 语义推理超越专用模型”。 | ① **零 GPU 成本必做**：为三数据集主表补算 `Pool-prefix@10` 指标、与 `LLM-Rerank` 的配对差及原序复制率；② **小样本 GPU 对照**：在 OR2 / CJ / IC 2k 补跑 `LLM-Rerank (shuffled pool)`（及反序编号对照）以剥离位置先验；③ 论文将 `LLM-Rerank` 准确定位为“接收混合召回序的 cascade reranker”，撤回零样本语义领先表述。 |
| **P0-2** | **双路一致** | `scripts/12_run_l5_ablations.py:132-203`；`src/slate_basket/models/l5_llm/llm_rerank.py:150-156`；`data/models/Qwen2.5-1.5B-Instruct/generation_config.json:9`；`src/slate_basket/models/l5_llm/llm_sid_gen.py:188-190,257-269` | `no_generated_context` 对全部合法候选做精确 4-token 联合对数似然评分，而基线 `LLM-SID-Gen` 使用 `model.generate(..., do_sample=False, num_beams=1)`。两者同时存在 **3 重差异**：(1) 是否条件于已生成商品前缀（及强制屏蔽 `EOS` 至 $K=10$）；(2) 精确 4-token 序列似然 vs 逐 token 局部贪心（token-greedy myopia）；(3) **`model.generate()` 默认继承 `generation_config.json:9` 中的 `repetition_penalty=1.1`**（惩罚历史/前序已出现 SID token），而直接 `forward()` 评分不施加。此外 IC 2k 上 `0.3434` 仅高于同子集 CG (`0.3410`) `+0.24 pp`（原 CI 参照对象为 Full 而非 CG），OR2 上 `0.1773` 低于 CG (`0.1815`)。 | `+12.77 pp`（IC 2k）/ `+2.49 pp`（OR2）的数值 100% 真实无泄露，但**不能单独归因于“暴露偏差”**，也不能据此宣称 CovRL 修复了暴露偏差。 | ① **文档/论文措辞立改**：改表述为“同权重静态精确 4-token 打分 vs 贪心自回归解码的综合差距（含前缀漂移、逐 token 贪心短视与 `repetition_penalty=1.1`）”；② **可选机制补测**：固定 `repetition_penalty=1.0` 重跑 `LLM-SID-Gen` 推理（无需重训，OR2 / IC 2k 仅需数分钟），并可用同一精确 4-token 评分器比较保留/去除已生成项的净效应，同时补充对 BCT/CG 的配对 CI。 |
| **P0-3** | **双路一致** | `docs/CURRENT_STATE.md:19-43,57,100`；`outputs/tables/instacart/multiseed_table5_instacart.csv:6,9`；`outputs/tables/instacart/table5_phase4_l5_qwen1p5b_full108k_instacart.csv:6,9` | 旧版 `CURRENT_STATE.md` 第 2.1 节声称 L0–L4 为 3-Seed 均值 ± SD，实际表中 15 行（`BCT 0.3080/0.3352`、`CG 0.3048/0.3406`）均取自 `seed=13` 单种子表；3-Seed 真实均值为 `BCT 0.3090/0.3357`、`CG 0.3060/0.3417`（3-Seed CG `0.3417` 高于 `seed=13` `LLM-Rerank 0.3407`，且即使同 `seed=13` 两者仅差 `0.009 pp` 统计平局）。另两处小误差：OR2 `LLM-Rerank p50 = 149.2 ms`（非 140 ms）；IC CovRL `pilot2k` 为 `+6.75 pp`、`full108k` 为 `+6.51 pp`。 | 若照搬文档撰写正文表格会导致表注失真与点估计顺序倒置。 | **本轮已直接修复**：在 `docs/CURRENT_STATE.md` 与本文档中严格分列「19 方法同 `seed=13` 配对表」与「L0–L4 15 方法 3-Seed 均值 ± SD」，并同步修正延迟与 `pilot2k/full108k` 口径。 |
| **P0-4** | **双路一致** | `scripts/13_run_sec9_robustness.py:371-381`；`src/slate_basket/calibration/isotonic.py:11-24,55-81`；`src/slate_basket/models/l3_rerank/coverage_greedy.py:49-57` | `instacart_uncalibrated_coverage_greedy` 使用 `expit(logits)`（直接 Sigmoid，将头部 logit 压到 `0.90–0.999`），而正式臂为 `pool softmax -> 1-(1-q)^m -> Isotonic`，一次更换了两个环节；同时 `isotonic.py:55-81` 在拟合 Isotonic 的同一 `calibration` 集上计算 Brier 与可靠性分箱（样本内），且平台平局时按池顺序破平。 | `-1.97 pp` CatCov 降幅证明“直接把未校准 logit sigmoid 塞入次模覆盖目标会崩溃”，但**不能单独证明“Isotonic 回归本身是必要前提”**；样本内 Brier 亦非独立泛化证据。 | ① 立即将文档与正文口径修正为 `raw BCT logit sigmoid`；② 后续在 `13_run_sec9_robustness.py` 补加一条 **CPU 秒级对照臂**（仅移除 Isotonic、保留同一 `1-(1-q)^m` 概率），并在独立验证角色（`selection`）或测试集报告样本外 Brier 与平局率。 |

---

### 3.2 P1 — 审稿人高概率质疑的方法边界与协议口径风险

| 编号 | 审计员 | 位置 (`file:line`) | 现象与代码证据 | 对结论的影响 | 建议处理 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **P1-1** | **双路一致** | `src/slate_basket/models/l5_llm/llm_covrl.py:49-54,118-134`；`src/slate_basket/evaluation/metrics.py:21-43` | ① CovRL 训练奖励为类目集合交集大小 $\|C(S)\cap C(T)\|$（同类目非目标品也得奖），与 Table 5 商品命中类目覆盖 $\|C(S\cap T)\|/\|C(T)\|$ 不同；② 仅在训练集（`training=True`）构造 rollout 200 项池时先注入本单隐藏目标 `T`（`tuning`/`test` 绝不注入，零验证/测试泄露）。 | 无测试泄露且实证上显著提升测试集 Recall 与 CatCov；但训练动作集可达性高于冻结池，且稿件公式须与代码严格一致。 | 在论文 Section 7.5 / Appendix B 明确写清稠密奖励公式 $R_{\text{cat}}(S,T)=|C(S)\cap C(T)|$ 并披露训练期 rollout 池正例注入；如时间允许，在 OR2 / CJ 上补一组无正例注入的同预算 CovRL 消融。 |
| **P1-2** | GPT Astra | `src/slate_basket/data/datasets.py:177-195,316-345`；`scripts/04_generate_slates.py:216-221`；`src/slate_basket/analysis/economic_value.py:256-266,528-531`；`outputs/tables/complete_journey/economic_value_summary_complete_journey.json:40-48` | 三处细微信息/口径边界：① OR2 在切分前按**全期交易行数众数**为每个 `StockCode` 选定唯一 `Description` 再送入 BGE；② `TIFU-KNN` 测试期邻居库纳入了**所有用户**的 `val` 篮子（跨用户邻居比冻结参数模型多一次验证期更新）；③ CJ `mean_price` 为全期平均**行销售额**（未除 `QUANTITY`）用于 Section 8 Panel A，而 Panel B 用实际目标销售额；另正促销槽位场景仅 **51.8%** 全部匹配真实店周促销。 | 不构成直接测试标签泄露，但“OR2 标题构建零交易信息”、“TIFU 全局日历时序严格隔离”及“Panel A/B 美元口径一致”等强陈述须收敛。 | 论文中如实披露目录级预处理与 51.8% 促销匹配率；后续可补做“仅用训练期标题聚类”敏感性检查、`TIFU-KNN` 冻结训练集邻居库对照，以及 Panel A 改用训练期单价权重。 |
| **P1-3** | GPT Astra | `manuscript/notes/pre_specification.md:6,17-28`；`src/slate_basket/analysis/study1_misalignment.py:236-242,287-295`；`scripts/06_run_studies.py:100-109`；`scripts/12_run_l5_ablations.py:250-264,290-317` | ① 预注册规划 18 方法、2,000 次重采样、族内 Holm 校正与 TOST 等效检验；实际主 Study 1 为 15 方法（L0–L4），分层/等命中分析重采样封顶 1,000 次，Study 3 直接报逐对 percentile CI 未含 Holm/TOST；② `memorization_probe` 仅给 `Order ID`，在 IC 上回填前平均仅产出 **0.754** 个合法槽，与等长随机前缀差值 CI 跨零。 | 不能将未校正区间误称为 Holm/TOST 检验结果；也不能仅凭 0.754 有效槽探针宣称“彻底排除预训练记忆泄露”。 | 正文区分 L0–L4 15 方法与 L5 扩展方法族，按预注册补跑 Holm 校正 / 2,000 次分层 Bootstrap（纯 CPU）；探针结论收敛为“在仅提供订单号提示下，未检出优于等长随机前缀的记忆证据”。 |
| **P1-4** | GPT Astra | `scripts/03_train_models.py:171-189`；`src/slate_basket/models/l1_independent/bct.py:321-329,369-373`；`src/slate_basket/models/l1_independent/sasrec.py:135,194` | `BCT` 与 `SASRec` 在 `scripts/03_train_models.py` 中先实例化模型（此时已按全局 RNG 初始化权重），随后才在 `fit(seed=...)` 中设置随机种子。 | 不影响现有同轮实验的公平性（同一池、同一训练流程），但从空目录仅凭 `seed` 复现时无法逐比特重建初始权重。 | 在 `03_train_models.py` 中于实例化每个模型前独立调用 `seed_everything(seed)`。 |

---

### 3.3 P2 — 工程健壮性、仓库卫生与文档完善项

| 编号 | 审计员 | 位置 (`file:line`) | 现象与建议 |
| :--- | :---: | :--- | :--- |
| **P2-1** | GPT Astra | `src/slate_basket/evaluation/diagnostics.py:44-79` | 通用 Appendix C.1 检查切片 `slate[:k_check]` 时未强制断言 `len(slate) >= k_check`（Step 4/5 脚本已各自另补长度检查）。建议在通用门禁中直接补充足长与测试键完整覆盖断言。 |
| **P2-2** | GPT Astra | `src/slate_basket/models/l5_llm/llm_sid_gen.py:277-295` | Adapter 加载时验证了组件词表与 `sid_token_ids`，未逐项比对 `item_idx -> SID` 完整映射表。建议随 adapter 保存轻量映射表并在加载时核验。 |
| **P2-3** | Gemini Carbon | `src/slate_basket/analysis/study2_structure.py:32,228-232`；`dmsg_h.py:449-475`；`ddbc_h.py:122-139` | `DMSG-H` / `DDBC-H` 实现上已满足 $K \le 20$ 前缀一致，但 `study2_structure.py` 仍将其归为 `JOINT_BUDGET_METHODS` 致 Fig 7 缺失 $K\in\{1,5,10\}$，且 Table 5 中 `DDBC-H` 延迟继承了 $K=20$（偏保守约 2×）。在文档与图表注释中说明固定时域 $M=20$ 口径即可。 |
| **P2-4** | Gemini Carbon | `.gitignore:38-41`；`scripts/verify_repo.py:22-30,147-148`；`scripts/slurm/{01,02}*.sbatch`；5 个 1 行占位 `.py` 文件 | `src/` 下 `.py` **零** `/guisongxia01/` 硬编码（`verify_repo.py` PASS）；但 `data/models` 符号链接与 `.expctl-receipts/` 尚未纳入 `.gitignore`/门禁，两份早期 sbatch 保留 01 盘通知路径，另有 5 个 1 行 docstring 占位脚本（`07_build_figures_tables.py`、`study3_generation.py`、`study3_llm.py`、`robustness.py`、`contamination.py`）。Git 提交前统一清理。 |
| **P2-5** | **双路一致** | `scripts/02_build_candidate_pools.py:82,158`；`scripts/slurm/03_phase2_gpu_pipeline.sbatch:39-45` | `pools_main_N200.parquet` 跨种子复用首次运行的 `bct_seed13`（设计符合共享池原则），但文件名与收据未显式固化 `retriever_bct_seed=13`。建议在元数据中记录并在脚本默认固定检索器种子。 |

---

## 4. 关键高危点专项核查结论（Check A–E）

| 专项检查 | 综合判定 | 核心代码依据与结论 |
| :--- | :---: | :--- |
| **Check A (`LLM-Rerank`)** | **Confounded（P0-1）** | 无测试泄露、非 BCT 回退假象（回退率 `0–0.019%`）；但 `pool_builder.py:89-115` 混合预排序 + `llm_rerank.py:248-252` 原序编号导致严重位置锚定。CJ / OR2 直接取 `Pool-prefix@10` 均高于 `LLM-Rerank`，且 91%–93% 列表完全同序。 |
| **Check B (`LLM-Cat->Item`)** | **Verified（附口径说明）** | `llm_cat_item.py:285-350,437-462` `CategoryTrieLogitsProcessor(enforce_min_k=True)` 强制输出 $K$ 个互异池内类目，三数据集额外回退率真实为 `0.0%`（`hits == covered_categories`）。注意“零回退”指零额外缺口回填，每个预测类目内仍按设计取最高 BCT 分未观测商品。 |
| **Check C (`LLM-SID-Gen`)** | **Verified（附 P2-2 建议）** | Stage-1 双向对齐仅用目录文本与纯文本 SID（IC/CJ/OR2 分别为 `99,376 / 184,030 / 9,238` 例 = 各自目录 2×）；`tie_word_embeddings=true` 确定性子词均值初始化与 PEFT `trainable_token_indices` 存取一致；4-token Trie 严格限池去重（`0.0%` fallback）；早停严格限 `val_role == "tuning"`。 |
| **Check D (`LLM-SID-Gen+CovRL`)** | **Verified（附 P1-1 说明）** | 仅读取 `split == "train"`，按严格前序更新本户历史并从全局热度剔除本户全部训练单；奖励对生成顺序不变；KL 锚定精确恢复初始 SFT LoRA + SID 嵌入快照（非裸底座）；选模严格限 `val_role == "tuning"`。须明示奖励为类目集交集 $\|C(S)\cap C(T)\|$ 及训练期 rollout 池正例注入。 |
| **Check E (`no_generated_context`)** | **评分 Verified / 机制 Confounded（P0-2）** | `12_run_l5_ablations.py:108-203` 完全不读取 `scores`/`order_ids`/`target_items`，`branch_cache` 隔离各候选分叉，4-token 精确对数似然数学 100% 合法无泄露；但与基线对比同时混杂了去自回归前缀、精确整项搜索 vs 逐 token 贪心、以及 `generation_config.json` 中 `repetition_penalty=1.1` 三重因素。 |

---

## 5. 已验证无误的核心模块清单

1. **时序切分、掩码与训练统计隔离**：`splits.py`（严格 `train < val < test`、三 `val_role` 互斥）、`masking.py`（$O \cap T = \emptyset$）、`statistics.py`（仅 `train` 频次/共现，`val` 用 `train`、`test` 用 `train+val`）、`datasets.py`（OR2 退货/非商品码过滤与文本 BGE 聚类）。
2. **候选池构建与统一 Stored-Slate 评估**：先用 `(H, O)` 建池后用 `T` 算上限；`calibration` / `tuning` / `selection` 严格分角色；单一落盘列表计算全部指标；`CatCov@K` 严格按商品级命中类目计算；2,000 次用户聚类配对 Bootstrap 主逻辑无误。
3. **L0–L4 主干与 Study 2 / Study 3 / Section 8**：`03_train_models.py` 时序增量构造样本；`BCT`、`Coverage-Greedy`、`MMR`/`DPP`、`AR-Gen`、`AR-Diagnostics`（共享同一 AR 采样）、`TIGER-Set`、`DMSG-H`、`DDBC-H` 训练与合法池解码逻辑正确；Study 2 仅用训练集矩标准化协变量；Section 8 门店-周促销严格截断至当前周。
4. **Step 4 4 卡分片合并与 Step 5 10 项稳健性流水线**：`11_run_l5_sharded_infer.py` 无重无漏归并 108,963 户并逐方法通过 Appendix C.1；`13_run_sec9_robustness.py` 额外三掩码先户内均值再用户聚类 Bootstrap、`no_bct` / `N=500` 重校准、`department` 同步切换优化与评测类目、CJ 匿名化隔离全部核验无误。

---

## 6. 建议的后续修补优先级（供导师汇报前决策）

1. **立即生效（零 GPU，已完成）**：更正 `docs/CURRENT_STATE.md` 第 2.1 节种子口径表注与微小数值笔误，校准 `LLM-Rerank`、`no_generated_context`、`raw BCT logit sigmoid` 与 `memorization_probe` 的科学表述。
2. **P0 轻量零成本/低成本补强（强烈建议汇报前完成）**：
   - **纯 CPU 秒级**：① 三数据集统一输出 `Pool-prefix@10` 基线与 `LLM-Rerank` 复制率/配对检验；② 在 Table 11 补充“仅移除 Isotonic、保留 `1-(1-q)^m`”对照臂及独立 `selection` 集 Brier；③ 补跑预注册 Holm 校正与 2,000 次分层 Bootstrap。
   - **单卡 GPU 短测（无需重训，约 10–20 分钟）**：① 在 OR2 / CJ / IC 2k 补跑 `LLM-Rerank (shuffled pool)`；② 固定 `repetition_penalty=1.0` 重跑 `LLM-SID-Gen` 推理，彻底拆分 `no_generated_context` 增益中 `repetition_penalty=1.1`、逐 token 贪心与暴露偏差各自的贡献。
3. **P1/P2 工程与投稿前收口**：修复 `03_train_models.py` 构造前设种、通用 C.1 足长检查、`item→SID` 加载校验、`.gitignore` 拦截 `data/models` 软链与 `.expctl-receipts/`，以及按导师意见决定是否补跑“无正例注入 CovRL”与“冻结邻居库 TIFU-KNN”对照。
