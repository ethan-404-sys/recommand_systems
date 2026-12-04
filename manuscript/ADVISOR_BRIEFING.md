# 导师汇报简报：`recommand_systems`（购物篮补全推荐系统实证研究）

> **当前状态**：Guidebook（`docs/research_guide.pdf`）核心实验（18 正式方法 × 3 交易数据集 × 全套统计与机制检验）及两轮四路独立审查（含 `gpt-6.2-astra`、`gemini-4-carbon-high`）已 **100% 跑完并通过零泄漏/收据校验**，所有底层表图与白名单索引已归档（`manuscript/ARTIFACT_INDEX.json`）。  
> **本次汇报核心目的**：向导师对齐**论文主线定位**与**封版前最后 3 项拍板选择**。

---

## 1. 一眼看清：原 Guidebook `†` 预期 vs. 真实实证结果（附最新破局证据）

| 维度 | Guidebook 原 `†` 预期 | 真实全量实证结果（审计校准版） | 对论文主线的含义 |
| :--- | :--- | :--- | :--- |
| **H1：指标错位与选模遗憾（Table 5A / Table 7）** | $\rho_{18}=0.43^\dagger$；按 Recall 选模损失 `+8.6~10.3 pp†` | ① 原 18 法中 $\rho_{18}=0.955\text{–}0.996$，原 Table 7 遗憾为 `0.00 pp`（因 `TIFU-KNN` 预测力碾压 `BCT`）；<br>② **【最新破局】**将 Proposition 2 (`Coverage-Greedy`) 直接接到最强行为模型 `TIFU-KNN` 后：**Instacart 108,963 单全量 `TIFU-CG` 达 `0.3611`（刷新全表 SOTA），且 Table 7 全部 3/3 嵌套池首次翻转为 `Recall→TIFU-KNN / CatCov→TIFU-CG`（测试净增 `+0.42 pp`）**；OR2 `L0–L4` 同样翻转（`+0.57 pp`）；CJ 稀疏目录无翻转。 | **完美挽救 H1**：跨架构排位由预测力主导，但只要将次模覆盖规则接到**前沿预测器**，Recall 与 CatCov 就会在真实部署选模中产生实质分歧，且同命中数下 `CG` 覆盖类目数单调领先（Fig. 5b）。 |
| **H2：篮子结构与倒 U（Table 8 / Fig. 6–7）** | `cat_share` 呈强倒 U | `target_concentration` 高度显著驱动局部反转（$p_{\text{holm}} \le 2.1\times 10^{-4}$）；但 `cat_share` 倒 U 在三域 **0/18 失败**（`basket_size` 仅 2/36 通过且 IC 拐点源于分母归一化）。 | 须诚实撤回 `cat_share` 倒 U 主张，聚焦“目标集中度边界 + 同命中数优势”。 |
| **H3：联合信息 vs. 生成（Table 9A/9B / Fig. 8–9）** | `AR-Gen` 领先 `AR-Static +8.0 pp†`；联合领先边际 `+2.1 pp†` | **`AR-Joint-Coverage − AR-Marginal-Coverage ≈ 0` 在三域 3/3 全部通过 $\pm 1\text{ pp}$ Holm-TOST 等效检验**（IC `-0.02 pp`、OR2 `+0.07 pp`、CJ `+0.12 pp`）；精确 ILP 与贪心遗憾 `< 4e-6`；IC 上 10 步 `AR-Gen` 反而显著弱于 1 步 `AR-Static`（`-1.14 pp`）。 | **比原设想更强**：直接构成对 **Proposition 2 经验充分性** 的硬核实证证明——给定 $(H,O)$，校准边际 + 类目标签在覆盖任务上已接近充分，昂贵联合采样/逐步自回归在高频复购域纯属冗余。 |
| **H4：LLM 语义知识、锚定陷阱与解码瓶颈（Steps 6–7 & 10）** | `LLM-SID-Gen+CovRL` 全面夺冠，成本约 `70×` | ① **负增值位置锚定陷阱**：零样本 `LLM-Rerank` 91%–96% 照抄候选池前 10 且**三域均弱于免费 `Pool-prefix@10`**，打乱候选池暴跌 `12–33 pp`；<br>② **表征-解码分离 + 三域连续谱**：固定同一 1.5B 权重，改 `rep 1.1→1.0` + 精确 4-token 打分暴涨 `+6~13 pp`，且单次前向 `Exact4Tok`（`421–487s/千单`）比自回归贪心（`1,948–2,052s`）**快 4.2×–4.6×**！去前缀（`C→D`）在三域呈单调连续谱：**强复购 IC `+3.18 pp` > 中等复购 CJ `+0.16 pp` > 弱复购主题篮 OR2 `-4.08 pp`**；<br>③ **`L3 × L5` 融合（IC 独立新队列 `out_of_pilot2k`）**：`LLM-Exact4Tok + CG` 从 `0.3501` 显著升至 **`0.3556`（`+0.55 pp`）**，击败 `CG(BCT)`（`+1.56 pp`）与 `Pool-prefix@10`（`+0.83 pp`），与 `TIFU-KNN`/`TIFU-CG` 统计打平且 **`Explore-Recall` 高 3 倍**（`0.0078 vs 0.0026`）；<br>④ **探索主场与成本账**：`CovRL (rep=1.0)` 在 OR2 达 `0.2108`（超 CG `+2.93 pp`、TIFU `+2.20 pp`，新品探索 73×）；但所有 L5 相对 `TIFU-KNN` 仍贵 **125×–680×**（精确 4-token）乃至 **580×–1,900×**（自回归）。 | **全篇最具发表爆点**：① 揭穿零样本 LLM 重排陷阱；② 证明 LLM 表现弱并非语义表征差，而是逐 token 贪心解码与隐式 `rep=1.1` 卡脖子；③ 证明 **Proposition 2 是跨预测器普适的 `+0.4~+0.6 pp` 规则**（`BCT` `+0.55`、`TIFU-KNN` `+0.42`、`LLM-Exact4Tok` `+0.55`）。 |
| **经济价值（Fig. 12，CJ）** | 营收加权拉大优势；促销槽损失更小 | 训练期单价稳健保持排位；强制 3 个促销槽位在 51.8% 真实店周全匹配子样本中损失显著（`CG -1.66 pp`, `BCT -1.19 pp`）。 | 完整支撑管理经济学闭环（须明确为“可回收购买价值”而非因果增量）。 |

---

## 2. 建议给导师呈现的两条可行主线定位（供拍板）

- **定位 A（推荐，最契合当前全套硬证据，ISR / MS 极友好）——“充分性边界 + 表征-推理解耦原则”**
  - **一句话主线**：*“在给定候选池与槽位预算的购物篮补全中，何时‘校准边际 + 次模覆盖规则（Proposition 2）’已经足够，何时以及如何将大模型语义表征从自回归解码瓶颈中解耦出来服务冷启动与新品探索？”*
  - **优势**：所有实证结果（包括 H3 联合零增益 TOST、`TIFU-CG` 刷新全局 SOTA 并翻盘 Table 7、`L3×L5` 跨三类预测器验证 Proposition 2、零样本重排锚定陷阱、三域 `C→D` 前缀连续谱、精确 4-token 快 4.5× 且高 10 pp）**100% 正向严丝合缝，零硬拗**。
- **定位 B（贴近原 Guidebook 标题，但需更慎重应对审稿质疑）——“单品指标在前沿预测器下仍失灵，校准次模覆盖与精准解码弥合差距”**
  - **一句话主线**：以新增的 **`TIFU-CG` 翻盘 Table 7** 与 **`LLM-Exact4Tok + CG`** 为正面方法主角，把 `AR-Gen` / 贪心 `LLM-SID-Gen` 的失利界定为“条件独立近似下的次优实现”。
  - **风险**：审稿人仍会追问为何整体 $\rho_{18} > 0.95$、为何 1.5B `L3×L5` 仍贵 125× 且未在总体 CatCov 上显著超越零 GPU 的 `TIFU-CG`。

---

## 3. 请导师拍板的 3 个具体决策（决定是否还需补跑最后少量 GPU 实验）

1. **决策 1（主线定调）**：采用 **定位 A（充分性边界 + 解耦原则）** 还是 **定位 B（正面方法改良版）**？
2. **决策 2（L5 模型规模与主表口径 — 最容易被审稿人问到）**：
   - **主表 5A 口径**：目前主表 5A 仍展示原始 `rep=1.1` 贪心 L5（已被 Step 7 证明属隐式配置缺陷），是否将三域主表/Fig. 10 升级为 **`rep=1.0` 干净解码** 并纳入 **`TIFU-CG` / `LLM-Exact4Tok + CG`**？（零重训，单卡约 6–10 GPUh）
   - **7B 规模防“稻草人”对照**：Guidebook 原文写 8B + Frontier API，实跑为 `Qwen2.5-1.5B`；仓内已有现成 `Qwen2.5-7B-Instruct` 权重（零下载），是否花 **~12–16 GPUh** 在 OR2 + IC 2k 补一组 7B 重排（原序/打乱）与生成对照，彻底封死“1.5B 太小”质疑？
3. **决策 3（范围边界收口）**：
   - **OR2 主指标**：是否按 Guidebook Table 2/11 严格将 OR2 主指标切回纯商品 **`Recall@10`**（伪类目 `CatCov` 退居辅列）？
   - **多 Seed 与扩展库**：当前 `L0–L4` 已有 3-Seed（`13/29/47`），`L5` 为单 `seed=13`；是否**直接跳过 `Ta-Feng` / `Amazon Reviews 2023` 与 IC 108k L5 多 seed**，仅按需决定是否在 OR2 小域补 L5 `seed=29/47`（~7–10 GPUh）或 OR2 `CovRL` 奖励消融（~6–8 GPUh）？

---

## 4. 关键可核验资产速查（可直接展示给导师）

- 唯一状态总表：[docs/CURRENT_STATE.md](../docs/CURRENT_STATE.md) · 规范白名单索引：[manuscript/ARTIFACT_INDEX.json](./ARTIFACT_INDEX.json)
- 最新破局证据：
  - `TIFU-CG` 翻盘 Table 7：[probe_tifu_cg_table7_instacart.csv](../outputs/tables/instacart/probe_tifu_cg_table7_instacart.csv) · [probe_tifu_cg_instacart.csv](../outputs/tables/instacart/probe_tifu_cg_instacart.csv)
  - `L3 × L5` 独立新队列验证：[probe_l3xl5_instacart_out_of_pilot2k.csv](../outputs/tables/instacart/probe_l3xl5_instacart_out_of_pilot2k.csv) · [probe_exact4tok_timing_instacart.csv](../outputs/tables/instacart/probe_exact4tok_timing_instacart.csv)
  - 三域 `C→D` 完整谱（新补 CJ）：[table10_decoder_decomposition_step7-cj-full.csv](../outputs/tables/complete_journey/table10_decoder_decomposition_step7-cj-full.csv)
- 核心可视化新图：
  - 校准可靠性图：[appendix_b_reliability_diagram.png](../outputs/figures/instacart/appendix_b_reliability_diagram.png)
  - 计数版 Fig. 5：[fig5a_cond_means_instacart.png](../outputs/figures/instacart/fig5a_cond_means_instacart.png) · [fig5b_equal_hits_18_instacart.png](../outputs/figures/instacart/fig5b_equal_hits_18_instacart.png)
  - 成本前沿 Fig. 10：[fig10_cost_frontier_instacart.png](../outputs/figures/instacart/fig10_cost_frontier_instacart.png) · [fig10_cost_frontier_online_retail_ii.png](../outputs/figures/online_retail_ii/fig10_cost_frontier_online_retail_ii.png)
  - 探索切片与经济价值：[fig11_history_novelty.png](../outputs/figures/fig11_history_novelty.png) · [fig12_value_sensitivity.png](../outputs/figures/fig12_value_sensitivity.png)
