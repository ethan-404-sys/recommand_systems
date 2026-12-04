# recommand_systems 当前状态与阶段路线（唯一真相源）

> **维护方式**：覆盖更新，不追加流水账。活跃目录：`/guisongxia02/pangchao/wangyihan/recommand_systems`。  
> **配套核心文档**：
> - **合并方向总路线图（Stages A–E）**：[NEXT_STAGE_ROADMAP.md](./NEXT_STAGE_ROADMAP.md)
> - **导师组会与合并构想**：[meeting_2026-11-30_summary_and_tasks.md](./meeting_2026-11-30_summary_and_tasks.md)、[merged_rq_and_abstract_draft.md](./merged_rq_and_abstract_draft.md)、[relational_misalignment_proposal.pdf](./relational_misalignment_proposal.pdf)
> - **冻结协议与历史详报**：[protocol.yaml](../configs/protocol.yaml)、[STAGE_RESULTS_AND_CODE_AUDIT.md](./STAGE_RESULTS_AND_CODE_AUDIT.md)、[ARTIFACT_INDEX.json](../manuscript/ARTIFACT_INDEX.json)

---

## 1. 当前主线定位：合并方向（RQ1–RQ5）分阶段实证推进

2026-11-30 导师讨论后，项目由原“购物篮补全（提案 A）”升级为**“生成式推荐中的关系与目标错配（RQ1–RQ5）”**——融合**列表层目标错配（提案 A）**与**编码层替代/互补关系错配（提案 B）**，方法重心转向**经典与前沿 Generative Rec**（`TIGER`、`LETTER`、`ETEGRec`、`DIGER`、`LC-Rec`、`AR-Gen`、`LLM-SID-Gen` 等，以 `SASRec`/`HSTU` 为原子参照，精简传统启发式占比），并增设 **RQ5（免重训骨干的推理/解码期轻量级 Plug-in 修复）**。

### 阶段总进度（Stages A–E）

| 阶段 | 核心目标 | 状态 | 关键交付与门禁 |
| :---: | :--- | :---: | :--- |
| **Frozen Baseline** | 原提案 A 全流程（Steps 1–10B + Part 1 探路与打包） | `[x]` | 三域 18 法全量审计完结（0 P0）；`OR2` / `CJ` 既有结果冻结留作附录与反例资产 |
| **Stage A** | 既有 slates 零重训补算（多目标 NDCG + Bad Case 漏斗 + 新 4 维篮子结构）+ 大规模候选数据集拉取与前置体检 | `[x]` | A1 已全量完结通过盲审；A2 已产出实证体检并**精准拦下不合格数据源**（Stage B/C 准入待决策） |
| **Stage B** | 列表侧新协议（`$N \in \{100,200,500\}$`、$|O|=1,2,3$ 冻结泛化+变长重训双对照）与 RQ5 插件实证（含投机解码 vs Shortlist+验证、位置去偏 1.5B/7B） | `[ ]` | `Instacart` + 通过体检的大规模交易篮；同硬件延迟/接受率/质量实测表 |
| **Stage C** | 编码层关系错配主闭环（Amazon 规格表物理隔离 + `SASRec` / 原版 `TIGER` / `LETTER` + `R6a` 兼容约束 × `CG` 桥接） | `[ ]` | 须先过 Amazon `parent_asin <= 30%`、规格覆盖 `>= 40%`、互补事件 `>= 2,000` 门禁 |
| **Stage D** | 经典 GenRec 扩展（`HSTU`、`LC-Rec`、`ETEGRec`、`DIGER`）与提案 B `R0–R6c` 受控阶梯（A/B/C 三比较、容量/剂量、`PIE@10`） | `[ ]` | 冻结评分器压缩损失 vs 搜索损失 vs 部署比较完整闭环 |
| **Stage E** | `Steam Bundle` 整栏/策划套装外部对照 + 全篇表图资产封版 + `Carbon + Astra` `hygiene` 审计 | `[ ]` | 全套白名单 `ARTIFACT_INDEX.json` 零回归定版 |

---

## 2. 集群环境与资产基线（冻结不动）

- **Python 环境**：`.venv` 指向 `/guisongxia01/pangchao/wangyihan/conda_envs/recommand-systems-env`。
- **外部预训练权重**（`/guisongxia02/pangchao/wangyihan/models/`，已软链至 `data/models/`）：`BAAI/bge-base-en-v1.5`、`Qwen/Qwen2.5-1.5B-Instruct`、`Qwen/Qwen2.5-7B-Instruct`。
- **凭据路径**（仅引用，严禁打印/复制/入库）：Kaggle Bearer Token 位于 `/guisongxia01/pangchao/wangyihan/.config/wangyihan/kaggle/access_token`；HF Token 位于 `/guisongxia01/pangchao/wangyihan/.config/wangyihan/hf_access_token`。
- **Slurm 节点黑名单**（固化于提交脚本 `--exclude`）：`gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48`（CPU 作业按需加排 `gpu25`）。

---

## 3. 已冻结实证基线总表（原提案 A：Steps 1–10B + Part 1，100% 审计通过）

> **复用原则**：以下全部资产已通过四轮独立只读审计（0 P0 阻断）与 Appendix C.1 校验，新阶段**严禁覆盖或破坏**其原始收据与落盘 slates。因导师指出 `OR2`（2,770 户）与 `CJ`（1,590 户）样本量偏小，二者既有全量结果完整保留作**附录稳健性 / 弱复购与促销反例资产**；`Instacart`（108,963 户）保留为大规模高频复购核心交易域。

### 3.1 正式 18/17 法与验证选模基线（`half_basket_main`, $N=200, K=10$, `seed=13`）

| 数据集（测试 / 选择集） | 正式 $\rho_{18}$ / 去 Pop $\rho_{17}$ | Top-3 正式方法 (`CatCov@10`) | `Coverage-Greedy` 跃升（vs `BCT`） | `TIFU-CG` 破局与 Table 7 选模结果 | 角色定位 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Instacart** (`108,963` / `31,941`) | `0.9690` / `0.9632` | `TIFU-KNN 0.3569` > `GP-TopFreq 0.3468` > `LLM-Rerank* 0.3407` | `#7→#4` (`0.3406`, `+0.55 pp`, `p_holm=0.0075`) | **`TIFU-CG 0.3611`**（`+0.42 pp`）刷新 SOTA，**3/3 嵌套池首次翻转 Table 7** | **主交易域（高频复购）** |
| **Online Retail II** (`2,770` / `793`) | `0.9546` / `0.9461` | `LLM-Rerank* 0.2014` > `TIFU-KNN 0.1888` > `CG 0.1815` | `#8→#3` (`0.1815`, `+0.62 pp`, `p_holm=0.0075`) | `TIFU-CG 0.1952`（`+0.64 pp`），`L0–L4` Table 7 翻转（`+0.57 pp`） | **冻结附录 / 弱复购反例**（伪类目，主报 Recall） |
| **Complete Journey** (`1,590` / `403`) | `0.9959` / `0.9951` | `TIFU-KNN 0.1433` > `LLM-Rerank* 0.1419` > `CG 0.1307` | `0.1307 vs 0.1292` (`+0.15 pp`, n.s.) | `TIFU-CG 0.1423` 无翻转；保留 Fig. 12 真实店周促销槽敏感性 | **冻结附录 / 稀疏与促销反例** |

> `*` **`LLM-Rerank` 负增值位置锚定护栏**：三域均 91.3%–95.7% 照抄候选池前 10，均显著劣于免费 `Pool-prefix@10`（IC `-0.59 pp`、CJ `-0.25 pp`、OR2 `-1.41 pp`），打乱/反转池暴跌 `11.8–32.5 pp`（在打乱池上仍照抄 66%–85% 展示前缀，相对打乱前缀无显著净增益）。

### 3.2 已验证机制与 RQ5 插件雏形摘要（可直接承接新方向）

1. **篮子结构与已证伪项（RQ2 衔接）**：`target_concentration` 高度显著驱动局部反转（IC 三对均 `p_holm <= 2.1e-4`）；同命中数（Fig. 5b）上 `CG - BCT` 在 IC 单调扩增（`+0.16` 至 `+3.31 pp`），`AR-Gen - BCT` 全程显著为负。**已证伪**：`cat_share` 倒 U 在三域 `0/18` 失败，Stage A 切换至新 4 维结构框架。
2. **H3 跨槽依赖充分性（RQ3 衔接）**：三域 `AR-Joint-Coverage − AR-Marginal-Coverage` **3/3 通过 $\pm 1\text{ pp}$ Holm-TOST**（IC `-0.02`、OR2 `+0.07`、CJ `+0.12 pp`）；精确 ILP 与贪心遗憾 `< 4e-6`；IC 上 10 步 `AR-Gen` 显著劣于 1 步 `AR-Static`（`-1.14 pp`，非等效）；`AR-noH` 崩塌 `-21.5 pp`（IC）/ `-12.8 pp`（OR2）；硬先类目 `AR-Cat` 在 IC 坍缩至 `0.1480`（76.2% 耗尽回退）。
3. **校准与平局分解（P0-4）**：IC 108k 上 `uncalibrated_m_formula` 贡献 CG 增益的 **83.8%**（`+0.485 pp`）；剥离池序平局后 `calibrated_isotonic (bct_tie)` 仍保留显著净增（`+0.39 pp` Recall / `+0.05 pp` CatCov）。
4. **L5 表征–解码解耦与三域前缀连续谱（Step 7 + Part 1，RQ1/RQ5 衔接）**：
   - 修复隐式 `rep=1.1 → 1.0`（`+1.1~3.7 pp`）+ 精确 4-token KV 评分（`Exact4Tok`）：IC 2k `A→D` 达 `+12.77 pp`（`0.2157 → 0.3434`），OR2 `A→C` 达 `+6.57 pp`（`0.1524 → 0.2181`）；`CovRL (rep=1.0)` 在 OR2 达 `0.2108`（超 CG `+2.93 pp`、TIFU `+2.20 pp`，Explore `0.0841` 为 CG 73×）。
   - 去前缀（`C→D`）跨三域形成单调谱：**强复购 IC `+3.18 pp` > 中等复购 CJ `+0.16 pp` > 弱复购主题篮 OR2 `-4.08 pp`**。
   - **同硬件测速（A800 FP32 `batch=1`, `gpu_sec / 1k orders`）**：无前缀 `Exact4Tok` / `L3×L5` 仅需 `421s`（IC）/ `471s`（OR2）/ `487s`（CJ），比自回归贪心 `LLM-SID-Gen`（`1,948–2,052s`）**快 4.2–4.6×**，保留前缀 `Arm C` 需 `4,203–4,880s`；相对 `TIFU-KNN`（`0.7–3.4s`）仍贵 `125×–680×`。
   - **`L3×L5 (Exact4Tok + CG)` 独立新队列验证（IC `out_of_pilot2k`, `n=2,000`）**：`0.3501 → 0.3556`（`+0.55 pp`），与 `TIFU-KNN`/`TIFU-CG` 统计打平且 **`Explore-Recall` 高 3 倍**（`0.0078 vs 0.0026`）；OR2/CJ 小校准集上未复现净增益。
5. **SID 模态与成本路由（Phase 10A/10B，RQ4 衔接）**：三域任意解码器下 `behavior_only` / `text_behavior` 均未显著超越 `text_only`（融合扩大 Trie 分支并加剧贪心短视，精确 4-token 抹平搜索误差）；OR2 `rep=1.0` 下 4.2%–9.5% 事前特征路由显著击败全量 CG。
6. **稳健性矩阵（Table 11）**：`outputs/tables/table11_guide_complete.csv` 全部 10 设定（含 IC `N=500`、`no_bct`、`three_extra_masks`、`sequential`）164 行全量补齐并 PASS。

---

## 4. Stage A 交付结果与审计结论（2026-12-01 完结）

> **验证与审查状态**：`verify_repo.py` PASS；全仓 `pytest` **`306 passed`**；双路独立只读审查（`Carbon` + `Astra`）及修复后 **`--profile review`（`gpt-6.2-sol · xhigh`）** 复核确认 **0 P0**、冻结基线 35 项资产与三域 20 法旧指标零回归（最大绝对差 `0.00`）、零凭据泄露、零哈希/SHA-256。

### 4.1 Stage A1 — 既有 slates 零重训补算（Slurm Job `207658`, `receipt_version=4`, 全部 `status=ok`）

- **产物目录**：[outputs/tables/stage_a/](../outputs/tables/stage_a)（`ndcg_summary_*.csv`、`ndcg_rank_corr_*.csv`、`ndcg_probes_*.csv`、`bad_case_funnel_*.csv`、`bad_case_rescue_cases_*.csv`、`basket_taxonomy_*.csv`、`stage_a1_receipt.json`）。
- **多目标 `NDCG@10` 与秩相关核心发现**（理想折损分母基于全部隐藏目标前 $\min(K,|T|)$，单目标精确退化为 `hr_and_ndcg_single_item`）：
  - **Instacart（`108,963` 户）**：`Recall–NDCG` $\rho_{18}=0.9773$（去 Pop $\rho_{17}=0.9730$），`Recall–CatCov` $\rho_{18}=0.9690$（$\rho_{17}=0.9632$），而 **`NDCG–CatCov` $\rho_{18}=0.9340$（去 Pop $\rho_{17}=0.9216$）**——位置折损的 `NDCG@10` 与集合覆盖 `CatCov@10` 的排位分歧**比 `Recall@10` 更大**（`Coverage-Greedy` 在 `NDCG@10` 仅排 `#8` [`0.2898`]，在 `CatCov@10` 跃升 `#4` [`0.3406`]、`CoveredCategories@10` 跃升 `#3` [`1.5153`]）。正式方法最高 `NDCG@10` 为 `TIFU-KNN (0.3163)`；`TIFU-CG (isotonic, tifu_tie)` 为 `0.3132`（牺牲 `-0.31 pp` NDCG 换 `+0.40 pp` CatCov）。
  - **Online Retail II（`2,770` 户）**：`Recall–NDCG` $\rho_{18}=0.9773$、`NDCG–CatCov` $\rho_{18}=0.9732$（最高正式 `NDCG@10` 为 `LLM-Rerank* 0.2082` < 免费 `Pool-prefix@10 0.2230`；`TIFU-KNN 0.1917`）。
  - **Complete Journey（`1,590` 户）**：`Recall–NDCG` $\rho_{18}=0.9897$、`NDCG–CatCov` $\rho_{18}=0.9794$（最高正式 `NDCG@10` 为 `TIFU-KNN 0.1470`）。
- **Bad Case 量化漏斗与非循环挽回率**（互斥分桶精确对账总目标/命中/遗漏；挽回率分母严格基于基线入池漏命中）：
  - 检索召回未入池（`not_in_pool`）占总目标比例：IC `29.93%`（`192,501/643,157`）、OR2 `46.75%`、CJ `61.00%`；
  - `LLM-Rerank` 位置抄取率（槽位/整单）：IC `96.31% / 95.68%`、OR2 `91.70% / 91.34%`、CJ `94.30% / 93.21%`；
  - `Coverage-Greedy` 相对 `BCT` 显著压低重复命中类目槽（IC 占命中槽位从 `9.70%` 降至 `5.78%`，订单级 CatCov 净救回 `8.15%` vs 损失 `4.78%`）；`Exact4Tok` 相对贪心 `LLM-SID-Gen` 从基线入池漏命中中实测净救回 `13.95%`（CJ）等非循环比例。
- **新 4 维购物篮结构分析**（严格区分 `ex_ante_observable` 事前线索与 `ex_post_diagnostic` 事后变量，训练集零泄露，按特征/对比分子族 Holm 校正 `family_size ∈ {2..5}`）：
  - 三域分别检出 `1,333`（IC）/ `506`（OR2）/ `270`（CJ）项 `p_holm < 0.05` 显著分层效应；例如 IC 上 `CG − BCT` 的 `CatCov@10` 在大单补货型（`stock_up`, `n=68,792`）达 **`+0.645 pp`**（`p_holm=0.001`），明显大于临时补买型（`fill_in`, `n=40,171`, **`+0.379 pp`**，`p_holm=0.001`）；注：`replenishment_sync_ex_ante` 因 `val` 占 `max_seq - 1` 且严格仅读 `train` 订单，连续高频项步距比 $\ge 2.0$，属零泄露结构特性。

### 4.2 Stage A2 — 多源大规模候选数据集拉取与前置体检（终版，`207629`/`207630`/`207631`/`209642` 全完赛）

> **完整审计报告**：[dataset_audit_20261201.json](../outputs/tables/dataset_audit_20261201.json) · [dataset_audit_summary.csv](../outputs/tables/stage_a/dataset_audit_summary.csv)。注：双审检出并修复了两项 P0（剔除 `"Batteries Required?/Included?"`、布尔值与通用家具/墙面 `"Mounting Type"` 误判；缺少显式子变体 ID 证据时正式 `mixed_parent_gate_passed` 强制置 `null`），并修复 `Fetcher` 请求间 Cookie 污染使 H&M 公开 Parquet 镜像全量下载并过审。

| 数据集 | 部门 / 角色 | 状态 | 规模与核心实测指标 | 准入门禁与结论 |
| :--- | :--- | :---: | :--- | :--- |
| **H&M Fashion** | **Stage B 第二大交易篮主域（探索型穿搭）** | `ok` (`209642`) | 全量 `3,178.8 万`行购买 / `136.2 万`户 / `908.0 万`篮 / `104,547` 商品；合格焦单（$\ge 3$ 单且 $|B|\ge 4$）达 **`199,816` 户**（中位篮长 `5.0`，焦单复购率仅 **`3.21%`**），原生类目/文本/价格覆盖均 **`100.0%`** | **通过 (`True`)** — 完美补齐非杂货、超低复购大规模多件交易篮（与高复购 Instacart `108,963` 户构成双大域主对照） |
| **REES46** | 大交易篮候选 | `ok` | `2019-Oct + Nov` 全量 `1.10 亿`行（`166 万`购买行 / `69.7 万`户 / `140 万`会话），均值仅 `1.18` 件/单；满足 $\ge 3$ 单且焦单 $\ge 4$ 件仅 **`409` 户**（`< 5,000`），原生类目覆盖 `45.95%`（`< 50%`） | **未通过 (`False`)** — 不宜作大交易篮主域 |
| **Steam Bundle** | Stage E 外部策划套装对照 | `ok` | `613` 非空套装 ID（**`609` 去重成员集合**）、`2,787` 商品、中位大小 `3`、`45.7%` 含 $\ge 4$ 件、genre 覆盖 `88.9%`（多标签 `69.2%`）、价格 `100%` | **通过 (`True`)** — 仅作 Stage E 策划套装对照（按成员集合切分防泄露） |
| **Amazon 2018** | `Cell Phones` / `Tools` / `Home & Kitchen`（`Camera` 5-core 1.25 GB UCSD 链路超时，meta 1.2 GB 已落盘） | 3/4 `ok` | 拥有庞大 `also_view`/`also_buy` 关系图（Cell `99.4 万 / 63.9 万`、Tools `284 万 / 348 万`、Home `751 万 / 378 万`），但**自身结构化规格覆盖极低**：Cell `0.1%`、Tools **`14.4%`**（修 P0-1 后从 53.8% 回落）、Home `0.2%`；代理互补事件仅 `0 / 316 / 1` | **单版未通过 (`False`)** — 有关系图但缺结构化规格 |
| **Amazon 2023** | `Camera` / `Cell Phones` / `Tools` / `Home & Kitchen`（全部 4/4 `25 GB` 已落盘并审计） | 4/4 `ok` | **结构化 `details` 规格丰富**：`Cell Phones` **`57.5%`**（128.8 万商品，`spec_gate=True`）、`Camera` **`35.6%`**（25.3 万商品，核心镜头/机身叶类 $\ge 40\%$）、`Tools` **`26.7%`**（147.4 万商品）、`Home` `3.0%`（373.6 万商品，宽松对照）；但**上游 `bought_together` 全空且无 `also_view`**（关系信号与互补门禁均标 `null`），且元数据缺显式子变体 ID（`mixed_parent_gate=null`，描述性混合率 Cell `22.4%` / 证据内 `30.8%`） | **单版关系门禁 `null`** — 有规格但缺关系边 |

### 4.3 Stage B 首批实测交付与当前暂停点（2026-12-03）

> **工程门禁与资源实测**：全仓 `pytest` **`402 passed`**，`verify_repo.py` PASS；Stage B1/B2 与 H&M 管线均完成上卡前盲审与 P0/P1 修复。实测 1.5B GPU 推理作业主机内存峰值仅 **`6.1–6.8 GB`**（后续提交统一按峰值定额：`1.5B 10G`、`7B 16G`、`H&M 预处理 24G`）。当前已按用户指令**全面暂停实验**（0 个在跑或排队作业）。

1. **Stage B1 冻结主实验完赛（Slurm `209648` · `gpu16` · `4h30m` · `MaxRSS 6.76 GB` · `PASS`）** — [metrics.csv](../outputs/tables/stage_b/instacart/seed13_all_both_both_frozen_stage_b1_ic_frozen/metrics.csv) · [paired_contrasts.csv](../outputs/tables/stage_b/instacart/seed13_all_both_both_frozen_stage_b1_ic_frozen/paired_contrasts.csv) · [receipt.json](../outputs/tables/stage_b/instacart/seed13_all_both_both_frozen_stage_b1_ic_frozen/receipt.json)（Instacart `2,000` 单，`N∈{100,200,500}` 独立/嵌套前缀 + `|O|∈{1,2,3}` 自然与共同目标探针）：
   - **候选池扩张悖论（`N: 100 → 500`，可达 `Recall@10` 上限 `+12.16 pp`：`63.28% → 75.44%`）**：树搜索贪心模型在更大 Trie 上**显著退化**——`TIGER-Set` `Recall -1.18 pp`（`p_holm=0.003`）/ `CatCov -1.60 pp`（`p_holm=0.0015`）；`LLM-SID-Gen (rep=1.0)` `Recall -0.99 pp`（`p_holm=0.0015`）/ `CatCov -1.14 pp`（`p_holm=0.0015`）。相反，**精确 4-token 评分完全免疫扩池退化**：`LLM-Exact4Tok`（`-0.12 pp`, n.s.，`Explore` 反升 `0.0076 → 0.0091`）与 `LLM-Exact4Tok + CG`（`+0.17 pp`, n.s.）在 `N=500` 上全程稳定。
   - **严格嵌套已知项探针（`|O|=1 → 2 → 3`，同池同隐藏目标 $T_{\text{common}}=B\setminus O_3$）**：近邻复购基线 `TIFU-KNN`（传入已知项默认权重 `1.0`）未见显著增益（`-0.09 pp`, `p_holm=1.0`；如需严格纯历史负对照须另设 `obs_weight=0` 臂）；而 `LLM-SID-Gen (rep=1.0)` 随已知项增加大幅爬升 **`+1.96 pp Recall` / `+1.99 pp CatCov`**（均 `p_holm=0.0015`，暴露半篮训练模型在 `|O|=1` 上的强 OOD 衰减），`LLM-Exact4Tok` 稳步上升 `+0.46 pp`（`Explore-Recall` 提升 **+55%**，`0.0040 → 0.0062`）。
2. **Stage B2 商品内受限 Beam 完赛（Slurm `209649` · `gpu17` · `2h28m` · `MaxRSS 6.12 GB` · `Appendix C.1 PASS`）** — [summary.csv](../outputs/tables/stage_b/stage_b2_ic_v1_instacart_main_N200_s13_out_of_pilot2k_beam_ap_7jm2y/summary.csv) · [paired_bootstrap.csv](../outputs/tables/stage_b/stage_b2_ic_v1_instacart_main_N200_s13_out_of_pilot2k_beam_ap_7jm2y/paired_bootstrap.csv)（Instacart `out_of_pilot2k` `2,000` 单，A800 FP32 `batch=1`）：
   - **`Constrained beam B=20`** 仅需 **`4` 次前向传播**（`p50 = 235.8 ms`，比贪心 AR `1525.3 ms` **快 6.5×**、比穷举 `Exact4Tok` `428.5 ms` **快 1.8×**），质量与全池 `Exact4Tok` 统计无显著差异（`Recall 0.3144 vs 0.3147, p_holm=0.69`；`CatCov 0.3495 vs 0.3499, p_holm=0.62`）；
   - **`B=50`** 在全部 2,000 单上与 `Exact4Tok` 达到 **0.0000 零误差完全一致**；叠加 `+ CG` 仅增 `0.4 ms` 即推升 `CatCov@10`（`B=20 + CG` `0.3514`、`Exact4Tok + CG` `0.3530`）。
3. **待恢复执行队列（已备妥脚本，当前暂停等待指令）**：
   - Stage B2 剩余三项（Instacart）：`shortlist_routing`（`10G`）、`speculative` 标准投机解码实证（`10G`）、`position_debias` 1.5B/7B（`16G`）；
   - Stage B1 匹配预算 `fixed_mask vs variable_mask` 重训对照；
   - **H&M Fashion（`199,816` 户）** `26_hm_prepare_and_pools.sbatch`（`24G`）预处理、构池与跨大域主对照；
   - **Stage C/D Amazon 跨版本联结（预案）**：按 `asin/parent_asin` 联结 Amazon 2018 关系边与 Amazon 2023 结构化规格并聚焦达标叶类。
