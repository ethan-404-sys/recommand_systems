# 合并研究方向（RQ1–RQ5）分阶段实证总路线图（Stages A–E）

> **编制日期**：2026-12-01（替代已 100% 完结的 Steps 6–10 原路线图）  
> **编制依据**：2026-11-30 导师组会纪要（[meeting_2026-11-30_summary_and_tasks.md](./meeting_2026-11-30_summary_and_tasks.md)）、合并五问构想（[merged_rq_and_abstract_draft.md](./merged_rq_and_abstract_draft.md)）、提案 B 方案书（[relational_misalignment_proposal.pdf](./relational_misalignment_proposal.pdf)）及 Carbon + Astra 双路只读调研。  
> **配套状态入口**：[CURRENT_STATE.md](./CURRENT_STATE.md)（一切阶段进度与体检结论的唯一真相源）。

---

## 1. 统一主线、方法重心与数据底座

### 1.1 统一科学问题（RQ1–RQ5）
围绕**“冻结或已部署的生成式推荐模型在零售互补交叉销售与多商品购物篮补全中为何失效、何时最严重、损失来自编码还是解码、语义升级代价边界何在、以及如何用推理/解码期轻量级 Plug-in 低成本修复”**组织五问证据链：
- **RQ1（错配与失败模式诊断）**：编码层测语义 ID 模型相对原子 ID 参照在互补 vs 替代事件上的双重差分超额落差；列表层测同一 slate 上单品指标（Recall、多目标 NDCG）与集合指标（CatCov）的分歧及生成式/LLM 推荐的量化 Bad Case 漏斗。
- **RQ2（商品关系与购物篮结构条件）**：编码层测接口严格度 $1-\pi_k$、硬接口与接口方差占比；列表层测新 4 维购物篮结构（行程类型、跨类共购凝聚度、习惯复购/补货周期同步度、类目内替代度）及已知商品数 $|O|=1,2,3$ 的变化曲线。
- **RQ3（机制归因与信息放置位置）**：编码层严格分离冻结评分器压缩损失（A）、固定生成器搜索损失（B）与重训部署差异（C），比较 `R0–R6c` 放置位置；列表层在固定预测器/预算与多档候选池 $N$ 下分离预测力、解码搜索、上下文前缀与集合选择规则。
- **RQ4（前端语义升级替代性与成本边界）**：评估文本/行为/融合 SID、编码器接口显著性剂量 $R4(r)$、LLM 世界知识对冷启/新品探索的增益，以及同硬件延迟、`PIE@10`、销售额加权覆盖与退货风险代理。
- **RQ5（轻量级即插即用解码修复，Plug-in Solutions）**：不重训骨干模型，系统实证四类解码/推理端插件——① **硬兼容约束解码（`R6a`）+ `rep=1.0` + 合法池 Trie**；② **精确商品评分 / 商品内受限 Beam Search + 校准软次模覆盖（`CG`）**；③ **投机解码（标准保分布 Draft–Verify）vs. 快模型初筛（Shortlist）+ 精确验证的实测延迟/接受率/质量对照**；④ **`LLM-Rerank` 位置去偏（1.5B 与 7B 实测对照）**。

### 1.2 方法重心（经典与前沿 Generative Rec 为主，传统方法精简参照）
- **核心生成式与序列模型**：
  - *原子 ID 参照*：`SASRec`、`HSTU`
  - *经典与前沿语义 ID 生成式推荐*：原版 `TIGER`（T5 + RQ-VAE/RQ-kmeans）、`LETTER`、`ETEGRec`、`DIGER`、`LC-Rec`
  - *列表/集合生成与 LLM 推荐（已有骨干延续）*：`AR-Gen` / `AR-Static`、`TIGER-Set`（明确标注为篮子集合 SID 基线，不冒名原版 TIGER）、`DDBC-H`、`LLM-SID-Gen`（SFT / CovRL）、`LLM-Rerank`
- **精简传统参照基线**：`Pop`、`TIFU-KNN`、`TIFU-CG`、`BCT`、`Coverage-Greedy`、`Pool-prefix@10`（控制复购预测力、底层边际与位置先验，正文精简呈现；原 18 法全表退入附录）。

### 1.3 大规模多域数据底座（替代小样本 OR2/CJ）
> 原 `Online Retail II`（2,770 户）与 `Complete Journey`（1,590 户）已审计完结，完整保留作**附录稳健性与弱复购/促销反例**；正文主实验围绕以下大规模公开数据构建（所有新域必须先通过 Stage A 前置体检门禁）：

| 数据集 | 角色定位 | 拟承载核心任务 | 关键前置体检门禁 |
| :--- | :--- | :--- | :--- |
| **Instacart**（已有） | 主交易篮 1（高频复购杂货，108,963 户） | RQ1–RQ5 列表层全协议、$|O|=1,2,3$、$N$ 扫参、投机解码与插件对照 | 已 100% 通过 |
| **H&M Personalized Fashion**（Kaggle） | 主交易篮 2（低复购时尚穿搭大盘，百万级用户） | 真实同日多件结账篮、原生多级品类+文本+价格，替代小样本弱复购域 | 合格焦单数（$\ge 3$ 篮且焦单 $|B|\ge 4$）、复购率、品类/文本/价格完整率 |
| **REES46 Multi-Category Store**（Kaggle） | 主交易篮 3（多品类综合电商购买会话） | 跨电子/家电/日用多件购买会话，检验跨品类覆盖与长尾泛化 | 多件购买会话规模、合格用户数、原生类目/品牌/价格覆盖率 |
| **Amazon 2018 & 2023**（Camera, Cell Phones, Tools, Home） | 编码层关系与配件集合域（提案 B 主场） | 替代（`also_view`）vs 互补（`also_buy`/`bought_together`）、`R6a` 兼容约束、`R0–R6c` 阶梯与 `R6a × CG` 桥接 | 叶类规格覆盖 $\ge 40\%$、`parent_asin` 混合变体 $\le 30\%$、互补测试事件 $\ge 2,000$；**物理隔离规格评测字段** |
| **Steam Bundle**（UCSD / 公开） | 外部策划套装 / 整栏生成对照域 | 检验多商品策划套装（Bundle/Slate）补全与整栏一致性压力测试 | 独立套装数、去重/按套装划分防泄露检查、多标签 genre 覆盖口径锁定 |

---

## 2. 分阶段执行计划（Stage A → Stage E）

> **跨阶段硬性工程纪律**：① 前台（Neon）仅编辑 `docs/`、调度与验收，**严禁直接修改 `src/`、`scripts/`、`tests/`**；后端编码一律走 `codex-backend`（`--profile dev`），非平凡 diff 走全新只读 `--profile review` 盲审，每阶段收尾启动**双只读子代理代码与结果审查**；② 所有计算、下载解压与大文件统计一律通过 `expctl submit --standalone` 提交至 Slurm 计算节点（排除 `gpu04,gpu06,gpu10,gpu14,gpu15,gpu19,gpu43,gpu48`）并立即配对原生 `schedule` 定时唤醒；③ 严禁在报告与产物中写哈希/SHA-256，严禁打印/入库任何凭据；④ 保持 40/30/30 互斥验证划分、Stored-Slate 单一数据源、2,000 次配对聚类 Bootstrap 与 Holm/TOST 预注册纪律。

### Stage A｜既有 slates 零重训全量补算 + 多源大数据集拉取与前置体检（当前执行）
- **目标**：零浪费榨干已有冻结产物补齐导师点名缺口，并一次性拉齐并体检 4 类新候选大数据集，用真实体检数据锁定 Stage B–E 正式数据名单。
- **核心任务**：
  1. **A1（CPU Slurm，复用既有 `outputs/slates/`）**：
     - `src/slate_basket/evaluation/metrics.py` 新增标准多目标 `ndcg_at_k`（理想折损分母基于全部隐藏目标前 $\min(K,|T|)$，不含入池截断），配套单测验证单目标退化与位置交换敏感性。
     - 新增脚本 `scripts/22_stage_a_recompute_ndcg_funnel_taxonomy.py`（不覆盖既有收据），产出：
       - 三域全量 18 法及探针（`TIFU-CG`、`L3×L5`、Step 7 四臂）增补 `NDCG@10` 汇总表与秩相关（`Recall` / `NDCG` / `CatCov`）对比表；
       - **量化 Bad Case 漏斗归因表**（按最早出错步骤分层计数：目标未入池 → 入池但精确分低 → 精确分高却被贪心漏掉 → 命中但槽位类目重复 → 位置抄取，附各步插件挽回率）；
       - **新 4 维购物篮结构分析表**（行程类型、跨类共购凝聚度、习惯复购/补货周期同步度、类目内替代度；严格区分事前可见特征与事后诊断变量）。
  2. **A2（Slurm 合规下载与自动化体检）**：
     - 新增下载与体检脚本 `scripts/23_stage_a_fetch_and_audit_datasets.py` + Slurm 封装，安全读取 `/guisongxia01/pangchao/wangyihan/.config/wangyihan/kaggle/access_token` 与 `hf_access_token`（严禁输出凭据），将原始数据落盘至 `data/raw/{hm_fashion,rees46,steam_bundle,amazon_2018,amazon_2023}/`；
     - 输出统一结构化审计报告 `outputs/tables/dataset_audit_20261201.json` 及汇总表，逐一报告用户/篮子/商品规模、复购率、类目与文本/价格覆盖率，以及 Amazon 提案 B 各项硬门槛通过状态。
- **算力预算**：纯 CPU（`2–4 CPU, 16–32G RAM`, 1–3 h）；零 GPU 消耗。
- **Go / No-Go 门禁**：`verify_repo.py` + `pytest -q tests` 全绿；既有 Steps 1–10B 冻结收据零回归；双只读子代理审查 0 P0 阻断；至少 1 个大规模交易篮（`H&M` 或 `REES46`）与至少 2 个 Amazon 部门过体检门禁。

### Stage B｜列表侧新协议（$N$ 扫参、$|O|=1,2,3$）与 RQ5 插件实证（含投机解码）
- **目标**：在 `Instacart` + 通过 Stage A 体检的新大规模交易篮（如 `H&M Fashion` / `REES46`）上完成导师点名的列表层稳健性、条件生成与 RQ5 插件实证。
- **核心任务**：
  1. **新大规模交易篮接入**：扩展 `src/slate_basket/data/datasets.py` 接入通过体检的大交易篮（消除脚本中对三域样本量的硬编码），跑通精简核心基线（`Pop`、`TIFU-KNN`、`TIFU-CG`、`BCT`、`Coverage-Greedy`、`AR-Gen`/`AR-Static`、`TIGER-Set`、`LLM-SID-Gen`、`LLM-Rerank`）。
  2. **候选池规模 $N \in \{100, 200, 500\}$ 扫参**：在选定主域与核心生成模型上逐档报告检索上限、Recall/NDCG/CatCov 与实测延迟（外加同冻结排序前缀嵌套对照，剥离“池变大”与“排序变了”的混淆；`LLM-Rerank` 大 $N$ 严格遵守 prompt token 上限并采用分块/初筛对照）。
  3. **递增已知条件 $|O| \in \{1, 2, 3\}$**：在 `masking.py` 新增 `fixed_observed` 模式，每单单次排列生成嵌套 $O_1 \subset O_2 \subset O_3$，同时报告全隐藏目标 $B \setminus O_j$ 与**三档共同隐藏目标固定池探针**；对 `TIGER-Set` / `LLM-SID-Gen` 同时评估**冻结 50% 权重零样本泛化**与**变长掩码重训对照**。
  4. **RQ5 列表侧插件同硬件实证**：
     - `rep=1.0` + `Exact4Tok` / **商品内受限 Beam Search（$B \in \{10, 20, 50\}$，面向大 $N$ 与全库扩展）** + 校准软次模 `Coverage-Greedy`；
     - **投机解码实证实验**：同硬件（A800 FP32 `batch=1`）对比 ① 原自回归 `LLM-SID-Gen`、② 标准保分布投机解码（小草稿模型 / 浅层提议 + 1.5B 验证，报真实 token 接受率、p50/p95 延迟与指标一致性）、③ 快模型 Shortlist（`TIFU`/`BCT` Top-$M \in \{30,50\}$）+ `Exact4Tok + CG` 验证、④ 事前特征选择性路由；
     - **`LLM-Rerank` 位置去偏闸门测试**：在 `1.5B` 与仓内现成 `Qwen2.5-7B-Instruct` 上以小队列测平衡轮换/分块淘汰去偏，严格以免费 `Pool-prefix@10` 为及格线。
- **算力预算**：单卡 A800 约 80–160 GPUh（分批 via `expctl`）。
- **Go / No-Go 门禁**：Appendix C.1 全绿；所有同硬件延迟比较严格同精度同 batch；任何插件未击败对应免费/便宜基线时如实报告边界，绝不加启发式兜底。

### Stage C｜编码层关系错配主闭环与 `R6a × CG` 桥接（Amazon 核心域）
- **目标**：补齐提案 B 基础设施，在通过 Stage A 体检的 Amazon 核心部门（优先 `Camera & Photo`、`Cell Phones & Accessories`）建立无泄露编码层主闭环并验证双插件桥接。
- **核心任务**：
  1. **防泄露数据管线与兼容真值构建**：构建独立的 Amazon 关系/序列数据加载器与结构化规格兼容评测模块（**修复 `semantic_ids.py` 自动拼列隐患**，强制模型白名单仅含标题/要点/描述，评测规格字段物理隔离；输出 `parent_asin` 剔除明细与 `Unknown@10` 独立列）。
  2. **核心经典 GenRec 首批上齐**：实现并按原论文调参 **`SASRec`（原子参照）**、**原版 `TIGER`（T5 + RQ-VAE / RQ-kmeans）** 与 **`LETTER`（协同正则可学习 SID）**，在原生“下一件商品”任务上按替代/互补/严格互补事件计算双重差分超额落差（H1a）。
  3. **RQ5 编码+列表双插件桥接主表**：在同一 Amazon 锚商品配件池上固定同一套冻结分数，对比 **Top-K / 仅 `R6a` 兼容掩码 / 仅覆盖 / `R6a + 覆盖`** 四宫格（报 `NDCG@10`、`Incompat@10`、`Unknown@10`、`Fill@10`、覆盖配件类目数、替代侧损益与 p95 延迟）。
- **算力预算**：单卡 A800 约 100–160 GPUh。
- **Go / No-Go 门禁**：恒等量化器下 $Q^{\text{frz}} == C$；嵌套残差重建误差单调不增；字段标签 vs 文本抽取标签一致性报告齐全；`R6a` 必须同时比 `R0` 降不兼容且不靠空槽（`Fill@10` 不降）与不伤替代清单。

### Stage D｜经典 GenRec 完整扩展与提案 B `R0–R6c` 受控机制阶梯
- **目标**：滚动补全全部 7 个跨方法模型与提案 B 三项研究（压缩/搜索/部署拆解、严格度与显著性剂量、经济价值 `PIE@10` 与评论退货代理）。
- **核心任务**：
  1. **跨方法扩展**：依次补齐 **`HSTU`（原子 ID 大规模生成参照）**、**`LC-Rec`（LLM 语义 ID）**、**`ETEGRec`**、**`DIGER`**（优先核验官方代码，自实现须注明并过验证集复现检查），并全量叠加 `R6a` 插件。
  2. **单一 T5-small 骨干受控阶梯（`R0–R6c`）**：
     - 比较 A（冻结双塔评分器压缩损失 $C - Q^{\text{frz}}$ 与 $\Delta$）、比较 B（精确打分 $G^{\text{exact}}$ vs 束搜索 $G$）、比较 C（3-seed 部署比较）；
     - 真实目录双操作：容量扫描（$L \in \{2,3,4\}, K \in \{64..1024\}$）与显著性剂量 $R4(r), r \in \{0,1,2,4\}$（同步报组间方差占比与线性探针 $R^2$）；
     - 扩展复制到 `Tools & Home Improvement`（严格复制）与 `Home & Kitchen`（宽松对照），计算 `PIE@10` 与评论“不兼容/装不上”代理相关性，执行全部 12 项稳健性检验（含 Amazon 2023 时间复制与全局时间切分）。
- **算力预算**：多卡并行约 250–400 GPUh（按部门与模型分片提交，每完一档即归档验收）。
- **Go / No-Go 门禁**：严格按提案 B §9 预设决策规则（1 个 NDCG 点 TOST 等价带 + Holm 校正）定性结论，不删减任何槽位或配置。

### Stage E｜`Steam Bundle` 整栏/套装外部对照与全篇封版审计
- **目标**：完成策划套装/整栏生成的外部压力测试，整合全篇表图资产并通过最高级别清淤与零回归审计。
- **核心任务**：
  1. **Steam Bundle 整栏/套装对照**：严格按**独立套装 / 发行商系列隔离划分**（禁止同套装跨训练测试泄露），锁定多标签 genre 覆盖口径，评估经典生成式推荐与 RQ5 覆盖插件在策划套装补全上的泛化表现与边界。
  2. **全篇统一资产打包与 `Carbon + Astra` `hygiene` 审计**：更新 `manuscript/ARTIFACT_INDEX.json`、生成最终合并版图表包，运行 `research-audit-routing` Mode 3（`hygiene`：默认配置零回归、Slop 清淤、协议口径核对、高频返工项固化入 `verify_repo.py`）。
- **算力预算**：CPU + 单卡 GPU 约 20–40 GPUh。
- **Go / No-Go 门禁**：`verify_repo.py`、`pytest -q tests`、`slate_basket.verify run` 全绿；`Carbon + Astra` 双路 `hygiene` 审查 `PASS`（0 P0 阻断）。
