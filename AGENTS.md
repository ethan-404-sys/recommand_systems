# recommand_systems (`slate_basket`) 协作与验证规范

本文件是 `/guisongxia02/pangchao/wangyihan/recommand_systems` 仓库的协作入口，适用于本仓库及其子目录。以下路径均相对于本仓库根目录。

> **核心工程原则（Executable Guardrails > Prose）**：不靠在文档里堆长篇文字提醒来防错；凡是真实发生过、会影响科研结论的错误（数据泄露、指标口径错位、模型坍缩、脏产物入库），优先沉淀为**可执行门禁**（`scripts/verify_repo.py`、`pytest tests/`、`python -m slate_basket.verify`），让错误在进入人工审阅前自动失败。

---

## 1. 单包结构、路径与数据/模型隔离
- **唯一状态入口**：开工前先读 `docs/CURRENT_STATE.md`，将其作为研究进度、实验基线与下一阶段路线的唯一真相源（覆盖更新，不追加流水账）。
- **单一 Python 包（`src/slate_basket/`）**：禁止在 `src/` 下新增第二个顶层包，所有可复用逻辑统一归属 `src/slate_basket/`：
  - `data/`：数据集加载、严格时序切分、三类 Holdout Mask、仅训练集统计量。
  - `retrieval/`：冻结共享候选池（`N=200/500`）及每单理论上限（ceilings）。
  - `calibration/`：仅在独立 `val_role == 'calibration'` 子集拟合的 Isotonic 校准。
  - `models/{l0_frequency,l1_independent,l2_diversity,l3_rerank,l4_generative,l5_llm}/`：6 级 18 方法实现。
  - `evaluation/`：指标定义、Stored-Slate 单一数据源、2000 次用户聚类配对 Bootstrap、Appendix C.1 诊断。
  - `analysis/` & `visualization/`：Study 1–3、经济价值、稳健性分析与论文图表生成。
  - `verify.py`：科研不变式与运行契约门禁（数据零泄露校验 + 产出完整性/合理性门禁 + 一页证据简报）。
- **脚本与目录隔离**：
  - `scripts/`：端到端编号流水线（`00`–`07`）、数据下载与仓库门禁 `verify_repo.py`；禁止把一次性脚本塞进 `src/slate_basket/`。
  - `scripts/slurm/`：所有 Slurm 批处理脚本（日志统一落盘至 `outputs/logs/`）。
  - `data/`：推荐系统全部数据与外部模型专用目录——原始数据放 `data/raw/`，预处理产物放 `data/processed/`，候选池放 `data/pools/`，语义 ID 放 `data/semantic_ids/`，外部预训练模型权重放 `data/models/`（全部 gitignore，仅保留 `.gitkeep` 与小型 `summary.json` / `ceilings_*.json`）。
  - `src/` 代码严禁硬编码 `/guisongxia01/` 绝对路径，统一相对 `PROJECT_ROOT` 或配置/参数解析。
- **Python 环境**：实体位于 `/guisongxia01/pangchao/wangyihan/conda_envs/recommand-systems-env`，仓库根目录 `.venv` 软链接指向该环境。

---

## 2. 三层可执行验证门禁（提交前 / 结项前必过）

1. **静态与卫生门禁（改代码 / 提交 Slurm 前必跑）**：
   ```bash
   .venv/bin/python -B scripts/verify_repo.py
   .venv/bin/pytest -q tests
   ```
   检查单包边界、`.gitignore` 守卫、无大文件/凭据被跟踪、`src/` 无硬编码集群路径、全仓库 AST 语法、核心模块导入，以及指标恒等式 / 零泄露 / 合约单测。
2. **科研协议与运行契约门禁（实验跑完即跑，已接入 Slurm 流水线末尾）**：
   ```bash
   .venv/bin/python -m slate_basket.verify run --dataset <dataset> --pool-tag main_N200 --seed 13
   ```
   自动校验：Appendix C.1 诊断全过（`Recall == 加权 HR`、0 候选池越界、0 观测项泄露、0 重复项、0 前缀单调性违例）、校准 Brier 有限值、主表与摘要文件齐全且用户数对齐、无 `NaN/Inf`、并做实证异常告警（如 `BCT` 弱于 `Pop`、`Calibrated Brier > Raw Brier` 等），输出一页可读证据摘要，避免人工翻十几个文件核对。
3. **非协商科研红线（`configs/protocol.yaml`）**：
   - 验证集 `tuning (40%) / calibration (30%) / selection (30%)` 用户严格互斥：早停与超参调优只能用 `tuning`，Isotonic 校准只能用 `calibration`，Table 7 选模型只能用 `selection`。
   - 所有指标必须严格基于 `outputs/slates/` 落盘的单一 slate 计算，禁止按指标分别生成列表。

---

## 3. Slurm 调度、训评一体、`expctl` 唤醒接力与 Git 卫生
- **禁止在管理节点运行计算任务**：解压、数据预处理、训练、大规模推理、Bootstrap 统计全部通过 Slurm 提交到计算节点（`gre` 分区）。
- **按需申请精简资源**（禁止过量申请，按实测 `MaxRSS` 校准）：
  - 预处理/轻量 CPU：`2 CPU, 16G RAM`（实测 `MaxRSS ≈ 4.5G`）
  - Complete Journey GPU（1,590 户）：`1 GPU, 2 CPU, 12G RAM`（实测 `MaxRSS ≈ 5.0G`）
  - Instacart GPU（108,963 户）：`1 GPU, 4 CPU, 32G RAM`（实测 `MaxRSS ≈ 22.2G`，留 10G 安全余量）
- **训评连续绑定（严禁只训不测）**：正式 GPU 作业必须串联 `训练 → 候选池 → 校准与 Slates → Appendix C.1 诊断 → Study 指标/图表 → verify 门禁`；Smoke test 不保留正式 checkpoint。
- **`expctl` 异步提交 + 原生 `schedule` 定时唤醒（绝不把提交当结束，也绝不让用户手动转告完成）**：
  - 长耗时实验统一通过 `/usr/bin/python3 /persist_data/home/guisongxia/bin/expctl submit`（用 `/usr/bin/python3` 避免 `/guisongxia01` NFS 波动影响控制面）提交，或调用封装脚本 `bash scripts/slurm/submit_phase2_expctl.sh --dataset <ds> --seed <seed>`（Phase 1 为 `submit_rq1_expctl.sh`，默认避开异常节点如 `gpu10`），必须携带：
    - `--workdir /guisongxia02/pangchao/wangyihan/recommand_systems`
    - `--metrics-cmd ".venv/bin/python -m slate_basket.verify run --dataset <ds> --pool-tag main_N200 --seed <seed> --slates-tag phase2"`
    - `--on-success "<具体验收与下一阶段接力指令>"` 与 `--on-fail "<具体排障与修复指令>"`
  - 严禁用 `while/sleep` + `squeue`/`sacct` 阻塞轮询等待；提交拿到 `ticket_id` / `slurm_job_id` 后即刻设好唤醒并结束回合。
  - **双通道自动唤醒分工**：
    - **前台 Antigravity (`agy`) 强制配对原生 `schedule` 定时唤醒**：无论作业是由前台 `--standalone` 提交还是经 `codex-backend` 提交，**只要存在本会话跟进的在跑 Slurm 作业，前台必须在提交后立即调用一次原生 `schedule(DurationSeconds=...)` 单次定时提醒**（按实测耗时 + 余量设置，如 Complete Journey ~13–15 min、Instacart ~3.5–4 h），到期由系统自动唤醒前台验收指标、更新 `CURRENT_STATE.md` 并无缝推进下一阶段（如尚未跑完则补设一次短定时）；**禁止**只给用户留一句「你收到 QQ 通知再告诉我」。
    - **后端 Codex CLI (`codex-backend`) 自动 `[EXPCTL_WAKE]` 接力**：在 **Codex CLI** 或 `codex-backend`（`gpt-6.2-sol`, `high`, `fast`，最多 3 并发）派发的 `--full-access` 任务中，不加 `--standalone` 提交时，`expctl` 会在作业结束时自动发送 `[EXPCTL_WAKE <event_id>]`（交互态走 `codex queue`，离线批处理走 `codex exec resume`）；被唤醒后第一时间运行 `expctl ack <event_id>` 检查退出码、日志尾与 `verify run` 指标，自动完成验收、排障或推进下一阶段。
    - **QQ 邮件通知仅作旁路备份**：`expctl` 在 `--standalone` 与非 standalone 模式下均纳入统一 `expctl status` 面板并支持 QQ 邮件留痕，但主流程推进始终由 `schedule` / `[EXPCTL_WAKE]` 自动驱动。
- **卡壳即停与如实暴露**：同一报错连续 **2 次修复尝试**仍未解决即暂停汇报；严禁添加掩盖问题的兜底补丁或伪造/复用旧缓存替代真实运行。
- **Git 与凭据卫生（硬约束）**：
  - 严禁提交原始数据、`.parquet`、`.npz`、`.pt`、`.ckpt`、`.zip`、模型权重、Slurm 日志或任何凭据；严禁无过滤 `git add .`；严禁 `git push --force`。
  - 严禁打印、复制或提交 Kaggle token、SMTP 授权码、API key 等凭据。
  - 严禁在分析、报告和产物中写哈希或 SHA-256。
  - GitHub 操作使用 `/guisongxia01/pangchao/wangyihan/.local/bin/wangyihan-git`。

---

## 4. 文档卫生与会话结项简报（硬规范）
- **克制更新主文档**：仅在阶段目标、核心基线或路线发生变化时覆盖更新 `docs/CURRENT_STATE.md`；严禁新建 `task_plan.md`、`findings.md`、`progress.md` 等过程账本。
- **每次会话 / 里程碑结束必须输出 ≤ 25 行中文结项简报**，固定包含以下 5 项：
  1. **本轮改动**：改了哪些代码/配置及验证门禁结果（`verify_repo.py` / `pytest` / `verify.py`）。
  2. **实验与指标**：关键指标摘要或已发现的异常（无新实验结果时如实说明）。
  3. **产物与日志路径**：可点击的产物目录与日志位置。
  4. **Slurm 与 Subagent 实际状态**：列出当前运行/排队作业 ID、资源与依赖，及派生 Subagent / Codex 后端任务状态（无则明写「无运行或排队作业」「本阶段无 Subagent / 后端任务」）。
  5. **下一步 / 待你决策事项**：明确需要人工拍板的问题或阻塞项。

---

## 5. 主 Agent 与 Codex 后端 / Subagent 协作
- **前后台物理分权与三级跨家族路由（由 `.agents/hooks/cd_agent_guard.py`、`codex-backend/profiles.env` 与 `/guisongxia02/pangchao/wangyihan/tokrouter_usage.md` 统一约束）**：前台主 Agent（`Neon`）负责全局规划、分支契约（`research-branch-init`）、验收门禁/实证图表与阶段裁决，**禁止直接编辑 `src/`、`scripts/`、`tests/` 代码或 `.sbatch`**；日常后端编码与 `expctl` 实验脚本统一走 `codex-backend` 的 `--profile dev`（`gpt-6.2-sol · high · fast`，全局并发上限 **10**，单目录可写上限 **3**，额度耗尽时切 TokRouter `--tier default` 顶上）；日常代码盲审走 `Neon` + 全新只读 `dispatch_claude_tokrouter.sh --profile review`（TokRouter `claude-opus-5-5 · high` 跨家族盲审 `git diff`，不可用时兜底 `dispatch_codex.sh --profile review`）；按需调研并行调度 `Carbon` + `dispatch_codex.sh --profile astra` + `dispatch_claude_tokrouter.sh --profile survey`（`claude-fable-5 · high`）；定期代码库清淤/合流体检并行调度 `Carbon` + `dispatch_codex.sh --profile astra` + `dispatch_claude_tokrouter.sh --profile review`（`claude-opus-5-5 · high`）。
- **与 `expctl` 闭环联动**：凡涉及长耗时 Slurm 提交，通过 `dispatch_codex.sh --cwd /guisongxia02/pangchao/wangyihan/recommand_systems --full-access` 交由 Codex 后端用 `expctl submit`（或 `scripts/slurm/submit_rq1_expctl.sh`）提交；作业自动绑定该 Codex `session_id`，完成后由 `expctl` 自动 `[EXPCTL_WAKE]` 唤醒 Codex 执行 `expctl ack`、`slate_basket.verify run` 与预设后续步骤，避免“提交即结束”。
- **交卷门禁与打回机制**：Codex 后端交卷前必须自跑 `.venv/bin/python -B scripts/verify_repo.py`、`pytest -q tests` 及任务单指定校验；前台检查 `.runtime/codex_tasks/<task_id>/last_message.md`、`git diff` 与真实门禁输出通过后再向用户汇报，未通过直接 `--resume <session_id>` 打回修复。
- **运行态隔离**：Codex 后端任务日志统一落盘至 `.runtime/codex_tasks/<task_id>/`（已加入 `.gitignore` 并由 `verify_repo.py` 强制禁止入库）。
