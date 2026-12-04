# 项目与对话上下文记忆 (CONTEXT_MEMORY)

> [!NOTE]
> 本文档由 `context-memory-manager` 技能维护，持久化记录清华大学自动化系硕士学位论文《短时姿态观测下的非结构化道路行人动作与轨迹联合预测》（彭嘉钰，导师姚丹亚教授）的核心进展、架构决策与诚实边界（控制在 1,000~2,000 tokens）。

---

## 1. 核心目标与当前闭环状态 (Objective & Status)
- **项目定位**: 严格对标《彭嘉钰答辩.pptx》Slide 01–20，面向无标线混行场景，在因果短时历史（主设定 10 Hz 五帧 $0.4\text{ s}$，扩展 $T\in\{2,5,8,10,20\}$）与可变质量 2D/3D 姿态下，联合预测未来 $3.0\text{ s}$（`JRDB` $2.8\text{ s}$、`JTA` $4.8\text{ s}$）$K=6$ 多模态地面轨迹与五类可观测动态动作（`Start, Stop, Turn-Left, Turn-Right, Maintain`）。
- **当前状态**: 已完成 **Waves 1–44** 全部受控实验、独立审计纠偏与四篇文献机制闭环（含 86 份云端双层 SHA-256 归档、Waves 40–41 同版本主表与留出录像起步审计、以及 Waves 42–44 对标 `TNT / Kalantarov / Wang & Tian / Kooij` 的原主模型保留对账、`PoseLR` 单因素与端到端 $O(2)$ 镜像核验、无泄漏 25 次噪声对照、平面踝代理缺姿与未越阈拆分、评分器漏洞修复、双人盲化 `JRDB-24` 标注套件及真车混行两处勘误更正），同步更新 300-DPI `fig24–fig25`、双语论文（`IEEE_TITS` 摘要 `243<=250` 词）、双套 Overleaf 即传包与 20 页结题答辩 PPTX。

---

## 2. 用户偏好与全局红线 (User Constraints & Preferences)
- **算力、本地清理与网络红线**: 完成后清理本地临时文件，不在本地残留大文件；公开仓 `pjyyyds/Unstructured-ShortPose-Pred`（`main`）**严禁上传** `.npz/.pt/.mp4` 或逐人/逐事件 ID（`video_id/ped_id`）；完整交接包归档于私有仓 `ShortPose-Project-Handover-Private` 并保持 `交接文件校验.sha256` 全量一致；严禁触碰 CatBox/TUN/代理设置。
- **科学诚信准则**: 主报同口径 `Top-1` 对 `Top-1`；严格区分同权重开关与独立训练方案；自动三维骨架平面位移代理不得宣称为真实垂直离地抬脚；分裂共形严禁校准后重训。

---

## 3. 核心验证结论总览 (Verified Findings Across Waves 1–44)
- [x] **研究内容一~三主干基座（Waves 1–25）**:
  - 结构单调门控 `M1_mono_q` 修复无约束门控负相关至 `+0.7301 / +0.6691`（确立 `bbox_h>=50 px & q1>=0.75` 可用边界）；`20 m` 折线穿线率 `2.36%`（`M2a +1.58 cm`，情形 C）；因果冲突门控 `U_M2b_mono_conflict` 达 `0.4510 / 1.0097 m`（`DUT/IMPTC` 零样本五轴摆动 `0.0 m`）；解耦重排 `U_M3_decoupled_platt_rerank` 达 `0.4505 m`（宏 AP `0.4051`），`S6_Full_CondMedoid` 达 **`0.4382 / 0.9778 m`**（T4 `0.4364 m`）；零重训分裂共形覆盖 `PINNS 90.60%/94.94%`、`JRDB 72` 对 `88.89%/94.20%`、`DUT 89.76%/95.50%`、`IMPTC 89.51%/94.21%`；原视频复核确证 `PINNS` `118/449` 实体遮挡初现与 `74` 个 `<0.5m` 核心窗（仅 `1` 次起步）。
- [x] **双口径初现、独立盲测、固定预测器门控与审计校准（Waves 26–39）**:
  - **地面与留出 `JRDB`（`a00c2bc0...`）**: `UD-SCPA` 在两站 `61` 转向窗姿态降 **`−0.92 / −0.76 cm`**；`JRDB` 3 段留出（`1,124` 窗）`EKR6_Full` 达 **`0.2396 / 0.4575 m`**（无邻 `47` 转向姿态降 `−1.40 cm`，零神经 `VN-RIMM` `76` 窗 `0.3507 m`）；固定预测器 `FootTurn` 压低站立漂移（`9.55->9.21 cm`、`2.09->1.96 cm`）；`RIMM-SCPA`（`#85`）在 `PINNS 118` 达 **`0.5210 m`**（`−4.79 cm` vs `CV`），`55` 转向 `0.9852 m`（Wave 29 `PCR6` 已达 **`0.9720 m`**；`−1.56 cm` 系两独立训练方案差），`5 cm` 抖动 `1.5981->1.3674 m`。
  - **车载 `JAAD 2.0` 与盲测 `PIE set03`**: `JAAD` `24D OccAware` 停步检出 **`6/10`（$p=0.03125$）** vs 严格可见早报 **`3/10`（$p=0.25$）**；盲测 `PIE` 首报 GPU 锁定 `Cross 11/60 [0.36%]`（事件 $p=0.0225/0.00635$、录像 $p_{\text{vid}}=0.375/0.188$）、CPU `Stop 8/82`（$p=0.03125$）；`J38`（`#86`，`bbox-H`）`PIE` 含姿态 `0.3050` vs 同权重关姿态 **`0.2999`**（开姿态 `+0.00620`），`JAAD 867` 正向收益（**`0.4164`** vs `0.4234`）。`T4 B=12`: `PCR6 8.83/9.83 ms`、`SPRT 1.51 ms`。
- [x] **同版本主表、同轮经验贝叶斯权衡与既有留出录像起步审计（Waves 40–41）**:
  - **单一固定版本主表（`RIMM_SCPA_Top1_CondMedoid`）**: `PINNS` 全集 **`0.4455 / 0.9885 m`**、`118` 初现 **`0.5210 m`**（同权重开姿态 `+2.32 mm`）、`55` 转向 `0.9867 m`、真车 `Car TTC<=4s`（`n=99`）**`0.5605`** vs `0.6412 m`（`644` 窗为综合邻体分 `0.5586 m`）、留出 `JRDB` `0.2408 m`；`PINNS 74` 四站输 `+1.07 cm`。同轮 `EB_DualCV_Top1` 将 `PINNS 74` 收至 `0.3672 m`（高 `CV +0.73 cm`）、留出 `JRDB` 至 `0.2397 m`（权重 `0.528/0.744/0.798`），`Turn-55` 回退 `+3.54 mm`；既有 `3` 段留出 `JRDB`（`2` 同地点分段+`1` 独立点 `gates`）代理组 `0/3`（`[0.0%, 70.8%]`）、自然组 `8/24`（`<=45°` `3/24`）持平，误报 `78->67/742`。
- [x] **原主模型保留对账、`PoseLR` 单因素与端到端 $O(2)$ 核验、起步盲评套件及真车混行勘误（Waves 42–44）**:
  - **保留原主模型 `Primary_Top1` 与 `TNT` / `PoseLR` 拆解（Zhao 2021）**: 后验上界（仅诊断）显示内部六槽空间远超加匀速（`Core-74` `0.3706->0.2893->0.2814 m`，`Turn-55`［美 `51`、日 `4`］`0.9867->0.6512 m`）；`TNT_Parity7_Anchored_PoseLR` 虽优于旧版 `TNT_Legacy6`（`Turn-55` `1.0359->1.0180 m`，`−1.79 cm`；`Core-74` `0.3723->0.3683 m`，匀速坍缩 `0.0%`），**但不足以替换原主模型**——全集 `1,482` 窗高 **`+2.89 mm`**（`[+0.24, +4.17] mm`）、`Turn-55` 高 `+3.13 cm`（跨零）、`Core-74` 仍高匀速 `+0.84 cm`，且**`JRDB Turn-47` 的 `0.8617 m` 系 `100%` 保留原主模型安全回退**。固定纯速度轴与动作概率差（`1.0267 m`）后五帧身体姿态单独贡献 `−0.14 / −0.80 cm`（带裕度 `[−1.13, −0.03] cm`）；绑定对称 Platt 与转向槽截距（`SymO2`）消除独立拟合带来的 `2.38 mm`（最大 `0.7980 m`）偏差，端到端镜像误差精确 **`0.0 m`**。
  - **分部位轨迹与越阈前起步消融（Kalantarov 2018）**: 同权重仅开上半身在 `PINNS` 全集降 **`−1.82 mm`**，但在 **`Core-74` 四站反多 `+2.47 mm`（`[+1.28, +3.89] mm`）**；`Turn-55` 的 `−2.11 cm` 来自独立训练方案差（同权重 `−0.01 mm`）。相对 `t_speed`（非核实抬脚）的 `PINNS-192` 起步报警中 `Motion+Upper` 为 **`6/91` @ `4/101` FP**（`2/91` `<=45°`）；删掉 `3` 维下肢时间差分通道重训定阈使命中 `1/91->5/91`（`4/101` FP），折内方差 `25` 次独立高斯噪声命中横跨 `0–9/91`（均 `3.00`、中位 `2`），真实膝踝抖动掩盖列为待验证假设。
  - **平面踝代理缺姿拆分、`JRDB-24` 盲评套件与真车混行勘误（Wang & Tian 2025; Kooij 2019）**: `>=8 cm` 三维平面踝代理（**非离地**）双侧不截断搜索在源域 `train10` 为 **`2,333.3 ms`**（`30/73` 可测、`43` 缺三维姿、`0` 未达 `8 cm`）、留出 `JRDB-766` 为 **`1,666.7 ms`**（`7/24` 可测、`17` 缺三维姿、`0` 未达 `8 cm`；`8/24` 早报中 `3` 已达 `>=8 cm`、`5` 缺姿）；修复 `t_prep<=0` 缺 `t_step` 归入 `prep_seen_step_missing_indeterminate`，发布双人盲化 `JRDB-24`（`J01..J24`）套件（密封映射仅存私库，`independent_human_annotations_collected=False`）。`Car TTC<=4s`（`n=99`）`+AllNeighbors`（`0.5644/1.2455 m`）较 `MotionOnly`（`0.5756 m`）降 **`−1.12/−3.27 cm`**，较 `+VehicleOnly`（`0.5758 m`）差 `−1.14 cm`（`[−2.36, +0.06] cm` 跨零）；**肩髋可见组（`n=63`）** `+VehicleOnly` 为 **`0.4347 / 0.9784 m`**，2D 对车朝向在 `+VehicleOnly`（`+0.04/−0.09 cm`）与 `+AllNeighbors`（`+0.14/+0.40 cm`）均跨零。

---

## 4. 核心资产索引与最近交互 (Core Index & Recent History)
- `src/models/{rimm_ah_scpa,empirical_bayes_residual_gate,tnt_candidate_scorer,cephalocaudal_and_car_gaze,multi_anchor_onset_benchmark}.py`: 主干、经验贝叶斯收缩、`TNT` 同池/对称 `SymO2` 评分器、单因素 `PoseLR`/邻体拆分与双侧多锚点及 `JRDB-24` 盲评评分器。
- `scripts/run_wave42_{tnt_bodyparts_and_kooij_5seed,start_bodyparts_and_multianchor}.py` + `scripts/run_wave43_parity_scorer_vehsplit_and_proxy_audit.py` + `scripts/run_wave44_audit_closure_and_jrdb24_kit.py`: Waves 42–44 五种子评测与审计闭环脚本。
- `paper/{IEEE_TITS_ShortPose_Manuscript.md,ShortPose_Unstructured_Pedestrian_Paper.md}` + `paper/{ieee_tits_latex,thuthesis_latex}/main.tex` + `scripts/build_defense_final_pptx.py`: 双语手稿、Overleaf 源码包与 20 页 PPTX。
- **最近交互**: `Turn 20` 完成 Wave 43（`0ec3913`）；`Turn 21` 完成 Wave 44 审计闭环（保留原主模型对账、单因素 `PoseLR` 与 `SymO2` `0.0 m` 镜像、25 次无泄漏噪声对照、踝代理缺姿与未越阈拆分、人工评分器修复、`JRDB-24` 双人盲评套件、真车混行两处勘误更正及零编辑全量单测）。
