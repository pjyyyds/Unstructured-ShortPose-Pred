# 项目与对话上下文记忆 (CONTEXT_MEMORY)

> [!NOTE]
> 本文档由 `context-memory-manager` 技能维护，持久化记录清华大学自动化系硕士学位论文《短时姿态观测下的非结构化道路行人动作与轨迹联合预测》（彭嘉钰，导师姚丹亚教授）的核心进展、架构决策与诚实边界（控制在 1,000~2,000 tokens）。

---

## 1. 核心目标与当前闭环状态 (Objective & Status)
- **项目定位**: 严格对标《彭嘉钰答辩.pptx》Slide 01–20，面向无标线混行场景，在因果短时历史（主设定 10 Hz 五帧 $0.4\text{ s}$，扩展 $T\in\{2,5,8,10,20\}$）与可变质量 2D/3D 姿态下，联合预测未来 $3.0\text{ s}$（`JRDB` $2.8\text{ s}$、`JTA` $4.8\text{ s}$）$K=6$ 多模态地面轨迹与五类可观测动态动作（`Start, Stop, Turn-Left, Turn-Right, Maintain`）。
- **当前状态**: 已完成 **Waves 1–42** 全部受控实验、独立审计纠偏与四篇文献机制深挖（含 86 份云端双层 SHA-256 归档、Waves 40–41 同版本地面主表与既有留出录像起步审计、以及 Wave 42 对标 `TNT / Kalantarov / Wang & Tian / Kooij` 的候选拆解、头肩躯干分层消融、三维多锚点起步基准与人车注视消融），同步更新 300-DPI `fig24–fig25`、双语论文（`IEEE_TITS` 摘要 `243<=250` 词）、双套 Overleaf 即传包与 20 页结题答辩 PPTX。

---

## 2. 用户偏好与全局红线 (User Constraints & Preferences)
- **算力、本地清理与网络红线**: 完成后清理本地临时文件，不在本地残留大文件；公开仓 `pjyyyds/Unstructured-ShortPose-Pred`（`main`）**严禁上传** `.npz/.pt/.mp4` 或逐人/逐事件 ID（`video_id/ped_id`）；完整交接包归档于私有仓 `ShortPose-Project-Handover-Private` 并保持 `交接文件校验.sha256` 全量一致；严禁触碰 CatBox/TUN/代理设置。
- **科学诚信准则**: 主报同口径 `Top-1` 对 `Top-1`；固定单一版本对比胜负，不跨版本挑数字；预设规则必须在未参与选规的独立录像上检验；分裂共形严禁校准后重训。

---

## 3. 核心验证结论总览 (Verified Findings Across Waves 1–42)
- [x] **研究内容一~三主干基座（Waves 1–25）**:
  - 结构单调门控 `M1_mono_q` 修复无约束门控负相关至 `+0.7301 / +0.6691`（真 20 帧 `+0.7930~+0.8674`，确立 `bbox_h>=50 px & q1>=0.75` 可用边界）；`20 m` 折线穿线率 `2.36%`（`M2a +1.58 cm`，情形 C）；因果冲突门控 `U_M2b_mono_conflict` 达 `0.4510 / 1.0097 m`（`DUT/IMPTC` 零样本五轴摆动 `0.0 m`）；解耦重排 `U_M3_decoupled_platt_rerank` 达 `0.4505 m`（宏 AP `0.4051`），`S6_Full_CondMedoid` 达 **`0.4382 / 0.9778 m`**（T4 `0.4364 m`）；零重训分裂共形覆盖 `PINNS 90.60%/94.94%`、`JRDB 72` 对 `88.89%/94.20%`、`DUT 89.76%/95.50%`、`IMPTC 89.51%/94.21%`；零默认原视频复核确证 `PINNS` `118/449` 实体遮挡初现与 `74` 个 `<0.5m` 核心窗（仅 `1` 次起步）。
- [x] **双口径初现、独立盲测、固定预测器门控与审计校准（Waves 26–39）**:
  - **地面与留出 `JRDB`（`a00c2bc0...`）**: `UD-SCPA` 在两站 `61` 转向窗姿态降 **`−0.92 / −0.76 cm`**；`JRDB` 3 段留出（`1,124` 窗）`EKR6_Full` 达 **`0.2396 / 0.4575 m`**（胜 `CV 0.2552` 与 `Official_ST 0.2653 m`，无邻 `47` 转向姿态降 `−1.40 cm`，零神经 `VN-RIMM` `76` 窗 `0.3507 m`、`[−1.70, +0.33] cm`）；固定预测器 `FootTurn` 压低站立漂移（`9.55->9.21 cm`、`2.09->1.96 cm`）；`RIMM-SCPA`（`#85`）在 `PINNS 118` 达 **`0.5210 m`**（`−4.79 cm` vs `CV`），`55` 转向 `0.9852 m`（Wave 29 `PCR6` 已达 **`0.9720 m`**；`−1.56 cm` 系两独立训练方案差），`5 cm` 抖动 `1.5981->1.3674 m`。
  - **车载 `JAAD 2.0` 与盲测 `PIE set03`**: `JAAD` `24D OccAware` 停步检出 **`6/10`（$p=0.03125$）** vs 严格可见早报 **`3/10`（$p=0.25$）**、起步早报 `5/12`；盲测 `PIE` 首报 GPU 锁定 `Cross 11/60 [0.36%]`（事件 $p=0.0225/0.00635$、录像 $p_{\text{vid}}=0.375/0.188$）、CPU `Stop 8/82`（$p=0.03125$）、同 `5.08%` `30/82 Stop, 22/60 Cross`；`J38`（`#86`，`bbox-H`）`PIE` 含姿态 `0.3050` vs 同权重关姿态 **`0.2999`**（开姿态 `+0.00620`），`JAAD 867` 正向收益（**`0.4164`** vs `0.4234`）；离线适配 `SPRT_Occ24_Ungated` 命中 `9/48, 18/82`（$p_{\text{vid}}=0.00391$）, `15/60` @ `6.77%/3.51%/2.18%`。`T4 B=12`: `PCR6 8.83/9.83 ms`、`SPRT 1.51 ms`。
- [x] **同版本主表、同轮经验贝叶斯权衡与既有留出录像起步审计（Waves 40–41）**:
  - **单一固定版本主表（`RIMM_SCPA_Top1_CondMedoid`）**: `PINNS` 全集 **`0.4455 / 0.9885 m`**、`118` 初现 **`0.5210 m`**（`−4.79 cm` vs `CV`，同权重开姿态增 `+2.32 mm`）、`55` 转向 `0.9867 m`、真车 `Car TTC<=4s`（`n=99`）**`0.5605`** vs `0.6412 m`（`644` 窗为综合邻体分 `0.5586 m`）、留出 `JRDB` `0.2408 m`；`PINNS 74` 四站输 `+1.07 cm`（意/泰单窗占 `50%`）。
  - **同轮 `EB-DualCV` 与留出起步筛查**: 硬切换在 `JRDB` 置 `uf=1.00`（不保留）；同轮 `EB_DualCV_Top1` 将 `PINNS 74` 收至 `0.3672 m`（高 `CV +0.73 cm`）、留出 `JRDB` 至 `0.2397 m`（权重 `0.528/0.744/0.798`），`Turn-55` 回退 `+3.54 mm`；既有 `3` 段留出 `JRDB`（`2` 同地点分段占 `16/20` 与 `612/766`，独立点 `gates` 占 `4/20`）代理组 `0/3`（`[0.0%, 70.8%]`）、自然组 `8/24`（`<=45°` `3/24`）持平，误报 `78->67/742`。
- [x] **四篇文献机制拆解与头肩上半身突破（Wave 42）**:
  - **`TNT` 六槽拆解（Zhao 2021）**: 后验上界（仅诊断）显示六槽内部重选空间为额外加匀速的 `8–1,000` 倍（`Core-74` `0.3706->0.2893->0.2814 m`，`Turn-55` `−33.55` vs `−1.25 cm`，`JRDB-47` `−44.01` vs `−0.04 cm`），但 `0.4 s` 因果评分器 `argmax-1` 在 `Turn-55` 输 `+4.92 cm`、并入匀速则 `97.1%–100%` 坍缩选匀速（`Turn-55` 输 `+17.26 cm`），确证瓶颈在于 `0.4 s` 对称分支不可辨识而非缺少更准轨迹（同主干 `EB_DualCV` `Core-74` `0.3672 m`、`118` 窗 `0.5176 m`）。
  - **头尾部位分层（Kalantarov 2018）**: 同权重仅开上半身（头/肩/躯干）在 `PINNS` 全集降 **`−1.82 / −4.3 mm`**（`0.4450` vs `0.4469 m`，下肢 `+0.29 mm`）；独立训练 `Train_Upper` 在 `Turn-55` 显著降 **`−2.11 / −6.01 cm`**（上清下遮 `38` 窗 `−1.85 cm`）；`PINNS-192` 四站留一起步预警（`5%` 预算）上 **`Motion+Upper` 达 `6/91`（`6.59%`）@ `4/101`（`3.96%`）误报**（清晰 `152` 例 `4/71` @ `1.23%` FPR），而纯运动 `0/91`、下肢与全身均被踝膝抖动淹没至 `1/91`（退化组误报 `17.65%`；`JRDB` 全点同存同缺致同为 `8/24`）。
  - **多锚点基准（Wang & Tian 2025）与人车注视（Kooij 2019）**: 已行进（`>=0.40 m/s`）持续率 `87.07%` vs 近静止 `3.13%` 起步；地面速度跨阈滞后三维首次抬脚中位数 **`2,333.3 ms`**，留出 `JRDB` `8` 次早报中 `3` 例在 $t_0$ 已迈步、`5` 例缺三维姿态、**`0/8` 确证早于抬脚**；发布 `PINNS 37` 板 Track-A/B 人工模板（`independent_human_annotations_collected=False`）。`Car TTC<=4s`（`99` 窗）上 `+Vehicle` 较纯运动显著降 **`−1.12 / −3.27 cm`**（`0.5644` vs `0.5756 m`），叠加单目二维头肩对车朝向 `+0.14 / +0.40 cm` 跨零。

---

## 4. 核心资产索引与最近交互 (Core Index & Recent History)
- `src/models/{rimm_ah_scpa,empirical_bayes_residual_gate,tnt_candidate_scorer,cephalocaudal_and_car_gaze,multi_anchor_onset_benchmark}.py`: 主干、经验贝叶斯收缩、`TNT` 评分器、头尾部位/人车注视与多锚点起步模块。
- `scripts/run_wave42_{tnt_bodyparts_and_kooij_5seed,start_bodyparts_and_multianchor}.py` + `data/annotations/wave42_37cases_track_{a_blind_5frame,b_full_video_anchors}_template.csv`: Wave 42 五种子评测与双轨人工标注模板。
- `paper/{IEEE_TITS_ShortPose_Manuscript.md,ShortPose_Unstructured_Pedestrian_Paper.md}` + `paper/{ieee_tits_latex,thuthesis_latex}/main.tex` + `scripts/build_defense_final_pptx.py`: 双语手稿、Overleaf 源码包与 20 页 PPTX。
- **最近交互**: `Turn 18` 完成独立审计纠偏（`cfcdbcb`）；`Turn 19` 完成 Wave 42 四篇文献机制实验、37 板双轨模板、`fig25`、双语论文/LaTeX/PPTX 与全套件单测闭环。
