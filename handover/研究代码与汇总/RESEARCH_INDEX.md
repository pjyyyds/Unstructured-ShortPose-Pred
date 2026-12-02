# 五帧行人预测研究索引

研究问题是行人在非结构化道路上刚从遮挡物后出现时，过去五帧的位置与姿态能否帮助预测随后三秒的行动。五帧在 10 Hz 下从首帧到决策帧相隔 0.4 秒。各阶段分别测量位置误差、起步报警和已起步后的方向，三项指标的分母不同。[分场景结果与适用范围](RESEARCH_RESULTS.md)

## 复查顺序

1. **历史版本至 Wave 37。** 固定快照保存模型、论文、LaTeX、答辩材料与历史结果。后续五帧比较补上了五点匀速、实际相机时钟及更严格的起步资格。引用时同时标出比较方法、队列、加权方式和误差单位。[既有公开快照](https://github.com/pjyyyds/Unstructured-ShortPose-Pred/tree/92beed92937161eeb7dd8cd9d44c26f768edc6d0) · [历史论文和答辩材料](https://github.com/pjyyyds/Unstructured-ShortPose-Pred/tree/92beed92937161eeb7dd8cd9d44c26f768edc6d0/paper) · [历史对照汇总 CSV](experiments/wave37-review/trajectory_comparisons.csv)
2. **五帧姿态、选轨和跨地点预测。** 使用相同候选比较运动和姿态评分，同时保留末两点、五点匀速及训练时乱配姿态对照。北京既有 54 窗与此前未用的 47 窗分开报告。[PINNS 姿态几何](experiments/resume-dec01/pose-study/protocol.md) · [冻结候选评分](experiments/resume-dec01/pose-ranker/protocol.md) · [北京新增验证](experiments/resume-dec01/pose-ranker/new-validation/protocol.md)
3. **速度与时钟、触发和回退。** 使用可在观测时获得的五个位置及时间戳估计速度，在源地确定何时偏离匀速，检查目标地没有可用姿态时的退化表现。另增加具有起步、停止形状的轨迹候选，并单独计数实际报警。[速度定义](experiments/dec01-optimize/velocity/protocol.md) · [实际时钟](experiments/dec01-optimize/deviation/clock/protocol.md) · [动作候选](experiments/dec01-optimize/actions/protocol.md)
4. **自然起步与外地诊断。** 在每段低速历史首次合格的时刻作决策，分别核对按源地校准的工作点、受测集事后等误报排序和姿态补方向。进一步分离扩充训练库和阈值校准库的影响，保留北京、天津的迁移边界。[入组](experiments/dec01-onset/cohort/protocol.md) · [源地门槛](experiments/dec01-onset/source-budgets/protocol.md) · [训练与校准的交叉试验](experiments/dec01-onset/episode-training/calibration-split/protocol.md) · [天津纯运动迁移](experiments/dec01-onset/site-extension/motion-transfer/protocol.md)

## 文件与复核入口

- 历史 CSV 取自固定快照的复算，仅收录分母至少为 5 的分组。列中记录数据集、分组、加权、单位、方法和原始公开来源。克隆公开快照后，可指定独立输出目录执行 `python3 experiments/wave37-review/recompute.py <仓库目录> --out <复算目录>`。
- 近期模型的动作计数从既有结果 JSON 按组导出，保留起步命中、误报和分母。分数排序、校准工作点、扩源重训属于不同实验。[机器可读计数](AGGREGATE_ONSET.json)
- 速度预测入口仅需 Python 和 NumPy。它接收恰好五个米制平面位置、五个递增的秒级观测时刻和相对决策点的预测时距。[推理程序](experiments/dec01-optimize/velocity/predict.py) · [估计函数](experiments/dec01-optimize/velocity/evaluate.py)
- 其余评估程序保留原实验的目录关系，完整重放还需获得授权的坐标、姿态、权重和派生特征。对照私有工作材料，按原布局恢复 `outputs/`、`work/` 和相应输入。四个程序中的原机器仓库位置已改成可选环境变量 `SHORTPOSE_REPO`，默认使用当前工作路径。[站立复核](experiments/wave37-review/check_stationary.py) · [PINNS 几何](experiments/resume-dec01/pose-study/run.py) · [误差复核](experiments/resume-dec01/pose-study/verify.py) · [动作资格](experiments/resume-dec01/pose-ranker-action/evaluate.py)
- 文件逐项路径与 SHA-256 可用于核对复制完整性。[研究子集校验清单](RESEARCH_SHA256.txt)
