# ShortPose 实验代码复审记录

复核对象为独立分支相对公共基线 `fd367a86cb0a7eb4d091233b28089f981f8a87fd` 的实验增量。旧稿、答辩文件和历史结论不属于本次更新。采用 `review-bugbot` 的检查流程，由独立只读审查代理核对。当前环境没有专用 Bugbot 服务，未获取其服务端报告。

## 首轮发现和处理

下表标注首次发现时的行号。修正后的代码行号会变化。

| Severity | Location (file:line) | Finding |
|---|---|---|
| 高 | `scripts/run_wave92_unseen_intersection_blind_emergence_20seed.py:199–201,313–314` | 旧规则把仍受遮挡的目标算作已解遮。已将旧并集、前八帧受遮且当前清晰、五帧内恢复分开。92 窗中 63 窗符合第二项，29 窗仍受遮挡。 |
| 中 | `scripts/run_wave92_unseen_intersection_blind_emergence_20seed.py:551–565,587–588` | 旧 W92 先平均 20 条第一候选轨迹再打分。已在入口和输出声明集成方式，不与逐种子打分的 IP 融合混用。 |
| 中 | `scripts/run_wave106_module_boundaries.py:121–135`、`scripts/run_wave108_speed_control.py:63–71` | 地点内无可变标定组时旧代码仍会给出零宽区间。W106、107、108、110 已重新汇总，此类区间为空。 |
| 中 | `scripts/run_wave106_module_boundaries.py:170–180`、`scripts/run_wave107_ip_boundary.py:132–143` | 旧删组计算会移除某地点的唯一组，使地点权重改变。现只删除原地点仍有支持的组，无可删除组时留空。 |
| 中 | `scripts/run_wave92_unseen_intersection_blind_emergence_20seed.py:372–379,409` | SinD 实录时钟以前进入未来查询。改为预先固定 10 Hz，核验完整 35 个时间点，错位则拒绝执行。未取得原表，不断言旧数据确实含有不规则间隔。 |
| 低 | `scripts/run_wave116_full_factorial.py:90–109`、`scripts/run_wave120_factorial_occlusion.py:68–71` | 旧代码可能凭文件名复用分片。发布版拒绝旧输出、无摘要输入、错配的训练分片和过时掩码结果，检查权重内容和遮挡规则。 |

另查到旧 W92 用整段自车运动决定是否加入图。修正为只用当下及历史五帧。回归测试扰动未来自车运动，图不变。W92 重跑另存文件。缺少完整的自车定位、图像和 SinD 输入，未完成旧地面协议重算。W123 单独使用相机相对坐标和公开标注核查解遮分组。

## 证据口径

- 五帧与短历史采用同一批目标，分组和监督沿用原始五帧索引。训练时动作标签不进入推理。两帧模型不能在线使用五帧的事后分组。
- 人工遮挡的关节保留率以原检测置信度达到 0.20 的点为分母。自然可用度使用 0.28 与全部 85 点。姿态门开启数按至少一个种子开启计算。
- 训练开始早于缓存加固。对本轮在加固前写出的分片，另在空目录重建四套输入并逐数组核对，核验各折权重文件、干净预测和遮挡分片，检查同窗计分与跨表一致性。历史临时分片不随代码发布，复算应按手册从新目录开始。
- 检查范围限于代码逻辑、可取得的输入、统计计算和结果一致性。未独立重训整个历史仓库。代码复审通过不能保证模型对所有道路有效。

## 核验入口

[复算手册](ShortPose_补实验复算.md)　[各地与遮挡边界](ShortPose_分地点组合与遮挡边界.md)　[回归测试](../tests/test_wave116_audit_fixes.py)　[跨表校验](../tests/test_wave124_boundary_tables.py)

```bash
python -m pytest -q tests
```
