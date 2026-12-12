# ShortPose 补实验复算手册 · W106–W124

本分支提供实验脚本和汇总结果。只核对论文数字可直接打开对应的 `results/wave*.json`，先读 `protocol`、分组、单位和对比顺序。要独立复算，需要另行准备有权使用的输入，在本地训练权重。汇总值无法还原逐窗配对、姿态缓存或模型。下文按依赖顺序列出命令，不承诺在空环境下一键复现。

## 1　输入和工作目录

建议在本分支的独立副本中使用 Bash，从仓库根目录按节运行。多个脚本会覆盖副本中的同名 JSON、CSV 和 TSV，先在另一份副本保留参照结果。不要用 `python -O` 或设置 `PYTHONOPTIMIZE`，脚本用断言核对样本、输入和历史结果。

- 使用 Python 3.12 和 CPU。参考环境包括 NumPy 2.5.4、SciPy 1.18.1、PyTorch 2.10.0、PyYAML 6.0.3，图像处理相关模块使用 OpenCV。W111 另需 torch-geometric 2.8.1，W112、W113、W117 涉及 pandas 2.3.3、scikit-learn 1.7.2 和上游代码依赖，W117、W123 读取 Parquet 使用 DuckDB 1.4.4。准备 Git、curl，W119 的 INTERACTION 解包还需支持 RAR 的 `tar`。这些版本供对照，未锁定整个环境。
- 将 `STAGED` 设为本地 PINNS 输入目录，`VRUT` 设为 [VRU Trajectory Dataset](https://doi.org/10.5281/zenodo.6303669) 的原始 `VRUT_Dataset_complete.tar.gz` 文件路径。保留压缩包，W93 校验 SHA-256，读取完整的 35 个采样时刻，使用头部平面坐标。文件名前缀分组不能当作已确认的行人身份。
- `STAGED/pinns_meta/` 需要 [PINNS](https://github.com/Songan-Lab/PINNS) 的 `labels/*.txt`、`videos/<标定组>/calib.json` 及配套清单。暂存脚本核对 47 份标签、22 份标定和 `results/pinns_heldout_replay.json` 内的摘要。若已持有官方 ZIP，可执行 `python -m scripts.stage_pinns_metadata --archive "$PINNS_ZIP" --output-dir "$STAGED/pinns_meta"`。此步只准备元数据。
- 另需与本组试验匹配的 `STAGED/pose.npz`，包含 RTMPose 五帧缓存，按 `clip/person_id/t0` 对齐 `hist_kpts`、`hist_bbox` 等字段。仅有轨迹标签无法生成该缓存。自行从获授权视频提取时，需核对提取权重、起始帧、框和样本顺序。保留项目原有的 `data/annotations/pinns_explicit_241_visual_audit.json`。缺少人工分组或姿态缓存时，不能用空值填充并宣称复现。
- 保留 `reviews/social_transmotion_adaptation/`、`reviews/sdd_external/annotation_support.json` 和 `results/` 内的历史参照文件。W106 读取 `wave100_inference_switches.json`，W107 读取 `wave78_equal_input*.json`，W108 读取 `wave93_native_lengths.json`，W110 从 `wave59_*.json` 取种子和核验值。每种通配符仅保留相应原文件。

先设置 `STAGED` 和 `VRUT`。以下 `WORK` 可预先指向仓库外有足够空间的全新私有目录，默认创建临时目录。后续各节使用同一个 Bash 会话。原始数据、逐窗文件、权重、第三方检出和缓存均留在本地。部分脚本用 `weights_only=False` 载入模型，只使用自己生成且可信的文件。

```bash
set -euo pipefail
: "${STAGED:?请先指定 PINNS 目录}" "${VRUT:?请先指定 VRUT 压缩包}"
ROOT=$(pwd -P)
WORK=${WORK:-$(mktemp -d)}
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
SAVED="$WORK/w93"
SCRATCH="$WORK/paired"
VITE="$WORK/vite-results"
FACT="$WORK/w116"
CACHE="$WORK/w122"
SDD="$WORK/w118"
SEEDS=(42 1024 2025 3407 4096)
EXTRA=(7 99 314 777 8192 11 23 59 137 271 512 1337 2718 6553 9999)
mkdir -p "$SAVED" "$SCRATCH" "$VITE" "$CACHE" "$SDD" reviews results
python -m pip freeze > "$WORK/packages.txt"
git rev-parse HEAD > "$WORK/commit.txt"
python - "$STAGED" "$VRUT" <<'PY'
import sys
from pathlib import Path
from scripts.run_wave93_observation_boundary import load_data, load_vrut
b = load_data(Path(sys.argv[1]))
print({k: int(v.sum()) for k, v in b["masks"].items()})
load_vrut(Path(sys.argv[2]))
PY
```

PINNS 应返回全集 1,482、实体遮挡 118、核心 74、车辆接近 99、转向 55。分组有交集，转向等使用事后标签的组只能用于回顾分析。五帧为 10 Hz 下四个间隔，共 0.4 秒，原决策点之后 30 步为 3 秒。

## 2　W93 权重与 W106–110 配对结果

W93 生成五种子、四个留出地点各两套模型，以及每种子一套全源纯运动模型，共 45 个权重文件。这里将 W93 汇总另存，保留原生长度实验的参照文件。W106 比较直接输出的第 0 条轨迹，W107 比较带融合与候选选择的 IP 推理路径，两者不能混用。W108 在源地点上选限速和衰减，W109 检查分组与外推，W110 补足 20 个训练种子。

```bash
python -m scripts.run_wave93_observation_boundary "$STAGED" "$VRUT" "$SAVED" --output "$WORK/w93-check.json"
for runner in scripts.run_wave106_module_boundaries scripts.run_wave107_ip_boundary; do
  for s in "${SEEDS[@]}"; do
    python -m "$runner" "$STAGED" "$SAVED" "$SCRATCH" --seed "$s"
  done
  python -m "$runner" "$STAGED" "$SAVED" "$SCRATCH" --merge
done
python -m scripts.run_wave108_speed_control "$STAGED" "$SAVED" "$SCRATCH" "$VRUT"
for s in "${SEEDS[@]}"; do
  python -m scripts.run_wave109_boundary_sensitivity "$STAGED" "$SCRATCH" "$VRUT" --seed "$s"
done
python -m scripts.run_wave109_boundary_sensitivity "$STAGED" "$SCRATCH" "$VRUT" --merge
python -m scripts.run_wave110_twenty_seed_confirmation "$STAGED" "$SCRATCH" "$VRUT" --extra "${EXTRA[@]}"
python -m scripts.run_wave110_twenty_seed_confirmation "$STAGED" "$SCRATCH" "$VRUT" --merge
```

保留 `SCRATCH` 中的 `paired_<种子>.npz`、`ip_<种子>.npz` 和 `vrut_<种子>.npz`。五种子直接输出和二十种子 IP 各有后续用途。训练种子反映训练波动，同一批窗口不能因重复训练而增加样本量。

## 3　W111–115 外部算法与 IP 遮挡对照

只需复算 W116、W120–122、W124 时，完成第 2 节后可跳过本节。W117 需要 W112、W113 的源码和相应结果。固定上游版本，检出后保持源码与配置干净。W111 校验指定文件摘要，使用作者前向网络和本项目的单输出训练适配。W112 接入 ForecastLite 预测器及选择器，W113 使用作者 LSTM 训练代码适配到五帧输入。数字限于本任务协议，不能写成上游论文原榜单成绩。

```bash
UP_VITE="$WORK/ViTE"
FL="$WORK/ForecastLite"
LSTM="$WORK/LSTM"
git clone https://github.com/Carrotsniper/ViTE-AAAI2026.git "$UP_VITE"
git -C "$UP_VITE" checkout --detach 04370e2e9d3184de1f88f556010fb04b389364cf
git clone https://github.com/2XUID/ForecastLite.git "$FL"
git -C "$FL" checkout --detach 3e03e13258631639e18c5c660016c4f3968406d6
git clone https://github.com/nleaxy/learned-vs-kinematic-trajectory-prediction.git "$LSTM"
git -C "$LSTM" checkout --detach 7e19daf49a9eb61fb3195341078f1f8ca20720c9
for mode in solo social merge; do
  python -m scripts.run_wave111_vite --inputs "$STAGED" --scratch "$VITE" --ip "$SCRATCH" --upstream "$UP_VITE" --mode "$mode"
done
python -m scripts.run_wave112_forecastlite --forecastlite "$FL" --staged "$STAGED" --saved "$SAVED" --scratch "$SCRATCH" --vrut "$VRUT"
python -m scripts.run_wave113_lstm_202611 --upstream "$LSTM" --staged "$STAGED" --saved "$SAVED" --scratch "$SCRATCH" --vrut "$VRUT"
python -m scripts.run_wave114_supported_boundaries "$STAGED" "$SCRATCH" "$VITE"
for s in "${SEEDS[@]}"; do
  python -m scripts.run_wave115_ip_occlusion "$STAGED" "$SCRATCH" --seed "$s"
done
python -m scripts.run_wave115_ip_occlusion "$STAGED" "$SCRATCH" --merge
```

W114 使用 W110 与 W111 的逐窗结果。W115 分别从底部和左侧遮去 10%、25%、40%、50%、60%、75%、90%、100% 的范围，只改变 IP 观测中的姿态可用性，保留框和运动轨迹。它与下一节的直接输出实验分开报告。

## 4　W116 模块组合训练与 W120 遮挡曲线

W116、W120 共用一套隔离目录。每次完整复算从新的 `FACT` 开始，只复制本轮 W106 五个配对输入。W116 的 `--prepare` 会拒绝旧输出。W120 必须保留本轮 W116 输入和模型，开始预测时不应有旧的 `masked_*.npz`。无摘要的早期缓存不能作为本轮结果使用。

```bash
mkdir "$FACT"
for s in "${SEEDS[@]}"; do
  cp "$SCRATCH/paired_${s}.npz" "$FACT/"
done
python -m scripts.run_wave116_full_factorial "$STAGED" "$FACT" --prepare
for s in "${SEEDS[@]}"; do
  python -m scripts.run_wave116_full_factorial "$STAGED" "$FACT" --seed "$s" --lengths 5 2 3 4 --saved "$SAVED" --save-models
done
python -m scripts.run_wave116_full_factorial "$STAGED" "$FACT" --merge
python - "$FACT" <<'PY'
from pathlib import Path
import sys
d = Path(sys.argv[1])
for pattern, n in [("short_input_*.npz",4),("factor_*.npz",80),("fit_*.pt",640),("masked_*.npz",0)]:
    assert len(list(d.glob(pattern))) == n, pattern
PY
python -m scripts.run_wave120_factorial_occlusion "$STAGED" "$FACT" --predict 5 2 3 4
python -m scripts.run_wave120_factorial_occlusion "$STAGED" "$FACT" --merge
python -m scripts.audit_wave120_paired_history_masks "$STAGED" "$FACT"
```

- **W116** 在同一决策点分别保留最后 2、3、4、5 帧，重新构造输入并按长度训练。四种长度各有八种组合，三位开关依次为姿态、邻居图、动作训练监督。每组保留运动学基础与几何增益，输出第 0 条轨迹。动作开关控制训练标签，推理时未输入真实未来动作。五帧全开复用 W93 对应模型。五种子 × 四个留出地点 × 四种长度 × 八种组合共 640 份模型文件，文件名为 `fit_<种子>_<长度>_<地点>_<三位开关>.pt`。省略 `--save-models` 会导致后续 W120、W122 缺权重。
- **W120** 对每套冻结权重测试原输入，以及从框底部、左侧分别遮去 10%、20%、25%、30%、40%、50%、60%、70%、75%、80%、90%、100% 的情形，共 25 种。框高或框宽的遮去比例、置信度 ≥ 0.20 的关键点保留比例、现实遮挡等级是三种量。框和轨迹仍在，不能据此推断目标检测器在遮挡中的召回率。检查未加遮挡结果与 W116 一致、关闭姿态的输出不变、两个方向遮满时一致。表中“仍达标”按五种子平均 ADE 的 50 cm 描述阈值统计。
- `results/wave120_paired_history_masks.json` 比较同一窗中短历史与五帧的遮挡误差增量。先核对原 W120 数字，再按标定组配对重抽 10,000 次，给出 288 项的近似同时区间。
- 结果见 `results/wave116_full_factorial.json`、`results/wave120_factorial_occlusion.json` 及 `reviews/` 中的 `ShortPose_各地组合.tsv`、`ShortPose_各地单因素.tsv`、`ShortPose_组合遮挡曲线.tsv`。单因素差只在其余开关和历史长度相同的行之间计算。

## 5　W121、W122、W124 自然可见性、末帧丢失与分站对照

```bash
python -m scripts.run_wave121_natural_visibility "$STAGED" "$SCRATCH"
python -m scripts.run_wave122_trailing_loss --cache "$CACHE" --staged "$STAGED" --scratch "$FACT" --prepare
python -m scripts.run_wave122_trailing_loss --cache "$CACHE" --staged "$STAGED" --scratch "$FACT" --evaluate
python -m scripts.run_wave124_ip_site_matrix "$STAGED" "$SCRATCH"
```

W121 和 W124 读取 W110 二十种子的 IP 逐窗缓存，回答固定权重时关闭姿态、邻居图等输入会怎样。W121 按关键点置信度、框重叠等代理分组，置信阈值取 `max(0.28, KP_CONF_MIN)`。无框重叠也可能有静态物体遮挡。W124 的分站表为 `reviews/ShortPose_IP分站开关.tsv`。

W122 读取 W116 五帧的 160 份冻结权重及 W108、W110 调速设置，结果为 `results/wave122_trailing_loss.json` 和同名 CSV。丢弃整个场景最后若干帧，保留最早的观测，评分时刻仍相对原决策点。剩 2–5 帧时，去掉已过去的输出步，末尾用预测末速度外推。前 27 步不含补点，30 步指标可能含补点。只剩 1 帧统一保持原位，0 帧弃权。相比 W116，这里同时改变了观测时长和最近观测的新鲜程度。

## 6　W118 先训练全源模型，再复算 W117–119、W123

外部数据只能按各来源的许可使用。以下下载步骤需要访问相应公开源，遇到访问限制或摘要不符时停止该项，记录缺失原因。已有匹配缓存时可跳过 W118 的 `pull` 或去掉 W119、W123 的 `--pull`。W117 在缺少文件时自动下载。

先用 W118 的 `train` 在全 PINNS 训练 W109 路径的五套模型。该步骤不需要 SDD 标注。它会跳过已存在的 `fit_<种子>.pt`，因此第一次运行确保 `SDD` 是新目录。后续 `--fits` 始终指向此处，`--saved` 仍指向 W93。W116 的分站权重不能替代这两套输入。

```bash
python -m scripts.run_wave118_sdd --root "$SDD" --staged "$STAGED" --saved "$SAVED" --step train
for step in pull prepare score; do
  python -m scripts.run_wave118_sdd --root "$SDD" --staged "$STAGED" --saved "$SAVED" --step "$step"
done
python -m scripts.run_wave117_av2 --staged "$STAGED" --saved "$SAVED" --fits "$SDD" --lstm "$LSTM" --forecastlite "$FL" --data "$WORK/av2"
for ds in interaction dlr; do
  python -m scripts.run_wave119_interaction_dlr --root "$WORK/w119" --dataset "$ds" --fits "$SDD" --saved "$SAVED" --pull
done
python -m scripts.run_wave123_kitti_occlusion_levels --root "$WORK/kitti" --fits "$SDD" --saved "$SAVED" --pull
```

| 结果文件（均在 `results/`） | 来源与核对口径 |
|---|---|
| `wave118_sdd.json` | [OpenTraj 的 SDD 标注](https://github.com/crowdbotp/OpenTraj/tree/97ec1d5e1b579f26febeaa9083705952deac338a/datasets/SDD)。核对 60 份标注摘要和尺度表。连续 103 个 30 Hz 帧无丢失、无遮挡，每三帧取一。`keyframe` 的 3,936 条轨迹要求决策点目标和所用邻居均非生成标注，`offline` 的 4,437 条轨迹放宽这一限制。两个协议可重复选中同一条轨迹。此前四帧和未来仍可能为生成标注。米制尺度为估算，八个地点同属一个校园。计算完成后仅重新汇总可用 `--step report`。 |
| `wave117_av2.json` | [AV2 第三方衍生验证表](https://github.com/Jonioss/Motion-Behavior-Representation-Learning/tree/a101b0849ad315f4c7ee014bc1fde179fc441a09) 和 [官方 API 样例](https://github.com/argoverse/av2-api/tree/b7321d1f71f6ce0ecdd151f4f2b648338c191edd)。核验两个 Parquet 摘要，只对上游样例中自车的 50 个点核对了坐标，未逐一核对行人原始坐标。筛选完整 0–49 步行人轨迹，取 0–4 预测 5–34，共 8,002 条、4,864 个场景。未用邻居图，不能作为官方排行榜结果。 |
| `wave119_interaction.json` | [INTERACTION DR v1.1](https://huggingface.co/datasets/INTERACTION-dataset/INTERACTION-dataset)。配对行人与车辆轨迹文件。8 个场景目录、166 段录像共 1,877 条目标，含行人与自行车，保留混合类别，不能用于声称纯行人提升。 |
| `wave119_dlr.json` | [DLR Urban Traffic v1.3.1](https://zenodo.org/records/20919480)。单个路口八段预选时段，从 20 Hz 隔点取样，35 个采样位置均要求无插值，52 个符合条件的窗口。只能说明该路口的表现。 |
| `wave123_kitti_occlusion_levels.json` | [TrackBench 的 KITTI Tracking 标注表](https://huggingface.co/datasets/trackbench/kitti_tracking/tree/771bcacef7a36a22848876c3d2221ab1b591ab99/annotations)。仅配对二维、三维标注，未使用图像和 OXTS 自车运动补偿。相机相对 X、Z 结果单列，不能与 W92 世界坐标混算。真实标签 0 可见、1 部分遮挡、2 大部遮挡、3 未知。主分析 249 个不重叠窗，另取 99 个初现窗，两者有交集。 |

外推采用源域参数。W117、W119 的调速匀速采用 W108 的全源限速 1.4 m/s 和速度乘数 0.975。固定限速为 1.5 m/s。切换规则在最后一步速度超过 2.1 m/s 时采用调速匀速。短路程按观测四段路程和小于 0.5 m 划分。W119 的图最多纳入 10 m 内的 12 个近邻。比较末两点匀速、调速匀速、固定限速、线性拟合、纯运动模型和 IP 时，逐表核对可用输入，只有提供邻居的协议才能比较图开关。W123 仍要求有完整标注轨迹，重遮挡时未被标注的目标不在样本中。

## 7　验收与偏差排查

1. 先核对源码提交、数据版本与摘要、五个 PINNS 计数、地点与种子集合。再核对未遮挡结果、校准参数、外部样本数和时间轴。若校验失败，保留错误及当前环境信息，避免删断言或用旧分片拼出通过结果。
2. 对照 JSON 的指标顺序和单位。ADE 是窗内平均位置误差，FDE 是指定终点误差。内部米制数组与以厘米报告的表要先换算。先逐种子评分再平均，`macro` 对有样本地点等权，`pooled` 对窗口等权。差值按表头的前者减后者，误差差值小于零表示前者较优。
3. 记录分组、比较对象、样本数、参与地点或录像数及配对区间。区间跨零、独立分组过少或缺少配对时，保留不确定性。自然可见性、人工姿态遮挡、整帧丢失和真实遮挡等级分别解释。多个子组同时比较时区分逐项区间与多重比较校正结果。
