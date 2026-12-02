import { Divider, H1, H2, Select, Stack, Table, Text, useState } from "cursor/canvas";

type Measurement = [number, number];
type Cohort = {
  title: string;
  unit: string;
  claimedCount: number;
  count: number;
  claimed: Measurement[];
  recorded: Measurement[];
  description: string;
  source: string;
  group: string;
  line: number;
};

const cohorts: Cohort[] = [
  {
    title: "PINNS · 初现规则筛出的 197 窗", unit: "米",
    claimedCount: 197, count: 197,
    claimed: [[0.6577,1.3558],[0.6486,1.3204],[0.6476,1.3222],[0.564,1.1348]], recorded: [[0.6577,1.3558],[0.5704,1.1473],[0.5792,1.1632],[0.564,1.1348]],
    description: "同一组窗口加入姿态后，归档中的 ADE 从 0.5704 升至 0.5792 米。95% 区间跨零。完整模型与匀速的差值不能全部归给姿态。",
    source: "results/wave21_pinns_true_emergence_and_6slot_diag_5seed_verified.json", group: "true_occluder_emergence_all", line: 789,
  },
  {
    title: "PINNS · 全部窗口", unit: "米",
    claimedCount: 1482, count: 1482,
    claimed: [[0.4839,1.1046],[0.4832,1.0846],[0.4835,1.0861],[0.4472,0.9926]], recorded: [[0.4839,1.1046],[0.4497,1.0048],[0.4486,1.0004],[0.4472,0.9926]],
    description: "四地等权，预测未来 3 秒。总体完整模型与匀速的数字相符，两个用于归因的中间模型数据不同。",
    source: "results/wave21_pinns_true_emergence_and_6slot_diag_5seed_verified.json", group: "all_1482", line: 79,
  },
  {
    title: "JAAD · 解遮挡评测子组", unit: "人体框高",
    claimedCount: 406, count: 406,
    claimed: [[0.5882,1.3679],[0.4535,1.0319],[0.4275,0.9936],[0.4267,0.9934]], recorded: [[0.4873,1.137],[0.5053,1.2635],[0.4382,1.0693],[0.425,1.0461]],
    description: "归档中这组有 406 个窗口，来自 74 段测试视频；总体测试为 953 窗，贴文写 878。误差为图像平面脚点位移除以历史人体框高，预测未来 2 秒。",
    source: "results/wave21_jaad_deocclusion_and_eth_ucy_6dataset_5seed_verified.json", group: "human_annotated_deocclusion", line: 130,
  },
  {
    title: "JRDB · 九地点全部窗口", unit: "米",
    claimedCount: 5836, count: 5836,
    claimed: [[0.2812,0.5521],[0.2869,0.5582],[0.2856,0.5567],[0.2786,0.5402]], recorded: [[0.2812,0.5521],[0.2785,0.5394],[0.2801,0.5445],[0.2786,0.5402]],
    description: "按九地点等权，预测未来 2.8 秒。归档中无姿态交互模型 ADE 为 0.2772 米，小于完整模型。",
    source: "results/wave21_jrdb_and_jta_emergence_maneuvers_5seed_verified.json", group: "all_5836", line: 6,
  },
  {
    title: "JTA · 官方测试集", unit: "米",
    claimedCount: 1267, count: 1267,
    claimed: [[1.2098,2.6626],[1.203,2.6348],[1.199,2.6265],[1.1489,2.5082]], recorded: [[0.5659,1.1417],[0.5602,1.1294],[0.5564,1.1214],[0.5609,1.1252]],
    description: "此项轨迹评测输入两个时刻的二维关节分量，预测未来 3.2 秒。",
    source: "results/wave21_jrdb_and_jta_emergence_maneuvers_5seed_verified.json", group: "official_locked_test_all", line: 1698,
  },
  {
    title: "ETH/UCY · 五场景全部窗口", unit: "米",
    claimedCount: 4187, count: 4187,
    claimed: [[0.5177,1.119],[0.5063,1.0772],[0.5063,1.0772],[0.491,1.0369]], recorded: [[0.3892,0.7867],[0.3929,0.7909],[0.3929,0.7909],[0.3919,0.7788]],
    description: "完整模型的平均位置误差在贴文里低于匀速，在归档里略高于匀速。输入姿态为零，预测未来 3.2 秒。",
    source: "results/wave21_jaad_deocclusion_and_eth_ucy_6dataset_5seed_verified.json", group: "all_5scenes", line: 718,
  },
  {
    title: "DUT · 全部窗口", unit: "米",
    claimedCount: 3066, count: 3066,
    claimed: [[0.5567,1.2414],[0.5546,1.233],[0.5546,1.233],[0.4097,0.9688]], recorded: [[0.4952,1.0005],[0.3505,0.7331],[0.3505,0.7331],[0.3483,0.7279]],
    description: "各片段等权，按实测采样时钟评估。两份材料的全体窗口数一致，绝对误差值不同。另一个低位移子组，归档有 400 窗，贴文写 706。",
    source: "results/wave21_jaad_deocclusion_and_eth_ucy_6dataset_5seed_verified.json", group: "all_windows", line: 1879,
  },
  {
    title: "IMPTC · 低位移子组", unit: "米",
    claimedCount: 158, count: 365,
    claimed: [[0.5529,1.3851],[0.5525,1.3778],[0.5525,1.3778],[0.5408,1.3385]], recorded: [[0.2126,0.5002],[0.1942,0.4412],[0.1942,0.4412],[0.2004,0.4535]],
    description: "归档中的分组依五帧累计行程小于 0.5 米确定，按录像等权。两份材料为这一子组列出的样本数和误差均不同。",
    source: "results/wave21_jaad_deocclusion_and_eth_ucy_6dataset_5seed_verified.json", group: "lowdisp_lt0p5m", line: 3043,
  },
];

export default function ShortPoseAudit() {
  const [selected, setSelected] = useState("0");
  const cohort = cohorts[Number(selected)];
  const models = cohort.unit === "人体框高"
    ? ["末两点匀速", "只用人体框运动", "加入姿态与注视标注", "完整模型"]
    : ["末两点匀速", "纯运动六槽模型", "姿态六槽模型（无邻居）", "完整六槽模型"];
  const display = (pair: Measurement) => pair.map(value => value.toFixed(4)).join(" / ");
  const rows = models.map((name, index) => [
    name, display(cohort.claimed[index]), display(cohort.recorded[index]),
  ]);
  const sourceUrl = "https://github.com/pjyyyds/Unstructured-ShortPose-Pred/blob/64ecce0/" + cohort.source + "#L" + cohort.line;
  return (
    <Stack gap={16} style={{ maxWidth: 840, margin: "0 auto", padding: 16 }}>
      <Stack gap={6}>
        <H1>七个数据集的实验数字核对</H1>
        <Text>逐组比较 11 月 27 日粘贴的汇总表与同一项目结果归档，保留各自的测试人群、原始单位和预测时长。</Text>
      </Stack>
      <label>
        <Stack gap={4}>
          <Text size="small">数据集与评测人群</Text>
          <Select value={selected} onChange={setSelected} options={cohorts.map((c, i) => ({ value: String(i), label: c.title }))}/>
        </Stack>
      </label>
      <Divider/>
      <Stack gap={5}>
        <H2>{cohort.title}</H2>
        <Text>{cohort.description}</Text>
        <Text weight="semibold">窗口数　贴文 {cohort.claimedCount.toLocaleString("en-US")}　归档 {cohort.count.toLocaleString("en-US")}</Text>
      </Stack>
      <Stack gap={7}>
        <Text weight="semibold">首选轨迹平均误差 ADE / 终点误差 FDE（{cohort.unit}）</Text>
        <Table headers={["模型", "贴文 ADE / FDE", "归档 ADE / FDE"]} rows={rows} columnAlign={["left", "right", "right"]}/>
        <Text size="small" tone="secondary">两项误差均以较小为优。每一列保留四位小数。</Text>
      </Stack>
      <Stack gap={3}>
        <Text size="small">来源　用户所贴七库表 · 仓库 64ecce0 · 分组 {cohort.group}</Text>
        <a href={sourceUrl} target="_blank" rel="noreferrer">查看该分组的 JSON 原始归档</a>
      </Stack>
    </Stack>
  );
}

