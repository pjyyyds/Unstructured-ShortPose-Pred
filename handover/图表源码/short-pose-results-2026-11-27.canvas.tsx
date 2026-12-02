import { BarChart, Divider, H1, H2, Row, Select, Stack, Table, Text, useState } from "cursor/canvas";

type Result = [model: string, ade: number, fde: number];
type Cohort = {
  title: string;
  scope: string;
  rows: Result[];
  interpretation: [ade: string, fde: string];
  sources: string;
};

const cohorts: Record<string, Cohort> = {
  pinns: {
    title: "PINNS · 全部 1,482 窗",
    scope: "五帧观测跨 0.4 秒，预测未来 3 秒。四个地点轮流留出，先在各地点内按窗平均，再对四地等权。神经模型按五个随机种子的误差取均值。",
    rows: [
      ["末两点匀速", 0.483874, 1.104559],
      ["纯运动 U_M0 · W19", 0.461753, 1.031017],
      ["加入姿态 U_M1_mono · W19", 0.464516, 1.036682],
      ["加入邻居 U_M2b · W20", 0.450982, 1.009702],
      ["冻结候选并重排 U_M3 · W20", 0.450518, 1.008464],
    ],
    interpretation: [
      "同一模型链加入邻居后比姿态模型少 1.35 cm（整片配对 95% 区间 −1.79 至 −0.94 cm）。在冻结的邻居模型上重排动作候选再少 0.46 mm（−1.56 至 +0.52 mm）。",
      "最终模型比匀速少 9.61 cm。冻结邻居模型加入动作重排后少 1.24 mm，整片配对 95% 区间为 −3.90 至 +0.87 mm。",
    ],
    sources: "wave19_unified_clean_m0_to_m3、wave20_decoupled_m2b_m3_synergy",
  },
  short: {
    title: "PINNS · 首次采样且短位移的 323 窗",
    scope: "在同一批四地测试窗内，该人首次连续采样开始时的五帧行程小于 0.5 米。W17 专门模型使用符合低位移条件的训练窗。这些样本缺少逐帧物理遮挡标注。",
    rows: [
      ["末两点匀速", 0.354480, 0.849067],
      ["专门纯运动 Regime_M0 · W17", 0.355935, 0.849707],
      ["专门地面姿态 Regime_M1_ground · W17", 0.353771, 0.846216],
      ["专门完整姿态 Regime_M1_full · W17", 0.354078, 0.847003],
      ["统一邻居模型 U_M2b · W20", 0.364954, 0.874877],
      ["统一动作重排 U_M3 · W20", 0.365813, 0.877567],
    ],
    interpretation: [
      "专门地面姿态模型较同一专门纯运动模型少 2.16 mm（95% 区间 −3.07 至 −0.28 mm），较匀速少 0.71 mm（−1.99 至 +2.56 mm）。统一动作重排模型比匀速多 1.13 cm（+0.68 至 +1.52 cm）。",
      "专门地面姿态模型比匀速少 2.85 mm（95% 区间 −7.24 至 +7.47 mm）。统一动作重排模型比匀速多 2.85 cm（+1.44 至 +3.97 cm）。",
    ],
    sources: "wave17_rc1_2x2_factorial_and_lowdisp_regime、wave20_decoupled_m2b_m3_synergy",
  },
  jrdb: {
    title: "JRDB · 9 地点 / 5,836 窗",
    scope: "在 JRDB 本身训练，轮流留出一个地点，再按九地等权。地面历史含两个相隔 0.4 秒的位置，预测七步、共 2.8 秒。",
    rows: [
      ["末两点匀速", 0.281154, 0.552091],
      ["邻居模型 U_M2b · W20", 0.297665, 0.576872],
      ["冻结候选并重排 U_M3 · W20", 0.295995, 0.573948],
      ["联合微调并重排 U_M3 · W19", 0.2917, 0.5638],
    ],
    interpretation: [
      "匀速为 0.2812 m。与 PINNS 使用同一训练方案的 W20 得到 0.2960 m，另一轮 W19 联合微调重排得到 0.2917 m。",
      "匀速的 2.8 秒终点误差为 0.5521 m。W20 冻结候选重排为 0.5739 m，W19 联合微调重排为 0.5638 m。",
    ],
    sources: "wave19_unified_clean_m0_to_m3、wave20_decoupled_m2b_m3_synergy",
  },
  dut: {
    title: "DUT · 校园共享空间 3,066 窗",
    scope: "11 段录像等权，按实际采样时钟预测约 3 秒。直接使用较早版本的 PINNS 权重、外部运动与邻居输入，姿态缺省。该实验没有运行 W20 最终动作重排。",
    rows: [
      ["末两点实钟匀速", 0.495216, 1.000468],
      ["较早 M1 · W19 外部评测", 0.647240, 1.374037],
      ["较早冲突门控 M2b · W19 外部评测", 0.609621, 1.285899],
    ],
    interpretation: [
      "冲突门控相对较早 M1 降低 3.76 cm，仍比实钟匀速多 11.44 cm（按片 95% 区间 +8.03 至 +14.76 cm）。",
      "冲突门控比实钟匀速多 28.54 cm（按片 95% 区间 +20.77 至 +36.03 cm）。",
    ],
    sources: "wave19_dut_imptc_conflict_and_conformal",
  },
  imptc: {
    title: "IMPTC · 同一路口四段录像 564 窗",
    scope: "四段录像等权，五个历史位置预测后续约 3 秒。来自较早 PINNS 冲突门控模型的直接迁移，姿态缺省。该实验没有运行 W20 最终动作重排。",
    rows: [
      ["末两点实钟匀速", 0.219947, 0.541793],
      ["较早 M1 · W19 外部评测", 0.251631, 0.613950],
      ["较早冲突门控 M2b · W19 外部评测", 0.241283, 0.592281],
    ],
    interpretation: [
      "冲突门控较早期 M1 降低 1.03 cm，仍比匀速多 2.13 cm（四片重采样区间 +1.72 至 +2.44 cm）。",
      "冲突门控比匀速多 5.05 cm（四片重采样区间 +4.18 至 +6.25 cm）。这些录像只覆盖一个路口。",
    ],
    sources: "wave19_dut_imptc_conflict_and_conformal",
  },
};

export default function ShortPoseResults() {
  const [cohortKey, selectCohort] = useState("pinns");
  const [metric, selectMetric] = useState("ADE");
  const c = cohorts[cohortKey];
  const idx = metric === "ADE" ? 1 : 2;
  const description = metric === "ADE" ? "未来各步平均位置误差" : "预测终点位置误差";
  const baseline = c.rows[0][idx];
  return (
    <Stack gap={18} style={{ maxWidth: 940, margin: "0 auto", padding: 16 }}>
      <Stack gap={7}>
        <H1>五帧行人轨迹预测结果</H1>
        <Text>PINNS 全体窗口上，最终模型优于匀速。聚焦首次采样且行程小于 0.5 米的窗口，匀速的平均误差更低。</Text>
      </Stack>
      <Row gap={14} wrap>
        <label><Stack gap={4}><Text size="small">评测人群</Text><Select value={cohortKey} onChange={selectCohort} options={Object.entries(cohorts).map(([value, v]) => ({ value, label: v.title }))}/></Stack></label>
        <label><Stack gap={4}><Text size="small">首选轨迹指标</Text><Select value={metric} onChange={selectMetric} options={[{ value: "ADE", label: "ADE · 全程平均" }, { value: "FDE", label: "FDE · 终点" }]}/></Stack></label>
      </Row>
      <Divider/>
      <Stack gap={7}>
        <H2>{c.title}</H2>
        <Text>{c.scope}</Text>
        <Text>{c.interpretation[idx - 1]}</Text>
      </Stack>
      <Stack gap={5}>
        <Text weight="semibold">{description}（{metric}，米）</Text>
        <Text size="small" tone="secondary">纵轴为模型配置，横轴为误差（米）；数值越小越好。虚线标记本组末两点匀速。</Text>
        <BarChart horizontal height={Math.max(200, c.rows.length * 44)} beginAtZero categories={c.rows.map(row => row[0])} series={[{ name: metric + "（米）", data: c.rows.map(row => row[idx]), tone: "info" }]} referenceLines={[{ value: baseline, label: "匀速" }]}/>
        <Table headers={["模型配置", metric + "（米）", "较匀速（厘米）"]} columnAlign={["left", "right", "right"]} rows={c.rows.map(row => {
          const delta = (row[idx] - baseline) * 100;
          return [row[0], row[idx].toFixed(4), (delta > 0 ? "+" : "") + delta.toFixed(2)];
        })}/>
      </Stack>
      <Stack gap={5}>
        <H2>另外两组早期评测</H2>
        <Text>合成 JTA 的 960 窗上，早期交互模型用两帧观测的 ADE 为 1.3299 m，用八帧为 1.2825 m；末两点匀速为 1.3166 m。北京 DAIR-V2X 的 54 窗上，早期模型使用末两个地面位置和五帧姿态，首选 ADE 为 1.5360 m，实钟匀速为 1.9778 m。</Text>
        <Text size="small" tone="secondary">来源为 jta_o2_bioeq_5seed_verified.json 与 imptc_and_dair_o2_full_5seed_verified.json。</Text>
      </Stack>
      <Text size="small" tone="secondary">项目版本 b0c3db7 · 核对日期 2026-11-27 · 来源为 results 目录中的 {c.sources}（归档文件后缀均为 _5seed_verified.json）。</Text>
    </Stack>
  );
}
