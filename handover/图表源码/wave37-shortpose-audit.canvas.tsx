import { CollapsibleSection, Divider, H1, H2, Link, Stack, Table, Text } from "cursor/canvas";

const root = "https://github.com/pjyyyds/Unstructured-ShortPose-Pred/blob/92beed9/results/";
const gate = root + "wave37_pose_trust_same_predictor_5seed_verified.json";
const pie = root + "wave37_pie_set03_causal_blind_holdout_5seed_verified.json";
const jrdb = root + "wave36_jrdb_untouched_blind_holdout_5seed_verified.json";

const scenes = [
  ["PINNS · FootTurn", "1,482", "0.0–3 s · m", "0.4839", "0.4455", "改善 7.94%"],
  ["JRDB · FootTurn", "1,124", "0.0–2.8 s · m", "0.2552", "0.2394", "改善 6.22%"],
  ["PIE · J28 加姿态与车况", "3,007", "0.0–2 s · 框高", "0.3329", "0.3207", "改善 3.68%"],
  ["ETH/UCY · PCR6 无姿态交互", "4,187", "m", "0.3892", "0.3665", "改善 5.83%"],
  ["DUT · PCR6 径向交互", "3,066", "m", "0.4617", "0.5292", "恶化 14.64%"],
  ["IMPTC · PCR6 交互", "564", "m", "0.2228", "0.2366", "恶化 6.18%"],
];
const recordings = [
  ["Gates AI Lab", "179", "0.1618", "0.1481", "0.1497", "0.1770"],
  ["Packard Poster Session", "738", "0.2419", "0.2291", "0.2287", "0.2524"],
  ["Tressider", "207", "0.3620", "0.3416", "0.3387", "0.3666"],
];
const actions = [
  ["起步", "7 / 48", "7 / 48", "2 / 48", "96 / 827", "18 / 827"],
  ["停步", "8 / 82", "2 / 82", "3 / 82", "20 / 827", "37 / 827"],
  ["横穿", "7 / 60", "11 / 60", "2 / 60", "2 / 827", "39 / 827"],
];
export default function ShortPoseAudit() {
  return <Stack gap={16} style={{maxWidth: 1040, margin: "0 auto", padding: 24}}>
    <Text size="small" tone="secondary">2026 年 12 月 1 日 · 提交 92beed9</Text>
    <H1>五帧行人预测在哪些场景超过基线？</H1>
    <Text>FootTurn 在 JRDB 全集相对匀速少 1.59 cm，但在其低位移遮挡组多 0.99 cm。PIE 的同架构轨迹对照则以关闭显式关节分支最准确。</Text>
    <H2>不同测试场景的平均轨迹误差 ADE</H2>
    <Table headers={["测试集与模型","窗口数","预测时域或单位","匀速","模型","相对匀速"]} rows={scenes}/>
    <Text size="small" tone="secondary">ADE 越低越好。变化按未四舍五入的同场景数值计算。PINNS、JRDB 和 ETH/UCY 各自按站点、录像和场景等权；PIE、DUT 和 IMPTC 按窗口等权。后三个地面轨迹对照 ETH/UCY、DUT 和 IMPTC 不输入姿态。各行属于同一研究系列的不同模型及训练协议。</Text>
    <Divider/>
    <H2>JRDB 留出录像逐段比较</H2>
    <Table headers={["录像","窗口数","匀速 ADE (m)","EKR6 完整 (m)","去姿态交互 (m)","官方 ST 适配 (m)"]} rows={recordings}/>
    <Text>这里使用第 81 号归档的预注册 EKR6。第 83 号归档提供不同门控的跨录像汇总，未列各录像完整预测。两段留出录像与训练录像同地点、同日。</Text>
    <Link href={jrdb}>录像级原始结果</Link>
    <H2>PIE 严格恢复后首次报警</H2>
    <Table headers={["动作","24维姿态命中","纯框命中","同架构去姿态命中","姿态误报","去姿态误报"]} rows={actions}/>
    <Text>使用 JAAD 验证集定阈。命中要求事件观察期的第一声报警在恢复可见时或之后、动作发生前。分母 827 是抽样稳态阴性窗口。另用 PIE 测试阴性把误报匹配到 42/827 时，停步为 30 对 3，横穿 22 对 3；逐视频交换两模型标签的双侧检验分别为 0.00049 和 0.00781。</Text>
    <Link href={pie}>PIE 报警逐例记录与轨迹误差</Link>
    <CollapsibleSection title="固定预测器的门控能解释多少改善？" defaultOpen={true}>
      <Stack gap={6}>
        <Text>PINNS 114 个未来始终在起点 25 cm 半径内的窗口，加入 FootTurn 后预测的平均偏移从 9.316 降至 9.209 cm，同组轨迹误差却从 8.672 升至 8.741 cm。JRDB 604 个近静止窗的轨迹误差改善约 0.11 毫米。三秒内预测移动得更少与预测得更准是两个指标。</Text>
        <Text>74 个核心窗只有 1 窗满足上述近静止定义。1.11 m 对应匀速模型的平均预测偏移，其余 73 窗的真实末帧净位移平均为 2.36 m。</Text>
        <Link href={gate}>固定预测器的组别、门控与区间</Link>
      </Stack>
    </CollapsibleSection>
    <CollapsibleSection title="审查与结果复用">
      <Text>逐模型、逐录像差值见随附 CSV。跨域结果由已有归档重算，Wave 37 的 PIE、JRDB 沿用 Wave 36 已评分录像。米与框高之间没有统一换算率。本次复核两轮四份原始返回包与追踪结果一致。</Text>
    </CollapsibleSection>
  </Stack>;
}
