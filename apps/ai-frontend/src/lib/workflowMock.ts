import { type PipelineRow } from "@/app/validate/PipelineListAndModal";
import { type Schema } from "@/lib/api/client";
import { type Gate2Run } from "@/lib/gate2";

type Stage = Schema<"EvidenceStage">;
type Status = Stage["status"];

/**
 * Checkpoint mẫu cho /workflow?mock=1 (chỉ khi chạy dev): mỗi dòng dừng ở một bước sau Đánh giá kịch bản để xem giao
 * diện các bước Jetson, Final, Duyệt, Lên robot thật khi chưa có checkpoint thật đi tới đó. Chỉ dựng ở server render,
 * không ghi gì vào DB, nên không đồng bộ lên Neon. Cảnh báo tính là đã qua (như backend: không chặn), nên checkpoint
 * dừng ở bước Không đạt / chưa chạy đầu tiên. Mở Chi tiết của dòng mẫu thì phần đọc thêm từ backend sẽ trống.
 */
const LABEL: Record<Stage["key"], string> = {
  static: "Kiểm tra tĩnh",
  noise_dev: "Đánh giá kịch bản",
  jetson: "Jetson",
  final: "Final Test",
};

function stage(key: Stage["key"], status: Status, summary: string): Stage {
  return { key, label: LABEL[key], status, summary, blocks: status !== "pass" && status !== "warn" && status !== "not_required" };
}

type Spec = {
  ckpt: string;
  noise?: [Status, string];
  jetson?: [Status, string];
  final?: [Status, string];
  review?: "approve" | "reject";
};

const SPECS: Spec[] = [
  { ckpt: "030000", noise: ["pass", "Đạt · 8/8 suite · 156/160 trial"], jetson: ["running", "Đang chạy trên Orin"] },
  { ckpt: "040000", noise: ["pass", "Đạt · 8/8 suite · 158/160 trial"], jetson: ["missing", "Chưa chạy"] },
  { ckpt: "045000", noise: ["pass", "Đạt · 8/8 suite · 157/160 trial"], jetson: ["fail", "Không đạt · độ trễ p95 412 ms > 200 ms"] },
  {
    ckpt: "050000",
    noise: ["pass", "Đạt · 8/8 suite · 159/160 trial"],
    jetson: ["pass", "Đạt · p95 118 ms · VRAM 1,9 GiB"],
    final: ["missing", "Chưa chạy"],
  },
  {
    ckpt: "055000",
    noise: ["pass", "Đạt · 8/8 suite · 160/160 trial"],
    jetson: ["pass", "Đạt · p95 121 ms · VRAM 1,9 GiB"],
    final: ["running", "Đang chạy · 120 trial đã ghi"],
  },
  {
    ckpt: "060000",
    noise: ["pass", "Đạt · 8/8 suite · 155/160 trial"],
    jetson: ["pass", "Đạt · p95 119 ms · VRAM 1,9 GiB"],
    final: ["fail", "Không đạt (Món bị che khuất) · 298/320 trial"],
  },
  {
    ckpt: "065000",
    noise: ["pass", "Đạt · 8/8 suite · 160/160 trial"],
    jetson: ["pass", "Đạt · p95 117 ms · VRAM 1,9 GiB"],
    final: ["pass", "Đạt · 8/8 suite · 318/320 trial"],
  },
  {
    ckpt: "070000",
    noise: ["pass", "Đạt · 8/8 suite · 159/160 trial"],
    jetson: ["pass", "Đạt · p95 116 ms · VRAM 1,9 GiB"],
    final: ["pass", "Đạt · 8/8 suite · 312/320 trial"],
    review: "reject",
  },
  {
    ckpt: "080000",
    noise: ["pass", "Đạt · 8/8 suite · 160/160 trial"],
    jetson: ["pass", "Đạt · p95 115 ms · VRAM 1,9 GiB"],
    final: ["pass", "Đạt · 8/8 suite · 319/320 trial"],
    review: "approve",
  },
];

export function mockWorkflowRows(): PipelineRow[] {
  const lineage = LINEAGE;
  return SPECS.map((s, i) => {
    const runId = `${lineage}/${s.ckpt}`;
    const stages = [
      stage("static", "pass", "Đạt 10/10 kiểm tra"),
      s.noise ? stage("noise_dev", ...s.noise) : stage("noise_dev", "missing", "Chưa chạy"),
      s.jetson ? stage("jetson", ...s.jetson) : stage("jetson", "missing", "Chưa chạy"),
      s.final ? stage("final", ...s.final) : stage("final", "missing", "Chưa chạy"),
    ];
    return {
      runId,
      modelType: "turbovla",
      robotId: "franka_fr3",
      taskId: null,
      taskName: "Lấy hàng từ kệ và bàn giao (MẪU)",
      evalKind: "local_fc",
      lineageId: lineage,
      lineageName: "MẪU · dữ liệu giả để xem giao diện",
      runNo: i + 1,
      benchmark: "v2",
      gate1Overall: "pass",
      gate1Warnings: 0,
      gate1Failed: 0,
      gate2Verdict: null,
      reviewDecision: s.review ?? null,
      evidence: {
        model_id: runId,
        benchmark: "v2",
        threshold: 0.8,
        can_approve: !s.review && stages.every((x) => !x.blocks),
        stages,
      },
    };
  });
}

const LINEAGE = "mock_mau_giao_dien";

/** Dòng mẫu: nút trên dòng có hình nhưng không gọi backend. */
export const isMockRow = (runId: string) => runId.startsWith(`${LINEAGE}/`);

/** Lượt Jetson mẫu cho modal Chi tiết của dòng mẫu (không phải dòng mẫu thì undefined: đọc backend như thường). */
export function mockGate2Runs(runId: string): Gate2Run[] | undefined {
  if (!runId.startsWith(`${LINEAGE}/`)) return undefined;
  const ckpt = runId.split("/")[1];
  const base = {
    model_id: runId,
    bundle_version: `mock-${ckpt}`,
    device: "Jetson AGX Orin 64 GB",
    ros_distro: "jazzy",
    sim_host: "PC RTX 4070 Ti SUPER",
    operator: null,
    seed_first: 100000,
    seed_last: 100049,
    hand_dist_median_m: null,
    react_ms_p95: null,
      latency_budget_ms: 200,
      latency_kind: "legacy",
    notes: null,
  };
  if (ckpt === "045000")
    return [
      {
        ...base,
        run_id: `${ckpt}-b`,
        ran_at: "2026-12-12T09:40:00",
        n: 50,
        k: 46,
        rate: 0.92,
        lo: 0.8116,
        hi: 0.9685,
        failed_seeds: [100004, 100017, 100031, 100046],
        infer_ms_median: 236,
        infer_ms_p95: 412,
        verdict: "fail",
        reasons: ["p95 412 ms vượt ngưỡng 200 ms"],
        notes: "Bundle fp32, chưa bật TensorRT.",
      },
      {
        ...base,
        run_id: `${ckpt}-a`,
        ran_at: "2026-12-11T16:05:00",
        n: 50,
        k: 44,
        rate: 0.88,
        lo: 0.7615,
        hi: 0.9438,
        failed_seeds: [100002, 100009, 100017, 100023, 100038, 100046],
        infer_ms_median: null,
        infer_ms_p95: null,
        verdict: "warn",
        reasons: ["lượt này không ghi độ trễ suy luận trên Jetson: chưa kiểm được p95 ≤ 200 ms"],
      },
    ];
  if (["050000", "055000", "060000", "065000", "070000", "080000"].includes(ckpt))
    return [
      {
        ...base,
        run_id: `${ckpt}-a`,
        ran_at: "2026-12-12T11:20:00",
        n: 50,
        k: 48,
        rate: 0.96,
        lo: 0.8654,
        hi: 0.989,
        failed_seeds: [100012, 100040],
        infer_ms_median: 98,
        infer_ms_p95: 118,
        verdict: "pass",
        reasons: [],
      },
    ];
  return [];
}

type Result = Schema<"ShelfLocalResult">;
type FinalTest = Schema<"ShelfLocalFinalTest">;

const SUITES = ["E01", "E02", "E04", "E07", "E08", "E09", "C1", "C2"];

/** Khoảng Wilson 95% (cùng công thức backend), chỉ dùng cho số giả. */
function wilson(k: number, n: number): [number, number] {
  const z = 1.96;
  const p = k / n;
  const d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

function mockResult(ks: number[], n: number, thr = 0.8): Result {
  const fcOf = (fail: number, m: number) =>
    Object.fromEntries(
      ["FC01", "FC02", "FC03", "FC04", "FC05", "FC06", "FC07", "FC08"].map((c) => [
        c,
        { count: c === "FC03" ? fail : c === "FC08" ? Math.floor(fail / 2) : 0, measured_n: m },
      ]),
    );
  const suites = SUITES.map((suite, i) => {
    const k = ks[i];
    const [lo, hi] = wilson(k, n);
    const state = lo >= thr ? "strong" : hi < thr || k / n < thr ? "weak" : "needs_more";
    return {
      suite, k, n, rate: k / n, lo, hi, state, fc: fcOf(n - k, n), top_fc: k < n ? "FC03" : null,
      weakest: false, rounds: 1, cap_left: 0, slots_left: 0,
    } as Result["suites"][number];
  });
  const worst = suites.reduce((a, b) => (b.k / b.n < a.k / a.n ? b : a));
  worst.weakest = true;
  const K = ks.reduce((a, b) => a + b, 0);
  const N = n * ks.length;
  const [lo, hi] = wilson(K, N);
  const groups = { strong: [] as string[], weak: [] as string[], needs_more: [] as string[], incomplete: [], unsupported: [] };
  for (const x of suites) groups[x.state as "strong" | "weak" | "needs_more"].push(x.suite);
  return {
    key: { task: "shelfpicking_local_data", label: "mock", version: "v2", split: "test", threshold: thr },
    suites,
    groups,
    fc_total: fcOf(N - K, N),
    funnel: [
      { key: "reached", k: N, n: N },
      { key: "closed", k: N, n: N },
      { key: "held", k: N, n: N },
      { key: "lifted", k: K, n: N },
      { key: "handover", k: K, n: N },
    ],
    handover: { k: K, n: N, rate: K / N, lo, hi, in_range_measured: false },
    metrics: { infer_ms_mean: 94, infer_ms_p95: 305, vram_peak_gib: 0.84, gpu_s_per_success: 50 },
    weakest: worst.suite,
    estimate_s_per_trial: 46,
    illustrative: false,
    scoring_version: "fc-v2",
  } as unknown as Result;
}

const FINAL_KS: Record<string, { ks: number[]; n: number; running?: boolean }> = {
  "055000": { ks: [15, 15, 14, 15, 15, 14, 15, 15], n: 15, running: true },
  "060000": { ks: [38, 39, 29, 40, 39, 38, 37, 38], n: 40 },
  "065000": { ks: [40, 40, 39, 40, 40, 40, 39, 40], n: 40 },
  "070000": { ks: [39, 39, 38, 40, 39, 39, 38, 40], n: 40 },
  "080000": { ks: [40, 40, 40, 40, 40, 40, 39, 40], n: 40 },
};

/** Tổng Đánh giá kịch bản của dòng mẫu, đọc từ câu tóm tắt "… 155/160 trial" để hai bước khớp nhau. */
function devTotal(runId: string): { k: number; n: number } {
  const m = SPECS.find((x) => runId.endsWith(`/${x.ckpt}`))?.noise?.[1].match(/(\d+)\/(\d+) trial/);
  return m ? { k: Number(m[1]), n: Number(m[2]) } : { k: 0, n: 0 };
}

/** Final Test mẫu (kèm tổng Đánh giá kịch bản để so) cho dòng mẫu; null = dòng mẫu chưa chạy Final, undefined = dòng thật. */
export function mockFinalTest(runId: string): { ft: FinalTest; dev: { k: number; n: number } } | null | undefined {
  if (!runId.startsWith(`${LINEAGE}/`)) return undefined;
  const spec = FINAL_KS[runId.split("/")[1]];
  if (!spec) return null;
  const result = mockResult(spec.ks, spec.n);
  return {
    ft: {
      freeze: { model_id: runId, frozen_at: "2026-12-12T14:30:00", threshold: 0.8 },
      result,
      job_id: null,
      job_status: spec.running ? "running" : "succeeded",
      trials: spec.ks.length * spec.n,
      can_rerun: false,
    },
    dev: devTotal(runId),
  };
}
