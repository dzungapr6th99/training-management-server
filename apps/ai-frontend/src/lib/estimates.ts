import type { Schema } from "@/lib/api/client";

/**
 * Ước lượng thời gian job trước khi gửi, từ số đo của các lần chạy trước trên máy này (`GET /api/estimates`).
 * Luôn là khoảng (thấp nhất – cao nhất của các lần đã chạy) kèm số lần chạy làm căn cứ; không có số đo thì nói thẳng
 * "chưa có số đo", không tự đoán. Không tính kích thước dataset.
 */
export type Estimates = Schema<"JobEstimates">;

/** Một dòng của ô ước lượng: khoảng phút (null = chưa có số đo) và căn cứ. */
export type EstimateLine = { label: string; low: number | null; high: number | null; basis: string };

/** Giới hạn của bản demo (`GET /api/features`); null khi không phải demo. */
export type DemoLimits = { gpuMinutes: number; maxTrainSteps: number; maxTrainBatch: number } | null;

export function demoLimits(f: Schema<"Features"> | undefined): DemoLimits {
  if (!f?.demo || f.gpu_minutes == null) return null;
  return { gpuMinutes: f.gpu_minutes, maxTrainSteps: f.max_train_steps ?? 0, maxTrainBatch: f.max_train_batch ?? 0 };
}

const runs = (n: number) => `${n} lần chạy trước`;

/** Train `steps` bước + chấm validation sau đó. */
export function trainEstimate(
  est: Estimates | undefined,
  robot: string | null | undefined,
  modelType: string,
  steps: number,
): EstimateLine[] {
  const rate = est?.train_step_seconds.find((r) => r.robot_id === robot && r.model_type === modelType);
  const lines: EstimateLine[] = [
    rate
      ? {
          label: `Train ${steps.toLocaleString("vi-VN")} bước`,
          low: (rate.low * steps) / 60,
          high: (rate.high * steps) / 60,
          basis: `${rate.low.toFixed(2)}–${rate.high.toFixed(2)} s/bước, ${runs(rate.n)} của robot và kiến trúc này`,
        }
      : {
          label: `Train ${steps.toLocaleString("vi-VN")} bước`,
          low: null,
          high: null,
          basis: "chưa có lần train nào của robot và kiến trúc này",
        },
  ];
  const v = est?.validate_minutes;
  lines.push(
    v
      ? { label: "Chấm validation sau đó", low: v.low, high: v.high, basis: runs(v.n) }
      : { label: "Chấm validation sau đó", low: null, high: null, basis: "chưa có số đo" },
  );
  return lines;
}

/** Sinh dataset: dùng tốc độ thực tế từ lịch sử (`generate_episode_seconds`) nếu có, chưa có thì fallback hằng số. */
export function generateEstimate(
  est: Estimates | undefined,
  task: string,
  count: number,
  fallbackMinutes: number,
  fallbackBasis: string,
): EstimateLine[] {
  const rate = est?.generate_episode_seconds?.find((r) => r.task_id === task);
  const label =
    task === "franka_shelf_pick" || task === "shelfpicking_local_data"
      ? "Sinh dataset Franka shelf"
      : "Sinh dataset ORCA (2 worker)";
  if (rate) {
    return [
      {
        label,
        low: (rate.low * count) / 60,
        high: (rate.high * count) / 60,
        basis: `${rate.low.toFixed(1)}–${rate.high.toFixed(1)} s/demo, ${runs(rate.n)} của tác vụ này`,
      },
    ];
  }
  return [{ label, low: fallbackMinutes, high: fallbackMinutes, basis: fallbackBasis }];
}

/** Test sim theo quy trình kiểm (dừng sớm: ít nhất `max_fails + 1` lượt) + kiểm tra trên thiết bị nếu bắt buộc. */
export function checkEstimate(
  est: Estimates | undefined,
  task: string | undefined,
  flow: { sim: { episodes: number; min_pass: number; early_stop?: boolean }; gate2: { required?: boolean } } | undefined,
): EstimateLine[] {
  if (!flow) return [];
  const rate = est?.sim_episode_seconds.find((r) => r.task_id === task);
  const most = flow.sim.episodes;
  const least = flow.sim.early_stop === false ? most : Math.min(most, most - flow.sim.min_pass + 1);
  const lines: EstimateLine[] = [
    rate
      ? {
          label: least < most ? `Test sim ${least}–${most} lượt (dừng sớm khi chắc chắn không đạt)` : `Test sim ${most} lượt`,
          low: (rate.low * least) / 60,
          high: (rate.high * most) / 60,
          basis: `${(rate.low / 60).toFixed(1)}–${(rate.high / 60).toFixed(1)} phút / lượt, ${runs(rate.n)} của tác vụ này`,
        }
      : { label: `Test sim ${most} lượt`, low: null, high: null, basis: "chưa có lần test sim nào của tác vụ này" },
  ];
  if (flow.gate2.required !== false)
    lines.push({ label: "Kiểm tra trên thiết bị (Jetson)", low: null, high: null, basis: "chưa có số đo" });
  return lines;
}

/** "11–15 phút", "2,5–4,1 giờ". */
export function formatMinutes(low: number, high: number): string {
  const fmt = (m: number, unit: number) => (m / unit).toLocaleString("vi-VN", { maximumFractionDigits: unit > 1 ? 1 : 0 });
  if (high < 90) {
    const a = Math.max(1, Math.round(low));
    const b = Math.max(1, Math.round(high));
    return a === b ? `~${a} phút` : `${a}–${b} phút`;
  }
  const a = fmt(low, 60);
  const b = fmt(high, 60);
  return a === b ? `~${a} giờ` : `${a}–${b} giờ`;
}

/** Tổng các dòng có số đo; `partial` khi có dòng chưa có số đo. */
export function total(lines: EstimateLine[]): { low: number; high: number; partial: boolean } | null {
  const known = lines.filter((l) => l.low != null && l.high != null);
  if (!known.length) return null;
  return {
    low: known.reduce((s, l) => s + (l.low ?? 0), 0),
    high: known.reduce((s, l) => s + (l.high ?? 0), 0),
    partial: known.length < lines.length,
  };
}
