import type { Schema } from "@/lib/api/client";
import { type RunLineage, runIdOf } from "@/lib/runLineage";

export type DatasetOption = {
  id: string;
  robot: string | null | undefined;
  episodes: number | null | undefined;
  /** Nhãn kiểm tra dữ liệu không đạt (từ backend); có thì không chọn được (UI flow v5: sửa dữ liệu trước). */
  blocked: string | null;
  /** ADR-015: train trên bộ validation chỉ cảnh báo, không chặn. */
  split?: "train" | "validation" | null;
  seed_first?: number | null;
  seed_last?: number | null;
  randomize?: boolean | null;
  state_dim?: number | null;
  action_dim?: number | null;
  task_id?: string | null;
  /** Cho thẻ "màn" ở bộ chọn dataset: lượng dữ liệu, số câu lệnh khác nhau, camera (ảnh bìa lấy từ video camera). */
  frames?: number | null;
  fps?: number | null;
  n_tasks?: number | null;
  cameras?: string[] | null;
  size_bytes?: number | null;
  /**
   * Theo loại model (act / smolvla / turbovla): val loss thấp nhất của các run đã train trên dataset này (job validate xong); làm
   * "sao" của thẻ theo loại model đang chọn. Val loss hai loại tính khác nhau, không so chéo.
   */
  best_validation?: Record<string, Schema<"BestValidation">> | null;
};
/** Loại model train được từ web; TurboVLA chạy ở môi trường Python riêng (STUDIO_TURBOVLA_PYTHON). */
export const TRAINABLE: readonly string[] = ["act", "smolvla", "turbovla"];
export type ModelType = "act" | "smolvla" | "turbovla";

/** Checkpoint có thể làm điểm bắt đầu khi huấn luyện tiếp (ADR-016). */
export type CheckpointOption = {
  id: string;
  model_type: ModelType;
  state_dim?: number | null;
  action_dim?: number | null;
  status?: string | null;
  /** Dataset checkpoint đã học: chọn sẵn khi train tiếp, nếu còn dùng được. */
  dataset_id?: string | null;
  robot_id?: string | null;
  /** Lượt huấn luyện và bước, để bộ chọn gom theo lượt. */
  run_id?: string | null;
  checkpoint?: string | null;
  /** Val loss của checkpoint (job validate của run); null = chưa chấm. */
  val_loss?: number | null;
  /** Tên đặt trên web (nếu có). */
  name?: string | null;
  /** Dòng model (`/api/lineages`) và thứ tự run trong dòng: có thì bộ chọn gom theo dòng thay vì theo từng run. */
  lineage_id?: string | null;
  lineage_name?: string | null;
  run_no?: number | null;
  /** Checkpoint mà run của checkpoint này train tiếp từ đó: có thì bộ chọn vẽ nhánh. */
  parent_model_id?: string | null;
};
/** Robot (thiết kế) chọn đầu tiên: lọc dataset và checkpoint bên dưới. */
export type RobotOption = {
  id: string;
  name: string;
  n_datasets: number;
  kind?: string | null;
  urdf?: string | null;
  status?: string | null;
  source?: string | null;
};

/**
 * Lựa chọn cho form huấn luyện của cổng vào (`GatewayTrainForm`), dựng từ dữ liệu backend. Form ở lab
 * (`jobs/new/TrainJobForm`) giữ kiểu và cách dựng riêng của nó: hai form tách hẳn.
 */
export function datasetOptions(datasets: Schema<"DatasetSummary">[]) {
  return datasets.map((d) => ({
    id: d.id,
    robot: d.robot_id,
    episodes: d.episodes,
    blocked: d.data_check?.status === "fail" ? d.data_check.label : null,
    split: d.split,
    seed_first: d.seed_first,
    seed_last: d.seed_last,
    randomize: d.randomize,
    state_dim: d.state_dim,
    action_dim: d.action_dim,
    task_id: d.task_id,
    frames: d.frames,
    fps: d.fps,
    n_tasks: d.n_tasks,
    cameras: d.cameras,
    size_bytes: d.size_bytes,
    best_validation: d.best_validation,
  }));
}

/** Không có bộ validation đi cùng: giữ lại phần này của episode (rải đều) làm validation, không train trên đó. */
export const HOLDOUT = 0.1;

/** Số episode giữ lại, như `holdout_episodes` của backend; 0 khi dataset quá nhỏ để giữ lại. */
export function holdoutCount(episodes: number | null | undefined): number {
  const n = episodes ?? 0;
  const k = Math.ceil(n * HOLDOUT);
  return n >= 2 && k >= 1 && k < n ? k : 0;
}

/**
 * Bộ validation đi cùng một bộ huấn luyện (DB chưa ghi cặp, nên suy ra): (1) tên của bộ validation = tên bộ huấn luyện
 * chèn "val" (vd `..._v3_all` ↔ `..._v3val_all`, `..._v3c_all` ↔ `..._v3valc_all`); (2) không có thì bộ validation cùng tác
 * vụ, robot, số chiều và cùng đuôi (`_all`, `_chips`…), ưu tiên tên giống nhất; (3) không có thì null.
 */
export function validationFor(train: DatasetOption, validations: DatasetOption[]): DatasetOption | null {
  const exact = validations.find((v) => v.id.replace("val", "") === train.id);
  if (exact) return exact;
  const tail = (id: string) => id.split("_").pop();
  const same = validations.filter(
    (v) =>
      v.task_id === train.task_id &&
      v.robot === train.robot &&
      v.state_dim === train.state_dim &&
      v.action_dim === train.action_dim &&
      tail(v.id) === tail(train.id),
  );
  const common = (a: string, b: string) => {
    let i = 0;
    while (i < a.length && a[i] === b[i]) i++;
    return i;
  };
  return same.sort((a, b) => common(b.id, train.id) - common(a.id, train.id))[0] ?? null;
}

/** Checkpoint train tiếp được; có `lineage` (`loadRunLineage`) thì bộ chọn gom theo dòng model và vẽ cây "Lần N". */
export function checkpointOptions(models: Schema<"ModelSummary">[], lineage?: RunLineage): CheckpointOption[] {
  return models
    .filter((m) => TRAINABLE.includes(m.model_type ?? ""))
    .map((m) => ({
      id: m.id,
      model_type: m.model_type as ModelType,
      state_dim: m.state_dim,
      action_dim: m.action_dim,
      status: m.status,
      dataset_id: m.dataset_id,
      robot_id: m.robot_id,
      run_id: m.run_id,
      checkpoint: m.checkpoint,
      val_loss: m.val_loss,
      name: m.name,
      ...lineage?.[runIdOf(m)],
    }));
}

/**
 * Robot cổng vào cho train: robot có trạng thái "active" trong DB (bảng `robot`, sửa ở trang robot, lưu ở `robot_user`
 * nên không mất khi lập chỉ mục lại), cộng robot người dùng tự tải thiết kế lên (source "user", tải lên mặc định là
 * "design"). Bản mẫu / bộ phận / ý tưởng có sẵn trong registry (design, component, concept, deprecated) không hiện.
 * Bản công khai (DB riêng) đặt robot nào "active" thì cổng vào mời train robot đó, vd. một robot đơn giản dựng sẵn thay
 * cho thiết kế của nhóm, mà không cần sửa code. Không có robot "active" nào thì form không lọc theo robot.
 */
export function offeredRobots(robots: Schema<"RobotSummary">[]): RobotOption[] {
  return robotOptions(robots).filter((r) => r.status === "active" || r.source === "user");
}

/** Robot (thiết kế) để chọn đầu tiên; bỏ robot ẩn. Số dataset để biết robot nào train được; URDF để dựng ảnh chụp. */
export function robotOptions(robots: Schema<"RobotSummary">[]): RobotOption[] {
  return robots.map((r) => ({
    id: r.id,
    name: r.name ?? r.id,
    n_datasets: r.n_datasets,
    kind: r.kind,
    urdf: r.assets?.urdf ?? null,
    status: r.status,
    source: r.source,
  }));
}
