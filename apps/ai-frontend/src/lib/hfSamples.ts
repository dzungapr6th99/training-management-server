/**
 * Kho mẫu public trên Hugging Face theo mẫu chuẩn của lab (spec 011, mục "Mẫu kho Hugging Face"): người dùng mở để xem bố
 * cục, tải về không cần đăng nhập để chuẩn hóa dữ liệu của họ, hoặc thử nhập. Kịch bản test không có ở đây: nó private.
 */
export const HF_ORG = "aia-k5-t005-grasp-transfer";

export type HfSample = {
  repo: string;
  label: string;
  note: string;
  /** Lệnh tải không cần đăng nhập; dataset chỉ tải metadata (khoảng 8 MB) đủ để xem chuẩn. */
  download: string;
  /** Kho model (checkpoint) có URL không kèm `/datasets/`; mặc định là kho dataset. */
  repoType?: "model" | "dataset";
};

const cmd = (name: string, extra = "") =>
  `hf download ${HF_ORG}/${name} --repo-type dataset --local-dir ${name}${extra}`;

export const HF_SAMPLES: Record<"robot" | "scenario" | "dataset" | "checkpoint", HfSample> = {
  robot: {
    repo: `${HF_ORG}/robot-franka_fr3_gripper_isaac-v1`,
    label: "Franka FR3 + Franka Hand",
    note: "embodiment.yaml, URDF, 11 mesh · Apache 2.0",
    download: cmd("robot-franka_fr3_gripper_isaac-v1"),
  },
  scenario: {
    repo: `${HF_ORG}/scenario-shelfpicking_local_data-v2-dev`,
    label: "Kịch bản v2 · dev, gắp hàng trên kệ",
    note: "manifest.json + scenes/ của 8 nhóm cảnh",
    download: cmd("scenario-shelfpicking_local_data-v2-dev"),
  },
  dataset: {
    repo: `${HF_ORG}/shelf-local-pool2000`,
    label: "shelf-local-pool2000 · train",
    note: "LeRobot v3 · 1.727 episode · 1,2 GB; lệnh dưới chỉ tải metadata (khoảng 8 MB)",
    download: cmd("shelf-local-pool2000", ` --include "meta/*" --include "README.md"`),
  },
  checkpoint: {
    repo: `${HF_ORG}/checkpoint-smolvla_franka_shelf_20k`,
    label: "SmolVLA · Franka FR3 gắp hàng trên kệ, 20.000 bước",
    note:
      "pretrained_model/ của LeRobot, 0,9 GB, train trên shelf-local-pool2000: nhập xong chạy được kịch bản chuẩn. " +
      "Checkpoint đời đầu, tỉ lệ thành công còn thấp.",
    download: `hf download ${HF_ORG}/checkpoint-smolvla_franka_shelf_20k --local-dir checkpoint-smolvla_franka_shelf_20k`,
    repoType: "model",
  },
};

export function hfUrl(repo: string, repoType: "model" | "dataset" = "dataset"): string {
  return repoType === "model" ? `https://huggingface.co/${repo}` : `https://huggingface.co/datasets/${repo}`;
}
