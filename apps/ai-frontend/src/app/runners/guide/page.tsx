import { ArrowLeft, BookOpen, CheckCircle2, Cloud, Cpu, HardDrive, Terminal, Wrench } from "lucide-react";
import Link from "next/link";

import { Notice, PageHeader, Tag } from "@/components/app";

export const metadata = {
  title: "Hướng dẫn cài đặt GPU Runner · GraspTransfer",
};

const SAMPLE_TOML = `check_interval = 5

[runner]
name = "rtx4090-cua-toi"
url = "https://c5-app-t005.ngoclong.dev"
token = "gt_run_xxxxxxxxxxxx"
work_dir = "/work"

[huggingface]
token = "hf_xxxxxxxxxxxx"
artifact_repo = "ai20k-team005/grasptransfer-artifacts"`;

const DOCKER_BUILD_CMD = `# Chạy trong thư mục repo P-005 đã clone về máy của bạn
docker build -f Dockerfile.runner --target train -t grasptransfer-runner:train .`;

const DOCKER_RUN_CMD = `# Đặt config.toml vào thư mục ./runner/ rồi mount đúng 1 thư mục /work
mkdir -p ./runner && mv ./config.toml ./runner/config.toml
docker run -d --restart unless-stopped --gpus all --shm-size=8g \\
  --name gt-runner \\
  -v "$(pwd)/runner:/work" \\
  grasptransfer-runner:train`;

const WORKDIR_TREE = `/work/                         ← 1 thư mục duy nhất (mount -v ./runner:/work)
├── config.toml                ← cấu hình runner & Hugging Face
├── cache/                     ← giữ lại giữa các job để không tải lại
│   ├── hf/                    ← HF_HOME (weights & blobs cache)
│   └── datasets/<id>@<rev>/   ← dataset tải từ Hugging Face
└── jobs/
    └── job_<id>/              ← tạm theo từng job (init/, output/) → tự xóa sau khi upload HF xong`;

const COLAB_CELL = `# 1. Cài thư viện cần thiết (chọn Runtime -> Change runtime type -> T4 / L4 / A100 GPU)
!pip install -q lerobot huggingface_hub

# 2. Tải script runner trực tiếp từ server bằng chính Runner Token (không cần clone repo private)
TOKEN = "DAN_TOKEN_CUA_BAN_VAO_DAY"
SERVER = "https://c5-app-t005.ngoclong.dev"
!mkdir -p /content/gt_runner/scripts /content/gt_runner/src/services
!curl -fsSL -H "Authorization: Bearer {TOKEN}" "{SERVER}/api/runners/script" -o /content/gt_runner/scripts/gpu_runner.py
!curl -fsSL -H "Authorization: Bearer {TOKEN}" "{SERVER}/api/runners/hf-sync" -o /content/gt_runner/src/services/hf_sync.py

# 3. Ghi file config.toml
config_toml = f"""
check_interval = 5

[runner]
name = "colab-t4"
url = "{SERVER}"
token = "{TOKEN}"
work_dir = "/content/work"

[huggingface]
token = "DAN_HF_TOKEN_NEU_CO"
artifact_repo = "ai20k-team005/grasptransfer-artifacts"
"""
open("/content/gt_runner/config.toml", "w").write(config_toml.strip())

# 4. Khởi động runner (giữ cell này chạy để nhận job)
!python3 /content/gt_runner/scripts/gpu_runner.py --config /content/gt_runner/config.toml`;

const NATIVE_CMD = `# Trong thư mục repo đã cài sẵn Python 3.11 + LeRobot (hoặc môi trường Isaac Sim)
python3 scripts/gpu_runner.py --config ./config.toml`;

export default function RunnerGuidePage() {
  return (
    <section className="mx-auto grid max-w-4xl gap-8 pb-12">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <PageHeader
          title="Hướng dẫn cài đặt GPU Runner"
          subtitle="Biến máy tính có card NVIDIA, server lab hoặc Google Colab thành máy chạy job huấn luyện cho tài khoản của bạn."
          crumbs={[
            { label: "Hệ thống" },
            { label: "GPU Runner", href: "/runners" },
            { label: "Hướng dẫn" },
          ]}
        />
        <Link
          href="/runners"
          className="inline-flex items-center gap-1.5 rounded-lg border bg-card px-3 py-2 text-xs font-medium hover:bg-accent"
        >
          <ArrowLeft className="size-3.5" />
          Quay lại trang GPU Runner
        </Link>
      </div>

      {/* Tổng quan */}
      <div className="grid gap-3 rounded-xl border bg-card p-5 text-sm">
        <div className="flex items-center gap-2 font-semibold">
          <BookOpen className="size-4 text-primary" />
          Cách hoạt động (giống GitHub Actions / GitLab Runner)
        </div>
        <ul className="m-0 grid list-disc gap-1.5 pl-5 text-muted-foreground">
          <li>
            Mỗi máy GPU chỉ cần chạy <strong>1 tiến trình runner</strong> (qua Docker hoặc Python) kèm file{" "}
            <code className="font-mono text-foreground">config.toml</code>.
          </li>
          <li>
            Runner tự chủ động kết nối ra ngoài tới <code className="font-mono text-foreground">https://c5-app-t005.ngoclong.dev</code>{" "}
            để báo thông số GPU/CPU/RAM và nhận job — <strong>không cần mở port hay cài Cloudflare Tunnel trên máy GPU</strong>.
          </li>
          <li>
            Mỗi token gắn với <strong>tài khoản của bạn</strong>: runner <em>Cá nhân</em> chỉ nhận job do chính bạn gửi; runner{" "}
            <em>Lab</em> (do Admin tạo) nhận job chung của cả nhóm.
          </li>
        </ul>
      </div>

      {/* Bước 1 */}
      <section className="grid gap-3">
        <h2 className="flex items-center gap-2 text-lg font-semibold">
          <Tag tone="info">Bước 1</Tag>
          Tạo runner &amp; tải file <code className="font-mono">config.toml</code>
        </h2>
        <ol className="m-0 grid list-decimal gap-2 pl-5 text-sm text-muted-foreground">
          <li>
            Mở trang{" "}
            <Link href="/runners" className="font-medium text-foreground underline">
              GPU Runner (/runners)
            </Link>
            .
          </li>
          <li>
            Nhập tên gợi nhớ cho máy (vd. <code className="font-mono text-foreground">rtx4090-nha</code> hoặc{" "}
            <code className="font-mono text-foreground">colab-t4</code>), chọn phạm vi <strong>Cá nhân</strong> rồi bấm{" "}
            <strong>Tạo &amp; lấy token</strong>.
          </li>
          <li>
            Bấm nút <strong>Tải config.toml</strong> (token chỉ hiển thị <strong>1 lần duy nhất</strong> lúc tạo; nếu quên, hãy thu hồi
            runner cũ và tạo lại).
          </li>
        </ol>
        <div className="grid gap-1.5">
          <span className="text-xs font-medium text-muted-foreground">Cấu trúc file config.toml:</span>
          <pre className="overflow-x-auto rounded-xl border bg-muted/30 p-4 font-mono text-xs">{SAMPLE_TOML}</pre>
        </div>
      </section>

      {/* Bước 2 */}
      <section className="grid gap-4">
        <h2 className="flex items-center gap-2 text-lg font-semibold">
          <Tag tone="info">Bước 2</Tag>
          Chọn 1 trong 3 cách chạy trên máy GPU
        </h2>

        {/* Cách A: Docker */}
        <div className="grid gap-3 rounded-xl border bg-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-base font-semibold">
              <Cpu className="size-4 text-primary" />
              Cách A — Docker trên máy Linux / Windows WSL2 có GPU NVIDIA
            </h3>
            <Tag tone="pass">Khuyên dùng</Tag>
          </div>
          <p className="m-0 text-sm text-muted-foreground">
            Yêu cầu máy đã cài <strong>Docker</strong> và <strong>NVIDIA Container Toolkit</strong> (kiểm tra nhanh bằng{" "}
            <code className="font-mono text-foreground">docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi</code>
            ).
          </p>
          <div className="grid gap-1.5">
            <span className="text-xs font-medium">1) Build image (chỉ cần làm 1 lần trên máy):</span>
            <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{DOCKER_BUILD_CMD}</pre>
          </div>
          <div className="grid gap-1.5">
            <span className="text-xs font-medium">
              2) Đặt file <code className="font-mono">config.toml</code> vào <code className="font-mono">./runner/</code> và chạy container (chỉ cần mount đúng 1 thư mục <code className="font-mono">/work</code>):
            </span>
            <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{DOCKER_RUN_CMD}</pre>
          </div>
          <div className="grid gap-1.5">
            <span className="text-xs font-medium">Cấu trúc thư mục <code className="font-mono">/work</code> bên trong runner:</span>
            <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{WORKDIR_TREE}</pre>
          </div>
          <p className="m-0 text-xs text-muted-foreground">
            Xem log bất cứ lúc nào bằng <code className="font-mono text-foreground">docker logs -f gt-runner</code>. Dừng bằng{" "}
            <code className="font-mono text-foreground">docker rm -f gt-runner</code>.
          </p>
        </div>

        {/* Cách B: Google Colab */}
        <div className="grid gap-3 rounded-xl border bg-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-base font-semibold">
              <Cloud className="size-4 text-primary" />
              Cách B — Dùng GPU miễn phí / Pro trên Google Colab
            </h3>
            <Tag tone="info">Nhanh nhất</Tag>
          </div>
          <p className="m-0 text-sm text-muted-foreground">
            Mở một notebook mới trên Google Colab → chọn <strong>Runtime → Change runtime type → T4 / L4 / A100 GPU</strong> → dán
            và chạy ô code sau:
          </p>
          <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{COLAB_CELL}</pre>
        </div>

        {/* Cách C: Native Python */}
        <div className="grid gap-3 rounded-xl border bg-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-base font-semibold">
              <Terminal className="size-4 text-primary" />
              Cách C — Chạy trực tiếp bằng Python (máy lab đã có sẵn LeRobot / Isaac Sim)
            </h3>
          </div>
          <p className="m-0 text-sm text-muted-foreground">
            Không cần Docker. Kích hoạt môi trường Python đã cài <code className="font-mono text-foreground">lerobot</code> (và{" "}
            <code className="font-mono text-foreground">ISAAC_SIM_PATH</code> nếu máy có Isaac Sim), đặt{" "}
            <code className="font-mono text-foreground">config.toml</code> cùng thư mục rồi chạy:
          </p>
          <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{NATIVE_CMD}</pre>
        </div>
      </section>

      {/* Bước 3: Hugging Face */}
      <section className="grid gap-3">
        <h2 className="flex items-center gap-2 text-lg font-semibold">
          <Tag tone="info">Bước 3</Tag>
          Đồng bộ dataset &amp; checkpoint qua Hugging Face Hub (tùy chọn nhưng nên bật)
        </h2>
        <div className="grid gap-2 rounded-xl border bg-card p-5 text-sm text-muted-foreground">
          <p className="m-0">
            Khi runner chạy ở máy khác server web, điền mục <code className="font-mono text-foreground">[huggingface]</code> trong{" "}
            <code className="font-mono text-foreground">config.toml</code> để runner tự tải dataset và đẩy checkpoint trực tiếp lên
            Hugging Face Hub (không tốn băng thông server):
          </p>
          <ul className="m-0 grid list-disc gap-1 pl-5">
            <li>
              Tạo <strong>Fine-grained Access Token</strong> trên Hugging Face (chỉ cấp quyền Write cho đúng repo artifact của nhóm).
            </li>
            <li>
              Điền vào <code className="font-mono text-foreground">token</code> và{" "}
              <code className="font-mono text-foreground">artifact_repo</code> trong <code className="font-mono text-foreground">config.toml</code>.
            </li>
            <li>
              <HardDrive className="mr-1 inline size-3.5" />
              <strong>Lưu ý quota gói Free:</strong> Repo <em>private</em> giới hạn tổng <strong>100 GB</strong> (chỉ nên để private dữ
              liệu/test bí mật của lab; dữ liệu thường có thể để public hoặc dọn checkpoint trung gian cũ).
            </li>
          </ul>
        </div>
      </section>

      {/* Bước 4: Kiểm tra */}
      <section className="grid gap-3">
        <h2 className="flex items-center gap-2 text-lg font-semibold">
          <Tag tone="pass">Bước 4</Tag>
          Kiểm tra kết nối &amp; gửi job
        </h2>
        <div className="grid gap-2 rounded-xl border bg-card p-5 text-sm text-muted-foreground">
          <p className="m-0 flex items-start gap-2">
            <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-emerald-600" />
            <span>
              Quay lại{" "}
              <Link href="/runners" className="font-medium text-foreground underline">
                /runners
              </Link>
              : máy của bạn sẽ hiện chấm xanh <strong>Sẵn sàng (trống)</strong> cùng đúng tên GPU, VRAM trống, CPU, RAM và ổ đĩa.
            </span>
          </p>
          <p className="m-0 flex items-start gap-2">
            <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-emerald-600" />
            <span>
              Khi tạo job ở màn{" "}
              <Link href="/train" className="font-medium text-foreground underline">
                Huấn luyện
              </Link>
              , chọn nơi chạy là <strong>GPU Runner</strong> → runner đang trống của bạn sẽ tự nhặt job trong vòng 5 giây.
            </span>
          </p>
        </div>
      </section>

      {/* Xử lý lỗi */}
      <section className="grid gap-3">
        <h2 className="flex items-center gap-2 text-lg font-semibold">
          <Wrench className="size-4 text-muted-foreground" />
          Lỗi hay gặp &amp; cách xử lý nhanh
        </h2>
        <div className="overflow-x-auto rounded-xl border bg-card">
          <table className="w-full text-left text-sm">
            <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
              <tr>
                <th className="px-4 py-2.5 font-medium">Hiện tượng</th>
                <th className="px-4 py-2.5 font-medium">Nguyên nhân &amp; cách sửa</th>
              </tr>
            </thead>
            <tbody className="divide-y text-xs">
              <tr>
                <td className="px-4 py-3 font-medium">PyTorch DataLoader crash giữa chừng trong Docker</td>
                <td className="px-4 py-3 text-muted-foreground">
                  Thiếu shared memory (<code className="font-mono">/dev/shm</code> mặc định chỉ 64 MB). Bắt buộc thêm cờ{" "}
                  <code className="font-mono text-foreground">--shm-size=8g</code> khi chạy <code className="font-mono">docker run</code>.
                </td>
              </tr>
              <tr>
                <td className="px-4 py-3 font-medium">Runner báo &ldquo;Không có GPU NVIDIA&rdquo;</td>
                <td className="px-4 py-3 text-muted-foreground">
                  Quên cờ <code className="font-mono text-foreground">--gpus all</code>, chưa cài NVIDIA Container Toolkit, hoặc đang
                  chạy Docker trên Mac (Docker Desktop trên Mac chạy Linux VM nên không dùng được Apple MPS — hãy chạy native nếu trên
                  Mac).
                </td>
              </tr>
              <tr>
                <td className="px-4 py-3 font-medium">Trạng thái chuyển sang Ngoại tuyến</td>
                <td className="px-4 py-3 text-muted-foreground">
                  Server không nhận được heartbeat quá 90 giây (máy tắt, Colab hết phiên, hoặc rớt mạng). Chạy lại container/cell là
                  tự xanh lại.
                </td>
              </tr>
              <tr>
                <td className="px-4 py-3 font-medium">Log báo HTTP 401</td>
                <td className="px-4 py-3 text-muted-foreground">
                  Token trong <code className="font-mono">config.toml</code> bị sai hoặc đã bị thu hồi trên web. Tạo runner mới và thay{" "}
                  <code className="font-mono">config.toml</code>.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <Notice>
          Mẹo: Khi chạy test nội bộ trên cùng máy Mac với backend local, sửa dòng{" "}
          <code className="font-mono">url = &quot;http://host.docker.internal:8000&quot;</code> trong{" "}
          <code className="font-mono">config.toml</code> (nếu chạy trong Docker) hoặc{" "}
          <code className="font-mono">http://localhost:8000</code> (nếu chạy Python trực tiếp).
        </Notice>
      </section>
    </section>
  );
}
