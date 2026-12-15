import {
  ArrowRight,
  Ban,
  ClipboardCheck,
  Database,
  FlaskConical,
  Gauge,
  ShieldAlert,
  UserRound,
  type LucideIcon,
} from "lucide-react";
import Link from "next/link";

import { PageHeader } from "@/components/app";
import { ChainLegend } from "@/components/CheckChain";
import { STEP_LOOK } from "@/components/PipelineStepper";
import { pipelineStatus } from "@/lib/review";
import { cn } from "@/lib/utils";

/**
 * Hướng dẫn sử dụng: luồng chính theo bốn nhóm của menu, ý nghĩa thanh tiến trình và dải chuỗi kiểm tra, vai trò,
 * cách đọc số và thuật ngữ.
 * Trang tĩnh, không gọi backend. Giữ khớp với các màn khi thêm / đổi tính năng.
 */

type Stage = {
  n: number;
  title: string;
  icon: LucideIcon;
  intro: string;
  steps: React.ReactNode[];
  links: { href: string; label: string }[];
};

const STAGES: Stage[] = [
  {
    n: 1,
    title: "Chuẩn bị",
    icon: Database,
    intro: "Kiểm tra robot, tác vụ và dữ liệu trước khi tốn giờ GPU.",
    steps: [
      <>
        <b>Robot</b>: xem robot có đủ URDF và USD chưa (thiếu một trong hai thì không chạy được trong sim). Trang robot có mô
        hình 3D để kéo từng khớp, và bảng so giới hạn, vận tốc, lực giữa URDF, USD và giới hạn lúc chạy sim.
      </>,
      <>
        <b>Tác vụ</b>: việc robot phải làm (ví dụ gắp khối theo màu) và tiêu chí thành công.
      </>,
      <>
        <b>Bộ dữ liệu</b>: chọn bộ dữ liệu cho robot đó. Bộ dữ liệu thiếu thống kê chuẩn hóa thì không dùng để huấn luyện
        được.
      </>,
    ],
    links: [
      { href: "/robots", label: "Robot" },
      { href: "/tasks", label: "Tác vụ" },
      { href: "/datasets", label: "Bộ dữ liệu" },
    ],
  },
  {
    n: 2,
    title: "Huấn luyện",
    icon: Gauge,
    intro: "Gửi job huấn luyện; mỗi lần chỉ một job chạy, job sau chờ trong hàng.",
    steps: [
      <>
        Ở <b>Hàng chờ</b>, bấm <b>Chạy huấn luyện mới</b>: chọn bộ dữ liệu, kiến trúc (ACT, SmolVLA hoặc TurboVLA), số bước, batch,
        tên lượt.
      </>,
      <>
        Trước khi train thật, app chạy thử vài chục bước để ước lượng GPU-giờ. Vượt ngân sách thì job bị chặn kèm lý do và
        số bước tối đa nên đặt.
      </>,
      <>
        Theo dõi log ở trang job. Xong thì <b>Lượt huấn luyện</b> có đường loss và các checkpoint. Loss giảm chưa có nghĩa
        là robot làm được: checkpoint vẫn phải qua chuỗi kiểm tra.
      </>,
    ],
    links: [
      { href: "/jobs", label: "Hàng chờ" },
      { href: "/jobs/new", label: "Chạy huấn luyện mới" },
      { href: "/training", label: "Lượt huấn luyện" },
    ],
  },
  {
    n: 3,
    title: "Đánh giá",
    icon: FlaskConical,
    intro: "Mỗi checkpoint qua các bước kiểm tra; thanh tiến trình ở đầu trang model cho biết đang ở đâu.",
    steps: [
      <>
        <b>Kiểm tra tĩnh</b> (không cần sim) tự chạy khi mở trang model: số chiều state / action, camera, asset sim, giới hạn
        khớp, chuẩn hóa của checkpoint. Không đạt thì các bước sau không được chạy.
      </>,
      <>
        <b>Đánh giá</b>: tỉ lệ thành công trong sim theo seed cố định, kèm khoảng tin cậy.
      </>,
      <>
        <b>Kiểm tra độ bền</b>: đánh giá lại dưới nhiễu ảnh, nhiễu cảm biến, độ trễ… để tìm điểm yếu. Hiện chưa có nút gửi
        trên giao diện: kỹ sư gửi job qua API, báo cáo hiện ở đây khi chạy.
      </>,
      <>
        <b>Kiểm tra trên thiết bị</b>: model chạy trên Jetson, sim chạy trên máy chủ. Lượt chạy làm ngoài app; kết quả xem
        ở <Link href="/evals/gate2">Kiểm tra trên thiết bị</Link>: đạt khi success ≥ 80% và độ trễ p95 trong ngưỡng của kiến trúc (theo số bước dự phòng của chunk).
      </>,
    ],
    links: [
      { href: "/models", label: "Model" },
      { href: "/evals", label: "Lượt đánh giá" },
    ],
  },
  {
    n: 4,
    title: "Quyết định",
    icon: ClipboardCheck,
    intro: "Người duyệt đọc bằng chứng và quyết định checkpoint có được thử trên robot thật hay không.",
    steps: [
      <>
        Đăng nhập bằng tài khoản là <b>người duyệt</b> của nhóm sở hữu checkpoint, mở <b>Duyệt</b> rồi chọn checkpoint.
      </>,
      <>
        Chọn <b>Đồng ý</b>, <b>Từ chối</b> hoặc <b>Vượt cảnh báo</b>. Từ chối và vượt cảnh báo bắt buộc ghi lý do. Kiểm tra
        tĩnh không đạt thì không Đồng ý thẳng được; kiểm tra trên thiết bị không đạt thì chỉ được Từ chối.
      </>,
      <>Quyết định chỉ được ghi lại, kèm người duyệt và thời điểm; app không gửi lệnh nào tới robot.</>,
    ],
    links: [{ href: "/review", label: "Duyệt" }],
  },
];

const LEGEND: { status: string; meaning: string }[] = [
  { status: "pass", meaning: "Mọi kiểm tra đã chạy đều đạt." },
  { status: "warn", meaning: "Đạt nhưng có cảnh báo: không chặn, người duyệt cần đọc lý do." },
  { status: "fail", meaning: "Không đạt: các bước sau không được chạy." },
  { status: "done", meaning: "Đã có báo cáo độ bền. Đây là phép đo, không có ngưỡng đạt / không đạt." },
  { status: "incomplete", meaning: "Còn kiểm tra chưa chạy, hoặc báo cáo đang chạy dở." },
  { status: "pending", meaning: "Chờ người duyệt quyết định." },
  { status: "unavailable", meaning: "Chưa có kết quả (ví dụ checkpoint chưa chạy kiểm tra trên thiết bị)." },
  { status: "not_run", meaning: "Không được chạy vì một bước trước không đạt." },
];

const TERMS: { term: string; text: string }[] = [
  { term: "Checkpoint", text: "Trạng thái của model tại một bước huấn luyện. Đây là thứ được kiểm tra và duyệt." },
  { term: "Policy", text: "Model điều khiển robot: nhận ảnh camera và trạng thái khớp, trả ra lệnh khớp." },
  { term: "State / action", text: "Góc các khớp robot đọc được (state) và góc khớp model ra lệnh (action)." },
  { term: "URDF", text: "File mô tả cơ khí của robot: các khâu, khớp, giới hạn khớp, khối lượng. Là chuẩn của robot thật." },
  { term: "USD", text: "File cảnh mà sim Isaac nạp: robot (chuyển từ URDF) cùng bàn, vật, camera, ánh sáng, vật lý." },
  { term: "Sim", text: "Mô phỏng (Isaac Sim). Kết quả trong sim không phải tỉ lệ thành công ngoài robot thật." },
  { term: "Jetson", text: "Máy tính nhúng gắn với robot; khi kiểm tra trên thiết bị, model chạy trên Jetson như khi triển khai thật." },
  { term: "Suite", text: "Một bộ lần thử cùng điều kiện, ví dụ 20 lần thử với ảnh bị mờ." },
  { term: "Suite chuẩn", text: "Suite không thêm nhiễu; các suite khác được so với nó." },
  { term: "Ngoài dải", text: "Mức nhiễu nằm ngoài khoảng mà dữ liệu huấn luyện đã có." },
  {
    term: "Wilson 95%",
    text: "Khoảng tin cậy của tỉ lệ thành công. Ít lần thử thì khoảng rộng: 20/20 lần thành công thì tỉ lệ thật vẫn có thể chỉ khoảng 84%.",
  },
  { term: "Loss", text: "Sai số lúc huấn luyện. Loss thấp không đảm bảo robot làm được việc." },
];

function StatusDot({ status }: { status: string }) {
  const look = STEP_LOOK[status] ?? STEP_LOOK.unavailable;
  const Icon = look.icon;
  return (
    <span className={cn("grid size-7 shrink-0 place-items-center rounded-full", look.dot)}>
      <Icon className="size-3.5" strokeWidth={2.5} aria-hidden />
    </span>
  );
}

export default function GuidePage() {
  return (
    <section className="max-w-5xl">
      <PageHeader
        title="Hướng dẫn sử dụng"
        subtitle="App đưa một checkpoint qua các bước kiểm tra trước khi thử trên robot thật, rồi để người duyệt quyết định."
        crumbs={[{ label: "Hướng dẫn sử dụng" }]}
      />

      <h2 className="mt-2">Luồng chính</h2>
      <p className="mb-4 text-sm text-muted-foreground">Bốn nhóm trong menu bên trái đi theo đúng thứ tự này.</p>
      <ol className="grid gap-4 md:grid-cols-2">
        {STAGES.map((s) => (
          <li key={s.n} className="flex flex-col rounded-xl border bg-card p-5 shadow-xs">
            <div className="mb-3 flex items-center gap-3">
              <span className="grid size-9 place-items-center rounded-lg bg-primary/10 text-primary">
                <s.icon className="size-4.5" aria-hidden />
              </span>
              <div>
                <div className="font-mono text-xs text-muted-foreground">Bước {s.n}</div>
                <div className="font-semibold">{s.title}</div>
              </div>
            </div>
            <p className="mb-3 text-sm text-muted-foreground">{s.intro}</p>
            <ul className="mb-4 grid list-disc gap-2 pl-5 text-sm leading-relaxed">
              {s.steps.map((step, i) => (
                <li key={i}>{step}</li>
              ))}
            </ul>
            <div className="mt-auto flex flex-wrap gap-2">
              {s.links.map((l) => (
                <Link
                  key={l.href}
                  href={l.href}
                  className="inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-muted hover:no-underline"
                >
                  {l.label} <ArrowRight className="size-3" aria-hidden />
                </Link>
              ))}
            </div>
          </li>
        ))}
      </ol>

      <h2>Đọc thanh tiến trình của checkpoint</h2>
      <p className="mb-4 text-sm text-muted-foreground">
        Đầu trang checkpoint, trang duyệt và báo cáo độ bền có thanh năm bước: Dữ liệu → Kiểm tra tĩnh → Kiểm tra độ
        bền → Kiểm tra trên thiết bị → Duyệt. Bấm vào một bước để sang trang của bước đó.
      </p>
      <div className="grid gap-2 rounded-xl border bg-card p-4 shadow-xs sm:grid-cols-2">
        {LEGEND.map((l) => (
          <div key={l.status} className="flex items-center gap-3 py-1">
            <StatusDot status={l.status} />
            <div className="text-sm">
              <span className="font-medium">{pipelineStatus(l.status).label}</span>
              <span className="text-muted-foreground"> · {l.meaning}</span>
            </div>
          </div>
        ))}
      </div>

      <h2>Đọc dải chuỗi kiểm tra trong các bảng</h2>
      <p className="mb-4 max-w-[60ch] text-sm text-pretty text-muted-foreground">
        Duyệt, Lượt đánh giá, Model và Lượt huấn luyện vẽ mỗi checkpoint thành một dải năm nút theo thứ tự đánh
        giá: Kiểm tra tĩnh → Trong sim → Độ bền → Trên thiết bị → Duyệt. Dải này khác thanh tiến trình ở trên: không có bước
        Dữ liệu (đã nằm trong kiểm tra tĩnh) và có bước Trong sim (test sim ở điều kiện chuẩn). Đoạn nối tô màu khi bước
        trước đã qua; bước đang ở có viền. Câu bên cạnh nói checkpoint đang ở đâu, ví dụ &quot;Dừng ở kiểm tra tĩnh&quot;,
        &quot;Tiếp theo: độ bền&quot;, &quot;Xong các bước, chờ duyệt&quot;. Tab lọc: Chờ quyết định (qua đủ các bước), Bị
        chặn (một bước không đạt, hoặc kiểm tra tĩnh chưa kiểm đủ nên chưa Đồng ý thẳng được), Đang chạy, Chưa chạy hết,
        Đã quyết định.
      </p>
      <div className="rounded-xl border bg-card p-4 shadow-xs">
        <ChainLegend />
      </div>

      <h2>Vai trò</h2>
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border bg-card p-5 shadow-xs">
          <div className="mb-2 flex items-center gap-2 font-semibold">
            <UserRound className="size-4 text-primary" aria-hidden /> Kỹ sư
          </div>
          <p className="text-sm leading-relaxed text-muted-foreground">
            Chuẩn bị dữ liệu, chạy huấn luyện và đánh giá, đọc kết quả chuỗi kiểm tra. Không ghi được quyết định duyệt.
          </p>
        </div>
        <div className="rounded-xl border bg-card p-5 shadow-xs">
          <div className="mb-2 flex items-center gap-2 font-semibold">
            <ClipboardCheck className="size-4 text-review" aria-hidden /> Người duyệt
          </div>
          <p className="text-sm leading-relaxed text-muted-foreground">
            Đọc bằng chứng và ghi quyết định cho checkpoint của nhóm mình. Quyền duyệt theo nhóm, quản lý nhóm cấp ở trang Tài
            khoản. Chưa bật đăng nhập thì app không kiểm quyền: đừng mở app ra mạng chung.
          </p>
        </div>
      </div>

      <h2>Đọc số liệu cho đúng</h2>
      <ul className="grid list-disc gap-2 pl-5 text-sm leading-relaxed">
        <li>
          Mọi tỉ lệ thành công đi kèm số lần thử và khoảng Wilson 95%. Trên thanh tỉ lệ, phần đậm là tỉ lệ, dải nhạt là
          khoảng tin cậy.
        </li>
        <li>
          Báo cáo mức <b>Sàng lọc</b> (20 lần thử mỗi suite) để tìm điểm yếu, chưa đủ để kết luận. Muốn kết luận cần mức{" "}
          <b>Xác nhận</b> (81 lần thử trở lên).
        </li>
        <li>Các suite dùng chung seed, nên so được với suite chuẩn từng lần thử một.</li>
        <li>Mọi số lấy từ backend; giao diện không tự tính. Kết quả trong sim là kết quả sim, không suy ra ngoài thật.</li>
      </ul>

      <h2>Thuật ngữ</h2>
      <dl className="grid gap-x-8 gap-y-3 rounded-xl border bg-card p-5 shadow-xs md:grid-cols-2">
        {TERMS.map((t) => (
          <div key={t.term}>
            <dt className="text-sm font-semibold">{t.term}</dt>
            <dd className="m-0 text-sm leading-relaxed text-muted-foreground">{t.text}</dd>
          </div>
        ))}
      </dl>

      <h2>App không làm gì</h2>
      <div className="grid gap-3 md:grid-cols-2">
        <div className="flex gap-3 rounded-xl border border-danger/25 bg-danger-soft/50 p-4 text-sm">
          <Ban className="mt-0.5 size-4 shrink-0 text-danger" aria-hidden />
          <span>Không gửi lệnh nào tới robot thật. Duyệt chỉ ghi lại quyết định.</span>
        </div>
        <div className="flex gap-3 rounded-xl border border-warning/30 bg-warning-soft/60 p-4 text-sm">
          <ShieldAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
          <span>Không hứa tỉ lệ thành công ngoài thật: mọi đánh giá trong app là trong sim.</span>
        </div>
      </div>
    </section>
  );
}
