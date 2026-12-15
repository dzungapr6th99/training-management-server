"use client";

import {
  ArrowRight,
  Check,
  ChevronLeft,
  ChevronRight,
  LayoutGrid,
  Lock,
  Microchip,
  Scale,
  ShieldCheck,
  Shuffle,
  Store,
  UserCheck,
  X,
  type LucideIcon,
} from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Fragment, useEffect, useRef, useState } from "react";

import { cn } from "@/lib/utils";

import { Logo } from "@/components/shell/Logo";
import { errorMessage } from "@/lib/api/client";

/** Đường dẫn xem lại trang giới thiệu khi đã đăng nhập. */
export const LANDING_PATH = "/gioi-thieu";

/** Ảnh và clip của trang giới thiệu: `public/images/landing/` (nguồn, alt ở `manifest.json` cùng thư mục). */
const IMG = "/images/landing";

/**
 * Clip lặp thay cho GIF (WebM/MP4 nhẹ hơn GIF cỡ mười lần): tắt tiếng, chỉ phát khi đang trong khung nhìn. Người bật giảm
 * chuyển động chỉ thấy ảnh poster. `tag` là nhãn nguồn góc trên; bỏ trống thì không có nhãn (clip trang trí ở tường hero).
 */
function Loop({ name, alt, tag }: { name: string; alt: string; tag?: string }) {
  const ref = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    const v = ref.current;
    if (!v || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const io = new IntersectionObserver(([e]) => (e.isIntersecting ? void v.play().catch(() => {}) : v.pause()), {
      threshold: 0.2,
    });
    io.observe(v);
    return () => io.disconnect();
  }, []);
  return (
    <div className="relative h-full w-full bg-ink">
      <video
        ref={ref}
        className="block h-full w-full object-cover"
        poster={`${IMG}/clip-${name}-poster.webp`}
        muted
        loop
        playsInline
        preload="none"
        aria-label={alt || undefined}
        aria-hidden={alt ? undefined : true}
      >
        <source src={`${IMG}/clip-${name}.webm`} type="video/webm" />
        <source src={`${IMG}/clip-${name}.mp4`} type="video/mp4" />
      </video>
      {tag ? (
        <span className="absolute top-3 left-3 rounded-full bg-ink/70 px-2.5 py-1 text-xs font-medium text-white backdrop-blur-sm">
          {tag}
        </span>
      ) : null}
    </div>
  );
}

/** Khối hiện dần khi cuộn tới (một lần). */
function useRise() {
  useEffect(() => {
    const io = new IntersectionObserver(
      (es) => {
        for (const e of es) {
          if (!e.isIntersecting) continue;
          e.target.setAttribute("data-in", "");
          io.unobserve(e.target);
        }
      },
      { threshold: 0.15 },
    );
    for (const el of document.querySelectorAll(".lp-rise")) io.observe(el);
    return () => io.disconnect();
  }, []);
}

/** Link neo trong trang (#cach-hoat-dong…): cuộn mượt tới khối, chừa chỗ cho thanh trên; giảm chuyển động thì nhảy thẳng. */
function useSmoothAnchors() {
  useEffect(() => {
    function onClick(e: MouseEvent) {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const a = (e.target as HTMLElement).closest<HTMLAnchorElement>('a[href^="#"]');
      const id = a?.getAttribute("href")?.slice(1);
      const el = id ? document.getElementById(id) : null;
      if (!el) return;
      e.preventDefault();
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      el.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
      history.replaceState(null, "", `#${id}`);
    }
    document.addEventListener("click", onClick);
    return () => document.removeEventListener("click", onClick);
  }, []);
}

/** Thời gian mỗi bước khi tự chạy; thanh tiến trình trên ô bước chạy cùng nhịp (`--lp-step-ms`). */
const STEP_MS = 6000;

/**
 * Năm bước tự chạy lần lượt khi khối "Cách hoạt động" nằm trong màn (bước xong gắn dấu ✓, rồi nhảy sang bước kế).
 * Người xem bấm chọn bước thì đếm lại từ bước đó và vẫn chạy tiếp. Khối ra khỏi màn thì dừng; giảm chuyển động: không tự chạy.
 */
function useStepAutoplay(count: number, step: number, setStep: (i: number) => void, ms = STEP_MS) {
  const ref = useRef<HTMLDivElement>(null);
  const [inView, setInView] = useState(false);
  const [reduce, setReduce] = useState(false);
  useEffect(() => {
    setReduce(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setInView(e.isIntersecting), { threshold: 0.35 });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  const playing = inView && !reduce;
  useEffect(() => {
    if (!playing) return;
    const t = window.setTimeout(() => setStep((step + 1) % count), ms);
    return () => window.clearTimeout(t);
  }, [playing, step, count, setStep, ms]);
  return { ref, playing, auto: !reduce };
}

/** Chữ hiện ra khi cuộn tới (một lần): tiêu đề trượt lên theo từng chữ (`.lp-rv`), đoạn văn sáng dần theo chữ (`.lp-fd`). */
function useReveal() {
  useEffect(() => {
    const io = new IntersectionObserver(
      (es) => {
        for (const e of es) {
          if (!e.isIntersecting) continue;
          e.target.setAttribute("data-in", "");
          io.unobserve(e.target);
        }
      },
      { threshold: 0.2 },
    );
    for (const el of document.querySelectorAll(".lp-rv, .lp-fd")) io.observe(el);
    return () => io.disconnect();
  }, []);
}

/** Tách chữ thành từng từ cho hiệu ứng hiện ra; trình đọc màn hình đọc nguyên câu (aria-label ở thẻ cha). */
function Words({ text, mode, from = 0 }: { text: string; mode: "rv" | "fd"; from?: number }) {
  return (
    <>
      {text.split(" ").map((w, i) => (
        <Fragment key={i}>
          {i ? " " : null}
          {mode === "rv" ? (
            <span className="w" aria-hidden>
              <span style={{ "--i": from + i } as React.CSSProperties}>{w}</span>
            </span>
          ) : (
            <span className="w" aria-hidden style={{ "--i": from + i } as React.CSSProperties}>
              {w}
            </span>
          )}
        </Fragment>
      ))}
    </>
  );
}

function RevealTitle({ text, className = "" }: { text: string; className?: string }) {
  return (
    <h2 aria-label={text} className={cn("lp-rv lp-display mt-4 mb-0 max-w-4xl text-[32px] md:text-[52px]", className)}>
      <Words text={text} mode="rv" />
    </h2>
  );
}

function RevealLead({ text, cite }: { text: string; cite?: number }) {
  return (
    <p aria-label={text} className="lp-fd mt-4 mb-0 max-w-2xl text-[15px] leading-relaxed text-pretty text-muted-foreground">
      <Words text={text} mode="fd" />
      {cite ? <Cite n={cite} /> : null}
    </p>
  );
}

// Nguồn đánh số chung cho cả trang ([1]…): khối Thực trạng dùng 1–3, khối Cách làm hiện nay dùng 4 trở đi.
// Đều đã mở trang gốc; ghi chép đầy đủ ở drafts/current-practice.md.
const SOURCES: Record<number, { label: string; href?: string }> = {
  1: { label: "Correll et al., Analysis and Observations from the First Amazon Picking Challenge, IEEE T-ASE 2016, Bảng II", href: "https://arxiv.org/abs/1601.05484" },
  2: { label: "Fine-tune SmolVLA: loss hội tụ, 0% thành công trong mô phỏng (LeRobot issue #2259)", href: "https://github.com/huggingface/lerobot/issues/2259" },
  3: { label: "Nhóm đếm 31 thread GitHub (LeRobot, openpi) về model hỏng trên robot thật, 11/2026: 19 không tìm ra nguyên nhân" },
  4: { label: "Amazon Science, Robin: \u201ceven 99.9% accuracy doesn\u2019t meet the mark\u201d", href: "https://www.amazon.science/latest-news/robin-deals-with-a-world-where-things-are-changing-all-around-it" },
  5: { label: "PickNik, tài liệu MoveIt Pro: điểm dạy cứng không biết lần gắp có thành công không", href: "https://docs.picknik.ai/tutorials/quick_start_intro/" },
  6: { label: "Iovino et al., A Survey of Behavior Trees in Robotics and AI", href: "https://arxiv.org/abs/2005.05842" },
  7: { label: "SayCan: lập kế hoạch đúng 84%, thực thi 74%", href: "https://say-can.github.io/" },
  8: { label: "Wake et al.: GPT-4o đọc cốc rỗng có vết bẩn thành cốc đầy", href: "https://arxiv.org/html/2501.03968v2" },
  9: { label: "Guardian: 0,68–4,3 giây mỗi lần hỏi VLM, đo trên H100", href: "https://arxiv.org/html/2512.01946v3" },
  10: { label: "Loss trên tập giữ lại vs thành công thật, 930 lượt: policy có loss thấp nhất thành công 3/110 (preprint 2026)", href: "https://arxiv.org/abs/2611.00283" },
  11: { label: "LeRobot, hướng dẫn huấn luyện: \u201cupload the latest checkpoint\u201d, không nói cần bao nhiêu lượt đánh giá", href: "https://huggingface.co/docs/lerobot/il_robots" },
  12: { label: "OpenVLA, Bảng 2: bf16 71,3% → int8 58,1% (chạy chậm còn 1,2 Hz)", href: "https://arxiv.org/html/2406.09246" },
  13: {
    label: "Amazon Robotics, Vulcan Pick: A Robotic System for Picking Targeted Objects from Fabric Pods, 2025, Bảng I",
    href: "https://cdn.amazon.science/21/35/994901c74feaa276d363c2eb818e/vulcan-pick-a-robotic-system-for-picking-targeted-objects-from-fabric-pods.pdf",
  },
};

function Cite({ n, big = false }: { n: number; big?: boolean }) {
  const s = SOURCES[n];
  const cls = big
    ? "ml-1.5 align-super font-mono text-sm font-semibold tracking-normal text-muted-foreground"
    : "ml-0.5 align-super text-[10px] font-semibold text-muted-foreground";
  return s.href ? (
    <a href={s.href} target="_blank" rel="noreferrer" className={`${cls} hover:text-foreground hover:no-underline`} title={s.label}>
      [{n}]
    </a>
  ) : (
    <span className={cls} title={s.label}>
      [{n}]
    </span>
  );
}

function SourceList({ ns, className = "" }: { ns: number[]; className?: string }) {
  return (
    <ol className={`m-0 grid list-none gap-1 p-0 text-xs text-pretty text-muted-foreground ${className}`}>
      {ns.map((n) => (
        <li key={n}>
          <span className="font-semibold">[{n}]</span>{" "}
          {SOURCES[n].href ? (
            <a href={SOURCES[n].href} target="_blank" rel="noreferrer" className="underline underline-offset-2 hover:text-foreground">
              {SOURCES[n].label}
            </a>
          ) : (
            SOURCES[n].label
          )}
        </li>
      ))}
    </ol>
  );
}

// Thực trạng (PRD v1.4): cách cổ điển gãy khi hàng lộn xộn, model AI chưa tin được, hỏng không rõ vì sao.
const PROBLEMS = [
  { value: "36/312", n: 1, text: "món đích được gắp đúng ở Amazon Picking Challenge 2015; khoảng một nửa số đội không gắp được món nào" },
  { value: "0%", n: 2, text: "lượt gắp thành công của một model AI dù số đo lúc huấn luyện đã rất đẹp" },
  { value: "61%", n: 3, text: "lần model AI hỏng trên robot thật mà không tìm ra nguyên nhân" },
] as const;

// Cách làm hiện nay: ba cách chấm trên bốn chỉ tiêu của bài lấy hàng từ kệ (góp ý mentor, PRD §4). Mỗi ý một nguồn,
// không lặp số của khối Thực trạng. `null` = chưa có nguồn công khai.
const METRICS = ["Lấy đúng ngay lần đầu", "Kéo kèm, lấy nhầm", "Từ lệnh tới đặt xong", "Phải nhờ người"] as const;
type Tone = "good" | "warn" | "bad" | "unk";
const TONE_DOT: Record<Tone, string> = { good: "bg-success", warn: "bg-warning", bad: "bg-danger", unk: "bg-border" };
const APPROACHES: { name: string; sub: string; how: string; image: string; alt: string; m: [Tone, string, number | null][] }[] = [
  {
    name: "Kịch bản cố định",
    sub: "Behavior Tree và kỹ năng viết tay.",
    how: "Ghép cây hành vi, dạy từng điểm bằng tay; món mới thì thêm mô hình và nhánh xử lý.",
    image: "problem-1-scripted-jam",
    alt: "Cánh tay robot đi theo đường thẳng va chạm làm nghiêng món hàng bên cạnh trong ô kệ",
    m: [
      ["warn", "Ổn với món đã biết, xếp chuẩn; ca lạ phải thêm nhánh", 4],
      ["bad", "Chạy theo điểm dạy sẵn: gắp hụt mà không biết", 5],
      ["good", "Nhịp chạy cố định, truy được lỗi về từng nút", 6],
      ["warn", "Ca ngoài kịch bản thì dừng, chờ người", 4],
    ],
  },
  {
    name: "Kịch bản + VLM",
    sub: "VLM nhìn cảnh, kỹ năng vẫn viết tay.",
    how: "VLM lo phần nhìn: món có lấy được không, đã xong chưa, sửa kế hoạch. Phần gắp không đổi.",
    image: "problem-3-unknown-fail",
    alt: "Robot dừng giữa chừng bên các mảnh nhật ký mờ, không rõ vì sao",
    m: [
      ["warn", "Kế hoạch đúng hơn, nhưng phần gắp vẫn rơi điểm", 7],
      ["bad", "VLM vẫn nhìn nhầm: cốc rỗng đọc thành cốc đầy", 8],
      ["warn", "Mỗi lần hỏi VLM thêm vài trăm ms tới vài giây", 9],
      ["unk", "Chưa có số công khai", null],
    ],
  },
  {
    name: "Huấn luyện VLA",
    sub: "Thu demo, fine-tune, nhìn loss.",
    how: "Lấy checkpoint cuối, thử vài lần trên robot thật rồi đem đi.",
    image: "problem-2-loss-vs-miss",
    alt: "Đường loss huấn luyện giảm mượt nhưng kẹp robot lại đóng vào khoảng trống bên cạnh món hàng",
    m: [
      ["bad", "Loss thấp chưa chắc gắp được", 10],
      ["bad", "Hướng dẫn chính thức không đếm riêng kéo kèm, lấy nhầm", 11],
      ["warn", "Nén để chạy nhanh có thể làm tụt kết quả", 12],
      ["unk", "Chưa có quy ước", 11],
    ],
  },
];
const QUESTIONS = [
  "Lấy đúng ngay lần đầu được mấy lần trên 10?",
  "Có kéo theo hay lấy nhầm món bên cạnh không?",
  "Từ lệnh tới đặt xong mất bao lâu, trên Jetson có kịp?",
  "Bao nhiêu lần phải gọi người?",
];
// Bốn chỉ tiêu: minh hoạ 3D dựng bằng three.js (scripts/criteria-3d), xuất thành clip lặp; không phải episode sim.
const CRITERIA = [
  { clip: "crit-1-first-try", title: "Lấy đúng ngay lần đầu", text: "Đúng món vào thùng ở lần thử đầu, không món nào khác rời ô." },
  { clip: "crit-2-collateral", title: "Không kéo kèm, không nhầm", text: "Ghi riêng từng lỗi: kéo món bên cạnh, lấy nhầm, làm rơi." },
  { clip: "crit-3-jetson", title: "Từ lệnh tới đặt xong", text: "Đo cả thời gian khi model chạy trên Jetson." },
  { clip: "crit-4-handoff", title: "Bao nhiêu lần nhờ người", text: "Lượt robot tự bỏ hoặc báo không lấy được." },
] as const;
const PRACTICE_MS = 7000;

type Media = { clip: string; tag: string; alt: string } | { svg: string; alt: string } | { img: string; alt: string };

// Năm bước; vòng số viền theo trục mô phỏng → robot thật (--s1…--s5).
const STEPS: { icon: LucideIcon; title: string; body: string; media: Media }[] = [
  {
    icon: Scale,
    title: "Cảnh chuẩn",
    body: "VLA và kịch bản cố định chạy trên cùng bộ cảnh mô phỏng, cùng số lượt, so bằng tỉ lệ thành công.",
    media: {
      svg: "step-3-round1-equal",
      alt: "Kịch bản cố định và VLA trên cùng một ô kệ: kịch bản va món bên cạnh, VLA nghiêng kẹp lấy được",
    },
  },
  {
    icon: Shuffle,
    title: "Cảnh nhiễu",
    body: "Che khuất, lệch vị trí, đổi ánh sáng: xem tỉ lệ thành công tụt bao nhiêu so với cảnh chuẩn.",
    media: {
      svg: "eval-2-noise",
      alt: "Cùng một ô kệ, bên phải bị che, lệch và đổi sáng, thanh tỉ lệ thành công ngắn lại",
    },
  },
  {
    icon: Microchip,
    title: "Nén & Jetson",
    body: "Chuyển model sang TensorRT FP16, so hành động với bản gốc, đo độ trễ trên Jetson Orin.",
    media: {
      svg: "eval-3-compress-jetson",
      alt: "Model gốc nén qua TensorRT FP16 chạy sang Jetson Orin, đồng hồ độ trễ ở vùng nhanh",
    },
  },
  {
    icon: Lock,
    title: "Cảnh chưa từng thấy",
    body: "Bộ cảnh test khóa riêng, chỉ mở cho Final Test, để số đo không đến từ những cảnh model đã quen.",
    media: {
      svg: "eval-4-ood",
      alt: "Tám cảnh lạ nằm sau ổ khóa; khóa mở, từng cảnh hiện dấu đạt hoặc trượt",
    },
  },
  {
    icon: UserCheck,
    title: "Người phụ trách quyết định",
    body: "Xem đủ bằng chứng của từng vòng rồi mới cho lên robot thật.",
    media: {
      svg: "step-5-human-decision",
      alt: "Hồ sơ bằng chứng của checkpoint nối sang người duyệt với nút Duyệt và Không duyệt",
    },
  },
];
const STEP_COLOR = [1, 1, 3, 3, 5];

type Row = { label: string; k: number; n: number; ai: boolean };
type Task = { icon: LucideIcon; title: string; sub: string; rows: Row[] };

// Số đo thật: bài kệ là Đánh giá kịch bản bộ v2 trên sim2 (TurboVLA stage2/020000 ngày 11/12, hai mốc chạy lại đủ 160 lượt ngày 13/12),
// bài bán hàng là chuỗi hai yêu cầu FR2 (13/12/2026, drafts/eval/shop2_fr2_compare_20261212_draft.md: BT v2, BT + VLM v2, GR00T fp16).
const TASKS: Task[] = [
  {
    icon: LayoutGrid,
    title: "Gắp hàng trên kệ",
    sub: "Cánh tay Franka lấy đúng món trong ô có nhiều món xếp sát",
    rows: [
      { label: "VLA tốt nhất (TurboVLA), 8 bộ cảnh", k: 149, n: 160, ai: true },
      { label: "Kịch bản cố định, cùng 8 bộ cảnh", k: 144, n: 160, ai: false },
      { label: "Kịch bản cố định + VLM, cùng 8 bộ cảnh", k: 138, n: 160, ai: false },
    ],
  },
  {
    icon: Store,
    title: "Bán hàng tại quầy",
    sub: "Robot hình người hai tay lấy liên tiếp hai món người bán gọi, đặt lên quầy không đổ",
    rows: [
      { label: "VLA (GR00T), 56 cảnh", k: 0, n: 56, ai: true },
      { label: "Kịch bản cố định, cùng 56 cảnh", k: 17, n: 56, ai: false },
      { label: "Kịch bản cố định + VLM, cùng 56 cảnh", k: 11, n: 56, ai: false },
    ],
  },
];

const HERO_STATS = [
  ["2", "bài thử, số đo thật trong mô phỏng và trên Jetson"],
  ["7", "bộ cảnh khó: che, lệch, đổi sáng"],
  ["12 GB", "một máy GPU là bắt đầu được"],
] as const;

// Hỏi đáp: thắc mắc thực tế khi bắt đầu dùng; không lặp ba cam kết ở khối An toàn. Trả lời theo PRD và code hiện có.
const FAQ = [
  {
    q: "Cần phần cứng gì để bắt đầu?",
    a: "Một máy GPU 12 GB để huấn luyện và chạy mô phỏng. Muốn đo độ trễ trên thiết bị thì thêm Jetson Orin; không có thì vòng Jetson được bỏ qua, các vòng khác vẫn chạy.",
  },
  {
    q: "Hỗ trợ robot và model nào?",
    a: "Hiện có cánh tay Franka FR3 trong Isaac Sim, với các model ACT, SmolVLA và TurboVLA. Robot khác thì thêm bằng gói URDF / USD.",
  },
  {
    q: "Dữ liệu huấn luyện lấy từ đâu?",
    a: "Sinh trong mô phỏng bằng kịch bản mẫu, đổi ánh sáng, màu, camera và cách xếp hàng; hoặc nhập dataset LeRobot từ Hugging Face.",
  },
  {
    q: "Số đo trong mô phỏng nói được gì về robot thật?",
    a: "Mô phỏng không thay được robot thật. Số đo cho biết checkpoint đứng ở đâu so với kịch bản cố định trên cùng bộ cảnh, kèm khoảng tin cậy, và vòng cuối chạy trên bộ cảnh test được khóa riêng. Hiện chưa có số đo trên robot thật.",
  },
  {
    q: "Có so với cách tôi đang dùng không?",
    a: "Có. Kịch bản cố định và kịch bản có VLM nhìn cảnh chạy làm mốc trên cùng bộ cảnh, cùng seed, chấm trên cùng bốn chỉ tiêu.",
  },
  {
    q: "Dữ liệu và model của nhóm tôi có bị người khác thấy không?",
    a: "Mỗi robot, dataset, model thuộc một nhóm; nhóm khác không thấy, trừ khi người duyệt của nhóm đặt công khai. Token Hugging Face là riêng của từng người.",
  },
] as const;

const GUARANTEES = [
  "Không có lệnh nào gửi tới robot thật: mọi lượt thử chạy trong mô phỏng hoặc trên Jetson.",
  "Trợ lý AI đọc kết quả và soạn báo cáo, không duyệt thay người.",
  "Con số nào cũng kèm số lượt thử và ghi rõ chạy ở mô phỏng hay trên Jetson.",
] as const;

// Tường clip ở hero: toàn lượt quay thật, mỗi ô một lượt khác nhau (7 lượt gắp kệ, 4 lượt bán hàng, Jetson); mỗi cột lặp
// đôi để trôi liền. Nguồn từng clip ở manifest.json.
const WALL: string[][] = [
  ["wall-shop-1", "wall-shelf-1", "wall-shelf-2", "wall-shop-2"],
  ["wall-shelf-3", "jetson", "wall-shop-3", "wall-shelf-4"],
  ["wall-shelf-5", "wall-shop-4", "wall-shelf-6", "wall-shelf-7"],
];

const NAV = [
  ["#van-de", "Thực trạng"],
  ["#cach-lam-hien-nay", "Cách làm hiện nay"],
  ["#cach-hoat-dong", "Cách hoạt động"],
  ["#ket-qua", "Kết quả"],
  ["#an-toan", "An toàn"],
  ["#hoi-dap", "Hỏi đáp"],
] as const;

function Eyebrow({ children, className = "text-muted-foreground" }: { children: React.ReactNode; className?: string }) {
  return <p className={`m-0 text-xs font-semibold tracking-[0.14em] text-pretty uppercase ${className}`}>{children}</p>;
}

function MediaView({ media }: { media: Media }) {
  if ("clip" in media) return <Loop name={media.clip} tag={media.tag} alt={media.alt} />;
  if ("svg" in media)
    return (
      <div className="grid h-full w-full place-items-center bg-card p-6">
        <img src={`${IMG}/${media.svg}.svg`} alt={media.alt} className="block max-h-full w-full object-contain" />
      </div>
    );
  return (
    <img
      src={`${IMG}/${media.img}.webp`}
      srcSet={`${IMG}/${media.img}.webp 1x, ${IMG}/${media.img}@2x.webp 2x`}
      alt={media.alt}
      loading="lazy"
      decoding="async"
      className="block h-full w-full object-cover object-left-top"
    />
  );
}

/**
 * Trang giới thiệu cho người chưa đăng nhập (chế độ đăng nhập `fixed`), theo PRD v1.4: hero (tường clip mô phỏng + card
 * tiêu đề), vấn đề, cách hoạt động (năm bước, mỗi bước một clip hay hình), kết quả hai bài
 * thử, an toàn, nút mở hộp đăng nhập. Đăng nhập xong AppShell hỏi lại `/api/me` và hiện app như bình thường.
 * `loginMode = false` khi người đã đăng nhập mở /gioi-thieu: nút chính thành "Vào app".
 */
export function Landing({
  loginMode,
  authMode,
  onSignedIn,
}: {
  loginMode: boolean;
  authMode?: string | null;
  onSignedIn: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [step, setStep] = useState(0);
  useRise();
  useSmoothAnchors();
  const play = useStepAutoplay(STEPS.length, step, setStep);
  const [ap, setAp] = useState(0);
  const apPlay = useStepAutoplay(APPROACHES.length, ap, setAp, PRACTICE_MS);
  const [ci, setCi] = useState(0);
  const ciPlay = useStepAutoplay(CRITERIA.length, ci, setCi, PRACTICE_MS);
  useReveal();
  const [faq, setFaq] = useState<number | null>(0);
  const approach = APPROACHES[ap];
  const go = (i: number) => setStep((i + STEPS.length) % STEPS.length);
  const cur = STEPS[step];

  const cta = (size: "sm" | "lg") => {
    const className = `inline-flex items-center gap-2 rounded-full bg-foreground font-medium text-background transition-opacity hover:no-underline hover:opacity-90 ${
      size === "lg" ? "h-12 px-6 text-[15px]" : "h-10 px-5 text-sm"
    }`;
    return loginMode ? (
      <button type="button" onClick={() => setOpen(true)} className={className}>
        Đăng nhập
        <ArrowRight className="size-4" aria-hidden />
      </button>
    ) : (
      <Link href="/" className={className}>
        Vào app
        <ArrowRight className="size-4" aria-hidden />
      </Link>
    );
  };

  return (
    <div className="min-h-svh bg-canvas text-foreground">
      {/* 1 · Đầu trang dính, mờ kính. */}
      <header className="sticky top-0 z-40 bg-canvas/75 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-5 md:px-8">
          <span className="flex items-center gap-2.5">
            <Logo size={30} />
            <b className="text-[15px] font-semibold">GraspTransfer</b>
          </span>
          <nav className="hidden items-center gap-7 text-[15px] md:flex" aria-label="Các phần của trang">
            {NAV.map(([href, label]) => (
              <a key={href} href={href} className="text-foreground/75 hover:text-foreground hover:no-underline">
                {label}
              </a>
            ))}
          </nav>
          {cta("sm")}
        </div>
      </header>

      <div className="mx-auto max-w-7xl px-3 md:px-5">
        {/* 2 · Hero: tường clip nghiêng bên trái, card kính chứa tiêu đề bên phải. */}
        <section className="relative grid grid-cols-1 overflow-hidden rounded-[28px] bg-[color-mix(in_oklab,var(--canvas)_88%,var(--s1))] lg:min-h-[640px] lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
          <div
            className="lp-wall relative h-[280px] overflow-hidden lg:absolute lg:inset-y-0 lg:left-0 lg:h-auto lg:w-[60%]"
            aria-hidden
          >
            <div className="lp-wall-plane grid h-[180%] grid-cols-3 gap-4 p-4 lg:h-[200%]">
              {WALL.map((col, c) => (
                <div key={c} className="lp-drift flex flex-col gap-4" data-speed={c === 1 ? "slow" : undefined}>
                  {[...col, ...col].map((t, i) => (
                    <div
                      key={i}
                      className="relative aspect-[4/3] shrink-0 overflow-hidden rounded-2xl bg-ink shadow-[0_18px_40px_-20px_rgb(11_20_36/0.45)]"
                    >
                      <div className="absolute inset-0">
                        <Loop name={t} alt="" />
                      </div>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </div>
          <div className="relative z-10 m-2 flex flex-col justify-center rounded-[22px] bg-card/90 p-7 backdrop-blur-xl md:p-12 lg:col-start-2 lg:m-3">
            <Eyebrow className="text-primary">Cho đội đang cân nhắc đưa AI vào robot</Eyebrow>
            <h1 className="lp-display mt-5 mb-0 text-[40px] md:text-[60px]">
              Robot dùng AI hay kịch bản cố định? Để số đo trả lời.
            </h1>
            <p className="mt-6 mb-0 max-w-xl text-[17px] leading-relaxed text-pretty text-muted-foreground">
              GraspTransfer huấn luyện VLA, model AI điều khiển robot từ hình ảnh và câu lệnh, rồi so với kịch bản cố định
              trên cùng các cảnh mô phỏng, để bạn quyết định bằng số đo.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              {cta("lg")}
              <a
                href="#cach-hoat-dong"
                className="inline-flex h-12 items-center rounded-full bg-card px-6 text-[15px] font-medium text-foreground ring-1 ring-border hover:no-underline"
              >
                Xem cách hoạt động
              </a>
            </div>
            <dl className="m-0 mt-10 grid grid-cols-1 gap-3 border-t pt-6 sm:grid-cols-3 sm:gap-4">
              {HERO_STATS.map(([v, t]) => (
                <div key={v} className="flex items-baseline gap-3 sm:block">
                  <dt className="lp-display w-20 shrink-0 text-3xl sm:w-auto md:text-4xl">{v}</dt>
                  <dd className="m-0 mt-2 text-[13px] leading-snug text-pretty text-muted-foreground">{t}</dd>
                </div>
              ))}
            </dl>
          </div>
        </section>

        {/* 3 · Thực trạng: ba con số, mỗi số một nguồn [n]. */}
        <section id="van-de" className="scroll-mt-20 px-2 pt-24 pb-10 md:px-10">
          <Eyebrow>Thực trạng</Eyebrow>
          <RevealTitle text="VLA hứa hẹn, nhưng chưa ai đo được khi nào nó đáng dùng" />
          <div className="mt-12 grid grid-cols-1 gap-3 md:grid-cols-3">
            {PROBLEMS.map((p, i) => (
              <article key={p.value} className="lp-rise flex flex-col rounded-[22px] bg-card p-6 md:p-7">
                <span className="font-mono text-xs text-muted-foreground">{`0${i + 1}`}</span>
                <b className="lp-display mt-6 block text-5xl md:text-6xl">
                  {p.value}
                  <Cite n={p.n} big />
                </b>
                <p className="mt-3 mb-0 text-[15px] leading-snug text-pretty">{p.text}</p>
                <SourceList ns={[p.n]} className="mt-auto pt-6" />
              </article>
            ))}
          </div>
        </section>

        {/* 3b · Cách làm hiện nay: ba cách (tab tự chạy) chấm trên bốn chỉ tiêu; thẻ tối chốt câu hỏi. */}
        <section id="cach-lam-hien-nay" className="scroll-mt-20 px-2 pb-10 md:px-10">
          <Eyebrow>Cách làm hiện nay</Eyebrow>
          <RevealTitle text="Ba cách đang dùng, mỗi cách tự kiểm một kiểu" />
          <div className="mt-12 grid grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
            <div ref={apPlay.ref} className="overflow-hidden rounded-[22px] bg-card">
              {/* eslint-disable-next-line @next/next/no-img-element -- GIF minh hoạ tĩnh của landing */}
              <img
                key={approach.image}
                src={`${IMG}/${approach.image}.gif`}
                alt={approach.alt}
                loading="lazy"
                decoding="async"
                className="block aspect-[16/7] w-full animate-in object-cover duration-500 fade-in"
              />
              <div className="p-6 md:p-7">
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-3" role="tablist" aria-label="Ba cách đang dùng">
                  {APPROACHES.map((a, i) => {
                    const on = i === ap;
                    return (
                      <button
                        key={a.name}
                        type="button"
                        role="tab"
                        aria-selected={on}
                        aria-controls="lp-practice-panel"
                        onClick={() => setAp(i)}
                        className={`relative flex items-center gap-2.5 overflow-hidden rounded-xl px-3 py-2.5 text-left text-sm transition-colors ${
                          on ? "bg-canvas font-semibold text-foreground" : "text-muted-foreground hover:bg-canvas/60 hover:text-foreground"
                        }`}
                      >
                        <span
                          className={`grid size-7 shrink-0 place-items-center rounded-full text-xs ${
                            on ? "bg-foreground text-background" : "ring-1 ring-border"
                          }`}
                        >
                          {i + 1}
                        </span>
                        {a.name}
                        {on && apPlay.auto ? (
                          <span
                            key={ap}
                            aria-hidden
                            className="lp-step-progress absolute inset-x-3 bottom-0.5 h-0.5 origin-left rounded-full bg-foreground/60"
                            style={
                              {
                                "--lp-step-ms": `${PRACTICE_MS}ms`,
                                animationPlayState: apPlay.playing ? "running" : "paused",
                              } as React.CSSProperties
                            }
                          />
                        ) : null}
                      </button>
                    );
                  })}
                </div>
                <div id="lp-practice-panel" role="tabpanel" key={ap} className="animate-in duration-500 fade-in">
                  <p className="mt-5 mb-4 text-sm text-pretty text-muted-foreground">
                    <b className="text-foreground">{approach.sub}</b> {approach.how}
                  </p>
                  <ul className="m-0 list-none p-0">
                    {approach.m.map(([tone, text, n], k) => (
                      <li key={k} className="grid grid-cols-1 items-start gap-1 border-t py-3 text-sm sm:grid-cols-[minmax(0,9rem)_minmax(0,1fr)] sm:gap-3">
                        <span className="text-muted-foreground">{METRICS[k]}</span>
                        <span className="flex items-start gap-2">
                          <span className={`mt-1.5 size-2 shrink-0 rounded-full ${TONE_DOT[tone]}`} aria-hidden />
                          <span>
                            {text}
                            {n ? <Cite n={n} /> : null}
                          </span>
                        </span>
                      </li>
                    ))}
                  </ul>
                  <SourceList
                    ns={[...new Set(approach.m.map((x) => x[2]).filter((n): n is number => n !== null))]}
                    className="mt-4 border-t pt-4"
                  />
                </div>
              </div>
            </div>
            <div className="flex flex-col rounded-[22px] bg-ink p-7 text-white md:p-9">
              <p
                aria-label="Mỗi cách tự chấm một kiểu, chưa ai chấm cả ba trên cùng bốn chỉ tiêu."
                className="lp-rv lp-display m-0 text-[24px] md:text-[30px]"
              >
                <Words text="Mỗi cách tự chấm một kiểu," mode="rv" />{" "}
                <span className="w" aria-hidden>
                  <s className="text-white/45" style={{ "--i": 5 } as React.CSSProperties}>
                    so được với nhau
                  </s>
                </span>{" "}
                <Words text="chưa ai chấm cả ba trên cùng" mode="rv" from={6} />{" "}
                <span className="text-[#8fb3ff]">
                  <Words text="bốn chỉ tiêu." mode="rv" from={12} />
                </span>
              </p>
              <ul className="m-0 mt-auto list-none p-0 pt-8">
                {QUESTIONS.map((q) => (
                  <li key={q} className="flex gap-3 border-t border-white/12 py-3.5 text-[15px] text-white/85">
                    <span className="font-semibold text-[#f0a35e]" aria-hidden>
                      ?
                    </span>
                    {q}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>

        {/* 3c · Bốn chỉ tiêu: GIF 3D lớn ở giữa, hai GIF mờ hai bên, tự trượt. */}
        <section id="chi-tieu" className="scroll-mt-20 overflow-hidden px-2 pt-10 pb-10 md:px-10">
          <Eyebrow>Bốn chỉ tiêu</Eyebrow>
          <RevealTitle text="Trước khi lên robot thật, cần bốn con số cho từng checkpoint" />
          <RevealLead text="Chọn theo lỗi thật của việc lấy hàng từ kệ: ở Amazon Vulcan, 65% lần hỏng là không lấy được món, 26% là kéo kèm món khác ra khỏi ô." cite={13} />
          <div
            ref={ciPlay.ref}
            className="mt-12 grid grid-cols-1 items-center gap-4 md:grid-cols-[minmax(0,.35fr)_minmax(0,1fr)_minmax(0,.35fr)]"
          >
            {[(ci + CRITERIA.length - 1) % CRITERIA.length, ci, (ci + 1) % CRITERIA.length].map((k, pos) =>
              pos === 1 ? (
                <figure
                  key={`c-${k}`}
                  className="relative m-0 aspect-[16/10] animate-in overflow-hidden rounded-[22px] shadow-[0_20px_50px_rgb(15_23_42/0.18)] duration-500 fade-in zoom-in-95"
                >
                  <Loop name={CRITERIA[k].clip} alt={CRITERIA[k].title} />
                  <span className="absolute top-4 left-4 rounded-full bg-white px-3 py-1.5 text-xs font-medium text-foreground">
                    <span className="font-mono text-muted-foreground">{`0${k + 1}/04`}</span>&nbsp; {CRITERIA[k].title}
                  </span>
                  <figcaption className="absolute inset-x-4 bottom-4 rounded-2xl bg-white/92 px-4 py-3 text-sm text-foreground backdrop-blur">
                    {CRITERIA[k].text}
                  </figcaption>
                </figure>
              ) : (
                <button
                  key={`s-${pos}-${k}`}
                  type="button"
                  onClick={() => setCi(k)}
                  aria-label={`Xem chỉ tiêu ${k + 1}: ${CRITERIA[k].title}`}
                  className="hidden aspect-[4/3] overflow-hidden rounded-[22px] opacity-60 blur-[1px] transition-opacity hover:opacity-90 md:block"
                >
                  <Loop name={CRITERIA[k].clip} alt="" />
                </button>
              ),
            )}
          </div>
          <div className="mt-5 flex justify-center gap-1.5" role="tablist" aria-label="Bốn chỉ tiêu">
            {CRITERIA.map((c, i) => (
              <button
                key={c.title}
                type="button"
                role="tab"
                aria-selected={i === ci}
                aria-label={c.title}
                onClick={() => setCi(i)}
                className={`h-1.5 rounded-full transition-all ${i === ci ? "w-6 bg-foreground" : "w-1.5 bg-border hover:bg-muted-foreground"}`}
              />
            ))}
          </div>
        </section>

        {/* 4 · Cách hoạt động: năm bước, mỗi bước một clip hay hình. */}
        <section id="cach-hoat-dong" className="mt-14 scroll-mt-20 rounded-[28px] bg-card px-5 py-14 md:px-12 md:py-16">
          <Eyebrow>Cách hoạt động</Eyebrow>
          <RevealTitle text="Bốn vòng đánh giá trước khi lên robot thật" />
          <p className="mt-4 mb-0 max-w-2xl text-[15px] leading-relaxed text-pretty text-muted-foreground">
            VLA và kịch bản cố định chạy trên cùng bộ cảnh, cùng mức nhiễu, so bằng ba số: tỉ lệ thành công, chi phí mỗi lần
            thành công, độ trễ.
          </p>
          <div ref={play.ref} className="mt-10 rounded-[22px] bg-canvas p-3 md:p-4">
            <div className="grid grid-cols-5 gap-2" role="tablist" aria-label="Năm bước">
              {STEPS.map((s, i) => {
                const on = i === step;
                return (
                  <button
                    key={s.title}
                    type="button"
                    role="tab"
                    aria-selected={on}
                    aria-controls="lp-step-panel"
                    onClick={() => go(i)}
                    className={`relative flex w-full flex-col items-center gap-2 overflow-hidden rounded-2xl px-1 py-3 text-center transition-colors ${
                      on ? "bg-card shadow-[0_1px_2px_rgb(0_0_0/0.06)] ring-1 ring-border" : "hover:bg-card/60"
                    }`}
                  >
                    <span
                      className={`relative grid size-11 place-items-center rounded-full border-2 transition-colors ${
                        on ? "bg-foreground text-background" : "bg-card"
                      }`}
                      style={{ borderColor: `var(--s${STEP_COLOR[i]})` }}
                    >
                      <s.icon className="size-5" aria-hidden />
                      {play.auto && i < step ? (
                        <span className="lp-step-done absolute -top-1 -right-1 grid size-5 place-items-center rounded-full bg-success text-white ring-2 ring-card">
                          <Check className="size-3" strokeWidth={3} aria-hidden />
                        </span>
                      ) : (
                        <span className="absolute -top-1 -right-1 grid size-5 place-items-center rounded-full bg-card font-mono text-[10px] font-bold text-foreground ring-1 ring-border">
                          {i + 1}
                        </span>
                      )}
                    </span>
                    <span className="text-[13px] leading-tight font-medium text-pretty max-sm:sr-only">{s.title}</span>
                    {on && play.auto ? (
                      <span
                        key={step}
                        aria-hidden
                        className="lp-step-progress absolute inset-x-3 bottom-1 h-0.5 origin-left rounded-full bg-foreground/70"
                        style={
                          {
                            "--lp-step-ms": `${STEP_MS}ms`,
                            animationPlayState: play.playing ? "running" : "paused",
                          } as React.CSSProperties
                        }
                      />
                    ) : null}
                  </button>
                );
              })}
            </div>
            <div
              id="lp-step-panel"
              role="tabpanel"
              className="mt-3 grid grid-cols-1 items-stretch gap-3 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]"
            >
              <div
                key={step}
                className="aspect-[16/10] overflow-hidden rounded-2xl animate-in duration-500 fade-in slide-in-from-right-6"
              >
                <MediaView media={cur.media} />
              </div>
              <div className="flex flex-col justify-center rounded-2xl bg-card p-6 md:p-8">
                <div key={step} className="animate-in duration-500 fade-in slide-in-from-bottom-2">
                  <span className="font-mono text-xs text-muted-foreground">{`0${step + 1} / 05`}</span>
                  <h3 className="lp-display mt-3 mb-0 text-2xl md:text-3xl">{cur.title}</h3>
                  <p className="mt-3 mb-0 text-[15px] leading-relaxed text-pretty text-muted-foreground">{cur.body}</p>
                </div>
                <div className="mt-6 flex gap-2">
                  <button
                    type="button"
                    onClick={() => go(step - 1)}
                    aria-label="Bước trước"
                    className="grid size-10 place-items-center rounded-full bg-canvas hover:bg-muted"
                  >
                    <ChevronLeft className="size-4" aria-hidden />
                  </button>
                  <button
                    type="button"
                    onClick={() => go(step + 1)}
                    aria-label="Bước sau"
                    className="grid size-10 place-items-center rounded-full bg-foreground text-background hover:opacity-90"
                  >
                    <ChevronRight className="size-4" aria-hidden />
                  </button>
                </div>
              </div>
            </div>
          </div>

        </section>

        {/* 6 · Kết quả: số khổng lồ trên clip mờ, cạnh hai bài thử. */}
        <section id="ket-qua" className="mt-3 grid scroll-mt-20 grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
          <div className="relative flex min-h-[360px] flex-col justify-end overflow-hidden rounded-[28px] bg-ink p-8 text-white md:p-12">
            <div className="absolute inset-0 opacity-35">
              <Loop name="shelf-pool" alt="" />
            </div>
            <div className="absolute inset-0 bg-gradient-to-t from-ink via-ink/70 to-transparent" />
            <div className="relative">
              <Eyebrow className="text-white/60">Kết quả</Eyebrow>
              <p className="lp-display mt-4 mb-0 text-[96px] md:text-[132px]">
                93<span className="text-white/40">%</span>
              </p>
              <p className="mt-2 mb-0 max-w-sm text-lg text-pretty text-white/80">
                VLA tốt nhất lấy và bàn giao đúng món 149/160 lượt trên 8 bộ cảnh, ngang kịch bản cố định (90%). Chưa
                chạy Final Test.
              </p>
            </div>
          </div>
          <div className="rounded-[28px] bg-card p-7 md:p-10">
            <RevealTitle text="Hai bài thử, số đo thật" className="mt-0 text-[28px] md:text-[40px]" />
            <p className="mt-2 mb-0 text-sm text-muted-foreground">
              Đo trong mô phỏng. Chưa có số trên robot thật.
            </p>
            <div className="mt-8 grid grid-cols-1 gap-8 md:grid-cols-2">
              {TASKS.map((t) => (
                <div key={t.title}>
                  <div className="flex items-center gap-3">
                    <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-canvas">
                      <t.icon className="size-4" aria-hidden />
                    </span>
                    <h3 className="m-0 text-lg font-semibold text-balance">{t.title}</h3>
                  </div>
                  <p className="mt-2 mb-5 text-sm text-pretty text-muted-foreground">{t.sub}</p>
                  <dl className="m-0 grid gap-4">
                    {t.rows.map((r) => (
                      <div key={r.label}>
                        <div className="flex items-baseline justify-between gap-4">
                          <dt className="min-w-0 text-sm text-pretty">{r.label}</dt>
                          <dd className="m-0 shrink-0 font-mono text-lg font-semibold tabular-nums">{`${r.k}/${r.n}`}</dd>
                        </div>
                        <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden>
                          <div
                            className={`h-full rounded-full ${r.ai ? "bg-primary" : "bg-muted-foreground/50"}`}
                            style={{ width: `${(r.k / r.n) * 100}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </dl>
                </div>
              ))}
            </div>
            <p className="mt-8 mb-0 flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted-foreground">
              <span className="flex items-center gap-1.5">
                <i className="inline-block size-2 rounded-full bg-muted-foreground/50" aria-hidden />
                Kịch bản cố định
              </span>
              <span className="flex items-center gap-1.5">
                <i className="inline-block size-2 rounded-full bg-primary" aria-hidden />
                VLA
              </span>
            </p>
          </div>
        </section>

        {/* 7 · An toàn. */}
        <section
          id="an-toan"
          className="mt-3 grid scroll-mt-20 grid-cols-1 items-center gap-8 rounded-[28px] bg-card p-5 md:grid-cols-2 md:p-8"
        >
          <picture>
            <source media="(max-width: 767px)" srcSet={`${IMG}/safety-boundary-mobile.webp`} />
            <img
              src={`${IMG}/safety-boundary.webp`}
              srcSet={`${IMG}/safety-boundary.webp 1x, ${IMG}/safety-boundary@2x.webp 2x`}
              alt="Ranh giới khóa giữa vùng mô phỏng, Jetson và cánh tay robot thật, chỉ mở khi người duyệt xác nhận"
              loading="lazy"
              decoding="async"
              className="block aspect-[4/3] w-full rounded-[20px] object-cover"
            />
          </picture>
          <div className="md:pr-6">
            <Eyebrow>An toàn</Eyebrow>
            <RevealTitle text="Người quyết định, máy đưa bằng chứng" className="mb-6 text-[32px] md:text-[44px]" />
            <ul className="m-0 grid list-none gap-3 p-0">
              {GUARANTEES.map((g) => (
                <li key={g} className="flex gap-3 rounded-2xl bg-canvas px-5 py-4 text-[15px]">
                  <ShieldCheck className="mt-0.5 size-5 shrink-0 text-success" aria-hidden />
                  <span className="text-pretty">{g}</span>
                </li>
              ))}
            </ul>
          </div>
        </section>

        {/* 7b · Hỏi đáp: tiêu đề bên trái, accordion bên phải; mỗi lần mở một câu, câu đầu mở sẵn. */}
        <section id="hoi-dap" className="mt-3 grid scroll-mt-20 grid-cols-1 gap-8 px-2 py-20 md:px-10 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)]">
          <div>
            <Eyebrow>Hỏi đáp</Eyebrow>
            <RevealTitle text="Câu hỏi thường gặp" className="text-[32px] md:text-[44px] lg:sticky lg:top-24" />
          </div>
          <div className="border-t">
            {FAQ.map((f, i) => {
              const open = faq === i;
              return (
                <div key={f.q} className="border-b">
                  <h3 className="m-0">
                    <button
                      type="button"
                      id={`faq-q-${i}`}
                      aria-expanded={open}
                      aria-controls={`faq-a-${i}`}
                      onClick={() => setFaq(open ? null : i)}
                      className="group flex w-full items-center justify-between gap-6 py-5 text-left text-[17px] font-medium text-foreground md:text-[19px]"
                    >
                      {f.q}
                      <span
                        aria-hidden
                        className={`relative grid size-9 shrink-0 place-items-center rounded-full transition-colors duration-300 ${
                          open ? "bg-foreground text-background" : "bg-card text-foreground group-hover:bg-muted"
                        }`}
                      >
                        <span className="absolute h-0.5 w-3.5 rounded-full bg-current" />
                        <span
                          className={`absolute h-3.5 w-0.5 rounded-full bg-current transition-transform duration-300 ${open ? "scale-y-0" : ""}`}
                        />
                      </span>
                    </button>
                  </h3>
                  <div
                    id={`faq-a-${i}`}
                    role="region"
                    aria-labelledby={`faq-q-${i}`}
                    className={`grid transition-[grid-template-rows] duration-300 ease-out motion-reduce:transition-none ${open ? "grid-rows-[1fr]" : "grid-rows-[0fr]"}`}
                  >
                    <div className="overflow-hidden" inert={!open}>
                      <p className="m-0 max-w-2xl pr-12 pb-6 text-[15px] leading-relaxed text-pretty text-muted-foreground">{f.a}</p>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      </div>

      {/* 8 · Chân trang. */}
      <footer className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-12 md:px-8">
        <span className="flex items-center gap-3 text-sm text-muted-foreground">
          <Logo size={22} />
          GraspTransfer · bản demo, chạy từ một máy GPU 12 GB và Jetson Orin
        </span>
        {cta("lg")}
      </footer>

      {open ? <LoginDialog authMode={authMode} onClose={() => setOpen(false)} onSuccess={onSignedIn} /> : null}
    </div>
  );
}

function LoginDialog({
  authMode,
  onClose,
  onSuccess,
}: {
  authMode?: string | null;
  onClose: () => void;
  onSuccess: () => void;
}) {
  const router = useRouter();
  const isOtp = authMode === "otp";
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [email, setEmail] = useState("");
  const [otpStep, setOtpStep] = useState<"email" | "code">("email");
  const [otpCode, setOtpCode] = useState("");
  // Tài khoản mới phải đồng ý điều khoản dữ liệu (ADR-027): máy chủ trả 428 thì mới hiện ô đồng ý
  const [terms, setTerms] = useState<string | null>(null);
  const [agreed, setAgreed] = useState(false);
  const [otpNotice, setOtpNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const boxRef = useRef<HTMLFormElement>(null);
  const isPasswordAlias =
    isOtp && otpStep === "email" && ["admin", "engineer", "reviewer"].includes(email.trim().toLowerCase());

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);

  async function requestOtp() {
    setBusy(true);
    setError(null);
    setOtpNotice(null);
    try {
      const res = await fetch("/api/auth/otp/request", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ email: email.trim() }),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        setError(errorMessage(body, "Không gửi được mã OTP"));
        setBusy(false);
        return;
      }
      const devHint = body?.dev_code ? ` (Mã test local: ${body.dev_code})` : "";
      const via = body?.delivery === "smtp" ? "đã được gửi tới email của bạn" : "đã được tạo (xem log server)";
      setOtpNotice(`Mã OTP 6 số ${via}.${devHint}`);
      setOtpStep("code");
      setBusy(false);
    } catch {
      setError("Không gọi được máy chủ đăng nhập");
      setBusy(false);
    }
  }

  async function verifyOtp() {
    setBusy(true);
    setError(null);
    try {
      const res = await fetch("/api/auth/otp/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ email: email.trim(), code: otpCode.trim(), accept_terms: agreed }),
      });
      if (res.status === 428) {
        const t = await fetch("/api/auth/terms").then((r) => r.json()).catch(() => null);
        setTerms(typeof t?.text === "string" ? t.text : "Đồng ý điều khoản dữ liệu của GraspTransfer.");
        setError("Tài khoản mới: đánh dấu đồng ý điều khoản rồi bấm lại");
        setBusy(false);
        return;
      }
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        setError(errorMessage(body, "Mã OTP không đúng hoặc đã hết hạn"));
        setBusy(false);
        return;
      }
      setBusy(false);
      onSuccess();
      router.refresh();
    } catch {
      setError("Không gọi được máy chủ đăng nhập");
      setBusy(false);
    }
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (isOtp && !isPasswordAlias) {
      if (otpStep === "email") await requestOtp();
      else await verifyOtp();
      return;
    }
    const loginUser = isPasswordAlias ? email.trim() : username;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ username: loginUser, password }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        setError(errorMessage(body, "Đăng nhập thất bại"));
        setBusy(false);
        return;
      }
      setBusy(false);
      onSuccess();
      router.refresh();
    } catch {
      setError("Không gọi được máy chủ đăng nhập");
      setBusy(false);
    }
  }

  return (
    <div
      className="fixed inset-0 z-[100] grid place-items-center bg-[#0b1424]/60 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Đăng nhập"
      onMouseDown={(e) => {
        if (!boxRef.current?.contains(e.target as Node)) onClose();
      }}
    >
      <form
        ref={boxRef}
        onSubmit={submit}
        className="relative grid w-full max-w-sm gap-4 rounded-2xl border bg-card p-6 shadow-[0_24px_48px_-20px_rgb(21_27_34/0.4)]"
      >
        <button
          type="button"
          onClick={onClose}
          aria-label="Đóng"
          className="absolute top-3 right-3 grid size-8 place-items-center rounded-lg text-muted-foreground hover:bg-muted"
        >
          <X className="size-4" aria-hidden />
        </button>
        <div className="grid gap-1">
          <div className="flex items-center gap-2.5">
            <Logo />
            <span className="text-base font-semibold tracking-tight">GraspTransfer</span>
          </div>
          <p className="m-0 text-sm text-muted-foreground">
            {isOtp
              ? "Nhập email để nhận mã OTP 6 số. Hệ thống tự tạo tài khoản nếu bạn đăng nhập lần đầu."
              : "Đăng nhập bằng tài khoản Kỹ sư hoặc Người duyệt để vào app."}
          </p>
        </div>

        {isOtp ? (
          otpStep === "email" ? (
            <div className="grid gap-3">
              <label className="grid gap-1.5 text-sm">
                <span className="font-medium">Email</span>
                <input
                  type="text"
                  required
                  autoFocus
                  autoComplete="email"
                  value={email}
                  onChange={(e) => {
                    setEmail(e.target.value);
                    setError(null);
                  }}
                  placeholder="ban@domain.com"
                  className="h-9 rounded-lg border bg-background px-3 text-sm outline-none focus:ring-2 focus:ring-primary/40"
                />
              </label>
              {isPasswordAlias ? (
                <label className="grid gap-1.5 text-sm">
                  <span className="font-medium">Mật khẩu ({email.trim().toLowerCase()})</span>
                  <input
                    type="password"
                    required
                    autoComplete="current-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    className="h-9 rounded-lg border bg-background px-3 text-sm outline-none focus:ring-2 focus:ring-primary/40"
                  />
                </label>
              ) : null}
            </div>
          ) : (
            <div className="grid gap-3">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span className="truncate font-mono text-foreground">{email}</span>
                <button
                  type="button"
                  onClick={() => {
                    setOtpStep("email");
                    setOtpCode("");
                    setError(null);
                  }}
                  className="underline hover:text-foreground"
                >
                  Đổi email
                </button>
              </div>
              <label className="grid gap-1.5 text-sm">
                <span className="font-medium">Mã OTP (6 chữ số)</span>
                <input
                  type="text"
                  inputMode="numeric"
                  required
                  autoFocus
                  autoComplete="one-time-code"
                  maxLength={8}
                  value={otpCode}
                  onChange={(e) => setOtpCode(e.target.value)}
                  placeholder="123456"
                  className="h-10 rounded-lg border bg-background px-3 font-mono text-base tracking-[0.25em] outline-none focus:ring-2 focus:ring-primary/40"
                />
              </label>
              {terms ? (
                <label className="flex items-start gap-2 rounded-lg border bg-muted/40 p-3 text-sm">
                  <input
                    id="accept-terms"
                    type="checkbox"
                    checked={agreed}
                    onChange={(e) => setAgreed(e.target.checked)}
                    className="mt-0.5 size-4 shrink-0 accent-primary"
                  />
                  <span>{terms}</span>
                </label>
              ) : null}
              <button
                type="button"
                disabled={busy}
                onClick={() => void requestOtp()}
                className="justify-self-start text-xs text-muted-foreground underline hover:text-foreground disabled:opacity-50"
              >
                Gửi lại mã OTP
              </button>
            </div>
          )
        ) : (
          <>
            <label className="grid gap-1.5 text-sm">
              <span className="font-medium">Tên đăng nhập</span>
              <input
                type="text"
                required
                autoFocus
                autoComplete="username"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="engineer hoặc reviewer"
                className="h-9 rounded-lg border bg-background px-3 text-sm outline-none focus:ring-2 focus:ring-primary/40"
              />
            </label>
            <label className="grid gap-1.5 text-sm">
              <span className="font-medium">Mật khẩu</span>
              <input
                type="password"
                required
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="h-9 rounded-lg border bg-background px-3 text-sm outline-none focus:ring-2 focus:ring-primary/40"
              />
            </label>
          </>
        )}

        {otpNotice ? (
          <p className="m-0 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700">
            {otpNotice}
          </p>
        ) : null}
        {error ? (
          <p className="m-0 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">
            {error}
          </p>
        ) : null}
        <button
          type="submit"
          disabled={busy}
          className="h-9 rounded-lg bg-primary px-4 text-sm font-medium text-primary-foreground transition-opacity hover:opacity-90 disabled:opacity-50"
        >
          {busy
            ? isOtp && otpStep === "email" && !isPasswordAlias
              ? "Đang gửi mã…"
              : "Đang xác thực…"
            : isOtp && !isPasswordAlias
              ? otpStep === "email"
                ? "Gửi mã OTP"
                : "Xác nhận & Đăng nhập"
              : "Đăng nhập"}
        </button>
      </form>
    </div>
  );
}
