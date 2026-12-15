import {
  BookOpen,
  Bot,
  ClipboardCheck,
  Cpu,
  Database,
  Ellipsis,
  FlaskConical,
  Flag,
  Gauge,
  GitCompare,
  History,
  LayoutDashboard,
  ListChecks,
  type LucideIcon,
  Scale,
  ScanSearch,
  Settings,
  ShieldAlert,
  Users,
  Workflow,
} from "lucide-react";

/**
 * Menu chính: trên cùng là cổng vào (kiểm một checkpoint theo quy trình kiểm tra, ra một kết luận), Tổng quan, rồi năm
 * bước của luồng shelf picking (chuẩn bị → huấn luyện → đánh giá → quyết định → kết quả), mỗi bước một trang. Các trang
 * cũ (robot, dataset, model, hàng chờ duyệt...) gom vào nhóm "Thêm". Mỗi mục có một dòng mô tả để hiện trong khung trượt
 * ra của rail và ô tìm nhanh.
 */
export type NavItem = { href: string; label: string; icon: LucideIcon; desc: string; adminOnly?: boolean };
export type NavGroup = { label: string; icon: LucideIcon; desc: string; items: NavItem[] };

export const GATEWAY: NavItem = {
  href: "/",
  label: "Kiểm checkpoint",
  icon: ScanSearch,
  desc: "Chọn checkpoint và quy trình, ra một kết luận",
};
// Mục "Tổng quan" giữ trên rail nhưng mở màn đầu (cổng vào): "Việc cần bạn" và bắt đầu Huấn luyện / Kiểm tra.
// Trang /overview cũ đã bỏ, đường dẫn cũ chuyển về đây.
export const HOME: NavItem = { href: "/", label: "Tổng quan", icon: LayoutDashboard, desc: "Việc cần bạn, bắt đầu huấn luyện hoặc kiểm tra" };
/** Một màn cho cả luồng: Chuẩn bị → Huấn luyện → 5 bước kiểm tra → Lên robot thật (thay Model, Pipeline, nhóm Chuẩn bị). */
export const WORKFLOW_NAV: NavItem = {
  href: "/workflow",
  label: "Workflow",
  icon: Workflow,
  desc: "Chuẩn bị, huấn luyện, kiểm tra và duyệt checkpoint trên một sơ đồ",
};
export const RUNNERS_NAV: NavItem = { href: "/runners", label: "GPU Runner", icon: Cpu, desc: "Máy GPU theo tài khoản và runner dùng chung" };
export const SETTINGS_NAV: NavItem = { href: "/settings", label: "Cài đặt", icon: Settings, desc: "Token Hugging Face của bạn" };
export const GUIDE: NavItem = { href: "/huong-dan", label: "Hướng dẫn", icon: BookOpen, desc: "Cách dùng app, đọc kết quả" };

/** Năm bước + 2 bước vòng lặp ROBIT, giữ cho thanh bước `FlowStepsBar`. */
export const FLOW: NavItem[] = [
  { href: "/datasets", label: "Dữ liệu", icon: Database, desc: "Sinh, lọc, gộp và kiểm tra dataset" },
  { href: "/train", label: "Huấn luyện", icon: Gauge, desc: "Chọn model, số bước, theo dõi lượt huấn luyện" },
  { href: "/workflow", label: "Đánh giá", icon: FlaskConical, desc: "Bộ thử phát triển, Wilson 95%, độ trễ và VRAM" },
  { href: "/compare", label: "So sánh", icon: GitCompare, desc: "Biên Pareto giữa các checkpoint và đề xuất" },
  { href: "/decide", label: "Quyết định", icon: Scale, desc: "Chọn checkpoint cuối, cam kết trước kiểm tra cuối" },
  { href: "/results", label: "Kết quả", icon: Flag, desc: "Kiểm tra cuối trên bộ thử đã khóa" },
];

/** Bốn mục Chuẩn bị: là 4 nút đầu sơ đồ Workflow, không còn nhóm riêng trên menu (vẫn tìm được ở ô tìm nhanh). */
export const PREP_ITEMS: NavItem[] = [
  { href: "/tasks", label: "Tác vụ", icon: ListChecks, desc: "Tác vụ gắp và level" },
  { href: "/datasets", label: "Bộ dữ liệu", icon: Database, desc: "Dataset LeRobot, tải lên và kiểm tra" },
  { href: "/scenarios", label: "Kịch bản", icon: ShieldAlert, desc: "Sinh và quản lý kịch bản thử (dev / test)" },
  { href: "/robots", label: "Robot", icon: Bot, desc: "Hồ sơ robot, URDF và USD" },
];

/** Menu chính: Tổng quan, Workflow, rồi nhóm "Khác" cho các trang còn lại. */
export const NAV_GROUPS: NavGroup[] = [
  {
    label: "Khác",
    icon: Ellipsis,
    desc: "So sánh, hàng chờ duyệt, tài khoản và nhật ký",
    items: [
      { href: "/evals/manage", label: "Quản lý eval", icon: ScanSearch, desc: "Thống kê, loại lỗi, video lỗi, tải eval lên" },
      { href: "/compare", label: "So sánh · Pareto", icon: GitCompare, desc: "Biên Pareto giữa các checkpoint và đề xuất" },
      { href: "/review", label: "Duyệt", icon: ClipboardCheck, desc: "Hàng chờ của người duyệt" },
      { href: "/accounts", label: "Tài khoản", icon: Users, desc: "Phân quyền Kỹ sư / Người duyệt cho tài khoản email", adminOnly: true },
      { href: "/audit", label: "Nhật ký", icon: History, desc: "Ai làm gì, lúc nào" },
    ],
  },
];

export const ALL_ITEMS: NavItem[] = [HOME, WORKFLOW_NAV, ...PREP_ITEMS, RUNNERS_NAV, SETTINGS_NAV, GUIDE, ...NAV_GROUPS.flatMap((g) => g.items)];

const ALIAS: [string, string][] = [
  ["/checks", "/"],
  ["/checkpoints", "/workflow"],
  ["/models", "/workflow"],
  ["/validate", "/workflow"],
  ["/jobs", "/workflow"],
  ["/training", "/workflow"],
  ["/train", "/workflow"],
  ["/prepare", "/workflow"],
  ["/tasks", "/workflow"],
  ["/datasets", "/workflow"],
  ["/scenarios", "/workflow"],
  ["/robots", "/workflow"],
  ["/decide", "/workflow"],
  ["/results", "/evals/reports"],
  ["/evals/manage", "/evals/manage"],
  ["/evals", "/evals/reports"],
];

/** Mục khớp dài nhất thắng: ở /evals/reports chỉ "Lượt đánh giá" sáng. */
export function activeHref(pathname: string): string | undefined {
  const alias = ALIAS.find(([p]) => pathname === p || pathname.startsWith(`${p}/`));
  if (alias) return alias[1];
  return ALL_ITEMS.map((i) => i.href)
    .filter((h) => (h === "/" ? pathname === "/" : pathname === h || pathname.startsWith(`${h}/`)))
    .sort((a, b) => b.length - a.length)[0];
}

export function activeGroup(pathname: string): NavGroup | undefined {
  const href = activeHref(pathname);
  return NAV_GROUPS.find((g) => g.items.some((i) => i.href === href));
}

export const NAV_WIDE_COOKIE = "nav_wide";
