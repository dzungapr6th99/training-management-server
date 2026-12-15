"use client";

import { Bot, ChevronLeft, Menu, Search, X } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { bucketOf } from "@/components/CheckChain";
import { CopilotSidebar, useCopilot } from "@/components/CopilotProvider";
import { buildProgress, loadEvalData } from "@/lib/evalProgress";
import { isJobActive } from "@/lib/format";
import { useAuthState, type Identity } from "@/lib/identity";
import { activeGroup, activeHref, ALL_ITEMS, GUIDE, HOME, NAV_GROUPS, NAV_WIDE_COOKIE, RUNNERS_NAV, SETTINGS_NAV, type NavGroup, WORKFLOW_NAV } from "@/lib/nav";
import { ROLE_LABEL, type Role } from "@/lib/role";
import { cn } from "@/lib/utils";
import { announceDropup, useCloseOnOtherDropup } from "@/lib/dropup";

import { Landing, LANDING_PATH } from "@/components/landing/Landing";
import { Tag } from "@/components/app";

import { CommandPalette } from "./CommandPalette";
import { Logo } from "./Logo";
import { TourHelpButton, TourProvider } from "./Tour";

/**
 * Khung app: rail tối bên trái (mỗi nhóm một ô, bấm mở khung trượt ra có mô tả từng mục), mở rộng được thành sidebar
 * tối 256px; thanh trên 56px; nội dung. Trên điện thoại rail ẩn, nút menu ở thanh trên mở sidebar dạng ngăn kéo.
 * Thanh trên: ô tìm giả ở giữa (mở hộp tìm nhanh, hoặc Ctrl/⌘ K), bên phải là hộp tài khoản (vai trò, sáng / tối,
 * Hướng dẫn). Rail cuộn được khi màn thấp.
 * Huy hiệu trên rail lấy từ backend (cùng nguồn với Tổng quan), cập nhật 30 giây một lần khi tab đang mở.
 */

type Signals = { decide: number; running: number };

function useNavSignals(): Signals | null {
  const [s, setS] = useState<Signals | null>(null);
  useEffect(() => {
    let live = true;
    async function load() {
      if (document.visibilityState === "hidden") return;
      const d = await loadEvalData();
      if (!live) return;
      const p = buildProgress(d);
      const decide = d.queue.filter((q) => {
        const x = p.get(q.model_id);
        return x ? bucketOf(x) === "decide" : false;
      }).length;
      setS({ decide, running: d.jobs.filter((j) => isJobActive(j.status)).length });
    }
    load();
    const id = setInterval(load, 30000);
    return () => {
      live = false;
      clearInterval(id);
    };
  }, []);
  return s;
}

/** Huy hiệu trên rail: số checkpoint chờ người duyệt trên nhóm Thêm (chứa Duyệt), chấm "đang chạy" trên Huấn luyện. */
function Badge({ group, href, signals }: { group?: NavGroup; href?: string; signals: Signals | null }) {
  if (!signals) return null;
  if (group?.items.some((i) => i.href === "/review") && signals.decide > 0)
    return (
      <span className="absolute top-1.5 right-3.5 grid h-4 min-w-4 place-items-center rounded-full bg-review px-1 text-[10px] font-bold text-white">
        {signals.decide}
        <span className="sr-only"> checkpoint chờ quyết định</span>
      </span>
    );
  if (href === WORKFLOW_NAV.href && signals.running > 0)
    return (
      <span className="nav-live absolute top-2 right-4.5" title={`${signals.running} job đang chạy hoặc chờ`}>
        <span className="sr-only">{signals.running} job đang chạy hoặc chờ</span>
      </span>
    );
  return null;
}

function RoleControl({ me, onLogout }: { me: Identity | null; onLogout: () => void }) {
  const router = useRouter();
  const [loggingOut, setLoggingOut] = useState(false);
  const mode = me?.mode as string | undefined;
  const isFixed = mode === "fixed";
  const isOtp = mode === "otp";
  const canLogout = isFixed || isOtp;
  const signedIn = mode === "cloudflare" || canLogout;
  const account = signedIn && me ? (
    <div className="flex items-center justify-between gap-2">
      <div className="grid min-w-0 gap-1.5">
        <span className="truncate text-xs text-foreground">{me.email}</span>
        {/* Vai trò và nhóm dạng nhãn; khách (không thuộc nhóm nào) chỉ xem dữ liệu public. */}
        <span className="flex flex-wrap gap-1">
          <Tag tone={me.admin || me.role === "reviewer" ? "review" : "info"}>{me.admin ? "Admin" : ROLE_LABEL[me.role]}</Tag>
          {me.groups?.length ? (
            me.groups.map((g) => <Tag key={g.id}>{g.name}</Tag>)
          ) : (
            <Tag tone="warn">Khách</Tag>
          )}
        </span>
      </div>
      {canLogout ? (
        <button
          type="button"
          disabled={loggingOut}
          onClick={async () => {
            setLoggingOut(true);
            await fetch("/api/auth/logout", { method: "POST", credentials: "include" }).catch(() => undefined);
            setLoggingOut(false);
            onLogout();
            router.refresh();
          }}
          className="shrink-0 rounded-md border px-2.5 py-1 text-xs text-foreground transition-colors hover:bg-muted disabled:opacity-50"
        >
          {loggingOut ? "…" : "Đăng xuất"}
        </button>
      ) : null}
    </div>
  ) : null;
  // Vai trò lấy theo tài khoản và nhóm (spec 010); không còn công tắc đổi vai trò trên giao diện.
  return account;
}

/**
 * Tài khoản ở góc trên bên phải: chữ tắt + email (đăng nhập Cloudflare) hoặc vai trò (chế độ dev), bấm mở hộp có email,
 * nhãn vai trò và nhóm, công tắc sáng / tối duy nhất của app, Cài đặt, GPU Runner và Hướng dẫn. Đăng nhập rồi thì chữ tắt theo vai trò backend trả về, không
 * theo cookie.
 */
function AccountPopover({
  me,
  onLogout,
  pathname,
  className,
}: {
  me: Identity | null;
  onLogout: () => void;
  pathname: string;
  className?: string;
}) {
  return (
    <div
      id="nav-account"
      role="dialog"
      aria-label="Tài khoản"
      className={cn(
        "nav-pop z-40 grid w-[19rem] max-w-[calc(100vw-2rem)] gap-3 rounded-2xl border bg-card p-4 text-foreground shadow-[0_24px_48px_-20px_rgb(21_27_34/0.4)]",
        className,
      )}
    >
      <RoleControl me={me} onLogout={onLogout} />
      <div className="-mx-2 grid gap-1 border-t px-2 pt-2.5">
        <Link
          href={SETTINGS_NAV.href}
          aria-current={pathname === SETTINGS_NAV.href ? "page" : undefined}
          className="flex items-center gap-2.5 rounded-lg px-2 py-1.5 text-[13px] text-foreground hover:bg-muted hover:text-primary hover:no-underline aria-[current=page]:bg-muted"
        >
          <SETTINGS_NAV.icon className="size-4 text-muted-foreground" aria-hidden />
          <span className="font-medium">{SETTINGS_NAV.label}</span>
        </Link>
        <Link
          href={RUNNERS_NAV.href}
          aria-current={pathname === RUNNERS_NAV.href || pathname.startsWith(`${RUNNERS_NAV.href}/`) ? "page" : undefined}
          className="flex items-center gap-2.5 rounded-lg px-2 py-1.5 text-[13px] text-foreground hover:bg-muted hover:text-primary hover:no-underline aria-[current=page]:bg-muted"
        >
          <RUNNERS_NAV.icon className="size-4 text-muted-foreground" aria-hidden />
          <span className="font-medium">{RUNNERS_NAV.label}</span>
        </Link>
        <Link
          href={GUIDE.href}
          aria-current={pathname === GUIDE.href ? "page" : undefined}
          className="flex items-center gap-2.5 rounded-lg px-2 py-1.5 text-[13px] text-foreground hover:bg-muted hover:text-primary hover:no-underline aria-[current=page]:bg-muted"
        >
          <GUIDE.icon className="size-4 text-muted-foreground" aria-hidden />
          <span className="font-medium">{GUIDE.label}</span>
        </Link>
      </div>
      <p className="m-0 text-xs text-muted-foreground">Mọi số liệu lấy từ backend · kết quả sim là sim</p>
    </div>
  );
}

function accountMeta(role: Role, me: Identity | null) {
  const mode = me?.mode as string | undefined;
  const signedIn = (mode === "cloudflare" || mode === "fixed" || mode === "otp") && !!me;
  const label = signedIn ? (me.email ?? ROLE_LABEL[me.role]) : ROLE_LABEL[role];
  const roleText = signedIn ? (me.admin ? "Admin" : ROLE_LABEL[me.role]) : ROLE_LABEL[role];
  const initials = signedIn && me.admin ? "AD" : (signedIn ? me.role : role) === "reviewer" ? "ND" : "KS";
  return { label, roleText, initials };
}

function AccountMenu({
  role,
  me,
  onLogout,
  pathname,
  open,
  onToggle,
}: {
  role: Role;
  me: Identity | null;
  onLogout: () => void;
  pathname: string;
  open: boolean;
  onToggle: () => void;
}) {
  const { label, roleText, initials } = accountMeta(role, me);
  return (
    <div className="relative md:hidden">
      <button
        type="button"
        data-nav-account
        onClick={onToggle}
        aria-expanded={open}
        aria-controls="nav-account"
        aria-label={`Tài khoản và vai trò: ${roleText}`}
        className="inline-flex h-8 max-w-64 items-center gap-2 rounded-full border py-0 pr-3 pl-1 text-xs transition-colors hover:bg-muted aria-expanded:bg-muted"
      >
        <span className="grid size-6 shrink-0 place-items-center rounded-full bg-foreground text-[10px] font-bold text-background">
          {initials}
        </span>
        <span className="hidden truncate sm:block">{label}</span>
      </button>
      {open ? (
        <AccountPopover
          me={me}
          onLogout={onLogout}
          pathname={pathname}
          className="absolute top-10 right-0"
        />
      ) : null}
    </div>
  );
}

const tile =
  "relative grid w-[72px] min-h-[60px] place-content-center justify-items-center gap-1 rounded-xl px-0.5 py-2 text-center text-[10.5px] leading-[1.15] font-medium text-[var(--nav-foreground)] transition-colors hover:bg-white/8 hover:text-white hover:no-underline aria-[current=page]:text-white";

function Rail({
  pathname,
  signals,
  fly,
  setFly,
  role,
  me,
  accountOpen,
  onToggleAccount,
  copilot,
}: {
  pathname: string;
  signals: Signals | null;
  fly: string | null;
  setFly: (g: string | null) => void;
  role: Role;
  me: Identity | null;
  accountOpen: boolean;
  onToggleAccount: () => void;
  copilot: { open: boolean; busy: boolean; turns: number; toggle: () => void };
}) {
  const { roleText, initials } = accountMeta(role, me);
  const group = activeGroup(pathname);
  const href = activeHref(pathname);
  const renderGroupButton = (g: (typeof NAV_GROUPS)[number]) => (
    <button
      key={g.label}
      type="button"
      className={cn(tile, (fly === g.label || group === g) && "bg-white/10 text-white", group === g && "nav-current")}
      aria-expanded={fly === g.label}
      aria-controls="nav-flyout"
      data-nav-group={g.label}
      onClick={() => setFly(fly === g.label ? null : g.label)}
    >
      <g.icon className="size-5" aria-hidden />
      {g.label}
      <Badge group={g} signals={signals} />
    </button>
  );
  return (
    <nav
      aria-label="Điều hướng"
      className="nav-shell flex h-full flex-col items-center gap-1 overflow-x-hidden overflow-y-auto px-2 pt-4 pb-3 [scrollbar-width:none] [&>*]:shrink-0"
    >
      <Link href="/" className="mt-1 mb-3 hover:no-underline" aria-label="GraspTransfer: Kiểm checkpoint">
        <Logo />
      </Link>
      {[HOME, WORKFLOW_NAV].map((i) => (
        <Link
          key={i.href}
          href={i.href}
          className={cn(tile, href === i.href && "nav-current")}
          aria-current={href === i.href ? "page" : undefined}
        >
          <i.icon className="size-5" aria-hidden />
          {i.label}
          <Badge href={i.href} signals={signals} />
        </Link>
      ))}
      <span className="my-1 h-px w-10 bg-white/10" aria-hidden />
      {NAV_GROUPS.map(renderGroupButton)}
      <span className="flex-1" />
      <TourHelpButton className={tile} text="Hướng dẫn" />
      {/* AI Copilot: viền gradient màu theme chạy vòng quanh ô (cùng kiểu viền vùng sáng của tour) để dễ thấy trên rail. */}
      <button
        type="button"
        data-copilot-ui
        data-tour="copilot"
        onClick={copilot.toggle}
        aria-expanded={copilot.open}
        aria-label={copilot.open ? "Thu gọn AI Copilot" : "Mở AI Copilot"}
        className={cn(tile, "agent-orbit text-white", copilot.open && "bg-white/10")}
      >
        <Bot className="size-5" aria-hidden />
        AI Copilot
        {copilot.busy || copilot.turns > 0 ? (
          <span className="absolute top-1.5 right-3.5 grid h-4 min-w-4 place-items-center rounded-full bg-emerald-500 px-1 text-[10px] font-bold text-white tabular-nums">
            {copilot.busy ? "…" : copilot.turns}
          </span>
        ) : null}
      </button>
      <button
        type="button"
        data-nav-account
        onClick={onToggleAccount}
        aria-expanded={accountOpen}
        aria-controls="nav-account"
        aria-label={`Tài khoản và vai trò: ${roleText}`}
        title={roleText}
        className={cn(tile, accountOpen && "bg-white/10 text-white")}
      >
        <span className="grid size-7 place-items-center rounded-full bg-white/15 text-[11px] font-bold text-white">
          {initials}
        </span>
        <span className="truncate max-w-[64px]">Tài khoản</span>
      </button>
    </nav>
  );
}

const row =
  "relative flex h-9 items-center gap-3 rounded-lg px-3 text-sm whitespace-nowrap text-[var(--nav-foreground)] transition-colors hover:bg-white/7 hover:text-white hover:no-underline";

function Wide({
  pathname,
  signals,
  isAdmin = false,
  onNarrow,
  onNavigate,
}: {
  pathname: string;
  signals: Signals | null;
  isAdmin?: boolean;
  onNarrow?: () => void;
  onNavigate?: () => void;
}) {
  const href = activeHref(pathname);
  const item = (i: (typeof ALL_ITEMS)[number]) => {
    const on = href === i.href;
    return (
      <Link
        key={i.href}
        href={i.href}
        onClick={onNavigate}
        aria-current={on ? "page" : undefined}
        className={cn(row, on && "bg-white/12 font-semibold text-white [&_svg]:text-[#7fb3ff]")}
      >
        <i.icon className="size-4 shrink-0" aria-hidden />
        {i.label}
        {i.href === "/review" && signals && signals.decide > 0 ? (
          <span className="ml-auto grid h-[18px] min-w-[18px] place-items-center rounded-full bg-review px-1.5 text-[10.5px] font-bold text-white">
            {signals.decide}
          </span>
        ) : i.href === WORKFLOW_NAV.href && signals && signals.running > 0 ? (
          <span className="nav-live ml-auto" title={`${signals.running} job đang chạy hoặc chờ`} />
        ) : null}
      </Link>
    );
  };
  return (
    <nav aria-label="Điều hướng" className="nav-shell flex h-full flex-col gap-0.5 overflow-x-hidden overflow-y-auto px-3 pt-4 pb-3">
      <Link href="/" onClick={onNavigate} className="flex items-center gap-3 px-2 pt-1 pb-4 hover:no-underline">
        <Logo size={28} />
        <span className="min-w-0">
          <b className="block text-[15px] leading-tight font-bold text-white">GraspTransfer</b>
          <small className="block text-[11px] whitespace-nowrap text-[#7f8b9c]">Sim · Đánh giá · Kiểm tra trước robot</small>
        </span>
      </Link>
      {item(HOME)}
      {item(WORKFLOW_NAV)}
      {NAV_GROUPS.map((g) => (
        <div key={g.label} className="mt-3 border-t border-white/8">
          <div className="px-3 pt-3 pb-1 text-[10.5px] font-semibold tracking-wider uppercase whitespace-nowrap text-[#6f7b8c]">
            {g.label}
          </div>
          <div className="grid gap-0.5">{g.items.filter((i) => !i.adminOnly || isAdmin).map(item)}</div>
        </div>
      ))}
      <div className="mt-auto grid gap-2 border-t border-white/8 pt-3">
        {onNarrow ? (
          <button
            type="button"
            onClick={onNarrow}
            className="inline-flex h-8 items-center justify-center gap-2 rounded-lg border border-white/10 text-xs text-[#9aa6b6] transition-colors hover:bg-white/8 hover:text-white"
          >
            <ChevronLeft className="size-4" aria-hidden />
            Thu gọn
          </button>
        ) : (
          <span className="text-xs text-[#7f8b9c]">Kết quả sim là sim</span>
        )}
      </div>
    </nav>
  );
}

export function AppShell({
  role,
  children,
}: {
  role: Role;
  initialWide?: boolean;
  children: React.ReactNode;
}) {
  const pathname = usePathname();
  const auth = useAuthState();
  const { agent } = useCopilot();
  const signals = useNavSignals();
  const authModeStr = auth.authMode as string | null;
  const needsLogin = (authModeStr === "fixed" || authModeStr === "otp") && !auth.loading && !auth.me;
  const [fly, setFly] = useState<string | null>(null);
  const [account, setAccount] = useState(false);
  const closeAccount = useCallback(() => setAccount(false), []);
  useCloseOnOtherDropup("account", closeAccount); // hộp Hàng chờ mở thì đóng menu tài khoản
  const [palette, setPalette] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const flyRef = useRef<HTMLDivElement>(null);

  // Đổi trang thì đóng mọi khung đang mở.
  useEffect(() => {
    setFly(null);
    setAccount(false);
    setDrawer(false);
  }, [pathname]);

  useEffect(() => {
    if (fly) flyRef.current?.querySelector<HTMLElement>("a")?.focus();
  }, [fly]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPalette((v) => !v);
        return;
      }
      if (e.key === "Escape") {
        if (fly) {
          const g = fly;
          setFly(null);
          document.querySelector<HTMLElement>(`[data-nav-group="${CSS.escape(g)}"]`)?.focus();
        } else if (account) {
          setAccount(false);
          document.querySelector<HTMLElement>("[data-nav-account]")?.focus();
        } else if (drawer) setDrawer(false);
      }
    }
    function onDown(e: MouseEvent) {
      const t = e.target as HTMLElement;
      if (fly && !t.closest("#nav-flyout,[data-nav-group]")) setFly(null);
      if (account && !t.closest("#nav-account,[data-nav-account]")) setAccount(false);
    }
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onDown);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onDown);
    };
  }, [fly, account, drawer]);

  const group = NAV_GROUPS.find((g) => g.label === fly);
  const href = activeHref(pathname);

  // Lần tải đầu, chưa biết chế độ đăng nhập: nền trống, để khách chưa đăng nhập không thấy khung app chớp qua.
  if (auth.loading && auth.authMode === null && pathname !== LANDING_PATH) {
    return <div className="min-h-svh bg-background" aria-busy="true" />;
  }

  // Chưa đăng nhập (chế độ fixed / otp): trang giới thiệu thay cho app; /gioi-thieu xem lại trang đó khi đã đăng nhập.
  if (needsLogin || pathname === LANDING_PATH) {
    return <Landing loginMode={needsLogin} authMode={authModeStr} onSignedIn={auth.refresh} />;
  }

  return (
    <TourProvider user={auth.me?.email ?? null}>
    <div
      className="grid min-h-svh grid-cols-1 md:grid-cols-[84px_minmax(0,1fr)]"
    >
      <div className="relative z-30 hidden md:block">
        <div className="sticky top-0 h-svh">
          <Rail
            pathname={pathname}
            signals={signals}
            fly={fly}
            setFly={(g) => {
              setAccount(false);
              setFly(g);
            }}
            role={role}
            me={auth.me}
            accountOpen={account}
            copilot={{
              open: agent.copilotOpen,
              busy: agent.busy,
              turns: agent.turns.length,
              toggle: () => (agent.copilotOpen ? agent.setCopilotOpen(false) : agent.openCopilot()),
            }}
            onToggleAccount={() => {
              setFly(null);
              const next = !account;
              setAccount(next);
              if (next) announceDropup("account"); // mở menu tài khoản thì đóng hộp Hàng chờ
            }}
          />
          {group ? (
            <div
              id="nav-flyout"
              ref={flyRef}
              role="dialog"
              aria-label={group.label}
              className="nav-pop absolute top-0 bottom-0 left-[84px] w-[300px] border-r bg-card px-4 py-5 shadow-[18px_0_40px_-24px_rgb(21_27_34/0.35)]"
            >
              <h2 className="m-0 text-base font-bold">{group.label}</h2>
              <p className="mt-1 mb-4 text-xs text-muted-foreground">{group.desc}</p>
              <div className="grid gap-0.5">
                {group.items.filter((i) => !i.adminOnly || Boolean(auth.me?.admin)).map((i) => (
                  <Link
                    key={i.href}
                    href={i.href}
                    aria-current={href === i.href ? "page" : undefined}
                    className="grid grid-cols-[32px_1fr_auto] items-center gap-3 rounded-xl p-2 text-foreground transition-colors hover:bg-muted hover:no-underline aria-[current=page]:bg-muted"
                  >
                    <span className="grid size-8 place-items-center rounded-lg border bg-muted/60">
                      <i.icon className="size-4" aria-hidden />
                    </span>
                    <span className="min-w-0">
                      <b className="block text-[13px] font-semibold">{i.label}</b>
                      <small className="block text-xs leading-snug text-muted-foreground">{i.desc}</small>
                    </span>
                    {i.href === "/review" && signals && signals.decide > 0 ? (
                      <span className="rounded-full bg-review-soft px-2 text-[11.5px] font-semibold text-review">{signals.decide}</span>
                    ) : null}
                  </Link>
                ))}
              </div>
            </div>
          ) : null}
          {account ? (
            <AccountPopover
              me={auth.me}
              onLogout={auth.refresh}
              pathname={pathname}
              // Drop-up: mở lên trên, đáy nằm trên hàng của nút Hàng chờ (fixed bottom-4) để không bị nó đè.
              className="absolute bottom-16 left-[88px] origin-bottom-left"
            />
          ) : null}
        </div>
      </div>

      <div className="min-w-0">
        {/* Thanh đầu trang (tên trang, ô tìm) chỉ còn trên điện thoại vì có nút mở menu; từ md trở lên bỏ, Ctrl/⌘ K vẫn mở
            hộp tìm nhanh. Giữ markup ở đây để dùng lại khi cần. */}
        <header className="sticky top-0 z-20 grid h-14 grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-3 border-b bg-background/85 px-4 backdrop-blur md:hidden md:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setDrawer(true)}
              className="grid size-9 shrink-0 place-items-center rounded-lg border md:hidden"
              aria-label="Mở menu"
            >
              <Menu className="size-4" aria-hidden />
            </button>
            <span className="truncate text-sm text-muted-foreground">
              {ALL_ITEMS.find((i) => i.href === href)?.label ?? "GraspTransfer"}
            </span>
          </div>
          {/* Ô tìm giả ở giữa (như trang tài liệu Bootstrap): bấm mở hộp tìm nhanh, cùng hộp với Ctrl/⌘ K. */}
          <button
            type="button"
            onClick={() => setPalette(true)}
            aria-label="Tìm nhanh (Ctrl K)"
            className="flex h-9 w-9 items-center justify-center gap-2 rounded-lg border bg-muted/50 text-sm text-muted-foreground transition-colors hover:bg-muted sm:w-[min(26rem,36vw)] sm:justify-start sm:px-3"
          >
            <Search className="size-4 shrink-0" aria-hidden />
            <span className="hidden truncate sm:inline">Tìm trang, checkpoint…</span>
            <kbd className="ml-auto hidden rounded-[5px] border bg-background px-1.5 font-mono text-[11px] md:inline">Ctrl K</kbd>
          </button>
          <div className="flex min-w-0 items-center justify-end gap-2">
            {signals && signals.running > 0 ? (
              <Link
                href="/jobs"
                className="hidden truncate rounded-full border border-info/25 bg-info-soft px-2.5 py-0.5 text-xs font-semibold text-info hover:no-underline lg:inline"
              >
                {signals.running} job đang chạy / chờ
              </Link>
            ) : null}
            <span className="hidden h-8 w-40 sm:block" aria-hidden />
            <AccountMenu
              role={role}
              me={auth.me}
              onLogout={auth.refresh}
              pathname={pathname}
              open={account}
              onToggle={() => {
                setFly(null);
                setAccount(!account);
              }}
            />
          </div>
        </header>
        {/* Điện thoại: nút (?) xem lại tour và AI Copilot nổi trên thanh đầu trang. Từ md trở lên hai nút này nằm trên rail
            (không còn thanh đầu trang, nút nổi sẽ đè nút của trang). z-30: trên thanh đầu trang, dưới nền mờ (z-40) của dialog. */}
        <div className="fixed top-3 right-4 z-30 flex items-center gap-2 md:hidden">
        <TourHelpButton />
        <button
          type="button"
          data-copilot-ui
          data-tour="copilot"
          onClick={() => (agent.copilotOpen ? agent.setCopilotOpen(false) : agent.openCopilot())}
          aria-expanded={agent.copilotOpen}
          aria-label={agent.copilotOpen ? "Thu gọn AI Copilot" : "Mở AI Copilot"}
          className={cn(
            "inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-xs font-medium shadow-xs transition-colors",
            agent.copilotOpen
              ? "border-primary bg-primary/10 text-primary backdrop-blur"
              : "bg-card/95 text-foreground backdrop-blur hover:bg-muted",
          )}
        >
          <Bot className="size-4" aria-hidden />
          <span className="hidden sm:inline">AI Copilot</span>
          {agent.busy ? (
            <span className="rounded-full bg-emerald-500 px-1.5 text-[10px] font-bold text-white">…</span>
          ) : agent.turns.length > 0 ? (
            <span className="rounded-full bg-emerald-500 px-1.5 text-[10px] font-bold text-white tabular-nums">
              {agent.turns.length}
            </span>
          ) : null}
        </button>
        </div>
        <div className="flex min-w-0 items-start">
          <div className="min-w-0 flex-1">{children}</div>
          <CopilotSidebar />
        </div>
      </div>

      {drawer ? (
        <div className="fixed inset-0 z-50 md:hidden" role="dialog" aria-label="Menu">
          <button type="button" className="absolute inset-0 bg-black/40" aria-label="Đóng menu" onClick={() => setDrawer(false)} />
          <div className="nav-pop absolute inset-y-0 left-0 w-[280px] max-w-[85vw]">
            <Wide pathname={pathname} signals={signals} isAdmin={Boolean(auth.me?.admin)} onNavigate={() => setDrawer(false)} />
            <button
              type="button"
              onClick={() => setDrawer(false)}
              className="absolute top-3 right-3 grid size-8 place-items-center rounded-lg text-[#9aa6b6] hover:bg-white/8"
              aria-label="Đóng menu"
            >
              <X className="size-4" aria-hidden />
            </button>
          </div>
        </div>
      ) : null}

      <CommandPalette open={palette} isAdmin={Boolean(auth.me?.admin)} onClose={() => setPalette(false)} />
    </div>
    </TourProvider>
  );
}
