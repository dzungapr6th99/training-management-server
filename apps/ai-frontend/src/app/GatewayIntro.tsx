"use client";

import { CornerDownLeft, FlaskConical, Gauge, MessageSquareText, Sparkles } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";

import { useCopilot } from "@/components/CopilotProvider";
import { interpret, type Vocab } from "@/lib/promptMatch";
import { cn } from "@/lib/utils";

import { type CopilotFormsProps, type CopilotMode, type useGatewayAgent } from "./GatewayAgent";
import { type Inbox, InboxList } from "./InboxList";
import { type TaskResult, TaskResults } from "./TaskResults";

function detectRuleMode(text: string, vocab?: Vocab | null): CopilotMode {
  const q = text.toLowerCase();
  if (/\b(sinh|tạo|generate)\b.*\b(dataset|dữ liệu|data)\b|\b(dataset|dữ liệu)\b.*\b(mới|sinh|tạo)\b/.test(q)) {
    return "dataset";
  }
  if (vocab) {
    const intents = interpret(text, vocab);
    if (intents[0]?.mode === "train") return "train";
    if (intents[0]?.mode === "check") return "check";
  }
  if (/\b(train|huấn luyện|fine[- ]?tune|học)\b/.test(q)) return "train";
  if (/\b(kiểm|check|đánh giá|eval|test)\b/.test(q)) return "check";
  if (/\b(dataset|dữ liệu)\b/.test(q)) return "dataset";
  return "other";
}

export type GatewayMode = "check" | "train" | null;

function greet(hour: number | null): string {
  if (hour === null) return "Xin chào";
  if (hour < 4) return "Chào bạn";
  if (hour < 11) return "Chào buổi sáng";
  if (hour < 13) return "Chào buổi trưa";
  if (hour < 18) return "Chào buổi chiều";
  return "Chào buổi tối";
}

const noop = () => () => {};

/** Lời chào theo giờ của máy người xem (server render "Xin chào", trình duyệt đổi theo giờ địa phương). */
function Greeting() {
  const hour = useSyncExternalStore(
    noop,
    () => new Date().getHours(),
    () => null,
  );
  return <>{greet(hour)}</>;
}

const CHOICES = [
  {
    mode: "train" as const,
    icon: Gauge,
    title: "Huấn luyện một model",
    short: "Huấn luyện",
    desc: "Train model mới từ một dataset, hoặc train tiếp từ một checkpoint",
  },
  {
    mode: "check" as const,
    icon: FlaskConical,
    title: "Kiểm tra một model",
    short: "Kiểm tra",
    desc: "Checkpoint này đã sẵn sàng lên robot chưa? Một kết luận, kèm bằng chứng từng bước",
  },
];

const EXAMPLES = ["train tiếp model kệ tốt nhất", "kiểm checkpoint mới nhất"];

/**
 * Đổi màn (đầu cổng ↔ form) bằng View Transitions nếu trình duyệt có và người dùng không tắt chuyển động: ô mô tả và lựa
 * chọn đang bấm "trượt" vào chỗ mới (`view-transition-name`), phần còn lại mờ dần. Ảnh chụp sau được chụp khi trang đã
 * đổi (`useEffect` theo `mode`), có hạn chót để không treo.
 */
function useNavigate(mode: GatewayMode) {
  const router = useRouter();
  const pending = useRef<(() => void) | null>(null);
  useEffect(() => {
    pending.current?.();
    pending.current = null;
  }, [mode]);
  return (href: string) => {
    const go = () => router.push(href, { scroll: false });
    const doc = document as Document & { startViewTransition?: (cb: () => Promise<void>) => unknown };
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!doc.startViewTransition || still) return go();
    doc.startViewTransition(
      () =>
        new Promise<void>((resolve) => {
          pending.current = resolve;
          setTimeout(resolve, 800);
          go();
        }),
    );
  };
}

/**
 * Ô mô tả bằng lời: gõ việc cần làm, dưới ô hiện vài cách hiểu (so với tên lab đã có, không dùng LLM). Enter / bấm một
 * cách hiểu thì mở form tương ứng đã điền sẵn; người dùng vẫn xem lại và tự bấm gửi.
 */
function PromptBox({
  vocab,
  compact,
  agent,
}: {
  vocab?: Vocab | null;
  compact: boolean;
  onGo?: (href: string) => void;
  agent: ReturnType<typeof useGatewayAgent>;
}) {
  const [text, setText] = useState("");
  const sendToAgent = () => {
    const msg = text.trim();
    if (!msg || agent.busy) return;
    setText("");
    const mode = detectRuleMode(msg, vocab);
    agent.openCopilot(mode);
    void agent.ask(msg, mode);
  };

  return (
    <div className="relative" style={{ viewTransitionName: "gw-prompt" }}>
      <label
        className={cn(
          "home-prompt flex items-center gap-2 rounded-2xl border bg-card text-foreground shadow-xs focus-within:ring-2 focus-within:ring-ring",
          compact ? "px-3 py-2" : "px-4 py-3.5",
        )}
      >
        <MessageSquareText className="size-4 shrink-0 text-muted-foreground" aria-hidden />
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              sendToAgent();
            } else if (e.key === "Escape") {
              setText("");
            }
          }}
          aria-label="Mô tả việc cần làm"
          placeholder={compact ? "Nhắn với AI…" : `Mô tả việc bạn cần, vd. “${EXAMPLES[0]}”`}
          className={cn("min-w-0 flex-1 bg-transparent outline-none placeholder:text-muted-foreground", !compact && "text-base")}
        />
        {text.trim() ? (
          <div className="flex items-center gap-1.5">
            <kbd className="hidden items-center gap-1 rounded border px-1.5 py-0.5 text-[11px] text-muted-foreground sm:inline-flex">
              <CornerDownLeft className="size-3" aria-hidden />
              Enter
            </kbd>
            <button
              type="button"
              disabled={agent.busy}
              onMouseDown={(e) => e.preventDefault()}
              onClick={sendToAgent}
              className="inline-flex items-center gap-1 rounded-lg bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
            >
              <Sparkles className="size-3" aria-hidden />
              {agent.busy ? "Đang nghĩ…" : "Hỏi AI"}
            </button>
          </div>
        ) : null}
      </label>
    </div>
  );
}

/**
 * Đầu cổng vào. Chưa chọn việc: cả màn chỉ có lời chào, ô mô tả bằng lời và hai lựa chọn. Đã chọn (`?mode=`): gọn thành
 * một thanh (hai việc dạng tab + ô mô tả nhỏ) phía trên form; chuyển giữa hai dạng bằng View Transitions.
 */
export function GatewayIntro({
  mode,
  vocab,
  copilotForms,
  inbox,
  taskResults = [],
}: {
  mode: GatewayMode;
  vocab: Vocab | null;
  copilotForms?: CopilotFormsProps;
  inbox?: Inbox | null;
  taskResults?: TaskResult[];
}) {
  const go = useNavigate(mode);
  const { agent, setPageCopilotForms } = useCopilot();
  // Panel Copilot đang mở thì đã có ô nhắn với AI ở đó: không hiện thêm ô / khối gửi tới cùng một AI.
  const copilotOpen = agent.copilotOpen;

  useEffect(() => {
    setPageCopilotForms(copilotForms);
    return () => setPageCopilotForms(undefined);
  }, [copilotForms, setPageCopilotForms]);

  if (mode) {
    return (
      <div className="mt-2 mb-6 flex flex-col gap-2 sm:flex-row sm:items-center">
        <nav aria-label="Việc cần làm" className="flex shrink-0 gap-1 rounded-xl border bg-card p-1">
          {CHOICES.map((c) => {
            const on = mode === c.mode;
            return (
              <button
                key={c.mode}
                type="button"
                aria-current={on ? "page" : undefined}
                onClick={() => !on && go(`/?mode=${c.mode}`)}
                style={{ viewTransitionName: `gw-${c.mode}` }}
                className={cn(
                  "inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors",
                  on ? "bg-foreground text-background" : "text-muted-foreground hover:bg-muted/60 hover:text-foreground",
                )}
              >
                <c.icon className="size-4" aria-hidden />
                {c.short}
              </button>
            );
          })}
        </nav>
        <div className="min-w-0 flex-1">
          {copilotOpen ? null : <PromptBox vocab={vocab} compact onGo={go} agent={agent} />}
        </div>
        <button
          type="button"
          onClick={() => go("/")}
          className="shrink-0 self-end text-xs text-muted-foreground hover:text-foreground sm:self-auto"
        >
          Về đầu
        </button>
      </div>
    );
  }

  // Chưa chọn việc: cột trái "Việc cần bạn" (job lỗi, chờ duyệt, kết quả mới...), cột phải bắt đầu việc mới.
  return (
    <div
      className={cn(
        "grid grid-cols-1 py-2",
        // Panel Copilot mở: khối bắt đầu ẩn, danh sách lấy cả bề ngang.
        copilotOpen ? "gap-4" : "gap-8 lg:grid-cols-[minmax(0,1fr)_340px]",
      )}
    >
      <section data-tour="inbox" className="min-w-0 self-start">
        <p className="home-rise m-0 text-sm text-muted-foreground">
          <Greeting />
        </p>
        <h1
          className="home-rise mt-1 mb-4 text-2xl font-bold tracking-tight text-balance md:text-3xl"
          style={{ "--i": 1 } as React.CSSProperties}
        >
          Việc cần bạn
        </h1>
        <InboxList inbox={inbox ?? null} />
      </section>
      <aside className="grid content-start gap-4">
        {copilotOpen ? null : (
          <section data-tour="start" className="home-rise rounded-2xl border bg-card p-5" style={{ "--i": 2 } as React.CSSProperties}>
            <h2 className="m-0 text-base font-semibold">Bắt đầu việc mới</h2>
            <div className="mt-3">
              <PromptBox vocab={vocab} compact onGo={go} agent={agent} />
            </div>
            <div className="mt-3 grid grid-cols-2 gap-2">
              {CHOICES.map((c, i) => (
                <button
                  key={c.mode}
                  type="button"
                  title={c.desc}
                  onClick={() => agent.openCopilot(c.mode)}
                  style={{ viewTransitionName: `gw-${c.mode}` }}
                  className={cn(
                    "home-choice inline-flex h-10 items-center justify-center gap-2 rounded-lg border px-3 text-sm font-medium transition-[color,background-color,border-color,opacity,scale]",
                    i === 0
                      ? "border-transparent bg-primary text-primary-foreground hover:opacity-90"
                      : "bg-card text-foreground hover:bg-muted",
                  )}
                >
                  <c.icon className="size-4" aria-hidden />
                  {c.short}
                </button>
              ))}
            </div>
            <p className="mt-3 mb-0 text-xs text-muted-foreground">
              Thử gõ:{" "}
              {EXAMPLES.map((e, i) => (
                <span key={e}>
                  {i ? " · " : ""}“{e}”
                </span>
              ))}
            </p>
          </section>
        )}
        <TaskResults rows={taskResults} order={copilotOpen ? 2 : 3} />
      </aside>
    </div>
  );
}

