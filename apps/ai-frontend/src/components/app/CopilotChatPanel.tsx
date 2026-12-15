"use client";

import { Bot, RotateCcw, Send, Sparkles, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Button, Notice } from "@/components/app";
import { CompactProposal } from "@/components/app/CompactProposal";
import { InlineMarks } from "@/components/InlineMarks";
import { Input } from "@/components/ui/input";
import { api, errorMessage } from "@/lib/api/client";
import { cn } from "@/lib/utils";

type Turn = { role: "user" | "agent"; text: string };
type PendingAction = { tool: string; args: Record<string, unknown>; question?: string };

/**
 * Panel chatbox AI Copilot tái sử dụng cho cơ chế single-copilot modal (bấm "Hỏi trợ lý AI" để dãn sang phải).
 * Tự bảo toàn lịch sử theo `storageKey` trong sessionStorage và đính kèm `contextBlock` vào mỗi lượt hỏi.
 */
export function CopilotChatPanel({
  storageKey,
  contextBlock,
  suggestions = [],
  placeholder = "Hỏi trợ lý AI về kết quả hoặc lỗi này…",
  copilotMode = "check",
  autoAsk,
  onClose,
  className,
}: {
  storageKey: string;
  contextBlock: string;
  suggestions?: string[];
  placeholder?: string;
  copilotMode?: string;
  /** Câu hỏi gửi ngay khi mở, nếu cuộc trò chuyện này chưa có tin nào (vd. nút "Sửa cùng AI" trên bảng Workflow). */
  autoAsk?: string;
  onClose?: () => void;
  /** Lớp thêm cho khung ngoài, vd. `h-full` khi nơi đặt có chiều cao cố định: vùng tin nhắn cuộn thay vì kéo dài khung. */
  className?: string;
}) {
  const [sessionId, setSessionId] = useState(() =>
    typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID().replace(/-/g, "") : `p_${Date.now()}`,
  );
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pendingAction, setPendingAction] = useState<PendingAction | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem(storageKey);
      if (!raw) {
        setTurns([]);
        return;
      }
      const saved = JSON.parse(raw) as { sessionId?: string; turns?: Turn[] };
      if (saved.sessionId) setSessionId(saved.sessionId);
      if (Array.isArray(saved.turns)) setTurns(saved.turns);
    } catch {
      setTurns([]);
    }
  }, [storageKey]);

  useEffect(() => {
    try {
      window.sessionStorage.setItem(storageKey, JSON.stringify({ sessionId, turns: turns.slice(-40) }));
    } catch {
      /* ignore */
    }
  }, [storageKey, sessionId, turns]);

  const autoAsked = useRef<string | null>(null);
  useEffect(() => {
    if (!autoAsk || autoAsked.current === storageKey) return;
    autoAsked.current = storageKey;
    let hasTurns = false;
    try {
      const saved = JSON.parse(window.sessionStorage.getItem(storageKey) ?? "null") as { turns?: unknown[] } | null;
      hasTurns = Array.isArray(saved?.turns) && saved.turns.length > 0;
    } catch {
      hasTurns = false;
    }
    if (!hasTurns) void ask(autoAsk);
    // chỉ chạy một lần cho mỗi cuộc trò chuyện; `ask` đọc state mới nhất khi được gọi
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoAsk, storageKey]);

  async function ask(raw: string) {
    const msg = raw.trim();
    if (!msg || busy) return;
    setInput("");
    setErr(null);
    const history = turns
      .slice(-6)
      .map((t) => `${t.role === "user" ? "User" : "Agent"}: ${t.text}`)
      .join("\n");
    const prompt = [contextBlock, history ? `Lịch sử hội thoại:\n${history}` : "", `Tin nhắn mới của User: ${msg}`]
      .filter(Boolean)
      .join("\n\n");
    setTurns((t) => [...t, { role: "user", text: msg }]);
    setBusy(true);
    const { data, error } = await api
      .POST("/api/v1/chat", {
        body: {
          message: prompt,
          session_id: sessionId,
          copilot_mode: copilotMode,
          raw_input: msg,
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được /api/v1/chat" } }));
    setBusy(false);
    if (error || !data) {
      setErr(errorMessage(error, "Không gọi được trợ lý AI"));
      return;
    }
    const pa = data.pending_action as Record<string, unknown> | null | undefined;
    if (pa && typeof pa.tool === "string") {
      setPendingAction({
        tool: pa.tool,
        args: (pa.args as Record<string, unknown>) ?? {},
        question: typeof pa.question === "string" ? pa.question : undefined,
      });
      setTurns((t) => [...t, { role: "agent", text: `Mình đề xuất chạy \`${pa.tool}\` — bạn xác nhận bên dưới nhé.` }]);
      return;
    }
    setTurns((t) => [...t, { role: "agent", text: data.response || "Đã xử lý." }]);
  }

  async function decidePending(resume: "approve" | "reject") {
    if (!pendingAction || busy) return;
    setBusy(true);
    setErr(null);
    const { data, error } = await api
      .POST("/api/v1/chat/resume", { body: { session_id: sessionId, resume } })
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được /api/v1/chat/resume" } }));
    setBusy(false);
    setPendingAction(null);
    if (error || !data) {
      setErr(errorMessage(error, "Lỗi gửi xác nhận"));
      return;
    }
    setTurns((t) => [...t, { role: "agent", text: data.response || (resume === "approve" ? "Đã thực hiện." : "Đã từ chối.") }]);
  }

  function reset() {
    const nextId =
      typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID().replace(/-/g, "") : `p_${Date.now()}`;
    setSessionId(nextId);
    setTurns([]);
    setPendingAction(null);
    setErr(null);
    try {
      window.sessionStorage.removeItem(storageKey);
    } catch {
      /* ignore */
    }
  }

  return (
    <div className={cn("flex min-h-[26rem] flex-col gap-3 rounded-xl border bg-muted/20 p-3", className)}>
      <div className="flex items-center justify-between gap-2 text-xs font-semibold">
        <div className="flex items-center gap-1.5">
          <Bot className="size-4 text-primary" aria-hidden />
          <span>Trợ lý AI</span>
        </div>
        <div className="flex items-center gap-1">
          {turns.length > 0 ? (
            <button
              type="button"
              onClick={reset}
              title="Cuộc trò chuyện mới"
              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-normal text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              <RotateCcw className="size-3" aria-hidden />
              Mới
            </button>
          ) : null}
          {onClose ? (
            <button
              type="button"
              onClick={onClose}
              title="Thu gọn trợ lý AI"
              className="rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              <X className="size-3.5" aria-hidden />
            </button>
          ) : null}
        </div>
      </div>

      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto pr-1 text-xs">
        {turns.length === 0 ? (
          <div className="space-y-2 text-muted-foreground">
            <p className="m-0">Hỏi AI phân tích lỗi, tiến độ hoặc hướng cải thiện cho lượt đánh giá đang xem.</p>
            {suggestions.length > 0 ? (
              <div className="flex flex-wrap gap-1.5">
                {suggestions.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => void ask(s)}
                    className="rounded-full border bg-background/60 px-2.5 py-1 text-[11px] text-foreground transition hover:bg-muted"
                  >
                    {s}
                  </button>
                ))}
              </div>
            ) : null}
          </div>
        ) : (
          turns.map((t, idx) => (
            <div
              key={idx}
              className={
                t.role === "user"
                  ? "ml-6 rounded-xl bg-primary px-3 py-2 whitespace-pre-wrap text-primary-foreground [overflow-wrap:anywhere]"
                  : "mr-4 rounded-xl border bg-card px-3 py-2 whitespace-pre-wrap text-foreground [overflow-wrap:anywhere]"
              }
            >
              {t.role === "user" ? t.text : <InlineMarks text={t.text} />}
            </div>
          ))
        )}
        {busy ? <div className="text-[11px] text-muted-foreground">AI đang phân tích…</div> : null}
      </div>

      {err ? <Notice tone="error">{err}</Notice> : null}

      {pendingAction ? (
        <div className="space-y-2 rounded-lg border border-primary/40 bg-primary/5 p-2.5 text-xs">
          <div className="flex items-center gap-1.5 font-semibold">
            <Sparkles className="size-3.5 text-primary" aria-hidden />
            <span className="line-clamp-2">{pendingAction.question || `Xác nhận chạy ${pendingAction.tool}`}</span>
          </div>
          <CompactProposal title="Chi tiết yêu cầu xác nhận" summary={`${pendingAction.tool} · ${JSON.stringify(pendingAction.args)}`}>
            <p className="mb-3">{pendingAction.question}</p>
            <pre className="whitespace-pre-wrap break-words text-[11px]">{JSON.stringify(pendingAction.args, null, 2)}</pre>
          </CompactProposal>
          <div className="flex gap-2">
            <Button kind="primary" disabled={busy} onClick={() => void decidePending("approve")}>
              {busy ? "Đang gửi…" : "Xác nhận"}
            </Button>
            <Button disabled={busy} onClick={() => void decidePending("reject")}>
              Từ chối
            </Button>
          </div>
        </div>
      ) : null}

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void ask(input);
        }}
        className="flex gap-2"
      >
        <Input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={placeholder}
          className="h-8 text-xs"
        />
        <Button kind="primary" type="submit" disabled={busy || !input.trim()}>
          <Send className="size-3.5" aria-hidden />
        </Button>
      </form>
    </div>
  );
}
