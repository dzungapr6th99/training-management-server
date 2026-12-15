"use client";

import { Bot, Check, Send, Sparkles, X } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";

import { Button, Notice } from "@/components/app";
import { CompactProposal } from "@/components/app/CompactProposal";
import { useCopilot } from "@/components/CopilotProvider";
import { Button as UiButton } from "@/components/ui/button";
import { InlineMarks } from "@/components/InlineMarks";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { api, errorMessage } from "@/lib/api/client";
import { extractFilterPatch, type FilterRanges, formatPatchValue, mergeRanges } from "@/lib/drFilterPatch";
import { isTrainContinuationPatch } from "@/lib/trainProposal";

type Turn = { role: "user" | "agent"; text: string };
type Pending = { tool: string; args: Record<string, unknown>; proposal_id?: string };

const TOOL_LABEL: Record<string, string> = {
  local_screening: "Screening · chạy job độc lập với chuyển trang",
  rerun_shelf_local_eval: "Chạy lại đánh giá (job GPU)",
  train_shelf_local: "Train có lọc DR (job GPU)",
};

const newSession = () =>
  typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID().replace(/-/g, "") : `s_${Date.now()}`;

/**
 * Copilot ở bước kiểm tra (Noise Check Dev) và train lại (Cải thiện) của tác vụ telemetry lỗi (spec 008). Agent đọc kết
 * quả thật qua tool `shelf_local_eval_summary`, đề xuất khoảng lọc DR mới (người dùng bấm để mở bước Huấn luyện đã điền
 * sẵn), và chỉ chạy lại đánh giá / train khi người dùng yêu cầu rồi xác nhận (job GPU qua HITL).
 */
export function ShelfLocalCopilot({
  stage,
  model,
  version,
  threshold,
  datasetId,
  trainRanges,
  compact = false,
}: {
  stage: "eval" | "improve";
  model: string;
  version: string;
  threshold: number;
  datasetId?: string | null;
  trainRanges?: Record<string, number[]> | null;
  /** Nút nhỏ (dòng checkpoint ở /workflow). */
  compact?: boolean;
}) {
  const { agent } = useCopilot();
  const [open, setOpen] = useState(false);
  const [session, setSession] = useState(newSession);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [proposal, setProposal] = useState<{ ranges: FilterRanges; dataset?: string; demos?: number | null } | null>(null);
  const [trainProposal, setTrainProposal] = useState<Record<string, unknown> | null>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const [job, setJob] = useState<number | null>(null);
  const [navigation, setNavigation] = useState<string | null>(null);

  const quick =
    stage === "eval"
      ? [
          "Vì sao checkpoint này chưa đạt? Lỗi chính ở suite nào?",
          "Đề xuất khoảng lọc DR mới để train lại",
          "Chạy thêm 5 trial cho các suite đang Cảnh báo",
        ]
      : [
          "Đề xuất khoảng lọc DR nhắm vào lỗi FC03 (không kéo được vật ra)",
          "Thu hẹp ánh sáng về mức trung bình và giữ các nhóm khác",
          "Train lại từ checkpoint này với khoảng đề xuất, 8000 bước",
        ];

  function context(): string {
    const lines = [
      "[Ngữ cảnh Form Copilot]",
      `Tác vụ: shelfpicking_local_data (Lấy hàng từ kệ và bàn giao cho bộ điều khiển) · bước ${stage === "eval" ? "Noise Check (Dev)" : "Cải thiện / train lại"}`,
      `Checkpoint: ${model} · kịch bản ${version} / dev · ngưỡng ${threshold}`,
      `Dataset của checkpoint: ${datasetId ?? "chưa rõ"}`,
      `Khoảng huấn luyện hiện tại: ${trainRanges ? JSON.stringify(trainRanges) : "chưa rõ"}`,
      "Gọi shelf_local_eval_summary trước khi nêu số. Đề xuất khoảng lọc ghi vào form_patch.filter_ranges; chỉ gọi rerun_shelf_local_eval / train_shelf_local khi user yêu cầu chạy.",
    ];
    return lines.join("\n");
  }

  async function ask(raw: string) {
    const msg = raw.trim();
    if (!msg || busy) return;
    setInput("");
    setErr(null);
    setTrainProposal(null);
    setTurns((t) => [...t, { role: "user", text: msg }]);
    setBusy(true);
    const history = turns
      .slice(-6)
      .map((t) => `${t.role === "user" ? "User" : "Agent"}: ${t.text}`)
      .join("\n");
    const local = extractFilterPatch(msg);
    const { data, error } = await api
      .POST("/api/v1/chat", {
        body: {
          message: [context(), history ? `Lịch sử hội thoại:\n${history}` : "", `Tin nhắn mới của User: ${msg}`]
            .filter(Boolean)
            .join("\n\n"),
          session_id: session,
          copilot_mode: stage === "eval" ? "check" : "train",
          raw_input: msg,
          rule_matched_keys: Object.keys(local),
        },
      })
      .catch(() => ({ data: undefined, error: { detail: "Không gọi được /api/v1/chat" } }));
    setBusy(false);
    if (error || !data) {
      const m = errorMessage(error, "Agent không phản hồi");
      setErr(m);
      setTurns((t) => [...t, { role: "agent", text: `Lỗi: ${m}` }]);
      return;
    }
    if (data.session_id) setSession(data.session_id);
    if (agent.adoptTrainingDesign(data)) { setOpen(false); return; }
    const srv = (data.form_patch as Record<string, unknown>) ?? {};
    const pa = data.pending_action as { tool?: string; args?: Record<string, unknown>; proposal_id?: string } | null | undefined;
    if (pa?.tool === "local_screening" && pa.args && pa.proposal_id) {
      agent.adoptScreeningApproval(
        { tool: pa.tool, args: pa.args, proposal_id: pa.proposal_id },
        data.session_id || session,
        typeof srv.suggest_href === "string" ? srv.suggest_href : undefined,
        data.response,
      );
      setPending(null);
      setProposal(null);
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      setOpen(false);
      return;
    }
    if (!pa?.tool && typeof srv.suggest_href === "string" && srv.suggest_href.startsWith("/validate/noise-dev?")) {
      setPending(null);
      setProposal(null);
      setNavigation(srv.suggest_href);
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      return;
    }
    if (!pa?.tool && isTrainContinuationPatch(srv)) {
      setPending(null);
      setProposal(null);
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
      if (srv.suggest_href === "/train") {
        setTrainProposal(srv);
      } else {
        setTrainProposal(srv);
      }
      return;
    }
    const patch: Record<string, unknown> = { ...local, ...srv };
    if (local.filter_ranges || srv.filter_ranges) patch.filter_ranges = mergeRanges(local.filter_ranges, srv.filter_ranges);
    if (patch.filter_ranges && typeof patch.filter_ranges === "object") {
      setProposal((p) => ({
        ranges: mergeRanges(p?.ranges, patch.filter_ranges),
        dataset: typeof patch.dataset_id === "string" ? patch.dataset_id : (p?.dataset ?? datasetId ?? undefined),
        demos: typeof patch.filter_demos === "number" || patch.filter_demos === null ? (patch.filter_demos as number | null) : p?.demos,
      }));
    }
    if (pa?.tool && pa.args) {
      setPending({ tool: pa.tool, args: pa.args });
      setTurns((t) => [...t, { role: "agent", text: "Mình đã chuẩn bị yêu cầu chạy bên dưới — bấm Xác nhận để gửi job, hoặc Từ chối." }]);
    } else {
      setTurns((t) => [...t, { role: "agent", text: data.response }]);
    }
  }

  async function resume(decision: "approve" | "reject") {
    if (!pending || busy) return;
    setBusy(true);
    const { data, error } = await api
        .POST("/api/v1/chat/resume", { body: { session_id: session, resume: pending.proposal_id ? `${decision}:${pending.proposal_id}` : decision } })
      .catch(() => ({ data: undefined, error: { detail: "Không resume được agent" } }));
    setBusy(false);
    setPending(null);
    if (error || !data) {
      setErr(errorMessage(error, "Không xác nhận được"));
      return;
    }
    const id = data.response.match(/"job_id":\s*(\d+)/)?.[1] ?? data.analysis?.match(/"job_id":\s*(\d+)/)?.[1];
    if (decision === "approve" && id) setJob(Number(id));
    setTurns((t) => [...t, { role: "agent", text: decision === "approve" ? data.response : "Đã hủy yêu cầu chạy." }]);
  }

  const base: FilterRanges = { visual: [30, 70], spatial: [30, 70], physical: [30, 70] };
  const trainHref = proposal
    ? `/train?${new URLSearchParams({
        ...(proposal.dataset ? { dataset: proposal.dataset } : {}),
        init: model,
        ranges: JSON.stringify(mergeRanges(mergeRanges(base, trainRanges ?? {}), proposal.ranges)),
      }).toString()}`
    : "";

  return (
    <>
      {compact ? (
        <UiButton size="sm" variant="outline" onClick={() => setOpen(true)} className="whitespace-nowrap">
          <Bot aria-hidden />
          Hỏi Copilot
        </UiButton>
      ) : (
        <Button onClick={() => setOpen(true)}>
          <Bot className="mr-1 size-4" aria-hidden />
          Hỏi Copilot
        </Button>
      )}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-w-2xl">
          <DialogTitle>Copilot · {stage === "eval" ? "Noise Check (Dev)" : "Cải thiện / train lại"}</DialogTitle>
          <DialogDescription>
            {model} · bộ {version}. Copilot đọc kết quả thật, đề xuất khoảng lọc DR; chỉ chạy job khi bạn yêu cầu và xác nhận.
          </DialogDescription>
          <div className="grid gap-3 text-sm">
            <div className="max-h-72 space-y-2 overflow-y-auto rounded-lg border bg-muted/20 p-3">
              {turns.length === 0 ? (
                <p className="text-muted-foreground">Hỏi về kết quả, xin khoảng lọc mới, hoặc yêu cầu chạy lại.</p>
              ) : (
                turns.map((t, i) => (
                  <div key={i} className={t.role === "user" ? "text-right" : ""}>
                    <span
                      className={
                        t.role === "user"
                          ? "inline-block max-w-full rounded-lg bg-primary px-3 py-1.5 text-primary-foreground [overflow-wrap:anywhere]"
                          : "inline-block max-w-full whitespace-pre-wrap rounded-lg border bg-background px-3 py-1.5 [overflow-wrap:anywhere]"
                      }
                    >
                      {t.role === "user" ? t.text : <InlineMarks text={t.text} />}
                    </span>
                  </div>
                ))
              )}
              {busy ? <BusyLine /> : null}
            </div>

            {trainProposal ? (
              <div>
                <Button kind="primary" onClick={() => {
                  agent.openTrainProposal(trainProposal, true);
                  setTrainProposal(null);
                  setOpen(false);
                }}>
                  Mở form Huấn luyện với đề xuất này
                </Button>
              </div>
            ) : null}
            {proposal ? (
              <div className="grid gap-2 rounded-lg border border-primary/40 bg-primary/5 p-3 text-xs">
                <div className="flex items-center gap-1 font-semibold">
                  <Sparkles className="size-3.5 text-primary" aria-hidden />
                  Đề xuất khoảng lọc DR
                </div>
                <CompactProposal title="Đề xuất khoảng lọc DR" summary={formatPatchValue("filter_ranges", proposal.ranges)}>
                  <pre className="whitespace-pre-wrap break-words">{JSON.stringify(proposal.ranges, null, 2)}</pre>
                </CompactProposal>
                <div className="flex flex-wrap gap-2">
                  <Button kind="primary" href={trainHref}>
                    <Check className="mr-1 size-3.5" aria-hidden />
                    Mở Huấn luyện, train tiếp từ {model}
                  </Button>
                  <Button onClick={() => setProposal(null)}>
                    <X className="mr-1 size-3.5" aria-hidden />
                    Bỏ
                  </Button>
                </div>
                <span className="text-muted-foreground">Nhóm không nhắc tới giữ khoảng huấn luyện hiện tại. Bạn vẫn chỉnh được ở bước Huấn luyện.</span>
              </div>
            ) : null}

            {navigation ? (
              <div className="flex flex-wrap items-center gap-2 rounded-lg border p-3 text-xs">
                <span>Chuyển sang trang eval? Quyết định này độc lập với chạy job.</span>
                <Button onClick={() => { agent.openScreeningProposal(navigation, true); setNavigation(null); setOpen(false); }}>Đồng ý chuyển trang</Button>
                <Button onClick={() => setNavigation(null)}>Ở lại trang hiện tại</Button>
              </div>
            ) : null}
            {pending ? (
              <div className="grid gap-2 rounded-lg border border-warning/50 bg-warning-soft p-3 text-xs">
                <div className="font-semibold">Đề xuất chạy: {TOOL_LABEL[pending.tool] ?? pending.tool}</div>
                <CompactProposal title="Chi tiết đề xuất chạy" summary={Object.entries(pending.args).map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : String(v)}`).join(" · ")}>
                  <pre className="whitespace-pre-wrap break-words">{JSON.stringify(pending.args, null, 2)}</pre>
                </CompactProposal>
                <div className="flex gap-2">
                  <Button kind="primary" disabled={busy} onClick={() => resume("approve")}>
                    Xác nhận
                  </Button>
                  <Button disabled={busy} onClick={() => resume("reject")}>
                    Từ chối
                  </Button>
                </div>
              </div>
            ) : null}

            {job ? (
              <Notice tone="info">
                Đã gửi job <Link href={`/jobs/${job}`}>#{job}</Link>; tải lại trang khi job xong để xem kết quả.
              </Notice>
            ) : null}
            {err ? <Notice tone="error">{err}</Notice> : null}

            <div className="flex flex-wrap gap-1.5">
              {quick.map((q) => (
                <button
                  key={q}
                  type="button"
                  disabled={busy}
                  onClick={() => ask(q)}
                  className="rounded-full border px-2.5 py-1 text-xs hover:bg-muted disabled:opacity-50"
                >
                  {q}
                </button>
              ))}
            </div>
            <form
              className="flex gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                void ask(input);
              }}
            >
              <Input
                id="shelf-copilot-input"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="vd: lọc ánh sáng 30–70, khối lượng trung bình; hoặc: chạy thêm 5 trial cho nhóm ánh sáng"
              />
              <Button kind="primary" type="submit" disabled={busy || !input.trim()}>
                <Send className="size-4" aria-hidden />
              </Button>
              <Button
                type="button"
                onClick={() => {
                  setTurns([]);
                  setProposal(null);
                  setPending(null);
                  setJob(null);
                  setSession(newSession());
                }}
              >
                Mới
              </Button>
            </form>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}

/** Dòng chờ có đếm giây thật (Gemini có lúc mất 10–20 giây): người dùng biết copilot vẫn đang chạy. */
function BusyLine() {
  const [s, setS] = useState(0);
  useEffect(() => {
    const t0 = Date.now();
    const id = setInterval(() => setS(Math.floor((Date.now() - t0) / 1000)), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <p role="status" className="text-xs text-muted-foreground">
      Copilot đang đọc kết quả và soạn câu trả lời · {s} giây
    </p>
  );
}
