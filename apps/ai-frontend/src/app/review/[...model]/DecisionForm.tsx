"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { useIdentity } from "@/lib/identity";
import { formatDateTime } from "@/lib/format";
import { decisionLabel, gate1AllowsApprove } from "@/lib/review";
import type { Role } from "@/lib/role";

type Decision = Schema<"ReviewDecisionRequest">["decision"];
type Evidence = Schema<"ApprovalEvidence">;
type ReviewDecision = Schema<"ReviewDecision">;

const REVIEWER_KEY = "reviewer-name";

/**
 * Form quyết định của Reviewer (PRD FR7). Backend là nơi chặn thật: chỉ vai trò Reviewer (header X-Role ở chế độ dev;
 * email đăng nhập ở chế độ Cloudflare Access, khi đó tên người duyệt là email và không sửa được),
 * Từ chối / Vượt cảnh báo bắt buộc lý do, cổng 1 không đạt hoặc chưa kiểm đủ thì không Đồng ý thẳng, cổng 2 không đạt
 * thì chỉ Từ chối (FR11). Form chỉ báo trước cho dễ dùng.
 * Mỗi quyết định qua một bước xác nhận vì lịch sử duyệt chỉ ghi thêm, không xoá được. Quyết định mới nhất hiện ở đầu
 * form để người duyệt thứ hai không ghi trùng mà không biết.
 * Duyệt chỉ ghi quyết định, không gửi lệnh tới robot (NFR1).
 */
export function DecisionForm({
  modelId,
  role,
  gate1,
  gate2Failed,
  evidence,
  current,
}: {
  modelId: string;
  role: Role;
  /** Trạng thái bước Cổng 1 (`gate1Status`). */
  gate1: string;
  /** Lượt cổng 2 mới nhất không đạt. */
  gate2Failed: boolean;
  /** Bằng chứng duyệt theo tác vụ (`GET /api/reviews/evidence`): cùng luật backend dùng khi ghi "Đồng ý". */
  evidence?: Evidence;
  /** Quyết định mới nhất của checkpoint (nếu có). */
  current?: ReviewDecision;
}) {
  const router = useRouter();
  const [reviewer, setReviewer] = useState("");
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState<Decision | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [pending, setPending] = useState<Decision | null>(null);
  // Cờ đồng bộ chống gửi trùng: state (busy/pending) chỉ đổi ở lần render sau, bấm đúp nhanh hơn thế vẫn lọt.
  const sending = useRef(false);

  useEffect(() => {
    try {
      setReviewer(window.localStorage.getItem(REVIEWER_KEY) ?? "");
    } catch {
      // localStorage có thể bị chặn: để trống, người dùng tự gõ.
    }
  }, []);

  const me = useIdentity();
  // Có tài khoản đăng nhập (OTP, cố định, Cloudflare): tên người duyệt là tài khoản đó, backend cũng ghi đúng tên này.
  const loggedIn = !!me?.email && me.mode !== "dev";
  const isReviewer = (loggedIn ? me.role : role) === "reviewer";
  const reviewerName = loggedIn ? (me.email ?? "") : reviewer.trim();
  const canApprove = evidence ? evidence.can_approve : gate1AllowsApprove(gate1) && !gate2Failed;
  const blockers = evidence?.blockers ?? [];
  const approveBlock = blockers.length
    ? blockers.join("; ")
    : gate2Failed
      ? "Kiểm tra trên thiết bị không đạt"
      : gate1 === "incomplete"
        ? "Kiểm tra tĩnh chưa kiểm đủ"
        : "Kiểm tra tĩnh chưa đạt";
  /** Chỉ còn Từ chối là hợp lệ: nút đó đậm lên để không trông nhạt như hai nút đang khoá. */
  const onlyReject = isReviewer && !canApprove && gate2Failed;
  const help = isReviewer
    ? [
        ...(!canApprove ? [`Đồng ý bị khoá: ${approveBlock}.`] : []),
        ...(gate2Failed ? ["Vượt cảnh báo không áp dụng khi Jetson Check không đạt."] : []),
      ]
    : [];

  /** Kiểm tra trường bắt buộc rồi mở hộp xác nhận; chỉ `submit` mới gửi lên backend. */
  function ask(decision: Decision) {
    setError(null);
    setSaved(null);
    if (!reviewerName) {
      setError("Ghi tên người duyệt");
      return;
    }
    if (decision !== "approve" && !reason.trim()) {
      setError("Từ chối và Vượt cảnh báo bắt buộc ghi lý do");
      return;
    }
    setPending(decision);
  }

  async function submit(decision: Decision) {
    if (sending.current) return;
    sending.current = true;
    setPending(null);
    setBusy(decision);
    const { data, error: err } = await api
      .POST("/api/reviews/decisions", {
        body: { model_id: modelId, decision, reason: reason.trim() || null, reviewer: reviewerName },
        headers: { "X-Role": role }, // chỉ dùng ở chế độ dev; có đăng nhập thì backend bỏ qua
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    sending.current = false;
    setBusy(null);
    if (err || !data) {
      setError(errorMessage(err, "Backend không ghi được quyết định"));
      return;
    }
    try {
      if (!loggedIn) window.localStorage.setItem(REVIEWER_KEY, reviewerName);
    } catch {
      // bỏ qua
    }
    setReason("");
    setSaved("Đã ghi quyết định.");
    router.refresh();
  }

  return (
    <div className="form decision">
      {current ? (
        <div className="grid gap-1 rounded-xl border bg-card px-4 py-3 text-sm shadow-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-muted-foreground">Quyết định hiện tại</span>
            <Tag tone={decisionLabel(current.decision).tone}>{decisionLabel(current.decision).label}</Tag>
            <span className="text-xs text-muted-foreground">{formatDateTime(current.at)}</span>
          </div>
          <p className="m-0 text-xs text-muted-foreground">
            Ghi quyết định mới sẽ thêm vào Lịch sử, không xoá quyết định cũ.
          </p>
        </div>
      ) : null}
      {!isReviewer ? (
        <Notice tone="warn">
          {loggedIn
            ? `Tài khoản ${me.email} là Kỹ sư: chỉ người duyệt của nhóm sở hữu checkpoint này ghi được quyết định (quản lý nhóm đổi quyền ở trang Tài khoản).`
            : "Bạn đang ở vai trò Kỹ sư: chỉ người duyệt ghi được quyết định. Bật đăng nhập và dùng tài khoản người duyệt của nhóm."}
        </Notice>
      ) : null}
      {gate2Failed ? (
        <Notice tone="warn">
          Kiểm tra trên thiết bị không đạt nên không được cho lên robot: chỉ Từ chối.
        </Notice>
      ) : !canApprove && evidence ? (
        <Notice tone="warn">
          Chưa Đồng ý được: còn {blockers.length} bước chưa đạt (lý do ở đầu trang). Chỉ Từ chối, hoặc Vượt cảnh báo
          kèm lý do.
        </Notice>
      ) : !canApprove ? (
        <Notice tone="warn">
          {gate1 === "incomplete" ? "Kiểm tra tĩnh còn mục chưa chạy" : "Kiểm tra tĩnh chưa đạt"}: chỉ Từ chối, hoặc
          Vượt cảnh báo kèm lý do.
        </Notice>
      ) : null}
      {(evidence?.stages ?? []).some((s) => s.warning) ? (
        <Notice tone="info">
          Cảnh báo ngoài khoảng train (không chặn duyệt):
          <ul className="mt-1 list-disc pl-5">
            {(evidence?.stages ?? [])
              .filter((s) => s.warning)
              .map((s) => (
                <li key={s.key}>
                  {s.label}: {s.warning}
                </li>
              ))}
          </ul>
        </Notice>
      ) : null}

      <div className="grid gap-1.5">
        <Label htmlFor="reviewer">Người duyệt</Label>
        <Input
          id="reviewer"
          className="max-w-sm"
          value={loggedIn ? reviewerName : reviewer}
          onChange={(e) => setReviewer(e.target.value)}
          maxLength={80}
          disabled={!isReviewer || loggedIn}
          title={loggedIn ? "Ghi theo email đăng nhập" : undefined}
        />
      </div>
      <div className="grid gap-1.5">
        <Label htmlFor="reason">Lý do (bắt buộc khi Từ chối hoặc Vượt cảnh báo)</Label>
        <Textarea
          id="reason"
          rows={3}
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          maxLength={2000}
          disabled={!isReviewer}
        />
      </div>

      {error ? <Notice tone="error">{error}</Notice> : null}
      {saved ? <Notice tone="info">{saved}</Notice> : null}

      {/* Hai hành động chính trên một hàng; Vượt cảnh báo là đường ngoại lệ nên tách xuống dưới, nhỏ hơn. Nút bị khoá
          không nhận chuột (pointer-events-none), nên lý do khoá ghi thành chữ ngay dưới nút thay vì trong `title`. */}
      <div className="decision-actions">
        <Button
          kind="approve"
          onClick={() => ask("approve")}
          disabled={!isReviewer || !canApprove || busy !== null}
          aria-describedby={!canApprove ? "decision-help" : undefined}
        >
          {busy === "approve" ? "Đang ghi…" : "Đồng ý"}
        </Button>
        <Button
          kind="danger"
          className={onlyReject ? "bg-danger text-white hover:bg-danger/85" : undefined}
          onClick={() => ask("reject")}
          disabled={!isReviewer || busy !== null}
        >
          {busy === "reject" ? "Đang ghi…" : "Từ chối"}
        </Button>
      </div>
      {help.length > 0 ? (
        <ul id="decision-help" className="m-0 grid gap-0.5 pl-4 text-xs text-muted-foreground">
          {help.map((h) => (
            <li key={h} className="list-disc">
              {h}
            </li>
          ))}
        </ul>
      ) : null}
      <div>
        <button
          type="button"
          className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground disabled:cursor-not-allowed disabled:no-underline disabled:opacity-50"
          onClick={() => ask("override")}
          disabled={!isReviewer || gate2Failed || busy !== null}
          aria-describedby={gate2Failed ? "decision-help" : undefined}
        >
          {busy === "override" ? "Đang ghi…" : "Vượt cảnh báo kèm lý do…"}
        </button>
      </div>
      <p className="footnote">Duyệt chỉ ghi quyết định, không gửi lệnh tới robot.</p>

      <Dialog open={pending !== null} onOpenChange={(open) => (open ? null : setPending(null))}>
        <DialogContent className="max-w-md grid-rows-none">
          <div className="grid gap-1 pr-6">
            <DialogTitle>
              Ghi quyết định &ldquo;{pending ? decisionLabel(pending).label : ""}&rdquo;?
            </DialogTitle>
            <DialogDescription>Quyết định không xoá được khỏi Lịch sử. Kiểm lại trước khi ghi.</DialogDescription>
          </div>
          <dl className="m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5">
            <dt className="text-muted-foreground">Checkpoint</dt>
            <dd className="mono m-0 break-all">{modelId}</dd>
            <dt className="text-muted-foreground">Người duyệt</dt>
            <dd className="m-0 break-all">{reviewerName}</dd>
            <dt className="text-muted-foreground">Lý do</dt>
            <dd className="m-0 whitespace-pre-wrap text-pretty">{reason.trim() || "(không ghi)"}</dd>
          </dl>
          <div className="decision-actions justify-end">
            <Button kind="secondary" onClick={() => setPending(null)}>
              Huỷ
            </Button>
            <Button
              kind={pending === "approve" ? "approve" : pending === "reject" ? "danger" : "primary"}
              onClick={() => (pending ? void submit(pending) : undefined)}
              disabled={busy !== null}
            >
              Ghi quyết định
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
