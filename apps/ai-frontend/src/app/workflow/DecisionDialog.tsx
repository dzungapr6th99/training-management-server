"use client";

import { Check, ShieldAlert, X } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import { Notice } from "@/components/app";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { useIdentity } from "@/lib/identity";
import { parseRole, ROLE_COOKIE } from "@/lib/role";
import { cn } from "@/lib/utils";

type Decision = Schema<"ReviewDecisionRequest">["decision"];
type Evidence = Schema<"ApprovalEvidence">;

const REVIEWER_KEY = "reviewer-name";

/**
 * Hộp ghi quyết định duyệt, mở từ bước Duyệt trong modal Chi tiết (thay cho form ở màn /review). Cùng luật với form cũ,
 * backend là nơi chặn thật: chỉ Người duyệt ghi được; Từ chối / Vượt cảnh báo bắt buộc lý do; còn bước chưa đạt thì không
 * Đồng ý thẳng; Jetson không đạt thì chỉ Từ chối (FR11). Quyết định chỉ ghi thêm vào lịch sử, không gửi lệnh tới robot (NFR1).
 */
export function DecisionDialog({
  open,
  onOpenChange,
  modelId,
  evidence,
  mock = false,
  onSaved,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  modelId: string;
  evidence?: Evidence;
  /** Dòng mẫu (/workflow?mock=1): không gửi lên backend. */
  mock?: boolean;
  onSaved: () => void;
}) {
  const router = useRouter();
  const me = useIdentity();
  // Có tài khoản đăng nhập (OTP, cố định, Cloudflare): tên người duyệt là tài khoản đó, backend cũng ghi đúng tên này.
  const loggedIn = !!me?.email && me.mode !== "dev";
  const [role, setRole] = useState(parseRole(null));
  const [reviewer, setReviewer] = useState("");
  const [choice, setChoice] = useState<Decision | null>(null);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const sending = useRef(false);

  useEffect(() => {
    if (!open) return;
    const c = document.cookie.split("; ").find((x) => x.startsWith(`${ROLE_COOKIE}=`));
    setRole(parseRole(c?.split("=")[1]));
    try {
      setReviewer(window.localStorage.getItem(REVIEWER_KEY) ?? "");
    } catch {
      // localStorage bị chặn: để trống, người dùng tự gõ
    }
    setChoice(null);
    setReason("");
    setError(null);
  }, [open]);

  const isReviewer = (loggedIn ? me.role : role) === "reviewer";
  const reviewerName = loggedIn ? (me.email ?? "") : reviewer.trim();
  const gate2Failed = evidence?.stages.some((s) => s.key === "jetson" && s.status === "fail") ?? false;
  const canApprove = evidence?.can_approve ?? false;
  const blockers = evidence?.blockers ?? [];
  const needReason = choice === "reject" || choice === "override";
  const ready = isReviewer && !!choice && !!reviewerName && (!needReason || reason.trim().length > 0) && !busy;

  async function submit() {
    if (!choice || sending.current) return;
    if (mock) {
      setError("Đây là checkpoint mẫu: quyết định không được ghi.");
      return;
    }
    sending.current = true;
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/reviews/decisions", {
        body: { model_id: modelId, decision: choice, reason: reason.trim() || null, reviewer: reviewerName },
        headers: { "X-Role": role }, // chỉ dùng ở chế độ dev; có đăng nhập thì backend bỏ qua
      })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    sending.current = false;
    setBusy(false);
    if (err || !data) {
      setError(errorMessage(err, "Backend không ghi được quyết định"));
      return;
    }
    try {
      if (!loggedIn) window.localStorage.setItem(REVIEWER_KEY, reviewerName);
    } catch {
      // bỏ qua
    }
    onOpenChange(false);
    onSaved();
    router.refresh();
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md grid-rows-none">
        <div className="grid gap-1 pr-6">
          <DialogTitle>Đưa ra quyết định</DialogTitle>
          <DialogDescription className="break-all">
            <span className="mono">{modelId}</span>
            {loggedIn ? <span> · người duyệt {me.email}</span> : null}
          </DialogDescription>
        </div>

        {!isReviewer ? (
          <Notice tone="warn">
            {loggedIn ? `${me.email} là Kỹ sư: chỉ người duyệt của nhóm ghi được quyết định.` : "Vai trò hiện tại là Kỹ sư: chỉ người duyệt ghi được quyết định."}
          </Notice>
        ) : null}

        <div role="radiogroup" aria-label="Quyết định" className="grid grid-cols-2 gap-2">
          <Choice
            on={choice === "approve"}
            disabled={!canApprove}
            onPick={() => setChoice("approve")}
            tone="success"
            icon={<Check className="size-5" aria-hidden />}
            label="Đồng ý"
            sub="Lên robot thật"
          />
          <Choice
            on={choice === "reject"}
            onPick={() => setChoice("reject")}
            tone="danger"
            icon={<X className="size-5" aria-hidden />}
            label="Từ chối"
            sub="Cần lý do"
          />
        </div>
        {!canApprove ? (
          <p className="m-0 -mt-1 text-xs text-muted-foreground">
            Chưa Đồng ý được: {gate2Failed ? "Jetson không đạt" : blockers.join("; ") || "còn bước chưa đạt"}.
          </p>
        ) : null}
        {!canApprove && !gate2Failed ? (
          <button
            type="button"
            role="radio"
            aria-checked={choice === "override"}
            onClick={() => setChoice("override")}
            className={cn(
              "inline-flex w-fit items-center gap-1.5 text-xs underline-offset-4 hover:underline",
              choice === "override" ? "font-semibold text-warning" : "text-muted-foreground",
            )}
          >
            <ShieldAlert className="size-3.5" aria-hidden />
            Vượt cảnh báo kèm lý do
          </button>
        ) : null}

        {!loggedIn ? (
          <div className="grid gap-1.5">
            <Label htmlFor="dd-reviewer">Người duyệt</Label>
            <Input
              id="dd-reviewer"
              value={reviewer}
              onChange={(e) => setReviewer(e.target.value)}
              maxLength={80}
              disabled={!isReviewer}
            />
          </div>
        ) : null}
        <div className="grid gap-1.5">
          <Label htmlFor="dd-reason">Lý do{needReason ? "" : " (không bắt buộc)"}</Label>
          <Textarea
            id="dd-reason"
            rows={3}
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            maxLength={2000}
            disabled={!isReviewer}
          />
        </div>

        {error ? <Notice tone="error">{error}</Notice> : null}

        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-muted-foreground">Ghi thêm vào lịch sử, không xoá được.</span>
          <Button
            onClick={() => void submit()}
            disabled={!ready}
            className={cn(
              choice === "approve" && "bg-success text-white hover:bg-success/85",
              choice === "reject" && "bg-danger text-white hover:bg-danger/85",
            )}
          >
            {busy ? "Đang ghi…" : "Ghi quyết định"}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

function Choice({
  on,
  disabled = false,
  onPick,
  tone,
  icon,
  label,
  sub,
}: {
  on: boolean;
  disabled?: boolean;
  onPick: () => void;
  tone: "success" | "danger";
  icon: React.ReactNode;
  label: string;
  sub: string;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={on}
      disabled={disabled}
      onClick={onPick}
      className={cn(
        "grid justify-items-center gap-1 rounded-xl border p-3 text-center transition-colors disabled:cursor-not-allowed disabled:opacity-40",
        tone === "success" ? "text-success" : "text-danger",
        on
          ? tone === "success"
            ? "border-success bg-success-soft ring-1 ring-success"
            : "border-danger bg-danger-soft ring-1 ring-danger"
          : "hover:bg-muted/60",
      )}
    >
      {icon}
      <span className="text-sm font-semibold">{label}</span>
      <span className="text-xs text-muted-foreground">{sub}</span>
    </button>
  );
}
