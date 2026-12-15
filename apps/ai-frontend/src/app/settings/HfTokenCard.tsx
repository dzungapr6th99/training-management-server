"use client";

import { KeyRound, Lock } from "lucide-react";
import { useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { Input } from "@/components/ui/input";
import { api, errorMessage, type Schema } from "@/lib/api/client";

type Status = Schema<"HfTokenStatus">;

const SOURCE: Record<Status["source"], string> = {
  user: "Token của bạn",
  app: "Token của app (HF_TOKEN)",
  none: "Chưa có token",
};

/**
 * Token Hugging Face riêng: job của bạn chạy trên GPU runner riêng của bạn sẽ dùng nó để kéo dataset / checkpoint và đẩy
 * kết quả lên kho của bạn. Lưu mã hóa, không bao giờ hiện lại cả token. Tài khoản mặc định bị khóa, dùng token của app.
 */
export function HfTokenCard({ initial }: { initial: Status }) {
  const [status, setStatus] = useState(initial);
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);

  async function run(call: Promise<{ data?: { hf_token: Status }; error?: unknown }>, done: string) {
    setBusy(true);
    setError(null);
    setSaved(null);
    const res = await call.catch(() => null);
    setBusy(false);
    if (!res?.data) {
      setError(errorMessage(res?.error, "Không lưu được"));
      return;
    }
    setStatus(res.data.hf_token);
    setToken("");
    setSaved(done);
  }

  const valid = /^hf_[A-Za-z0-9]{5,}$/.test(token.trim());

  return (
    <section className="grid gap-4 rounded-2xl border bg-card p-5">
      <div className="flex flex-wrap items-center gap-2">
        <KeyRound className="size-4 text-muted-foreground" aria-hidden />
        <h2 className="m-0 text-base font-semibold">Token Hugging Face</h2>
        <Tag tone={status.source === "user" ? "pass" : status.source === "app" ? "info" : "neutral"}>
          {SOURCE[status.source]}
          {status.last4 ? ` · …${status.last4}` : ""}
        </Tag>
      </div>
      <p className="m-0 text-sm text-pretty text-muted-foreground">
        Job của bạn chạy trên GPU runner riêng của bạn dùng token này để kéo dataset, checkpoint và đẩy kết quả lên kho
        Hugging Face của bạn. Runner dùng chung của lab vẫn dùng token của nó. Token được lưu mã hóa, không hiện lại sau khi
        lưu.
      </p>

      {status.locked ? (
        <p className="m-0 flex items-start gap-2 rounded-xl bg-muted/60 px-3.5 py-3 text-sm">
          <Lock className="mt-0.5 size-4 shrink-0 text-muted-foreground" aria-hidden />
          <span className="text-pretty">{status.locked_reason}</span>
        </p>
      ) : (
        <div className="grid gap-2">
          <label htmlFor="hf-token" className="text-sm font-medium">
            {status.source === "user" ? "Thay token" : "Token của bạn"}
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <Input
              id="hf-token"
              type="password"
              autoComplete="off"
              spellCheck={false}
              className="mono max-w-md bg-card"
              placeholder="hf_…"
              value={token}
              onChange={(e) => setToken(e.target.value)}
            />
            <Button
              kind="primary"
              disabled={busy || !valid}
              onClick={() => run(api.PUT("/api/me/hf-token", { body: { token: token.trim() } }), "Đã lưu token.")}
            >
              {busy ? "Đang lưu…" : "Lưu token"}
            </Button>
            {status.source === "user" ? (
              <Button
                disabled={busy}
                onClick={() => run(api.DELETE("/api/me/hf-token"), "Đã bỏ token riêng, quay về token của app.")}
              >
                Bỏ token riêng
              </Button>
            ) : null}
          </div>
          {token && !valid ? <span className="text-xs text-muted-foreground">Token Hugging Face bắt đầu bằng hf_.</span> : null}
          {status.updated ? <span className="text-xs text-muted-foreground">Đặt lần cuối: {status.updated}</span> : null}
        </div>
      )}
      {error ? <Notice tone="error">{error}</Notice> : null}
      {saved ? <Notice tone="info">{saved}</Notice> : null}
    </section>
  );
}
