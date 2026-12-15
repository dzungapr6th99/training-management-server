"use client";

import { Loader, Scale, ServerOff, TriangleAlert, Workflow, X, type LucideIcon } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { api, type Schema } from "@/lib/api/client";
import { cn } from "@/lib/utils";

export type Inbox = Schema<"Inbox">;
type Item = Inbox["items"][number];

const KIND: Record<Item["kind"], { icon: LucideIcon; tone: string; primary?: boolean }> = {
  job_failed: { icon: TriangleAlert, tone: "bg-danger-soft text-danger ring-danger/20", primary: true },
  review: { icon: Scale, tone: "bg-review-soft text-review ring-review/20", primary: true },
  stuck: { icon: Workflow, tone: "bg-muted text-muted-foreground ring-border" },
  runner_offline: { icon: ServerOff, tone: "bg-warning-soft text-warning ring-warning/25" },
  running: { icon: Loader, tone: "bg-info-soft text-info ring-info/20" },
};

function dismiss(key: string) {
  return api.POST("/api/inbox/state", { body: { key, state: "dismissed" } }).catch(() => null);
}

/**
 * "Việc cần bạn" ở màn đầu (luật ở backend `src/models/inbox.py`): job lỗi, chờ duyệt, checkpoint dừng ở một bước (một
 * dòng mỗi bước, mở cột đó ở /workflow), runner tắt, đang chạy. Job đã xong
 * không vào đây. Job lỗi bỏ qua được (vẫn còn ở Hàng chờ); trạng thái lưu trên server theo tài khoản.
 */
export function InboxList({ inbox }: { inbox: Inbox | null }) {
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  // Đang trượt ra (bỏ qua): giữ dòng trong DOM tới khi chạy xong rồi mới ẩn hẳn.
  const [leaving, setLeaving] = useState<Set<string>>(new Set());

  if (!inbox) {
    return (
      <p
        className="home-rise m-0 rounded-2xl border border-dashed px-4 py-5 text-sm text-muted-foreground"
        style={{ "--i": 2 } as React.CSSProperties}
      >
        Không tải được danh sách việc. Xem trực tiếp ở{" "}
        <Link href="/jobs" className="font-medium">
          Hàng chờ
        </Link>
        .
      </p>
    );
  }
  const items = inbox.items.filter((i) => !hidden.has(i.key));
  const rest = inbox.total - inbox.items.length;

  if (items.length === 0) {
    return (
      <div
        className="home-rise grid justify-items-center gap-2 rounded-2xl border border-dashed px-4 py-6 text-center text-sm"
        style={{ "--i": 2 } as React.CSSProperties}
      >
        {/* eslint-disable-next-line @next/next/no-img-element -- ảnh minh hoạ SVG tĩnh */}
        <img src="/images/all-done-shelf.svg" alt="" width={160} height={120} className="h-auto w-40" />
        <p className="m-0 text-muted-foreground">Không có việc nào chờ bạn.</p>
      </div>
    );
  }

  return (
    <div className="grid">
      {/* Không dùng gap: khoảng cách nằm trong từng dòng (pb-2) để lúc bỏ qua nó khép lại cùng dòng. */}
      <ul className="m-0 grid list-none p-0">
        {items.map((item, i) => {
          const k = KIND[item.kind];
          return (
            <li
              key={item.key}
              className="home-leave home-rise"
              data-leaving={leaving.has(item.key) || undefined}
              style={{ "--i": i + 2 } as React.CSSProperties}
              onTransitionEnd={(e) => {
                if (e.propertyName === "grid-template-rows" && leaving.has(item.key))
                  setHidden((h) => new Set(h).add(item.key));
              }}
            >
              <div>
                <div className="pb-2">
                  <div className="home-row flex flex-wrap items-center gap-3 rounded-2xl border bg-card p-4">
                    <span
                      className={cn(
                        "home-tile grid size-10 shrink-0 place-items-center rounded-xl ring-1 ring-inset",
                        k.tone,
                        item.kind === "job_failed" && "home-alert",
                      )}
                    >
                      <k.icon className={cn("size-5", item.kind === "running" && "home-spin")} aria-hidden />
                    </span>
                    <span className="min-w-0 flex-1">
                      <b className="line-clamp-2 text-sm font-semibold [overflow-wrap:anywhere]">{item.title}</b>
                      <span className="block text-xs text-muted-foreground">{item.meta}</span>
                    </span>
                    <span className="flex items-center gap-1">
                      {item.dismissible ? (
                        <button
                          type="button"
                          aria-label={`Bỏ qua: ${item.title}`}
                          title="Bỏ qua (job vẫn ở Hàng chờ)"
                          className="grid size-10 place-items-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground"
                          onClick={() => {
                            // Giảm chuyển động: không có transition nào chạy, ẩn ngay.
                            if (window.matchMedia("(prefers-reduced-motion: reduce)").matches)
                              setHidden((h) => new Set(h).add(item.key));
                            else setLeaving((l) => new Set(l).add(item.key));
                            void dismiss(item.key);
                          }}
                        >
                          <X className="size-4" aria-hidden />
                        </button>
                      ) : null}
                      <Link
                        href={item.href}
                        className={cn(
                          "inline-flex h-10 items-center rounded-lg border px-3.5 text-sm font-medium hover:no-underline",
                          k.primary
                            ? "border-transparent bg-primary text-primary-foreground hover:opacity-90"
                            : "bg-card text-foreground hover:bg-muted",
                        )}
                      >
                        {item.action}
                      </Link>
                    </span>
                  </div>
                </div>
              </div>
            </li>
          );
        })}
      </ul>
      {rest > 0 ? (
        <Link
          href="/jobs"
          className="home-rise inline-flex h-9 items-center self-start text-sm font-medium"
          style={{ "--i": items.length + 2 } as React.CSSProperties}
        >
          Xem tất cả ({inbox.total}) trong Hàng chờ
        </Link>
      ) : null}
    </div>
  );
}
