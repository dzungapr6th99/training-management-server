"use client";

import { ChevronDown } from "lucide-react";
import Link from "next/link";
import { Fragment, useEffect, useState } from "react";

import { type Bucket, ChainCard, headlineClass, NextAction, StepCell } from "@/components/CheckChain";
import { type Progress, STEP_LABEL, type StepKey } from "@/lib/evalProgress";
import { formatDateTime, modelHref } from "@/lib/format";
import { cn } from "@/lib/utils";

/**
 * Bảng chuỗi kiểm tra dùng chung (Tổng quan, Lượt đánh giá). Màn rộng: mỗi bước một cột, nút nối nhau; màn
 * hẹp: mỗi checkpoint một thẻ. Cột cuối là kết luận + việc tiếp theo, hoặc thêm mốc hoạt động cuối khi `showActivity`.
 *
 * Chuyển động chỉ để báo trạng thái thật: dòng đổi trạng thái kể từ lần xem trước (so với bản lưu trong trình duyệt)
 * sáng lên một lần và có nhãn "vừa đổi"; nút "Chi tiết" mở ngay dưới dòng kết quả từng bước kèm nguồn của nó.
 */

const STEPS: StepKey[] = ["static", "noise_dev", "jetson", "final", "review"];
const SEEN_KEY = "chain-seen-v1";

export type ChainRow = { model: string; sub?: string | null; progress: Progress; bucket: Bucket };

/** Chữ ký trạng thái của một checkpoint: đổi khi bất kỳ bước nào đổi trạng thái hoặc kết quả. */
function signature(p: Progress): string {
  return p.steps.map((s) => `${s.state}:${s.text}`).join("|");
}

function readSeen(): Record<string, string> | null {
  try {
    const raw = window.localStorage.getItem(SEEN_KEY);
    return raw ? (JSON.parse(raw) as Record<string, string>) : null;
  } catch {
    return null;
  }
}

function writeSeen(value: Record<string, string>): void {
  try {
    window.localStorage.setItem(SEEN_KEY, JSON.stringify(value));
  } catch {
    // trình duyệt chặn lưu cục bộ: bảng vẫn đúng, chỉ không báo "vừa đổi"
  }
}

/** Checkpoint đổi trạng thái so với lần xem trước. Lần đầu (chưa có bản lưu) coi như đã thấy hết, không báo gì. */
export function useChanged(rows: { model: string; progress: Progress }[]): Set<string> {
  const [changed, setChanged] = useState<Set<string>>(() => new Set());
  const key = rows.map((r) => `${r.model}=${signature(r.progress)}`).join("\n");
  useEffect(() => {
    const seen = readSeen();
    const next: Record<string, string> = { ...(seen ?? {}) };
    const out = new Set<string>();
    for (const r of rows) {
      const sig = signature(r.progress);
      if (seen && seen[r.model] !== undefined && seen[r.model] !== sig) out.add(r.model);
      next[r.model] = sig;
    }
    writeSeen(next);
    setChanged(out);
    // `key` đổi khi dữ liệu đổi (kể cả sau router.refresh); `rows` mới mỗi lần render nên không đưa vào.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return changed;
}

export function StepDetail({ progress }: { progress: Progress }) {
  return (
    <ol className="grid gap-x-6 gap-y-3 py-1 sm:grid-cols-2 lg:grid-cols-5" aria-label="Kết quả từng bước">
      {progress.steps.map((s, i) => (
        <li key={s.key} className="min-w-0">
          <div className="text-xs font-medium text-muted-foreground">
            {i + 1}. {s.label}
          </div>
          <Link href={s.href} className="text-sm font-medium">
            {s.text}
          </Link>
          {s.title ? <div className="text-xs text-muted-foreground">{s.title}</div> : null}
          {s.source ? <div className="mt-0.5 text-xs break-words text-muted-foreground">Nguồn: {s.source}</div> : null}
        </li>
      ))}
    </ol>
  );
}

export function ChainTable({ rows, showActivity = false }: { rows: ChainRow[]; showActivity?: boolean }) {
  const changed = useChanged(rows);
  const [open, setOpen] = useState<string | null>(null);

  return (
    <>
      <div className="table-wrap hidden md:block">
        <table className="table">
          <thead>
            <tr>
              <th>Checkpoint</th>
              {STEPS.map((k) => (
                <th key={k} className="!px-1 !text-center">
                  {STEP_LABEL[k]}
                </th>
              ))}
              <th>Kết luận</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ model, sub, progress: p, bucket }) => {
              const isOpen = open === model;
              const detailId = `chain-detail-${model.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
              return (
                <Fragment key={model}>
                  <tr className={cn(changed.has(model) && "row-changed", isOpen && "[&>td]:border-b-0")}>
                    <td className="min-w-40">
                      <Link href={modelHref(model)} className="mono font-medium">
                        {model}
                      </Link>
                      {changed.has(model) ? (
                        <span className="changed-tag ml-2 rounded-full bg-info-soft px-1.5 py-px text-[11px] font-medium text-info">
                          vừa đổi
                        </span>
                      ) : null}
                      {sub ? <div className="muted-inline">{sub}</div> : null}
                    </td>
                    {STEPS.map((k, i) => (
                      <td key={k} className="min-w-24 !px-0">
                        <StepCell progress={p} index={i} />
                      </td>
                    ))}
                    <td className="min-w-48">
                      <div className="grid justify-items-start gap-1.5">
                        <span className={cn("text-sm font-medium", headlineClass(p))}>{p.headline}</span>
                        <NextAction progress={p} bucket={bucket} />
                        {showActivity && p.lastActivity ? (
                          <span className="text-xs text-muted-foreground tabular-nums">
                            Hoạt động cuối {formatDateTime(p.lastActivity)}
                          </span>
                        ) : null}
                        <button
                          type="button"
                          onClick={() => setOpen(isOpen ? null : model)}
                          aria-expanded={isOpen}
                          aria-controls={detailId}
                          className="inline-flex items-center gap-1 rounded text-xs text-muted-foreground hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                        >
                          {isOpen ? "Thu gọn" : "Chi tiết"}
                          <ChevronDown
                            aria-hidden
                            className={cn(
                              "size-3.5 transition-transform duration-300 ease-[var(--ease-layout)]",
                              isOpen && "rotate-180",
                            )}
                          />
                        </button>
                      </div>
                    </td>
                  </tr>
                  {/* Luôn render để đóng / mở đều có chuyển động; `inert` khi đóng để không Tab vào được. */}
                  <tr className="[&>td]:hover:!bg-transparent">
                    <td colSpan={STEPS.length + 2} className={cn("!p-0", !isOpen && "!border-b-0")}>
                      <div id={detailId} className="expand" data-open={isOpen} inert={!isOpen}>
                        <div>
                          <div className="border-t border-dashed bg-muted/30 px-3 py-3">
                            <StepDetail progress={p} />
                          </div>
                        </div>
                      </div>
                    </td>
                  </tr>
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      <ul className="grid gap-3 md:hidden">
        {rows.map(({ model, sub, progress }) => (
          <ChainCard key={model} model={model} sub={sub} progress={progress} changed={changed.has(model)} />
        ))}
      </ul>
    </>
  );
}
