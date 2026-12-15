import { Tag, type TagTone } from "@/components/app";
import type { StepInfo } from "@/lib/evalProgress";

/** Một mục bằng chứng / một bước, tiêu đề kèm tag kết luận và dòng ghi chú nhỏ. */
export function Section({
  id,
  title,
  tag,
  meta,
  children,
}: {
  id?: string;
  title: string;
  tag?: { tone: TagTone; label: string };
  meta?: string;
  children: React.ReactNode;
}) {
  return (
    <section id={id} className="mt-10 scroll-mt-20 first:mt-0">
      <div className="mb-3">
        <h2 className="mt-0 flex flex-wrap items-center gap-2">
          {title}
          {tag ? <Tag tone={tag.tone}>{tag.label}</Tag> : null}
        </h2>
        {meta ? <p className="mt-1 text-xs text-muted-foreground">{meta}</p> : null}
      </div>
      {children}
    </section>
  );
}

/** Tag kết luận ngắn của một bước (phần đầu của `text`, vd "Đạt" thay cho "Đạt · 8/10 · p95 120 ms"). */
export function stepTag(step: StepInfo | null): { tone: TagTone; label: string } | undefined {
  if (!step) return undefined;
  if (step.state === "todo") return { tone: "neutral", label: "Chưa chạy" };
  if (step.state === "running") return { tone: "info", label: "Đang chạy" };
  if (step.state === "queued") return { tone: "info", label: "Đang chờ" };
  return { tone: step.tone, label: step.text.split(" · ")[0] };
}
