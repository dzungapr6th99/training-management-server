"use client";

import { useState } from "react";

import { type TagTone } from "@/components/app";
import { CollapsibleCard } from "@/components/CollapsibleCard";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { type Estimates } from "@/lib/estimates";
import { type RobotOption } from "@/lib/trainOptions";

import { type PipelineCandidate, type PipelineTask, StartPipelineForm } from "../../validate/StartPipelineModal";

/**
 * Thẻ Pipeline đánh giá của trang checkpoint. Checkpoint chưa đánh giá thì bấm vào thẻ mở form "Bắt đầu đánh giá" (khóa sẵn
 * robot, tác vụ, kiến trúc, checkpoint; chỉ chọn kịch bản) thay vì mở thẻ; gửi form xong thẻ mới mở được.
 */
export function PipelineCard({
  tag,
  summary,
  evaluated,
  candidate,
  devBenchmarks,
  scenesPerRun,
  robots,
  tasks,
  estimates,
  jetsonReady,
  children,
}: {
  tag: { tone: TagTone; label: string };
  summary: string;
  /** Đã có kết quả (ngoài Static Check), đã có quyết định duyệt, hoặc đang có job đánh giá. */
  evaluated: boolean;
  candidate: PipelineCandidate;
  devBenchmarks: string[];
  scenesPerRun: Record<string, number>;
  robots: RobotOption[];
  tasks: PipelineTask[];
  estimates?: Estimates;
  jetsonReady: boolean;
  children: React.ReactNode;
}) {
  const [started, setStarted] = useState(false);
  const [open, setOpen] = useState(evaluated);
  const [formOpen, setFormOpen] = useState(false);
  const locked = !evaluated && !started;

  return (
    <>
      <CollapsibleCard
        id="pipeline"
        title="Pipeline đánh giá 5 bước"
        tag={tag}
        summary={summary}
        open={open}
        onOpenChange={(o) => (o && locked ? setFormOpen(true) : setOpen(o))}
        closedLabel={locked ? "Bắt đầu đánh giá" : "Mở"}
      >
        {children}
      </CollapsibleCard>
      <Dialog open={formOpen} onOpenChange={setFormOpen}>
        <DialogContent className="max-w-4xl grid-rows-[auto_minmax(0,1fr)]">
          <div className="grid gap-1 pr-6">
            <DialogTitle>Bắt đầu đánh giá checkpoint này</DialogTitle>
            <DialogDescription>
              Robot, tác vụ và checkpoint lấy theo model đang xem; chọn kịch bản rồi chạy CI (Static → Noise Dev →
              Jetson).
            </DialogDescription>
          </div>
          <StartPipelineForm
            locked
            devBenchmarks={devBenchmarks}
            candidates={[candidate]}
            scenesPerRun={scenesPerRun}
            robots={robots}
            tasks={tasks}
            estimates={estimates}
            jetsonReady={jetsonReady}
            initialDraft={{
              robot_id: candidate.robot_id ?? undefined,
              task_id: candidate.task_id ?? undefined,
              model_type: candidate.model_type.toLowerCase(),
              model_id: candidate.id,
            }}
            onClose={() => setFormOpen(false)}
            onStarted={() => {
              setFormOpen(false);
              setStarted(true);
              setOpen(true);
            }}
          />
        </DialogContent>
      </Dialog>
    </>
  );
}
