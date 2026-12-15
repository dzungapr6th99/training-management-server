"use client";

import { Plus } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/app";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { type RobotOption } from "@/lib/trainOptions";

import { NoiseSetForm, type NoiseTask } from "./NoiseSetForm";

export function GenerateNoiseSetModal({
  canGenerate,
  nextVersion,
  existingSplits,
  robots = [],
  tasks = [],
  disabled = false,
  defaultOpen = false,
}: {
  canGenerate: boolean;
  nextVersion: string;
  existingSplits: Record<string, { dev: boolean; test: boolean }>;
  robots?: RobotOption[];
  tasks?: NoiseTask[];
  disabled?: boolean;
  /** Mở sẵn form (vd. `/workflow?view=scenarios&form=generate` từ form đánh giá khi chưa có kịch bản). */
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen && !disabled && canGenerate);

  return (
    <>
      <Button kind="primary" disabled={disabled || !canGenerate} onClick={() => setOpen(true)}>
        <Plus className="size-4" aria-hidden />
        Sinh kịch bản
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-w-2xl grid-rows-[auto_minmax(0,1fr)]">
          <div className="grid gap-1.5 pr-6">
            <DialogTitle>Sinh kịch bản mới</DialogTitle>
            <DialogDescription>
              Chọn robot, tác vụ và các bộ thử nhiễu cần sinh trong Isaac Sim để dùng lại khi đánh giá.
            </DialogDescription>
          </div>
          <div className="overflow-y-auto pt-1 pr-1">
            <NoiseSetForm
              canGenerate={canGenerate}
              nextVersion={nextVersion}
              existingSplits={existingSplits}
              robots={robots}
              tasks={tasks}
              inlineEstimate
              onCancel={() => setOpen(false)}
            />
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
