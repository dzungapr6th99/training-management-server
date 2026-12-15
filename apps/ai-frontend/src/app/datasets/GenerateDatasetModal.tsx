"use client";

import { Timer } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/app";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { type Estimates } from "@/lib/estimates";
import { type RobotOption } from "@/lib/trainOptions";

import { PrepareForm, type PrepareTask } from "./PrepareForm";

const FORM_ID = "generate-shelf-modal-form";

export function GenerateDatasetModal({
  canGenerate,
  robots,
  tasks,
  defaultOpen = false,
  disabled = false,
  estimates,
}: {
  canGenerate: boolean;
  robots: RobotOption[];
  tasks: PrepareTask[];
  defaultOpen?: boolean;
  disabled?: boolean;
  estimates?: Estimates;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const [gpuEstimate, setGpuEstimate] = useState<string | null>(null);
  const [submitState, setSubmitState] = useState<{ disabled: boolean; busy: boolean } | null>({
    disabled: true,
    busy: false,
  });

  return (
    <>
      <Button kind="primary" disabled={disabled} onClick={() => setOpen(true)}>
        Sinh dataset
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-w-4xl grid-rows-[auto_minmax(0,1fr)_auto] gap-3">
          <div className="grid gap-1.5">
            <DialogTitle>Sinh dataset</DialogTitle>
            <DialogDescription className="sr-only">
              Chọn robot, tác vụ và phạm vi cảnh để sinh dữ liệu huấn luyện trong Isaac Sim.
            </DialogDescription>
            {gpuEstimate ? (
              <div className="inline-flex w-fit items-center gap-1.5 rounded-lg border bg-muted/50 px-2.5 py-1 text-xs">
                <Timer className="size-3.5 text-muted-foreground" aria-hidden />
                <span className="text-muted-foreground">Ước lượng GPU:</span>
                <span className="font-semibold tabular-nums">{gpuEstimate}</span>
              </div>
            ) : null}
          </div>
          <div className="overflow-y-auto pr-1">
            <PrepareForm
              canGenerate={canGenerate}
              robots={robots}
              tasks={tasks}
              estimates={estimates}
              onGpuEstimate={setGpuEstimate}
              formId={FORM_ID}
              onSubmitState={setSubmitState}
            />
          </div>
          <div className="flex items-center justify-end gap-2 border-t pt-3">
            <Button onClick={() => setOpen(false)}>Hủy</Button>
            {submitState ? (
              <Button kind="primary" type="submit" form={FORM_ID} disabled={submitState.disabled}>
                {submitState.busy ? "Đang gửi…" : "Sinh dataset"}
              </Button>
            ) : null}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
