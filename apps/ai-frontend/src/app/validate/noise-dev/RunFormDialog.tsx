"use client";

import { Play } from "lucide-react";
import { useEffect, useState } from "react";

import { Button } from "@/components/app";
import { useCopilot } from "@/components/CopilotProvider";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";

import { RunForm } from "./RunForm";

/** Nút "Chạy screening" mở form chạy screening trong modal riêng (trang kết quả chỉ còn phần đọc). */
export function RunFormDialog(props: Omit<React.ComponentProps<typeof RunForm>, "bare">) {
  const { agent } = useCopilot();
  // Đề xuất screening của Copilot mở trang này kèm `?suites=&trials=`: mở sẵn form (đã điền) để người dùng kiểm và bấm chạy.
  const [open, setOpen] = useState(Boolean(props.initialSuites?.length));
  const proposalHere = Boolean(props.initialModel) && agent.screeningProposal?.config.model === props.initialModel;
  useEffect(() => {
    if (proposalHere) setOpen(true);
  }, [proposalHere]);
  return (
    <>
      <Button kind="primary" onClick={() => setOpen(true)}>
        <Play className="size-4" aria-hidden />
        Chạy screening
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-w-3xl grid-rows-[auto_minmax(0,1fr)]">
          <div className="grid gap-1 pr-6">
            <DialogTitle>Chạy screening</DialogTitle>
            <DialogDescription>
              Job GPU trên kịch bản dev: chọn checkpoint, suite và số trial; backend kiểm lại cổng 1 và kịch bản.
            </DialogDescription>
          </div>
          <div className="min-h-0 overflow-y-auto">
            <RunForm {...props} bare />
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
