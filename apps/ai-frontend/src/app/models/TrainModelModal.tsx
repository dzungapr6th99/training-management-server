"use client";

import { useEffect, useState } from "react";

import { Button } from "@/components/app";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { api } from "@/lib/api/client";
import { type DemoLimits, type Estimates } from "@/lib/estimates";
import { type CheckpointOption, type DatasetOption, offeredRobots, type RobotOption } from "@/lib/trainOptions";

import { type TaskInfo } from "../GatewayPickers";
import { GatewayTrainForm } from "../GatewayTrainForm";
import { type PhasePresetId } from "../train/DrFilterPanel";

/** Phần dữ liệu của modal (không gồm giá trị ban đầu và trạng thái mở): trang nào dùng modal thì nạp một lần. */
export type TrainModalData = {
  robots: RobotOption[];
  datasets: DatasetOption[];
  checkpoints: CheckpointOption[];
  verdicts: Record<string, string>;
  tasks: Record<string, TaskInfo>;
  demo: boolean;
  limits: DemoLimits;
  estimates?: Estimates;
  canGenerate: boolean;
};

/**
 * Modal "Huấn luyện model" (form huấn luyện của Copilot). Mặc định có nút "Huấn luyện" tự mở; truyền `open` +
 * `onOpenChange` và `hideTrigger` để nơi khác mở nó (vd nút huấn luyện tiếp của một checkpoint ở trang model).
 */
export function TrainModelModal({
  robots,
  datasets,
  checkpoints,
  verdicts,
  tasks,
  demo,
  limits,
  estimates,
  canGenerate,
  initialRobot,
  initialModelType,
  initialDataset,
  initialInit,
  initialPhasePreset,
  lockContinue = false,
  defaultOpen = false,
  open: openProp,
  onOpenChange,
  hideTrigger = false,
}: {
  robots: RobotOption[];
  datasets: DatasetOption[];
  checkpoints: CheckpointOption[];
  verdicts: Record<string, string>;
  tasks: Record<string, TaskInfo>;
  demo: boolean;
  limits: DemoLimits;
  estimates?: Estimates;
  canGenerate: boolean;
  initialRobot?: string;
  initialModelType?: string;
  initialDataset?: string;
  initialInit?: string;
  initialPhasePreset?: PhasePresetId;
  lockContinue?: boolean;
  defaultOpen?: boolean;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  hideTrigger?: boolean;
}) {
  const [openState, setOpenState] = useState(defaultOpen);
  const open = openProp ?? openState;
  const setOpen = (o: boolean) => {
    setOpenState(o);
    onOpenChange?.(o);
  };
  const [robotList, setRobotList] = useState<RobotOption[]>(robots);

  useEffect(() => {
    setRobotList(robots);
  }, [robots]);

  useEffect(() => {
    if (!open || robotList.length > 0) return;
    let alive = true;
    void api
      .GET("/api/robots", {})
      .then((res) => {
        if (alive && res.data?.length) setRobotList(offeredRobots(res.data));
      })
      .catch(() => null);
    return () => {
      alive = false;
    };
  }, [open, robotList.length]);

  return (
    <>
      {hideTrigger ? null : (
        <Button kind="primary" onClick={() => setOpen(true)}>
          Huấn luyện
        </Button>
      )}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent aria-describedby={undefined} className="max-w-5xl grid-rows-[auto_minmax(0,1fr)] gap-3 md:in-[body.copilot-open]:max-w-[min(64rem,calc(100vw-440px))]">
          <DialogTitle>Huấn luyện model</DialogTitle>
          <div className="@container min-h-0 overflow-y-auto pr-1">
            <GatewayTrainForm
              key={robotList.length > 0 ? "loaded" : "empty"}
              robots={robotList}
              datasets={datasets}
              checkpoints={checkpoints}
              verdicts={verdicts}
              tasks={tasks}
              demo={demo}
              limits={limits}
              estimates={estimates}
              canGenerate={canGenerate}
              initialRobot={initialRobot}
              initialModelType={initialModelType}
              initialDataset={initialDataset}
              initialInit={initialInit}
              initialPhasePreset={initialPhasePreset}
              lockContinue={lockContinue}
              inlineEstimate
              split
            />
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
