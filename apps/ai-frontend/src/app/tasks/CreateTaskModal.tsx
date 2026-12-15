"use client";

import { Bot } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { CopilotChatPanel } from "@/components/app/CopilotChatPanel";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { type RobotOption } from "@/lib/trainOptions";
import { cn } from "@/lib/utils";
import { canAddTask, useIdentity } from "@/lib/identity";

import { TaskCreateForm } from "./new/TaskCreateForm";

/** Modal thêm tác vụ kèm trợ lý AI Copilot (dãn sang phải khi bấm "Hỏi trợ lý AI"). */
export function CreateTaskModal({
  robots,
  demoOff,
}: {
  robots: RobotOption[];
  demoOff?: string | null;
}) {
  const router = useRouter();
  const me = useIdentity();
  const [open, setOpen] = useState(false);
  const [aiOpen, setAiOpen] = useState(false);
  const [draft, setDraft] = useState({ name: "", id: "", robot_id: robots[0]?.id ?? "", description: "" });

  const hasDraft = Boolean(draft.name.trim() || draft.description.trim());
  const contextBlock = [
    "[Ngữ cảnh Thêm tác vụ mới]",
    `Danh sách robot: ${robots.map((r) => `${r.id} (${r.name})`).join(", ") || "chưa có"}`,
    `Nháp hiện tại: name=${draft.name || "(trống)"}, id=${draft.id || "(trống)"}, robot_id=${draft.robot_id || "(trống)"}, description=${draft.description || "(trống)"}`,
    "Quy tắc id task: chữ thường không dấu, số hoặc dấu gạch dưới _, dài 3-48 ký tự, bắt đầu bằng chữ hoặc số.",
    hasDraft
      ? "Hãy hỗ trợ đặt tên/id ngắn gọn rõ nghĩa hoặc viết/làm rõ mô tả tác vụ (robot làm gì, điều kiện thành công)."
      : "User chưa nhập tên hay mô tả tác vụ. Không tự bịa tên tác vụ có sẵn; hãy giải thích quy tắc đặt id hoặc hỏi user muốn robot làm tác vụ gì.",
  ].join("\n");

  const suggestions = hasDraft
    ? [
        "Gợi ý giúp mình id và mô tả rõ ràng cho tác vụ đang nhập",
        "Đặt id task chuẩn ngắn gọn từ tên tác vụ hiện tại",
        "Mô tả tác vụ cần ghi những gì để dễ đánh giá thành công?",
      ]
    : [
        "Ví dụ cách đặt tên, id và mô tả cho một tác vụ mới",
        "Quy tắc đặt id tác vụ như thế nào?",
        "Mô tả tác vụ cần ghi những gì để dễ đánh giá thành công?",
      ];

  if (!canAddTask(me)) return null;
  return (
    <>
      <Button kind="primary" disabled={Boolean(demoOff)} title={demoOff ?? undefined} onClick={() => setOpen(true)}>
        Thêm tác vụ
      </Button>

      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent
          className={cn(
            "grid-rows-[auto_minmax(0,1fr)] transition-all",
            aiOpen ? "max-w-6xl" : "max-w-3xl",
          )}
        >
          <div className="flex flex-wrap items-start justify-between gap-2 pr-8">
            <div className="grid gap-1">
              <DialogTitle>Thêm tác vụ</DialogTitle>
              <DialogDescription>Khai tác vụ của lab bạn để tải dataset lên cho tác vụ đó.</DialogDescription>
            </div>
            <Button kind={aiOpen ? "secondary" : "primary"} onClick={() => setAiOpen((v) => !v)}>
              <Bot className="size-4" aria-hidden />
              {aiOpen ? "Ẩn trợ lý AI" : "Hỏi trợ lý AI"}
            </Button>
          </div>

          <div
            className={cn(
              "grid min-h-0 gap-4 pt-1",
              aiOpen ? "grid-cols-1 lg:grid-cols-[1.2fr_1fr]" : "grid-cols-1",
            )}
          >
            <div className="min-h-0 overflow-y-auto pr-1">
              {demoOff ? (
                <Notice tone="warn">{demoOff}.</Notice>
              ) : (
                <TaskCreateForm
                  robots={robots}
                  onDraftChange={setDraft}
                  onCreated={() => {
                    router.refresh();
                  }}
                />
              )}
            </div>
            {aiOpen ? (
              <CopilotChatPanel
                storageKey="task_create_copilot_v1"
                copilotMode="other"
                contextBlock={contextBlock}
                placeholder="Nhờ AI gợi ý id task hoặc viết rõ mô tả…"
                suggestions={suggestions}
                onClose={() => setAiOpen(false)}
              />
            ) : null}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
