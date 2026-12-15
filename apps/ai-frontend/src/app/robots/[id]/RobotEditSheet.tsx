"use client";

import { Pencil } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/app";
import { OwnerPanel } from "@/components/OwnerPanel";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import type { Schema } from "@/lib/api/client";

import { RobotEditForm } from "./RobotEditForm";

/** Nút Sửa của trang robot (chủ / admin): panel trượt gồm form sửa robot và quyền, chia sẻ. */
export function RobotEditSheet({
  robotId,
  configured,
  dirs,
}: {
  robotId: string;
  configured: Record<string, unknown>;
  dirs: Schema<"DesignDir">[];
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button onClick={() => setOpen(true)}>
        <Pencil className="size-4" aria-hidden />
        Sửa
      </Button>
      <Sheet open={open} onOpenChange={setOpen}>
        <SheetContent side="right" aria-describedby={undefined} className="w-full gap-0 overflow-y-auto sm:max-w-xl">
          <SheetHeader className="border-b px-5 py-4">
            <SheetTitle>Sửa robot</SheetTitle>
          </SheetHeader>
          <div className="grid gap-6 p-5">
            <RobotEditForm robotId={robotId} configured={configured} dirs={dirs} embedded onDone={() => setOpen(false)} />
            <section className="grid gap-2 border-t pt-5">
              <h3 className="m-0 text-sm font-semibold">Quyền và chia sẻ</h3>
              <OwnerPanel kind="robot" id={robotId} />
            </section>
          </div>
        </SheetContent>
      </Sheet>
    </>
  );
}
