"use client";

import { Bot, Hand, Loader2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { ensureRobotSnapshot } from "@/lib/robotSnapshot";
import { cn } from "@/lib/utils";

/**
 * Ảnh của robot: ảnh riêng (`preview.*`) hoặc ảnh chụp mô hình 3D đã lưu, qua `GET /api/robots/{id}/image`. Chưa có (404)
 * mà robot có URDF thì dựng ảnh chụp một lần (`lib/robotSnapshot.ts`) rồi hiện; không có URDF hoặc dựng lỗi thì hiện biểu
 * tượng theo loại robot.
 */
export function RobotPicture({
  robotId,
  urdf,
  kind,
  className,
}: {
  robotId: string;
  urdf?: string | null;
  kind?: string | null;
  className?: string;
}) {
  const [src, setSrc] = useState(`/api/robots/${encodeURIComponent(robotId)}/image`);
  const [state, setState] = useState<"image" | "rendering" | "icon">("image");
  const img = useRef<HTMLImageElement>(null);

  function onError() {
    if (src.startsWith("blob:") || !urdf) {
      setState("icon");
      return;
    }
    setState("rendering");
    void ensureRobotSnapshot(robotId, urdf).then((url) => {
      if (url) {
        setSrc(url);
        setState("image");
      } else {
        setState("icon");
      }
    });
  }

  // Ảnh lỗi trước khi React gắn onError (trang render sẵn ở server): kiểm lại một lần sau khi trang chạy.
  useEffect(() => {
    const el = img.current;
    if (el && el.complete && el.naturalWidth === 0) onError();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- chỉ kiểm một lần lúc gắn
  }, []);

  const Icon = kind === "component" || kind === "arm_hand" ? Hand : Bot;
  return (
    <div className={cn("relative grid place-items-center overflow-hidden bg-muted/40", className)}>
      {state === "image" ? (
        // eslint-disable-next-line @next/next/no-img-element -- ảnh từ backend / object URL, không qua tối ưu ảnh của Next
        <img ref={img} src={src} alt="" onError={onError} className="size-full object-contain" loading="lazy" />
      ) : state === "rendering" ? (
        <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <Loader2 className="size-3.5 animate-spin" aria-hidden />
          Đang dựng ảnh…
        </span>
      ) : (
        <Icon className="size-10 text-muted-foreground/60" aria-hidden />
      )}
    </div>
  );
}
