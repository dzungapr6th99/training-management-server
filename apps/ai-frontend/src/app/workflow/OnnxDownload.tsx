"use client";

import { Download } from "lucide-react";
import { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/client";
import { type Gate2Run } from "@/lib/gate2";

type Bundle = { name: string; version?: string; size_bytes?: number; valid?: boolean };

/**
 * Tải bản nén ONNX (zip: manifest + policy.onnx) của checkpoint đã duyệt, ở chân modal Chi tiết. Chỉ bản nén đã chạy
 * Jetson Check: lấy `bundle_version` của lượt Jetson mới nhất rồi tìm file cùng phiên bản trong /api/bundles. Không tải
 * checkpoint PyTorch: bản lên robot thật phải là đúng bản đã đo trên Jetson.
 */
export function OnnxDownload({ modelId, mock = false }: { modelId: string; mock?: boolean }) {
  const [bundle, setBundle] = useState<Bundle | null | undefined>(mock ? null : undefined);
  useEffect(() => {
    if (mock) return;
    let alive = true;
    void Promise.all([
      api.GET("/api/gate2", { params: { query: { model_id: modelId } } }).catch(() => ({ data: undefined })),
      (api.GET("/api/bundles") as Promise<{ data?: Bundle[] }>).catch(() => ({ data: undefined })),
    ]).then(([g, b]) => {
      if (!alive) return;
      const version = (g.data as Gate2Run[] | undefined)?.find((r) => r.bundle_version)?.bundle_version;
      setBundle((version && b.data?.find((x) => x.valid !== false && x.version === version)) || null);
    });
    return () => {
      alive = false;
    };
  }, [modelId, mock]);

  const size = bundle?.size_bytes ? `${(bundle.size_bytes / 1024 / 1024).toFixed(0)} MB` : null;
  if (!bundle) {
    return (
      <span title={mock ? "Checkpoint mẫu: không có file" : bundle === null ? "Chưa có bản nén ONNX từ lượt Jetson Check" : undefined}>
        <Button size="lg" disabled>
          <Download aria-hidden />
          {bundle === undefined ? "Đang tìm bản nén…" : "Tải bản nén ONNX"}
        </Button>
      </span>
    );
  }
  return (
    <Button size="lg" asChild>
      <a href={`/api/bundles/${encodeURIComponent(bundle.name)}/download`} download title={bundle.name}>
        <Download aria-hidden />
        Tải bản nén ONNX
        {size ? <span className="font-normal opacity-80">· {size}</span> : null}
      </a>
    </Button>
  );
}
