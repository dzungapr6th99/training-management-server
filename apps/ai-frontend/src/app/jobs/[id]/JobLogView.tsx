"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { Notice } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

const REFRESH_MS = 3000;

/**
 * Log của job (các dòng cuối, thanh tiến độ gộp thành một dòng ở backend).
 * Job còn chạy thì mỗi 3 giây tải lại log và trạng thái job; chỉ làm mới cả trang (`router.refresh()`)
 * khi trạng thái đổi (ví dụ running → succeeded), để cập nhật mã thoát, kết quả, nút Hủy.
 */
export function JobLogView({ jobId, live, status }: { jobId: number; live: boolean; status: string | null | undefined }) {
  const router = useRouter();
  const [lines, setLines] = useState<string[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stopped = false;
    async function load() {
      const { data, error: err } = await api
        .GET("/api/jobs/{job_id}/log", { params: { path: { job_id: jobId }, query: { tail: 200 } } })
        .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
      if (stopped) return;
      if (err) setError(errorMessage(err));
      else {
        setError(null);
        setLines(data?.lines ?? []);
      }
    }
    load();
    if (!live) return () => void (stopped = true);
    async function checkStatus() {
      const { data } = await api
        .GET("/api/jobs/{job_id}", { params: { path: { job_id: jobId } } })
        .catch(() => ({ data: undefined }));
      if (!stopped && data && data.status !== status) router.refresh();
    }
    const timer = setInterval(() => {
      load();
      checkStatus();
    }, REFRESH_MS);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [jobId, live, status, router]);

  if (error) return <Notice tone="error">{error}</Notice>;
  if (lines === null) return <p className="muted">Đang tải log…</p>;
  if (lines.length === 0) return <Notice>Chưa có log (job chưa bắt đầu, hoặc log không nằm trên máy chạy backend).</Notice>;
  return (
    <pre className="log" aria-live={live ? "polite" : undefined}>
      {lines.join("\n")}
    </pre>
  );
}
