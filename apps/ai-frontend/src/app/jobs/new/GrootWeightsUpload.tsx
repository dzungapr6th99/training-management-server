"use client";

import { useRef, useState } from "react";
import { Button, Notice } from "@/components/app";
import { errorMessage } from "@/lib/api/client";

const CHUNK_BYTES = 64 * 1024 * 1024;

export function GrootWeightsUpload({ component = "groot", onInstalled }: {
  component?: "groot" | "cosmos";
  onInstalled: () => void;
}) {
  const model = component === "cosmos" ? "Cosmos-Reason2-2B" : "GR00T N1.7-3B";
  const [message, setMessage] = useState<{ error: boolean; text: string } | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const session = useRef<{ id: string; offset: number } | null>(null);
  const busy = progress !== null;

  async function upload() {
    if (!file || busy) return;
    const transfer = session.current ?? {
      id: Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join(""),
      offset: 0,
    };
    session.current = transfer;
    setMessage(null);
    setProgress(transfer.offset / file.size);
    try {
      while (transfer.offset < file.size) {
        const end = Math.min(transfer.offset + CHUNK_BYTES, file.size);
        const query = new URLSearchParams({
          component, upload_id: transfer.id, offset: String(transfer.offset), total: String(file.size),
        });
        const response = await fetch(`/api/foundation-models/groot?${query}`, {
          method: "PUT", body: file.slice(transfer.offset, end),
        });
        const result = await response.json().catch(() => null);
        if (!response.ok) {
          if (response.status === 400 || response.status === 413) session.current = null;
          setMessage({ error: true, text: errorMessage(result, `Không nhập được trọng số ${model} (${response.status})`) });
          return;
        }
        if (!Number.isInteger(result?.received) || result.received < end || result.received > file.size) {
          setMessage({ error: true, text: "Máy chủ trả về vị trí tải lên không hợp lệ" });
          return;
        }
        transfer.offset = result.received;
        setProgress(transfer.offset / file.size);
      }
      session.current = null;
      if (input.current) input.current.value = "";
      setFile(null);
      onInstalled();
    } catch {
      setMessage({ error: true, text: "Mất kết nối. Bấm Nạp trọng số để tiếp tục lượt tải." });
    } finally {
      setProgress(null);
    }
  }
  return (
    <details className="rounded-lg border p-3">
      <summary className="cursor-pointer text-sm font-medium">Nhập trọng số {model}</summary>
      <div className="mt-3 grid justify-items-start gap-2">
        <label className="grid gap-1 text-sm">ZIP chứa config.json và các shard safetensors chính thức
          <input ref={input} type="file" accept=".zip" disabled={busy}
            onChange={(event) => { session.current = null; setFile(event.currentTarget.files?.[0] ?? null); setMessage(null); }} />
        </label>
        <Button type="button" onClick={upload} disabled={!file || busy}>Nạp trọng số</Button>
        {progress !== null && <div className="grid gap-1 text-sm" role="status">
          <progress aria-label="Tiến độ tải trọng số" max={1} value={progress} />
          {`Máy chủ đã nhận ${Math.floor(progress * 100)}% trọng số`}
        </div>}
        {message && <Notice tone={message.error ? "error" : "info"}>{message.text}</Notice>}
      </div>
    </details>
  );
}
