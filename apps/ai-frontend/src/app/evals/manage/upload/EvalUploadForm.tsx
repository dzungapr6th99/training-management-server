"use client";

import Link from "next/link";
import { useState } from "react";

import { Button, Notice } from "@/components/app";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { errorMessage, type Schema } from "@/lib/api/client";

type Result = Schema<"EvalUploadResult">;

/** Gợi ý id từ tên file. */
function idFrom(name: string): string {
  return name
    .replace(/\.zip$/i, "")
    .replace(/[^A-Za-z0-9_.-]+/g, "_")
    .replace(/^[^A-Za-z0-9]+/, "")
    .slice(0, 160);
}

/** Tải gói eval lên; backend kiểm cả gói, không đạt thì trả danh sách lỗi theo từng ca. */
export function EvalUploadForm() {
  const [file, setFile] = useState<File | null>(null);
  const [id, setId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const idOk = /^[A-Za-z0-9][A-Za-z0-9_.-]{1,158}[A-Za-z0-9_-]$/.test(id) && !id.includes("..");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file || !idOk || busy) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch(`/api/eval-runs/upload?${new URLSearchParams({ id })}`, {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: file,
      });
      const body = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      if (!res.ok) setError(errorMessage(body, `Không tải được eval (HTTP ${res.status})`));
      else setResult(body as Result);
    } catch {
      setError("Mất kết nối tới backend");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="grid max-w-3xl gap-4" onSubmit={submit}>
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="grid gap-1.5">
          <Label htmlFor="file">Gói eval (.zip)</Label>
          <Input
            id="file"
            type="file"
            accept=".zip,application/zip"
            onChange={(e) => {
              const f = e.target.files?.[0] ?? null;
              setFile(f);
              if (f) setId(idFrom(f.name));
            }}
          />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="id">Id eval</Label>
          <Input id="id" value={id} onChange={(e) => setId(e.target.value.trim())} />
          {id && !idOk ? <span className="inline-error text-xs">chữ, số, _, - hoặc ., 3–160 ký tự</span> : null}
        </div>
      </div>
      <div>
        <Button kind="primary" type="submit" disabled={!file || !idOk || busy}>
          {busy ? "Đang tải lên và kiểm…" : "Tải eval lên"}
        </Button>
      </div>
      {error ? (
        <Notice tone="error">
          <span className="whitespace-pre-line">{error}</span>
        </Notice>
      ) : null}
      {result ? (
        <Notice tone={result.warnings?.length || result.skipped?.length ? "warn" : "info"}>
          Đã nhận <Link href={`/evals/manage/${encodeURIComponent(result.id)}`}>{result.id}</Link>: {result.cases} ca,{" "}
          {result.failures} ca lỗi.
          {(result.warnings ?? []).map((w) => (
            <div key={w}>{w}</div>
          ))}
          {result.skipped?.length ? <div>Bỏ qua file không thuộc gói: {result.skipped.join(", ")}</div> : null}
        </Notice>
      ) : null}
    </form>
  );
}
