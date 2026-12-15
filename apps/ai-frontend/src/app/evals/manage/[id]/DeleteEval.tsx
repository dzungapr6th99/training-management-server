"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

import { Button } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

/** Xóa hẳn một eval cùng video; hỏi lại trước vì không khôi phục được. */
export function DeleteEval({ id, name }: { id: string; name: string }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function remove() {
    if (!window.confirm(`Xóa hẳn eval "${name}" và mọi video của nó? Không khôi phục được.`)) return;
    setBusy(true);
    setError("");
    const res = await api
      .DELETE("/api/eval-runs/{eval_id}", { params: { path: { eval_id: id } } })
      .catch(() => ({ error: { detail: "Mất kết nối tới backend" } }));
    if (res.error) {
      setError(errorMessage(res.error));
      setBusy(false);
      return;
    }
    router.push("/evals/manage");
    router.refresh();
  }

  return (
    <>
      <Button kind="danger" disabled={busy} onClick={remove}>
        {busy ? "Đang xóa…" : "Xóa"}
      </Button>
      {error ? <span className="inline-error text-xs">{error}</span> : null}
    </>
  );
}
