"use client";

import { useCallback, useEffect, useState } from "react";

import { api, type Schema } from "@/lib/api/client";

export type Ownership = Schema<"Ownership">;
export type ResourceKind = Ownership["kind"];

export const KIND_LABEL: Record<ResourceKind, string> = {
  robot: "robot",
  dataset: "dataset",
  run: "lượt huấn luyện",
  model: "model",
  job: "job",
  task: "tác vụ",
  eval: "eval",
};

/**
 * Chủ và quyền của người đang xem (spec 006), hỏi từ trình duyệt: request qua tunnel mang đăng nhập Cloudflare nên backend
 * biết ai đang hỏi. `null` khi đang hỏi / lỗi; giao diện khi đó không chặn gì, backend vẫn kiểm.
 */
export function useAccess(kind: ResourceKind, id: string | null | undefined) {
  const [access, setAccess] = useState<Ownership | null>(null);
  const load = useCallback(async () => {
    if (!id) return;
    const { data } = await api
      .GET("/api/access", { params: { query: { kind, id } } })
      .catch(() => ({ data: undefined }));
    setAccess(data ?? null);
  }, [kind, id]);
  useEffect(() => {
    void load();
  }, [load]);
  return { access, reload: load, setAccess };
}

/** Câu giải thích khi không được làm: ai là chủ, cần làm gì. */
export function deniedReason(a: Ownership, op: "change" | "use"): string {
  const owner = a.owner ?? "chưa có chủ";
  return op === "change"
    ? `Chỉ chủ (${owner}) hoặc admin làm được việc này.`
    : `Thuộc ${owner}: nhờ chủ chia sẻ cho bạn để chạy job trên nó.`;
}

/**
 * Người đang xem có được "dùng" mọi thứ trong danh sách không (vd. bốn model của ACT + coordinator). Trả câu lý do đầu
 * tiên nếu không; `null` khi được hoặc chưa biết (backend vẫn kiểm).
 */
export function useUseDenied(kind: ResourceKind, ids: (string | null | undefined)[]): string | null {
  const key = [...new Set(ids.filter((x): x is string => !!x))].sort().join("|");
  const [reason, setReason] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    const list = key ? key.split("|") : [];
    Promise.all(
      list.map((id) =>
        api
          .GET("/api/access", { params: { query: { kind, id } } })
          .then(({ data }) => data ?? null)
          .catch(() => null),
      ),
    ).then((all) => {
      if (!live) return;
      const bad = all.find((a): a is Ownership => !!a && a.enforced && !a.can_use);
      setReason(bad ? `${KIND_LABEL[kind]} ${bad.id}: ${deniedReason(bad, "use")}` : null);
    });
    return () => {
      live = false;
    };
  }, [kind, key]);
  return reason;
}
