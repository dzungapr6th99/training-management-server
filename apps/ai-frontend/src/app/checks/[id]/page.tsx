import { notFound } from "next/navigation";

import { Notice, PageHeader } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";

import { CheckView } from "./CheckView";

/** Một lần kiểm từ cổng vào: kết luận trước, rồi chuỗi kiểm và từng seed; tự làm mới khi còn đang kiểm. */
export const dynamic = "force-dynamic";

export default async function CheckPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const { data, error, response } = await api
    .GET("/api/checks/{check_id}", { params: { path: { check_id: id } } })
    .catch(() => ({
      data: undefined,
      error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
      response: undefined,
    }));
  if (response?.status === 404) notFound();
  const crumbs = [{ label: "Kiểm checkpoint", href: "/" }, { label: id }];
  if (error || !data) {
    return (
      <section>
        <PageHeader title="Lần kiểm" crumbs={crumbs} />
        <Notice tone="error">{errorMessage(error)}</Notice>
      </section>
    );
  }
  return (
    <section className="mx-auto max-w-4xl">
      <PageHeader title="Lần kiểm" crumbs={crumbs} />
      <CheckView initial={data} />
    </section>
  );
}
