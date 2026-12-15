import Link from "next/link";

import { Button, Notice, PageHeader } from "@/components/app";
import { RateBar } from "@/components/RateBar";
import { api, errorMessage } from "@/lib/api/client";
import { formatDateTime } from "@/lib/format";

/** Quản lý eval: mọi lượt eval đã nhận (tải lên hoặc job trên máy này), mới nhất trước. Số liệu lấy nguyên từ backend. */
export const dynamic = "force-dynamic";

export default async function EvalManagePage() {
  const { data, error } = await api.GET("/api/eval-runs").catch(() => ({
    data: undefined,
    error: { detail: "Không kết nối được backend" },
  }));
  return (
    <section>
      <PageHeader
        title="Quản lý eval"
        subtitle="Thống kê, loại lỗi và video lỗi của từng lượt eval."
        actions={
          <>
            <Button href="/evals/shopkeeper">Chạy eval Shopkeeper</Button>
            <Button kind="primary" href="/evals/manage/upload">
              Tải eval lên
            </Button>
          </>
        }
      />
      {error ? <Notice tone="error">{errorMessage(error)}</Notice> : null}
      {data && data.length === 0 ? (
        <Notice>
          Chưa có lượt eval nào. Chạy một lượt Shopkeeper có quay lỗi, hoặc{" "}
          <Link href="/evals/manage/upload">tải gói eval lên</Link>.
        </Notice>
      ) : null}
      {data && data.length > 0 ? (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Eval</th>
                <th>Policy</th>
                <th>Đạt (Wilson 95%)</th>
                <th className="num">Lỗi</th>
                <th className="num">Không hợp lệ</th>
                <th>Lỗi nhiều nhất</th>
                <th>Nhận lúc</th>
              </tr>
            </thead>
            <tbody>
              {data.map((r) => (
                <tr key={r.id}>
                  <td>
                    <Link href={`/evals/manage/${encodeURIComponent(r.id)}`} className="font-medium break-all">
                      {r.name}
                    </Link>
                    <div className="text-xs text-muted-foreground">
                      {r.task} · {r.source === "job" ? "job trên máy này" : "tải lên"}
                    </div>
                  </td>
                  <td className="break-all">
                    {r.profile} {r.version}
                  </td>
                  <td>
                    <RateBar rate={r.rate} wilson={r.wilson95} k={r.success} n={r.valid} />
                  </td>
                  <td className="num">{r.failures}</td>
                  <td className="num">{r.invalid}</td>
                  <td>{r.top_failure ?? "—"}</td>
                  <td className="whitespace-nowrap">{formatDateTime(r.created)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  );
}
