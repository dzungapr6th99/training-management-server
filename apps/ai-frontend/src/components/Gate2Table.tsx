import Link from "next/link";

import { SuccessRate, Tag } from "@/components/app";
import { formatDateTime, formatNumber, modelHref } from "@/lib/format";
import { GATE2_VERDICT, type Gate2Run } from "@/lib/gate2";

/** Bảng các lượt cổng 2. Mọi số (k/n, Wilson, p95, kết luận) do backend tính; bảng chỉ hiện. */
export function Gate2Table({
  runs,
  showModel = true,
  countFirst = false,
}: {
  runs: Gate2Run[];
  showModel?: boolean;
  /** Đặt số lần thành công / số lần thử lên trước, khoảng Wilson xuống dòng phụ (trang Duyệt). */
  countFirst?: boolean;
}) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            {showModel ? <th>Model</th> : null}
            <th>Jetson · lúc chạy</th>
            <th>{countFirst ? "Thành công · Wilson 95%" : "Success · Wilson 95% · lần thử"}</th>
            <th className="num">Độ trễ p95</th>
            <th>Kết luận</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => {
            const v = GATE2_VERDICT[r.verdict] ?? { tone: "neutral" as const, label: r.verdict };
            const failed = r.failed_seeds ?? [];
            return (
              <tr key={r.run_id}>
                {showModel ? (
                  <td>
                    <div className="mono">
                      <Link href={modelHref(r.model_id)}>{r.model_id}</Link>
                    </div>
                    {r.bundle_version ? (
                      <div className="mono text-xs text-muted-foreground">bundle {r.bundle_version}</div>
                    ) : null}
                  </td>
                ) : null}
                <td className="min-w-48" title={r.sim_host ? `Sim chạy trên: ${r.sim_host}` : undefined}>
                  <div>{r.device}</div>
                  <div className="text-xs text-muted-foreground">
                    {[r.ros_distro ? `ROS 2 ${r.ros_distro}` : null, r.ran_at ? formatDateTime(r.ran_at) : null, r.operator]
                      .filter(Boolean)
                      .join(" · ")}
                  </div>
                </td>
                <td>
                  <SuccessRate rate={r.rate} lo={r.lo} hi={r.hi} n={r.n} k={r.k} countFirst={countFirst} />
                  {r.hand_dist_median_m != null ? (
                    <div className="text-xs text-muted-foreground">
                      tay dừng cách khối (trung vị) {formatNumber(r.hand_dist_median_m * 100)} cm
                    </div>
                  ) : null}
                </td>
                <td className="num mono whitespace-nowrap">
                  {r.react_ms_p95 != null ? (
                    <>
                      <div title="Từ lúc nhận quan sát tới khi chunk lệnh sẵn sàng: thời gian robot phải chờ (số so ngưỡng)">
                        {formatNumber(r.react_ms_p95)} ms
                      </div>
                      {r.infer_ms_p95 != null ? (
                        <div className="text-xs text-muted-foreground">model {formatNumber(r.infer_ms_p95)} ms</div>
                      ) : null}
                    </>
                  ) : r.infer_ms_p95 == null ? (
                    <span className="text-muted-foreground">chưa đo</span>
                  ) : (
                    <>
                      {formatNumber(r.infer_ms_p95)} ms
                      {r.infer_ms_median != null ? (
                        <span className="text-muted-foreground"> ({formatNumber(r.infer_ms_median)})</span>
                      ) : null}
                    </>
                  )}
                </td>
                <td className="wrap min-w-56 text-xs">
                  <Tag tone={v.tone}>{v.label}</Tag>
                  {(r.reasons ?? []).length > 0 ? (
                    <ul className="mt-1 grid gap-0.5 text-muted-foreground">
                      {(r.reasons ?? []).map((x) => (
                        <li key={x}>{x}</li>
                      ))}
                    </ul>
                  ) : null}
                  {failed.length > 0 && failed.length < r.n ? (
                    <div className="mt-1 text-muted-foreground">
                      Hỏng: <span className="mono">{failed.join(", ")}</span>
                    </div>
                  ) : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
