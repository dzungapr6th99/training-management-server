import { ChevronRight } from "lucide-react";

import { Notice, Tag } from "@/components/app";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { api, type Schema } from "@/lib/api/client";

import { RobotViewerLazy } from "./RobotViewerLazy";

/**
 * Thiết kế robot trên màn Robot: trình xem 3D từ URDF và bảng so khớp giữa URDF (robot thật), USD (sim nạp) và giới hạn ghi
 * đè lúc chạy sim. Mọi số và mọi chỗ lệch do backend đọc và so (`GET /api/robots/{id}/design`); màn này chỉ hiện.
 */

type Joint = Schema<"RobotJointRow">;

const n = (v: number | null | undefined, digits = 2) =>
  v === null || v === undefined ? "—" : new Intl.NumberFormat("vi-VN", { maximumFractionDigits: digits }).format(v);
const range = (lo: number | null | undefined, hi: number | null | undefined) =>
  lo === null || lo === undefined ? "—" : `[${n(lo)}; ${n(hi)}]`;
const big = (v: number | null | undefined) =>
  v === null || v === undefined ? "—" : Math.abs(v) >= 1e5 ? v.toExponential(1) : n(v, 3);

function JointTable({ rows }: { rows: Joint[] }) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Khớp</th>
            <th>Giới hạn URDF (rad)</th>
            <th>Giới hạn USD (rad)</th>
            <th>Ghi đè lúc chạy sim</th>
            <th>Vận tốc tối đa URDF · USD (rad/s)</th>
            <th>Lực tối đa URDF · USD</th>
            <th>Drive USD: độ cứng · giảm chấn</th>
            <th>Chỗ lệch</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((j) => (
            <tr key={j.name}>
              <td className="mono whitespace-nowrap">{j.name}</td>
              <td className="mono whitespace-nowrap">{range(j.urdf.lower, j.urdf.upper)}</td>
              <td className="mono whitespace-nowrap">{j.usd ? range(j.usd.lower, j.usd.upper) : "—"}</td>
              <td className="mono whitespace-nowrap">
                {j.override_lower === null || j.override_lower === undefined ? "—" : range(j.override_lower, j.override_upper)}
              </td>
              <td className="mono whitespace-nowrap">
                {n(j.urdf.velocity)} · {n(j.usd?.max_velocity)}
              </td>
              <td className="mono whitespace-nowrap">
                {n(j.urdf.effort)} · {n(j.usd?.max_force)}
              </td>
              <td className="mono whitespace-nowrap">
                {big(j.usd?.stiffness)} · {big(j.usd?.damping)}
              </td>
              <td className="wrap min-w-64 text-xs">
                {(j.differences ?? []).length === 0 ? (
                  <Tag tone="pass">Khớp nhau</Tag>
                ) : (
                  <ul className="grid gap-1">
                    {(j.differences ?? []).map((d) => (
                      <li key={d}>{d}</li>
                    ))}
                  </ul>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export async function RobotDesignSection({ robotId, usd }: { robotId: string; usd?: string | null }) {
  const res = await api
    .GET("/api/robots/{robot_id}/design", { params: { path: { robot_id: robotId } } })
    .catch(() => ({ data: undefined }));
  const d = res.data;
  if (!d) return null;

  const joints = d.joints ?? [];
  const differing = joints.filter((j) => (j.differences ?? []).length > 0);
  const same = joints.filter((j) => (j.differences ?? []).length === 0);

  return (
    <section aria-label="Thiết kế robot" className="grid min-w-0 content-start gap-3">
      {d.urdf ? (
        <RobotViewerLazy
          robotId={robotId}
          urdfPath={d.urdf}
          joints={joints.map((j) => ({ name: j.name, lower: j.urdf.lower ?? null, upper: j.urdf.upper ?? null }))}
        />
      ) : (
        <Notice>Robot chưa có URDF nên chưa xem được 3D.</Notice>
      )}

      <Collapsible className="rounded-xl border bg-card">
        <CollapsibleTrigger className="group flex w-full flex-wrap items-center gap-x-2 gap-y-1 px-4 py-3 text-left text-sm font-medium">
          <ChevronRight className="size-4 text-muted-foreground transition-transform group-data-[state=open]:rotate-90" aria-hidden />
          File mô phỏng và giới hạn khớp
          <span className="font-normal text-muted-foreground">
            · URDF {d.urdf ?? "chưa có"} · USD {usd ?? "chưa có"}
            {differing.length ? ` · ${differing.length} khớp lệch` : ""}
          </span>
        </CollapsibleTrigger>
        <CollapsibleContent className="grid gap-3 border-t px-4 py-3">
          {(d.notes ?? []).length > 0 ? (
            <ul className="m-0 grid gap-0.5 pl-4 text-sm text-muted-foreground">
              {(d.notes ?? []).map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          ) : null}
          {joints.length > 0 ? (
            <>
              <p className="m-0 text-xs text-muted-foreground">
                {d.movable} khớp chuyển động được · {differing.length} khớp lệch giữa URDF, USD và giới hạn lúc chạy sim.
              </p>
              {differing.length > 0 ? <JointTable rows={differing} /> : null}
              {same.length > 0 ? (
                <Collapsible>
                  <CollapsibleTrigger className="text-sm text-primary hover:underline">
                    Xem {same.length} khớp không lệch
                  </CollapsibleTrigger>
                  <CollapsibleContent className="mt-3">
                    <JointTable rows={same} />
                  </CollapsibleContent>
                </Collapsible>
              ) : null}
            </>
          ) : null}
        </CollapsibleContent>
      </Collapsible>
    </section>
  );
}
