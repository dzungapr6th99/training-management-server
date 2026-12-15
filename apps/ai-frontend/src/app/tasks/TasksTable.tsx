"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

import { EmptyState } from "@/components/app";
import type { components } from "@/lib/api/schema";

type TaskSummary = components["schemas"]["TaskSummary"];

/** Bảng danh sách tác vụ kèm bộ lọc theo robot. */
export function TasksTable({ tasks }: { tasks: TaskSummary[] }) {
  const [robotFilter, setRobotFilter] = useState("");

  const robotOptions = useMemo(
    () =>
      Array.from(new Set(tasks.map((t) => t.robot_id).filter((v): v is string => Boolean(v)))).sort((a, b) =>
        a.localeCompare(b),
      ),
    [tasks],
  );

  const filtered = useMemo(
    () => (robotFilter ? tasks.filter((t) => t.robot_id === robotFilter) : tasks),
    [tasks, robotFilter],
  );

  return (
    <>
      {robotOptions.length > 0 ? (
        <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
          <select
            aria-label="Lọc theo robot"
            value={robotFilter}
            onChange={(e) => setRobotFilter(e.target.value)}
            className="h-8 rounded-md border bg-background px-2.5 text-xs"
          >
            <option value="">Tất cả robot ({tasks.length})</option>
            {robotOptions.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
          {robotFilter ? (
            <button
              type="button"
              onClick={() => setRobotFilter("")}
              className="text-muted-foreground underline hover:text-foreground"
            >
              Xóa lọc
            </button>
          ) : null}
        </div>
      ) : null}

      {filtered.length === 0 ? (
        <EmptyState>Không có tác vụ nào khớp với robot đang chọn.</EmptyState>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Tác vụ</th>
                <th>Robot</th>
                <th>Mô tả</th>
                <th className="num">Dataset · eval</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((t) => (
                <tr key={t.id}>
                  <td className="mono">
                    {t.id}
                    <div className="muted-inline">
                      {t.name ?? ""}
                      {t.sim_script ? "" : " · chưa có sim"}
                    </div>
                  </td>
                  <td className="mono">
                    {t.robot_id ? <Link href={`/robots/${encodeURIComponent(t.robot_id)}`}>{t.robot_id}</Link> : "—"}
                  </td>
                  <td className="max-w-xl text-sm text-muted-foreground">{t.description || "—"}</td>
                  <td className="num">
                    {t.n_datasets ?? 0} · {t.n_evals ?? 0}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
