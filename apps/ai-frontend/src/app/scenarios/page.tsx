import Link from "next/link";
import { Fragment } from "react";

import { EmptyState, Notice, PageHeader, Tag } from "@/components/app";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api/client";
import { HfImportDialog } from "@/components/hf-import/HfImportDialog";
import { HfSource, importsById } from "@/components/hf-import/HfSource";
import { DEMO_OFF, isDemo } from "@/lib/features";
import { runLineageFrom } from "@/lib/runLineage";
import { offeredRobots } from "@/lib/trainOptions";

import { pipelineCandidates } from "../validate/pipelineCandidates";
import { StartPipelineModal } from "../validate/StartPipelineModal";
import { GenerateNoiseSetModal } from "./GenerateNoiseSetModal";

export const dynamic = "force-dynamic";

type Row = {
  version: string;
  split: "dev" | "test";
  robotId: string;
  robotLabel: string;
  taskId: string;
  taskLabel: string;
  legacy?: boolean;
  totalScenes: number;
  suiteCount: number;
};

export default async function NoiseSetsPage({
  searchParams,
}: {
  searchParams?: Promise<Record<string, string | string[] | undefined>>;
}) {
  // `?form=generate` / `?form=import`: mở sẵn form sinh kịch bản / nhập từ Hugging Face (`?open=` của /workflow là
  // liên kết cũ tới một checkpoint, nên không dùng tên đó).
  const openForm = (await searchParams)?.form;
  const [localRes, status, device, robotsRes, tasksRes, demo, modelsRes, datasetsRes, estimatesRes, lineagesRes, importsRes] =
    await Promise.all([
    api.GET("/api/shelf-local/benchmarks").catch(() => ({ data: undefined })),
    api.GET("/api/shelf/status").catch(() => ({ data: undefined })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined })),
    api.GET("/api/robots", {}).catch(() => ({ data: undefined })),
    api.GET("/api/tasks", {}).catch(() => ({ data: undefined })),
    isDemo(),
    api.GET("/api/models").catch(() => ({ data: undefined })),
    api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({ data: undefined })),
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
    api.GET("/api/lineages").catch(() => ({ data: undefined })),
    api.GET("/api/imports", { params: { query: { kind: "scenario" } } }).catch(() => ({ data: undefined })),
  ]);
  const sources = importsById(importsRes.data);
  const robots = offeredRobots(robotsRes.data ?? []);
  const tasks = (tasksRes.data ?? []).map((t) => ({
    id: t.id,
    name: t.name ?? t.id,
    description: t.description ?? null,
    robot_id: t.robot_id ?? null,
    status: t.status ?? null,
    capabilities: t.capabilities ?? null,
  }));

  // Robot và tác vụ lấy từ /api/tasks + /api/robots theo kiểu đánh giá (backend khai báo), không ghi cứng tên.
  const robotName = new Map((robotsRes.data ?? []).map((r) => [r.id, r.name ?? r.id]));
  const ownerOf = (kind: string) => {
    const t = tasks.find((x) => x.capabilities?.eval_kind === kind);
    const robotId = t?.robot_id ?? "";
    return {
      robotId,
      robotLabel: robotId ? (robotName.get(robotId) ?? robotId) : "Chưa gắn robot",
      taskId: t?.id ?? kind,
      taskLabel: t?.name ?? kind,
    };
  };
  // Dữ liệu cho form "Bắt đầu đánh giá" (giống trang Pipeline), mở từ nút ở cuối mỗi dòng dev.
  const shelfBenches = status.data?.benchmarks ?? [];
  const startProps = {
    devBenchmarks: shelfBenches.filter((b) => b.splits.dev).map((b) => b.version),
    candidates: pipelineCandidates(modelsRes.data, datasetsRes.data, await runLineageFrom(lineagesRes.data)),
    scenesPerRun: Object.fromEntries(
      shelfBenches.map((b) => {
        const counts = (b.splits.dev?.feasible_by_suite ?? {}) as Record<string, number>;
        return [b.version, Object.values(counts).reduce((a, n) => a + n, 0)];
      }),
    ),
    robots,
    tasks,
    estimates: estimatesRes.data,
    jetsonReady: Boolean(device.data?.jetson_configured),
  };
  const localOwner = ownerOf("local_fc");
  const legacyOwner = ownerOf("noise_set");

  const localBenchmarks = (localRes.data ?? []).filter((b) => !b.illustrative);
  const localVersions = new Set(localBenchmarks.map((b) => b.version));
  const nextVersion = `v${localVersions.size + 1}`;
  const existingSplits: Record<string, { dev: boolean; test: boolean }> = {};
  const rows: Row[] = [];

  for (const b of localBenchmarks) {
    const sp: "dev" | "test" = b.split === "test" ? "test" : "dev";
    (existingSplits[b.version] ??= { dev: false, test: false })[sp] = true;
    const unsupported = new Set(b.unsupported ?? []);
    const activeSuites = (b.suites ?? []).filter((s) => !unsupported.has(s));
    const counts = (b.feasible_by_suite ?? {}) as Record<string, number>;
    rows.push({
      version: b.version,
      split: sp,
      ...localOwner,
      totalScenes: Object.values(counts).reduce((a, n) => a + n, 0),
      suiteCount: activeSuites.length,
    });
  }

  for (const b of status.data?.benchmarks ?? []) {
    for (const sp of ["dev", "test"] as const) {
      const info = b.splits[sp];
      if (!info) continue;
      const counts = (info.feasible_by_suite ?? {}) as Record<string, number>;
      const vals = Object.values(counts);
      rows.push({
        version: b.version,
        split: sp,
        ...legacyOwner,
        legacy: true,
        totalScenes: vals.reduce((a, n) => a + n, 0),
        suiteCount: vals.length,
      });
    }
  }

  // Gộp theo robot → tác vụ (giữ thứ tự xuất hiện), trong mỗi tác vụ: phiên bản rồi dev trước Final Test.
  const groups: { robotId: string; robotLabel: string; tasks: { taskId: string; taskLabel: string; rows: Row[] }[] }[] = [];
  for (const r of rows) {
    let g = groups.find((x) => x.robotId === r.robotId);
    if (!g) groups.push((g = { robotId: r.robotId, robotLabel: r.robotLabel, tasks: [] }));
    let t = g.tasks.find((x) => x.taskId === r.taskId);
    if (!t) g.tasks.push((t = { taskId: r.taskId, taskLabel: r.taskLabel, rows: [] }));
    t.rows.push(r);
  }
  for (const g of groups) {
    for (const t of g.tasks) {
      t.rows.sort(
        (a, b) => a.version.localeCompare(b.version, undefined, { numeric: true }) || (a.split === "dev" ? -1 : 1),
      );
    }
  }

  return (
    <section>
      <PageHeader
        title="Kịch bản"
        subtitle="Tập cảnh mô phỏng cố định để đánh giá độ bền (dev) và nghiệm thu cuối (Final Test). Mỗi phiên bản không ghi đè."
        actions={
          <>
            <HfImportDialog
              kind="scenario"
              tasks={(tasksRes.data ?? []).map((t) => ({ id: t.id, name: t.name ?? t.id, robot_id: t.robot_id }))}
              demoOff={demo ? DEMO_OFF : null}
              defaultOpen={openForm === "import"}
            />
            <GenerateNoiseSetModal
              defaultOpen={openForm === "generate"}
              canGenerate={device.data?.can_generate ?? false}
              nextVersion={nextVersion}
              existingSplits={existingSplits}
              robots={robots}
              tasks={tasks}
              disabled={demo}
            />
          </>
        }
      />

      {!localRes.data && !status.data ? (
        <Notice tone="error">Không đọc được danh sách Kịch bản từ backend.</Notice>
      ) : rows.length === 0 ? (
        <EmptyState>
          Chưa có Kịch bản nào. Bấm <strong>Sinh kịch bản</strong> ở góc trên phải để tạo bộ thử đầu tiên (
          <span className="mono">v1</span> · <span className="mono">dev</span>).
        </EmptyState>
      ) : (
        <div data-tour="list">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Phiên bản</TableHead>
              <TableHead>Split</TableHead>
              <TableHead className="text-right">Số suite cảnh</TableHead>
              <TableHead className="text-right">Tổng cảnh khả thi</TableHead>
              <TableHead />
            </TableRow>
          </TableHeader>
          <TableBody>
            {groups.map((g) => (
              <Fragment key={`robot-${g.robotId}`}>
                <TableRow className="bg-muted/35 hover:bg-muted/35">
                  <TableCell colSpan={5} className="font-semibold">
                    {g.robotLabel}
                    {g.robotId && g.robotId !== g.robotLabel ? (
                      <span className="mono ml-2 text-xs font-normal text-muted-foreground">{g.robotId}</span>
                    ) : null}
                  </TableCell>
                </TableRow>
                {g.tasks.map((t) => (
                  <Fragment key={`task-${g.robotId}-${t.taskId}`}>
                    <TableRow className="hover:bg-transparent">
                      <TableCell colSpan={5} className="pl-6 text-sm font-medium">
                        {t.taskLabel}
                        <span className="mono ml-2 text-xs font-normal text-muted-foreground">{t.taskId}</span>
                      </TableCell>
                    </TableRow>
                    {t.rows.map((r) => (
                      <TableRow key={`${r.legacy ? "legacy-" : ""}${r.version}-${r.split}`}>
                        <TableCell className="mono pl-10 font-medium">
                          {r.version} {r.legacy ? <Tag tone="neutral">Bản cũ</Tag> : null}
                          {r.legacy ? null : <HfSource record={sources.get(`${r.version}/${r.split}`)} />}
                        </TableCell>
                        <TableCell>
                          <Tag tone={r.split === "dev" ? "info" : "warn"}>{r.split === "dev" ? "dev" : "Final Test"}</Tag>
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {r.legacy ? `${r.suiteCount} + 4 fault` : `${r.suiteCount} suite`}
                        </TableCell>
                        <TableCell className="text-right font-medium tabular-nums">{r.totalScenes}</TableCell>
                        <TableCell className="text-right">
                          {r.split === "dev" ? (
                            // Form "Bắt đầu đánh giá" mở ngay tại đây, robot / tác vụ / kịch bản của dòng này đã khóa.
                            <StartPipelineModal
                              {...startProps}
                              benchDraft={{ robot_id: r.robotId, task_id: r.taskId, benchmark: r.version }}
                            />
                          ) : (
                            <Link href="/results" className="text-sm">
                              Xem kết quả →
                            </Link>
                          )}
                        </TableCell>
                      </TableRow>
                    ))}
                  </Fragment>
                ))}
              </Fragment>
            ))}
          </TableBody>
        </Table>
        </div>
      )}
    </section>
  );
}
