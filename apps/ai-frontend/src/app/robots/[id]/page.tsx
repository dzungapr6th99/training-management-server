import { ChevronRight, Database, EyeOff, Gauge, Lock } from "lucide-react";
import Link from "next/link";
import { notFound } from "next/navigation";

import { Button, Notice, PageHeader, Tag } from "@/components/app";
import { importsById } from "@/components/hf-import/HfSource";
import { RobotDesignSection } from "@/components/robot/RobotDesignSection";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { formatDateTime, formatInt, modelHref, statusLabel } from "@/lib/format";
import { robotKindLabel, robotMissingSim, robotSource } from "@/lib/robots";
import { cn } from "@/lib/utils";

import { RobotSourceCell } from "../RobotSourceCell";
import { RestoreRobotButton } from "../RestoreRobotButton";
import { RobotEditSheet } from "./RobotEditSheet";

/**
 * Chi tiết robot (phương án B, 10/12): đầu trang có tên, badge mô phỏng và loại, nút Sửa (chủ / admin) và Huấn luyện
 * (khóa kèm lý do khi chưa được dùng). Tab Tổng quan: cột thông tin (kể cả chủ, nhóm, quyền của bạn) cạnh trình xem 3D
 * (khung thử khớp đóng mở được, file mô phỏng và giới hạn khớp gập lại). Tab Dữ liệu: dataset, model, tác vụ của robot.
 * Lịch sử gán của app cũ không còn hiện (web không còn chỗ gán).
 */
export const dynamic = "force-dynamic";

type Tab = "overview" | "data";
type Compatible = { compat?: string[] | null };

const VISIBILITY: Record<string, string> = {
  private: "chỉ chủ xem được",
  group: "thành viên nhóm xem được",
  public: "mọi người xem được",
};

function CompatTag({ item }: { item: Compatible }) {
  const problems = item.compat ?? [];
  return problems.length === 0 ? (
    <Tag tone="pass">Dùng được</Tag>
  ) : (
    <span title={problems.join("\n")}>
      <Tag tone="fail">Không dùng được</Tag>
    </span>
  );
}

function Count({ n }: { n: number }) {
  return <span className="rounded-full bg-muted px-1.5 text-xs leading-5 font-normal text-muted-foreground tabular-nums">{n}</span>;
}

export default async function RobotDetailPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const { id } = await params;
  const robotId = decodeURIComponent(id);
  const tab: Tab = (await searchParams).tab === "du-lieu" ? "data" : "overview";
  const [{ data, error, response }, dirs, accessRes, summary, groups, imports, me] = await Promise.all([
    api.GET("/api/robots/{robot_id}", { params: { path: { robot_id: robotId } } }).catch(() => ({
      data: undefined,
      error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
      response: undefined,
    })),
    api.GET("/api/design/dirs", {}).catch(() => ({ data: undefined })),
    api.GET("/api/access", { params: { query: { kind: "robot", id: robotId } } }).catch(() => ({ data: undefined })),
    api.GET("/api/access/summary", { params: { query: { kind: "robot" } } }).catch(() => ({ data: undefined })),
    api.GET("/api/groups").catch(() => ({ data: undefined })),
    api.GET("/api/imports", { params: { query: { kind: "robot" } } }).catch(() => ({ data: undefined })),
    api.GET("/api/me").catch(() => ({ data: undefined })),
  ]);
  if (response?.status === 404) notFound();

  const crumbs = [{ label: "Robot", href: "/robots" }, { label: robotId }];
  if (error || !data) {
    return (
      <section>
        <PageHeader title={robotId} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(error)}</Notice>
      </section>
    );
  }

  const { robot } = data;
  const datasets = data.datasets ?? [];
  const models = data.models ?? [];
  const tasks = data.tasks ?? [];
  const access = accessRes.data;
  const admin = me.data ? me.data.mode === "dev" || !!me.data.admin : false;
  const enforced = access?.enforced ?? false;
  const canUse = !enforced || !!access?.can_use;
  const canChange = !enforced || !!access?.can_change;
  const missing = robotMissingSim(robot as Schema<"RobotSummary">);
  const record = importsById(imports.data).get(robot.id);
  const groupName = (groups.data ?? []).find((g) => g.id === access?.group_id)?.name ?? access?.group_id;
  const info = (summary.data ?? []).find((s) => s.id === robot.id);
  const updated = [info?.last_change, info?.created].filter((v): v is string => Boolean(v)).sort().at(-1);
  const taskName = new Map(tasks.map((t) => [t.id, t.name ?? t.id]));
  const nData = datasets.length + models.length + tasks.length;

  const train = robot.hidden || !robot.in_scope ? null : canUse ? (
    <Button kind="primary" href={`/jobs/new?robot=${encodeURIComponent(robot.id)}`}>
      <Gauge className="size-4" aria-hidden />
      Huấn luyện
    </Button>
  ) : (
    <span title={`Thuộc ${access?.owner ?? "chủ robot"}: nhờ chủ chia sẻ cho bạn để huấn luyện.`}>
      <Button kind="primary" disabled>
        <Lock className="size-4" aria-hidden />
        Huấn luyện
      </Button>
    </span>
  );

  const rights = !enforced
    ? "Máy này không kiểm quyền"
    : access?.can_change
      ? "Sửa và dùng được"
      : access?.can_use
        ? "Dùng được"
        : null;
  const facts: [string, React.ReactNode][] = [
    ["Loại", robotKindLabel(robot.kind)],
    ["Trạng thái", statusLabel(robot.status).replace(/^\p{L}/u, (c) => c.toUpperCase())],
    ["Khớp", robot.state_dim || robot.action_dim ? <span className="font-mono tabular-nums">{robot.state_dim ?? "?"} / {robot.action_dim ?? "?"}</span> : "—"],
    ["Camera", robot.cameras?.length ? robot.cameras.join(", ") : "—"],
    ["Mô phỏng", missing.length ? <Tag tone="warn">Thiếu {missing.join(", ")}</Tag> : <Tag tone="pass">Sẵn sàng</Tag>],
    ["Nguồn", <RobotSourceCell key="src" kind={robotSource(robot as Schema<"RobotSummary">, record)} record={record} />],
    ["Chủ", access?.owner ?? "—"],
    ["Nhóm", groupName ? `${groupName} · ${VISIBILITY[access?.visibility ?? "group"] ?? ""}` : "—"],
    [
      "Quyền của bạn",
      rights ? (
        <Tag tone="pass">{rights}</Tag>
      ) : (
        <span className="grid gap-1">
          <span>
            <Tag tone="neutral">Chưa được dùng</Tag>
          </span>
          <span className="text-xs text-muted-foreground">Nhờ chủ chia sẻ để huấn luyện</span>
        </span>
      ),
    ],
    ["Cập nhật", updated ? formatDateTime(updated) : "—"],
  ];

  return (
    <section>
      <PageHeader
        title={robot.name ?? robot.id}
        crumbs={crumbs}
        meta={
          <>
            {robot.hidden ? <Tag tone="neutral">Đã ẩn</Tag> : null}
            {missing.length ? <Tag tone="warn">Thiếu {missing.join(", ")}</Tag> : <Tag tone="pass">Sẵn sàng mô phỏng</Tag>}
            <span className="text-muted-foreground">{robotKindLabel(robot.kind)}</span>
          </>
        }
        actions={
          robot.hidden ? (
            admin ? <RestoreRobotButton robotId={robot.id} /> : undefined
          ) : (
            <>
              {canChange && robot.in_scope ? (
                <RobotEditSheet
                  robotId={robot.id}
                  configured={(data.configured ?? {}) as Record<string, unknown>}
                  dirs={dirs.data ?? []}
                />
              ) : null}
              {train}
            </>
          )
        }
      />

      {robot.hidden ? (
        <div className="mb-4 flex items-center gap-2.5 rounded-xl bg-muted px-4 py-3 text-sm">
          <EyeOff className="size-4 shrink-0 text-muted-foreground" aria-hidden />
          Robot đã ẩn: không hiện trong danh sách và không gán được dataset, model.
        </div>
      ) : null}
      {!robot.in_scope ? (
        <Notice tone="warn">Robot ngoài phạm vi sản phẩm (chỉ cánh tay robot): dữ liệu của dự án cũ, chỉ để đọc.</Notice>
      ) : null}

      <nav aria-label="Phần của trang robot" className="overflow-x-auto">
        <div className="flex min-w-full gap-2 shadow-[inset_0_-1px_0_color-mix(in_oklab,var(--foreground)_10%,transparent)]">
          {(
            [
              ["overview", "Tổng quan", null],
              ["data", "Dữ liệu", nData],
            ] as const
          ).map(([key, label, n]) => {
            const on = tab === key;
            return (
              <Link
                key={key}
                href={key === "data" ? `?tab=du-lieu` : "?"}
                aria-current={on ? "page" : undefined}
                className={cn(
                  "relative box-content inline-flex h-10 items-center gap-1.5 px-2 pb-px text-sm whitespace-nowrap no-underline",
                  "after:absolute after:inset-x-2 after:bottom-0 after:h-0.5 after:rounded-full",
                  on ? "font-medium text-foreground after:bg-foreground" : "text-foreground/70 after:bg-transparent hover:text-foreground",
                )}
              >
                {label}
                {n === null ? null : <Count n={n} />}
              </Link>
            );
          })}
        </div>
      </nav>

      {tab === "overview" ? (
        <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-[18rem_minmax(0,1fr)]">
          <section aria-label="Thông tin robot" className="h-fit rounded-xl border bg-card p-5">
            <dl className="m-0 grid gap-3">
              {facts.map(([k, v]) => (
                <div key={k} className="grid gap-0.5">
                  <dt className="text-sm text-muted-foreground">{k}</dt>
                  <dd className="m-0 min-w-0 text-sm break-words">{v}</dd>
                </div>
              ))}
            </dl>
          </section>
          <RobotDesignSection robotId={robot.id} usd={robot.assets?.usd ?? null} />
        </div>
      ) : nData === 0 ? (
        <section className="mt-6 rounded-xl border bg-card px-6 py-10 text-center">
          <span className="mx-auto grid size-10 place-items-center rounded-xl bg-muted">
            <Database className="size-5 text-muted-foreground" aria-hidden />
          </span>
          <h2 className="mt-3 mb-0 text-base font-semibold">Robot chưa có dataset, model hay tác vụ</h2>
          <p className="mx-auto mt-1 mb-0 max-w-sm text-sm text-pretty text-muted-foreground">
            Tạo dataset cho robot này, hoặc nhập một dataset từ Hugging Face ở trang Bộ dữ liệu.
          </p>
          <div className="mt-4 flex justify-center">
            <Button kind="primary" href="/datasets?generate=1">
              Tạo dataset
            </Button>
          </div>
        </section>
      ) : (
        <div className="grid gap-6">
          <section className="mt-6">
            <h2 className="m-0 mb-2 flex items-center gap-2 text-base font-semibold">
              Dataset <Count n={datasets.length} />
            </h2>
            {datasets.length === 0 ? (
              <p className="m-0 text-sm text-muted-foreground">Chưa có.</p>
            ) : (
              <div className="overflow-hidden rounded-xl border bg-card">
                <table className="hidden w-full border-collapse text-sm sm:table">
                  <thead>
                    <tr className="border-b text-xs text-muted-foreground">
                      <th className="w-full px-4 py-3 text-left font-medium">Dataset</th>
                      <th className="px-4 py-3 text-left font-medium whitespace-nowrap">Tác vụ</th>
                      <th className="px-4 py-3 text-right font-medium whitespace-nowrap">Episode</th>
                      <th className="px-4 py-3 text-left font-medium whitespace-nowrap">Dùng cho robot</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {datasets.map((d) => (
                      <tr key={d.id}>
                        <td className="max-w-0 px-4 py-3">
                          <Link href={`/datasets/${encodeURIComponent(d.id)}`} className="block truncate py-0.5 font-mono no-underline" title={d.id}>
                            {d.id}
                          </Link>
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap">{d.task_id ? (taskName.get(d.task_id) ?? d.task_id) : "—"}</td>
                        <td className="px-4 py-3 text-right whitespace-nowrap tabular-nums">{formatInt(d.episodes)}</td>
                        <td className="px-4 py-3 whitespace-nowrap">
                          <CompatTag item={d} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <ul className="m-0 list-none divide-y p-0 sm:hidden">
                  {datasets.map((d) => (
                    <li key={d.id} className="px-4 py-3">
                      <Link href={`/datasets/${encodeURIComponent(d.id)}`} className="block py-0.5 font-mono text-sm break-all no-underline">
                        {d.id}
                      </Link>
                      <span className="block text-xs text-muted-foreground">
                        {d.task_id ? (taskName.get(d.task_id) ?? d.task_id) : "—"} · {formatInt(d.episodes)} episode
                      </span>
                      <div className="mt-1.5">
                        <CompatTag item={d} />
                      </div>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          <section>
            <h2 className="m-0 mb-2 flex items-center gap-2 text-base font-semibold">
              Model <Count n={models.length} />
            </h2>
            {models.length === 0 ? (
              <p className="m-0 text-sm text-muted-foreground">Chưa có.</p>
            ) : (
              <div className="overflow-hidden rounded-xl border bg-card">
                <table className="hidden w-full border-collapse text-sm sm:table">
                  <thead>
                    <tr className="border-b text-xs text-muted-foreground">
                      <th className="w-full px-4 py-3 text-left font-medium">Model</th>
                      <th className="px-4 py-3 text-right font-medium whitespace-nowrap">Lần đánh giá</th>
                      <th className="px-4 py-3 text-left font-medium whitespace-nowrap">Dùng cho robot</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {models.map((m) => (
                      <tr key={m.id}>
                        <td className="max-w-0 px-4 py-3">
                          <Link href={modelHref(m.id)} className="block truncate py-0.5 font-mono no-underline" title={m.id}>
                            {m.id}
                          </Link>
                        </td>
                        <td className="px-4 py-3 text-right whitespace-nowrap tabular-nums">{m.n_evals ? m.n_evals : "—"}</td>
                        <td className="px-4 py-3 whitespace-nowrap">
                          <CompatTag item={m} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <ul className="m-0 list-none divide-y p-0 sm:hidden">
                  {models.map((m) => (
                    <li key={m.id} className="px-4 py-3">
                      <Link href={modelHref(m.id)} className="block py-0.5 font-mono text-sm break-all no-underline">
                        {m.id}
                      </Link>
                      <span className="block text-xs text-muted-foreground">
                        {m.n_evals ? `${m.n_evals} lần đánh giá` : "Chưa đánh giá"}
                      </span>
                      <div className="mt-1.5">
                        <CompatTag item={m} />
                      </div>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          <section>
            <h2 className="m-0 mb-2 flex items-center gap-2 text-base font-semibold">
              Tác vụ <Count n={tasks.length} />
            </h2>
            {tasks.length === 0 ? (
              <p className="m-0 text-sm text-muted-foreground">Chưa có.</p>
            ) : (
              <ul className="m-0 list-none divide-y overflow-hidden rounded-xl border bg-card p-0">
                {tasks.map((t) => (
                  <li key={t.id}>
                    <Link href="/tasks" className="flex items-center justify-between gap-3 px-4 py-3 text-sm text-foreground no-underline hover:bg-muted/40">
                      <span className="min-w-0">{t.name ?? t.id}</span>
                      <ChevronRight className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      )}
    </section>
  );
}
