import { Check, ChevronDown, Gauge, Settings2 } from "lucide-react";
import Link from "next/link";

import { Button, EmptyState, Notice, PageHeader, Tag } from "@/components/app";
import { HfImportDialog } from "@/components/hf-import/HfImportDialog";
import { importsById } from "@/components/hf-import/HfSource";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { DEMO_OFF, isDemo } from "@/lib/features";
import { ROBOT_SOURCE_LABEL, robotKindLabel, robotMissingSim, robotSource } from "@/lib/robots";
import { cn } from "@/lib/utils";

import { RestoreRobotButton } from "./RestoreRobotButton";
import { RobotSourceCell } from "./RobotSourceCell";

type Robot = Schema<"RobotSummary">;
type Tab = "all" | "ready" | "missing" | "hidden";

/**
 * Robot (phương án C, 10/12): tab tóm tắt có số (Tất cả / Sẵn sàng mô phỏng / Còn thiếu file; Đã ẩn chỉ admin), bảng mỗi
 * thông tin một cột: robot, loại, khớp, camera, mô phỏng, nguồn, cập nhật lần cuối, cập nhật bởi, hai nút icon. Cập nhật
 * bởi = chủ trong quyền sở hữu (spec 006); cập nhật lần cuối = mốc muộn nhất trong: tạo / sửa trên web, ghi trong nhật ký.
 */
export const dynamic = "force-dynamic";

const TABS: { id: Tab; label: string }[] = [
  { id: "all", label: "Tất cả" },
  { id: "ready", label: "Sẵn sàng mô phỏng" },
  { id: "missing", label: "Còn thiếu file" },
  { id: "hidden", label: "Đã ẩn" },
];

const dash = <span className="text-muted-foreground">—</span>;

function Actions({ r, tab }: { r: Robot; tab: Tab }) {
  if (tab === "hidden") return <RestoreRobotButton robotId={r.id} icon />;
  const icon = "grid size-8 place-items-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground";
  return (
    <div className="relative z-10 flex justify-end gap-0.5">
      {r.in_scope ? (
        <Link href={`/jobs/new?robot=${encodeURIComponent(r.id)}`} className={icon} title="Huấn luyện" aria-label="Huấn luyện">
          <Gauge className="size-4" aria-hidden />
        </Link>
      ) : (
        <span className="size-8" aria-hidden />
      )}
      <Link href={`/robots/${encodeURIComponent(r.id)}`} className={icon} title="Quản lý robot" aria-label="Quản lý robot">
        <Settings2 className="size-4" aria-hidden />
      </Link>
    </div>
  );
}

function SimTag({ r }: { r: Robot }) {
  const missing = robotMissingSim(r);
  return missing.length ? <Tag tone="warn">Thiếu {missing.join(", ")}</Tag> : <Tag tone="pass">Sẵn sàng</Tag>;
}

export default async function RobotsPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const asked = (await searchParams).tab;
  const [{ data: all, error }, { data: owners }, demo, imports, me] = await Promise.all([
    // Backend chỉ trả robot đã ẩn cho admin (người khác xin cũng không nhận).
    api.GET("/api/robots", { params: { query: { include_hidden: true } } }).catch(() => ({
      data: undefined,
      error: { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" },
    })),
    // Thiếu quyền sở hữu (máy local / backend cũ) thì hai cột cập nhật chỉ dựa vào dữ liệu robot, không chặn cả bảng.
    api.GET("/api/access/summary", { params: { query: { kind: "robot" } } }).catch(() => ({ data: undefined })),
    isDemo(),
    api.GET("/api/imports", { params: { query: { kind: "robot" } } }).catch(() => ({ data: undefined })),
    api.GET("/api/me").catch(() => ({ data: undefined })),
  ]);
  const admin = me.data ? me.data.mode === "dev" || !!me.data.admin : false;
  const info = new Map((owners ?? []).map((o) => [o.id, o]));
  const sources = importsById(imports.data);
  const lastUpdate = (r: Robot) =>
    [r.updated, info.get(r.id)?.last_change, info.get(r.id)?.created]
      .filter((v): v is string => Boolean(v))
      .sort()
      .at(-1);

  const active = (all ?? []).filter((r) => !r.hidden);
  const lists: Record<Tab, Robot[]> = {
    all: active,
    ready: active.filter((r) => robotMissingSim(r).length === 0),
    missing: active.filter((r) => robotMissingSim(r).length > 0),
    hidden: admin ? (all ?? []).filter((r) => r.hidden) : [],
  };
  const tabs = TABS.filter((t) => t.id !== "hidden" || (admin && lists.hidden.length > 0));
  const tab: Tab = tabs.some((t) => t.id === asked) ? (asked as Tab) : "all";
  const rows = lists[tab];

  return (
    <section>
      <PageHeader
        title="Robot"
        actions={
          <>
            <HfImportDialog kind="robot" tasks={[]} demoOff={demo ? DEMO_OFF : null} />
            <Button kind="primary" href="/robots/new">
              Thêm robot
            </Button>
          </>
        }
      />

      {error ? (
        <Notice tone="error">{errorMessage(error)}</Notice>
      ) : active.length === 0 && lists.hidden.length === 0 ? (
        <EmptyState>Chưa có robot. Thêm robot bằng gói URDF, hoặc nhập từ một kho Hugging Face theo mẫu chuẩn.</EmptyState>
      ) : (
        <div data-tour="list">
          <details className="group relative w-fit sm:hidden">
            <summary className="flex h-10 cursor-pointer list-none items-center gap-1.5 rounded-lg border bg-card px-3 text-sm [&::-webkit-details-marker]:hidden">
              <span className="text-muted-foreground">Trạng thái:</span>
              <span className="font-medium">
                {tabs.find((t) => t.id === tab)?.label} · {rows.length}
              </span>
              <ChevronDown className="size-4 text-muted-foreground transition-transform group-open:rotate-180" aria-hidden />
            </summary>
            <div className="absolute left-0 z-20 mt-1 grid min-w-56 gap-0.5 rounded-xl border bg-popover p-1 shadow-lg">
              {tabs.map((t) => (
                <Link
                  key={t.id}
                  href={t.id === "all" ? "/robots" : `/robots?tab=${t.id}`}
                  aria-current={t.id === tab ? "page" : undefined}
                  className="flex h-9 items-center justify-between gap-3 rounded-lg px-2.5 text-sm text-foreground no-underline hover:bg-muted"
                >
                  <span className="inline-flex items-center gap-2">
                    {t.id === tab ? <Check className="size-4" aria-hidden /> : <span className="size-4" aria-hidden />}
                    {t.label}
                  </span>
                  <span className="text-xs text-muted-foreground tabular-nums">{lists[t.id].length}</span>
                </Link>
              ))}
            </div>
          </details>
          <nav aria-label="Lọc robot" className="hidden overflow-x-auto sm:block">
            <div className="flex min-w-full gap-2 shadow-[inset_0_-1px_0_color-mix(in_oklab,var(--foreground)_10%,transparent)]">
              {tabs.map((t) => {
                const on = t.id === tab;
                return (
                  <Link
                    key={t.id}
                    href={t.id === "all" ? "/robots" : `/robots?tab=${t.id}`}
                    aria-current={on ? "page" : undefined}
                    className={cn(
                      "relative box-content inline-flex h-10 items-center gap-1.5 px-2 pb-px text-sm whitespace-nowrap no-underline",
                      "after:absolute after:inset-x-2 after:bottom-0 after:h-0.5 after:rounded-full",
                      on ? "font-medium text-foreground after:bg-foreground" : "text-foreground/70 after:bg-transparent hover:text-foreground",
                    )}
                  >
                    {t.label}
                    <span className="rounded-full bg-muted px-1.5 text-xs leading-5 text-muted-foreground tabular-nums">
                      {lists[t.id].length}
                    </span>
                  </Link>
                );
              })}
            </div>
          </nav>

          <div className="@container mt-4 overflow-hidden rounded-xl border bg-card">
            {rows.length === 0 ? (
              <EmptyState framed={false}>Không có robot nào ở mục này.</EmptyState>
            ) : (
              <>
                <table className="hidden w-full border-collapse text-sm sm:table">
                  <thead>
                    <tr className="border-b text-xs text-muted-foreground">
                      <th className="w-full min-w-[13rem] px-4 py-3 text-left align-bottom font-medium">Robot</th>
                      <th className="w-px px-4 py-3 text-left align-bottom font-medium whitespace-nowrap">Loại</th>
                      <th className="w-px px-4 py-3 text-right align-bottom font-medium whitespace-nowrap">Khớp</th>
                      <th className="hidden w-px px-4 py-3 text-left align-bottom font-medium whitespace-nowrap @4xl:table-cell">
                        Camera
                      </th>
                      <th className="w-px px-4 py-3 text-left align-bottom font-medium whitespace-nowrap">Mô phỏng</th>
                      <th className="w-px px-4 py-3 text-left align-bottom font-medium whitespace-nowrap">Nguồn</th>
                      <th className="w-px min-w-[5.5rem] px-4 py-3 text-right align-bottom leading-4 font-medium">
                        Cập nhật lần cuối
                      </th>
                      <th className="hidden w-px min-w-[5rem] px-4 py-3 text-left align-bottom leading-4 font-medium @4xl:table-cell">
                        Cập nhật bởi
                      </th>
                      <th className="w-px">
                        <span className="sr-only">Thao tác</span>
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {rows.map((r) => {
                      const when = lastUpdate(r);
                      return (
                        <tr key={r.id} className="relative hover:bg-muted/40">
                          <td className="max-w-0 px-4 py-3">
                            <Link
                              href={`/robots/${encodeURIComponent(r.id)}`}
                              title={r.name && r.name !== r.id ? `${r.name} (${r.id})` : r.id}
                              className="block truncate font-medium text-foreground no-underline before:absolute before:inset-0"
                            >
                              {r.name ?? r.id}
                            </Link>
                          </td>
                          <td className="px-4 py-3 whitespace-nowrap">{robotKindLabel(r.kind)}</td>
                          <td className="px-4 py-3 text-right font-mono whitespace-nowrap tabular-nums">
                            {r.state_dim || r.action_dim ? `${r.state_dim ?? "?"} / ${r.action_dim ?? "?"}` : dash}
                          </td>
                          <td className="hidden max-w-[11rem] px-4 py-3 text-muted-foreground @4xl:table-cell">
                            {r.cameras?.length ? (
                              <span className="block truncate" title={r.cameras.join(", ")}>
                                {r.cameras.join(", ")}
                              </span>
                            ) : (
                              dash
                            )}
                          </td>
                          <td className="px-4 py-3 whitespace-nowrap">
                            <SimTag r={r} />
                          </td>
                          <td className="px-4 py-3 whitespace-nowrap">
                            <RobotSourceCell kind={robotSource(r, sources.get(r.id))} record={sources.get(r.id)} />
                          </td>
                          <td className="px-4 py-3 text-right whitespace-nowrap tabular-nums">
                            {when ? when.slice(0, 10).split("-").reverse().join("/") : dash}
                          </td>
                          <td className="hidden px-4 py-3 whitespace-nowrap @4xl:table-cell">
                            {info.get(r.id)?.owner ?? dash}
                          </td>
                          <td className="px-2 py-2 whitespace-nowrap">
                            <Actions r={r} tab={tab} />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>

                <ul className="m-0 list-none divide-y p-0 sm:hidden">
                  {rows.map((r) => (
                    <li key={r.id} className="relative flex items-start gap-3 px-4 py-3">
                      <div className="min-w-0 flex-1">
                        <Link
                          href={`/robots/${encodeURIComponent(r.id)}`}
                          className="block truncate font-medium text-foreground no-underline before:absolute before:inset-0"
                        >
                          {r.name ?? r.id}
                        </Link>
                        <span className="block text-xs text-muted-foreground">
                          {robotKindLabel(r.kind)} ·{" "}
                          {r.state_dim || r.action_dim ? `${r.state_dim ?? "?"} / ${r.action_dim ?? "?"} khớp` : "chưa có khớp"} ·{" "}
                          {ROBOT_SOURCE_LABEL[robotSource(r, sources.get(r.id))]}
                        </span>
                        <div className="mt-1.5">
                          <SimTag r={r} />
                        </div>
                      </div>
                      <Actions r={r} tab={tab} />
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
