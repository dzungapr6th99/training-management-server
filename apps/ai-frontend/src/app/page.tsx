import { ArrowRight } from "lucide-react";
import Link from "next/link";

import { Notice, Tag } from "@/components/app";
import { api, errorMessage } from "@/lib/api/client";
import { checkHref, VERDICT } from "@/lib/checks";
import { buildCopilotForms } from "@/lib/copilotForms";
import { demoLimits } from "@/lib/estimates";
import { FLOW_TASK_LABEL, isSharedShopDataset, taskForDataset, type FlowTask } from "@/lib/flow";
import { formatDateTime, modelHref } from "@/lib/format";
import { checkSuggestions, trainSuggestions, type Suggestion } from "@/lib/gatewaySuggest";
import { loadRunLineage } from "@/lib/runLineage";
import { type CheckpointOption, checkpointOptions, datasetOptions, offeredRobots } from "@/lib/trainOptions";

import { GatewayForm, type ModelOption } from "./GatewayForm";
import { GatewayIntro, type GatewayMode } from "./GatewayIntro";
import { type Vocab } from "@/lib/promptMatch";
import { type TaskInfo } from "./GatewayPickers";
import { GatewayTrainForm } from "./GatewayTrainForm";
import { bestByTask } from "./TaskResults";

/**
 * Cổng vào: lời chào, "Bạn cần…" Huấn luyện / Kiểm tra (`?mode=train|check`), rồi nhánh đã chọn: gợi ý dựng từ dữ liệu
 * backend (`lib/gatewaySuggest.ts`) và form tương ứng. Kiểm tra: checkpoint + quy trình kiểm tra → một kết luận; đưa
 * checkpoint từ máy khác lên ngay dưới form (nhận xong quay lại với `?model=…&uploaded=new|existing`). Huấn luyện: form
 * như màn Chạy huấn luyện mới. Gợi ý chỉ điền sẵn form; người dùng vẫn tự xác nhận GPU và bấm gửi.
 */
export const dynamic = "force-dynamic";

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };
const str = (v: string | string[] | undefined) => (typeof v === "string" ? v : undefined);

export default async function GatewayPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const sp = await searchParams;
  const wanted = str(sp.model);
  const mode: GatewayMode = sp.mode === "train" ? "train" : sp.mode === "check" || wanted ? "check" : null;
  const uploaded = sp.uploaded === "new" || sp.uploaded === "existing" ? sp.uploaded : undefined;
  const [runLineage, models, flows, checks, device, datasets, robots, taskList, features, estimates, shelfStatus] = await Promise.all([
    loadRunLineage(),
    api.GET("/api/models").catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/test-flows").catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/checks", { params: { query: { limit: 100 } } }).catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/device", {}).catch(() => ({ data: undefined, error: offline })),
    // Cả đầu cổng cũng cần dataset: ô mô tả bằng lời so câu gõ với tên dataset.
    mode !== "check"
      ? api.GET("/api/datasets", { params: { query: { include_old: false } } }).catch(() => ({ data: undefined, error: offline }))
      : Promise.resolve({ data: undefined, error: undefined }),
    api.GET("/api/robots", {}).catch(() => ({ data: undefined })),
    api.GET("/api/tasks", {}).catch(() => ({ data: undefined })),
    api.GET("/api/features", {}).catch(() => ({ data: undefined })),
    // Ô ước lượng thời gian GPU của form (số đo các lần chạy trước); không có thì form vẫn chạy, chỉ không ước lượng.
    api.GET("/api/estimates", {}).catch(() => ({ data: undefined })),
    api.GET("/api/shelf/status").catch(() => ({ data: undefined })),
  ]);
  // Màn đầu (chưa chọn việc): "Việc cần bạn" của người đang xem.
  const [inboxRes, evalsRes] = mode
    ? [null, null]
    : await Promise.all([
        api.GET("/api/inbox", { params: { query: { limit: 5 } } }).catch(() => ({ data: undefined })),
        // Chỉ số liệu của checkpoint do người xem hoặc nhóm của người xem chạy.
        api.GET("/api/evals", { params: { query: { mine: true } } }).catch(() => ({ data: undefined })),
      ]);
  const inbox = inboxRes?.data ?? null;
  // Kết quả theo bài thử: tác vụ có lượt đánh giá của người xem / nhóm, checkpoint tốt nhất của mỗi tác vụ.
  const taskResults = mode
    ? []
    : bestByTask(
        (taskList.data ?? []).map((t) => ({ id: t.id, name: t.name ?? t.id })),
        evalsRes?.data ?? [],
      );
  const demo = features.data?.demo ?? false;
  const limits = demoLimits(features.data);
  // Tên tác vụ dễ hiểu lấy từ registry (một chỗ sửa chữ), dùng cho cả hai nhánh.
  const tasks: Record<string, TaskInfo> = {};
  for (const t of taskList.data ?? [])
    tasks[t.id] = {
      name: t.name ?? t.id,
      description: t.description,
      robot_id: t.robot_id,
      status: t.status,
      can_generate: t.id in FLOW_TASK_LABEL, // tác vụ có script chuyên gia sinh dataset (spec 005)
    };
  const isLab = (device.data?.instance_role ?? "lab") === "lab";

  // Tác vụ shop: chỉ model học cả bốn món (dataset gộp) kiểm được ở đây; model từng món chạy qua coordinator ở lab.
  const options: ModelOption[] = [];
  for (const m of models.data ?? []) {
    const task = taskForDataset(m.dataset_id);
    if (!task || (task === "dual_orca_shop" && !isSharedShopDataset(m.dataset_id))) continue;
    options.push({ id: m.id, task, taskLabel: tasks[task]?.name ?? FLOW_TASK_LABEL[task as FlowTask] });
  }
  options.sort((a, b) => a.task.localeCompare(b.task) || b.id.localeCompare(a.id));
  const wantedListed = wanted ? options.some((o) => o.id === wanted) : false;
  // Bộ chọn checkpoint của form kiểm tra: đúng các checkpoint kiểm được ở trên, gom theo lượt huấn luyện.
  const checkable = new Set(options.map((o) => o.id));
  const checkCheckpoints: CheckpointOption[] = (models.data ?? [])
    .filter((m) => checkable.has(m.id))
    .map((m) => ({
      id: m.id,
      model_type: m.model_type as CheckpointOption["model_type"],
      dataset_id: m.dataset_id,
      robot_id: m.robot_id,
      run_id: m.run_id,
      checkpoint: m.checkpoint,
      val_loss: m.val_loss,
      name: m.name,
    }));
  const recent = (checks.data ?? []).slice(0, 8);
  // Huấn luyện: chỉ robot "active" (xem `offeredRobots`); gợi ý cũng chỉ dataset / checkpoint của các robot đó.
  const offered = offeredRobots(robots.data ?? []);
  const offeredIds = offered.length ? new Set(offered.map((r) => r.id)) : null;
  // Kết luận lần kiểm gần nhất của mỗi checkpoint (lần kiểm mới nhất trước), cho bộ chọn checkpoint của form huấn luyện.
  const latestVerdicts: Record<string, string> = {};
  for (const c of checks.data ?? []) latestVerdicts[c.model_id] ??= c.status;

  // Từ vựng của ô mô tả bằng lời (lib/promptMatch): tên dataset, checkpoint, quy trình kiểm, tác vụ của lab.
  const vocab: Vocab = {
    datasets: (datasets.data ?? [])
      .filter((d) => d.split !== "validation" && (!offeredIds || (d.robot_id != null && offeredIds.has(d.robot_id))))
      .map((d) => ({ id: d.id, task_id: d.task_id, episodes: d.episodes })),
    checkpoints: checkpointOptions(models.data ?? []),
    checkable: options.map((o) => o.id),
    flows: (flows.data ?? []).map((f) => ({ id: f.id, name: f.name })),
    tasks,
  };

  const copilotForms = buildCopilotForms({
    models: models.data,
    checks: checks.data,
    device: device.data,
    datasets: datasets.data,
    robots: robots.data,
    tasks: taskList.data,
    features: features.data,
    estimates: estimates.data,
    shelfStatus: shelfStatus.data,
    runLineage,
  });

  return (
    <section className={mode ? "mx-auto max-w-3xl" : "mx-auto max-w-6xl"}>
      <GatewayIntro
        mode={mode}
        vocab={vocab}
        copilotForms={copilotForms}
        inbox={inbox}
        taskResults={taskResults}
      />

      {mode === "check" ? (
        <div className="animate-in duration-300 fade-in slide-in-from-bottom-3">
          {wanted && uploaded ? (
            <Notice tone={wantedListed ? "info" : "warn"}>
              {uploaded === "new" ? "Lab đã nhận" : "Lab đã có sẵn đúng bản này của"} checkpoint{" "}
              <Link href={modelHref(wanted)} className="font-mono">
                {wanted}
              </Link>
              {wantedListed
                ? ": đã chọn sẵn bên dưới, chọn quy trình rồi bấm Kiểm tra."
                : ": nhưng chưa kiểm được ở đây (cổng vào chỉ nhận checkpoint có dataset và tác vụ lab biết). Xem trang checkpoint để biết thiếu gì."}
            </Notice>
          ) : null}

          <Suggestions
            items={checkSuggestions(
              options.map((o) => o.id),
              models.data ?? [],
              checks.data ?? [],
              flows.data ?? [],
            )}
          />

          {models.error || flows.error || !flows.data ? (
            <Notice tone="error">{errorMessage(models.error ?? flows.error)}</Notice>
          ) : options.length === 0 ? (
            <Notice>
              Chưa có checkpoint kiểm được. <Link href="/?mode=train">Huấn luyện một model</Link> trước, hoặc đưa checkpoint
              từ máy khác lên bên dưới.
            </Notice>
          ) : (
            <GatewayForm
              key={`${wantedListed ? wanted : "default"}|${str(sp.flow) ?? ""}`}
              models={options}
              checkpoints={checkCheckpoints}
              robotNames={Object.fromEntries((robots.data ?? []).map((r) => [r.id, r.name ?? r.id]))}
              verdicts={latestVerdicts}
              testFlows={flows.data}
              limits={limits}
              estimates={estimates.data}
              initialModel={wantedListed ? wanted : undefined}
              initialFlow={str(sp.flow)}
            />
          )}

          <p className="mt-4 text-sm text-pretty text-muted-foreground">
            Checkpoint train ở máy khác? Đẩy thư mục <span className="font-mono text-xs">pretrained_model/</span> lên một kho
            Hugging Face, gắn token Hugging Face của bạn ở <Link href="/settings">Cài đặt</Link>, rồi{" "}
            <Link href="/workflow?view=static&import=1">nhập ở bước Sẵn sàng đánh giá</Link>.
            {isLab ? null : " Máy này là máy local, không có Jetson: kiểm trên thiết bị cần lab server."}
          </p>
        </div>
      ) : null}

      {mode === "train" ? (
        <div className="animate-in duration-300 fade-in slide-in-from-bottom-3">
          <Suggestions
            items={trainSuggestions(
              datasetOptions(datasets.data ?? []).filter((d) => !offeredIds || (d.robot != null && offeredIds.has(d.robot))),
              (models.data ?? []).filter((m) => !offeredIds || (m.robot_id != null && offeredIds.has(m.robot_id))),
              checks.data ?? [],
            )}
          />
          {datasets.error ? (
            <Notice tone="error">{errorMessage(datasets.error)}</Notice>
          ) : !datasets.data || datasets.data.length === 0 ? (
            <Notice>
              Chưa có dataset đang dùng. Thêm dataset ở <Link href="/datasets">Bộ dữ liệu</Link> trước.
            </Notice>
          ) : (
            <div className="rounded-2xl border bg-card p-5 shadow-sm md:p-7">
              <GatewayTrainForm
                key={`${str(sp.dataset) ?? ""}|${str(sp.init) ?? ""}|${str(sp.type) ?? ""}|${str(sp.steps) ?? ""}`}
                robots={offered}
                datasets={datasetOptions(datasets.data)}
                checkpoints={checkpointOptions(models.data ?? [], runLineage)}
                initialInit={str(sp.init)}
                initialDataset={str(sp.dataset)}
                initialModelType={str(sp.type)}
                initialSteps={Number(str(sp.steps)) || undefined}
                verdicts={latestVerdicts}
                tasks={tasks}
                demo={demo}
                limits={limits}
                estimates={estimates.data}
                canGenerate={device.data?.can_generate ?? true}
              />
            </div>
          )}
        </div>
      ) : null}

      {mode === "check" ? (
        <>
          <h2 className="mt-10 mb-3 text-sm font-semibold text-muted-foreground">Lần kiểm gần đây</h2>
          {checks.error ? (
            <Notice tone="error">{errorMessage(checks.error)}</Notice>
          ) : recent.length === 0 ? (
            <Notice>Chưa có lần kiểm nào.</Notice>
          ) : (
            <ul className="grid gap-2">
              {recent.map((c) => {
                const v = VERDICT[c.status] ?? VERDICT.running;
                return (
                  <li key={c.id}>
                    <Link
                      href={checkHref(c.id)}
                      className="gt-edge flex flex-wrap items-center gap-x-4 gap-y-1 rounded-xl border bg-card px-4 py-3 text-sm hover:bg-accent/50 hover:no-underline"
                    >
                      <span className="min-w-0 flex-1 truncate font-mono text-foreground">{c.model_id}</span>
                      <Tag tone={v.tone}>{v.label}</Tag>
                      <span className="text-muted-foreground">
                        {c.test_flow_name} · {formatDateTime(c.created)}
                      </span>
                    </Link>
                  </li>
                );
              })}
            </ul>
          )}
        </>
      ) : null}
    </section>
  );
}

/** Gợi ý điền sẵn form bên dưới; không có gì để gợi ý thì không hiện. */
function Suggestions({ items }: { items: Suggestion[] }) {
  if (items.length === 0) return null;
  return (
    <div className="mb-4">
      <p className="mb-2 text-sm font-medium text-muted-foreground">Gợi ý</p>
      <ul className="grid gap-2 sm:grid-cols-[repeat(auto-fit,minmax(14rem,1fr))]">
        {items.map((s) => (
          <li key={s.key} className="min-w-0">
            <Link
              href={s.href}
              scroll={false}
              className="gt-edge group flex h-full items-start gap-2 rounded-xl border bg-card px-3.5 py-2.5 text-sm text-foreground hover:bg-accent/40 hover:no-underline"
            >
              <span className="min-w-0 flex-1" title={s.title}>
                <b className="block truncate font-medium">{s.title}</b>
                <span className="block text-xs text-muted-foreground">{s.why}</span>
              </span>
              <ArrowRight
                className="mt-0.5 size-4 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-0.5"
                aria-hidden
              />
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
