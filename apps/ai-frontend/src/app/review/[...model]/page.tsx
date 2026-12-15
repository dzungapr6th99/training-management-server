import { cookies } from "next/headers";
import Link from "next/link";
import { notFound } from "next/navigation";

import { Notice, PageHeader, Tag } from "@/components/app";
import { Section, stepTag } from "@/components/EvidenceSection";
import { Gate2Table } from "@/components/Gate2Table";
import { EvalDataNotice } from "@/components/EvalDataNotice";
import { EvalRunList, SplitTable } from "@/components/SplitTable";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { buildProgress, loadEvalData, type StepInfo } from "@/lib/evalProgress";
import { formatDateTime, formatNumber } from "@/lib/format";
import { checkStatus, decisionLabel, gate1Look, gate1Status } from "@/lib/review";
import { parseRole, ROLE_COOKIE } from "@/lib/role";
import { cn } from "@/lib/utils";

import { DecisionForm } from "./DecisionForm";

/**
 * Trang duyệt một checkpoint. Bằng chứng đi theo thứ tự chuỗi kiểm tra ở cột trái; cột phải dính khi cuộn, có
 * bảng tóm tắt bằng chứng ngay trên form quyết định để người duyệt không phải nhớ khi kéo xuống. Kiểm tra tĩnh hiện
 * kiểm tra lỗi / cảnh báo trước, kiểm tra đạt gập lại. Đánh giá trong sim đặt train cạnh unseen để thấy chênh lệch.
 * Form quyết định và luật chặn dùng nguyên `DecisionForm` của app chính (backend vẫn là nơi chặn thật).
 */
export const dynamic = "force-dynamic";

const offline = { detail: "Không kết nối được backend: kiểm tra BACKEND_URL và backend đang chạy" };
const ORDER: Record<string, number> = { fail: 0, warn: 1, skip: 2, pass: 3 };
/** Mục bằng chứng trên trang ứng với từng bước của `ApprovalEvidence.stages`, để lý do chặn nhảy thẳng tới đó. */
const ANCHOR: Record<string, string> = { static: "gate1", noise_dev: "noise", jetson: "jetson", final: "final" };

/** Kết luận ngắn cho tag trong bảng tóm tắt cột phải (cột hẹp): "Không đạt" thay cho câu đầy đủ, câu đó đã ở banner.
 *  Chỉ cắt ở ": " (hai chấm + khoảng trắng) để giờ "12:30" hay tỉ lệ "k:n" không bị cắt. */
function shortLabel(text: string) {
  return text.split(" · ")[0].split(": ")[0];
}

export default async function ReviewDetailPage({ params }: { params: Promise<{ model: string[] }> }) {
  const { model } = await params;
  const modelId = model.map(decodeURIComponent).join("/");
  const role = parseRole((await cookies()).get(ROLE_COOKIE)?.value);

  const [gate1, history, evals, gate2, evalData, evidence] = await Promise.all([
    api
      .GET("/api/gate1", { params: { query: { model_id: modelId } } })
      .catch(() => ({ data: undefined, error: offline, response: undefined })),
    api
      .GET("/api/reviews/decisions", { params: { query: { model_id: modelId } } })
      .catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/evals", { params: { query: { model: modelId } } }).catch(() => ({ data: undefined, error: offline })),
    api.GET("/api/gate2", { params: { query: { model_id: modelId } } }).catch(() => ({ data: undefined, error: offline })),
    loadEvalData(),
    api
      .GET("/api/reviews/evidence", { params: { query: { model_id: modelId } } })
      .catch(() => ({ data: undefined, error: offline })),
  ]);
  if (gate1.response?.status === 404) notFound();

  const crumbs = [{ label: "Duyệt", href: "/review" }, { label: modelId }];
  if (gate1.error || !gate1.data) {
    return (
      <section>
        <PageHeader title={modelId} crumbs={crumbs} />
        <Notice tone="error">{errorMessage(gate1.error)}</Notice>
      </section>
    );
  }
  const result = gate1.data;
  const decisions = history.data ?? [];
  const latest = decisions.reduce<(typeof decisions)[number] | undefined>((a, d) => (!a || d.id > a.id ? d : a), undefined);
  const progress = buildProgress(evalData).get(modelId);
  const step = (key: StepInfo["key"]) => progress?.steps.find((s) => s.key === key) ?? null;
  const g1 = gate1Look(result.passed, result.checks);
  const checks = [...result.checks].sort((a, b) => (ORDER[a.status] ?? 9) - (ORDER[b.status] ?? 9));
  const open = checks.filter((c) => c.status !== "pass");
  const passed = checks.filter((c) => c.status === "pass");
  // Static Check có chặn Đồng ý không: lấy theo backend (`stages[].blocks`), thiếu thì theo kết quả kiểm tra tĩnh.
  const staticBlocks = evidence.data?.stages?.find((s) => s.key === "static")?.blocks ?? !result.passed;
  const stepSummary = progress ? (
    <dl className="mb-4 grid gap-1.5 rounded-xl border bg-card p-4 text-sm shadow-xs">
      {progress.steps
        .filter((s) => s.key !== "review")
        .map((s) => (
          <div key={s.key} className="flex items-center justify-between gap-3">
            <dt className="text-muted-foreground">{s.label}</dt>
            <dd className="m-0 min-w-0 text-right">
              <Link href={s.href} className="hover:no-underline" title={s.text}>
                <Tag tone={s.state === "todo" ? "neutral" : s.tone}>{shortLabel(s.text)}</Tag>
              </Link>
            </dd>
          </div>
        ))}
    </dl>
  ) : null;

  return (
    <section>
      <PageHeader
        title={modelId}
        subtitle={`Robot ${result.robot_id ?? "—"} · dataset ${result.dataset_id ?? "—"}${progress?.task ? ` · ${progress.task}` : ""}`}
        crumbs={crumbs}
      />
      <Verdict evidence={evidence.data} latest={latest} jetsonRun={gate2.data?.[0]} />
      {/* Màn hẹp: cột Quyết định rơi xuống cuối trang, nên tóm tắt các bước và lối tắt tới form đưa lên đây. */}
      <div className="mt-4 lg:hidden">
        {stepSummary}
        <a href="#decision" className="text-sm">
          Tới phần Quyết định ↓
        </a>
      </div>

      <div className="mt-6 grid gap-8 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="min-w-0">
          <Section id="gate1" title="1. Static Check" tag={{ tone: g1.tone, label: g1.label }} meta={`Chạy lúc ${formatDateTime(result.ran_at)} · ${result.checker}`}>
            {open.length === 0 ? (
              <p className="text-sm text-muted-foreground">Mọi kiểm tra đều đạt.</p>
            ) : (
              <>
                <p className={cn("mt-0 mb-2 text-sm font-medium", staticBlocks ? "text-danger" : "text-muted-foreground")}>
                  {staticBlocks ? "Đang chặn Đồng ý" : "Không chặn duyệt, nên kiểm trước khi lên robot"}
                </p>
                <ul className="divide-y rounded-xl border bg-card shadow-xs">
                  {open.map((c) => (
                    <CheckRow key={c.name} check={c} />
                  ))}
                </ul>
              </>
            )}
            {passed.length > 0 ? (
              <details className="group mt-3 rounded-xl border bg-card shadow-xs">
                <summary className="cursor-pointer list-none px-4 py-2.5 text-sm font-medium text-muted-foreground select-none hover:text-foreground">
                  <span className="mr-1.5 inline-block transition-transform group-open:rotate-90">›</span>
                  {passed.length} kiểm tra đạt
                </summary>
                <ul className="divide-y border-t">
                  {passed.map((c) => (
                    <CheckRow key={c.name} check={c} />
                  ))}
                </ul>
              </details>
            ) : null}
          </Section>

          <Section id="noise" title="2. Noise Check" tag={stepTag(step("noise_dev"))} meta="Success trong sim dưới nhiễu (bộ thử dev), không phải success ngoài robot thật.">
            <StepLine step={step("noise_dev")} empty="Checkpoint chưa chạy Noise Check." />
            {(evals.data ?? []).length > 0 ? (
              <details className="group mt-3 rounded-xl border bg-card shadow-xs">
                <summary className="cursor-pointer list-none px-4 py-2.5 text-sm font-medium text-muted-foreground select-none hover:text-foreground">
                  <span className="mr-1.5 inline-block transition-transform group-open:rotate-90">›</span>
                  Các lượt chạy trong sim ({(evals.data ?? []).length})
                </summary>
                <div className="border-t p-3">
                  <SplitTable rows={evals.data ?? []} />
                  <div className="mt-3">
                    <EvalRunList rows={evals.data ?? []} />
                  </div>
                </div>
              </details>
            ) : null}
          </Section>

          <Section id="jetson" title="3. Jetson Check" tag={stepTag(step("jetson"))} meta="Model chạy trên Jetson đúng như khi triển khai; sim vẫn chạy trên máy chủ.">
            {gate2.error ? (
              <Notice tone="error">{errorMessage(gate2.error)}</Notice>
            ) : (gate2.data ?? []).length > 0 ? (
              <Gate2Table runs={gate2.data ?? []} showModel={false} countFirst />
            ) : (
              <StepLine step={step("jetson")} empty="Chưa chạy trên Jetson cho checkpoint này." />
            )}
          </Section>

          <Section id="final" title="4. Final Test" tag={stepTag(step("final"))} meta="Bộ cảnh khoá, chạy một lần sau khi chọn checkpoint.">
            <StepLine step={step("final")} empty="Checkpoint chưa chạy Final Test." />
          </Section>
        </div>

        <aside className="min-w-0 lg:sticky lg:top-20 lg:max-h-[calc(100vh-6rem)] lg:self-start lg:overflow-y-auto lg:pr-1">
          <h2 id="decision" className="mt-0">
            Quyết định
          </h2>
          <EvalDataNotice error={evalData.error} />
          <div className="hidden lg:block">{stepSummary}</div>
          <DecisionForm
            modelId={modelId}
            role={role}
            gate1={gate1Status(result.passed, result.checks)}
            gate2Failed={gate2.data?.[0]?.verdict === "fail"}
            evidence={evidence.data}
            current={latest}
          />

          <h2>Lịch sử</h2>
          {history.error ? (
            <Notice tone="error">{errorMessage(history.error)}</Notice>
          ) : decisions.length === 0 ? (
            <p className="text-sm text-muted-foreground">Chưa có quyết định nào.</p>
          ) : (
            <ol className="grid gap-3 border-l pl-4">
              {decisions.map((d) => {
                const label = decisionLabel(d.decision);
                return (
                  <li key={d.id} className="text-sm">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Tag tone={label.tone}>{label.label}</Tag>
                      <span className="text-xs text-muted-foreground">
                        {d.reviewer} · {formatDateTime(d.at)}
                      </span>
                    </div>
                    <div className="mt-1 text-xs text-muted-foreground">
                      Lúc quyết, kiểm tra tĩnh {d.gate1_passed ? "không có kiểm tra lỗi" : "có kiểm tra lỗi"}
                    </div>
                    {d.reason ? <p className="mt-1 text-sm">{d.reason}</p> : null}
                  </li>
                );
              })}
            </ol>
          )}
        </aside>
      </div>
    </section>
  );
}

/** Lý do dài hơn chừng này ký tự thì gập lại còn 3 dòng. */
const LONG_REASON = 200;

function CheckRow({
  check,
}: {
  check: { name: string; label: string; status: string; reason: string; next_step?: string | null };
}) {
  const s = checkStatus(check.status);
  return (
    <li className="grid gap-1.5 px-4 py-3 sm:grid-cols-[minmax(10rem,14rem)_minmax(0,1fr)] sm:gap-x-6">
      <div className="min-w-0">
        <div className="text-sm font-medium">{check.label}</div>
        <div className="mono muted-inline break-all">{check.name}</div>
        <Tag tone={s.tone} className="mt-1.5">
          {s.label}
        </Tag>
      </div>
      <div className="min-w-0 text-sm">
        {check.reason.length > LONG_REASON ? (
          // Lý do dài (dải số khớp, tên cột): hiện 3 dòng đầu, bấm để mở hết.
          <details className="group/reason">
            <summary className="cursor-pointer list-none">
              <span className="line-clamp-3 text-pretty tabular-nums group-open/reason:line-clamp-none">{check.reason}</span>
              <span className="mt-0.5 inline-block text-xs text-muted-foreground underline underline-offset-4 group-open/reason:hidden">
                Xem thêm
              </span>
              <span className="mt-0.5 hidden text-xs text-muted-foreground underline underline-offset-4 group-open/reason:inline-block">
                Thu gọn
              </span>
            </summary>
          </details>
        ) : (
          <p className="m-0 text-pretty tabular-nums">{check.reason}</p>
        )}
        {check.next_step ? (
          <p className={cn("mt-1.5 mb-0 text-sm text-pretty", check.status === "pass" ? "text-muted-foreground" : "")}>
            <span className="font-medium">Nên làm: </span>
            {check.next_step}
          </p>
        ) : null}
      </div>
    </li>
  );
}

function StepLine({ step, empty }: { step: StepInfo | null; empty: string }) {
  if (!step || step.state === "todo") return <p className="text-sm text-muted-foreground">{empty}</p>;
  if (step.state === "skip") return <p className="text-sm text-muted-foreground">Không áp dụng: {step.title}</p>;
  return (
    <p className="text-sm">
      {step.text}
      {step.title ? <span className="text-muted-foreground"> · {step.title}</span> : null}
      {" · "}
      <Link href={step.href}>Xem chi tiết</Link>
    </p>
  );
}

/**
 * Kết luận ở đầu trang. Có quyết định rồi thì quyết định mới nhất đứng trước, bằng chứng hiện tại là dòng phụ. Lý do
 * chặn lấy nguyên `stages[].blocks` / `blockers` của backend (cùng luật với nút Đồng ý), mỗi dòng nhảy tới mục bằng chứng;
 * Jetson không đạt thì kèm luôn số chính của lượt mới nhất.
 */
function Verdict({
  evidence,
  latest,
  jetsonRun,
}: {
  evidence?: Schema<"ApprovalEvidence">;
  latest?: Schema<"ReviewDecision">;
  jetsonRun?: { device: string; k: number; n: number; verdict: string; hand_dist_median_m?: number | null };
}) {
  if (!evidence && !latest) return null;
  const blocking = (evidence?.stages ?? []).filter((s) => s.blocks);
  const reasons = blocking.length ? (
    <ul className="mt-1 mb-0 grid gap-0.5 pl-4">
      {blocking.map((s) => (
        <li key={s.key} className="list-disc">
          <a href={`#${ANCHOR[s.key] ?? "gate1"}`}>
            {s.label}: {s.summary}
          </a>
          {s.key === "jetson" && jetsonRun?.verdict === "fail" ? (
            <span className="text-muted-foreground">
              {" "}
              · {jetsonRun.device}: {jetsonRun.k}/{jetsonRun.n}
              {jetsonRun.hand_dist_median_m != null
                ? `, tay dừng cách vật ${formatNumber(jetsonRun.hand_dist_median_m * 100)} cm`
                : ""}
            </span>
          ) : null}
        </li>
      ))}
    </ul>
  ) : (
    <ul className="mt-1 mb-0 grid gap-0.5 pl-4">
      {(evidence?.blockers ?? []).map((b) => (
        <li key={b} className="list-disc">
          {b}
        </li>
      ))}
    </ul>
  );

  if (latest) {
    const label = decisionLabel(latest.decision);
    return (
      <Notice tone={latest.decision === "approve" ? "info" : latest.decision === "reject" ? "error" : "warn"}>
        <span className="font-medium">Quyết định hiện tại: {label.label}</span>
        <span className="text-muted-foreground"> · {formatDateTime(latest.at)}</span>
        {latest.reason ? <p className="mt-1 mb-0 line-clamp-2">Lý do: {latest.reason}</p> : null}
        {evidence ? (
          <div className="mt-1.5 text-muted-foreground">
            Bằng chứng hiện tại:{" "}
            {evidence.can_approve ? "đủ để Đồng ý." : <>chưa Đồng ý được{reasons}</>}
          </div>
        ) : null}
      </Notice>
    );
  }
  if (evidence?.can_approve) {
    return (
      <Notice tone="info">
        <span className="font-medium">Đủ bằng chứng để Đồng ý.</span> Các bước bắt buộc đều đạt; quyết định cuối vẫn là
        của người duyệt.
      </Notice>
    );
  }
  return (
    <Notice tone="warn">
      <span className="font-medium">Chưa Đồng ý được.</span>
      {reasons}
    </Notice>
  );
}
