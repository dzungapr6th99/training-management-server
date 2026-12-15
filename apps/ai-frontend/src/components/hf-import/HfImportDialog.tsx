"use client";

import {
  ArrowLeft,
  ArrowRight,
  Bot,
  Check,
  CircleCheck,
  CircleHelp,
  Copy,
  ExternalLink,
  Database,
  Link2Off,
  ListChecks,
  Loader,
  Lock,
  Minus,
  OctagonX,
  Package,
  Shuffle,
  TriangleAlert,
  X,
} from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { Button, Tag, type TagTone } from "@/components/app";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Combobox } from "@/components/Combobox";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { HF_SAMPLES, hfUrl } from "@/lib/hfSamples";
import { canAddTask, useIdentity } from "@/lib/identity";
import { cn } from "@/lib/utils";

type Kind = Schema<"ImportInspectRequest">["kind"];
type TokenStatus = Schema<"HfTokenStatus">;
type Preview = Schema<"ImportPreview">;
type Check = Schema<"ImportCheck">;
type Result = Check["result"];
export type ImportTask = { id: string; name: string; robot_id?: string | null };

const KIND: Record<Kind, { noun: string; file: string; icon: typeof Bot; adminOnly: boolean }> = {
  robot: { noun: "robot", file: "embodiment.yaml", icon: Bot, adminOnly: true },
  scenario: { noun: "kịch bản", file: "manifest.json", icon: Shuffle, adminOnly: true },
  dataset: { noun: "dataset", file: "meta/info.json", icon: Database, adminOnly: false },
  checkpoint: { noun: "checkpoint", file: "config.json", icon: Package, adminOnly: false },
};
const WORD: Record<Result, string> = { pass: "Khớp", warn: "Cảnh báo", fail: "Chặn", none: "Chưa kiểm" };
const TONE: Record<Result, TagTone> = { pass: "pass", warn: "warn", fail: "fail", none: "neutral" };
const ICON: Record<Result, typeof Check> = { pass: Check, warn: TriangleAlert, fail: X, none: Minus };
const RING: Record<Result, string> = {
  pass: "bg-success-soft text-success ring-success/20",
  warn: "bg-warning-soft text-warning ring-warning/25",
  fail: "bg-danger-soft text-danger ring-danger/20",
  none: "bg-muted text-muted-foreground ring-border",
};

function counts(checks: Check[]): string {
  const n = (r: Result) => checks.filter((c) => c.result === r).length;
  return (["fail", "warn", "pass"] as const)
    .filter((r) => n(r))
    .map((r) => `${n(r)} ${WORD[r].toLowerCase()}`)
    .join(" · ");
}

/** Hai bước: 1 trạng thái, 2 vạch nối; bước đã qua có dấu ✓. */
function Steps({ step }: { step: 1 | 2 }) {
  return (
    <ol className="m-0 mt-3 flex list-none items-center gap-2 p-0 text-xs">
      {(["Chọn kho", "Kiểm tra và nhập"] as const).map((label, i) => {
        const on = step === i + 1;
        const done = step === 2 && i === 0;
        return (
          <li key={label} className="flex items-center gap-2">
            {i ? <span aria-hidden className="h-px w-6 bg-border" /> : null}
            <span className={cn("inline-flex items-center gap-1.5", on ? "font-medium text-foreground" : "text-muted-foreground")}>
              <span
                className={cn(
                  "grid size-5 place-items-center rounded-full font-mono text-xs",
                  on ? "bg-primary text-primary-foreground" : done ? "bg-success-soft text-success" : "bg-muted",
                )}
              >
                {done ? <Check className="size-3" aria-hidden /> : i + 1}
              </span>
              {label}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

/**
 * Hướng dẫn sau nút (?) ở đầu modal: dữ liệu lên lab chỉ qua Hugging Face (ba bước, kèm trạng thái token và Cài đặt),
 * bố cục kho cần có, và kho mẫu. Giữ bước 1 gọn: chỉ ô kho và nhánh.
 */
function HelpPanel({
  kind,
  noun,
  token,
  onUse,
}: {
  kind: Kind;
  noun: string;
  token: TokenStatus | null | undefined;
  onUse: (repo: string) => void;
}) {
  const own = token?.source === "user";
  return (
    <section id="hf-import-help" className="grid gap-3 rounded-xl border border-primary/20 bg-primary/5 p-4 text-sm">
      <ol className="m-0 grid list-decimal gap-1 pl-5 text-pretty text-muted-foreground marker:text-foreground">
        <li>Đẩy {noun} lên một kho Hugging Face của bạn (public hoặc private).</li>
        <li>
          {own ? (
            <>Token Hugging Face của bạn{token?.last4 ? ` (…${token.last4})` : ""} đã gắn: nhập được cả kho private.</>
          ) : (
            <>
              Gắn token Hugging Face của bạn ở{" "}
              {token?.locked ? "Cài đặt" : <Link href="/settings">Cài đặt</Link>}
              {token?.source === "app" ? " (đang dùng token chung của app: chỉ đọc được kho public)" : ""}.
              {token?.locked ? ` ${token.locked_reason ?? "Tài khoản này không đặt được token riêng."}` : ""}
            </>
          )}
        </li>
        <li>Dán tên kho rồi bấm Tiếp. Nhánh được đổi ngay thành commit, lần nhập dùng đúng commit đó.</li>
      </ol>
      <p className="m-0 text-pretty text-muted-foreground">
        {kind === "checkpoint" ? (
          <>
            Gốc kho là các file trong <span className="font-mono text-xs">pretrained_model/</span>:{" "}
            <span className="font-mono text-xs">config.json</span>, <span className="font-mono text-xs">model.safetensors</span>,
            nên có <span className="font-mono text-xs">train_config.json</span> để app biết dataset đã train.
          </>
        ) : (
          <>
            Kho cần có <span className="font-mono text-xs">{KIND[kind].file}</span> ở gốc.
          </>
        )}{" "}
        Kho ngoài tổ chức GraspTransfer cần xác nhận quyền sử dụng dữ liệu khi nhập.
      </p>
      <SampleCard kind={kind} onUse={onUse} />
    </section>
  );
}

/** Khớp: chỉ tên phép kiểm. Cảnh báo, Chưa kiểm: một dòng mô tả. Chặn: mô tả và cách sửa. */
function CheckRow({ c }: { c: Check }) {
  const Icon = ICON[c.result];
  const quiet = c.result === "pass";
  return (
    <li className={cn("flex gap-3", quiet ? "items-center py-2.5" : "py-3")}>
      <span className={cn("grid size-7 shrink-0 place-items-center rounded-full ring-1 ring-inset", RING[c.result])}>
        <Icon className="size-3.5" aria-hidden />
      </span>
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
          <b className="text-sm font-medium">{c.title}</b>
          <Tag tone={TONE[c.result]}>{WORD[c.result]}</Tag>
        </div>
        {quiet ? null : <p className="mt-1 mb-0 text-sm text-pretty text-muted-foreground">{c.detail}</p>}
        {c.fix && c.result === "fail" ? (
          <p className={cn("mt-1.5 mb-0 text-sm text-pretty", c.result === "fail" ? "text-danger" : "text-foreground")}>{c.fix}</p>
        ) : null}
      </div>
    </li>
  );
}

/**
 * Kho mẫu public theo chuẩn của lab: mở trên Hugging Face để xem bố cục, chép lệnh tải không cần đăng nhập để chuẩn hóa dữ
 * liệu của mình, hoặc điền sẵn vào ô kho để thử nhập.
 */
function SampleCard({ kind, onUse }: { kind: Kind; onUse: (repo: string) => void }) {
  const s = HF_SAMPLES[kind];
  const [copied, setCopied] = useState(false);
  return (
    <section className="grid gap-3 rounded-xl border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-x-3 gap-y-1">
        <div className="min-w-0">
          <span className="text-xs font-medium text-muted-foreground">Kho mẫu theo chuẩn · public</span>
          <b className="block text-sm font-semibold">{s.label}</b>
          <span className="block font-mono text-xs break-all text-muted-foreground">{s.repo}</span>
          <span className="block text-xs text-pretty text-muted-foreground">{s.note}</span>
        </div>
        <a
          href={hfUrl(s.repo, s.repoType)}
          target="_blank"
          rel="noreferrer"
          className="inline-flex h-9 shrink-0 items-center gap-1.5 text-sm font-medium text-primary"
        >
          Xem trên Hugging Face
          <ExternalLink className="size-4" aria-hidden />
        </a>
      </div>
      <div className="grid gap-1.5">
        <span className="text-xs text-muted-foreground">Tải về không cần đăng nhập, rồi sắp dữ liệu của bạn theo đúng bố cục:</span>
        <div className="flex min-w-0 items-start gap-2 rounded-lg bg-muted px-3 py-2">
          <code className="min-w-0 flex-1 font-mono text-xs break-all">{s.download}</code>
          <button
            type="button"
            aria-label={copied ? "Đã chép lệnh" : "Chép lệnh"}
            title={copied ? "Đã chép" : "Chép lệnh"}
            className="grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-background hover:text-foreground"
            onClick={() => {
              void navigator.clipboard?.writeText(s.download).then(() => {
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              });
            }}
          >
            {copied ? <Check className="size-4 text-success" aria-hidden /> : <Copy className="size-4" aria-hidden />}
          </button>
        </div>
      </div>
      <div>
        <Button kind="secondary" onClick={() => onUse(s.repo)}>
          Thử với kho này
        </Button>
      </div>
    </section>
  );
}

/**
 * Nhập một robot / kịch bản / dataset / checkpoint từ kho Hugging Face (spec 011, phương án B): bước 1 chỉ có kho và nhánh;
 * bước 2 mở đầu bằng kết luận (nhập được hay chưa, đếm Chặn / Cảnh báo / Khớp), rồi liên kết robot → tác vụ và từng phép
 * kiểm, Chặn đứng đầu. Robot và kịch bản: nút chỉ hiện với admin (backend vẫn chặn 403).
 * Checkpoint cũng liên kết với tác vụ (cho ra robot để kiểm chiều); dataset huấn luyện chỉ là tuỳ chọn, đọc từ train_config.json.
 */
export function HfImportDialog({
  kind,
  tasks = [],
  demoOff,
  defaultOpen = false,
  open: openProp,
  onOpenChange,
  hideTrigger = false,
  initialLink,
  onDone,
}: {
  kind: Kind;
  tasks?: ImportTask[];
  demoOff?: string | null;
  /** Mở sẵn (link `?import=1` từ chỗ trước đây là nút tải lên). */
  defaultOpen?: boolean;
  /** Điều khiển từ ngoài (form huấn luyện mở modal từ bộ chọn dataset); kèm `hideTrigger` để không vẽ nút. */
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  hideTrigger?: boolean;
  /** Tác vụ gắn sẵn ở lần kiểm đầu, vd. tác vụ vừa tạo. */
  initialLink?: string;
  /** Nhập xong: id trong app (dataset id, robot id…). */
  onDone?: (localId: string) => void;
}) {
  const isCkpt = kind === "checkpoint";
  const router = useRouter();
  const me = useIdentity();
  const meta = KIND[kind];
  const [openState, setOpenState] = useState(defaultOpen && !demoOff);
  const open = openProp ?? openState;
  const setOpen = (v: boolean) => {
    if (openProp === undefined) setOpenState(v);
    onOpenChange?.(v);
  };
  // undefined = chưa đọc, null = không đọc được (vẫn nhắc đường Hugging Face, không nói token đang ở đâu)
  const [token, setToken] = useState<TokenStatus | null | undefined>(undefined);
  useEffect(() => {
    if (!open || token !== undefined) return;
    let live = true;
    api
      .GET("/api/me/settings")
      .then((r) => live && setToken(r.data?.hf_token ?? null))
      .catch(() => live && setToken(null));
    return () => {
      live = false;
    };
  }, [open, token]);
  const [repo, setRepo] = useState("");
  const [revision, setRevision] = useState("main");
  const [preview, setPreview] = useState<Preview | null>(null);
  const [busy, setBusy] = useState<"inspect" | "import" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<Schema<"ImportRecord"> | null>(null);
  const [help, setHelp] = useState(false);
  const [consent, setConsent] = useState(false);
  // Mở từ ngoài (prop `open`): mỗi lần mở bắt đầu lại từ bước 1, như khi bấm nút.
  const [wasOpen, setWasOpen] = useState(open);
  if (open !== wasOpen) {
    setWasOpen(open);
    if (open && openProp !== undefined) {
      setPreview(null);
      setError(null);
      setDone(null);
      setBusy(null);
      setConsent(false);
    }
  }

  // Chưa biết người dùng (đang tải) thì chưa vẽ, để admin không thấy nút khóa chớp qua.
  if (meta.adminOnly && !me) return null;
  if (meta.adminOnly && !canAddTask(me)) {
    const why = `Chỉ admin nhập được ${meta.noun}: ${meta.noun} định nghĩa tác vụ (ADR-023).`;
    return (
      <span title={why} className="inline-flex">
        <Button kind="secondary" disabled aria-label={`Nhập từ Hugging Face. ${why}`}>
          <Lock className="size-4" aria-hidden />
          Nhập từ Hugging Face
        </Button>
      </span>
    );
  }

  function reset() {
    setConsent(false);
    setPreview(null);
    setError(null);
    setDone(null);
    setBusy(null);
  }

  async function inspect(linkId?: string | null) {
    setBusy("inspect");
    setError(null);
    const res = await api
      .POST("/api/imports/inspect", {
        body: { kind, repo: repo.trim(), revision: revision.trim() || "main", task_id: linkId ?? null },
      })
      .catch(() => null);
    setBusy(null);
    if (!res?.data) {
      setError(errorMessage(res?.error, "Không đọc được kho"));
      return;
    }
    setPreview(res.data);
  }

  async function runImport() {
    if (!preview) return;
    setBusy("import");
    setError(null);
    const res = await api
      .POST("/api/imports", {
        body: {
          kind,
          repo: preview.repo,
          commit: preview.commit,
          task_id: preview.linked_from === "chosen" ? preview.task_id : null,
          data_consent: consent,
        },
      })
      .catch(() => null);
    setBusy(null);
    if (!res?.data) {
      setError(errorMessage(res?.error, "Chưa nhập được"));
      return;
    }
    setDone(res.data);
    onDone?.(res.data.local_id);
    router.refresh();
  }

  const repoOk = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/.test(repo.trim());
  const step: 1 | 2 = preview ? 2 : 1;
  const checks = preview?.checks ?? [];
  const nFail = checks.filter((c) => c.result === "fail").length;
  const nWarn = checks.filter((c) => c.result === "warn").length;
  // Khung kết luận: chỉ những điểm chặn (cảnh báo không cản nhập), mỗi điểm một cụm ngắn từ backend, bỏ trùng.
  const blockers = [...new Set(checks.filter((c) => c.result === "fail").map((c) => c.short ?? c.title))];
  const Icon = meta.icon;

  return (
    <>
      {hideTrigger ? null : (
        <Button
          kind="secondary"
          disabled={!!demoOff}
          title={demoOff ?? undefined}
          onClick={() => {
            reset();
            setOpen(true);
          }}
        >
          Nhập từ Hugging Face
        </Button>
      )}
      <Dialog
        open={open}
        onOpenChange={(v) => {
          if (!busy) setOpen(v);
        }}
      >
        <DialogContent aria-describedby={undefined} className="max-w-xl grid-cols-1 grid-rows-[auto_minmax(0,1fr)_auto] gap-0 p-0">
          <div className="border-b px-5 pt-5 pb-4">
            <div className="flex items-center gap-3 pr-8">
              <span aria-hidden className="grid size-9 shrink-0 place-items-center rounded-lg border bg-muted/60 text-base">
                🤗
              </span>
              <div className="flex min-w-0 items-center gap-1">
                <DialogTitle>Nhập {meta.noun} từ Hugging Face</DialogTitle>
                <button
                  type="button"
                  aria-label="Hướng dẫn nhập từ Hugging Face"
                  aria-expanded={help}
                  aria-controls="hf-import-help"
                  title="Hướng dẫn"
                  onClick={() => setHelp((v) => !v)}
                  className={cn(
                    "grid size-8 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground",
                    help && "bg-muted text-foreground",
                  )}
                >
                  <CircleHelp className="size-4" aria-hidden />
                </button>
              </div>
            </div>
            {done ? null : <Steps step={step} />}
          </div>

          <div className="min-h-0 overflow-y-auto bg-background px-5 py-5">
            {done ? (
              <div className="flex gap-3 rounded-xl bg-success-soft p-4">
                <CircleCheck className="mt-0.5 size-5 shrink-0 text-success" aria-hidden />
                <div className="min-w-0 text-sm text-pretty">
                  <b className="block text-base font-semibold">Đã nhập {meta.noun}</b>
                  <span className="font-mono">{done.local_id}</span> từ{" "}
                  <span className="font-mono text-xs break-all">
                    {done.repo}@{done.commit.slice(0, 7)}
                  </span>
                  {done.task_id ? <span className="block text-muted-foreground">Thuộc tác vụ {done.task_id}.</span> : null}
                </div>
              </div>
            ) : step === 1 ? (
              <form
                id="hf-import-repo"
                className="grid gap-4"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (repoOk && !busy) void inspect(initialLink);
                }}
              >
                {help ? (
                  <HelpPanel
                    kind={kind}
                    noun={meta.noun}
                    token={token}
                    onUse={(r) => {
                      setRepo(r);
                      setHelp(false);
                    }}
                  />
                ) : null}
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1fr)_9rem]">
                  <label className="grid gap-1.5">
                    <span className="text-sm font-medium">Kho Hugging Face</span>
                    <Input
                      autoFocus
                      value={repo}
                      onChange={(e) => setRepo(e.target.value)}
                      placeholder="tổ-chức/tên-kho"
                      className="h-10 bg-card font-mono"
                    />
                  </label>
                  <label className="grid gap-1.5">
                    <span className="text-sm font-medium">Nhánh hoặc commit</span>
                    <Input
                      value={revision}
                      onChange={(e) => setRevision(e.target.value)}
                      placeholder="main"
                      className="h-10 bg-card font-mono"
                    />
                  </label>
                </div>
                {busy === "inspect" ? (
                  <p className="m-0 flex items-center gap-2 text-sm text-muted-foreground">
                    <Loader className="size-4 animate-spin" aria-hidden />
                    Đang đọc {meta.file}…
                  </p>
                ) : error ? (
                  <div className="flex gap-3 rounded-xl bg-danger-soft p-4 text-sm">
                    <Lock className="mt-0.5 size-4 shrink-0 text-danger" aria-hidden />
                    <div className="min-w-0 text-pretty">
                      <b className="font-medium">Không đọc được kho</b>
                      <p className="mt-1 mb-0 text-muted-foreground">{error}</p>
                      {/token|private/i.test(error) ? (
                        <Link href="/settings" className="mt-2 inline-flex h-9 items-center gap-1.5 font-medium text-primary">
                          Mở Cài đặt
                          <ArrowRight className="size-4" aria-hidden />
                        </Link>
                      ) : null}
                    </div>
                  </div>
                ) : help ? null : (
                  <p className="m-0 text-sm text-muted-foreground">
                    Chưa có kho?{" "}
                    <button
                      type="button"
                      className="font-medium text-primary hover:underline"
                      onClick={() => setRepo(HF_SAMPLES[kind].repo)}
                    >
                      Thử kho mẫu
                    </button>{" "}
                    hoặc bấm <CircleHelp className="inline size-3.5 align-[-2px]" aria-label="nút hướng dẫn" /> để xem cách
                    đưa dữ liệu lên.
                  </p>
                )}
              </form>
            ) : preview ? (
              <div className="grid grid-cols-1 gap-5">
                {/* Hai dòng: tên (cắt nếu dài, đủ ở title) + Đổi kho, rồi kho@commit. Một dòng flex-wrap thì tên dài ép
                    kho@commit thành cột chữ dọc. */}
                <div className="flex items-start gap-3 rounded-xl border bg-card px-3.5 py-2">
                  <Icon className="mt-1 size-4 shrink-0 text-muted-foreground" aria-hidden />
                  <div className="min-w-0 flex-1">
                    <b className="block truncate font-mono text-sm font-semibold" title={preview.title}>
                      {preview.title}
                    </b>
                    <span className="block font-mono text-xs break-all text-muted-foreground">
                      {preview.repo}@{preview.commit.slice(0, 7)}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="inline-flex h-9 shrink-0 items-center text-sm font-medium text-primary"
                    onClick={reset}
                  >
                    Đổi kho
                  </button>
                </div>

                {preview.can_import ? (
                  <div className="flex gap-3 rounded-xl bg-success-soft p-4">
                    <CircleCheck className="mt-0.5 size-5 shrink-0 text-success" aria-hidden />
                    <div className="min-w-0 text-pretty">
                      <b className="block text-base font-semibold">Nhập được{nWarn ? `, kèm ${nWarn} cảnh báo` : ""}</b>
                      <span className="text-sm text-muted-foreground">{preview.summary}</span>
                    </div>
                  </div>
                ) : nFail ? (
                  <div className="flex gap-3 rounded-xl bg-danger-soft p-4">
                    <OctagonX className="mt-0.5 size-5 shrink-0 text-danger" aria-hidden />
                    <div className="min-w-0 text-pretty">
                      <b className="block text-base font-semibold">
                        Chưa nhập được{blockers.length > 1 ? `: ${blockers.length} điểm cần xử lý` : ""}
                      </b>
                      <ul className="m-0 mt-1 grid list-disc gap-0.5 pl-5 text-sm marker:text-danger">
                        {blockers.map((b) => (
                          <li key={b}>{b}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                ) : (
                  <div className="flex gap-3 rounded-xl bg-warning-soft p-4">
                    <Link2Off className="mt-0.5 size-5 shrink-0 text-warning" aria-hidden />
                    <div className="min-w-0 text-pretty">
                      <b className="block text-base font-semibold">{tasks.length === 0 ? "Thêm tác vụ trước" : "Chọn tác vụ để kiểm"}</b>
                      <span className="text-sm text-muted-foreground">{preview.missing_link ?? preview.summary}</span>
                    </div>
                  </div>
                )}

                {kind === "robot" ? null : (
                  <div className="grid gap-2">
                    <span className="text-sm font-medium">Liên kết</span>
                    {preview.task_id ? (
                      <div className="flex flex-wrap items-center gap-2 text-sm">
                        <span className="inline-flex max-w-full min-w-0 items-center gap-1.5 rounded-lg bg-muted px-2.5 py-1.5">
                          <Bot className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                          <span className="truncate font-mono text-xs">{preview.embodiment ?? preview.robot_id ?? "—"}</span>
                        </span>
                        <ArrowRight className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                        <span className="inline-flex max-w-full min-w-0 items-center gap-1.5 rounded-lg bg-muted px-2.5 py-1.5">
                          <ListChecks className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                          <span className="truncate">{preview.task_name ?? preview.task_id ?? "—"}</span>
                        </span>
                        {preview.dataset_id ? (
                          <>
                            <ArrowRight className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                            <span className="inline-flex max-w-full min-w-0 items-center gap-1.5 rounded-lg bg-muted px-2.5 py-1.5">
                              <Database className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                              <span className="truncate font-mono text-xs">{preview.dataset_id}</span>
                            </span>
                          </>
                        ) : null}
                      </div>
                    ) : null}
                    {tasks.length === 0 ? (
                      // Không có gì để chọn: ô chọn rỗng không mở được, nên hiện ảnh + việc cần làm trước.
                      <div className="grid justify-items-center gap-1.5 rounded-xl border border-dashed px-4 py-4 text-center text-sm">
                        {/* eslint-disable-next-line @next/next/no-img-element -- ảnh minh hoạ SVG tĩnh */}
                        <img src="/images/no-matching-dataset.svg" alt="" width={120} height={90} className="h-auto w-28" />
                        <span className="text-muted-foreground">Lab chưa có tác vụ nào.</span>
                        <Link
                          href="/tasks/new"
                          className="inline-flex h-9 items-center gap-1.5 font-medium text-primary"
                        >
                          Thêm tác vụ
                          <ArrowRight className="size-4" aria-hidden />
                        </Link>
                      </div>
                    ) : (
                      <div className="grid gap-1.5">
                        <span className="text-xs text-muted-foreground">
                          {preview.linked_from === "metadata"
                            ? `Đọc từ ${isCkpt ? "train_config.json" : "metadata"} của kho. Sai thì chọn tác vụ khác:`
                            : preview.linked_from === "chosen"
                              ? "Bạn đã chọn tác vụ. Đổi thì app kiểm lại:"
                              : "Tác vụ:"}
                        </span>
                        <Combobox
                          options={tasks.map((t) => ({ value: t.id, label: t.name, hint: t.robot_id }))}
                          value={preview.task_id}
                          onValueChange={(id) => void inspect(id)}
                          disabled={busy !== null}
                          placeholder="Chọn tác vụ"
                          searchPlaceholder="Gõ tên tác vụ hoặc robot"
                          emptyText="Không có tác vụ nào khớp."
                        />
                      </div>
                    )}
                  </div>
                )}

                <section>
                  <h3 className="m-0 flex items-center justify-between gap-2 text-sm font-semibold">
                    Kiểm tra trước khi tải
                    <span className="text-xs font-normal text-muted-foreground">{counts(checks)}</span>
                  </h3>
                  <ul className="m-0 list-none divide-y p-0">
                    {checks.map((c) => (
                      <CheckRow key={`${c.key ?? ""}${c.title}`} c={c} />
                    ))}
                  </ul>
                </section>
                {preview.needs_consent ? (
                  // Quy định dữ liệu: kho ngoài tổ chức của dự án. Backend từ chối nếu thiếu, và lưu lời xác nhận cùng bản ghi.
                  <label className="flex cursor-pointer items-start gap-3 rounded-xl border bg-card p-3.5 text-sm">
                    <input
                      type="checkbox"
                      checked={consent}
                      onChange={(e) => setConsent(e.target.checked)}
                      disabled={busy !== null}
                      className="mt-0.5 size-4 shrink-0 accent-primary"
                    />
                    <span className="text-pretty">
                      Tôi xác nhận mình có quyền sử dụng dữ liệu này và đồng ý chia sẻ cho GraspTransfer.
                      <span className="block text-xs text-muted-foreground">
                        Kho không thuộc tổ chức GraspTransfer trên Hugging Face, nên cần xác nhận theo quy định dữ liệu.
                      </span>
                    </span>
                  </label>
                ) : null}
                {error ? <p className="m-0 text-sm text-pretty text-danger">{error}</p> : null}
              </div>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-3 border-t px-5 py-4">
            {done ? (
              <>
                <span className="flex-1" />
                <Button kind="primary" onClick={() => setOpen(false)}>
                  Xong
                </Button>
              </>
            ) : step === 1 ? (
              <>
                <span className="flex-1" />
                <Button kind="secondary" onClick={() => setOpen(false)}>
                  Hủy
                </Button>
                <Button kind="primary" type="submit" form="hf-import-repo" disabled={!repoOk || busy !== null}>
                  Tiếp
                </Button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  aria-label="Quay lại"
                  onClick={reset}
                  disabled={busy !== null}
                  className="inline-flex h-10 shrink-0 items-center gap-2 rounded-lg px-3 text-sm font-medium hover:bg-muted"
                >
                  <ArrowLeft className="size-4" aria-hidden />
                  <span className="max-sm:hidden">Quay lại</span>
                </button>
                <span className="flex-1" />
                <Button kind="secondary" onClick={() => setOpen(false)} disabled={busy !== null}>
                  Hủy
                </Button>
                <Button
                  kind="primary"
                  onClick={() => void runImport()}
                  disabled={!preview?.can_import || (preview.needs_consent && !consent) || busy !== null}
                >
                  {busy === "import" ? "Đang nhập…" : `Nhập ${meta.noun}`}
                </Button>
              </>
            )}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
