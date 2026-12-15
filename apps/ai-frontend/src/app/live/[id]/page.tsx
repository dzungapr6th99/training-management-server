"use client";

import { Square } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { Button, Notice, PageHeader, Tag, type TagTone } from "@/components/app";
import { cn } from "@/lib/utils";

/**
 * Phiên chạy thử trực tiếp (ADR-028): checkpoint đã duyệt chạy trên Jetson nối sim của GPU runner. Backend chuyển tiếp
 * API của phiên sim (phiên và trang Panda Arm do Đạt làm) và camera MJPEG; trang này chỉ gọi `/api/live/{job}/…`.
 */

type Info = {
  job_id: number;
  model_id?: string | null;
  job_status: string;
  connected: boolean;
  phase?: string | null;
  runner_name?: string | null;
  started?: string | null;
  max_minutes?: number | null;
  cameras: string[];
};
type Command = {
  item: string;
  label: string;
  bin: [number, number] | null;
  status: "pending" | "running" | "done" | "failed" | "skipped";
  reason?: string | null;
  stage?: string;
  seconds?: number;
};
type Order = { id: number; text: string; status: "running" | "done"; commands: Command[]; placed?: number };
type State = {
  busy: boolean;
  ready: boolean;
  phase: string;
  scene: { preset_label: string; suite_label: string; level_label: string } | null;
  tote: { item: string; label: string }[];
  order: Order | null;
  history: { id: number; text: string; placed: number; n: number }[];
  executor: { label: string };
  loading: { kind: string; msg: string } | null;
};
type Catalog = {
  scenarios: { name: string; labels: string[] }[];
  suites: { id: string; label: string }[];
  levels: { id: string; label: string }[];
  presets: { id: string; label: string }[];
  demos: { id: string; label: string }[];
  examples: string[];
};
type SimEvent = { seq: number; t: number; kind: string; msg: string };
type PlanCheck = { ok: boolean; items?: string[]; reason?: string; suggestions?: string[]; warning?: string };

const STATUS: Record<Command["status"], [string, TagTone]> = {
  pending: ["Chờ", "neutral"],
  running: ["Đang chạy", "info"],
  done: ["Đã vào thùng", "pass"],
  failed: ["Không thành", "fail"],
  skipped: ["Bỏ qua", "warn"],
};
const PHASES: [string, (p: string) => boolean][] = [
  ["Tới ô hàng", (p) => p.startsWith("BT: to the bin")],
  ["Gắp", (p) => p.startsWith("MODEL") || p.includes("skill") || p.includes("regrasp")],
  ["Mang tới thùng", (p) => p.startsWith("BT: carry")],
  ["Thả, về chỗ cũ", (p) => p.startsWith("BT: release")],
];
const phaseText = (p: string) => PHASES.find(([, m]) => m(p))?.[0] ?? p;

async function call<T>(base: string, path: string, body?: unknown): Promise<[number, T]> {
  const r = await fetch(`${base}${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
  });
  return [r.status, (await r.json().catch(() => ({}))) as T];
}

function Camera({ base, name, label, live }: { base: string; name: string; label: string; live: boolean }) {
  // MJPEG qua backend; proxy nào cắt luồng thì chuyển sang lấy ảnh mới nhất ~6 lần/giây
  const [poll, setPoll] = useState(false);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!poll || !live) return;
    const t = setInterval(() => setTick((x) => x + 1), 160);
    return () => clearInterval(t);
  }, [poll, live]);
  const src = poll ? `${base}/camera/${name}.jpg?t=${tick}` : `${base}/camera/${name}.mjpg`;
  return (
    <figure className="m-0 overflow-hidden rounded-xl border bg-black">
      <div className="relative aspect-[4/3]">
        {live ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={src} alt={label} className="absolute inset-0 size-full object-contain" onError={() => setPoll(true)} />
        ) : (
          <div className="absolute inset-0 grid place-items-center text-xs text-white/60">Chưa có hình</div>
        )}
      </div>
      <figcaption className="px-3 py-1.5 text-xs text-white/70">{label}</figcaption>
    </figure>
  );
}

export default function LivePage() {
  const { id } = useParams<{ id: string }>();
  const base = `/api/live/${id}`;
  const [info, setInfo] = useState<Info | null>(null);
  const [state, setState] = useState<State | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [events, setEvents] = useState<SimEvent[]>([]);
  const [text, setText] = useState("");
  const [check, setCheck] = useState<PlanCheck | null>(null);
  const [msg, setMsg] = useState<{ tone: "error" | "info"; text: string } | null>(null);
  const [scene, setScene] = useState({ preset: "", suite: "E01", level: "dev" });
  const lastSeq = useRef(0);

  // trạng thái job + kết nối runner (2 s một lần)
  useEffect(() => {
    let alive = true;
    const load = async () => {
      const [code, data] = await call<Info>(base, "");
      if (alive && code === 200) setInfo(data);
    };
    void load();
    const t = setInterval(load, 2000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [base]);
  const live = Boolean(info?.connected);
  const ended = info != null && !["queued", "running"].includes(info.job_status);

  // phiên đã sẵn sàng: đọc catalog một lần, state mỗi giây, sự kiện bằng long-poll
  useEffect(() => {
    if (!live) return;
    let alive = true;
    void call<Catalog>(base, "/api/catalog").then(([c, d]) => alive && c === 200 && setCatalog(d));
    const tick = async () => {
      const [c, d] = await call<State>(base, "/api/state");
      if (alive && c === 200) setState(d);
    };
    void tick();
    const t = setInterval(tick, 1000);
    const poll = async () => {
      while (alive) {
        const [c, d] = await call<{ events?: SimEvent[] }>(base, `/api/events?after=${lastSeq.current}`);
        if (!alive) return;
        if (c !== 200) {
          await new Promise((r) => setTimeout(r, 2000));
          continue;
        }
        const evs = d.events ?? [];
        if (evs.length) {
          lastSeq.current = evs[evs.length - 1].seq;
          setEvents((old) => [...old, ...evs].slice(-200));
        }
      }
    };
    void poll();
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [base, live]);

  const post = useCallback(
    async (path: string, body: unknown, ok?: string) => {
      const [c, d] = await call<{ detail?: string; reason?: string; error?: string }>(base, path, body);
      if (c >= 400) setMsg({ tone: "error", text: d.detail || d.error || d.reason || `Lỗi ${c}` });
      else if (ok) setMsg({ tone: "info", text: ok });
      return c;
    },
    [base],
  );
  const checkPlan = async (t: string) => {
    if (!t.trim()) return setCheck(null);
    const [, d] = await call<PlanCheck>(base, "/api/plan", { text: t });
    setCheck(d);
  };
  const runOrder = async (t: string) => {
    setText(t);
    const c = await post("/api/orders", { text: t }, "Đã gửi đơn");
    if (c < 400) setCheck(null);
  };
  const stop = async () => {
    await fetch(`${base}/stop`, { method: "POST" });
    setMsg({ tone: "info", text: "Đã gửi lệnh dừng phiên" });
  };

  const left =
    info?.started && info.max_minutes
      ? Math.max(0, Math.round((Date.parse(info.started) + info.max_minutes * 60_000 - Date.now()) / 60_000))
      : null;
  const statusTag: [string, TagTone] = ended
    ? ["Đã dừng", "neutral"]
    : live
      ? ["Đang chạy", "pass"]
      : info?.job_status === "queued"
        ? ["Chờ runner", "warn"]
        : ["Đang khởi động", "info"];

  return (
    <div className="grid gap-4">
      <PageHeader
        title="Chạy thử trực tiếp"
        subtitle={info?.model_id ?? undefined}
        crumbs={[{ label: "Workflow", href: "/workflow" }, { label: `Phiên #${id}` }]}
        meta={
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            <Tag tone={statusTag[1]}>{statusTag[0]}</Tag>
            <span>Model chạy trên Jetson · robot trong mô phỏng</span>
            {info?.runner_name ? <span>· runner {info.runner_name}</span> : null}
            {left != null && !ended ? <span>· còn ~{left} phút</span> : null}
          </div>
        }
        actions={
          !ended ? (
            <Button kind="danger" onClick={stop}>
              <Square className="size-3.5" aria-hidden /> Dừng phiên
            </Button>
          ) : undefined
        }
      />
      {msg ? <Notice tone={msg.tone}>{msg.text}</Notice> : null}
      {!live && !ended ? (
        <Notice tone="info">
          {info?.job_status === "queued"
            ? "Đang chờ một GPU runner có Isaac Sim và Jetson nhận phiên."
            : `${info?.phase || "Runner đang chuẩn bị"}…`}
        </Notice>
      ) : null}
      {ended ? (
        <Notice tone="info">
          Phiên đã dừng. <Link href={`/jobs/${id}`} className="underline">Xem log job</Link>
        </Notice>
      ) : null}

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <Camera base={base} name="front" label="Camera trước" live={live && !ended} />
        <Camera base={base} name="wrist" label="Camera cổ tay" live={live && !ended} />
      </div>

      {live && !ended ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <section className="grid content-start gap-3 rounded-xl border p-4">
            <div className="text-sm font-medium">Đặt đơn</div>
            <div className="flex gap-2">
              <input
                value={text}
                onChange={(e) => {
                  setText(e.target.value);
                  void checkPlan(e.target.value);
                }}
                onKeyDown={(e) => e.key === "Enter" && check?.ok && runOrder(text)}
                placeholder={catalog?.examples?.[0] ?? "lấy lon súp và hộp đường"}
                className="h-9 min-w-0 flex-1 rounded-md border bg-background px-3 text-sm"
                disabled={state?.busy}
              />
              <Button kind="primary" onClick={() => runOrder(text)} disabled={!check?.ok || state?.busy}>
                Chạy
              </Button>
            </div>
            {check && !check.ok ? (
              <p className="m-0 text-xs text-destructive">
                {check.reason}
                {check.suggestions?.length ? ` · thử: ${check.suggestions.slice(0, 3).join(" · ")}` : ""}
              </p>
            ) : check?.ok ? (
              <p className="m-0 text-xs text-muted-foreground">
                Sẽ lấy: {(check.items ?? []).join(", ")}
                {check.warning ? ` · ${check.warning}` : ""}
              </p>
            ) : null}
            <div className="flex flex-wrap gap-1.5">
              {(catalog?.scenarios ?? []).map((s) => (
                <button
                  key={s.name}
                  type="button"
                  disabled={state?.busy}
                  onClick={() => runOrder(s.name)}
                  className="rounded-full border px-2.5 py-1 text-xs hover:bg-muted disabled:opacity-50"
                  title={s.labels.join(", ")}
                >
                  {s.name}
                </button>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-2 border-t pt-3 text-xs">
              <span className="text-muted-foreground">Cảnh</span>
              <select value={scene.preset} onChange={(e) => setScene({ ...scene, preset: e.target.value })} className="h-8 rounded-md border bg-background px-2">
                {(catalog?.presets ?? []).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
              <select value={scene.suite} onChange={(e) => setScene({ ...scene, suite: e.target.value })} className="h-8 rounded-md border bg-background px-2">
                {(catalog?.suites ?? []).map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
              <select value={scene.level} onChange={(e) => setScene({ ...scene, level: e.target.value })} className="h-8 rounded-md border bg-background px-2">
                {(catalog?.levels ?? []).map((l) => (
                  <option key={l.id} value={l.id}>
                    {l.label}
                  </option>
                ))}
              </select>
              <Button
                onClick={() => post("/api/scene", { ...scene, preset: scene.preset || catalog?.presets?.[0]?.id }, "Đang dựng lại cảnh")}
                disabled={state?.busy}
              >
                Dựng lại
              </Button>
            </div>
            {state?.scene ? (
              <p className="m-0 text-xs text-muted-foreground">
                {state.scene.preset_label} · {state.scene.suite_label} · {state.scene.level_label} · người gắp: {state.executor?.label}
              </p>
            ) : null}
            {state?.loading ? <p className="m-0 text-xs text-muted-foreground">{state.loading.msg}…</p> : null}
          </section>

          <section className="grid content-start gap-2 rounded-xl border p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-medium">{state?.order ? `Đơn: ${state.order.text}` : "Chưa có đơn"}</span>
              {state?.order?.status === "running" ? (
                <button type="button" onClick={() => post("/api/cancel", {}, "Dừng sau lệnh đang chạy")} className="text-xs text-primary underline">
                  Dừng sau lệnh này
                </button>
              ) : null}
            </div>
            <ol className="m-0 grid list-none gap-1.5 p-0">
              {(state?.order?.commands ?? []).map((c, i) => (
                <li key={`${c.item}-${i}`} className="flex flex-wrap items-center gap-2 text-xs">
                  <Tag tone={STATUS[c.status][1]}>{STATUS[c.status][0]}</Tag>
                  <span className="font-medium">{c.label}</span>
                  {c.bin ? <span className="text-muted-foreground">ô {c.bin[0]},{c.bin[1]}</span> : null}
                  {c.status === "running" && state?.phase ? <span className="text-primary">{phaseText(state.phase)}</span> : null}
                  {c.reason ? <span className="text-muted-foreground">· {c.reason}</span> : null}
                </li>
              ))}
            </ol>
            {state?.tote?.length ? (
              <p className="m-0 text-xs text-muted-foreground">Trong thùng: {state.tote.map((t) => t.label).join(", ")}</p>
            ) : null}
            <details className="mt-1 text-xs">
              <summary className="cursor-pointer text-muted-foreground">Nhật ký ({events.length})</summary>
              <div className="mt-2 max-h-56 overflow-y-auto font-mono text-[11px] leading-5">
                {events
                  .slice()
                  .reverse()
                  .map((e) => (
                    <div key={e.seq} className={cn(e.kind === "error" && "text-destructive")}>
                      {e.msg}
                    </div>
                  ))}
              </div>
            </details>
          </section>
        </div>
      ) : null}
    </div>
  );
}
