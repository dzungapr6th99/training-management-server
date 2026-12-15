"use client";
// Franka Panda shelf demo: the Isaac Sim task session (deploy/franka-shelf-sim/shelf_task_session.py --http-port),
// reached through the /franka-sim rewrite. Separate from the yellowarm monitor: its own API, its own look (ai-frontend).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  CircleStop,
  ListChecks,
  PackageSearch,
  Play,
  ScrollText,
  Send,
  Sparkles,
  Cpu,
  Wand2,
} from "lucide-react";
import "./panda-arm.css";

const API = "/franka-sim/api";

type Bin = [number, number];
type StockRow = {
  item: string;
  label: string;
  bin: Bin;
  slot: "front" | "behind";
  copy?: string;
};
type Command = {
  item: string;
  label: string;
  bin: Bin | null;
  status: "pending" | "running" | "done" | "failed" | "skipped";
  task?: string;
  reason?: string | null;
  stage?: string;
  seconds?: number;
  sim_seconds?: number;
  wrong_item?: string[];
  knocked_out?: string[];
};
type Order = {
  id: number;
  text: string;
  scenario: string | null;
  status: "running" | "done";
  commands: Command[];
  placed?: number;
  missing?: { item: string; label: string; reason: string }[];
};
type Scene = {
  preset: string;
  preset_label: string;
  seed: number;
  suite: string;
  suite_label: string;
  level: string;
  level_label: string;
  values: Record<string, number>;
};
type State = {
  busy: boolean;
  ready: boolean;
  phase: string;
  scene: Scene | null;
  stock: StockRow[];
  tote: { item: string; label: string }[];
  order: Order | null;
  history: { id: number; text: string; placed: number; n: number }[];
  executor: { kind: string; id: string; label: string; loading?: boolean };
  loading: Loading | null;
  video_delay?: number;
  out_of_stock?: string[];
  session?: number;
};
type Loading = { kind: "scene" | "model"; msg: string };
type Model = {
  id: string;
  label?: string;
  run?: string;
  step?: string;
  dataset?: string;
  e01?: { ok: number; n: number } | null;
};
type Models = { current: string; switchable: boolean; models: Model[] };
type Catalog = {
  scenarios: { name: string; items: string[]; labels: string[] }[];
  items: { item: string; label: string }[];
  suites: { id: string; label: string; description: string }[];
  levels: { id: string; label: string }[];
  presets: { id: string; label: string; seed: number | null }[];
  demos: {
    id: string;
    label: string;
    preset: string;
    suite: string;
    level: string;
    order: string;
  }[];
  examples: string[];
  forms: string[];
  shelf: { rows: number; cols: number; unserved: Bin[] };
};
type PlanCheck = {
  ok: boolean;
  scenario?: string | null;
  items?: string[];
  reason?: string;
  suggestions?: string[];
  missing?: string[];
  warning?: string;
  restock?: boolean;
};
type SimEvent = {
  seq: number;
  t: number;
  kind: string;
  msg: string;
  loading?: Loading["kind"];
};

// the sim's phases (shelf_local_sim.py), in the order a command goes through them
const PHASES: [string, (p: string) => boolean][] = [
  ["Tới ô hàng", (p) => p.startsWith("BT: to the bin")],
  [
    "Gắp",
    (p) =>
      p.startsWith("EXPERT: skill") ||
      p.startsWith("MODEL") ||
      p.includes("regrasp") ||
      p.includes("skill"),
  ],
  ["Mang tới thùng", (p) => p.startsWith("BT: carry")],
  ["Thả, về chỗ cũ", (p) => p.startsWith("BT: release")],
];
const phaseIndex = (p: string) => PHASES.findIndex(([, m]) => m(p));
const phaseText = (p: string) => {
  if (!p) return "";
  if (p.includes("regrasp")) return "Gắp lại (mở, lùi, nhìn lại)";
  const i = phaseIndex(p);
  return i >= 0 ? PHASES[i][0] : p;
};

const STATUS: Record<Command["status"], [string, string]> = {
  pending: ["Chờ", ""],
  running: ["Đang chạy", "info"],
  done: ["Đã vào thùng", "success"],
  failed: ["Không thành", "danger"],
  skipped: ["Bỏ qua", "warning"],
};

async function call<T>(path: string, body?: unknown): Promise<[number, T]> {
  const r = await fetch(`${API}${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers:
      body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
  });
  const data = (await r.json().catch(() => ({}))) as T;
  return [r.status, data];
}

function Badge({
  tone = "",
  live = false,
  children,
}: {
  tone?: string;
  live?: boolean;
  children: React.ReactNode;
}) {
  return (
    <span className={`p-badge ${tone}`}>
      {tone && <span className={`p-dot ${live ? "live" : ""}`} />}
      {children}
    </span>
  );
}

// a live MJPEG stream from the sim (one connection, a new frame as the sim renders); reconnects if it drops
function CameraView({
  name,
  title,
  className = "",
  cover = null,
}: {
  name: string;
  title: string;
  className?: string;
  cover?: string | null;
}) {
  const [ok, setOk] = useState(true);
  const [retry, setRetry] = useState(0);
  return (
    <div className={`p-cam ${className}`}>
      {/* eslint-disable-next-line @next/next/no-img-element -- live MJPEG stream from the sim, not a static asset */}
      <img
        src={`${API}/camera/${name}.mjpg?r=${retry}`}
        alt={title}
        onLoad={() => setOk(true)}
        onError={() => {
          setOk(false);
          setTimeout(() => setRetry((r) => r + 1), 2000);
        }}
        style={{ visibility: ok && !cover ? "visible" : "hidden" }}
      />
      {cover ? (
        <div className="p-cam-empty">
          <span className="p-spinner" />
          {cover}
        </div>
      ) : (
        !ok && <div className="p-cam-empty">Chưa có ảnh</div>
      )}
      <Badge>{title}</Badge>
    </div>
  );
}

// who does what: the order is planned (PLAN), each command goes BT (scripted behaviour tree) -> MODEL (SmolVLA
// checkpoint) or EXPERT (scripted grasp) -> BT
const ACTOR_TONE: Record<string, string> = {
  PLAN: "info",
  LỆNH: "",
  BT: "warning",
  MODEL: "primary",
  EXPERT: "success",
};

function Flow({
  order,
  phase,
  since,
  now,
  expert,
  busy,
}: {
  order: Order | null | undefined;
  phase: string;
  since: number;
  now: number;
  expert: boolean;
  busy: boolean;
}) {
  const running = order?.commands.find((c) => c.status === "running");
  const n = order?.commands.length ?? 0;
  const k = running && order ? order.commands.indexOf(running) + 1 : 0;
  const pi = running ? phaseIndex(phase) : -1;
  const secs = `${Math.max(0, Math.round((now - since) / 1000))}s`;
  const rows: { actor: string; text: string; state: string; time?: string }[] =
    [
      {
        actor: "PLAN",
        text: order
          ? `“${order.text}” → ${order.commands.map((c) => c.label).join(" + ")}`
          : busy
            ? "Đang dựng cảnh…"
            : "Chờ đơn hàng",
        state: order ? "past" : "on",
      },
      {
        actor: "LỆNH",
        text: running
          ? `${k}/${n} · ${running.label}${running.bin ? ` · ô ${running.bin[0]}-${running.bin[1]}` : ""}`
          : order?.status === "done"
            ? `Xong: ${order.placed}/${n} vào thùng`
            : "—",
        state: running ? "on" : order?.status === "done" ? "past" : "",
      },
      {
        actor: "BT",
        text: running?.bin
          ? `Tới ô hàng ${running.bin[0]}, cột ${running.bin[1]}`
          : "Tới ô hàng",
        state: "",
      },
      {
        actor: expert ? "EXPERT" : "MODEL",
        text: phase.includes("regrasp")
          ? "Gắp lại (mở, lùi, nhìn lại)"
          : expert
            ? "Gắp trong ô (expert)"
            : "Gắp trong ô (SmolVLA)",
        state: "",
      },
      { actor: "BT", text: "Mang tới thùng", state: "" },
      { actor: "BT", text: "Thả vật, về vị trí đầu", state: "" },
    ];
  rows.slice(2).forEach((r, i) => {
    r.state = pi < 0 ? "" : i === pi ? "on" : i < pi ? "past" : "";
    if (r.state === "on") r.time = secs;
  });
  return (
    <div className="p-flow">
      <div className="p-flow-head">
        <span>Quy trình</span>
        <span title="BT: behaviour tree, chuyển động có kịch bản cố định. MODEL: checkpoint SmolVLA điều khiển khớp. EXPERT: động tác gắp có kịch bản (mốc so sánh).">
          BT · {expert ? "EXPERT" : "MODEL"} ⓘ
        </span>
      </div>
      {rows.map((r, i) => (
        <div key={i} className={`p-flow-row ${r.state}`}>
          <span className={`p-actor ${ACTOR_TONE[r.actor] ?? ""}`}>
            {r.actor}
          </span>
          <span className="p-flow-text">{r.text}</span>
          <span className="p-flow-time">
            {r.time ?? (r.state === "past" ? "✓" : "")}
          </span>
        </div>
      ))}
    </div>
  );
}

export default function PandaArm() {
  const [state, setState] = useState<State | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);
  const [events, setEvents] = useState<SimEvent[]>([]);
  const [live, setLive] = useState({ phase: "", since: 0 });
  const [now, setNow] = useState(0);
  const [preset, setPreset] = useState("layout-1");
  const [suite, setSuite] = useState("E01");
  const [level, setLevel] = useState("dev");
  const [text, setText] = useState("");
  const [checked, setChecked] = useState<{
    text: string;
    plan: PlanCheck;
  } | null>(null);
  const [notice, setNotice] = useState<{ tone: string; msg: string } | null>(
    null,
  );
  const logRef = useRef<HTMLDivElement>(null);
  const sceneKey = useRef("");
  // the live view plays ~1 s behind the sim (buffered so inference pauses do not show): the process and the plan
  // follow the picture, not the sim
  const delay = useRef(0);
  const [shownOrder, setShownOrder] = useState<Order | null>(null);
  const later = (fn: () => void) => setTimeout(fn, delay.current * 1000);
  const busy = !!state?.busy;
  const [load, setLoad] = useState<Loading | null>(null);
  const [models, setModels] = useState<Models | null>(null);
  const [pick, setPick] = useState("");
  const loading = load ?? state?.loading ?? null;
  const executorId = state?.executor.id;

  // the checkpoints of this task (+ the expert), again when the executor changes
  useEffect(() => {
    if (!online) return;
    let stop = false;
    call<Models>("/models")
      .then(([code, m]) => {
        if (!stop && code === 200) setModels(m);
      })
      .catch(() => {});
    return () => {
      stop = true;
    };
  }, [online, executorId]);

  // state + catalog: poll; the sim may start after the page
  useEffect(() => {
    let stop = false;
    const load = async () => {
      try {
        const [code, s] = await call<State>("/state");
        if (stop) return;
        if (code !== 200) throw new Error();
        setState(s);
        delay.current = s.video_delay ?? 0;
        later(() => setShownOrder(s.order));
        setOnline(true);
        // keep the scene controls on what the sim shows, once per new scene
        const key = s.scene
          ? `${s.scene.preset}/${s.scene.seed}/${s.scene.suite}/${s.scene.level}`
          : "";
        if (key && key !== sceneKey.current && !s.busy) {
          sceneKey.current = key;
          setPreset(s.scene!.preset);
          setSuite(s.scene!.suite);
          setLevel(s.scene!.level);
        }
        if (!catalog) {
          const [, c] = await call<Catalog>("/catalog");
          if (!stop) setCatalog(c);
        }
      } catch {
        if (!stop) setOnline(false);
      }
    };
    load();
    const id = setInterval(load, 700);
    return () => {
      stop = true;
      clearInterval(id);
    };
  }, [catalog]);

  // events: long poll
  useEffect(() => {
    if (!online) return;
    let stop = false;
    let after = 0;
    (async () => {
      while (!stop) {
        try {
          const [code, r] = await call<{ events: SimEvent[]; last: number }>(
            `/events?after=${after}&wait=20`,
          );
          if (stop) break;
          if (code !== 200) throw new Error();
          if (r.last < after) after = 0; // the sim restarted
          if (r.events.length) {
            after = r.events[r.events.length - 1].seq;
            for (const ev of r.events) {
              if (ev.kind === "loading" && ev.loading)
                setLoad({ kind: ev.loading, msg: ev.msg });
              else if (
                ["scene", "executor", "error", "ready"].includes(ev.kind)
              )
                setLoad(null);
              if (ev.kind === "phase")
                later(() => setLive({ phase: ev.msg, since: Date.now() }));
              else if (["result", "done", "ready", "error"].includes(ev.kind))
                later(() => setLive({ phase: "", since: Date.now() }));
            }
            setEvents((e) =>
              [...e, ...r.events.filter((x) => x.kind !== "http")].slice(-300),
            );
          }
        } catch {
          await new Promise((ok) => setTimeout(ok, 2000));
        }
      }
    })();
    return () => {
      stop = true;
    };
  }, [online]);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [events]);

  // the running phase's clock
  useEffect(() => {
    if (!busy) return;
    const id = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(id);
  }, [busy]);

  // check the order as it is typed (the sim's planner is the rule: strict patterns, no VLM)
  useEffect(() => {
    if (!text.trim() || !online) return;
    const id = setTimeout(async () => {
      try {
        const [, p] = await call<PlanCheck>("/plan", { text });
        setChecked({ text, plan: p });
      } catch {
        setChecked(null);
      }
    }, 250);
    return () => clearTimeout(id);
  }, [text, online]);
  const check = text.trim() && checked?.text === text ? checked.plan : null;

  const typed = useMemo(() => {
    const t = text.trim().toLowerCase();
    if (!catalog || !t) return [];
    return catalog.examples
      .filter((e) => e.toLowerCase().includes(t) && e.toLowerCase() !== t)
      .slice(0, 5);
  }, [text, catalog]);

  const act = useCallback(async (path: string, body: unknown, ok: string) => {
    try {
      const [code, r] = await call<PlanCheck & { error?: string }>(path, body);
      if (code === 202 || code === 200) setNotice({ tone: "success", msg: ok });
      else if (code === 422)
        setNotice({ tone: "danger", msg: r.reason ?? "Chưa hỗ trợ lệnh này" });
      else setNotice({ tone: "danger", msg: r.error ?? `Lỗi ${code}` });
      return code;
    } catch {
      setNotice({ tone: "danger", msg: "Không gọi được phiên sim" });
      return 0;
    }
  }, []);

  // restock: rebuild the current scene (same layout and noise), every copy back on the shelf
  const restock = () =>
    act(
      "/scene",
      state?.scene
        ? {
            preset: state.scene.preset,
            suite: state.scene.suite,
            level: state.scene.level,
          }
        : { preset, suite, level },
      "Đang dựng lại cảnh",
    );

  const sendOrder = async (o: string) => {
    if (!o.trim()) return;
    const code = await act("/orders", { text: o }, `Đã nhận đơn "${o}"`);
    if (code === 202) setText("");
  };

  const order = shownOrder;
  const done =
    order?.commands.filter(
      (c) => c.status !== "pending" && c.status !== "running",
    ).length ?? 0;
  const phaseNow = phaseIndex(state?.phase ?? "");
  const targetBin = order?.commands.find((c) => c.status === "running")?.bin;
  const unserved = new Set(
    (catalog?.shelf.unserved ?? []).map(([r, c]) => `${r}-${c}`),
  );

  return (
    <div className="panda-ui">
      <div className="p-head">
        <div>
          <h1>Panda Arm · kệ hàng</h1>
          <p>
            Franka Panda trong Isaac Sim: đơn hàng → kế hoạch → lệnh gắp → robot
            chạy từng lệnh, về vị trí ban đầu giữa các lệnh.
          </p>
        </div>
        <div className="p-row">
          {online === null ? (
            <Badge>Đang kết nối</Badge>
          ) : online ? (
            <Badge tone="success">Sim đang chạy</Badge>
          ) : (
            <Badge tone="danger">Sim chưa chạy</Badge>
          )}
          {state && (
            <Badge
              tone={
                loading?.kind === "model"
                  ? "warning"
                  : state.executor.kind === "policy"
                    ? "primary"
                    : "info"
              }
              live={loading?.kind === "model"}
            >
              {loading?.kind === "model" ? loading.msg : state.executor.label}
            </Badge>
          )}
          {busy && (
            <Badge tone="warning" live>
              {phaseText(state?.phase ?? "") || "Đang làm việc"}
            </Badge>
          )}
        </div>
      </div>

      {online === false && (
        <div className="p-card">
          <div className="p-empty">
            Chưa kết nối được phiên sim Franka. Chạy{" "}
            <code>shelf_task_session.py --http-port 8765</code> (xem{" "}
            <code>deploy/franka-shelf-sim/README.md</code>
            ), trang sẽ tự kết nối.
          </div>
        </div>
      )}

      <div className="p-grid">
        <div className="p-stack">
          <section className="p-card">
            <div className="p-card-head">
              <h2 className="p-card-title">
                <Camera size={16} /> Camera
              </h2>
              {state?.scene && (
                <Badge>
                  {state.scene.preset_label} · {state.scene.suite}{" "}
                  {state.scene.suite_label}
                </Badge>
              )}
            </div>
            <div className="p-cams">
              <CameraView
                key={`front-${state?.session ?? 0}`}
                name="front"
                title="Trước"
                className="front"
                cover={loading?.kind === "scene" ? loading.msg : null}
              />
              <CameraView
                key={`wrist-${state?.session ?? 0}`}
                name="wrist"
                title="Cổ tay"
                cover={loading?.kind === "scene" ? "Đang dựng cảnh…" : null}
              />
              <Flow
                order={order}
                phase={live.phase || (busy ? (state?.phase ?? "") : "")}
                since={live.since}
                now={now}
                expert={state?.executor.kind !== "policy"}
                busy={busy}
              />
            </div>
          </section>

          <section className="p-card">
            <div className="p-card-head">
              <h2 className="p-card-title">
                <ListChecks size={16} /> Kế hoạch
              </h2>
              {order && (
                <Badge
                  tone={order.status === "running" ? "info" : "success"}
                  live={order.status === "running"}
                >
                  {order.status === "running"
                    ? `${done}/${order.commands.length} lệnh`
                    : `Xong: ${order.placed}/${order.commands.length} vào thùng`}
                </Badge>
              )}
            </div>
            {!order ? (
              <div className="p-empty">
                Chưa có đơn. Chọn một demo hoặc gõ đơn ở bên phải.
              </div>
            ) : (
              <>
                <p className="p-card-desc">
                  Đơn <b>&ldquo;{order.text}&rdquo;</b>
                  {order.scenario ? (
                    <>
                      {" "}
                      · kịch bản <b>{order.scenario}</b>
                    </>
                  ) : (
                    " · lấy theo tên vật"
                  )}
                </p>
                <div className="p-progress">
                  <div
                    style={{
                      width: `${(100 * done) / Math.max(order.commands.length, 1)}%`,
                    }}
                  />
                </div>
                {!!order.missing?.length && (
                  <div className="p-alert warning">
                    Bỏ khỏi kế hoạch:{" "}
                    {order.missing
                      .map((m) => `${m.label} (${m.reason})`)
                      .join(", ")}
                  </div>
                )}
                <ol className="p-steps">
                  {order.commands.map((c, i) => (
                    <li
                      key={`${order.id}-${c.item}`}
                      className={`p-step ${c.status}`}
                    >
                      <span className="p-step-num">{i + 1}</span>
                      <div>
                        <div className="p-step-title">
                          {c.label}
                          {c.bin && (
                            <span className="p-step-sub">
                              {" "}
                              · ô hàng {c.bin[0]}, cột {c.bin[1]}
                            </span>
                          )}
                        </div>
                        {c.task && (
                          <div className="p-step-sub p-mono">
                            &ldquo;{c.task}&rdquo;
                          </div>
                        )}
                        {c.status === "running" && (
                          <div className="p-phases">
                            {PHASES.map(([name], k) => (
                              <span
                                key={name}
                                className={`p-phase ${k === phaseNow ? "on" : k < phaseNow ? "past" : ""}`}
                              >
                                {name}
                              </span>
                            ))}
                          </div>
                        )}
                        {(c.reason ||
                          c.wrong_item?.length ||
                          c.knocked_out?.length) && (
                          <div className="p-step-sub">
                            {c.reason && <>Lý do: {c.reason}. </>}
                            {!!c.wrong_item?.length && (
                              <>Gắp nhầm: {c.wrong_item.join(", ")}. </>
                            )}
                            {!!c.knocked_out?.length && (
                              <>Rơi khỏi ô: {c.knocked_out.join(", ")}.</>
                            )}
                          </div>
                        )}
                      </div>
                      <div
                        style={{ display: "grid", justifyItems: "end", gap: 4 }}
                      >
                        <Badge
                          tone={STATUS[c.status][1]}
                          live={c.status === "running"}
                        >
                          {STATUS[c.status][0]}
                        </Badge>
                        {c.seconds !== undefined && (
                          <span className="p-step-sub">{c.seconds}s</span>
                        )}
                      </div>
                    </li>
                  ))}
                </ol>
                {order.status === "running" && (
                  <div className="p-row">
                    <button
                      className="p-btn sm danger"
                      onClick={() =>
                        act("/cancel", {}, "Sẽ dừng sau lệnh đang chạy")
                      }
                    >
                      <CircleStop size={14} /> Dừng sau lệnh này
                    </button>
                  </div>
                )}
              </>
            )}
          </section>
        </div>

        <div className="p-stack">
          <section className="p-card">
            <div className="p-card-head">
              <h2 className="p-card-title">
                <Cpu size={16} /> Model gắp
              </h2>
              {state && (
                <Badge
                  tone={
                    loading?.kind === "model"
                      ? "warning"
                      : state.executor.kind === "policy"
                        ? "primary"
                        : "info"
                  }
                  live={loading?.kind === "model"}
                >
                  {loading?.kind === "model" ? "Đang nạp…" : state.executor.id}
                </Badge>
              )}
            </div>
            <p className="p-card-desc">
              Chỉ các checkpoint của task này: SmolVLA train trên dataset
              shelf_local, cùng camera, state và action với sim. Xếp theo E01
              gần nhất.
            </p>
            {models && !models.switchable ? (
              <div className="p-note">
                Executor là bundle trên Robot-Agent-Monitor: không đổi ở đây.
              </div>
            ) : (
              <div className="p-row" style={{ flexWrap: "nowrap" }}>
                <select
                  className="p-input"
                  value={pick || models?.current || ""}
                  onChange={(e) => setPick(e.target.value)}
                  disabled={!models || busy}
                  aria-label="Model gắp"
                >
                  {models?.models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id === "expert"
                        ? "Expert (kịch bản, tham chiếu)"
                        : `${m.id} · E01 ${m.e01 ? `${m.e01.ok}/${m.e01.n}` : "chưa chấm"} · ${m.dataset}`}
                      {m.id === models.current ? "  (đang dùng)" : ""}
                    </option>
                  ))}
                </select>
                <button
                  className="p-btn primary"
                  disabled={
                    busy || !online || !pick || pick === (models?.current ?? "")
                  }
                  onClick={async () => {
                    const code = await act(
                      "/executor",
                      { id: pick },
                      pick === "expert"
                        ? "Chuyển sang expert"
                        : `Đang nạp ${pick} (khoảng 1 phút)`,
                    );
                    if (code === 202) setPick("");
                  }}
                >
                  <Cpu size={14} /> Nạp
                </button>
              </div>
            )}
          </section>

          <section className="p-card">
            <div className="p-card-head">
              <h2 className="p-card-title">
                <Sparkles size={16} /> Demo nhanh
              </h2>
            </div>
            <p className="p-card-desc">
              Một lần bấm: dựng cảnh, thêm nhiễu, rồi chạy đơn.
            </p>
            <div className="p-row">
              {catalog?.demos.map((d) => (
                <button
                  key={d.id}
                  className="p-btn secondary sm"
                  disabled={busy || !online}
                  title={`${d.preset} · ${d.suite} · "${d.order}"`}
                  onClick={() =>
                    act("/demo", { id: d.id }, `Demo "${d.label}" đã bắt đầu`)
                  }
                >
                  <Play size={13} /> {d.label}
                </button>
              ))}
            </div>
          </section>

          <section className="p-card">
            <div className="p-card-head">
              <h2 className="p-card-title">
                <Send size={16} /> Đơn hàng
              </h2>
            </div>
            <div>
              <div className="p-label">Kịch bản có sẵn</div>
              <div className="p-row">
                {catalog?.scenarios.map((s) => (
                  <button
                    key={s.name}
                    className="p-btn sm"
                    disabled={busy || !online}
                    title={s.labels.join(" + ")}
                    onClick={() => sendOrder(s.name)}
                  >
                    {s.name}
                  </button>
                ))}
              </div>
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (check?.ok) sendOrder(text);
              }}
              style={{ display: "grid", gap: 8 }}
            >
              <div className="p-label" style={{ marginBottom: 0 }}>
                Hoặc gõ đơn (chỉ nhận mẫu có sẵn)
              </div>
              <div className="p-row" style={{ flexWrap: "nowrap" }}>
                <input
                  className={`p-input ${check && !check.ok ? "invalid" : ""}`}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder='vd "bữa sáng" hoặc "lấy lon súp và hộp đường"'
                  list="panda-examples"
                  disabled={!online}
                />
                <datalist id="panda-examples">
                  {catalog?.examples.map((e) => (
                    <option key={e} value={e} />
                  ))}
                </datalist>
                <button
                  className="p-btn primary"
                  disabled={busy || !online || !check?.ok}
                  type="submit"
                >
                  <Send size={14} /> Gửi
                </button>
              </div>
              {typed.length > 0 && (
                <div className="p-row">
                  {typed.map((e) => (
                    <button
                      key={e}
                      type="button"
                      className="p-btn sm"
                      onClick={() => setText(e)}
                    >
                      {e}
                    </button>
                  ))}
                </div>
              )}
              {check?.ok && (
                <div className="p-alert info">
                  Kế hoạch:{" "}
                  {check.scenario ? `kịch bản "${check.scenario}" = ` : "lấy "}
                  {(check.items ?? [])
                    .map(
                      (i) =>
                        catalog?.items.find((x) => x.item === i)?.label ?? i,
                    )
                    .join(" → ")}
                  {check.warning && <div>{check.warning}</div>}
                </div>
              )}
              {check && !check.ok && (
                <div className="p-alert danger">
                  <span>{check.reason}</span>
                  {check.restock && (
                    <div className="p-row">
                      <button
                        type="button"
                        className="p-btn sm"
                        disabled={busy}
                        onClick={restock}
                      >
                        Dựng lại cảnh
                      </button>
                    </div>
                  )}
                  {!!check.suggestions?.length && (
                    <div className="p-row">
                      <span>Thử:</span>
                      {check.suggestions.map((s) => (
                        <button
                          key={s}
                          type="button"
                          className="p-btn sm"
                          onClick={() => setText(s)}
                        >
                          {s}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
              {catalog && (
                <div className="p-note">
                  Chưa có VLM lập kế hoạch: chỉ nhận
                  {catalog.forms.map((f) => (
                    <div key={f}>• {f}</div>
                  ))}
                </div>
              )}
            </form>
            {notice && (
              <div className={`p-alert ${notice.tone}`}>{notice.msg}</div>
            )}
            {!!state?.out_of_stock?.length && (
              <div className="p-alert warning">
                <span>
                  Hết trên kệ: {state.out_of_stock.join(", ")}. Đơn cần các vật
                  này sẽ bỏ chúng khỏi kế hoạch.
                </span>
                <div className="p-row">
                  <button
                    type="button"
                    className="p-btn sm"
                    disabled={busy}
                    onClick={restock}
                  >
                    Dựng lại cảnh (nhập lại hàng)
                  </button>
                </div>
              </div>
            )}
          </section>

          <section className="p-card">
            <div className="p-card-head">
              <h2 className="p-card-title">
                <Wand2 size={16} /> Dựng cảnh
              </h2>
            </div>
            <div>
              <div className="p-label">Bố cục kệ</div>
              <div className="p-row">
                {catalog?.presets.map((p) => (
                  <button
                    key={p.id}
                    className={`p-btn sm ${preset === p.id ? "selected" : ""}`}
                    disabled={busy}
                    onClick={() => setPreset(p.id)}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>
            <div>
              <div className="p-label">Nhiễu theo suite</div>
              <div className="p-chips">
                {catalog?.suites.map((s) => (
                  <button
                    key={s.id}
                    className={`p-chip ${suite === s.id ? "selected" : ""}`}
                    disabled={busy}
                    title={s.description}
                    onClick={() => setSuite(s.id)}
                  >
                    <b>{s.id}</b>
                    <span>{s.label}</span>
                  </button>
                ))}
              </div>
              <p className="p-card-desc" style={{ marginTop: 6 }}>
                {catalog?.suites.find((s) => s.id === suite)?.description}
              </p>
            </div>
            <div>
              <div className="p-label">Mức nhiễu</div>
              <div className="p-row">
                {catalog?.levels.map((l) => (
                  <button
                    key={l.id}
                    className={`p-btn sm ${level === l.id ? "selected" : ""}`}
                    disabled={busy || suite === "E01"}
                    onClick={() => setLevel(l.id)}
                  >
                    {l.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="p-row">
              <button
                className="p-btn primary"
                disabled={busy || !online}
                onClick={() =>
                  act("/scene", { preset, suite, level }, "Đang dựng cảnh")
                }
              >
                <Wand2 size={14} /> Dựng cảnh
              </button>
              {state?.scene && Object.keys(state.scene.values).length > 0 && (
                <span className="p-card-desc">
                  Hiện tại:{" "}
                  {Object.entries(state.scene.values)
                    .filter(([, v]) => v !== 50)
                    .map(([k, v]) => `${k} ${v}`)
                    .join(", ") || "giá trị chuẩn"}
                </span>
              )}
            </div>
          </section>
        </div>
      </div>

      <div className="p-grid">
        <section className="p-card">
          <div className="p-card-head">
            <h2 className="p-card-title">
              <ScrollText size={16} /> Nhật ký
            </h2>
            <span className="p-card-desc">{events.length} sự kiện</span>
          </div>
          <div className="p-log" ref={logRef}>
            {events.length === 0 && (
              <div className="p-empty">Chưa có sự kiện</div>
            )}
            {events.map((e) => (
              <div key={e.seq} className={`p-log-line ${e.kind}`}>
                <span className="t">{e.t.toFixed(0)}s</span>
                <span className="k">{e.kind}</span>
                <span>{e.kind === "phase" ? phaseText(e.msg) : e.msg}</span>
              </div>
            ))}
          </div>
        </section>

        <section className="p-card">
          <div className="p-card-head">
            <h2 className="p-card-title">
              <PackageSearch size={16} /> Kệ và thùng
            </h2>
            <Badge>
              {state?.stock.filter((s) => s.slot === "front").length ?? 0} vật
              gắp được
            </Badge>
          </div>
          <div className="p-shelf">
            {Array.from({ length: catalog?.shelf.rows ?? 4 }, (_, r) =>
              Array.from({ length: catalog?.shelf.cols ?? 2 }, (_, c) => {
                const key = `${r + 1}-${c + 1}`;
                const here =
                  state?.stock.filter(
                    (s) => s.bin[0] === r + 1 && s.bin[1] === c + 1,
                  ) ?? [];
                const isTarget =
                  targetBin && targetBin[0] === r + 1 && targetBin[1] === c + 1;
                return (
                  <div
                    key={key}
                    className={`p-bin ${unserved.has(key) ? "unserved" : ""} ${isTarget ? "target" : ""}`}
                  >
                    <div className="p-bin-head">
                      Hàng {r + 1}, cột {c + 1}
                      {unserved.has(key) && " · tay không với tới"}
                    </div>
                    <div className="p-row">
                      {here.map((s) => (
                        <Badge
                          key={s.copy ?? s.item}
                          tone={s.slot === "front" ? "" : "warning"}
                        >
                          {s.label}
                          {s.slot === "behind" && " (sau)"}
                        </Badge>
                      ))}
                    </div>
                  </div>
                );
              }),
            )}
          </div>
          <div>
            <div className="p-label">Thùng giao hàng</div>
            <div className="p-row">
              {state?.tote.length ? (
                state.tote.map((t) => (
                  <Badge key={t.item} tone="success">
                    {t.label}
                  </Badge>
                ))
              ) : (
                <span className="p-card-desc">Trống</span>
              )}
            </div>
          </div>
          {!!state?.history.length && (
            <div>
              <div className="p-label">Đơn đã chạy</div>
              <div className="p-row">
                {state.history
                  .slice()
                  .reverse()
                  .map((h) => (
                    <Badge
                      key={h.id}
                      tone={h.placed === h.n ? "success" : "warning"}
                    >
                      {h.text}: {h.placed}/{h.n}
                    </Badge>
                  ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
