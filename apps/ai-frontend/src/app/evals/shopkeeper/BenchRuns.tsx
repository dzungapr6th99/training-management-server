import type { components } from "@/lib/api/schema";

import { ITEM_NAMES } from "./BenchRunForm";

type Run = Omit<components["schemas"]["Shop2BenchRun"], "wilson95"> & { wilson95: number[] | null };
type Stage = {
  request?: number; target?: string; side?: string; grasp?: string; task?: string; success?: boolean;
  fc?: string | null; fail_step?: string | null; cause?: string | null; stopped_early?: boolean; sim_s?: number;
  lifted_m?: number | null; tilt_deg?: number | null; others_moved_m?: number; phases?: [string, number][];
  error?: string | null;
};
type Light = { band: string; warm: boolean; dome_intensity: number; dome_kelvin: number; key_intensity: number;
  key_elev_deg: number } | null;

const pct = (k: number, n: number) => (n ? `${k}/${n} (${Math.round((100 * k) / n)}%)` : "–");
const STEP: Record<string, string> = {
  reach: "tiếp cận", grasp: "gắp", lift: "nhấc", carry: "mang", place: "đặt xuống", release: "thả tay",
};
const FC: Record<string, string> = {
  FC01: "gắp nhầm món", FC02: "gắp trượt", FC03: "không chạm tới món", FC05: "rơi khi đang mang",
  FC06: "làm xê dịch món khác", FC07: "đặt xuống hỏng (đổ / rơi)", FC08: "hết giờ / đứng yên",
};
const lightText = (l: Light) => !l ? "ánh sáng như train"
  : `${l.band === "test" ? "cực" : "khác"}${l.warm ? ", vàng" : ""}: dome ${l.dome_intensity} @ ${l.dome_kelvin} K, `
    + `key ${l.key_intensity} @ ${l.key_elev_deg}°`;

export function BenchRuns({ runs }: { runs: Run[] }) {
  return (
    <>
      {runs.map((run) => {
        const sides = ["left", "right"];
        const items = [...new Set(run.item_arm.map((c) => String(c.item)))];
        const cell = (item: string, side: string) => run.item_arm.find((c) => c.item === item && c.side === side);
        return (
          <article key={run.name} className="rounded border p-4">
            <h2 className="break-all font-semibold">{run.name}</h2>
            <p className="text-sm text-muted-foreground">
              Benchmark {run.benchmark?.version}/{run.benchmark?.split} · {run.profile} {run.version} ·{" "}
              {run.transport === "jetson" ? "model trên Jetson" : "máy này"} · {run.success}/{run.valid} cảnh đạt ·{" "}
              {run.cases - run.valid} không hợp lệ
              {run.wilson95 && ` · Wilson 95% ${Math.round(run.wilson95[0] * 100)}–${Math.round(run.wilson95[1] * 100)}%`}
              {run.report && <> · báo cáo <code>{run.report}</code></>}
            </p>
            <div className="mt-3 grid gap-4 md:grid-cols-3">
              <table className="text-left text-sm">
                <thead><tr><th>Suite</th><th>Đạt</th><th>Dừng sớm</th><th>Sim TB</th></tr></thead>
                <tbody>
                  {run.suites.map((s) => (
                    <tr key={String(s.suite)} className="border-t">
                      <td>{String(s.suite)}</td><td>{pct(Number(s.success), Number(s.cases))}</td>
                      <td>{String(s.early_stops)}/{String(s.requests)}</td><td>{String(s.sim_s_mean)} s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <table className="text-left text-sm">
                <thead><tr><th>Món (mọi yêu cầu)</th><th>Tay trái</th><th>Tay phải</th></tr></thead>
                <tbody>
                  {items.map((item) => (
                    <tr key={item} className="border-t">
                      <td>{ITEM_NAMES[item] ?? item}</td>
                      {sides.map((sd) => {
                        const c = cell(item, sd);
                        return <td key={sd}>{c ? pct(Number(c.success), Number(c.requests)) : "–"}</td>;
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
              <table className="text-left text-sm">
                <thead><tr><th>Lớp lỗi</th><th>Bước</th><th>Số lần</th></tr></thead>
                <tbody>
                  {run.failures.map((f) => (
                    <tr key={`${f.fc}-${f.step}`} className="border-t">
                      <td>{String(f.fc)} {FC[String(f.fc)] ?? String(f.name)}</td>
                      <td>{STEP[String(f.step)] ?? String(f.step)}</td><td>{String(f.count)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <details className="mt-3">
              <summary className="cursor-pointer text-sm">Từng cảnh ({run.rows.length})</summary>
              <div className="mt-2 grid gap-2">
                {run.rows.map((row) => (
                  <div key={String(row.case)} className="rounded border p-2 text-sm">
                    <div className="font-medium">
                      {String(row.case)} · {row.success ? "ĐẠT" : row.valid ? "KHÔNG ĐẠT" : "KHÔNG HỢP LỆ"} · seed{" "}
                      {String(row.seed)} · {lightText(row.light as Light)} · {String(row.requests_done)}/
                      {String(row.requests)} yêu cầu · {Math.round(Number(row.wall_s))} s
                    </div>
                    {(row.stages as Stage[]).map((s) => (
                      <div key={s.request} className="mt-1 border-l-2 pl-2">
                        <div>
                          Yêu cầu {s.request}: {ITEM_NAMES[s.target ?? ""] ?? s.target}, tay{" "}
                          {s.side === "left" ? "trái" : "phải"}, gắp {s.grasp === "top" ? "từ trên" : "từ bên"} ·{" "}
                          {s.success ? "đạt" : <b>{s.fc} {FC[s.fc ?? ""] ?? ""} ở bước {STEP[s.fail_step ?? ""] ?? s.fail_step}: {s.cause}</b>}
                          {s.stopped_early && " · dừng sớm"} · {s.sim_s} s sim
                        </div>
                        <div className="text-muted-foreground">Prompt: “{s.task}”</div>
                        <div className="text-muted-foreground">
                          Nâng {Math.round(100 * (s.lifted_m ?? 0))} cm · nghiêng {s.tilt_deg ?? "–"}° · món khác xê dịch{" "}
                          {(100 * (s.others_moved_m ?? 0)).toFixed(1)} cm · các bước:{" "}
                          {(s.phases ?? []).map(([p, t]) => `${STEP[p] ?? p} ${t}s`).join(" → ")}
                          {s.error && ` · lỗi: ${s.error}`}
                        </div>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </details>
          </article>
        );
      })}
    </>
  );
}
