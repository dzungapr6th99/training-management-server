"use client";

import { Button } from "@/components/app";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

/** Cấu hình policy từ `GET /api/train-configs` (preset của Dũng, #88): mode, khối fine-tune, tham số. */
export type PolicyValue = string | number | boolean;
export type PolicyMode = {
  id: string;
  name: string;
  recommended?: boolean | null;
  defaults: Record<string, PolicyValue>;
  modules?: Record<string, boolean>;
  smoke?: Record<string, PolicyValue>;
};
export type PolicyParam = {
  key: string;
  label: string;
  type: "str" | "int" | "float" | "bool" | "select";
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  hint?: string;
};
export type Policy = {
  id: string;
  name: string;
  description: string;
  runner?: string;
  modes: PolicyMode[];
  architecture: { key: string; label: string }[];
  params: PolicyParam[];
};
export type PolicyChoice = {
  mode_id: string | null;
  modules: Record<string, boolean> | null;
  params: Record<string, PolicyValue> | null;
};
export const NO_POLICY_CHOICE: PolicyChoice = { mode_id: null, modules: null, params: null };

/** Runner nhận danh sách episode (lọc DR / giữ lại validation), như `SUBSET_RUNNERS` của backend. */
export const SUBSET_RUNNERS = new Set(["lerobot", "groot_native"]);
/** Runner chạy được lấy mẫu theo khâu (`phase_train.py` của LeRobot, TurboVLA). */
export const PHASE_RUNNERS = new Set(["lerobot"]);
/** Số bước, batch, learning rate, lưu checkpoint đặt ở "Mức huấn luyện" của form, không lặp ở đây. */
const FORM_KEYS = new Set(["steps", "batch_size", "lr", "save_steps"]);

export function defaultMode(policy: Policy | undefined): PolicyMode | undefined {
  return policy?.modes.find((m) => m.recommended) ?? policy?.modes[0];
}

/**
 * Preset và tham số của policy, gộp từ form huấn luyện ở lab vào form Copilot. Mọi giá trị chỉ ghi đè preset: để trống
 * là theo preset. Chạy thử (`smoke`) đổi luôn số bước / batch của form qua `onSmoke`.
 */
export function PolicyConfigPanel({
  policy,
  value,
  onChange,
  onSmoke,
}: {
  policy: Policy;
  value: PolicyChoice;
  onChange: (next: PolicyChoice) => void;
  onSmoke?: (values: Record<string, PolicyValue>) => void;
}) {
  const mode = policy.modes.find((m) => m.id === value.mode_id) ?? defaultMode(policy);
  const params = policy.params.filter((p) => !FORM_KEYS.has(p.key));
  const setParam = (key: string, v: PolicyValue | undefined) => {
    const next = { ...value.params };
    if (v === undefined) delete next[key];
    else next[key] = v;
    onChange({ ...value, mode_id: value.mode_id ?? mode?.id ?? null, params: Object.keys(next).length ? next : null });
  };

  return (
    <div className="grid gap-3">
      {policy.modes.length ? (
        <div className="grid gap-1.5 sm:max-w-sm">
          <Label htmlFor="policy-mode">Preset của policy</Label>
          <Select
            value={mode?.id ?? ""}
            onValueChange={(id) => onChange({ mode_id: id, modules: null, params: null })}
          >
            <SelectTrigger id="policy-mode"><SelectValue placeholder="Mặc định" /></SelectTrigger>
            <SelectContent>
              {policy.modes.map((m) => (
                <SelectItem key={m.id} value={m.id}>{m.name}{m.recommended ? " (khuyến nghị)" : ""}</SelectItem>
              ))}
            </SelectContent>
          </Select>
          {mode?.smoke && onSmoke ? (
            <Button
              type="button"
              onClick={() => {
                const { steps, batch_size, ...rest } = mode.smoke ?? {};
                onChange({ mode_id: mode.id, modules: null, params: Object.keys(rest).length ? rest : null });
                onSmoke({ ...(steps !== undefined ? { steps } : {}), ...(batch_size !== undefined ? { batch_size } : {}) });
              }}
            >
              Áp dụng cấu hình chạy thử
            </Button>
          ) : null}
        </div>
      ) : null}

      {policy.architecture.length ? (
        <fieldset className="grid gap-1.5">
          <legend className="mb-1 text-sm font-medium">Khối được fine-tune</legend>
          <div className="flex flex-wrap gap-x-5 gap-y-1.5">
            {policy.architecture.map((m) => (
              <label className="flex items-center gap-2 text-sm" key={m.key}>
                <input
                  type="checkbox"
                  className="accent-primary"
                  checked={value.modules?.[m.key] ?? Boolean(mode?.modules?.[m.key])}
                  onChange={(e) =>
                    onChange({ ...value, mode_id: value.mode_id ?? mode?.id ?? null, modules: { ...value.modules, [m.key]: e.target.checked } })
                  }
                />
                {m.label}
              </label>
            ))}
          </div>
        </fieldset>
      ) : null}

      {params.length ? (
        <div className="grid gap-3 sm:grid-cols-2">
          {params.map((p) => {
            const v = value.params?.[p.key] ?? mode?.defaults[p.key];
            const numeric = p.type === "int" || p.type === "float";
            return (
              <label key={p.key} className="grid gap-1 text-sm">
                <span>{p.label}</span>
                {p.type === "bool" ? (
                  <input
                    className="justify-self-start accent-primary"
                    type="checkbox"
                    checked={Boolean(v)}
                    onChange={(e) => setParam(p.key, e.target.checked)}
                  />
                ) : p.type === "select" ? (
                  <select
                    className="rounded-md border bg-background p-2"
                    value={String(v ?? "")}
                    onChange={(e) => setParam(p.key, e.target.value || undefined)}
                  >
                    <option value="">Theo preset</option>
                    {p.options?.map((o) => <option key={o}>{o}</option>)}
                  </select>
                ) : (
                  <Input
                    type={numeric ? "number" : "text"}
                    value={String(v ?? "")}
                    min={p.min}
                    max={p.max}
                    step={p.type === "float" ? "any" : p.step}
                    onChange={(e) =>
                      setParam(p.key, e.target.value === "" ? undefined : numeric ? e.target.valueAsNumber : e.target.value)
                    }
                  />
                )}
                {p.hint ? <span className="text-xs text-muted-foreground">{p.hint}</span> : null}
              </label>
            );
          })}
        </div>
      ) : null}
      <span className="text-xs text-muted-foreground">
        Số bước, batch, learning rate và lưu checkpoint đặt ở &quot;Mức huấn luyện&quot; bên dưới.
      </span>
    </div>
  );
}
