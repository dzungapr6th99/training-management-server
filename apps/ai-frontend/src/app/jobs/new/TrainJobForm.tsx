"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { Button, Notice } from "@/components/app";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useUseDenied } from "@/lib/access";
import { api, errorMessage, type Schema } from "@/lib/api/client";
import { cn } from "@/lib/utils";
import { GrootWeightsUpload } from "./GrootWeightsUpload";

type DatasetOption = {
  id: string;
  robot: string | null | undefined;
  episodes: number | null | undefined;
  features?: Schema<"DatasetFeature">[] | null;
  /** Nhãn kiểm tra dữ liệu không đạt (từ backend); có thì không chọn được (UI flow v5: sửa dữ liệu trước). */
  blocked: string | null;
  /** ADR-015: train trên bộ validation chỉ cảnh báo, không chặn. */
  split?: "train" | "validation" | null;
  state_dim?: number | null;
  action_dim?: number | null;
};
/** Checkpoint có thể làm điểm bắt đầu khi huấn luyện tiếp (ADR-016). */
type CheckpointOption = {
  id: string;
  model_type: "act" | "smolvla" | "turbovla" | "groot";
  robot?: string | null;
  state_dim?: number | null;
  action_dim?: number | null;
  status?: string | null;
};
type TrainJobRequest = Schema<"TrainJobRequest"> & { steps: number; batch_size: number };
type PolicyValue = string | number | boolean;
type PolicyMode = {
  id: string; name: string; recommended?: boolean;
  defaults: Record<string, PolicyValue>;
  modules?: Record<string, boolean>;
  smoke?: Record<string, PolicyValue>;
};
type PolicyParam = {
  key: string; label: string; type: "str" | "int" | "float" | "bool" | "select";
  min?: number; max?: number; step?: number; options?: string[]; hint?: string;
};
type Policy = {
  id: string; name: string; description: string; modes: PolicyMode[];
  architecture: { key: string; label: string }[];
  params: PolicyParam[];
};
type Preview = { cmd_str: string; warnings: string[] };

const MODELS = [
  { value: "smolvla", label: "SmolVLA", note: "Model ngôn ngữ–thị giác nhỏ, tinh chỉnh từ model nền; nhận câu lệnh" },
  { value: "act", label: "ACT", note: "Huấn luyện từ đầu, nhanh hơn; không nhận câu lệnh" },
  {
    value: "turbovla",
    label: "TurboVLA",
    note: "Model ngôn ngữ–thị giác nhẹ (DINOv3 + BERT), học từ encoder nền; nhận câu lệnh, train nhanh hơn SmolVLA",
  },
] as const;

/**
 * Form chạy huấn luyện. Giới hạn ô nhập theo backend cũ (`jobs.build_train`): tên run 3–60 ký tự chữ / số / _ / -,
 * số bước và batch ≥ 1; mức trần tùy máy chạy (STUDIO_TRAIN_MAX_STEPS / _BATCH, mặc định 200000 / 64) do backend
 * kiểm và trả lý do khi vượt; form hiện nguyên câu đó.
 * Bắt buộc tick xác nhận dùng GPU trước khi gửi (HITL, constitution I).
 */
export function TrainJobForm({
  datasets,
  checkpoints = [],
  initialInit,
  initialRobot,
  initialDataset,
}: {
  datasets: DatasetOption[];
  checkpoints?: CheckpointOption[];
  initialInit?: string;
  initialRobot?: string;
  initialDataset?: string;
}) {
  const router = useRouter();
  const start = checkpoints.find((c) => c.id === initialInit);
  const robotChoices = [...new Set(datasets.flatMap((dataset) => dataset.robot ? [dataset.robot] : []))].sort();
  const [robot, setRobot] = useState(initialRobot || start?.robot || "all");
  const robotDatasets = datasets.filter((dataset) => robot === "all" || dataset.robot === robot);
  const [form, setForm] = useState<TrainJobRequest>({
    dataset_id: (robotDatasets.find((d) => !d.blocked && d.id === initialDataset)
      ?? robotDatasets.find((d) => !d.blocked))?.id ?? "",
    model_type: start?.model_type ?? "smolvla",
    steps: 20000,
    batch_size: 8,
    run_name: "",
    init_model_id: start?.id ?? null,
    target: "runner",
  });
  // Huấn luyện tiếp: chỉ checkpoint cùng số chiều với dataset đang chọn (backend kiểm lại cả loại model).
  const ds = datasets.find((d) => d.id === form.dataset_id);
  const fits = (c: CheckpointOption) =>
    (!ds?.robot || !c.robot || c.robot === ds.robot) &&
    (!ds?.state_dim || !c.state_dim || ds.state_dim === c.state_dim) &&
    (!ds?.action_dim || !c.action_dim || ds.action_dim === c.action_dim);
  const choices = checkpoints.filter((checkpoint) => checkpoint.model_type !== "groot" && fits(checkpoint));
  const grootCheckpoints = checkpoints.filter((checkpoint) => checkpoint.model_type === "groot" && fits(checkpoint));
  const parent = checkpoints.find((c) => c.id === form.init_model_id);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [policies, setPolicies] = useState<Policy[]>([]);
  const [grootWeights, setGrootWeights] = useState<Record<"groot" | "cosmos", boolean> | null>(null);
  const [customGroot, setCustomGroot] = useState(start?.model_type === "groot");
  const groot = form.model_type === "groot";
  const canPickInputs = form.target !== "colab" && (groot || ["act", "smolvla"].includes(form.model_type ?? ""));
  const datasetInputs = (ds?.features ?? []).filter((feature) => feature.key !== "observation.state");
  const defaultVideo = "observation.images.camera1";
  const defaultInputs = datasetInputs.some((f) => f.key === defaultVideo)
    ? [defaultVideo]
    : datasetInputs.filter((f) => f.kind === "video").map((f) => f.key);
  const selectedInputs = form.inputs ?? defaultInputs;
  const missingVideo = form.inputs != null && !datasetInputs.some((f) => f.kind === "video" && selectedInputs.includes(f.key));
  const invalidGrootSource = groot && customGroot && (!parent || !fits(parent));
  const [policyError, setPolicyError] = useState<string | null>(null);
  const [preview, setPreview] = useState<{ form: TrainJobRequest; result: Preview } | null>(null);
  const denied = useUseDenied("dataset", [form.dataset_id]);
  const policy = policies.find((config) => config.id === form.model_type);
  const mode = policy?.modes.find((item) => item.id === form.mode_id)
    ?? policy?.modes.find((item) => item.recommended) ?? policy?.modes[0];

  useEffect(() => {
    let active = true;
    api.GET("/api/train-configs")
      .then(({ data, error }) => {
        if (!active) return;
        if (error || !data) setPolicyError(errorMessage(error, "Không tải được preset policy"));
        else {
          const result = data as { configs: Policy[]; groot_weights?: Record<"groot" | "cosmos", boolean> };
          setPolicies(result.configs);
          setGrootWeights(result.groot_weights ?? null);
        }
      })
      .catch(() => { if (active) setPolicyError("Không tải được preset policy"); });
    return () => { active = false; };
  }, []);

  function choosePolicy(model: string, mode?: PolicyMode, smoke = false) {
    if (model !== form.model_type) setCustomGroot(false);
    const modes = policies.find((config) => config.id === model)?.modes;
    const selected = mode ?? modes?.find((item) => item.recommended) ?? modes?.[0];
    const values = { ...selected?.defaults, ...(smoke ? selected?.smoke : undefined) };
    const { steps, batch_size, ...params } = values;
    setForm((current) => ({
      ...current,
      model_type: model,
      inputs: model === current.model_type ? current.inputs : null,
      init_model_id: model === current.model_type ? current.init_model_id : null,
      mode_id: selected?.id ?? null,
      steps: typeof steps === "number" ? steps : 20000,
      batch_size: typeof batch_size === "number" ? batch_size : 8,
      params: smoke ? params : null,
      modules: null,
    }));
  }

  function updateParam(key: string, value: PolicyValue | undefined) {
    setForm((current) => ({ ...current, params: { ...current.params, [key]: value } }));
  }

  async function showPreview() {
    setBusy(true);
    setError(null);
    setPreview(null);
    try {
      const { data, error } = await api.POST("/api/jobs/train/preview", {
        body: { ...form, run_name: form.run_name || "preview_run" },
      });
      if (error || !data) setError(errorMessage(error, "Không tạo được lệnh huấn luyện"));
      else setPreview({ form, result: data as Preview });
    } catch {
      setError("Mất kết nối tới backend");
    } finally {
      setBusy(false);
    }
  }

  async function prepareGrootDataset() {
    setBusy(true);
    setError(null);
    try {
      const result = await api.POST("/api/jobs/prepare-groot", { body: { dataset_id: form.dataset_id } });
      const job = result.data as { id?: number } | undefined;
      if (result.response.ok && job?.id) router.push(`/jobs/${job.id}`);
      else setError(errorMessage(result.error, "Không tạo được job chuyển đổi dataset GR00T"));
    } catch {
      setError("Mất kết nối tới backend");
    } finally {
      setBusy(false);
    }
  }

  function set<K extends keyof TrainJobRequest>(key: K, value: TrainJobRequest[K]) {
    setForm((f) => ({ ...f, [key]: value }));
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    const { data, error: err } = await api
      .POST("/api/jobs/train", { body: form })
      .catch(() => ({ data: undefined, error: { detail: "Mất kết nối tới backend" } }));
    setBusy(false);
    if (err || !data) {
      setError(errorMessage(err, "Backend không nhận job"));
      return;
    }
    router.push(`/jobs/${data.id}`);
  }

  return (
    <form className="grid gap-5" onSubmit={submit}>
      <div className="grid gap-1.5">
        <Label htmlFor="train-robot">Robot huấn luyện</Label>
        <Select value={robot} onValueChange={(id) => {
          setRobot(id);
          setPreview(null);
          setForm((current) => ({
            ...current,
            inputs: null,
            dataset_id: datasets.find((dataset) => !dataset.blocked && (id === "all" || dataset.robot === id))?.id ?? "",
            init_model_id: null,
          }));
        }}>
          <SelectTrigger id="train-robot"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value="all">Tất cả robot</SelectItem>
            {[...new Set([...robotChoices, ...(robot === "all" ? [] : [robot])])].map((id) => (
              <SelectItem value={id} key={id}>{id}</SelectItem>
            ))}
          </SelectContent>
        </Select>
        {!robotDatasets.length && <Notice>Robot này chưa có dataset. Thêm dataset để bắt đầu huấn luyện.</Notice>}
      </div>
      <div className="grid gap-1.5">
        <Label htmlFor="dataset">Dataset</Label>
        <Select value={form.dataset_id} onValueChange={(v) => {
          const next = datasets.find((dataset) => dataset.id === v);
          setForm((current) => ({
            ...current, dataset_id: v, inputs: null,
            init_model_id: parent?.robot && next?.robot && parent.robot !== next.robot ? null : current.init_model_id,
          }));
        }} required>
          <SelectTrigger id="dataset" className="w-full">
            <SelectValue placeholder="Chọn dataset" />
          </SelectTrigger>
          <SelectContent>
            {robotDatasets.map((d) => (
              <SelectItem key={d.id} value={d.id} disabled={Boolean(d.blocked)}>
                <span className="mono">{d.id}</span>
                <span className="text-muted-foreground">
                  {d.robot ?? "—"} · {d.episodes ?? "?"} episode{d.split === "validation" ? " · validation" : ""}
                  {d.blocked ? ` · bị chặn: ${d.blocked}` : ""}
                </span>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      {canPickInputs && datasetInputs.length > 0 ? (
        <fieldset className="grid gap-2 rounded-xl border p-4">
          <legend className="px-1 text-sm font-medium">Đầu vào</legend>
          <p className="text-sm text-muted-foreground">State khớp luôn được dùng.</p>
          {datasetInputs.map((feature) => (
            <label className="flex items-start gap-2 text-sm" key={feature.key}>
              <input
                className="mt-1 accent-primary"
                type="checkbox"
                checked={selectedInputs.includes(feature.key)}
                disabled={feature.kind === "vector" && (!groot && (form.model_type !== "act" || !!form.init_model_id))}
                onChange={(event) => {
                  const inputs = event.target.checked
                    ? [...selectedInputs, feature.key]
                    : selectedInputs.filter((key) => key !== feature.key);
                  set("inputs", inputs);
                }}
              />
              <span>
                <span className="mono">{feature.key}</span> · {feature.kind} · {feature.shape.join(" × ")}
                <span className="block text-xs text-muted-foreground">
                  {feature.generator
                    ? `Sinh từ ${feature.derived_from?.join(", ")} bằng ${feature.generator}`
                    : feature.sensors?.join(", ") || "Chưa rõ nguồn"}
                </span>
              </span>
            </label>
          ))}
          {form.model_type === "smolvla" && datasetInputs.some((f) => f.kind === "vector")
            ? <p className="text-xs text-muted-foreground">Vector bổ sung dùng với GR00T native hoặc ACT.</p> : null}
          {missingVideo ? <Notice tone="warn">Chọn ít nhất một đầu vào video.</Notice> : null}
          {form.inputs != null ? <div><Button type="button" onClick={() => set("inputs", null)}>Dùng mặc định</Button></div> : null}
        </fieldset>
      ) : null}

      {!groot && <fieldset className="grid gap-1.5">
        <legend className="mb-1.5 text-sm font-medium">Bắt đầu từ</legend>
        <label className="flex items-start gap-1.5 text-sm">
          <input
            type="radio"
            name="init"
            checked={!form.init_model_id}
            onChange={() => set("init_model_id", null)}
            className="mt-1 accent-primary"
          />
          <span>Mặc định: ACT huấn luyện từ đầu, SmolVLA tinh chỉnh từ model nền, TurboVLA học từ encoder nền</span>
        </label>
        <label className="flex items-start gap-1.5 text-sm">
          <input
            type="radio"
            name="init"
            checked={Boolean(form.init_model_id)}
            disabled={choices.length === 0}
            onChange={() => {
              const c = choices[0];
              if (c) setForm((f) => ({ ...f, init_model_id: c.id, model_type: c.model_type, inputs: null, mode_id: null, params: null, modules: null }));
            }}
            className="mt-1 accent-primary"
          />
          <span>
            Huấn luyện tiếp từ một checkpoint có sẵn (thuộc cùng model, xem ở trang model)
            {choices.length === 0 ? <span className="muted"> · không có checkpoint khớp số chiều dataset này</span> : null}
          </span>
        </label>
        {form.init_model_id ? (
          <div className="grid gap-1 pl-6">
            <select
              className="rounded border bg-background px-2 py-1.5 text-sm"
              value={form.init_model_id}
              onChange={(e) => {
                const c = checkpoints.find((x) => x.id === e.target.value);
                if (c) setForm((f) => ({ ...f, init_model_id: c.id, model_type: c.model_type, inputs: null, mode_id: null, params: null, modules: null }));
              }}
            >
              {(parent && !choices.includes(parent) ? [parent, ...choices] : choices).map((c) => (
                <option key={c.id} value={c.id}>
                  {c.id} · {c.model_type} · {c.state_dim ?? "?"}/{c.action_dim ?? "?"}
                </option>
              ))}
            </select>
            {parent && !fits(parent) ? (
              <span className="inline-error text-xs">
                Checkpoint {parent.id} ({parent.state_dim}/{parent.action_dim}) không khớp số chiều dataset đang chọn.
              </span>
            ) : (
              <span className="muted text-xs">
                Kiến trúc theo checkpoint ({parent?.model_type}). Run mới nối vào cùng model; thống kê chuẩn hóa phải lấy
                từ dataset mới, kiểm tra tĩnh sẽ so lại.
              </span>
            )}
          </div>
        ) : null}
      </fieldset>}

      <fieldset className="grid gap-1.5" disabled={!groot && Boolean(form.init_model_id)}>
        <legend className="mb-1.5 text-sm font-medium">Kiến trúc</legend>
        <div className="grid gap-2 sm:grid-cols-2">
          {[...MODELS, ...policies.filter((config) => !MODELS.some((model) => model.value === config.id))
            .map((config) => ({ value: config.id, label: config.name, note: config.description }))].map((m) => {
            const on = form.model_type === m.value;
            return (
              <label
                key={m.value}
                className={cn(
                  "flex cursor-pointer gap-3 rounded-lg border p-3 text-sm transition-colors hover:bg-muted/50",
                  on && "border-primary bg-primary/5",
                )}
              >
                <input
                  type="radio"
                  name="model_type"
                  value={m.value}
                  checked={on}
                  onChange={() => choosePolicy(m.value)}
                  className="mt-0.5 accent-primary"
                />
                <span className="grid gap-0.5">
                  <span className="font-medium">{m.label}</span>
                  <span className="text-xs text-muted-foreground">{m.note}</span>
                </span>
              </label>
            );
          })}
        </div>
      </fieldset>

      {policyError ? <Notice tone="warn">{policyError}</Notice> : null}
      {groot && (
        <div className="grid gap-2">
          <fieldset className="grid gap-2">
            <legend className="mb-1.5 text-sm font-medium">Nguồn trọng số</legend>
            <label className="flex gap-2 text-sm">
              <input type="radio" name="groot-source" checked={!customGroot}
                onChange={() => { setCustomGroot(false); set("init_model_id", null); }} />
              Mặc định · NVIDIA GR00T N1.7-3B
            </label>
            <label className="flex gap-2 text-sm">
              <input type="radio" name="groot-source" checked={customGroot}
                onChange={() => { setCustomGroot(true); set("init_model_id", grootCheckpoints[0]?.id ?? null); }} />
              Tùy chỉnh · Checkpoint GR00T
            </label>
            {customGroot && <label className="grid gap-1 text-sm">Checkpoint GR00T
              <select className="rounded border bg-background px-2 py-1.5" value={form.init_model_id ?? ""}
                onChange={(event) => set("init_model_id", event.target.value || null)}>
                <option value="">{grootCheckpoints.length ? "Chọn checkpoint" : "Chưa có checkpoint tương thích"}</option>
                {grootCheckpoints.map((checkpoint) => <option key={checkpoint.id} value={checkpoint.id}>{checkpoint.id}</option>)}
              </select>
            </label>}
          </fieldset>
          {grootWeights && (["groot", "cosmos"] as const)
            .filter((component) => !grootWeights[component] && (component === "cosmos" || !customGroot))
            .map((component) => (
              <GrootWeightsUpload key={component} component={component}
                onInstalled={() => setGrootWeights((current) => current && { ...current, [component]: true })} />
            ))}
        </div>
      )}
      {policy?.modes.length && (groot || !form.init_model_id) ? (
        <div className="grid gap-1.5">
          <Label htmlFor="policy-mode">Preset huấn luyện</Label>
          <Select value={form.mode_id ?? ""} onValueChange={(value) => choosePolicy(policy.id, policy.modes.find((mode) => mode.id === value))}>
            <SelectTrigger id="policy-mode"><SelectValue placeholder="Mặc định" /></SelectTrigger>
            <SelectContent>
              {policy.modes.map((mode) => <SelectItem key={mode.id} value={mode.id}>{mode.name}</SelectItem>)}
            </SelectContent>
          </Select>
          {mode?.smoke ? (
            <Button type="button" onClick={() => choosePolicy(policy.id, mode, true)}>Áp dụng cấu hình chạy thử</Button>
          ) : null}
        </div>
      ) : null}

      {policy && mode && (groot || !form.init_model_id) ? (
        <details className="rounded-lg border p-3">
          <summary className="cursor-pointer text-sm font-medium">Tham số policy</summary>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            {policy.architecture.map((module) => (
              <label className="flex items-center gap-2 text-sm" key={module.key}>
                <input type="checkbox" checked={form.modules?.[module.key] ?? Boolean(mode.modules?.[module.key])}
                  onChange={(event) => set("modules", { ...form.modules, [module.key]: event.target.checked })} />
                Fine-tune {module.label}
              </label>
            ))}
            {policy.params.filter((param) => !["steps", "batch_size"].includes(param.key)).map((param) => {
              const value = form.params?.[param.key] ?? mode.defaults[param.key];
              const numeric = param.type === "int" || param.type === "float";
              return (
                <label key={param.key} className="grid gap-1 text-sm">
                  <span>{param.label}</span>
                  {param.type === "bool" ? (
                    <input className="justify-self-start" type="checkbox" checked={Boolean(value)}
                      onChange={(event) => updateParam(param.key, event.target.checked)} />
                  ) : param.type === "select" ? (
                    <select className="rounded-md border bg-background p-2" value={String(value ?? "")}
                      onChange={(event) => updateParam(param.key, event.target.value || undefined)}>
                      <option value="">Mặc định</option>
                      {param.options?.map((option) => <option key={option}>{option}</option>)}
                    </select>
                  ) : (
                    <Input type={numeric ? "number" : "text"} value={String(value ?? "")}
                      min={param.min} max={param.max} step={param.type === "float" ? "any" : param.step}
                      onChange={(event) => updateParam(param.key, event.target.value === "" ? undefined
                        : numeric ? event.target.valueAsNumber : event.target.value)} />
                  )}
                  {param.hint ? <span className="text-xs text-muted-foreground">{param.hint}</span> : null}
                </label>
              );
            })}
          </div>
        </details>
      ) : null}
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="grid gap-1.5">
          <Label htmlFor="steps">Số bước</Label>
          <Input
            id="steps"
            type="number"
            min={1}
            value={form.steps}
            onChange={(e) => set("steps", Number(e.target.value))}
            required
          />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="batch">Batch</Label>
          <Input
            id="batch"
            type="number"
            min={1}
            value={form.batch_size}
            onChange={(e) => set("batch_size", Number(e.target.value))}
            required
          />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="run">Tên run</Label>
          <Input
            id="run"
            className="mono"
            value={form.run_name}
            onChange={(e) => set("run_name", e.target.value)}
            pattern="[A-Za-z0-9][A-Za-z0-9_\-]{2,59}"
            title="3–60 ký tự: chữ, số, _ hoặc -; bắt đầu bằng chữ hoặc số"
            placeholder="run-0717"
            required
          />
        </div>
      </div>

      <div className="grid gap-1.5">
        <Label htmlFor="train-gpus">GPU</Label>
        <Input
          id="train-gpus"
          value={form.gpu_id ?? ""}
          onChange={(event) => set("gpu_id", event.target.value || null)}
          pattern="[0-9]+(,[0-9]+)*"
          placeholder="Tự chọn"
          aria-describedby="train-gpus-help"
        />
        <p id="train-gpus-help" className="text-sm text-muted-foreground">
          Để trống để hệ thống chọn một GPU. Nhập chỉ số cách nhau bằng dấu phẩy để dùng nhiều GPU.
        </p>
      </div>
      <label className="flex cursor-pointer gap-3 rounded-lg border border-warning/40 bg-warning-soft p-3 text-sm">
        <input
          type="checkbox"
          checked={confirmed}
          onChange={(e) => setConfirmed(e.target.checked)}
          className="mt-0.5 accent-primary"
        />
        <span>
          Tôi xác nhận job này dùng GPU của nhóm và chạy một mình (job khác chờ trong hàng). Mỗi checkpoint tối đa 24
          GPU-giờ, trừ khi người duyệt cho thêm.
        </span>
      </label>

      {datasets.find((d) => d.id === form.dataset_id)?.split === "validation" ? (
        <Notice tone="warn">
          Dataset này là bộ validation: bố cục của nó để chọn checkpoint. Train trên nó thì không còn bộ nào chưa thấy để
          chọn checkpoint công bằng. Vẫn gửi được nếu bạn cố ý.
        </Notice>
      ) : null}
      {denied ? <Notice tone="warn">{denied}</Notice> : null}
      {error ? <Notice tone="error">{error}</Notice> : null}
      {preview?.form === form ? (
        <div className="grid gap-2">
          {preview.result.warnings.map((warning) => <Notice key={warning} tone="warn">{warning}</Notice>)}
          <pre className="max-h-60 overflow-auto whitespace-pre-wrap break-all rounded-lg border bg-muted p-3 text-xs">{preview.result.cmd_str}</pre>
        </div>
      ) : null}

      <div className="flex gap-2">
        <Button kind="primary" type="submit" disabled={!confirmed || busy || !form.dataset_id || !!denied || invalidGrootSource || missingVideo}>
          {busy ? "Đang gửi…" : "Chạy huấn luyện"}
        </Button>
        <Button type="button" onClick={showPreview} disabled={busy || !form.dataset_id || !!denied || invalidGrootSource || missingVideo}>Xem lệnh CLI</Button>
        {form.model_type === "groot" ? (
          <Button type="button" onClick={prepareGrootDataset} disabled={busy || !form.dataset_id || !!denied}>
            Chuẩn bị dataset GR00T
          </Button>
        ) : null}
        <Button href="/jobs">Hủy</Button>
      </div>
    </form>
  );
}
