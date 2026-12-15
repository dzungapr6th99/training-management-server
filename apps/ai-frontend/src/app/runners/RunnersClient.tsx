"use client";

import { Check, Copy, Cpu, Download, Plus, RefreshCw, Server, Trash2 } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { Button, Notice, Tag } from "@/components/app";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { formatDateTime } from "@/lib/format";

export type RunnerCapabilities = {
  gpu_name?: string | null;
  gpu_count?: number;
  gpu_vram_gb?: number | null;
  gpu_vram_free_gb?: number | null;
  gpu_driver?: string | null;
  cpu_model?: string | null;
  cpu_cores?: number | null;
  arch?: string | null;
  ram_total_gb?: number | null;
  ram_free_gb?: number | null;
  disk_free_gb?: number | null;
  has_isaac_sim?: boolean;
  runners?: string[];
  os?: string | null;
  hostname?: string | null;
};

export type RunnerSummary = {
  id: string;
  name: string;
  owner_email: string;
  visibility: "private" | "lab";
  capabilities: RunnerCapabilities;
  status: "online" | "busy" | "offline";
  current_job_id?: number | null;
  last_seen_at?: string | null;
  created_at: string;
};

type CreatedRunner = {
  id: string;
  name: string;
  owner_email: string;
  visibility: "private" | "lab";
  token: string;
  created_at: string;
};

function statusBadge(r: RunnerSummary) {
  if (r.status === "online") return <Tag tone="pass">Sẵn sàng (trống)</Tag>;
  if (r.status === "busy") {
    return (
      <Tag tone="warn">
        Đang chạy{r.current_job_id ? ` job #${r.current_job_id}` : ""}
      </Tag>
    );
  }
  return <Tag tone="neutral">Ngoại tuyến</Tag>;
}

function CopyButton({ text, label = "Sao chép" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      onClick={() => {
        void navigator.clipboard.writeText(text).then(() => {
          setCopied(true);
          setTimeout(() => setCopied(false), 1800);
        });
      }}
      className="inline-flex items-center gap-1 rounded-md border bg-background px-2.5 py-1 text-xs font-medium hover:bg-accent"
    >
      {copied ? <Check className="size-3.5 text-emerald-600" /> : <Copy className="size-3.5" />}
      {copied ? "Đã chép" : label}
    </button>
  );
}

export function RunnersClient({
  initialRunners,
  currentEmail,
  canCreateLab,
}: {
  initialRunners: RunnerSummary[];
  currentEmail: string | null;
  canCreateLab: boolean;
}) {
  const [runners, setRunners] = useState<RunnerSummary[]>(initialRunners);
  const [modalOpen, setModalOpen] = useState(false);
  const [name, setName] = useState("");
  const [visibility, setVisibility] = useState<"private" | "lab">(canCreateLab ? "lab" : "private");
  const [busy, setBusy] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [created, setCreated] = useState<CreatedRunner | null>(null);
  const defaultServerUrl = "https://c5-app-t005.ngoclong.dev";

  const reload = useCallback(async (quiet = false) => {
    if (!quiet) setRefreshing(true);
    try {
      const res = await fetch("/api/runners", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as RunnerSummary[];
      setRunners(data);
      setErr(null);
    } catch (e) {
      if (!quiet) setErr(e instanceof Error ? e.message : "Không tải được danh sách runner");
    } finally {
      if (!quiet) setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    const id = setInterval(() => {
      if (document.visibilityState === "visible") void reload(true);
    }, 8000);
    return () => clearInterval(id);
  }, [reload]);

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed || busy) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await fetch("/api/runners", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: trimmed, visibility }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || `HTTP ${res.status}`);
      setCreated(data as CreatedRunner);
      setName("");
      await reload(true);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Không tạo được runner");
    } finally {
      setBusy(false);
    }
  }

  async function handleRevoke(r: RunnerSummary) {
    if (!window.confirm(`Thu hồi runner "${r.name}" (${r.id})? Token hiện tại sẽ ngừng hoạt động ngay.`)) return;
    setErr(null);
    try {
      const res = await fetch(`/api/runners/${encodeURIComponent(r.id)}`, { method: "DELETE" });
      if (!res.ok) {
        const data = await res.json().catch(() => null);
        throw new Error(data?.detail || `HTTP ${res.status}`);
      }
      if (created?.id === r.id) setCreated(null);
      await reload(true);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Không thu hồi được runner");
    }
  }

  const visibleRunners = canCreateLab ? runners.filter((r) => r.visibility === "lab") : runners;
  const idleCount = visibleRunners.filter((r) => r.status === "online").length;
  const busyCount = visibleRunners.filter((r) => r.status === "busy").length;
  const offlineCount = visibleRunners.filter((r) => r.status === "offline").length;

  const myRunners = runners.filter((r) => r.visibility === "private");
  const labRunners = runners.filter((r) => r.visibility === "lab");

  function openCreateModal(scope: "private" | "lab") {
    setVisibility(scope);
    setCreated(null);
    setErr(null);
    setModalOpen(true);
  }

  const configToml = created
    ? `check_interval = 5

[runner]
name = "${created.name.replace(/"/g, '\\"')}"
url = "${defaultServerUrl}"
token = "${created.token}"
work_dir = "/work"

[huggingface]
token = ""
artifact_repo = ""
`
    : "";

  const dockerGpuCmd = created
    ? `mkdir -p ./runner && mv ./config.toml ./runner/config.toml
docker run -d --restart unless-stopped --gpus all --shm-size=8g \\
  --name gt-runner-${created.id.slice(-4)} \\
  -v "$(pwd)/runner:/work" \\
  grasptransfer-runner:train`
    : "";

  const nativeCmd = created ? `python3 scripts/gpu_runner.py --config ./config.toml` : "";

  const colabCell = created
    ? `!pip install -q lerobot huggingface_hub
!mkdir -p /content/gt_runner/scripts /content/gt_runner/src/services
!curl -fsSL -H "Authorization: Bearer ${created.token}" "${defaultServerUrl}/api/runners/script" -o /content/gt_runner/scripts/gpu_runner.py
!curl -fsSL -H "Authorization: Bearer ${created.token}" "${defaultServerUrl}/api/runners/hf-sync" -o /content/gt_runner/src/services/hf_sync.py

config_toml = """
check_interval = 5

[runner]
name = "${created.name.replace(/"/g, '\\"')}"
url = "${defaultServerUrl}"
token = "${created.token}"
work_dir = "/content/work"

[huggingface]
token = ""
artifact_repo = ""
"""
open("/content/gt_runner/config.toml", "w").write(config_toml.strip())

!python3 /content/gt_runner/scripts/gpu_runner.py --config /content/gt_runner/config.toml`
    : "";

  function downloadConfigToml() {
    if (!configToml) return;
    const blob = new Blob([configToml], { type: "application/toml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "config.toml";
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="grid gap-6">
      {/* Tóm tắt trạng thái giống self-hosted runner của GitHub Actions */}
      <div className="grid gap-3 sm:grid-cols-3">
        <div className="rounded-xl border bg-card p-4">
          <div className="text-xs text-muted-foreground">Đang trống (sẵn sàng nhận job)</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-bold text-emerald-600">{idleCount}</span>
            <span className="text-xs text-muted-foreground">
              {idleCount > 0 ? "có thể chạy job ngay" : "chưa có runner trống"}
            </span>
          </div>
        </div>
        <div className="rounded-xl border bg-card p-4">
          <div className="text-xs text-muted-foreground">Đang chạy job</div>
          <div className="mt-1 font-mono text-2xl font-bold">{busyCount}</div>
        </div>
        <div className="rounded-xl border bg-card p-4">
          <div className="text-xs text-muted-foreground">Ngoại tuyến</div>
          <div className="mt-1 font-mono text-2xl font-bold text-muted-foreground">{offlineCount}</div>
        </div>
      </div>

      {err && !modalOpen ? <Notice tone="error">{err}</Notice> : null}

      {/* Modal tạo GPU Runner mới & hiện token/config.toml một lần */}
      <Dialog
        open={modalOpen}
        onOpenChange={(open) => {
          setModalOpen(open);
          if (!open) setErr(null);
        }}
      >
        <DialogContent
          className={
            created
              ? "flex max-h-[85vh] max-w-2xl flex-col gap-0 overflow-hidden p-0"
              : "flex max-w-md flex-col gap-0 overflow-hidden p-0"
          }
        >
          {/* Modal Header cố định */}
          <div className="shrink-0 border-b px-6 pt-5 pb-4 pr-12">
            <DialogTitle>
              {created
                ? `Đã tạo runner ${created.name}`
                : visibility === "lab"
                  ? "Thêm GPU Runner dùng chung của lab"
                  : "Thêm GPU Runner cá nhân"}
            </DialogTitle>
            <DialogDescription className="mt-1">
              {created
                ? "Token này chỉ hiện một lần duy nhất. Lưu lại config.toml hoặc sao chép lệnh chạy bên dưới."
                : visibility === "lab"
                  ? "Runner này dùng chung cho mọi thành viên trong lab khi đang trống."
                  : `Runner mới sẽ gắn với tài khoản ${currentEmail ?? "hiện tại"}.`}
            </DialogDescription>
          </div>

          {!created ? (
            <form onSubmit={handleCreate} className="flex min-h-0 flex-1 flex-col">
              <div className="grid gap-4 overflow-y-auto px-6 py-4">
                <label className="grid gap-1.5 text-sm">
                  <span className="font-medium">Tên máy GPU</span>
                  <Input
                    autoFocus
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder={visibility === "lab" ? "vd. lab-gpu-01" : "vd. rtx4090-long hoặc colab-t4"}
                    maxLength={80}
                    required
                  />
                </label>
                {err ? <Notice tone="error">{err}</Notice> : null}
              </div>
              {/* Modal Footer cố định */}
              <div className="flex shrink-0 justify-end gap-2 border-t px-6 py-3">
                <button
                  type="button"
                  onClick={() => setModalOpen(false)}
                  className="h-9 rounded-lg border px-3 text-sm hover:bg-accent"
                >
                  Hủy
                </button>
                <Button type="submit" disabled={busy || !name.trim()}>
                  <Plus className="size-4" />
                  {busy ? "Đang tạo…" : "Tạo & lấy token"}
                </Button>
              </div>
            </form>
          ) : (
            <>
              {/* Modal Body cuộn độc lập */}
              <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-6 py-4 text-sm">
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-xs text-muted-foreground">ID: {created.id}</span>
                    <CopyButton text={created.token} label="Chép token" />
                  </div>
                  <div className="w-full rounded-lg border bg-muted/30 px-3 py-2.5 font-mono text-xs leading-relaxed break-all select-all">
                    {created.token}
                  </div>
                </div>

                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-medium">
                      1. Lưu file <code className="font-mono">config.toml</code> vào thư mục máy chạy runner:
                    </span>
                    <div className="flex items-center gap-1.5">
                      <CopyButton text={configToml} label="Chép config.toml" />
                      <button
                        type="button"
                        onClick={downloadConfigToml}
                        className="inline-flex items-center gap-1 rounded-md border bg-background px-2.5 py-1 text-xs font-medium hover:bg-accent"
                      >
                        <Download className="size-3.5" />
                        Tải config.toml
                      </button>
                    </div>
                  </div>
                  <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{configToml}</pre>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium">
                      2a. Chạy qua Docker (mount <code className="font-mono">config.toml</code>):
                    </span>
                    <CopyButton text={dockerGpuCmd} label="Chép lệnh Docker" />
                  </div>
                  <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{dockerGpuCmd}</pre>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium">
                      2b. Hoặc chạy trực tiếp trên host (đã có Python / LeRobot / Isaac Sim):
                    </span>
                    <CopyButton text={nativeCmd} label="Chép lệnh Python" />
                  </div>
                  <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{nativeCmd}</pre>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium">
                      2c. Hoặc dán nguyên ô này vào Google Colab (chọn Runtime GPU T4/L4/A100):
                    </span>
                    <CopyButton text={colabCell} label="Chép cell Colab" />
                  </div>
                  <pre className="overflow-x-auto rounded-lg border bg-muted/30 p-3 font-mono text-xs">{colabCell}</pre>
                </div>
              </div>

              {/* Modal Footer cố định */}
              <div className="flex shrink-0 justify-end border-t px-6 py-3">
                <Button type="button" onClick={() => setModalOpen(false)}>
                  Xong
                </Button>
              </div>
            </>
          )}
        </DialogContent>
      </Dialog>

      {/* Admin chỉ thấy Runner dùng chung của lab; Non-admin thấy cả Runner cá nhân (có nút thao tác) và Runner lab (chỉ xem) */}
      {!canCreateLab ? (
        <RunnerSection
          title="Runner của tài khoản bạn"
          subtitle="Chỉ nhận job do chính tài khoản của bạn gửi."
          items={myRunners}
          emptyText="Tài khoản của bạn chưa có runner nào. Bấm Thêm GPU Runner rồi chạy container Docker hoặc Colab."
          refreshing={refreshing}
          onRefresh={() => void reload(false)}
          onAdd={() => openCreateModal("private")}
          onRevoke={handleRevoke}
        />
      ) : null}

      <RunnerSection
        title="Runner dùng chung của lab"
        subtitle="Mọi thành viên đều thấy và có thể chạy job khi runner đang trống."
        items={labRunners}
        emptyText="Chưa có runner dùng chung nào của lab."
        refreshing={refreshing}
        onRefresh={canCreateLab ? () => void reload(false) : undefined}
        onAdd={canCreateLab ? () => openCreateModal("lab") : undefined}
        onRevoke={canCreateLab ? handleRevoke : undefined}
      />
    </div>
  );
}

function RunnerSection({
  title,
  subtitle,
  items,
  emptyText,
  refreshing,
  onRefresh,
  onAdd,
  onRevoke,
}: {
  title: string;
  subtitle: string;
  items: RunnerSummary[];
  emptyText: string;
  refreshing?: boolean;
  onRefresh?: () => void;
  onAdd?: () => void;
  onRevoke?: (r: RunnerSummary) => void;
}) {
  return (
    <section className="grid gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold">{title}</h2>
          <p className="text-xs text-muted-foreground">{subtitle}</p>
        </div>
        {onRefresh || onAdd ? (
          <div className="flex items-center gap-2">
            {onRefresh ? (
              <button
                type="button"
                onClick={onRefresh}
                disabled={refreshing}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-xs text-muted-foreground hover:bg-accent hover:text-foreground disabled:opacity-50"
              >
                <RefreshCw className={`size-3.5 ${refreshing ? "animate-spin" : ""}`} />
                Làm mới
              </button>
            ) : null}
            {onAdd ? (
              <Button type="button" onClick={onAdd} className="h-8 px-3 text-xs">
                <Plus className="size-3.5" />
                Thêm GPU Runner
              </Button>
            ) : null}
          </div>
        ) : null}
      </div>
      {items.length === 0 ? (
        <Notice>{emptyText}</Notice>
      ) : (
        <div className="overflow-x-auto rounded-xl border bg-card">
          <table className="w-full text-left text-sm">
            <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
              <tr>
                <th className="px-4 py-2.5 font-medium">Runner</th>
                <th className="px-4 py-2.5 font-medium">Trạng thái</th>
                <th className="px-4 py-2.5 font-medium">GPU / Năng lực</th>
                <th className="px-4 py-2.5 font-medium">Chủ sở hữu</th>
                <th className="px-4 py-2.5 font-medium">Lần ping cuối</th>
                <th className="px-4 py-2.5 text-right font-medium">Thao tác</th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {items.map((r) => (
                <tr key={r.id} className="hover:bg-muted/20">
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2 font-medium">
                      <Server className="size-4 text-muted-foreground" />
                      <span>{r.name}</span>
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-muted-foreground">
                      {r.id}
                      {r.capabilities.hostname ? ` · ${r.capabilities.hostname}` : ""}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex flex-col items-start gap-1">
                      {statusBadge(r)}
                      {r.current_job_id ? (
                        <Link href={`/jobs/${r.current_job_id}`} className="font-mono text-xs underline">
                          Xem job #{r.current_job_id}
                        </Link>
                      ) : null}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <div className="grid gap-1 text-xs">
                      <div className="flex flex-wrap items-center gap-1.5 font-mono">
                        <Cpu className="size-3.5 shrink-0 text-muted-foreground" />
                        {r.capabilities.gpu_name ? (
                          <span className="font-medium text-foreground">
                            {r.capabilities.gpu_count && r.capabilities.gpu_count > 1 ? `${r.capabilities.gpu_count}× ` : ""}
                            {r.capabilities.gpu_name}
                            {r.capabilities.gpu_vram_gb != null
                              ? r.capabilities.gpu_vram_free_gb != null
                                ? ` · VRAM ${r.capabilities.gpu_vram_free_gb}/${r.capabilities.gpu_vram_gb} GB trống`
                                : ` · ${r.capabilities.gpu_vram_gb} GB VRAM`
                              : ""}
                            {r.capabilities.gpu_driver ? ` (driver ${r.capabilities.gpu_driver})` : ""}
                          </span>
                        ) : (
                          <span className="text-muted-foreground">Không có GPU NVIDIA</span>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[11px] text-muted-foreground">
                        <span>
                          CPU: {r.capabilities.cpu_model ?? r.capabilities.arch ?? "không rõ"}
                          {r.capabilities.cpu_cores ? ` (${r.capabilities.cpu_cores} nhân)` : ""}
                        </span>
                        {r.capabilities.ram_total_gb != null ? (
                          <span>
                            · RAM:{" "}
                            {r.capabilities.ram_free_gb != null
                              ? `${r.capabilities.ram_free_gb}/${r.capabilities.ram_total_gb} GB trống`
                              : `${r.capabilities.ram_total_gb} GB`}
                          </span>
                        ) : null}
                        {r.capabilities.disk_free_gb != null ? (
                          <span>· Ổ đĩa: {r.capabilities.disk_free_gb} GB trống</span>
                        ) : null}
                      </div>
                      <div className="flex flex-wrap items-center gap-1 pt-0.5">
                        {r.capabilities.has_isaac_sim ? <Tag tone="info">Isaac Sim</Tag> : null}
                        {(r.capabilities.runners ?? []).map((rt) => (
                          <Tag key={rt} tone="info">
                            {rt}
                          </Tag>
                        ))}
                        {r.capabilities.os ? (
                          <Tag tone="neutral">
                            {r.capabilities.os}
                            {r.capabilities.arch ? `/${r.capabilities.arch}` : ""}
                          </Tag>
                        ) : null}
                      </div>
                    </div>
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-muted-foreground">{r.owner_email}</td>
                  <td className="px-4 py-3 text-xs text-muted-foreground">
                    {r.last_seen_at ? formatDateTime(r.last_seen_at) : "Chưa kết nối"}
                  </td>
                  <td className="px-4 py-3 text-right">
                    {onRevoke ? (
                      <button
                        type="button"
                        onClick={() => onRevoke(r)}
                        className="inline-flex items-center gap-1 rounded-md border border-destructive/30 px-2.5 py-1 text-xs text-destructive hover:bg-destructive/10"
                      >
                        <Trash2 className="size-3.5" />
                        Thu hồi
                      </button>
                    ) : (
                      <span className="text-xs text-muted-foreground">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
