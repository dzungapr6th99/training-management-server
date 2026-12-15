"use client";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import { useMonitor } from "../../components/monitor-provider";
import { Badge, Empty, ErrorBox, Modal, formatDate } from "../../components/ui";
import { baseUrl, request } from "../../lib/api";
import type { VlaBundle, VlaTarget } from "../../lib/types";

const tones: Record<VlaBundle["status"], string> = {
  ready: "green",
  loading: "amber",
  failed: "red",
  missing: "red",
  disabled: "muted",
};
function size(bytes: number) {
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value.toFixed(unit ? 1 : 0)} ${units[unit]}`;
}

/** Multipart upload with progress; fetch cannot report upload progress. */
function send(
  form: FormData,
  onProgress: (fraction: number) => void,
): Promise<VlaBundle> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${baseUrl}/api/vla/bundles`);
    xhr.upload.onprogress = (event) =>
      event.lengthComputable && onProgress(event.loaded / event.total);
    xhr.onerror = () => reject(new Error("Upload failed: network error"));
    xhr.onload = () => {
      let body: { message?: string } | VlaBundle | null = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {}
      if (xhr.status === 201) resolve(body as VlaBundle);
      else
        reject(
          new Error(
            (body as { message?: string } | null)?.message ??
              `Upload failed (${xhr.status})`,
          ),
        );
    };
    xhr.send(form);
  });
}

export default function Models() {
  const monitor = useMonitor();
  const [bundles, setBundles] = useState<VlaBundle[] | null>(null);
  const [target, setTarget] = useState<VlaTarget | null>(null);
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [edit, setEdit] = useState<VlaBundle | null>(null);
  const [remove, setRemove] = useState<VlaBundle | null>(null);
  const [busy, setBusy] = useState<number | null>(null);

  const refresh = useCallback(async () => {
    try {
      setBundles(await request<VlaBundle[]>("/api/vla/bundles"));
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    // Deferred so state is not set synchronously inside the effect body.
    const timer = setTimeout(() => {
      void refresh();
      request<VlaTarget>("/api/vla/target").then(setTarget, () => {});
    }, 0);
    return () => clearTimeout(timer);
  }, [refresh]);

  // Poll while a bundle is warming up.
  const loading = bundles?.some((bundle) => bundle.status === "loading");
  useEffect(() => {
    if (!loading) return;
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [loading, refresh]);

  async function change(bundle: VlaBundle, patch: Partial<VlaBundle>) {
    setBusy(bundle.id);
    setError("");
    try {
      await request<VlaBundle>(`/api/vla/bundles/${bundle.id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
        signal: AbortSignal.timeout(120000),
      });
      await refresh();
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    } finally {
      setBusy(null);
    }
  }

  return (
    <>
      <div className="page-heading">
        <div>
          <h1>VLA Models</h1>
          <p>
            Bundles installed on this robot
            {target ? ` (${target.robotId})` : ""}. Enabled bundles load into
            memory and appear in Robot Chat when ready.
          </p>
        </div>
        <button className="primary" onClick={() => setUploading(true)}>
          Upload bundle
        </button>
      </div>
      <ErrorBox message={error} />
      <section className="panel">
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Model",
                  "Version",
                  "Family",
                  "Status",
                  "Size",
                  "Source",
                  "Installed",
                  "",
                ].map((title, i) => (
                  <th key={i}>{title}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {bundles?.map((bundle) => (
                <tr key={bundle.id}>
                  <td>
                    <strong>{bundle.displayName || bundle.profileId}</strong>
                    {bundle.displayName && (
                      <div className="muted">{bundle.profileId}</div>
                    )}
                    {bundle.notes && (
                      <div className="muted">{bundle.notes}</div>
                    )}
                  </td>
                  <td>
                    {bundle.version}
                    <div className="muted">
                      {bundle.trainingSteps == null
                        ? "Training steps unavailable"
                        : `${bundle.trainingSteps.toLocaleString()} training steps`}
                    </div>
                  </td>
                  <td>{bundle.family}</td>
                  <td>
                    <Badge tone={tones[bundle.status]}>{bundle.status}</Badge>
                    {bundle.error && (
                      <div className="muted" title={bundle.error}>
                        {bundle.error.length > 120
                          ? bundle.error.slice(0, 120) + "…"
                          : bundle.error}
                      </div>
                    )}
                  </td>
                  <td>{size(bundle.sizeBytes)}</td>
                  <td>{bundle.source}</td>
                  <td>{formatDate(bundle.createdAt)}</td>
                  <td>
                    <div className="button-row">
                      <button
                        disabled={
                          busy === bundle.id || bundle.status === "missing"
                        }
                        onClick={() =>
                          change(bundle, { isEnabled: !bundle.isEnabled }).then(
                            (ok) =>
                              ok &&
                              monitor.notify(
                                bundle.isEnabled
                                  ? "Model disabled."
                                  : "Model is loading.",
                              ),
                          )
                        }
                      >
                        {bundle.isEnabled
                          ? "Disable"
                          : bundle.status === "failed"
                            ? "Retry"
                            : "Enable"}
                      </button>
                      <button
                        disabled={busy === bundle.id}
                        onClick={() => setEdit(bundle)}
                      >
                        Edit
                      </button>
                      <button
                        disabled={busy === bundle.id}
                        onClick={() => setRemove(bundle)}
                      >
                        Delete
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {bundles?.length === 0 && (
          <Empty title="No VLA models installed">
            Upload a bundle exported by Training Studio (ZIP or its files).
          </Empty>
        )}
      </section>
      {uploading && (
        <UploadDialog
          maxBytes={target?.bundleMaxBytes}
          onClose={() => setUploading(false)}
          onDone={async (bundle) => {
            setUploading(false);
            await refresh();
            monitor.notify(`Installed ${bundle.profileId} ${bundle.version}.`);
          }}
        />
      )}
      {edit && (
        <Modal title={`Edit ${edit.key}`} onClose={() => setEdit(null)}>
          <form
            className="form-stack"
            onSubmit={async (event) => {
              event.preventDefault();
              if (
                await change(edit, {
                  displayName: edit.displayName ?? "",
                  notes: edit.notes ?? "",
                })
              )
                setEdit(null);
            }}
          >
            <label>
              Display name
              <input
                maxLength={128}
                value={edit.displayName ?? ""}
                onChange={(e) =>
                  setEdit({ ...edit, displayName: e.target.value })
                }
              />
            </label>
            <label>
              Notes
              <textarea
                maxLength={2000}
                value={edit.notes ?? ""}
                onChange={(e) => setEdit({ ...edit, notes: e.target.value })}
              />
            </label>
            <footer className="modal-actions">
              <button type="button" onClick={() => setEdit(null)}>
                Cancel
              </button>
              <button className="primary" disabled={busy === edit.id}>
                Save
              </button>
            </footer>
          </form>
        </Modal>
      )}
      {remove && (
        <Modal title="Delete model" onClose={() => setRemove(null)}>
          <p>
            Delete <strong>{remove.key}</strong> and its files from the robot?
            This cannot be undone; upload the bundle again to restore it.
          </p>
          <footer className="modal-actions">
            <button onClick={() => setRemove(null)}>Cancel</button>
            <button
              className="primary"
              disabled={busy === remove.id}
              onClick={async () => {
                setBusy(remove.id);
                setError("");
                try {
                  await request(`/api/vla/bundles/${remove.id}`, {
                    method: "DELETE",
                  });
                  monitor.notify(`Deleted ${remove.key}.`);
                  setRemove(null);
                  await refresh();
                } catch (e) {
                  setError((e as Error).message);
                  setRemove(null);
                } finally {
                  setBusy(null);
                }
              }}
            >
              Delete
            </button>
          </footer>
        </Modal>
      )}
    </>
  );
}

function UploadDialog({
  maxBytes,
  onClose,
  onDone,
}: {
  maxBytes?: number;
  onClose: () => void;
  onDone: (bundle: VlaBundle) => void;
}) {
  const [files, setFiles] = useState<File[]>([]);
  const [displayName, setDisplayName] = useState("");
  const [notes, setNotes] = useState("");
  const [enabled, setEnabled] = useState(true);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState("");
  const total = files.reduce((sum, file) => sum + file.size, 0);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    try {
      if (maxBytes && total > maxBytes) {
        throw new Error(`Bundle exceeds the agent's ${size(maxBytes)} limit.`);
      }
      const archive =
        files.length === 1 && files[0].name.toLowerCase().endsWith(".zip")
          ? files[0]
          : null;
      if (!archive && !files.some((file) => file.name === "manifest.json"))
        throw new Error("The bundle must contain manifest.json.");
      const form = new FormData();
      form.set("displayName", displayName);
      form.set("notes", notes);
      form.set("isEnabled", String(enabled));
      if (archive) form.set("archive", archive);
      else for (const file of files) form.append("files", file, file.name);
      setProgress(0);
      onDone(await send(form, setProgress));
    } catch (e) {
      setError((e as Error).message);
      setProgress(null);
    }
  }

  const sending = progress !== null;
  return (
    <Modal title="Upload VLA bundle" onClose={() => !sending && onClose()}>
      <form className="form-stack" onSubmit={submit}>
        <label>
          Bundle (one ZIP, or manifest.json and the files it lists)
          <input
            type="file"
            multiple
            disabled={sending}
            onChange={(e) => setFiles([...(e.target.files ?? [])])}
          />
        </label>
        {files.length > 0 && (
          <p className="muted">
            {files.length} file(s), {size(total)}
            {maxBytes ? ` · limit ${size(maxBytes)}` : ""}
          </p>
        )}
        <label>
          Display name
          <input
            maxLength={128}
            value={displayName}
            disabled={sending}
            onChange={(e) => setDisplayName(e.target.value)}
          />
        </label>
        <label>
          Notes
          <textarea
            maxLength={2000}
            value={notes}
            disabled={sending}
            onChange={(e) => setNotes(e.target.value)}
          />
        </label>
        <label style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <input
            type="checkbox"
            checked={enabled}
            disabled={sending}
            onChange={(e) => setEnabled(e.target.checked)}
          />
          Load the model after upload
        </label>
        {sending && (
          <p role="status">
            {progress < 1
              ? `Uploading… ${Math.round(progress * 100)}%`
              : "Verifying checksums and installing…"}
          </p>
        )}
        <ErrorBox message={error} />
        <footer className="modal-actions">
          <button type="button" disabled={sending} onClick={onClose}>
            Cancel
          </button>
          <button className="primary" disabled={sending || !files.length}>
            Upload
          </button>
        </footer>
      </form>
    </Modal>
  );
}
